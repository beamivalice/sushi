const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx_host").mlx;
const convert = @import("convert.zig");
const metal_search = @import("metal_search.zig");
const source = @import("source.zig");
const stages_mod = @import("stages.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

var mlx_tf32_for_test: ?bool = null;

pub fn cacheTf32ForTest(v: ?bool) void {
    mlx_tf32_for_test = v;
}

/// Probes whether MLX executes F32 matmuls on NAX TF32 tiles (which keep 10 mantissa bits, so
/// `1 + 2^-12` multiplies as `1`).
fn mlxTf32Active() !bool {
    if (builtin.is_test) if (mlx_tf32_for_test) |v| return v;
    if (mlx.noGpuBackend()) return false;
    const n = 64;
    const values: [n * n]f32 = @splat(1.0 + 1.0 / 4096.0);
    const x = mlx.mlx_array_new_data(&values, &[_]c_int{ n, n }, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var squared = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(squared);
    try mlx.check(mlx.mlx_matmul(&squared, x, x, s));
    try mlx.check(mlx.mlx_array_eval(squared));
    const got = mlx.mlx_array_data_float32(squared) orelse return error.HessianBadShape;
    return got[0] == n;
}

/// Enforces `MLX_ENABLE_TF32=0` in the process environment before MLX reads it: refuses an explicit
/// non-zero `MLX_ENABLE_TF32`, otherwise sets `"0"`.
pub fn ensureTf32Env() !void {
    if (std.c.getenv("MLX_ENABLE_TF32")) |v| {
        if (!std.mem.eql(u8, std.mem.span(v), "0")) return error.EncoderNeedsTf32Off;
    } else if (setenv("MLX_ENABLE_TF32", "0", 0) != 0) return error.EncoderEnvironmentFailed;
}

/// Returns whether `SUSHI_ENCODER_ALLOW_TF32` is explicitly enabled (unset, `""`, `"0"`, `"false"` are disabled).
pub fn allowTf32() bool {
    return metal_search.envEnabled("SUSHI_ENCODER_ALLOW_TF32");
}

/// Enforces `ensureTf32Off()` unless `SUSHI_ENCODER_ALLOW_TF32` is enabled.
pub fn enforceTf32Off() !void {
    if (!allowTf32()) try ensureTf32Off();
}

/// Enforces `MLX_ENABLE_TF32=0` and probes MLX F32 matmul precision so NAX TF32 truncation never
/// silently corrupts F32 Gram matrices (`X^T X`) or down-projection activations during conversion.
pub fn ensureTf32Off() !void {
    try ensureTf32Env();
    if (try mlxTf32Active()) return error.EncoderTf32AlreadyRead;
}

pub const Error = error{
    HessianBadShape,
    HessianExpertOutOfRange,
    EncoderNeedsTf32Off,
    EncoderEnvironmentFailed,
    EncoderTf32AlreadyRead,
} || std.mem.Allocator.Error;

pub const RowsHessians = struct {
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    src: *const source.SafetensorsSource,
    layer: u32,
    mtp: bool,
    geom: convert.Geometry,
    x: mlx.mlx_array,
    /// The same tokens' rows on the BF16 path, for the compensated target (`target.zig`); routing stays `x`'s.
    xf: ?mlx.mlx_array = null,
    /// The down projections' own rows and routing, when they differ from gate/up's.
    down_rows: ?*RowsHessians = null,
    starts: []usize,
    order: []i32,
    /// The checkpoint the source experts come from, and its SwiGLU clamp (0 = none): gate capped at the limit,
    /// up clipped to +-limit (`post_silu_clamp` caps `silu(gate)` for Step-5; false caps `gate` pre-SiLU for DSV41/Hy4).
    arch: source.Arch = .qwen4_exp,
    limit: f32 = 0,
    post_silu_clamp: bool = false,
    max_rows: usize = 0,
    allow_tf32: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        s: mlx.mlx_stream,
        src: *const source.SafetensorsSource,
        layer: u32,
        mtp: bool,
        geom: convert.Geometry,
        x: mlx.mlx_array,
        ids: []const i32,
        topk: usize,
    ) !RowsHessians {
        const xs = mlx.getShape(x);
        if (xs.len != 2 or xs[1] != geom.hidden or topk == 0 or ids.len != @as(usize, @intCast(xs[0])) * topk) return error.HessianBadShape;
        const allow_tf32 = !builtin.is_test and allowTf32();
        if (!allow_tf32) {
            if (builtin.is_test) {
                try ensureTf32Env();
            } else {
                try ensureTf32Off();
            }
        }
        const max_rows: usize = if (!builtin.is_test) blk: {
            const raw = std.c.getenv("SUSHI_ENCODER_HESSIAN_MAX_ROWS") orelse break :blk 0;
            break :blk std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
        } else 0;
        const starts = try allocator.alloc(usize, geom.experts + 1);
        errdefer allocator.free(starts);
        @memset(starts, 0);
        for (ids) |id| {
            if (id < 0 or @as(usize, @intCast(id)) >= geom.experts) return error.HessianExpertOutOfRange;
            starts[@as(usize, @intCast(id)) + 1] += 1;
        }
        for (1..starts.len) |e| starts[e] += starts[e - 1];
        const order = try allocator.alloc(i32, ids.len);
        errdefer allocator.free(order);
        const cursor = try allocator.dupe(usize, starts[0..geom.experts]);
        defer allocator.free(cursor);
        for (ids, 0..) |id, i| {
            const e: usize = @intCast(id);
            order[cursor[e]] = @intCast(i / topk);
            cursor[e] += 1;
        }
        return .{ .allocator = allocator, .s = s, .src = src, .layer = layer, .mtp = mtp, .geom = geom, .x = x, .starts = starts, .order = order, .max_rows = max_rows, .allow_tf32 = allow_tf32 };
    }

    pub fn deinit(self: *RowsHessians) void {
        self.allocator.free(self.starts);
        self.allocator.free(self.order);
    }

    pub fn hessianSource(self: *RowsHessians) convert.HessianSource {
        if (self.xf != null) return .{ .ctx = self, .gate_up = gateUp, .down = down, .gate_up_target = gateUpTarget, .down_target = downTarget };
        return .{ .ctx = self, .gate_up = gateUp, .down = down, .batch_gate_up = batchGateUp, .batch_down = batchDown };
    }

    fn routedRows(self: *RowsHessians, expert: usize) !mlx.mlx_array {
        return self.routedRowsOf(self.x, expert);
    }

    fn routedRowsRaw(self: *RowsHessians, from: mlx.mlx_array, expert: usize) !mlx.mlx_array {
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        const lo = self.starts[expert];
        const hi = self.starts[expert + 1];
        const count = hi - lo;
        var sampled: ?[]i32 = null;
        defer if (sampled) |buf| self.allocator.free(buf);
        const slice: []const i32 = if (self.max_rows > 0 and count > self.max_rows) blk: {
            const buf = try self.allocator.alloc(i32, self.max_rows);
            for (0..self.max_rows) |k| buf[k] = self.order[lo + (k * count) / self.max_rows];
            sampled = buf;
            break :blk buf;
        } else self.order[lo..hi];
        const idx = mlx.mlx_array_new_data(slice.ptr, &[_]c_int{@intCast(slice.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);
        var rows = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_take_axis(&rows, from, idx, 0, self.s));
        return rows;
    }

    fn routedRowsOf(self: *RowsHessians, from: mlx.mlx_array, expert: usize) !mlx.mlx_array {
        const rows = try self.routedRowsRaw(from, expert);
        errdefer _ = mlx.mlx_array_free(rows);
        if (mlx.mlx_array_dtype(rows) == .float32) return rows;
        var wide = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_astype(&wide, rows, .float32, self.s));
        _ = mlx.mlx_array_free(rows);
        return wide;
    }

    /// a' b into `out`.
    fn crossInto(self: *RowsHessians, a: mlx.mlx_array, b: mlx.mlx_array, out: []f32) !void {
        var at = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(at);
        try mlx.check(mlx.mlx_transpose(&at, a, self.s));
        var g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g);
        try mlx.check(mlx.mlx_matmul(&g, at, b, self.s));
        try evalWaited(g);
        const data = mlx.mlx_array_data_float32(g) orelse return error.HessianBadShape;
        @memcpy(out, data[0..out.len]);
    }

    fn matmulHost(self: *RowsHessians, rows: mlx.mlx_array, w: []const f32, in: usize, out: usize) !mlx.mlx_array {
        const wa = mlx.mlx_array_new_data(w.ptr, &[_]c_int{ @intCast(in), @intCast(out) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wa);
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, rows, wa, self.s));
        return y;
    }

    fn swiglu(self: *RowsHessians, g_in: mlx.mlx_array, u_in: mlx.mlx_array) !mlx.mlx_array {
        var g = g_in;
        var u = u_in;
        var capped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(capped);
        var clipped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(clipped);
        const hi = if (self.limit > 0) mlx.mlx_array_new_float(self.limit) else mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hi);
        if (self.limit > 0) {
            const lo = mlx.mlx_array_new_float(-self.limit);
            defer _ = mlx.mlx_array_free(lo);
            try mlx.check(mlx.mlx_clip(&clipped, u, lo, hi, self.s));
            u = clipped;
            if (!self.post_silu_clamp) {
                try mlx.check(mlx.mlx_minimum(&capped, g, hi, self.s));
                g = capped;
            }
        }
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, g, self.s));
        var silu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(silu);
        try mlx.check(mlx.mlx_multiply(&silu, g, sig, self.s));
        var silu_use = silu;
        var post_capped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(post_capped);
        if (self.limit > 0 and self.post_silu_clamp) {
            try mlx.check(mlx.mlx_minimum(&post_capped, silu, hi, self.s));
            silu_use = post_capped;
        }
        var act = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act);
        try mlx.check(mlx.mlx_multiply(&act, silu_use, u, self.s));
        return act;
    }

    fn effectiveRows(self: *const RowsHessians, total_rows: usize) u64 {
        return if (self.max_rows > 0) @min(total_rows, self.max_rows) else total_rows;
    }

    fn useBf16Down(self: *const RowsHessians) bool {
        return self.allow_tf32 and self.arch == .deepseek_v41 and mlx.mlx_array_dtype(self.x) == .bfloat16;
    }

    /// Gate/up: X~'X~ into `h`, and X~'X [Wg | Wu] into `cw` ([hidden, 2 inter], each row gate then up).
    fn gateUpTarget(ctx: *anyopaque, expert: usize, h: []f32, cw: []f32) anyerror!u64 {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (h.len != hid * hid or cw.len != hid * 2 * i) return error.HessianBadShape;
        const m = self.starts[expert + 1] - self.starts[expert];
        if (m == 0) return 0;
        const xq = try self.routedRows(expert);
        defer _ = mlx.mlx_array_free(xq);
        const xf = try self.routedRowsOf(self.xf.?, expert);
        defer _ = mlx.mlx_array_free(xf);
        try self.gram(xq, h);
        const w = try self.allocator.alloc(f32, hid * 2 * i);
        defer self.allocator.free(w);
        const part = try self.allocator.alloc(f32, hid * i);
        defer self.allocator.free(part);
        for ([_]source.ProjRole{ .gate, .up }, 0..) |role, side| {
            try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, role, expert, hid, i, part);
            for (0..hid) |r| @memcpy(w[r * 2 * i + side * i ..][0..i], part[r * i ..][0..i]);
        }
        const p = try self.matmulHost(xf, w, hid, 2 * i);
        defer _ = mlx.mlx_array_free(p);
        try self.crossInto(xq, p, cw);
        return self.effectiveRows(m);
    }

    /// Down: over the SwiGLU activations, X~ through this expert's quantized gate/up (`gate_q`, `up_q`, public
    /// [hidden, inter]) and X through the source's; X~'X~ into `h`, X~'X Wd into `cw` ([inter, hidden]).
    fn downOf(ctx: *anyopaque) *RowsHessians {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        return self.down_rows orelse self;
    }

    fn downTarget(ctx: *anyopaque, expert: usize, gate_q: []const f32, up_q: []const f32, h: []f32, cw: []f32) anyerror!u64 {
        const self = downOf(ctx);
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (h.len != i * i or cw.len != i * hid or gate_q.len != hid * i or up_q.len != hid * i) return error.HessianBadShape;
        const m = self.starts[expert + 1] - self.starts[expert];
        if (m == 0) return 0;
        const xq = try self.routedRows(expert);
        defer _ = mlx.mlx_array_free(xq);
        const xf = try self.routedRowsOf(self.xf.?, expert);
        defer _ = mlx.mlx_array_free(xf);
        const gq = try self.matmulHost(xq, gate_q, hid, i);
        defer _ = mlx.mlx_array_free(gq);
        const uq = try self.matmulHost(xq, up_q, hid, i);
        defer _ = mlx.mlx_array_free(uq);
        const act_q = try self.swiglu(gq, uq);
        defer _ = mlx.mlx_array_free(act_q);
        const gf = try self.projected(xf, expert, .gate);
        defer _ = mlx.mlx_array_free(gf);
        const uf = try self.projected(xf, expert, .up);
        defer _ = mlx.mlx_array_free(uf);
        const act_f = try self.swiglu(gf, uf);
        defer _ = mlx.mlx_array_free(act_f);
        try self.gram(act_q, h);
        const wd = try self.allocator.alloc(f32, i * hid);
        defer self.allocator.free(wd);
        try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .down, expert, i, hid, wd);
        const p = try self.matmulHost(act_f, wd, i, hid);
        defer _ = mlx.mlx_array_free(p);
        try self.crossInto(act_q, p, cw);
        return self.effectiveRows(m);
    }

    fn gramLazy(self: *RowsHessians, a: mlx.mlx_array) !mlx.mlx_array {
        var at = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(at);
        try mlx.check(mlx.mlx_transpose(&at, a, self.s));
        var g = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(g);
        try mlx.check(mlx.mlx_matmul(&g, at, a, self.s));
        return g;
    }

    fn gram(self: *RowsHessians, a: mlx.mlx_array, out: []f32) !void {
        const g = try self.gramLazy(a);
        defer _ = mlx.mlx_array_free(g);
        try evalWaited(g);
        const data = mlx.mlx_array_data_float32(g) orelse return error.HessianBadShape;
        @memcpy(out, data[0..out.len]);
    }

    fn gateUp(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (out.len != self.geom.hidden * self.geom.hidden) return error.HessianBadShape;
        const m = self.starts[expert + 1] - self.starts[expert];
        if (m == 0) return 0;
        const rows = try self.routedRows(expert);
        defer _ = mlx.mlx_array_free(rows);
        const g0 = try self.gramLazy(rows);
        const g = try self.scaleGramLazy(g0, m);
        defer _ = mlx.mlx_array_free(g);
        try evalWaited(g);
        const data = mlx.mlx_array_data_float32(g) orelse return error.HessianBadShape;
        @memcpy(out, data[0..out.len]);
        return self.effectiveRows(m);
    }

    fn projected(self: *RowsHessians, rows: mlx.mlx_array, expert: usize, role: source.ProjRole) !mlx.mlx_array {
        const h = self.geom.hidden;
        const i = self.geom.inter;
        const w = try self.allocator.alloc(f32, h * i);
        defer self.allocator.free(w);
        try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, role, expert, h, i, w);
        const wa = mlx.mlx_array_new_data(w.ptr, &[_]c_int{ @intCast(h), @intCast(i) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wa);
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, rows, wa, self.s));
        return y;
    }

    fn downGramBf16(self: *RowsHessians, expert: usize, wg_bf16: []const u16, wu_bf16: []const u16, total_rows: usize) !mlx.mlx_array {
        const h_dim = self.geom.hidden;
        const i_dim = self.geom.inter;
        const rows = try self.routedRowsRaw(self.x, expert);
        defer _ = mlx.mlx_array_free(rows);
        const wg = mlx.mlx_array_new_data(wg_bf16.ptr, &[_]c_int{ @intCast(h_dim), @intCast(i_dim) }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(wg);
        const wu = mlx.mlx_array_new_data(wu_bf16.ptr, &[_]c_int{ @intCast(h_dim), @intCast(i_dim) }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(wu);
        var g_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_bf);
        try mlx.check(mlx.mlx_matmul(&g_bf, rows, wg, self.s));
        var u_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_bf);
        try mlx.check(mlx.mlx_matmul(&u_bf, rows, wu, self.s));
        var g_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_f);
        try mlx.check(mlx.mlx_astype(&g_f, g_bf, .float32, self.s));
        var u_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_f);
        try mlx.check(mlx.mlx_astype(&u_f, u_bf, .float32, self.s));
        const act = try self.swiglu(g_f, u_f);
        defer _ = mlx.mlx_array_free(act);
        const gr = try self.gramLazy(act);
        return self.scaleGramLazy(gr, total_rows);
    }

    fn down(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self = downOf(ctx);
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (out.len != self.geom.inter * self.geom.inter) return error.HessianBadShape;
        const m = self.starts[expert + 1] - self.starts[expert];
        if (m == 0) return 0;
        if (self.useBf16Down()) {
            const h_dim = self.geom.hidden;
            const i_dim = self.geom.inter;
            const w_bf16 = try self.allocator.alloc(u16, 2 * h_dim * i_dim);
            defer self.allocator.free(w_bf16);
            try self.src.readExpertPublicBf16(self.allocator, self.layer, self.mtp, .gate, expert, h_dim, i_dim, w_bf16[0 .. h_dim * i_dim]);
            try self.src.readExpertPublicBf16(self.allocator, self.layer, self.mtp, .up, expert, h_dim, i_dim, w_bf16[h_dim * i_dim ..]);
            const gr = try self.downGramBf16(expert, w_bf16[0 .. h_dim * i_dim], w_bf16[h_dim * i_dim ..], m);
            defer _ = mlx.mlx_array_free(gr);
            try evalWaited(gr);
            const data = mlx.mlx_array_data_float32(gr) orelse return error.HessianBadShape;
            @memcpy(out, data[0..out.len]);
            return self.effectiveRows(m);
        }
        const rows = try self.routedRows(expert);
        defer _ = mlx.mlx_array_free(rows);
        const g = try self.projected(rows, expert, .gate);
        defer _ = mlx.mlx_array_free(g);
        const u = try self.projected(rows, expert, .up);
        defer _ = mlx.mlx_array_free(u);
        const act = try self.swiglu(g, u);
        defer _ = mlx.mlx_array_free(act);
        const gr0 = try self.gramLazy(act);
        const gr = try self.scaleGramLazy(gr0, m);
        defer _ = mlx.mlx_array_free(gr);
        try evalWaited(gr);
        const data = mlx.mlx_array_data_float32(gr) orelse return error.HessianBadShape;
        @memcpy(out, data[0..out.len]);
        return self.effectiveRows(m);
    }

    fn evalBatch(arrs: []const mlx.mlx_array) !void {
        if (arrs.len == 0) return;
        const t0 = stages_mod.nowNs();
        defer stages_mod.waitedSince(t0);
        const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }

    fn scaleGramLazy(self: *RowsHessians, g: mlx.mlx_array, total_rows: usize) !mlx.mlx_array {
        if (self.max_rows == 0 or total_rows <= self.max_rows) return g;
        errdefer _ = mlx.mlx_array_free(g);
        const scale: f32 = @as(f32, @floatFromInt(total_rows)) / @as(f32, @floatFromInt(self.max_rows));
        const sc = mlx.mlx_array_new_float(scale);
        defer _ = mlx.mlx_array_free(sc);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, g, sc, self.s));
        _ = mlx.mlx_array_free(g);
        return out;
    }

    fn copyGramsParallel(grams: []const mlx.mlx_array, valid: []const usize, outs: []f32, stride: usize) !void {
        const nv = grams.len;
        if (nv == 0) return;
        const Ctx = struct {
            grams: []const mlx.mlx_array,
            valid: []const usize,
            outs: []f32,
            stride: usize,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                while (true) {
                    const k = self.next.fetchAdd(1, .monotonic);
                    if (k >= self.grams.len) return;
                    const data = mlx.mlx_array_data_float32(self.grams[k]) orelse {
                        self.failed.store(true, .monotonic);
                        return;
                    };
                    const b = self.valid[k];
                    @memcpy(self.outs[b * self.stride ..][0..self.stride], data[0..self.stride]);
                }
            }
        };
        var ctx = Ctx{ .grams = grams, .valid = valid, .outs = outs, .stride = stride };
        const n_workers = @min(nv, 8);
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        while (spawned + 1 < n_workers) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
        }
        ctx.run();
        for (threads[0..spawned]) |th| th.join();
        if (ctx.failed.load(.monotonic)) return error.HessianBadShape;
    }

    fn batchGateUp(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const n = self.geom.hidden;
        const stride = n * n;
        if (rows_out.len != experts.len or outs.len != experts.len * stride) return error.HessianBadShape;
        for (experts) |e| if (e >= self.geom.experts) return error.HessianExpertOutOfRange;
        const grams = try self.allocator.alloc(mlx.mlx_array, experts.len);
        defer self.allocator.free(grams);
        const valid = try self.allocator.alloc(usize, experts.len);
        defer self.allocator.free(valid);
        var nv: usize = 0;
        defer {
            for (0..nv) |k| _ = mlx.mlx_array_free(grams[k]);
        }
        for (experts, 0..) |e, b| {
            const m = self.starts[e + 1] - self.starts[e];
            rows_out[b] = self.effectiveRows(m);
            if (m == 0) continue;
            const rows = try self.routedRows(e);
            defer _ = mlx.mlx_array_free(rows);
            const g = try self.gramLazy(rows);
            grams[nv] = try self.scaleGramLazy(g, m);
            valid[nv] = b;
            nv += 1;
        }
        try evalBatch(grams[0..nv]);
        try copyGramsParallel(grams[0..nv], valid[0..nv], outs, stride);
    }

    fn batchDown(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self = downOf(ctx);
        const h_dim = self.geom.hidden;
        const i_dim = self.geom.inter;
        const stride = i_dim * i_dim;
        const n_exp = experts.len;
        if (rows_out.len != n_exp or outs.len != n_exp * stride) return error.HessianBadShape;
        for (experts) |e| if (e >= self.geom.experts) return error.HessianExpertOutOfRange;
        const flags = try self.allocator.alloc(bool, n_exp);
        defer self.allocator.free(flags);
        var any_active = false;
        for (experts, 0..) |e, b| {
            const m = self.starts[e + 1] - self.starts[e];
            rows_out[b] = self.effectiveRows(m);
            flags[b] = m > 0;
            if (m > 0) any_active = true;
        }
        if (!any_active) return;
        const errs = try self.allocator.alloc(?anyerror, n_exp);
        defer self.allocator.free(errs);
        @memset(errs, null);
        if (self.useBf16Down()) {
            // MXFP4 (e2m1 + e8m0) is 100% bit-exact in BF16 (7 mantissa bits + 8-bit exp): halves host->GPU copy and uses BF16 NAX.
            const w_bf16 = try self.allocator.alloc(u16, n_exp * 2 * h_dim * i_dim);
            defer self.allocator.free(w_bf16);
            const Bf16Ctx = struct {
                self: *RowsHessians,
                experts: []const u32,
                flags: []const bool,
                w_bf16: []u16,
                errs: []?anyerror,
                next: std.atomic.Value(usize) = .init(0),
                failed: std.atomic.Value(bool) = .init(false),
                fn run(c: *@This()) void {
                    const hd = c.self.geom.hidden;
                    const id = c.self.geom.inter;
                    while (true) {
                        const b = c.next.fetchAdd(1, .monotonic);
                        if (b >= c.experts.len) return;
                        if (!c.flags[b] or c.failed.load(.monotonic)) continue;
                        const base = b * 2 * hd * id;
                        for ([_]source.ProjRole{ .gate, .up }, 0..) |role, side| {
                            const dst = c.w_bf16[base + side * hd * id ..][0 .. hd * id];
                            c.self.src.readExpertPublicBf16(c.self.allocator, c.self.layer, c.self.mtp, role, c.experts[b], hd, id, dst) catch |err| {
                                c.errs[b] = err;
                                c.failed.store(true, .monotonic);
                                return;
                            };
                        }
                    }
                }
            };
            var bctx = Bf16Ctx{ .self = self, .experts = experts, .flags = flags, .w_bf16 = w_bf16, .errs = errs };
            const n_workers = @min(n_exp, 16);
            var threads: [16]std.Thread = undefined;
            var spawned: usize = 0;
            while (spawned + 1 < n_workers) : (spawned += 1) {
                threads[spawned] = std.Thread.spawn(.{}, Bf16Ctx.run, .{&bctx}) catch break;
            }
            bctx.run();
            for (threads[0..spawned]) |th| th.join();
            for (errs) |maybe_e| if (maybe_e) |e| return e;

            const grams = try self.allocator.alloc(mlx.mlx_array, n_exp);
            defer self.allocator.free(grams);
            const valid = try self.allocator.alloc(usize, n_exp);
            defer self.allocator.free(valid);
            var nv: usize = 0;
            defer {
                for (0..nv) |k| _ = mlx.mlx_array_free(grams[k]);
            }
            for (experts, 0..) |e, b| {
                if (!flags[b]) continue;
                const m = self.starts[e + 1] - self.starts[e];
                const base = b * 2 * h_dim * i_dim;
                grams[nv] = try self.downGramBf16(e, w_bf16[base .. base + h_dim * i_dim], w_bf16[base + h_dim * i_dim .. base + 2 * h_dim * i_dim], m);
                valid[nv] = b;
                nv += 1;
            }
            try evalBatch(grams[0..nv]);
            try copyGramsParallel(grams[0..nv], valid[0..nv], outs, stride);
            return;
        }
        // Pre-read & dequantize all gate+up weights for the batch across a bounded 16-thread pool.
        const w_all = try self.allocator.alloc(f32, n_exp * 2 * h_dim * i_dim);
        defer self.allocator.free(w_all);
        const DeqCtx = struct {
            self: *RowsHessians,
            experts: []const u32,
            flags: []const bool,
            w_all: []f32,
            errs: []?anyerror,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),
            fn run(c: *@This()) void {
                const hd = c.self.geom.hidden;
                const id = c.self.geom.inter;
                while (true) {
                    const b = c.next.fetchAdd(1, .monotonic);
                    if (b >= c.experts.len) return;
                    if (!c.flags[b] or c.failed.load(.monotonic)) continue;
                    const base = b * 2 * hd * id;
                    c.self.src.readExpertPublic(c.self.allocator, c.self.arch, c.self.layer, c.self.mtp, .gate, c.experts[b], hd, id, c.w_all[base .. base + hd * id]) catch |err| {
                        c.errs[b] = err;
                        c.failed.store(true, .monotonic);
                        return;
                    };
                    c.self.src.readExpertPublic(c.self.allocator, c.self.arch, c.self.layer, c.self.mtp, .up, c.experts[b], hd, id, c.w_all[base + hd * id .. base + 2 * hd * id]) catch |err| {
                        c.errs[b] = err;
                        c.failed.store(true, .monotonic);
                        return;
                    };
                }
            }
        };
        var dctx = DeqCtx{ .self = self, .experts = experts, .flags = flags, .w_all = w_all, .errs = errs };
        const n_workers = @min(n_exp, 16);
        var threads: [16]std.Thread = undefined;
        var spawned: usize = 0;
        while (spawned + 1 < n_workers) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, DeqCtx.run, .{&dctx}) catch break;
        }
        dctx.run();
        for (threads[0..spawned]) |th| th.join();
        for (errs) |maybe_e| if (maybe_e) |e| return e;

        const grams = try self.allocator.alloc(mlx.mlx_array, n_exp);
        defer self.allocator.free(grams);
        const valid = try self.allocator.alloc(usize, n_exp);
        defer self.allocator.free(valid);
        var nv: usize = 0;
        defer {
            for (0..nv) |k| _ = mlx.mlx_array_free(grams[k]);
        }
        for (experts, 0..) |e, b| {
            if (!flags[b]) continue;
            const m = self.starts[e + 1] - self.starts[e];
            const rows = try self.routedRows(e);
            defer _ = mlx.mlx_array_free(rows);
            const base = b * 2 * h_dim * i_dim;
            const g = try self.matmulHost(rows, w_all[base .. base + h_dim * i_dim], h_dim, i_dim);
            defer _ = mlx.mlx_array_free(g);
            const u = try self.matmulHost(rows, w_all[base + h_dim * i_dim .. base + 2 * h_dim * i_dim], h_dim, i_dim);
            defer _ = mlx.mlx_array_free(u);
            const act = try self.swiglu(g, u);
            defer _ = mlx.mlx_array_free(act);
            const gr = try self.gramLazy(act);
            grams[nv] = try self.scaleGramLazy(gr, m);
            valid[nv] = b;
            nv += 1;
        }
        try evalBatch(grams[0..nv]);
        try copyGramsParallel(grams[0..nv], valid[0..nv], outs, stride);
    }
};

fn evalWaited(a: mlx.mlx_array) !void {
    const t0 = stages_mod.nowNs();
    defer stages_mod.waitedSince(t0);
    try mlx.check(mlx.mlx_array_eval(a));
}

fn expectGramClose(want: []const f64, got: []const f32, n: usize) !void {
    for (0..n) |i| for (0..n) |j| {
        const scale = @sqrt(want[i * n + i] * want[j * n + j]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want[i * n + j])), got[i * n + j], 4e-3 * @as(f32, @floatCast(scale)) + 1e-6);
    };
}

test "hessians: per-expert gate/up and down Hessians match a naive sum over the routed rows" {
    const t = std.testing;
    const io = t.io;
    const E = convert.tiny.experts;
    const H = convert.tiny.hidden;
    const I = convert.tiny.inter;
    const topk = 2;
    const n_rows = 150;
    var prng = std.Random.DefaultPrng.init(91);
    const r = prng.random();

    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try convert.tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const x = try t.allocator.alloc(f32, n_rows * H);
    defer t.allocator.free(x);
    for (x) |*v| v.* = r.floatNorm(f32);
    var ids: [n_rows * topk]i32 = undefined;
    for (0..n_rows) |row| {
        const a = r.intRangeLessThan(i32, 0, E - 1);
        ids[row * topk] = a;
        ids[row * topk + 1] = a + 1;
    }
    const xa = mlx.mlx_array_new_data(x.ptr, &[_]c_int{ n_rows, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);

    var rows = try RowsHessians.init(t.allocator, mlx.gpuStream(), &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xa, &ids, topk);
    defer rows.deinit();
    const hs = rows.hessianSource();

    const wg = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wg);
    const wu = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wu);
    const got_gu = try t.allocator.alloc(f32, H * H);
    defer t.allocator.free(got_gu);
    const got_dn = try t.allocator.alloc(f32, I * I);
    defer t.allocator.free(got_dn);
    for (0..E) |e| {
        var want_gu = try t.allocator.alloc(f64, H * H);
        defer t.allocator.free(want_gu);
        var want_dn = try t.allocator.alloc(f64, I * I);
        defer t.allocator.free(want_dn);
        @memset(want_gu, 0);
        @memset(want_dn, 0);
        try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, e, H, I, wg);
        try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, e, H, I, wu);
        var count: u64 = 0;
        for (0..n_rows) |row| {
            var hit = false;
            for (0..topk) |j| if (ids[row * topk + j] == @as(i32, @intCast(e))) {
                hit = true;
            };
            if (!hit) continue;
            count += 1;
            const xr = x[row * H ..][0..H];
            for (0..H) |i| for (0..H) |j| {
                want_gu[i * H + j] += @as(f64, xr[i]) * xr[j];
            };
            var act: [I]f64 = undefined;
            for (0..I) |j| {
                var g: f64 = 0;
                var u: f64 = 0;
                for (0..H) |h| {
                    g += @as(f64, xr[h]) * wg[h * I + j];
                    u += @as(f64, xr[h]) * wu[h * I + j];
                }
                act[j] = g / (1.0 + @exp(-g)) * u;
            }
            for (0..I) |i| for (0..I) |j| {
                want_dn[i * I + j] += act[i] * act[j];
            };
        }
        try t.expectEqual(count, try hs.gate_up(hs.ctx, e, got_gu));
        try t.expectEqual(count, try hs.down(hs.ctx, e, got_dn));
        try expectGramClose(want_gu, got_gu, H);
        try expectGramClose(want_dn, got_dn, I);
    }
}

test "hessians: a down Hessian at Flash-Next geometry over a ragged row count is finite and matches a naive sum" {
    const t = std.testing;
    const io = t.io;
    const E = 2;
    const H = 2560;
    const I = 640;
    const topk = 2;
    const n_rows = 292;
    var prng = std.Random.DefaultPrng.init(92);
    const r = prng.random();

    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try convert.tiny.writeSourceDims(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers", E, H, I);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const x = try t.allocator.alloc(f32, n_rows * H);
    defer t.allocator.free(x);
    for (x) |*v| v.* = r.floatNorm(f32);
    var ids: [n_rows * topk]i32 = undefined;
    for (0..n_rows) |row| {
        ids[row * topk] = 0;
        ids[row * topk + 1] = 1;
    }
    const xa = mlx.mlx_array_new_data(x.ptr, &[_]c_int{ n_rows, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);
    var rows = try RowsHessians.init(t.allocator, mlx.gpuStream(), &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xa, &ids, topk);
    defer rows.deinit();
    const hs = rows.hessianSource();

    const wg = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wg);
    const wu = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wu);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, H, I, wg);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, 0, H, I, wu);
    const want = try t.allocator.alloc(f64, I * I);
    defer t.allocator.free(want);
    @memset(want, 0);
    const n_workers: usize = 8;
    const n_lanes: usize = 8;
    comptime std.debug.assert(I % n_lanes == 0);
    var want_locals: [n_workers]?[]f64 = @splat(null);
    var locals_made: usize = 0;
    defer for (want_locals[0..locals_made]) |wl| if (wl) |buf| std.heap.page_allocator.free(buf);
    var threads: [n_workers]std.Thread = undefined;
    var spawned: usize = 0;
    const Worker = struct {
        fn run(
            comptime h_dim: usize,
            comptime i_dim: usize,
            x_in: []const f32,
            wg_in: []const f32,
            wu_in: []const f32,
            want_local: []f64,
            row_start: usize,
            row_end: usize,
        ) void {
            for (row_start..row_end) |row| {
                const xr = x_in[row * h_dim ..][0..h_dim];
                var g_arr: [i_dim]f64 = @splat(0);
                var u_arr: [i_dim]f64 = @splat(0);
                for (0..h_dim) |h| {
                    const xh: f64 = @as(f64, xr[h]);
                    const xh_vec: @Vector(n_lanes, f64) = @splat(xh);
                    const wg_row = wg_in[h * i_dim ..][0..i_dim];
                    const wu_row = wu_in[h * i_dim ..][0..i_dim];
                    var j: usize = 0;
                    while (j < i_dim) : (j += n_lanes) {
                        const gv: @Vector(n_lanes, f64) = g_arr[j..][0..n_lanes].*;
                        const uv: @Vector(n_lanes, f64) = u_arr[j..][0..n_lanes].*;
                        const wgv32: @Vector(n_lanes, f32) = wg_row[j..][0..n_lanes].*;
                        const wuv32: @Vector(n_lanes, f32) = wu_row[j..][0..n_lanes].*;
                        const wgv: @Vector(n_lanes, f64) = wgv32;
                        const wuv: @Vector(n_lanes, f64) = wuv32;
                        g_arr[j..][0..n_lanes].* = gv + xh_vec * wgv;
                        u_arr[j..][0..n_lanes].* = uv + xh_vec * wuv;
                    }
                }
                var act: [i_dim]f64 = undefined;
                for (0..i_dim) |j| {
                    const g = g_arr[j];
                    act[j] = g / (1.0 + @exp(-g)) * u_arr[j];
                }
                for (0..i_dim) |i| {
                    const ai: f64 = act[i];
                    const ai_vec: @Vector(n_lanes, f64) = @splat(ai);
                    var j: usize = 0;
                    while (j < i_dim) : (j += n_lanes) {
                        const wv: @Vector(n_lanes, f64) = want_local[i * i_dim + j ..][0..n_lanes].*;
                        const av: @Vector(n_lanes, f64) = act[j..][0..n_lanes].*;
                        want_local[i * i_dim + j ..][0..n_lanes].* = wv + ai_vec * av;
                    }
                }
            }
        }
    };
    for (0..n_workers) |w| {
        const want_local = try std.heap.page_allocator.alloc(f64, I * I);
        @memset(want_local, 0);
        want_locals[w] = want_local;
        locals_made += 1;
    }
    for (0..n_workers - 1) |w| {
        const row_start = w * n_rows / n_workers;
        const row_end = (w + 1) * n_rows / n_workers;
        if (row_start == row_end) continue;
        const want_local = want_locals[w].?;
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ H, I, x, wg, wu, want_local, row_start, row_end }) catch {
            Worker.run(H, I, x, wg, wu, want_local, row_start, row_end);
            continue;
        };
        spawned += 1;
    }
    {
        const w = n_workers - 1;
        const row_start = w * n_rows / n_workers;
        const row_end = (w + 1) * n_rows / n_workers;
        if (row_start != row_end) {
            Worker.run(H, I, x, wg, wu, want_locals[w].?, row_start, row_end);
        }
    }
    for (threads[0..spawned]) |th| th.join();
    for (0..n_workers) |w| {
        if (want_locals[w]) |want_local| {
            for (0..I * I) |k| want[k] += want_local[k];
        }
    }
    const got = try t.allocator.alloc(f32, I * I);
    defer t.allocator.free(got);
    try t.expectEqual(@as(u64, n_rows), try hs.down(hs.ctx, 0, got));
    for (got) |v| try t.expect(std.math.isFinite(v));
    try expectGramClose(want, got, I);
}

test "hessians: post-SiLU clamping differs from pre-SiLU clamping and matches Step-5 min(silu(g), limit) * clamp(u, -limit, limit)" {
    const t = std.testing;
    const s = mlx.gpuStream();
    // Choose g = [7.2, -2.0, 20.0, 0.5] and u = [10.0, -9.0, 2.0, 3.0] with limit = 7.0:
    // At g = 7.2: pre-SiLU gives silu(7.0) = 6.9936; post-SiLU gives min(silu(7.2), 7.0) = 7.0!
    const g_vals = [_]f32{ 7.2, -2.0, 20.0, 0.5 };
    const u_vals = [_]f32{ 10.0, -9.0, 2.0, 3.0 };
    const ga = mlx.mlx_array_new_data(&g_vals, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ga);
    const ua = mlx.mlx_array_new_data(&u_vals, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ua);

    var rh = RowsHessians{
        .allocator = t.allocator,
        .s = s,
        .src = undefined,
        .layer = 3,
        .mtp = false,
        .geom = .{ .experts = 1, .hidden = 4, .inter = 4 },
        .x = ga,
        .starts = &.{},
        .order = &.{},
        .arch = .step5_vl,
        .limit = 7.0,
        .post_silu_clamp = true,
    };
    const act_post = try rh.swiglu(ga, ua);
    defer _ = mlx.mlx_array_free(act_post);
    try mlx.check(mlx.mlx_array_eval(act_post));
    const got_post = (mlx.mlx_array_data_float32(act_post) orelse return error.TestUnexpectedResult)[0..4];

    rh.post_silu_clamp = false;
    const act_pre = try rh.swiglu(ga, ua);
    defer _ = mlx.mlx_array_free(act_pre);
    try mlx.check(mlx.mlx_array_eval(act_pre));
    const got_pre = (mlx.mlx_array_data_float32(act_pre) orelse return error.TestUnexpectedResult)[0..4];

    for (g_vals, u_vals, got_post, got_pre) |gv, uv, pv, qv| {
        const u_c = std.math.clamp(uv, -7.0, 7.0);
        const want_post = @min(gv / (1.0 + @exp(-gv)), @as(f32, 7.0)) * u_c;
        const g_c = @min(gv, @as(f32, 7.0));
        const want_pre = (g_c / (1.0 + @exp(-g_c))) * u_c;
        try t.expectApproxEqAbs(want_post, pv, 1e-4);
        try t.expectApproxEqAbs(want_pre, qv, 1e-4);
    }
    // Index 0 (g=7.2, u=10.0) distinguishes post-SiLU (7.0 * 7.0 = 49.0) from pre-SiLU (silu(7.0) * 7.0 ~ 48.955).
    try t.expect(@abs(got_post[0] - got_pre[0]) > 0.03);
}

test "hessians: ensureTf32Off enforces MLX_ENABLE_TF32=0 and refuses latched TF32" {
    const t = std.testing;
    const saved = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        cacheTf32ForTest(null);
        if (saved) |v| {
            _ = setenv("MLX_ENABLE_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("MLX_ENABLE_TF32");
    }

    // Explicit non-zero MLX_ENABLE_TF32 is refused before touching the GPU.
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    try t.expectError(error.EncoderNeedsTf32Off, ensureTf32Off());

    // Unset MLX_ENABLE_TF32 is normalized to "0" and succeeds when MLX is not latched to TF32.
    _ = unsetenv("MLX_ENABLE_TF32");
    cacheTf32ForTest(false);
    try ensureTf32Off();
    try t.expectEqualStrings("0", std.mem.span(std.c.getenv("MLX_ENABLE_TF32").?));

    // Process where MLX already read TF32=1 before env normalization is refused cleanly.
    cacheTf32ForTest(true);
    try t.expectError(error.EncoderTf32AlreadyRead, ensureTf32Off());
}

test "hessians: allowTf32 and enforceTf32Off treat unset, empty, 0, false as disabled" {
    const t = std.testing;
    const saved_allow = if (std.c.getenv("SUSHI_ENCODER_ALLOW_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    const saved_tf32 = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        cacheTf32ForTest(null);
        if (saved_allow) |v| {
            _ = setenv("SUSHI_ENCODER_ALLOW_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("SUSHI_ENCODER_ALLOW_TF32");
        if (saved_tf32) |v| {
            _ = setenv("MLX_ENABLE_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("MLX_ENABLE_TF32");
    }

    _ = unsetenv("MLX_ENABLE_TF32");
    cacheTf32ForTest(true);

    // Unset, "", "0", "false" must all disable allowTf32 and enforce ensureTf32Off (rejecting latched TF32).
    _ = unsetenv("SUSHI_ENCODER_ALLOW_TF32");
    try t.expect(!allowTf32());
    try t.expectError(error.EncoderTf32AlreadyRead, enforceTf32Off());

    for ([_][:0]const u8{ "", "0", "false" }) |val| {
        _ = setenv("SUSHI_ENCODER_ALLOW_TF32", val, 1);
        try t.expect(!allowTf32());
        try t.expectError(error.EncoderTf32AlreadyRead, enforceTf32Off());
    }

    // "1" enables allowTf32 and bypasses ensureTf32Off.
    _ = setenv("SUSHI_ENCODER_ALLOW_TF32", "1", 1);
    try t.expect(allowTf32());
    try enforceTf32Off();
}

test "hessians: batchGateUp/batchDown validate bounds, skip alloc on zero-routed, propagate errors, cap effective rows, and match down() in BF16" {
    const t = std.testing;
    const io = t.io;
    const pack_mod = @import("pack.zig");
    const s = mlx.gpuStream();
    const E: usize = 2;
    const H: usize = 32;
    const I: usize = 32;
    const n_rows: usize = 100;

    // Build a tiny DSV41 MXFP4 safetensors source with expert 0 & 1 w1/w3.
    var prng = std.Random.DefaultPrng.init(0x1054_BF16);
    const r = prng.random();
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    {
        var b = pack_mod.ShardBuilder.init(t.allocator);
        defer b.deinit();
        var w_bufs: [4][I * (H / 2)]u8 = undefined;
        var s_bufs: [4][I * (H / 32)]u8 = undefined;
        const keys = [_][2][]const u8{
            .{ "layers.0.ffn.experts.0.w1.weight", "layers.0.ffn.experts.0.w1.scale" },
            .{ "layers.0.ffn.experts.0.w3.weight", "layers.0.ffn.experts.0.w3.scale" },
            .{ "layers.0.ffn.experts.1.w1.weight", "layers.0.ffn.experts.1.w1.scale" },
            .{ "layers.0.ffn.experts.1.w3.weight", "layers.0.ffn.experts.1.w3.scale" },
        };
        for (0..4) |k| {
            for (&w_bufs[k]) |*v| v.* = r.int(u8);
            for (&s_bufs[k]) |*v| v.* = @intCast(124 + (r.int(u8) % 6));
            try b.add(keys[k][0], "I8", &.{ I, H / 2 }, &w_bufs[k]);
            try b.add(keys[k][1], "F8_E8M0", &.{ I, H / 32 }, &s_bufs[k]);
        }
        try b.flush(io, src_dir.dir, "model.safetensors", &.{});
    }
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    // BF16 activations: all 100 rows routed to expert 0; expert 1 has 0 routed rows.
    const x_bf16 = try t.allocator.alloc(u16, n_rows * H);
    defer t.allocator.free(x_bf16);
    for (x_bf16) |*v| {
        const f: f32 = r.floatNorm(f32) * 0.5;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const xa = mlx.mlx_array_new_data(x_bf16.ptr, &[_]c_int{ @intCast(n_rows), @intCast(H) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(xa);
    var ids: [n_rows]i32 = @splat(0);

    var rh = try RowsHessians.init(t.allocator, s, &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xa, &ids, 1);
    defer rh.deinit();
    rh.arch = .deepseek_v41;
    rh.allow_tf32 = true;
    const hs = rh.hessianSource();

    // 1. Bounds checks return errors instead of panicking.
    var short_out: [H * H - 1]f32 = undefined;
    var ok_out: [2 * H * H]f32 = undefined;
    var rows_out: [2]u64 = undefined;
    var short_rows: [1]u64 = undefined;
    try t.expectError(error.HessianBadShape, hs.batch_gate_up.?(hs.ctx, &.{0}, &short_out, short_rows[0..1]));
    try t.expectError(error.HessianBadShape, hs.batch_gate_up.?(hs.ctx, &.{ 0, 1 }, &ok_out, short_rows[0..1]));
    try t.expectError(error.HessianExpertOutOfRange, hs.batch_gate_up.?(hs.ctx, &.{ 0, E }, &ok_out, &rows_out));
    try t.expectError(error.HessianBadShape, hs.batch_down.?(hs.ctx, &.{0}, &short_out, short_rows[0..1]));
    try t.expectError(error.HessianBadShape, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &ok_out, short_rows[0..1]));
    try t.expectError(error.HessianExpertOutOfRange, hs.batch_down.?(hs.ctx, &.{ 0, E }, &ok_out, &rows_out));
    try t.expectError(error.HessianExpertOutOfRange, hs.gate_up(hs.ctx, E, ok_out[0 .. H * H]));
    try t.expectError(error.HessianExpertOutOfRange, hs.down(hs.ctx, E, ok_out[0 .. I * I]));

    // 2. All-unrouted batchDown returns early with rows_out == 0.
    try hs.batch_down.?(hs.ctx, &.{1}, ok_out[0 .. I * I], short_rows[0..1]);
    try t.expectEqual(@as(u64, 0), short_rows[0]);

    // 3. BF16 parity: single-expert down() matches batchDown() identically.
    var single_d: [I * I]f32 = undefined;
    var batch_d: [2 * I * I]f32 = @splat(0);
    const single_rows = try hs.down(hs.ctx, 0, &single_d);
    try hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out);
    try t.expectEqual(@as(u64, n_rows), single_rows);
    try t.expectEqual(@as(u64, n_rows), rows_out[0]);
    try t.expectEqual(@as(u64, 0), rows_out[1]);
    try t.expectEqualSlices(f32, &single_d, batch_d[0 .. I * I]);

    // 4. max_rows caps returned effective sample count to min(m, max_rows) while scaling Gram identically.
    rh.max_rows = 16;
    var single_gu: [H * H]f32 = undefined;
    var batch_gu: [2 * H * H]f32 = @splat(0);
    const eff_gu = try hs.gate_up(hs.ctx, 0, &single_gu);
    try hs.batch_gate_up.?(hs.ctx, &.{ 0, 1 }, &batch_gu, &rows_out);
    try t.expectEqual(@as(u64, 16), eff_gu);
    try t.expectEqual(@as(u64, 16), rows_out[0]);
    try t.expectEqual(@as(u64, 0), rows_out[1]);
    try t.expectEqualSlices(f32, &single_gu, batch_gu[0 .. H * H]);

    const eff_d = try hs.down(hs.ctx, 0, &single_d);
    try hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out);
    try t.expectEqual(@as(u64, 16), eff_d);
    try t.expectEqual(@as(u64, 16), rows_out[0]);
    try t.expectEqualSlices(f32, &single_d, batch_d[0 .. I * I]);

    // 5. Worker error propagation: missing tensor surfaces MissingTensor verbatim, not HessianBadShape.
    rh.layer = 99;
    try t.expectError(error.MissingTensor, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out));
    rh.allow_tf32 = false;
    try t.expectError(error.MissingTensor, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out));
}
