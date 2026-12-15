const std = @import("std");
const builtin = @import("builtin");
const convert = @import("convert.zig");
const metal_ctx = @import("metal_ctx.zig");
const metal_ops = @import("metal_ops.zig");
const metal_search = @import("metal_search.zig");
const source = @import("source.zig");
const stages_mod = @import("stages.zig");

const metal = metal_ctx.metal;

/// Returns whether `SUSHI_ENCODER_ALLOW_TF32` is explicitly enabled (unset, `""`, `"0"`, `"false"` are disabled).
/// Direct-Metal FP32 Hessians always execute in exact IEEE-754 FP32 (`MTLMathModeSafe`); on DSv41 BF16
/// captures this flag also opts into the MXFP4->BF16 down-projection fast path.
pub fn allowTf32() bool {
    return metal_search.envEnabled("SUSHI_ENCODER_ALLOW_TF32");
}

pub const Error = error{
    HessianBadShape,
    HessianExpertOutOfRange,
} || metal_ops.Error || std.mem.Allocator.Error;

pub const RowsHessians = struct {
    allocator: std.mem.Allocator,
    ctx: *metal_ctx.Ctx,
    src: *const source.SafetensorsSource,
    layer: u32,
    mtp: bool,
    geom: convert.Geometry,
    x: metal_ops.MatrixView,
    /// The same tokens' rows on the BF16 path, for the compensated target (`target.zig`); routing stays `x`'s.
    xf: ?metal_ops.MatrixView = null,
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
    allow_bf16_down: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        src: *const source.SafetensorsSource,
        layer: u32,
        mtp: bool,
        geom: convert.Geometry,
        x: metal_ops.MatrixView,
        ids: []const i32,
        topk: usize,
    ) !RowsHessians {
        if (x.cols != geom.hidden or topk == 0 or ids.len != x.rows * topk) return error.HessianBadShape;
        const ctx = try metal_ctx.default();
        const allow_bf16 = !builtin.is_test and allowTf32();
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
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .src = src,
            .layer = layer,
            .mtp = mtp,
            .geom = geom,
            .x = x,
            .starts = starts,
            .order = order,
            .max_rows = max_rows,
            .allow_bf16_down = allow_bf16,
        };
    }

    pub fn deinit(self: *RowsHessians) void {
        self.allocator.free(self.starts);
        self.allocator.free(self.order);
    }

    pub fn hessianSource(self: *RowsHessians) convert.HessianSource {
        if (self.xf != null) return .{ .ctx = self, .gate_up = gateUp, .down = down, .gate_up_target = gateUpTarget, .down_target = downTarget };
        return .{ .ctx = self, .gate_up = gateUp, .down = down, .batch_gate_up = batchGateUp, .batch_down = batchDown };
    }

    fn effectiveRows(self: *const RowsHessians, total_rows: usize) u64 {
        return if (self.max_rows > 0) @min(total_rows, self.max_rows) else total_rows;
    }

    fn gramScale(self: *const RowsHessians, total_rows: usize) f32 {
        if (self.max_rows == 0 or total_rows <= self.max_rows) return 1.0;
        return @as(f32, @floatFromInt(total_rows)) / @as(f32, @floatFromInt(self.max_rows));
    }

    fn useBf16Down(self: *const RowsHessians) bool {
        return self.allow_bf16_down and self.arch == .deepseek_v41 and self.x.dtype == .bf16;
    }

    /// Writes the (possibly uniformly subsampled) routed row indices for `expert` into `dst` and returns the slice length.
    fn fillRoutedIndices(self: *const RowsHessians, expert: usize, dst: []i32) usize {
        const lo = self.starts[expert];
        const hi = self.starts[expert + 1];
        const count = hi - lo;
        if (self.max_rows > 0 and count > self.max_rows) {
            for (0..self.max_rows) |k| dst[k] = self.order[lo + (k * count) / self.max_rows];
            return self.max_rows;
        }
        @memcpy(dst[0..count], self.order[lo..hi]);
        return count;
    }

    fn downOf(ctx: *anyopaque) *RowsHessians {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        return self.down_rows orelse self;
    }

    /// Gate/up: X~'X~ into `h`, and X~'X [Wg | Wu] into `cw` ([hidden, 2 inter], each row gate then up).
    fn gateUpTarget(ctx: *anyopaque, expert: usize, h: []f32, cw: []f32) anyerror!u64 {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (h.len != hid * hid or cw.len != hid * 2 * i) return error.HessianBadShape;
        const m_total = self.starts[expert + 1] - self.starts[expert];
        if (m_total == 0) return 0;
        const eff: usize = @intCast(self.effectiveRows(m_total));
        const pipes = try metal_ops.pipelines(self.ctx);

        const idx_entry = try self.ctx.acquirePooled(eff * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. eff * @sizeOf(i32)]));
        _ = self.fillRoutedIndices(expert, idx_slice);

        const w_entry = try self.ctx.acquirePooled(hid * 2 * i * @sizeOf(f32));
        defer self.ctx.releasePooled(w_entry);
        const w_slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_entry.buf.bytes()[0 .. hid * 2 * i * @sizeOf(f32)]));
        const part = try self.allocator.alloc(f32, hid * i);
        defer self.allocator.free(part);
        for ([_]source.ProjRole{ .gate, .up }, 0..) |role, side| {
            try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, role, expert, hid, i, part);
            for (0..hid) |r| @memcpy(w_slice[r * 2 * i + side * i ..][0..i], part[r * i ..][0..i]);
        }

        const xq_entry = try self.ctx.acquirePooled(eff * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(xq_entry);
        const xf_entry = try self.ctx.acquirePooled(eff * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(xf_entry);
        const p_entry = try self.ctx.acquirePooled(eff * 2 * i * @sizeOf(f32));
        defer self.ctx.releasePooled(p_entry);
        const h_entry = try self.ctx.acquirePooled(hid * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(h_entry);
        const cw_entry = try self.ctx.acquirePooled(hid * 2 * i * @sizeOf(f32));
        defer self.ctx.releasePooled(cw_entry);

        const pass = try self.ctx.beginSecondary();
        metal_ops.encodeGatherF32(pass, pipes, self.x, idx_entry.buf, 0, xq_entry.buf, 0, eff);
        metal_ops.encodeGatherF32(pass, pipes, self.xf.?, idx_entry.buf, 0, xf_entry.buf, 0, eff);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeSyrkAta(pass, pipes, xq_entry.buf, 0, .f32, h_entry.buf, 0, eff, hid, 1.0, 0.0);
        metal_ops.encodeGemmF32(pass, pipes, .nn, xf_entry.buf, 0, w_entry.buf, 0, p_entry.buf, 0, eff, 2 * i, hid, 1.0, 0.0);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeGemmF32(pass, pipes, .tn, xq_entry.buf, 0, p_entry.buf, 0, cw_entry.buf, 0, hid, 2 * i, eff, 1.0, 0.0);
        try waitPass(pass);

        const h_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, h_entry.buf.bytes()[0 .. h.len * @sizeOf(f32)]));
        const cw_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, cw_entry.buf.bytes()[0 .. cw.len * @sizeOf(f32)]));
        @memcpy(h, h_got);
        @memcpy(cw, cw_got);
        return eff;
    }

    /// Down: over the SwiGLU activations, X~ through this expert's quantized gate/up (`gate_q`, `up_q`, public
    /// [hidden, inter]) and X through the source's; X~'X~ into `h`, X~'X Wd into `cw` ([inter, hidden]).
    fn downTarget(ctx: *anyopaque, expert: usize, gate_q: []const f32, up_q: []const f32, h: []f32, cw: []f32) anyerror!u64 {
        const self = downOf(ctx);
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (h.len != i * i or cw.len != i * hid or gate_q.len != hid * i or up_q.len != hid * i) return error.HessianBadShape;
        const m_total = self.starts[expert + 1] - self.starts[expert];
        if (m_total == 0) return 0;
        const eff: usize = @intCast(self.effectiveRows(m_total));
        const pipes = try metal_ops.pipelines(self.ctx);

        const idx_entry = try self.ctx.acquirePooled(eff * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. eff * @sizeOf(i32)]));
        _ = self.fillRoutedIndices(expert, idx_slice);

        const hi_bytes = hid * i * @sizeOf(f32);
        const gq_w = try self.ctx.acquirePooled(hi_bytes);
        defer self.ctx.releasePooled(gq_w);
        @memcpy(gq_w.buf.bytes()[0..hi_bytes], std.mem.sliceAsBytes(gate_q));
        const uq_w = try self.ctx.acquirePooled(hi_bytes);
        defer self.ctx.releasePooled(uq_w);
        @memcpy(uq_w.buf.bytes()[0..hi_bytes], std.mem.sliceAsBytes(up_q));

        const gf_w = try self.ctx.acquirePooled(hi_bytes);
        defer self.ctx.releasePooled(gf_w);
        const uf_w = try self.ctx.acquirePooled(hi_bytes);
        defer self.ctx.releasePooled(uf_w);
        const wd_w = try self.ctx.acquirePooled(hi_bytes);
        defer self.ctx.releasePooled(wd_w);
        try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .gate, expert, hid, i, @alignCast(std.mem.bytesAsSlice(f32, gf_w.buf.bytes()[0..hi_bytes])));
        try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .up, expert, hid, i, @alignCast(std.mem.bytesAsSlice(f32, uf_w.buf.bytes()[0..hi_bytes])));
        try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .down, expert, i, hid, @alignCast(std.mem.bytesAsSlice(f32, wd_w.buf.bytes()[0..hi_bytes])));

        const x_entry = try self.ctx.acquirePooled(eff * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(x_entry);
        const g_entry = try self.ctx.acquirePooled(eff * i * @sizeOf(f32));
        defer self.ctx.releasePooled(g_entry);
        const u_entry = try self.ctx.acquirePooled(eff * i * @sizeOf(f32));
        defer self.ctx.releasePooled(u_entry);
        const act_q_entry = try self.ctx.acquirePooled(eff * i * @sizeOf(f32));
        defer self.ctx.releasePooled(act_q_entry);
        const act_f_entry = try self.ctx.acquirePooled(eff * i * @sizeOf(f32));
        defer self.ctx.releasePooled(act_f_entry);
        const h_entry = try self.ctx.acquirePooled(i * i * @sizeOf(f32));
        defer self.ctx.releasePooled(h_entry);
        const cw_entry = try self.ctx.acquirePooled(i * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(cw_entry);

        const pass = try self.ctx.beginSecondary();
        // Quantized path: xq -> (gq, uq) -> act_q -> H = act_q^T act_q
        metal_ops.encodeGatherF32(pass, pipes, self.x, idx_entry.buf, 0, x_entry.buf, 0, eff);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeGemmF32(pass, pipes, .nn, x_entry.buf, 0, gq_w.buf, 0, g_entry.buf, 0, eff, i, hid, 1.0, 0.0);
        metal_ops.encodeGemmF32(pass, pipes, .nn, x_entry.buf, 0, uq_w.buf, 0, u_entry.buf, 0, eff, i, hid, 1.0, 0.0);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_q_entry.buf, 0, eff, i, self.limit, self.post_silu_clamp);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeSyrkAta(pass, pipes, act_q_entry.buf, 0, .f32, h_entry.buf, 0, eff, i, 1.0, 0.0);

        // BF16 teacher path: xf -> (gf, uf) -> act_f -> p = act_f @ wd (reuses x_entry) -> cw = act_q^T @ p
        metal_ops.encodeGatherF32(pass, pipes, self.xf.?, idx_entry.buf, 0, x_entry.buf, 0, eff);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeGemmF32(pass, pipes, .nn, x_entry.buf, 0, gf_w.buf, 0, g_entry.buf, 0, eff, i, hid, 1.0, 0.0);
        metal_ops.encodeGemmF32(pass, pipes, .nn, x_entry.buf, 0, uf_w.buf, 0, u_entry.buf, 0, eff, i, hid, 1.0, 0.0);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_f_entry.buf, 0, eff, i, self.limit, self.post_silu_clamp);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeGemmF32(pass, pipes, .nn, act_f_entry.buf, 0, wd_w.buf, 0, x_entry.buf, 0, eff, hid, i, 1.0, 0.0);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeGemmF32(pass, pipes, .tn, act_q_entry.buf, 0, x_entry.buf, 0, cw_entry.buf, 0, i, hid, eff, 1.0, 0.0);
        try waitPass(pass);

        const h_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, h_entry.buf.bytes()[0 .. h.len * @sizeOf(f32)]));
        const cw_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, cw_entry.buf.bytes()[0 .. cw.len * @sizeOf(f32)]));
        @memcpy(h, h_got);
        @memcpy(cw, cw_got);
        return eff;
    }

    fn gateUp(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const hid = self.geom.hidden;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (out.len != hid * hid) return error.HessianBadShape;
        const m_total = self.starts[expert + 1] - self.starts[expert];
        if (m_total == 0) return 0;
        const eff: usize = @intCast(self.effectiveRows(m_total));
        const pipes = try metal_ops.pipelines(self.ctx);

        const idx_entry = try self.ctx.acquirePooled(eff * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. eff * @sizeOf(i32)]));
        _ = self.fillRoutedIndices(expert, idx_slice);

        const rows_entry = try self.ctx.acquirePooled(eff * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(rows_entry);
        const gram_entry = try self.ctx.acquirePooled(hid * hid * @sizeOf(f32));
        defer self.ctx.releasePooled(gram_entry);

        const pass = try self.ctx.beginSecondary();
        metal_ops.encodeGatherF32(pass, pipes, self.x, idx_entry.buf, 0, rows_entry.buf, 0, eff);
        metal_ops.barrierIfM3(pass);
        metal_ops.encodeSyrkAta(pass, pipes, rows_entry.buf, 0, .f32, gram_entry.buf, 0, eff, hid, self.gramScale(m_total), 0.0);
        try waitPass(pass);

        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, gram_entry.buf.bytes()[0 .. out.len * @sizeOf(f32)]));
        @memcpy(out, got);
        return eff;
    }

    fn down(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self = downOf(ctx);
        const h_dim = self.geom.hidden;
        const i_dim = self.geom.inter;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (out.len != i_dim * i_dim) return error.HessianBadShape;
        const m_total = self.starts[expert + 1] - self.starts[expert];
        if (m_total == 0) return 0;
        const eff: usize = @intCast(self.effectiveRows(m_total));
        const pipes = try metal_ops.pipelines(self.ctx);

        const idx_entry = try self.ctx.acquirePooled(eff * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. eff * @sizeOf(i32)]));
        _ = self.fillRoutedIndices(expert, idx_slice);

        const g_entry = try self.ctx.acquirePooled(eff * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(g_entry);
        const u_entry = try self.ctx.acquirePooled(eff * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(u_entry);
        const act_entry = try self.ctx.acquirePooled(eff * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(act_entry);
        const gram_entry = try self.ctx.acquirePooled(i_dim * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(gram_entry);

        if (self.useBf16Down()) {
            const w_bytes = 2 * h_dim * i_dim * @sizeOf(u16);
            const w_entry = try self.ctx.acquirePooled(w_bytes);
            defer self.ctx.releasePooled(w_entry);
            const w_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, w_entry.buf.bytes()[0..w_bytes]));
            try self.src.readExpertPublicBf16(self.allocator, self.layer, self.mtp, .gate, expert, h_dim, i_dim, w_bf16[0 .. h_dim * i_dim]);
            try self.src.readExpertPublicBf16(self.allocator, self.layer, self.mtp, .up, expert, h_dim, i_dim, w_bf16[h_dim * i_dim ..]);

            const rows_entry = try self.ctx.acquirePooled(eff * h_dim * @sizeOf(u16));
            defer self.ctx.releasePooled(rows_entry);

            const pass = try self.ctx.beginSecondary();
            metal_ops.encodeGatherBf16(pass, pipes, self.x, idx_entry.buf, 0, rows_entry.buf, 0, eff);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeGemmBf16ToF32(pass, pipes, rows_entry.buf, 0, w_entry.buf, 0, g_entry.buf, 0, eff, i_dim, h_dim);
            metal_ops.encodeGemmBf16ToF32(pass, pipes, rows_entry.buf, 0, w_entry.buf, h_dim * i_dim * @sizeOf(u16), u_entry.buf, 0, eff, i_dim, h_dim);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_entry.buf, 0, eff, i_dim, self.limit, self.post_silu_clamp);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeSyrkAta(pass, pipes, act_entry.buf, 0, .f32, gram_entry.buf, 0, eff, i_dim, self.gramScale(m_total), 0.0);
            try waitPass(pass);
        } else {
            const w_bytes = 2 * h_dim * i_dim * @sizeOf(f32);
            const w_entry = try self.ctx.acquirePooled(w_bytes);
            defer self.ctx.releasePooled(w_entry);
            const w_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_entry.buf.bytes()[0..w_bytes]));
            try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .gate, expert, h_dim, i_dim, w_f32[0 .. h_dim * i_dim]);
            try self.src.readExpertPublic(self.allocator, self.arch, self.layer, self.mtp, .up, expert, h_dim, i_dim, w_f32[h_dim * i_dim ..]);

            const rows_entry = try self.ctx.acquirePooled(eff * h_dim * @sizeOf(f32));
            defer self.ctx.releasePooled(rows_entry);

            const pass = try self.ctx.beginSecondary();
            metal_ops.encodeGatherF32(pass, pipes, self.x, idx_entry.buf, 0, rows_entry.buf, 0, eff);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeGemmF32(pass, pipes, .nn, rows_entry.buf, 0, w_entry.buf, 0, g_entry.buf, 0, eff, i_dim, h_dim, 1.0, 0.0);
            metal_ops.encodeGemmF32(pass, pipes, .nn, rows_entry.buf, 0, w_entry.buf, h_dim * i_dim * @sizeOf(f32), u_entry.buf, 0, eff, i_dim, h_dim, 1.0, 0.0);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_entry.buf, 0, eff, i_dim, self.limit, self.post_silu_clamp);
            metal_ops.barrierIfM3(pass);
            metal_ops.encodeSyrkAta(pass, pipes, act_entry.buf, 0, .f32, gram_entry.buf, 0, eff, i_dim, self.gramScale(m_total), 0.0);
            try waitPass(pass);
        }

        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, gram_entry.buf.bytes()[0 .. out.len * @sizeOf(f32)]));
        @memcpy(out, got);
        return eff;
    }

    fn copyGramsParallel(src_all: []const f32, valid: []const usize, outs: []f32, stride: usize) void {
        const nv = valid.len;
        if (nv == 0) return;
        const Ctx = struct {
            src_all: []const f32,
            valid: []const usize,
            outs: []f32,
            stride: usize,
            next: std.atomic.Value(usize) = .init(0),
            fn run(c: *@This()) void {
                while (true) {
                    const k = c.next.fetchAdd(1, .monotonic);
                    if (k >= c.valid.len) return;
                    const b = c.valid[k];
                    @memcpy(c.outs[b * c.stride ..][0..c.stride], c.src_all[k * c.stride ..][0..c.stride]);
                }
            }
        };
        var c = Ctx{ .src_all = src_all, .valid = valid, .outs = outs, .stride = stride };
        const n_workers = @min(nv, 8);
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        while (spawned + 1 < n_workers) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&c}) catch break;
        }
        c.run();
        for (threads[0..spawned]) |th| th.join();
    }

    fn batchGateUp(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const n = self.geom.hidden;
        const stride = n * n;
        if (rows_out.len != experts.len or outs.len != experts.len * stride) return error.HessianBadShape;
        for (experts) |e| if (e >= self.geom.experts) return error.HessianExpertOutOfRange;

        const valid = try self.allocator.alloc(usize, experts.len);
        defer self.allocator.free(valid);
        const effs = try self.allocator.alloc(usize, experts.len);
        defer self.allocator.free(effs);
        const totals = try self.allocator.alloc(usize, experts.len);
        defer self.allocator.free(totals);
        var nv: usize = 0;
        var total_idx: usize = 0;
        for (experts, 0..) |e, b| {
            const m_total = self.starts[e + 1] - self.starts[e];
            const eff: usize = @intCast(self.effectiveRows(m_total));
            rows_out[b] = eff;
            if (m_total == 0) continue;
            valid[nv] = b;
            effs[nv] = eff;
            totals[nv] = m_total;
            total_idx += eff;
            nv += 1;
        }
        if (nv == 0) return;

        const pipes = try metal_ops.pipelines(self.ctx);
        const idx_entry = try self.ctx.acquirePooled(total_idx * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. total_idx * @sizeOf(i32)]));

        const meta_entry = try self.ctx.acquirePooled(nv * @sizeOf(metal_ops.ExpertSyrkMeta));
        defer self.ctx.releasePooled(meta_entry);
        const meta_slice: []metal_ops.ExpertSyrkMeta = @alignCast(std.mem.bytesAsSlice(metal_ops.ExpertSyrkMeta, meta_entry.buf.bytes()[0 .. nv * @sizeOf(metal_ops.ExpertSyrkMeta)]));

        var idx_off: usize = 0;
        for (0..nv) |k| {
            const e = experts[valid[k]];
            const written = self.fillRoutedIndices(e, idx_slice[idx_off .. idx_off + effs[k]]);
            std.debug.assert(written == effs[k]);
            meta_slice[k] = .{
                .row_off = @intCast(idx_off),
                .m = @intCast(written),
                .out_idx = @intCast(k),
                .scale = self.gramScale(totals[k]),
            };
            idx_off += written;
        }

        const out_entry = try self.ctx.acquirePooled(nv * stride * @sizeOf(f32));
        defer self.ctx.releasePooled(out_entry);

        // Single fused indexed SYRK dispatch across all active experts (zero gather buffer, zero barriers).
        const pass = try self.ctx.beginSecondary();
        metal_ops.encodeSyrkIndexedBatched(pass, pipes, self.x, idx_entry.buf, 0, meta_entry.buf, 0, out_entry.buf, 0, nv);
        try waitPass(pass);

        const src_all: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_entry.buf.bytes()[0 .. nv * stride * @sizeOf(f32)]));
        copyGramsParallel(src_all, valid[0..nv], outs, stride);
    }

    fn batchDown(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self = downOf(ctx);
        const h_dim = self.geom.hidden;
        const i_dim = self.geom.inter;
        const stride = i_dim * i_dim;
        const n_exp = experts.len;
        if (rows_out.len != n_exp or outs.len != n_exp * stride) return error.HessianBadShape;
        for (experts) |e| if (e >= self.geom.experts) return error.HessianExpertOutOfRange;

        const valid = try self.allocator.alloc(usize, n_exp);
        defer self.allocator.free(valid);
        const effs = try self.allocator.alloc(usize, n_exp);
        defer self.allocator.free(effs);
        const totals = try self.allocator.alloc(usize, n_exp);
        defer self.allocator.free(totals);
        var nv: usize = 0;
        var total_idx: usize = 0;
        var max_eff: usize = 0;
        for (experts, 0..) |e, b| {
            const m_total = self.starts[e + 1] - self.starts[e];
            const eff: usize = @intCast(self.effectiveRows(m_total));
            rows_out[b] = eff;
            if (m_total == 0) continue;
            valid[nv] = b;
            effs[nv] = eff;
            totals[nv] = m_total;
            total_idx += eff;
            if (eff > max_eff) max_eff = eff;
            nv += 1;
        }
        if (nv == 0) return;

        const errs = try self.allocator.alloc(?anyerror, nv);
        defer self.allocator.free(errs);
        @memset(errs, null);

        const pipes = try metal_ops.pipelines(self.ctx);
        const idx_entry = try self.ctx.acquirePooled(total_idx * @sizeOf(i32));
        defer self.ctx.releasePooled(idx_entry);
        const idx_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, idx_entry.buf.bytes()[0 .. total_idx * @sizeOf(i32)]));
        var idx_off: usize = 0;
        for (0..nv) |k| {
            const e = experts[valid[k]];
            const written = self.fillRoutedIndices(e, idx_slice[idx_off .. idx_off + effs[k]]);
            std.debug.assert(written == effs[k]);
            idx_off += written;
        }

        const bf16_down = self.useBf16Down();
        const x_elem_bytes: usize = if (bf16_down) @sizeOf(u16) else @sizeOf(f32);
        // Bound batched scratch (`rows + g + u + act`) to <= 128 MiB per GPU chunk so memory stays low even at huge M.
        const bytes_per_row: usize = h_dim * x_elem_bytes + 3 * i_dim * @sizeOf(f32);
        const row_budget: usize = @max(max_eff, (128 << 20) / @max(bytes_per_row, 1));
        var max_chunk_rows: usize = 0;
        {
            var k0: usize = 0;
            while (k0 < nv) {
                var c_rows: usize = 0;
                var k1 = k0;
                while (k1 < nv and (k1 == k0 or c_rows + effs[k1] <= row_budget)) : (k1 += 1) {
                    c_rows += effs[k1];
                }
                max_chunk_rows = @max(max_chunk_rows, c_rows);
                k0 = k1;
            }
        }

        const g_entry = try self.ctx.acquirePooled(max_chunk_rows * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(g_entry);
        const u_entry = try self.ctx.acquirePooled(max_chunk_rows * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(u_entry);
        const act_entry = try self.ctx.acquirePooled(max_chunk_rows * i_dim * @sizeOf(f32));
        defer self.ctx.releasePooled(act_entry);
        const out_entry = try self.ctx.acquirePooled(nv * stride * @sizeOf(f32));
        defer self.ctx.releasePooled(out_entry);
        const gemm_meta_entry = try self.ctx.acquirePooled(nv * @sizeOf(metal_ops.ExpertGemmMeta));
        defer self.ctx.releasePooled(gemm_meta_entry);
        const syrk_meta_entry = try self.ctx.acquirePooled(nv * @sizeOf(metal_ops.ExpertSyrkMeta));
        defer self.ctx.releasePooled(syrk_meta_entry);

        if (bf16_down) {
            // Decode MXFP4->BF16 directly into a unified-memory Metal buffer (zero host->GPU staging copy).
            const per_w = h_dim * i_dim;
            const w_bytes = nv * 2 * per_w * @sizeOf(u16);
            const w_entry = try self.ctx.acquirePooled(w_bytes);
            defer self.ctx.releasePooled(w_entry);
            const w_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, w_entry.buf.bytes()[0..w_bytes]));

            const Bf16Ctx = struct {
                self: *RowsHessians,
                experts: []const u32,
                valid: []const usize,
                w_bf16: []u16,
                errs: []?anyerror,
                next: std.atomic.Value(usize) = .init(0),
                failed: std.atomic.Value(bool) = .init(false),
                fn run(c: *@This()) void {
                    const hd = c.self.geom.hidden;
                    const id = c.self.geom.inter;
                    while (true) {
                        const k = c.next.fetchAdd(1, .monotonic);
                        if (k >= c.valid.len or c.failed.load(.monotonic)) return;
                        const e = c.experts[c.valid[k]];
                        const base = k * 2 * hd * id;
                        for ([_]source.ProjRole{ .gate, .up }, 0..) |role, side| {
                            const dst = c.w_bf16[base + side * hd * id ..][0 .. hd * id];
                            c.self.src.readExpertPublicBf16(c.self.allocator, c.self.layer, c.self.mtp, role, e, hd, id, dst) catch |err| {
                                c.errs[k] = err;
                                c.failed.store(true, .monotonic);
                                return;
                            };
                        }
                    }
                }
            };
            var bctx = Bf16Ctx{ .self = self, .experts = experts, .valid = valid[0..nv], .w_bf16 = w_bf16, .errs = errs };
            const n_workers = @min(nv, 16);
            var threads: [16]std.Thread = undefined;
            var spawned: usize = 0;
            while (spawned + 1 < n_workers) : (spawned += 1) {
                threads[spawned] = std.Thread.spawn(.{}, Bf16Ctx.run, .{&bctx}) catch break;
            }
            bctx.run();
            for (threads[0..spawned]) |th| th.join();
            for (errs) |maybe_e| if (maybe_e) |e| return e;

            const rows_entry = try self.ctx.acquirePooled(max_chunk_rows * h_dim * @sizeOf(u16));
            defer self.ctx.releasePooled(rows_entry);

            const gemm_meta: []metal_ops.ExpertGemmMeta = @alignCast(std.mem.bytesAsSlice(metal_ops.ExpertGemmMeta, gemm_meta_entry.buf.bytes()[0 .. nv * @sizeOf(metal_ops.ExpertGemmMeta)]));
            const syrk_meta: []metal_ops.ExpertSyrkMeta = @alignCast(std.mem.bytesAsSlice(metal_ops.ExpertSyrkMeta, syrk_meta_entry.buf.bytes()[0 .. nv * @sizeOf(metal_ops.ExpertSyrkMeta)]));
            var cur_idx: usize = 0;
            var k0: usize = 0;
            while (k0 < nv) {
                var c_rows: usize = 0;
                var c_max_m: usize = 0;
                var k1 = k0;
                while (k1 < nv and (k1 == k0 or c_rows + effs[k1] <= row_budget)) : (k1 += 1) {
                    const eff = effs[k1];
                    const local = k1 - k0;
                    gemm_meta[local] = .{ .row_off = @intCast(c_rows), .m = @intCast(eff), .w_idx = @intCast(k1) };
                    syrk_meta[local] = .{ .row_off = @intCast(c_rows), .m = @intCast(eff), .out_idx = @intCast(k1), .scale = self.gramScale(totals[k1]) };
                    c_rows += eff;
                    c_max_m = @max(c_max_m, eff);
                }
                const c_nv = k1 - k0;
                const pass = try self.ctx.beginSecondary();
                metal_ops.encodeGatherBf16(pass, pipes, self.x, idx_entry.buf, cur_idx * @sizeOf(i32), rows_entry.buf, 0, c_rows);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeGemmBf16ToF32BatchedGu(pass, pipes, rows_entry.buf, 0, w_entry.buf, 0, g_entry.buf, 0, u_entry.buf, 0, gemm_meta_entry.buf, 0, c_max_m, i_dim, h_dim, c_nv);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_entry.buf, 0, c_rows, i_dim, self.limit, self.post_silu_clamp);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeSyrkBatchedAta(pass, pipes, act_entry.buf, 0, syrk_meta_entry.buf, 0, out_entry.buf, 0, i_dim, c_nv);
                try waitPass(pass);
                cur_idx += c_rows;
                k0 = k1;
            }
        } else {
            // Pre-read & dequantize all active gate+up weights directly into a unified-memory Metal buffer.
            const per_w = h_dim * i_dim;
            const w_bytes = nv * 2 * per_w * @sizeOf(f32);
            const w_entry = try self.ctx.acquirePooled(w_bytes);
            defer self.ctx.releasePooled(w_entry);
            const w_all: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_entry.buf.bytes()[0..w_bytes]));

            const DeqCtx = struct {
                self: *RowsHessians,
                experts: []const u32,
                valid: []const usize,
                w_all: []f32,
                errs: []?anyerror,
                next: std.atomic.Value(usize) = .init(0),
                failed: std.atomic.Value(bool) = .init(false),
                fn run(c: *@This()) void {
                    const hd = c.self.geom.hidden;
                    const id = c.self.geom.inter;
                    while (true) {
                        const k = c.next.fetchAdd(1, .monotonic);
                        if (k >= c.valid.len or c.failed.load(.monotonic)) return;
                        const e = c.experts[c.valid[k]];
                        const base = k * 2 * hd * id;
                        c.self.src.readExpertPublic(c.self.allocator, c.self.arch, c.self.layer, c.self.mtp, .gate, e, hd, id, c.w_all[base .. base + hd * id]) catch |err| {
                            c.errs[k] = err;
                            c.failed.store(true, .monotonic);
                            return;
                        };
                        c.self.src.readExpertPublic(c.self.allocator, c.self.arch, c.self.layer, c.self.mtp, .up, e, hd, id, c.w_all[base + hd * id .. base + 2 * hd * id]) catch |err| {
                            c.errs[k] = err;
                            c.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            };
            var dctx = DeqCtx{ .self = self, .experts = experts, .valid = valid[0..nv], .w_all = w_all, .errs = errs };
            const n_workers = @min(nv, 16);
            var threads: [16]std.Thread = undefined;
            var spawned: usize = 0;
            while (spawned + 1 < n_workers) : (spawned += 1) {
                threads[spawned] = std.Thread.spawn(.{}, DeqCtx.run, .{&dctx}) catch break;
            }
            dctx.run();
            for (threads[0..spawned]) |th| th.join();
            for (errs) |maybe_e| if (maybe_e) |e| return e;

            const rows_entry = try self.ctx.acquirePooled(max_chunk_rows * h_dim * @sizeOf(f32));
            defer self.ctx.releasePooled(rows_entry);

            const gemm_meta: []metal_ops.ExpertGemmMeta = @alignCast(std.mem.bytesAsSlice(metal_ops.ExpertGemmMeta, gemm_meta_entry.buf.bytes()[0 .. nv * @sizeOf(metal_ops.ExpertGemmMeta)]));
            const syrk_meta: []metal_ops.ExpertSyrkMeta = @alignCast(std.mem.bytesAsSlice(metal_ops.ExpertSyrkMeta, syrk_meta_entry.buf.bytes()[0 .. nv * @sizeOf(metal_ops.ExpertSyrkMeta)]));
            var cur_idx: usize = 0;
            var k0: usize = 0;
            while (k0 < nv) {
                var c_rows: usize = 0;
                var c_max_m: usize = 0;
                var k1 = k0;
                while (k1 < nv and (k1 == k0 or c_rows + effs[k1] <= row_budget)) : (k1 += 1) {
                    const eff = effs[k1];
                    const local = k1 - k0;
                    gemm_meta[local] = .{ .row_off = @intCast(c_rows), .m = @intCast(eff), .w_idx = @intCast(k1) };
                    syrk_meta[local] = .{ .row_off = @intCast(c_rows), .m = @intCast(eff), .out_idx = @intCast(k1), .scale = self.gramScale(totals[k1]) };
                    c_rows += eff;
                    c_max_m = @max(c_max_m, eff);
                }
                const c_nv = k1 - k0;
                const pass = try self.ctx.beginSecondary();
                metal_ops.encodeGatherF32(pass, pipes, self.x, idx_entry.buf, cur_idx * @sizeOf(i32), rows_entry.buf, 0, c_rows);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeGemmF32BatchedGu(pass, pipes, rows_entry.buf, 0, w_entry.buf, 0, g_entry.buf, 0, u_entry.buf, 0, gemm_meta_entry.buf, 0, c_max_m, i_dim, h_dim, c_nv);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeSwiglu(pass, pipes, g_entry.buf, 0, u_entry.buf, 0, act_entry.buf, 0, c_rows, i_dim, self.limit, self.post_silu_clamp);
                metal_ops.barrierIfM3(pass);
                metal_ops.encodeSyrkBatchedAta(pass, pipes, act_entry.buf, 0, syrk_meta_entry.buf, 0, out_entry.buf, 0, i_dim, c_nv);
                try waitPass(pass);
                cur_idx += c_rows;
                k0 = k1;
            }
        }

        const src_all: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_entry.buf.bytes()[0 .. nv * stride * @sizeOf(f32)]));
        copyGramsParallel(src_all, valid[0..nv], outs, stride);
    }
};

fn waitPass(pass: metal.Pass) metal.Error!void {
    const t0 = stages_mod.nowNs();
    defer stages_mod.waitedSince(t0);
    try pass.commit().wait();
}

// ── Unit tests ───────────────────────────────────────────────────────────────────────────────────────

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn expectGramClose(want: []const f64, got: []const f32, n: usize) !void {
    for (0..n) |i| for (0..n) |j| {
        const scale = @sqrt(want[i * n + i] * want[j * n + j]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want[i * n + j])), got[i * n + j], 4e-3 * @as(f32, @floatCast(scale)) + 1e-6);
    };
}

test "hessians: per-expert gate/up and down Hessians match a naive sum over the routed rows" {
    try metal_ctx.requireGpu();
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
    const ctx = try metal_ctx.default();
    var xm = try metal_ops.uploadF32(ctx, x, n_rows, H);
    defer xm.deinit();

    var rows = try RowsHessians.init(t.allocator, &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xm.view(), &ids, topk);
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
    try metal_ctx.requireGpu();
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
    const ctx = try metal_ctx.default();
    var xm = try metal_ops.uploadF32(ctx, x, n_rows, H);
    defer xm.deinit();
    var rows = try RowsHessians.init(t.allocator, &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xm.view(), &ids, topk);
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
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const pipes = try metal_ops.pipelines(ctx);
    // Choose g = [7.2, -2.0, 20.0, 0.5] and u = [10.0, -9.0, 2.0, 3.0] with limit = 7.0:
    // At g = 7.2: pre-SiLU gives silu(7.0) = 6.9936; post-SiLU gives min(silu(7.2), 7.0) = 7.0!
    const g_vals = [_]f32{ 7.2, -2.0, 20.0, 0.5 };
    const u_vals = [_]f32{ 10.0, -9.0, 2.0, 3.0 };
    var mg = try metal_ops.uploadF32(ctx, &g_vals, 1, 4);
    defer mg.deinit();
    var mu = try metal_ops.uploadF32(ctx, &u_vals, 1, 4);
    defer mu.deinit();
    const post_entry = try ctx.acquirePooled(4 * @sizeOf(f32));
    defer ctx.releasePooled(post_entry);
    const pre_entry = try ctx.acquirePooled(4 * @sizeOf(f32));
    defer ctx.releasePooled(pre_entry);

    const pass = try ctx.beginSecondary();
    metal_ops.encodeSwiglu(pass, pipes, mg.entry.buf, 0, mu.entry.buf, 0, post_entry.buf, 0, 1, 4, 7.0, true);
    metal_ops.encodeSwiglu(pass, pipes, mg.entry.buf, 0, mu.entry.buf, 0, pre_entry.buf, 0, 1, 4, 7.0, false);
    try pass.commit().wait();

    const got_post: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, post_entry.buf.bytes()[0 .. 4 * @sizeOf(f32)]));
    const got_pre: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, pre_entry.buf.bytes()[0 .. 4 * @sizeOf(f32)]));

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

test "hessians: direct-Metal FP32 Grams are immune to MLX_ENABLE_TF32=1" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const saved = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved) |v| {
            _ = setenv("MLX_ENABLE_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("MLX_ENABLE_TF32");
    }
    _ = setenv("MLX_ENABLE_TF32", "1", 1);

    const n: usize = 64;
    var x_vals: [n * n]f32 = @splat(1.0 + 1.0 / 4096.0);
    const ctx = try metal_ctx.default();
    var xm = try metal_ops.uploadF32(ctx, &x_vals, n, n);
    defer xm.deinit();
    var ids: [n]i32 = @splat(0);
    var rh = try RowsHessians.init(t.allocator, undefined, 0, false, .{ .experts = 1, .hidden = n, .inter = n }, xm.view(), &ids, 1);
    defer rh.deinit();
    const hs = rh.hessianSource();
    var got: [n * n]f32 = undefined;
    try t.expectEqual(@as(u64, n), try hs.gate_up(hs.ctx, 0, &got));
    const want: f64 = @as(f64, n) * (1.0 + 1.0 / 4096.0) * (1.0 + 1.0 / 4096.0);
    try t.expect(got[0] != @as(f32, @floatFromInt(n)));
    try t.expectApproxEqAbs(@as(f32, @floatCast(want)), got[0], 1e-4);
}

test "hessians: batchGateUp/batchDown validate bounds, skip alloc on zero-routed, propagate errors, cap effective rows, and match down() in BF16" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    const pack_mod = @import("pack.zig");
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
    const ctx = try metal_ctx.default();
    var xm = try metal_ops.uploadBf16(ctx, x_bf16, n_rows, H);
    defer xm.deinit();
    var ids: [n_rows]i32 = @splat(0);

    var rh = try RowsHessians.init(t.allocator, &src, 0, false, .{ .experts = E, .hidden = H, .inter = I }, xm.view(), &ids, 1);
    defer rh.deinit();
    rh.arch = .deepseek_v41;
    rh.allow_bf16_down = true;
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
    rh.allow_bf16_down = false;
    try t.expectError(error.MissingTensor, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out));
}
