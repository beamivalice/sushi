const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const convert = @import("convert.zig");
const metal_ctx = @import("../core/metal_ctx.zig");
const codecs_call = @import("../codecs/call.zig");
const metal_ops = codecs_call.metal_ops;
const metal_search = codecs_call.metal_search;
const source = @import("../core/source.zig");
const stages_mod = @import("../core/stages.zig");

const metal = metal_ctx.metal;
const blas = codecs_call.gptq;
const expectError = @import("../core/test_expect.zig").expectError;
const row_major = 101;
const lower = 122;
const no_trans = 111;
const trans = 112;
extern "c" fn cblas_ssyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

/// Returns whether `SUSHI_ENCODER_ALLOW_TF32` is explicitly enabled (unset, `""`, `"0"`, `"false"` are disabled).
/// Direct-Metal FP32 Hessians always execute in exact IEEE-754 FP32 (`MTLMathModeSafe`); on DSv41 BF16
/// captures this flag also opts into the MXFP4->BF16 down-projection fast path.
pub fn allowTf32() bool {
    return metal_search.envEnabled("SUSHI_ENCODER_ALLOW_TF32");
}

// Different FP32 reduction orders can change the rounded pack. Preserve the legacy Metal key.
pub fn gramTag() []const u8 {
    return GramPolicy.read().tag();
}

const GramPolicy = struct {
    mode: enum { cpu, gpu, hybrid } = .cpu,
    pct: u8 = 0,
    bf16: bool = false,
    no_nax: bool = false,

    fn read() GramPolicy {
        return parse(std.c.getenv("SUSHI_ENCODER_CPU_HESSIAN"), std.c.getenv("SUSHI_ENCODER_CPU_DOWN_PCT"), metal_search.envEnabled("SUSHI_ENCODER_EXACT_FP32_DOWN"), metal_search.envEnabled("SUSHI_ENCODER_NO_NAX"));
    }

    fn parse(raw: ?[*:0]const u8, percent: ?[*:0]const u8, exact: bool, no_nax: bool) GramPolicy {
        if (raw == null or !std.ascii.eqlIgnoreCase(std.mem.span(raw.?), "hybrid"))
            return .{ .mode = if (metal_search.defaultOn(raw)) .cpu else .gpu };
        const parsed = if (percent) |p| std.fmt.parseInt(u8, std.mem.span(p), 10) catch 0 else 0;
        const pct = if (parsed <= 100) parsed else 0;
        return .{ .mode = .hybrid, .pct = pct, .bf16 = !exact and pct < 100, .no_nax = no_nax };
    }

    const tags = blk: {
        @setEvalBranchQuota(100000);
        var table: [101][3][]const u8 = undefined;
        for (&table, 0..) |*row, pct| {
            const base = "|gram=hybrid" ++ (if (pct == 0) "" else std.fmt.comptimePrint("_d{d}", .{pct}));
            row.* = .{ base, base ++ "_bf16", base ++ "_bf16_simd" };
        }
        break :blk table;
    };

    fn tag(self: GramPolicy) []const u8 {
        return switch (self.mode) {
            .cpu => "|gram=accelerate",
            .gpu => "",
            .hybrid => tags[self.pct][if (!self.bf16) @as(usize, 0) else if (self.no_nax) @as(usize, 2) else 1],
        };
    }
};

pub const Error = error{
    HessianBadShape,
    HessianExpertOutOfRange,
} || metal_ops.Error || std.mem.Allocator.Error;

fn widen(dst: []f32, src: []align(1) const u16) void {
    var i: usize = 0;
    while (i + 16 <= dst.len) : (i += 16) {
        const bits: @Vector(16, u16) = src[i..][0..16].*;
        dst[i..][0..16].* = @as(@Vector(16, f32), @bitCast(@as(@Vector(16, u32), bits) << @splat(16)));
    }
    if (i + 8 <= dst.len) {
        const bits: @Vector(8, u16) = src[i..][0..8].*;
        dst[i..][0..8].* = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), bits) << @splat(16)));
        i += 8;
    }
    while (i < dst.len) : (i += 1) dst[i] = @bitCast(@as(u32, src[i]) << 16);
}

const Vec = @Vector(8, f32);

inline fn splat(x: f32) Vec {
    return @splat(x);
}

fn swiglu(act: []f32, up: []const f32, limit: f32, post: bool) void {
    var i: usize = 0;
    while (i + 8 <= act.len) : (i += 8) {
        var g: Vec = act[i..][0..8].*;
        var u: Vec = up[i..][0..8].*;
        if (limit > 0) {
            if (!post) g = @select(f32, g > splat(limit), splat(limit), g);
            u = @select(f32, u > splat(limit), splat(limit), u);
            u = @select(f32, u < splat(-limit), splat(-limit), u);
        }
        // Keep the scalar exp rounding. Even a one-ulp change can survive
        // cancellation in an off-diagonal Gram entry.
        const inactive = g <= splat(-88);
        const gc = @select(f32, inactive, splat(0), g);
        var s = gc / (splat(1) + @exp(-gc));
        if (limit > 0 and post) s = @select(f32, s > splat(limit), splat(limit), s);
        act[i..][0..8].* = s * u;
    }
    for (act[i..], up[i..]) |*g, u| {
        const gc = if (limit > 0 and !post and g.* > limit) limit else g.*;
        const s = if (gc <= -88) 0 else gc / (1 + @exp(-gc));
        const sc = if (limit > 0 and post and s > limit) limit else s;
        g.* = sc * (if (limit > 0) std.math.clamp(u, -limit, limit) else u);
    }
}

fn ScratchSlot(comptime T: type) type {
    return struct {
        busy: std.atomic.Value(bool) = .init(false),
        buf: []T = &.{},

        // Overlapping calls beyond the pool capacity use a worker-local slot.
        fn claim(pool: []@This(), local: *@This()) *@This() {
            for (pool) |*slot| {
                if (slot.busy.cmpxchgStrong(false, true, .acquire, .monotonic) == null) return slot;
            }
            return local;
        }

        fn release(slot: *@This(), local: *@This(), a: std.mem.Allocator) void {
            if (slot == local) a.free(slot.buf) else slot.busy.store(false, .release);
        }
    };
}

const CpuSlot = ScratchSlot(f32);
const ReaderSlot = ScratchSlot(u8);

fn mirror(out: []f32, n: usize) void {
    const end = n - n % 4;
    var base: usize = 0;
    while (base < end) : (base += 32) {
        const stop = @min(base + 32, end);
        var c: usize = 0;
        while (c < stop) : (c += 4) {
            var r = @max(base, c + 4);
            while (r < stop) : (r += 4) {
                const src = out[r * n + c ..];
                if (c % 32 == 0 and c + 32 < r) {
                    inline for (0..4) |i| @prefetch(src.ptr + i * n + 32, .{ .locality = 1 });
                }
                const cols = source.transpose4x4F32(src[0..4].*, src[n..][0..4].*, src[2 * n ..][0..4].*, src[3 * n ..][0..4].*);
                inline for (0..4) |i| out[(c + i) * n + r ..][0..4].* = cols[i];
            }
        }
    }
    for (0..n) |r| {
        const first = if (r < end) r - r % 4 else 0;
        for (first..r) |c| out[c * n + r] = out[r * n + c];
    }
}

pub const RowsHessians = struct {
    allocator: std.mem.Allocator,
    ctx: *metal_ctx.Ctx,
    src: *const source.SafetensorsSource,
    layer: u32,
    mtp: bool,
    geom: convert.Geometry,
    x: metal_ops.MatrixView,
    /// Borrowed for the lifetime of x. Workers never call into Metal.
    host_bytes: []const u8,
    /// The same tokens' rows on the BF16 path, for the compensated target (`target.zig`); routing stays `x`'s.
    xf: ?metal_ops.MatrixView = null,
    /// The down projections' own rows and routing, when they differ from gate/up's.
    down_rows: ?*RowsHessians = null,
    starts: []usize,
    order: []i32,
    /// The checkpoint the source experts come from, and its SwiGLU clamp (0 = none): gate capped at the limit,
    /// up clipped to +-limit (`post_silu_clamp` caps `silu(gate)` for Step-5; false caps `gate` pre-SiLU for DSV41).
    arch: source.Arch = .qwen4_exp,
    limit: f32 = 0,
    post_silu_clamp: bool = false,
    max_rows: usize = 0,
    allow_bf16_down: bool = false,
    gram: GramPolicy = .{},
    cpu_slots: [8]CpuSlot = @splat(.{}),
    reader_slots: [16]ReaderSlot = @splat(.{}),

    fn routeRows(starts: []usize, order: []i32, ids: []const i32, topk: usize) !void {
        @memset(starts, 0);
        for (ids) |id| {
            if (id < 0 or @as(usize, @intCast(id)) >= (starts.len - 1)) return error.HessianExpertOutOfRange;
            starts[@as(usize, @intCast(id)) + 1] += 1;
        }
        for (1..starts.len) |e| starts[e] += starts[e - 1];
        // Scatter in input order, then shift the bucket ends back to starts.
        for (ids, 0..) |id, i| {
            const e: usize = @intCast(id);
            order[starts[e]] = @intCast(i / topk);
            starts[e] += 1;
        }
        @memmove(starts[1..], starts[0..(starts.len - 1)]);
        starts[0] = 0;
    }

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
        if (x.cols != geom.hidden or topk == 0 or x.rows > std.math.maxInt(i32) or
            geom.hidden > std.math.maxInt(c_int) or geom.inter > std.math.maxInt(c_int) or
            ids.len % topk != 0 or ids.len / topk != x.rows) return error.HessianBadShape;
        const bytes = x.buf.bytes();
        if (x.byte_offset > bytes.len or x.rows > (bytes.len - x.byte_offset) / x.dtype.itemsize() / @max(1, x.cols)) return error.HessianBadShape;
        const ctx = try metal_ctx.default();
        const gram = GramPolicy.read();
        const allow_bf16 = !build_options.test_seams and allowTf32();
        const max_rows: usize = if (!build_options.test_seams) blk: {
            const raw = std.c.getenv("SUSHI_ENCODER_HESSIAN_MAX_ROWS") orelse break :blk 0;
            break :blk std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
        } else 0;
        const starts = try allocator.alloc(usize, geom.experts + 1);
        errdefer allocator.free(starts);
        const order = try allocator.alloc(i32, ids.len);
        errdefer allocator.free(order);
        try routeRows(starts, order, ids, topk);
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .src = src,
            .layer = layer,
            .mtp = mtp,
            .geom = geom,
            .x = x,
            .host_bytes = bytes[x.byte_offset..][0..x.byteLen()],
            .starts = starts,
            .order = order,
            .max_rows = max_rows,
            .allow_bf16_down = allow_bf16,
            .gram = gram,
        };
    }

    pub fn deinit(self: *RowsHessians) void {
        self.freeScratch();
        self.allocator.free(self.starts);
        self.allocator.free(self.order);
    }

    fn freeScratch(self: *RowsHessians) void {
        for (&self.cpu_slots) |*slot| self.allocator.free(slot.buf);
        for (&self.reader_slots) |*slot| self.allocator.free(slot.buf);
    }

    pub fn hessianSource(self: *RowsHessians) convert.HessianSource {
        if (self.xf != null) return .{ .ctx = self, .gate_up = gateUp, .down = down, .gate_up_target = gateUpTarget, .down_target = downTarget };
        if (self.gram.mode == .cpu) {
            return .{ .ctx = self, .gate_up = gateUpCpu, .down = downCpu, .batch_gate_up = batchGateUpCpu, .batch_down = batchDownCpu, .cpu_background = true };
        }
        var hs = self.metalSource();
        if (self.gram.mode == .hybrid) {
            hs.cpu_batch_gate_up = batchGateUpCpu;
            hs.cpu_batch_down = batchDownCpu;
            hs.cpu_down_pct = self.gram.pct;
        }
        return hs;
    }

    fn metalSource(self: *RowsHessians) convert.HessianSource {
        return .{ .ctx = self, .gate_up = gateUp, .down = down, .batch_gate_up = batchGateUp, .batch_down = batchDown };
    }

    fn gateUpCpu(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        return self.gramCpu(expert, out, false);
    }

    fn downCpu(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        return downOf(ctx).gramCpu(expert, out, true);
    }

    const tile_rows = 2048;

    fn gramCpu(self: *RowsHessians, expert: usize, out: []f32, is_down: bool) !u64 {
        var local = CpuSlot{};
        const slot = CpuSlot.claim(&self.cpu_slots, &local);
        defer slot.release(&local, self.allocator);
        const scope = blas.BlasSingleThreadScope.enter(true);
        defer scope.exit();
        return self.gramTiled(expert, out, is_down, &slot.buf, tile_rows);
    }

    fn routedRow(ids: []const i32, eff: usize, r: usize) usize {
        return @intCast(ids[if (eff == ids.len) r else r * ids.len / eff]);
    }

    fn gramTiled(self: *const RowsHessians, expert: usize, out: []f32, is_down: bool, scratch: *[]f32, tile: usize) !u64 {
        const hid = self.geom.hidden;
        const inter = self.geom.inter;
        const n = if (is_down) inter else hid;
        if (expert >= self.geom.experts) return error.HessianExpertOutOfRange;
        if (out.len != n * n) return error.HessianBadShape;
        const ids = self.order[self.starts[expert]..self.starts[expert + 1]];
        if (ids.len == 0) {
            @memset(out, 0);
            return 0;
        }
        const eff: usize = @intCast(self.effectiveRows(ids.len));
        if (eff > std.math.maxInt(c_int)) return error.HessianBadShape;
        const a = self.allocator;
        const weight_len = if (is_down) hid * inter else 0;
        const width = hid + (if (is_down) 2 * inter else 0);
        // Reuse the activation space for the source reader's temporary BF16 or MXFP4 bytes.
        const work_len = @max(tile * width, (weight_len + 1) / 2);
        const needed = work_len + 2 * weight_len;
        if (scratch.len < needed) scratch.* = try a.realloc(scratch.*, needed);
        const work = scratch.*[0..work_len];
        const weights = scratch.*[work_len..];
        if (is_down) {
            for ([_]source.ProjRole{ .gate, .up }, 0..) |role, p| {
                var reader = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(work));
                try self.src.readExpertPublic(reader.allocator(), self.arch, self.layer, self.mtp, role, expert, hid, inter, weights[p * weight_len ..][0..weight_len]);
            }
        }

        const dim: c_int = @intCast(n);
        const row_bytes = hid * self.x.dtype.itemsize();
        const scale = self.gramScale(ids.len);
        var first: usize = 0;
        while (first < eff) : (first += tile) {
            const m = @min(tile, eff - first);
            const x = work[0 .. m * hid];
            for (0..m) |r| {
                if (r + 4 < m) @prefetch(self.host_bytes.ptr + routedRow(ids, eff, first + r + 4) * row_bytes, .{ .locality = 1 });
                const row = routedRow(ids, eff, first + r);
                const bytes = self.host_bytes[row * row_bytes ..][0..row_bytes];
                const dst = x[r * hid ..][0..hid];
                switch (self.x.dtype) {
                    .f32 => @memcpy(std.mem.sliceAsBytes(dst), bytes),
                    .bf16 => widen(dst, std.mem.bytesAsSlice(u16, bytes)),
                }
            }
            const act = if (is_down) work[x.len..][0 .. m * inter] else x;
            if (is_down) {
                const up = work[x.len + act.len ..][0..act.len];
                const k: c_int = @intCast(hid);
                for ([_][]f32{ act, up }, 0..) |dst, p| {
                    blas.cblas_sgemm(row_major, no_trans, no_trans, @intCast(m), dim, k, 1, x.ptr, k, weights.ptr + p * weight_len, dim, 0, dst.ptr, dim);
                }
                swiglu(act, up, self.limit, self.post_silu_clamp);
            }
            cblas_ssyrk(row_major, lower, trans, dim, @intCast(m), scale, act.ptr, dim, if (first == 0) 0 else 1, out.ptr, dim);
        }
        mirror(out, n);
        return eff;
    }

    fn batchGateUpCpu(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        try self.batchCpu(experts, outs, rows_out, false);
    }

    fn batchDownCpu(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        try downOf(ctx).batchCpu(experts, outs, rows_out, true);
    }

    fn batchCpu(self: *RowsHessians, experts: []const u32, outs: []f32, rows_out: []u64, is_down: bool) !void {
        const n = if (is_down) self.geom.inter else self.geom.hidden;
        const stride = n * n;
        if (rows_out.len != experts.len or stride == 0 or outs.len % stride != 0 or outs.len / stride != experts.len) return error.HessianBadShape;
        var active: usize = 0;
        var longest: usize = 0;
        for (experts) |e| {
            if (e >= self.geom.experts) return error.HessianExpertOutOfRange;
            const rows = self.starts[e + 1] - self.starts[e];
            if (rows != 0) active += 1;
            longest = @max(longest, self.effectiveRows(rows));
        }
        if (active == 0) {
            @memset(rows_out, 0);
            @memset(outs, 0);
            return;
        }
        const Work = struct {
            rh: *RowsHessians,
            ids: []const u32,
            grams: []f32,
            rows: []u64,
            width: usize,
            down_proj: bool,
            tile: usize,
            next: std.atomic.Value(usize) = .init(0),

            fn run(job: *@This(), err: *?anyerror) void {
                const scope = blas.BlasSingleThreadScope.enter(true);
                defer scope.exit();
                var local = CpuSlot{};
                const slot = CpuSlot.claim(&job.rh.cpu_slots, &local);
                defer slot.release(&local, job.rh.allocator);
                while (true) {
                    const b = job.next.fetchAdd(1, .monotonic);
                    if (b >= job.ids.len) return;
                    job.rows[b] = job.rh.gramTiled(job.ids[b], job.grams[b * job.width ..][0..job.width], job.down_proj, &slot.buf, job.tile) catch |e| {
                        err.* = e;
                        return;
                    };
                }
            }
        };
        var job = Work{
            .rh = self,
            .ids = experts,
            .grams = outs,
            .rows = rows_out,
            .width = stride,
            .down_proj = is_down,
            .tile = @min(tile_rows, longest),
        };
        const workers = @min(active, 8, @import("../core/pool.zig").cpuCount());
        var threads: [7]std.Thread = undefined;
        var errors: [8]?anyerror = @splat(null);
        var spawned: usize = 0;
        while (spawned + 1 < workers) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, Work.run, .{ &job, &errors[spawned] }) catch break;
        }
        job.run(&errors[spawned]);
        for (threads[0..spawned]) |th| th.join();
        for (errors) |err| if (err) |e| return e;
    }

    fn effectiveRows(self: *const RowsHessians, total_rows: usize) u64 {
        return if (self.max_rows > 0) @min(total_rows, self.max_rows) else total_rows;
    }

    fn gramScale(self: *const RowsHessians, total_rows: usize) f32 {
        if (self.max_rows == 0 or total_rows <= self.max_rows) return 1.0;
        return @as(f32, @floatFromInt(total_rows)) / @as(f32, @floatFromInt(self.max_rows));
    }

    fn useBf16Down(self: *const RowsHessians) bool {
        const enabled = if (self.gram.mode == .hybrid) self.gram.bf16 else self.allow_bf16_down;
        return enabled and self.arch == .deepseek_v41 and self.x.dtype == .bf16;
    }

    fn preferNax(self: *const RowsHessians) bool {
        return self.gram.mode == .hybrid and !self.gram.no_nax and self.useBf16Down();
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
        const pipes = try metal_ops.downPipelines(self.ctx, self.preferNax());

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

    const BatchMeta = struct {
        storage: []usize,
        valid: []usize,
        effs: []usize,
        totals: []usize,
        total_idx: usize = 0,
        max_eff: usize = 0,

        const capacity = 512;
        const Buffer = [capacity * 3]usize;

        fn deinit(meta: BatchMeta, a: std.mem.Allocator) void {
            if (meta.storage.len > capacity * 3) a.free(meta.storage);
        }
    };

    fn batchMeta(self: *const RowsHessians, experts: []const u32, rows: []u64, buf: *BatchMeta.Buffer) !BatchMeta {
        for (experts) |e| if (e >= self.geom.experts) return error.HessianExpertOutOfRange;
        const n = experts.len;
        const storage = if (n <= BatchMeta.capacity) buf[0 .. 3 * n] else try self.allocator.alloc(usize, 3 * n);
        var meta = BatchMeta{
            .storage = storage,
            .valid = storage[0..n],
            .effs = storage[n..][0..n],
            .totals = storage[2 * n ..],
        };
        var nv: usize = 0;
        for (experts, 0..) |e, b| {
            const total = self.starts[e + 1] - self.starts[e];
            const eff: usize = @intCast(self.effectiveRows(total));
            rows[b] = eff;
            if (total == 0) continue;
            meta.valid[nv] = b;
            meta.effs[nv] = eff;
            meta.totals[nv] = total;
            meta.total_idx += eff;
            meta.max_eff = @max(meta.max_eff, eff);
            nv += 1;
        }
        meta.valid = meta.valid[0..nv];
        return meta;
    }

    fn batchGateUp(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self: *RowsHessians = @ptrCast(@alignCast(ctx));
        const n = self.geom.hidden;
        const stride = n * n;
        if (rows_out.len != experts.len or outs.len != experts.len * stride) return error.HessianBadShape;
        var buf: BatchMeta.Buffer = undefined;
        const meta = try self.batchMeta(experts, rows_out, &buf);
        defer meta.deinit(self.allocator);
        const valid = meta.valid;
        const nv = valid.len;
        const effs = meta.effs;
        const totals = meta.totals;
        const total_idx = meta.total_idx;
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
        copyGramsParallel(src_all, valid, outs, stride);
    }

    fn readWeight(self: *RowsHessians, a: std.mem.Allocator, role: source.ProjRole, expert: usize, dst: anytype) !void {
        const h = self.geom.hidden;
        const i = self.geom.inter;
        if (@TypeOf(dst) == []u16)
            return self.src.readExpertPublicBf16(a, self.layer, self.mtp, role, expert, h, i, dst);
        return self.src.readExpertPublic(a, self.arch, self.layer, self.mtp, role, expert, h, i, dst);
    }

    fn loadWeights(self: *RowsHessians, experts: []const u32, valid: []const usize, weights: anytype, errs: []?anyerror) !void {
        const Work = struct {
            rh: *RowsHessians,
            ids: []const u32,
            indices: []const usize,
            out: @TypeOf(weights),
            errors: []?anyerror,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),

            fn run(job: *@This()) void {
                const rh = job.rh;
                const a = rh.allocator;
                const len = rh.geom.hidden * rh.geom.inter;
                const bytes = switch (rh.arch) {
                    .deepseek_v41 => len / 2 + len / 32,
                    else => len * @sizeOf(u16),
                };
                var local = ReaderSlot{};
                const slot = ReaderSlot.claim(&rh.reader_slots, &local);
                defer slot.release(&local, a);
                if (slot.buf.len < bytes) slot.buf = a.realloc(slot.buf, bytes) catch slot.buf;

                while (true) {
                    const k = job.next.fetchAdd(1, .monotonic);
                    if (k >= job.indices.len or job.failed.load(.monotonic)) return;
                    const expert = job.ids[job.indices[k]];
                    for ([_]source.ProjRole{ .gate, .up }, 0..) |role, side| {
                        const dst = job.out[(2 * k + side) * len ..][0..len];
                        var reader = std.heap.FixedBufferAllocator.init(slot.buf);
                        rh.readWeight(reader.allocator(), role, expert, dst) catch |err| {
                            if (err == error.OutOfMemory) {
                                if (rh.readWeight(a, role, expert, dst)) |_| continue else |fallback_err| job.errors[k] = fallback_err;
                            } else job.errors[k] = err;
                            job.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            }
        };
        @memset(errs, null);
        var job = Work{ .rh = self, .ids = experts, .indices = valid, .out = weights, .errors = errs };
        var threads: [15]std.Thread = undefined;
        var spawned: usize = 0;
        while (spawned + 1 < @min(valid.len, 16)) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, Work.run, .{&job}) catch break;
        }
        job.run();
        for (threads[0..spawned]) |th| th.join();
        for (errs) |maybe_err| if (maybe_err) |err| return err;
    }

    fn batchDown(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
        const self = downOf(ctx);
        const h_dim = self.geom.hidden;
        const i_dim = self.geom.inter;
        const stride = i_dim * i_dim;
        const n_exp = experts.len;
        if (rows_out.len != n_exp or outs.len != n_exp * stride) return error.HessianBadShape;
        var buf: BatchMeta.Buffer = undefined;
        const meta = try self.batchMeta(experts, rows_out, &buf);
        defer meta.deinit(self.allocator);
        const valid = meta.valid;
        const nv = valid.len;
        const effs = meta.effs;
        const totals = meta.totals;
        const total_idx = meta.total_idx;
        const max_eff = meta.max_eff;
        if (nv == 0) return;

        var local_errors: [BatchMeta.capacity]?anyerror = undefined;
        const errs = if (nv <= local_errors.len) local_errors[0..nv] else try self.allocator.alloc(?anyerror, nv);
        defer if (nv > local_errors.len) self.allocator.free(errs);

        const pipes = try metal_ops.downPipelines(self.ctx, self.preferNax());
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

            try self.loadWeights(experts, valid, w_bf16, errs);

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

            try self.loadWeights(experts, valid, w_all, errs);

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
        copyGramsParallel(src_all, valid, outs, stride);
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
    const hs = rows.metalSource();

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
    const hs = rows.metalSource();

    const wg = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wg);
    const wu = try t.allocator.alloc(f32, H * I);
    defer t.allocator.free(wu);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, H, I, wg);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, 0, H, I, wu);
    const want = try t.allocator.alloc(f64, I * I);
    defer t.allocator.free(want);
    @memset(want, 0);
    if (comptime builtin.os.tag == .macos) {
        const dgemm = struct {
            extern "c" fn cblas_dgemm(order: c_int, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, b: [*]const f64, ldb: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
            extern "c" fn cblas_dsyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
        };
        const x64 = try t.allocator.alloc(f64, n_rows * H);
        defer t.allocator.free(x64);
        for (x64, x) |*dst, v| dst.* = v;
        const wg64 = try t.allocator.alloc(f64, H * I);
        defer t.allocator.free(wg64);
        for (wg64, wg) |*dst, v| dst.* = v;
        const wu64 = try t.allocator.alloc(f64, H * I);
        defer t.allocator.free(wu64);
        for (wu64, wu) |*dst, v| dst.* = v;
        const g64 = try t.allocator.alloc(f64, n_rows * I);
        defer t.allocator.free(g64);
        const u64_buf = try t.allocator.alloc(f64, n_rows * I);
        defer t.allocator.free(u64_buf);
        dgemm.cblas_dgemm(101, 111, 111, @intCast(n_rows), @intCast(I), @intCast(H), 1.0, x64.ptr, @intCast(H), wg64.ptr, @intCast(I), 0.0, g64.ptr, @intCast(I));
        dgemm.cblas_dgemm(101, 111, 111, @intCast(n_rows), @intCast(I), @intCast(H), 1.0, x64.ptr, @intCast(H), wu64.ptr, @intCast(I), 0.0, u64_buf.ptr, @intCast(I));
        for (g64, u64_buf) |*g, u| {
            const gv = g.*;
            g.* = gv / (1.0 + @exp(-gv)) * u;
        }
        dgemm.cblas_dsyrk(101, 122, 112, @intCast(I), @intCast(n_rows), 1.0, g64.ptr, @intCast(I), 0.0, want.ptr, @intCast(I));
        for (0..I) |i| for (0..i) |j| {
            want[j * I + i] = want[i * I + j];
        };
    } else {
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
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved_canon) |v| {
            _ = setenv("SUSHI_ENABLE_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("SUSHI_ENABLE_TF32");
    }
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved_legacy) |v| {
            _ = setenv("MLX_ENABLE_TF32", v, 1);
            t.allocator.free(v);
        } else _ = unsetenv("MLX_ENABLE_TF32");
    }
    _ = setenv("SUSHI_ENABLE_TF32", "1", 1);
    _ = setenv("MLX_ENABLE_TF32", "1", 1);

    const n: usize = 64;
    var x_vals: [n * n]f32 = @splat(1.0 + 1.0 / 4096.0);
    const ctx = try metal_ctx.default();
    var xm = try metal_ops.uploadF32(ctx, &x_vals, n, n);
    defer xm.deinit();
    var ids: [n]i32 = @splat(0);
    var rh = try RowsHessians.init(t.allocator, undefined, 0, false, .{ .experts = 1, .hidden = n, .inter = n }, xm.view(), &ids, 1);
    defer rh.deinit();
    const hs = rh.metalSource();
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
    const pack_mod = @import("../core/pack.zig");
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
    const hs = rh.metalSource();

    // 1. Bounds checks return errors instead of panicking.
    var short_out: [H * H - 1]f32 = undefined;
    var ok_out: [2 * H * H]f32 = undefined;
    var rows_out: [2]u64 = undefined;
    var short_rows: [1]u64 = undefined;
    try expectError(error.HessianBadShape, hs.batch_gate_up.?(hs.ctx, &.{0}, &short_out, short_rows[0..1]));
    try expectError(error.HessianBadShape, hs.batch_gate_up.?(hs.ctx, &.{ 0, 1 }, &ok_out, short_rows[0..1]));
    try expectError(error.HessianExpertOutOfRange, hs.batch_gate_up.?(hs.ctx, &.{ 0, E }, &ok_out, &rows_out));
    try expectError(error.HessianBadShape, hs.batch_down.?(hs.ctx, &.{0}, &short_out, short_rows[0..1]));
    try expectError(error.HessianBadShape, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &ok_out, short_rows[0..1]));
    try expectError(error.HessianExpertOutOfRange, hs.batch_down.?(hs.ctx, &.{ 0, E }, &ok_out, &rows_out));
    try expectError(error.HessianExpertOutOfRange, hs.gate_up(hs.ctx, E, ok_out[0 .. H * H]));
    try expectError(error.HessianExpertOutOfRange, hs.down(hs.ctx, E, ok_out[0 .. I * I]));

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
    try expectError(error.MissingTensor, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out));
    rh.allow_bf16_down = false;
    try expectError(error.MissingTensor, hs.batch_down.?(hs.ctx, &.{ 0, 1 }, &batch_d, &rows_out));
}

test "hessians_cpu: routed f32 and bf16 Grams match scalar f64 with both clamp orders" {
    const t = std.testing;
    const H = 11;
    const I = 9;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    var rng = std.Random.DefaultPrng.init(91);
    try convert.tiny.writeSourceDims(t.allocator, t.io, dir.dir, &rng, "model.language_model.layers", 3, H, I);
    var src = try source.SafetensorsSource.open(t.allocator, t.io, dir.dir);
    defer src.deinit();

    var x: [6 * H]f32 = undefined;
    var bf: [x.len]u16 = undefined;
    for (&x, &bf, 0..) |*v, *bits, k| {
        v.* = @as(f32, @floatFromInt((k * 7) % 19)) - 7.75;
        bits.* = @truncate(@as(u32, @bitCast(v.*)) >> 16);
    }
    var starts = [_]usize{ 0, 5, 6, 6 };
    var order = [_]i32{ 0, 1, 3, 4, 5, 2 };
    var rh = RowsHessians{
        .allocator = t.allocator,
        .ctx = undefined,
        .src = &src,
        .layer = 0,
        .mtp = false,
        .geom = .{ .experts = 3, .hidden = H, .inter = I },
        .x = .{ .buf = undefined, .rows = 6, .cols = H, .dtype = .f32 },
        .host_bytes = std.mem.sliceAsBytes(&x),
        .starts = &starts,
        .order = &order,
        .max_rows = 3,
    };
    defer rh.freeScratch();
    var loaded: [2 * H * I]f32 = undefined;
    var errors: [1]?anyerror = undefined;
    {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        rh.allocator = failing.allocator();
        defer rh.allocator = t.allocator;
        try expectError(error.OutOfMemory, rh.loadWeights(&.{0}, &.{0}, @as([]f32, &loaded), &errors));
        try t.expect(!rh.reader_slots[0].busy.load(.acquire));
    }
    try rh.loadWeights(&.{0}, &.{0}, @as([]f32, &loaded), &errors);
    const slab = rh.reader_slots[0].buf.ptr;
    try rh.loadWeights(&.{0}, &.{0}, @as([]f32, &loaded), &errors);
    try t.expectEqual(slab, rh.reader_slots[0].buf.ptr);
    const ids = [_]u32{ 1, 2, 0 };
    var gu: [3 * H * H]f32 = undefined;
    var dn: [3 * I * I]f32 = undefined;
    var counts: [3]u64 = undefined;
    const Blas = struct {
        extern "c" fn BLASGetThreading() c_uint;
    };
    const original = Blas.BLASGetThreading();
    rh.layer = 1;
    try expectError(error.MissingTensor, rh.gramCpu(0, dn[0 .. I * I], true));
    try t.expectEqual(original, Blas.BLASGetThreading());
    rh.layer = 0;
    for ([_]f32{ 0, 0.2, 0.2 }, 0..) |limit, mode| {
        rh.limit = limit;
        rh.post_silu_clamp = mode == 2;
        if (mode == 1) {
            rh.x.dtype = .bf16;
            rh.host_bytes = std.mem.sliceAsBytes(&bf);
        }
        @memset(&gu, -1);
        @memset(&dn, -1);
        try RowsHessians.batchGateUpCpu(&rh, &ids, &gu, &counts);
        try t.expectEqualSlices(u64, &.{ 1, 0, 3 }, &counts);
        try RowsHessians.batchDownCpu(&rh, &ids, &dn, &counts);
        try t.expectEqual(original, Blas.BLASGetThreading());
        try t.expectEqualSlices(u64, &.{ 1, 0, 3 }, &counts);
        for (ids, 0..) |e, b| {
            var one: [H * H]f32 = undefined;
            for ([_]bool{ false, true }) |down_proj| {
                const n: usize = if (down_proj) I else H;
                const batch: []f32 = if (down_proj) &dn else &gu;
                const gram = batch[b * n * n ..][0 .. n * n];
                try t.expectEqual(counts[b], try rh.gramCpu(e, one[0..gram.len], down_proj));
                try t.expectEqualSlices(f32, gram, one[0..gram.len]);
                if (e == 0) {
                    // Two rows followed by a short final tile, with the same global sampling stride.
                    var scratch: []f32 = &.{};
                    defer t.allocator.free(scratch);
                    _ = try rh.gramTiled(e, gram, down_proj, &scratch, 2);
                    for (one[0..gram.len], gram) |ref, got| try t.expectApproxEqRel(ref, got, 1e-5);
                }
            }
            var wg: [H * I]f32 = undefined;
            var wu: [H * I]f32 = undefined;
            try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, e, H, I, &wg);
            try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, e, H, I, &wu);
            if (e == 0) {
                try t.expectEqualSlices(f32, &wg, loaded[0 .. H * I]);
                try t.expectEqualSlices(f32, &wu, loaded[H * I ..]);
            }
            var gx: [H * H]f64 = @splat(0);
            var ga: [I * I]f64 = @splat(0);
            const selected: []const usize = switch (e) {
                0 => &.{ 0, 1, 4 },
                1 => &.{2},
                else => &.{},
            };
            const scale: f64 = if (e == 0) 5.0 / 3.0 else 1;
            for (selected) |row| {
                const xr = x[row * H ..][0..H];
                for (0..H) |i| for (0..H) |j| {
                    gx[i * H + j] += scale * xr[i] * xr[j];
                };
                var act: [I]f64 = undefined;
                for (0..I) |j| {
                    var g: f64 = 0;
                    var u: f64 = 0;
                    for (xr, 0..) |v, h| {
                        g += @as(f64, v) * wg[h * I + j];
                        u += @as(f64, v) * wu[h * I + j];
                    }
                    if (mode == 1) g = @min(g, limit);
                    const s = g / (1 + @exp(-g));
                    act[j] = (if (mode == 2) @min(s, limit) else s) * (if (mode == 0) u else std.math.clamp(u, -limit, limit));
                }
                for (0..I) |i| for (0..I) |j| {
                    ga[i * I + j] += scale * act[i] * act[j];
                };
            }
            try expectGramClose(&gx, gu[b * H * H ..][0 .. H * H], H);
            try expectGramClose(&ga, dn[b * I * I ..][0 .. I * I], I);
            for (gx, gu[b * H * H ..][0 .. H * H]) |want, got| try t.expectApproxEqRel(want, @as(f64, got), 1e-5);
            for (ga, dn[b * I * I ..][0 .. I * I]) |want, got| try t.expectApproxEqRel(want, @as(f64, got), 1e-5);
        }
    }
}

test "hessians_cpu: SIMD SwiGLU handles exponent boundaries, clamp order and tail" {
    const t = std.testing;
    const values = [_]f32{ -100, -88, -87.99, -40, -12, -1, -0.35, -0.01, 0, 0.3, 0.5, 1, 3, 20, 88, 1000, -0.7 };
    const up: [values.len]f32 = @splat(2.5);
    for ([_]f32{ 0, 0.5, 0.5 }, 0..) |limit, mode| {
        var act = values;
        swiglu(&act, &up, limit, mode == 2);
        for (values, act) |v, got| {
            const g: f64 = if (mode == 1) @min(v, limit) else v;
            const s = if (g <= -88) 0 else g / (1 + @exp(-g));
            const want = (if (mode == 2) @min(s, limit) else s) * (if (mode == 0) @as(f64, 2.5) else limit);
            try t.expectApproxEqRel(want, @as(f64, got), 1e-6);
            var scalar = [_]f32{v};
            swiglu(&scalar, up[0..1], limit, mode == 2);
            try t.expectEqual(scalar[0], got);
        }
    }
}

test "hessians_cpu: Gram policy preserves resume keys and isolates hybrid tuning" {
    const t = std.testing;
    for ([_]?[*:0]const u8{ null, "1", "true" }) |raw| try t.expectEqualStrings("|gram=accelerate", GramPolicy.parse(raw, "35", false, false).tag());
    for ([_][*:0]const u8{ "0", "false" }) |raw| try t.expectEqualStrings("", GramPolicy.parse(raw, "35", false, false).tag());
    const hybrid = GramPolicy.parse("hybrid", null, false, false);
    try t.expectEqualStrings("|gram=hybrid_bf16", hybrid.tag());
    var rh = RowsHessians{
        .allocator = t.allocator,
        .ctx = undefined,
        .src = undefined,
        .layer = 0,
        .mtp = false,
        .geom = .{ .experts = 1, .hidden = 128, .inter = 128 },
        .x = .{ .buf = undefined, .rows = 0, .cols = 128, .dtype = .bf16 },
        .host_bytes = &.{},
        .starts = &.{},
        .order = &.{},
        .arch = .deepseek_v41,
        .gram = hybrid,
    };
    try t.expect(rh.useBf16Down() and rh.preferNax());
    const hs = rh.hessianSource();
    try t.expect(hs.cpu_batch_gate_up != null and hs.cpu_batch_down != null and hs.batch_down != null and !hs.cpu_background);
    rh.arch = .qwen4_exp;
    try t.expect(!rh.useBf16Down());
    rh.arch = .deepseek_v41;
    rh.x.dtype = .f32;
    try t.expect(!rh.useBf16Down());
    rh.x.dtype = .bf16;
    rh.gram = GramPolicy.parse("0", null, false, false);
    try t.expect(!rh.useBf16Down());
    rh.allow_bf16_down = true;
    try t.expect(rh.useBf16Down() and !rh.preferNax());
    rh.gram = GramPolicy.parse("hybrid", null, true, false);
    try t.expect(!rh.useBf16Down());
    rh.gram = GramPolicy.parse("hybrid", "35", false, true);
    try t.expect(rh.useBf16Down() and !rh.preferNax());
    try t.expectEqualStrings("|gram=hybrid_d35_bf16", GramPolicy.parse("hybrid", "35", false, false).tag());
    try t.expectEqualStrings("|gram=hybrid_d35_bf16_simd", GramPolicy.parse("hybrid", "35", false, true).tag());
    try t.expectEqualStrings("|gram=hybrid", GramPolicy.parse("hybrid", null, true, false).tag());
    try t.expectEqualStrings("|gram=hybrid_d100", GramPolicy.parse("hybrid", "100", false, false).tag());
    for ([_][*:0]const u8{ "0", "-1", "101", "256", "bad" }) |raw| try t.expectEqualStrings(hybrid.tag(), GramPolicy.parse("hybrid", raw, false, false).tag());
}

test "hessians_cpu: mirror preserves lower triangle bits across tile boundaries" {
    var matrix: [67 * 67]f32 = undefined;
    for ([_]usize{ 1, 3, 4, 5, 7, 8, 17, 32, 33, 67 }) |n| {
        const out = matrix[0 .. n * n];
        for (out, 0..) |*v, i| v.* = @bitCast(@as(u32, @intCast(i)) *% 0x9e3779b9);
        const original = matrix;
        mirror(out, n);
        for (0..n) |r| for (0..n) |c| {
            const expected = original[@max(r, c) * n + @min(r, c)];
            try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(out[r * n + c])));
        };
    }
}

test "hessians_cpu: widen preserves BF16 bits at byte offsets and vector tails" {
    var bytes: [81]u8 align(16) = undefined;
    var dst: [40]f32 = undefined;
    for (0..2) |offset| {
        const src = std.mem.bytesAsSlice(u16, bytes[offset..][0..80]);
        for (src, 0..) |*v, i| v.* = @as(u16, @intCast(i)) *% 0x7fc1;
        for (0..dst.len + 1) |n| {
            @memset(&dst, -1);
            widen(dst[0..n], src[0..n]);
            for (dst[0..n], src[0..n]) |v, bits|
                try std.testing.expectEqual(@as(u32, bits) << 16, @as(u32, @bitCast(v)));
            if (n < dst.len) try std.testing.expectEqual(-1, dst[n]);
        }
    }
}

test "hessians_cpu: batch and single Gram reuse scratch after growth" {
    const t = std.testing;
    var alloc = t.FailingAllocator.init(t.allocator, .{});
    const a = alloc.allocator();
    const x = [_]f32{ 1, 2, -3, 4, 5, 6, 7, -8, 9 };
    var rh = RowsHessians{
        .allocator = a,
        .ctx = undefined,
        .src = undefined,
        .layer = 0,
        .mtp = false,
        .geom = .{ .experts = 2, .hidden = 3, .inter = 2 },
        .x = .{ .buf = undefined, .rows = 3, .cols = 3, .dtype = .f32 },
        .host_bytes = std.mem.sliceAsBytes(&x),
        .starts = try a.dupe(usize, &.{ 0, 1, 3 }),
        .order = try a.dupe(i32, &.{ 0, 1, 2 }),
    };
    defer rh.deinit();
    var expected: [9]f32 = undefined;
    var got: [9]f32 = undefined;
    var rows: [1]u64 = undefined;
    try rh.batchCpu(&.{0}, &got, &rows, false);
    try rh.batchCpu(&.{1}, &got, &rows, false);
    try t.expectEqual(2, try rh.gramCpu(1, &expected, false));
    alloc.fail_index = alloc.alloc_index;
    @memset(&got, -1);
    try rh.batchCpu(&.{1}, &got, &rows, false);
    try t.expectEqual(2, rows[0]);
    try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&got));
}

test "hessians_cpu: stable routing and batch metadata with empty and capped buckets" {
    const t = std.testing;
    var starts: [5]usize = undefined;
    var order: [6]i32 = undefined;
    try RowsHessians.routeRows(&starts, &order, &.{ 3, 1, 0, 3, 1, 3 }, 2);
    try t.expectEqualSlices(usize, &.{ 0, 1, 3, 3, 6 }, &starts);
    try t.expectEqualSlices(i32, &.{ 1, 0, 2, 0, 1, 2 }, &order);
    const rh = RowsHessians{
        .allocator = t.allocator,
        .ctx = undefined,
        .src = undefined,
        .layer = 0,
        .mtp = false,
        .geom = .{ .experts = 4, .hidden = 3, .inter = 2 },
        .x = undefined,
        .host_bytes = &.{},
        .starts = &starts,
        .order = &order,
        .max_rows = 2,
    };
    var buf: RowsHessians.BatchMeta.Buffer = undefined;
    var ids: [RowsHessians.BatchMeta.capacity + 1]u32 = @splat(2);
    ids[1] = 3;
    ids[2] = 0;
    var rows: [ids.len]u64 = undefined;
    for ([_]usize{ 3, ids.len }) |len| {
        const meta = try rh.batchMeta(ids[0..len], rows[0..len], &buf);
        defer meta.deinit(t.allocator);
        try t.expectEqualSlices(u64, &.{ 0, 2, 1 }, rows[0..3]);
        try t.expectEqualSlices(usize, &.{ 1, 2 }, meta.valid);
        try t.expectEqualSlices(usize, &.{ 3, 1 }, meta.totals[0..2]);
        try t.expectEqualSlices(usize, &.{ 2, 1 }, meta.effs[0..2]);
        try t.expectEqual(3, meta.total_idx);
        try t.expectEqual(2, meta.max_eff);
    }
}
