//! Model-independent tune primitives. Null context selects the host reference.
//! Each Metal call is synchronous. Intermediate STQ activations stay on device.
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;
const metal_ctx = @import("metal_ctx.zig");
const metal_common = @import("tune_metal_common.zig");
const metal = metal_ctx.metal;
const tune_nax = @import("tune_nax.zig");
const types = @import("tune_types.zig");
const Pool = @import("pool.zig").Pool;
const exl3 = @import("sushi_exl3");
const fmt = exl3.format;

pub const Bound = metal_common.Bound;
pub const GpuBuf = metal_common.GpuBuf;
pub const GpuArena = metal_common.GpuArena;
pub const CmdStream = metal_common.CmdStream;

pub const Codebook = enum { pair1, spec1 };

pub const Codes = struct {
    words: []const u16,
    bank: Bank,
    codebook: Codebook,
    /// Optional zero-copy GPU buffer view backing `words` (same bytes; 16-byte aligned offset preferred).
    bound: ?Bound = null,
    /// Optional compact-to-source expert index map (`len == bank.experts`) into a full rate-group `words` buffer.
    expert_ids: ?[]const u32 = null,
};

pub const RaggedMlpBanks = struct {
    gate: Codes,
    up: Codes,
    down: Codes,
    su_gate: []const f32,
    sv_gate: []const f32,
    su_up: []const f32,
    sv_up: []const f32,
    su_down: []const f32,
    sv_down: []const f32,
    in_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
};

pub const RaggedMlpGrads = struct {
    d_route_w_out: []f32,
    d_su_gate: []f32,
    d_sv_gate: []f32,
    d_su_up: []f32,
    d_sv_up: []f32,
    d_su_down: []f32,
    d_sv_down: []f32,
};

pub const RaggedMlpIO = struct {
    /// GPU-resident full token buffers for zero-copy fused gather/scatter_active inside the MLP Batch.
    x_full: Bound,
    y_full: Bound,
    dy_full: ?Bound = null,
    dx_full: ?Bound = null,
    sel: []const i32,
    active_tokens: []const u32,
    csr_starts: []const u32,
    csr_indices: []const u32,
};

pub const LayerExpertGroup = struct {
    first_expert: u32,
    n_experts: u32,
    gate: Codes,
    up: Codes,
    down: Codes,
};

pub const ExpertScaleSpec = struct {
    /// GPU-pinned contiguous F16 base tensor `[experts, width]`.
    base_f16: Bound,
    delta: ?[]const f32 = null,
    group_scales: ?[]const f32 = null,
};

pub const ExpertScaleGradSpec = struct {
    d_delta_accum: ?[]f32 = null,
    d_group_scales_accum: ?[]f32 = null,
};

pub const LayerExpertsParams = struct {
    experts: usize,
    in_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
    groups: []const LayerExpertGroup,
    /// `[experts]` per-expert group id (`0..groups.len-1`).
    group_ids: []const u32,
    group_ids_bound: ?Bound = null,
    /// `[experts]` coverage weight in `[0, 1]`.
    keep: []const f32,
    keep_bound: ?Bound = null,
    su_gate: ExpertScaleSpec,
    sv_gate: ExpertScaleSpec,
    su_up: ExpertScaleSpec,
    sv_up: ExpertScaleSpec,
    su_down: ExpertScaleSpec,
    sv_down: ExpertScaleSpec,
};

pub const LayerExpertsGrads = struct {
    d_route_w_out: []f32,
    su_gate: ExpertScaleGradSpec = .{},
    sv_gate: ExpertScaleGradSpec = .{},
    su_up: ExpertScaleGradSpec = .{},
    sv_up: ExpertScaleGradSpec = .{},
    su_down: ExpertScaleGradSpec = .{},
    sv_down: ExpertScaleGradSpec = .{},
};

pub const HeadKlGrads = struct {
    dx_out: []f32,
    d_suh_accum: []f32,
    d_svh_accum: []f32,
};

pub const Bank = struct {
    experts: usize,
    it: usize,
    ot: usize,
    n: usize,
    order: fmt.TileOrder = .pack,
    window: fmt.Window = .w16,
    /// Explicit SPEC1 table index when the pack selects a table independently of the window.
    table: ?u8 = null,
};

pub const Fold = struct {
    base: []const f32,
    delta: ?[]const f32 = null,
    scales: []const f32,
    keep: []const f32,
    ids: []const u32,

    fn width(f: Fold) !usize {
        if (f.ids.len == 0 or f.keep.len != f.ids.len or f.base.len % f.ids.len != 0 or
            (f.delta != null and f.delta.?.len != f.base.len)) return error.ShapeMismatch;
        for (f.ids) |id| if (id >= f.scales.len) return error.ShapeMismatch;
        return f.base.len / f.ids.len;
    }

    fn unfolded(f: Fold, i: usize, e: usize) f32 {
        return if (f.delta != null and f.keep[e] != 0) f.base[i] * (1 + f.delta.?[i]) else f.base[i];
    }
};

const Q_CHUNK = 512;

/// q and sel cover local rows. kv and ckv cover all sequences, with sequence-local sel indices.
pub const Mqa = struct {
    q: []const f32,
    kv: []const f32,
    ckv: []const f32,
    sel: []const i32,
    sink: []const f32,
    dim: usize,
    seq_len: usize,
    window: usize,
    row_offset: usize = 0,

    fn params(a: Mqa, y: []const f32, lse: []const f32) !Params {
        const d = a.dim;
        const h = a.sink.len;
        if (d == 0 or h == 0 or a.seq_len == 0 or a.kv.len == 0 or a.kv.len % d != 0 or
            a.q.len == 0 or a.q.len % d != 0 or a.q.len / d % h != 0 or
            y.len != a.q.len or lse.len != a.q.len / d) return error.ShapeMismatch;
        const total = a.kv.len / d;
        const rows = lse.len / h;
        if (total % a.seq_len != 0 or rows > total or a.row_offset > total - rows or
            a.sel.len % rows != 0 or a.ckv.len % d != 0 or a.ckv.len / d % (total / a.seq_len) != 0) return error.ShapeMismatch;
        const n = a.ckv.len / d / (total / a.seq_len);
        for (a.sel) |id| if (id >= 0 and id >= n) return error.IndexShapeMismatch;
        return .{
            .n = d,
            .groups = h,
            .k = a.sel.len / rows,
            .length = a.seq_len,
            .rows = a.row_offset,
            .mask = @intCast(n),
            .mult = @intCast(@min(a.window, a.seq_len)),
            .value = 1 / @sqrt(@as(f32, @floatFromInt(d))),
        };
    }

    fn key(a: Mqa, p: Params, r: usize, j: usize, win: usize) ?Key {
        const i = a.row_offset + r;
        if (j < win) return .{ .x = a.kv, .offset = (i + 1 - win + j) * a.dim, .compressed = false };
        const id = a.sel[r * p.k + j - win];
        if (id < 0) return null;
        return .{ .x = a.ckv, .offset = (i / a.seq_len * p.mask + @as(usize, @intCast(id))) * a.dim, .compressed = true };
    }
    const Key = struct { x: []const f32, offset: usize, compressed: bool };
};

pub const MqaGrad = struct { dq: []f32, dkv: []f32, dckv: []f32, dsink: []f32 };
pub const IndexShape = struct {
    seq_len: usize,
    heads: usize,
    dim: usize,
    ratio: usize,
    block_width: usize,
    scale: f32,
    row_offset: usize = 0,
};

fn dot32(x: []const f32, y: []const f32) f32 {
    var s: f32 = 0;
    for (x, y) |a, b| s += a * b;
    return s;
}

pub const AdamwTensorDesc = extern struct {
    offset: u64,
    numel: u64,
    start_block: u32,
    end_block: u32,
    unit_idx: u32,
    lr: f32,
};

pub const AdamwHyper = extern struct {
    n_descs: u32,
    _pad: u32 = 0,
    beta1: f32,
    beta2: f32,
    one_minus_b1: f32,
    one_minus_b2: f32,
    eps: f32,
    weight_decay: f32,
};

pub const SlabReg = struct {
    buf: metal.Buffer,
    ptr: [*]u8,
    cap: usize,
};

/// Contiguous unified-memory slab backing a `[]types.ParamBuf` (256-byte aligned per tensor).
/// Registers itself with `Ops` so every tensor and expert-aligned slice binds zero-copy on GPU.
pub const ParamSlab = struct {
    allocator: std.mem.Allocator,
    ops: ?*Ops = null,
    gpu_buf: ?metal.Buffer = null,
    gpu_cap: usize = 0,
    host_backing: ?[]f32 = null,
    data: []f32 = &.{},
    bufs: []types.ParamBuf = &.{},
    offsets: []usize = &.{},

    pub fn init(a: std.mem.Allocator, ops: ?*Ops, specs: []const types.ParamSpec) !ParamSlab {
        const bufs = try a.alloc(types.ParamBuf, specs.len);
        errdefer a.free(bufs);
        const offsets = try a.alloc(usize, specs.len);
        errdefer a.free(offsets);

        var total: usize = 0;
        for (specs, 0..) |s, i| {
            const off = std.mem.alignForward(usize, total, 64); // 64 floats = 256 bytes
            offsets[i] = off;
            total = try std.math.add(usize, off, s.numel);
        }

        var gpu_buf: ?metal.Buffer = null;
        var gpu_cap: usize = 0;
        var host_backing: ?[]f32 = null;
        var data: []f32 = &.{};

        if (total > 0) {
            const byte_len = try std.math.mul(usize, total, @sizeOf(f32));
            if (ops) |o| {
                if (o.ctx) |ctx| {
                    if (ctx.allocArenaTracked(byte_len)) |buf| {
                        gpu_buf = buf;
                        gpu_cap = byte_len;
                        const raw = buf.bytes()[0..byte_len];
                        const aligned: []align(@alignOf(f32)) u8 = @alignCast(raw);
                        data = std.mem.bytesAsSlice(f32, aligned);
                        o.registerSlab(buf, raw.ptr, byte_len);
                    } else |_| {}
                }
            }
            if (gpu_buf == null) {
                host_backing = try a.alloc(f32, total);
                data = host_backing.?;
            }
            if (gpu_buf != null and ops != null and data.len >= 65536) {
                ops.?.zeroF32(data) catch @memset(data, 0);
            } else {
                @memset(data, 0);
            }
        }

        for (specs, 0..) |s, i| {
            bufs[i] = .{ .data = if (s.numel == 0) &.{} else data[offsets[i]..][0..s.numel] };
        }
        return .{
            .allocator = a,
            .ops = ops,
            .gpu_buf = gpu_buf,
            .gpu_cap = gpu_cap,
            .host_backing = host_backing,
            .data = data,
            .bufs = bufs,
            .offsets = offsets,
        };
    }

    pub fn deinit(self: *ParamSlab) void {
        if (self.gpu_buf) |buf| {
            if (self.ops) |o| {
                o.flush() catch {};
                o.unregisterSlab(buf);
                if (o.ctx) |ctx| ctx.releaseTracked(buf, self.gpu_cap);
            }
            self.gpu_buf = null;
            self.gpu_cap = 0;
        }
        if (self.host_backing) |hb| {
            self.allocator.free(hb);
            self.host_backing = null;
        }
        self.allocator.free(self.bufs);
        self.allocator.free(self.offsets);
        self.data = &.{};
        self.bufs = &.{};
        self.offsets = &.{};
    }

    pub fn bound(self: *const ParamSlab) ?Bound {
        if (self.gpu_buf) |buf| return .{ .buffer = buf, .offset = 0 };
        return null;
    }

    pub fn zero(self: *ParamSlab) !void {
        if (self.data.len == 0) return;
        if (self.gpu_buf != null) {
            if (self.ops) |o| return o.zeroF32(self.data);
        }
        @memset(self.data, 0);
    }
};

pub const Ops = struct {
    allocator: std.mem.Allocator,
    ctx: ?*metal_ctx.Ctx = null,
    arenas: [8]?*const metal_ctx.UnifiedArena = @splat(null),
    slabs: [16]SlabReg = undefined,
    slab_count: usize = 0,
    stream: ?Batch = null,
    stream_depth: u32 = 0,

    pub fn init(a: std.mem.Allocator, ctx: ?*metal_ctx.Ctx) !Ops {
        return .{ .allocator = a, .ctx = ctx };
    }

    pub fn deinit(self: *Ops) void {
        self.flush() catch {};
    }

    /// Opens a command-buffer coalescing scope: pure-GPU zero-copy ops encode into one
    /// shared Metal Pass with memory barriers instead of `commit().wait()` per op.
    pub fn beginStream(self: *Ops) void {
        self.stream_depth += 1;
    }

    /// Commits and waits for any pending coalesced GPU commands immediately.
    pub fn flush(self: *Ops) !void {
        if (self.stream) |*sb| {
            defer {
                sb.deinit();
                self.stream = null;
            }
            try sb.finish();
        }
    }

    /// Exits a coalescing scope, flushing when the outermost scope closes.
    pub fn endStream(self: *Ops) !void {
        if (self.stream_depth > 0) self.stream_depth -= 1;
        if (self.stream_depth == 0) try self.flush();
    }

    /// Non-throwing `defer` counterpart for error unwind paths.
    pub fn endStreamNoErr(self: *Ops) void {
        if (self.stream_depth > 0) self.stream_depth -= 1;
        if (self.stream_depth == 0) self.flush() catch {};
    }

    /// Registers a persistent `UnifiedArena` so any slice living inside it is bound zero-copy
    /// by `Batch.prepare` (zero `acquirePooled`, zero `@memcpy`).
    pub fn registerArena(self: *Ops, arena: *const metal_ctx.UnifiedArena) void {
        for (&self.arenas) |*slot| {
            if (slot.* == arena) return;
        }
        for (&self.arenas) |*slot| {
            if (slot.* == null) {
                slot.* = arena;
                return;
            }
        }
    }

    pub fn clearArenas(self: *Ops) void {
        @memset(&self.arenas, null);
        self.slab_count = 0;
    }

    pub fn registerSlab(self: *Ops, buf: metal.Buffer, ptr: [*]u8, cap: usize) void {
        for (self.slabs[0..self.slab_count]) |s| {
            if (s.buf.raw == buf.raw) return;
        }
        if (self.slab_count < self.slabs.len) {
            self.slabs[self.slab_count] = .{ .buf = buf, .ptr = ptr, .cap = cap };
            self.slab_count += 1;
        }
    }

    pub fn unregisterSlab(self: *Ops, buf: metal.Buffer) void {
        for (0..self.slab_count) |i| {
            if (self.slabs[i].buf.raw == buf.raw) {
                self.slab_count -= 1;
                self.slabs[i] = self.slabs[self.slab_count];
                return;
            }
        }
    }

    pub fn lookupBound(self: *const Ops, ptr: [*]const u8, byte_len: usize) ?Bound {
        if (byte_len == 0) return null;
        for (self.arenas) |slot| {
            if (slot) |arena| {
                if (arena.lookupBound(ptr, byte_len)) |b| return b;
            }
        }
        const addr = @intFromPtr(ptr);
        for (self.slabs[0..self.slab_count]) |s| {
            const base = @intFromPtr(s.ptr);
            if (addr >= base and addr - base <= s.cap and byte_len <= s.cap - (addr - base)) {
                const off = addr - base;
                if (off % 16 == 0) return .{ .buffer = s.buf, .offset = off };
                return null;
            }
        }
        return null;
    }

    /// Returns the registered `SlabReg` containing `[ptr, ptr + byte_len)`, if any.
    pub fn lookupSlab(self: *const Ops, ptr: [*]const u8, byte_len: usize) ?SlabReg {
        if (byte_len == 0) return null;
        const addr = @intFromPtr(ptr);
        for (self.slabs[0..self.slab_count]) |s| {
            const base = @intFromPtr(s.ptr);
            if (addr >= base and addr - base <= s.cap and byte_len <= s.cap - (addr - base)) {
                return s;
            }
        }
        return null;
    }

    fn batch(self: *const Ops, ctx: *metal_ctx.Ctx) Batch {
        return .{ .ctx = ctx, .ops = self };
    }

    const BatchScope = struct {
        ops: *Ops,
        local: Batch = undefined,
        coalesced: bool = false,
        finished: bool = false,

        fn get(self: *BatchScope) *Batch {
            return if (self.coalesced) &self.ops.stream.? else &self.local;
        }

        fn finish(self: *BatchScope) !void {
            self.finished = true;
            if (self.coalesced) {
                if (self.ops.stream) |*sb| {
                    if (sb.has_host_dst) try self.ops.flush();
                }
            } else {
                defer self.local.deinit();
                try self.local.finish();
            }
        }

        fn deinit(self: *BatchScope) void {
            if (self.finished) return;
            if (self.coalesced) {
                self.ops.flush() catch {};
            } else {
                self.local.deinit();
            }
        }
    };

    fn openBatch(self: *Ops, ctx: *metal_ctx.Ctx, allow_coalesce: bool, est_slots: usize) !BatchScope {
        if (allow_coalesce and self.stream_depth > 0) {
            if (self.stream) |*sb| {
                if (sb.used + est_slots > 64 or sb.pooled_bytes >= (512 << 20)) {
                    try self.flush();
                }
            }
            if (self.stream == null) {
                self.stream = self.batch(ctx);
            }
            return .{ .ops = self, .coalesced = true };
        }
        if (self.stream != null) try self.flush();
        return .{ .ops = self, .local = self.batch(ctx), .coalesced = false };
    }

    fn runGpu(self: *Ops, ctx: *metal_ctx.Ctx, comptime name: [:0]const u8, count: usize, p: Params, args: anytype) !void {
        if (count == 0) return;
        var scope = try self.openBatch(ctx, true, args.len);
        defer scope.deinit();
        const b = scope.get();
        const buffers = try b.prepare(args);
        try b.encode(name, count, p, &buffers);
        try scope.finish();
    }

    fn runGpuSync(self: *Ops, ctx: *metal_ctx.Ctx, comptime name: [:0]const u8, count: usize, p: Params, args: anytype) !void {
        if (count == 0) return;
        var scope = try self.openBatch(ctx, false, args.len);
        defer scope.deinit();
        const b = scope.get();
        const buffers = try b.prepare(args);
        try b.encode(name, count, p, &buffers);
        try scope.finish();
    }

    fn runCommon1D(self: *Ops, ctx: *metal_ctx.Ctx, comptime name: [:0]const u8, threads: usize, params: anytype, args: anytype) !void {
        if (threads == 0) return;
        var scope = try self.openBatch(ctx, true, args.len);
        defer scope.deinit();
        const b = scope.get();
        const buffers = try b.prepare(args);
        try b.encodeCommon1D(name, threads, params, &buffers, true);
        try scope.finish();
    }

    fn runCommonSimdRows(self: *Ops, ctx: *metal_ctx.Ctx, comptime name: [:0]const u8, num_rows: usize, params: anytype, args: anytype) !void {
        if (num_rows == 0) return;
        var scope = try self.openBatch(ctx, true, args.len);
        defer scope.deinit();
        const b = scope.get();
        const buffers = try b.prepare(args);
        try b.encodeCommonSimdRows(name, num_rows, params, &buffers, true);
        try scope.finish();
    }

    /// Full-vocab KL(softmax(t_logits) || softmax(s_logits)) and in-place d_s_logits = (p_S - p_T) * (seed / denom).
    pub fn klLossAndDLogits(
        self: *Ops,
        s_logits_inout: []f32,
        t_logits: []const f32,
        rows: usize,
        vocab: usize,
        seed: f32,
        denom: f64,
    ) !f64 {
        return self.klTopKLossAndDLogits(s_logits_inout, t_logits, null, rows, vocab, vocab, seed, denom);
    }

    /// Sparse teacher logits are normalized over k distinct column IDs per row.
    /// The student always normalizes over the full vocabulary.
    pub fn klTopKLossAndDLogits(self: *Ops, s: []f32, t: []const f32, ids: ?[]const u32, rows: usize, vocab: usize, k: usize, seed: f32, denom: f64) !f64 {
        if (!(denom > 0) or !std.math.isFinite(denom) or !std.math.isFinite(seed)) return error.ShapeMismatch;
        if (rows == 0 or vocab == 0) return 0;
        if (k == 0 or k > vocab or s.len < rows * vocab or t.len < rows * k) return error.ShapeMismatch;
        if (ids) |idx| {
            if (idx.len != rows * k) return error.ShapeMismatch;
            const seen = try self.allocator.alloc(bool, vocab);
            defer self.allocator.free(seen);
            @memset(seen, false);
            for (0..rows) |r| {
                const columns = idx[r * k ..][0..k];
                for (columns) |c| {
                    if (c >= vocab or seen[c]) return error.ShapeMismatch;
                    seen[c] = true;
                }
                for (columns) |c| seen[c] = false;
            }
        } else if (k != vocab) return error.ShapeMismatch;
        const scale = @as(f64, seed) / denom;
        var total: f64 = 0;
        if (self.ctx) |ctx| {
            const losses = try self.allocator.alloc(f32, rows);
            defer self.allocator.free(losses);
            try self.runGpuSync(ctx, "kl", rows, .{ .n = vocab, .k = k, .flag = @intFromBool(ids != null), .value = @floatCast(scale) }, .{ update(s[0 .. rows * vocab]), read(t[0 .. rows * k]), read(ids orelse &.{}), write(losses) });
            for (losses) |loss| total += loss;
            return total;
        }
        for (0..rows) |r| {
            const a = s[r * vocab ..][0..vocab];
            const b = t[r * k ..][0..k];
            const ma: f64 = std.mem.max(f32, a);
            const mb: f64 = std.mem.max(f32, b);
            var za: f64 = 0;
            var zb: f64 = 0;
            for (a) |v| za += @exp(@as(f64, v) - ma);
            for (b) |v| zb += @exp(@as(f64, v) - mb);
            const la = @log(za);
            const lb = @log(zb);
            if (ids) |idx| {
                for (b, idx[r * k ..][0..k]) |v, c| {
                    const lp = @as(f64, v) - mb - lb;
                    total += @exp(lp) * (lp - (@as(f64, a[c]) - ma - la));
                }
                for (a) |*v| v.* = @floatCast(@exp(@as(f64, v.*) - ma - la) * scale);
                for (b, idx[r * k ..][0..k]) |v, c| a[c] -= @floatCast(@exp(@as(f64, v) - mb - lb) * scale);
            } else for (a, b) |*v, w| {
                const ls = @as(f64, v.*) - ma - la;
                const lt = @as(f64, w) - mb - lb;
                const pt = @exp(lt);
                total += pt * (lt - ls);
                v.* = @floatCast((@exp(ls) - pt) * scale);
            }
        }
        return total;
    }

    pub fn rmsNormFwd(self: *Ops, x: []const f32, w: []const f32, out: []f32, inv_rms_out: []f32, rows: usize, dim: usize, eps: f32) !void {
        return self.rmsNormFwdOpt(x, w, out, inv_rms_out, rows, dim, eps, false);
    }

    pub fn rmsNormFwdOpt(self: *Ops, x: []const f32, w: []const f32, out: []f32, inv_rms_out: []f32, rows: usize, dim: usize, eps: f32, round_bf16: bool) !void {
        if (dim == 0 or x.len < rows * dim or w.len != dim or out.len < rows * dim or inv_rms_out.len < rows) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runCommonSimdRows(ctx, "rms_fwd", rows, .{ dim, @as(u32, @bitCast(eps)), @intFromBool(round_bf16), @as(u32, 0) }, .{ read(x[0 .. rows * dim]), read(w), write(out[0 .. rows * dim]), write(inv_rms_out[0..rows]) });
        const width: f32 = @floatFromInt(dim);
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            const yr = out[r * dim ..][0..dim];
            var sq: f32 = 0.0;
            for (xr) |v| sq += v * v;
            const inv: f32 = 1.0 / @sqrt(sq / width + eps);
            inv_rms_out[r] = inv;
            for (xr, w, yr) |xv, wv, *yv| {
                const val = xv * inv * wv;
                yv.* = if (round_bf16) bf16RoundF32(val) else val;
            }
        }
    }

    pub fn rmsNormBwd(self: *Ops, x: []const f32, w: []const f32, inv_rms: []const f32, dy: []const f32, dx_out: []f32, dw_accum: []f32, rows: usize, dim: usize) !void {
        return self.rmsNormBwdOpt(x, w, inv_rms, dy, dx_out, dw_accum, rows, dim, false);
    }

    pub fn rmsNormBwdOpt(self: *Ops, x: []const f32, w: []const f32, inv_rms: []const f32, dy: []const f32, dx_out: []f32, dw_accum: []f32, rows: usize, dim: usize, add_dx: bool) !void {
        if (dim == 0 or x.len < rows * dim or w.len != dim or inv_rms.len < rows or dy.len < rows * dim or dx_out.len < rows * dim or dw_accum.len != dim) return error.ShapeMismatch;
        if (self.ctx) |ctx| {
            if (rows == 0) return;
            var scope = try self.openBatch(ctx, true, 6);
            defer scope.deinit();
            const b_ctx = scope.get();
            const dx_arg = if (add_dx) update(dx_out[0 .. rows * dim]) else write(dx_out[0 .. rows * dim]);
            const b = try b_ctx.prepare(.{ read(x[0 .. rows * dim]), read(w), read(inv_rms[0..rows]), read(dy[0 .. rows * dim]), dx_arg, update(dw_accum) });
            try b_ctx.encodeCommonSimdRows("rms_dx", rows, .{ dim, @intFromBool(add_dx), @as(u32, 0) }, b[0..5], true);
            try b_ctx.encodeCommon1D("rms_dw", dim, .{ dim, rows, @as(u32, 1) }, &.{ b[0], b[2], b[3], b[5] }, true);
            return scope.finish();
        }
        const width: f32 = @floatFromInt(dim);
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            const dyr = dy[r * dim ..][0..dim];
            const dxr = dx_out[r * dim ..][0..dim];
            const inv: f32 = inv_rms[r];
            var projection: f32 = 0.0;
            for (xr, w, dyr, dw_accum) |xv, wv, dyv, *dwv| {
                const x_norm = xv * inv;
                dwv.* += dyv * x_norm;
                projection += dyv * wv * xv;
            }
            const coeff = projection * inv * inv * inv / width;
            for (xr, w, dyr, dxr) |xv, wv, dyv, *dxv| {
                const val = dyv * wv * inv - xv * coeff;
                dxv.* = if (add_dx) dxv.* + val else val;
            }
        }
    }

    pub fn clampedSwigluFwd(self: *Ops, gate: []const f32, up: []const f32, out: []f32, limit: f32) !void {
        return self.clampedSwigluFwdOpt(gate, up, out, limit, false);
    }

    pub fn clampedSwigluFwdOpt(self: *Ops, gate: []const f32, up: []const f32, out: []f32, limit: f32, round_bf16: bool) !void {
        if (gate.len != up.len or gate.len != out.len) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runGpu(ctx, "swiglu", blocks(gate.len), .{ .n = gate.len, .value = limit, .flag = @intFromBool(round_bf16) }, .{ read(gate), read(up), write(out) });
        const has_lim = limit > 0.0 and std.math.isFinite(limit);
        for (gate, up, out) |g, u, *y| {
            const gc: f64 = if (has_lim and g > limit) limit else g;
            const uc: f64 = if (has_lim and u > limit) limit else if (has_lim and u < -limit) -limit else u;
            const sig = 1.0 / (1.0 + @exp(-gc));
            const val: f32 = @floatCast(gc * sig * uc);
            y.* = if (round_bf16) bf16RoundF32(val) else val;
        }
    }

    pub fn clampedSwigluBwd(self: *Ops, gate: []const f32, up: []const f32, dy: []const f32, dgate_out: []f32, dup_out: []f32, limit: f32) !void {
        if (gate.len != up.len or gate.len != dy.len or gate.len != dgate_out.len or gate.len != dup_out.len) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runGpu(ctx, "swiglu_grad", blocks(gate.len), .{ .n = gate.len, .value = limit }, .{ read(gate), read(up), read(dy), write(dgate_out), write(dup_out) });
        const has_lim = limit > 0.0 and std.math.isFinite(limit);
        for (gate, up, dy, dgate_out, dup_out) |g, u, g_out, *dg, *du| {
            if (std.math.isNan(g) or std.math.isNan(u)) {
                dg.* = std.math.nan(f32);
                du.* = dg.*;
                continue;
            }
            const g_sat = has_lim and g > limit;
            const u_sat = has_lim and (u > limit or u < -limit);
            const gc: f64 = if (g_sat) limit else g;
            const uc: f64 = if (has_lim and u > limit) limit else if (has_lim and u < -limit) -limit else u;
            const sig = 1.0 / (1.0 + @exp(-gc));
            const silu = gc * sig;
            const dsilu = sig * (1.0 + gc * (1.0 - sig));
            dg.* = if (g_sat) 0.0 else @floatCast(@as(f64, g_out) * uc * dsilu);
            du.* = if (u_sat) 0.0 else @floatCast(@as(f64, g_out) * silu);
        }
    }

    pub fn hadamard128(self: *Ops, data: []f32, rows: usize, dim: usize) !void {
        if (dim % 128 != 0 or data.len < rows * dim) return error.ShapeMismatch;
        if (self.ctx) |ctx| {
            if (rows == 0 or dim == 0) return;
            var scope = try self.openBatch(ctx, true, 1);
            defer scope.deinit();
            const b_ctx = scope.get();
            const b = try b_ctx.prepare(.{update(data[0 .. rows * dim])});
            try b_ctx.encodeCommon1D("hadamard128", rows * (dim / 4), .{ dim, @as(u32, 0), @as(u32, 3), @as(u32, 0), @as(u32, 0), @as(u32, 0) }, &.{ b[0], b[0], b[0], b[0] }, true);
            return scope.finish();
        }
        for (0..rows) |r| {
            const row = data[r * dim ..][0..dim];
            var off: usize = 0;
            while (off < dim) : (off += 128) {
                exl3.format.hadamard128(row[off..][0..128]);
            }
        }
    }

    /// Forward y = H(H(x * suh) @ A) * svh. Saves z = H(H(x * suh) @ A) in `z_out` if non-null.
    pub fn stqLinearFwd(
        self: *Ops,
        x: []const f32,
        a_inner: []const f32,
        suh: []const f32,
        svh: []const f32,
        y_out: []f32,
        z_out: ?[]f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.stqGroupedLinearFwd(x, a_inner, suh, svh, y_out, z_out, rows, 1, in_dim, out_dim);
    }

    /// Zero-transpose backward: given dy and saved z, computes dx, accumulates d_suh and d_svh.
    pub fn stqLinearBwd(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        a_inner: []const f32,
        suh: []const f32,
        svh: []const f32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.stqGroupedLinearBwd(x, z, a_inner, suh, svh, dy, dx_out, d_suh_accum, d_svh_accum, rows, 1, in_dim, out_dim);
    }

    /// Interleaved [rows, groups, in] activations, [groups, in, out] weights.
    pub fn stqGroupedLinearFwd(self: *Ops, x: []const f32, a: []const f32, u: []const f32, v: []const f32, y: []f32, z: ?[]f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize) !void {
        return self.linear(x, a, u, v, y, z, null, rows, groups, in_dim, out_dim, false, false);
    }

    pub fn stqGroupedLinearBwd(self: *Ops, x: []const f32, z: []const f32, a: []const f32, u: []const f32, v: []const f32, dy: []const f32, dx: []f32, du: []f32, dv: []f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize) !void {
        return self.linear(dy, a, v, u, dx, null, .{ .x = x, .z = z, .du = du, .dv = dv }, rows, groups, out_dim, in_dim, false, false);
    }

    pub fn stqGroupedLinearBwdOpt(self: *Ops, x: []const f32, z: []const f32, a: []const f32, u: []const f32, v: []const f32, dy: []const f32, dx: []f32, du: []f32, dv: []f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize, add_dx: bool) !void {
        return self.linear(dy, a, v, u, dx, null, .{ .x = x, .z = z, .du = du, .dv = dv }, rows, groups, out_dim, in_dim, false, add_dx);
    }

    /// Narrow STQ rounds scales and both GEMM boundaries to half. The
    /// Hadamards and straight-through scale gradients remain in FP32.
    pub fn stqLinearF16Fwd(
        self: *Ops,
        x: []const f32,
        a_f16: []const f16,
        suh: []const f32,
        svh: []const f32,
        y_out: []f32,
        z_out: ?[]f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.stqGroupedLinearF16Fwd(x, a_f16, suh, svh, y_out, z_out, rows, 1, in_dim, out_dim);
    }

    /// Zero-transpose backward: given dy and saved z, computes dx, accumulates d_suh and d_svh.
    pub fn stqLinearF16Bwd(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        a_f16: []const f16,
        suh: []const f32,
        svh: []const f32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.stqGroupedLinearF16Bwd(x, z, a_f16, suh, svh, dy, dx_out, d_suh_accum, d_svh_accum, rows, 1, in_dim, out_dim);
    }

    /// Interleaved [rows, groups, in] activations, [groups, in, out] weights.
    pub fn stqGroupedLinearF16Fwd(self: *Ops, x: []const f32, a: []const f16, u: []const f32, v: []const f32, y: []f32, z: ?[]f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize) !void {
        return self.linear(x, a, u, v, y, z, null, rows, groups, in_dim, out_dim, false, false);
    }

    pub fn stqGroupedLinearF16FwdOpt(self: *Ops, x: []const f32, a: []const f16, u: []const f32, v: []const f32, y: []f32, z: ?[]f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize, round_bf16: bool) !void {
        return self.linear(x, a, u, v, y, z, null, rows, groups, in_dim, out_dim, round_bf16, false);
    }

    pub fn stqGroupedLinearF16Bwd(self: *Ops, x: []const f32, z: []const f32, a: []const f16, u: []const f32, v: []const f32, dy: []const f32, dx: []f32, du: []f32, dv: []f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize) !void {
        return self.linear(dy, a, v, u, dx, null, .{ .x = x, .z = z, .du = du, .dv = dv }, rows, groups, out_dim, in_dim, false, false);
    }

    pub fn stqGroupedLinearF16BwdOpt(self: *Ops, x: []const f32, z: []const f32, a: []const f16, u: []const f32, v: []const f32, dy: []const f32, dx: []f32, du: []f32, dv: []f32, rows: usize, groups: usize, in_dim: usize, out_dim: usize, add_dx: bool) !void {
        return self.linear(dy, a, v, u, dx, null, .{ .x = x, .z = z, .du = du, .dv = dv }, rows, groups, out_dim, in_dim, false, add_dx);
    }

    fn operand(comptime narrow: bool, v: f32) f32 {
        return if (narrow) @as(f16, @floatCast(v)) else v;
    }

    pub fn gemmF32(self: *Ops, a: []const f32, b: []const f32, out: []f32, m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool, accumulate: bool) !void {
        return self.gemm(a, b, out, m, n, k, trans_a, trans_b, accumulate);
    }

    pub fn gemmBf16ToF32(self: *Ops, a: []const f32, b_bf16: []const u16, out: []f32, m: usize, n: usize, k: usize, trans_b: bool) !void {
        return self.gemm(a, b_bf16, out, m, n, k, false, trans_b, false);
    }

    pub fn gemmBf16ToF32Bound(self: *Ops, a: []const f32, b_bf16: []const u16, b_bound: ?Bound, out: []f32, m: usize, n: usize, k: usize, trans_b: bool) !void {
        if (k == 0 or m > a.len / k or n > b_bf16.len / k or (n != 0 and m > out.len / n)) return error.ShapeMismatch;
        if (m == 0 or n == 0) return;
        const y = out[0 .. m * n];
        if (self.ctx) |ctx| {
            if (trans_b and tune_nax.available(ctx)) {
                var scope = try self.openBatch(ctx, true, 3);
                defer scope.deinit();
                const b_ctx = scope.get();
                const b = try b_ctx.prepare(.{ read(a[0 .. m * k]), readOrBound(b_bf16[0 .. k * n], b_bound), write(y) });
                try tune_nax.encodeDenseBf16Nt(ctx, b_ctx.beginPass(), b[0], b[1], b[2], m, n, k, false);
                return scope.finish();
            }
            const p = Params{ .rows = m, .n = n, .k = k, .groups = 1, .flag = @intFromBool(trans_b) };
            const count = tiles64(m) * tiles64(n);
            const args = .{ read(a[0 .. m * k]), readOrBound(b_bf16[0 .. k * n], b_bound), write(y) };
            return if (trans_b) self.runGpu(ctx, "dense_bf16_nt", count, p, args) else self.runGpu(ctx, "dense_bf16", count, p, args);
        }
        return self.gemm(a, b_bf16, out, m, n, k, false, trans_b, false);
    }

    fn gemm(self: *Ops, a: []const f32, b: anytype, out: []f32, m: usize, n: usize, k: usize, ta: bool, tb: bool, add: bool) !void {
        const bf = @TypeOf(b) == []const u16;
        if (k == 0 or m > a.len / k or n > b.len / k or (n != 0 and m > out.len / n)) return error.ShapeMismatch;
        if (m == 0 or n == 0) return;
        const y = out[0 .. m * n];
        if (self.ctx) |ctx| {
            // Keep FP32 GEMMs (router, HyperConnection, dense projections) on true IEEE-754 FP32
            // Metal 3.2 `simdgroup_float8x8` (`linear_mm*`) rather than Metal 4 NAX `relaxed_precision=true`
            // (10-bit TF32 mantissa truncation), matching `MLX_ENABLE_TF32=0` for DSv4.1 stability.
            const p = Params{
                .rows = m,
                .n = n,
                .k = k,
                .groups = 1,
                .flag = @intFromBool(tb),
                .mask = @intFromBool(ta),
                .mult = @intFromBool(add),
            };
            const count = tiles64(m) * tiles64(n);
            const args = .{ read(a[0 .. m * k]), read(b[0 .. k * n]), if (add) update(y) else write(y) };
            if (bf) {
                return if (tb) self.runGpu(ctx, "dense_bf16_nt", count, p, args) else self.runGpu(ctx, "dense_bf16", count, p, args);
            }
            return if (tb) self.runGpu(ctx, "linear_mm_nt", count, p, args) else self.runGpu(ctx, "linear_mm", count, p, args);
        }
        if (comptime @import("builtin").os.tag == .macos) {
            const max_c_int: usize = std.math.maxInt(c_int);
            if (m *| n *| k >= 4096 and m <= max_c_int and n <= max_c_int and k <= max_c_int) {
                const blas = struct {
                    extern "c" fn cblas_sgemm(order: c_int, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
                };
                const b_f32 = if (bf) blk: {
                    const buf = try self.allocator.alloc(f32, k * n);
                    for (buf, b[0 .. k * n]) |*dst, w| dst.* = @bitCast(@as(u32, w) << 16);
                    break :blk buf;
                } else b[0 .. k * n];
                defer if (bf) self.allocator.free(b_f32);
                blas.cblas_sgemm(
                    101,
                    if (ta) 112 else 111,
                    if (tb) 112 else 111,
                    @intCast(m),
                    @intCast(n),
                    @intCast(k),
                    1.0,
                    a.ptr,
                    @intCast(if (ta) m else k),
                    b_f32.ptr,
                    @intCast(if (tb) k else n),
                    if (add) 1.0 else 0.0,
                    y.ptr,
                    @intCast(n),
                );
                return;
            }
        }
        for (0..m) |i| for (0..n) |j| {
            var sum: f32 = 0;
            for (0..k) |h| {
                const w = b[if (tb) j * k + h else h * n + j];
                const value: f32 = if (bf) @bitCast(@as(u32, w) << 16) else w;
                sum += a[if (ta) h * m + i else i * k + h] * value;
            }
            y[i * n + j] = if (add) y[i * n + j] + sum else sum;
        };
    }

    const Back = struct { x: []const f32, z: []const f32, du: []f32, dv: []f32 };

    fn linear(self: *Ops, x: []const f32, a: anytype, left: []const f32, right: []const f32, y: []f32, save: ?[]f32, back: ?Back, m: usize, g: usize, k: usize, n: usize, round_bf16: bool, add_y: bool) !void {
        if (g == 0 or k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or left.len != g *| k or right.len != g *| n) return error.ShapeMismatch;
        const narrow = @TypeOf(a) == []const f16 or @TypeOf(a) == []f16;
        const cols = right.len;
        const inner = left.len;
        if (x.len < m *| inner or a.len < inner *| n or y.len < m *| cols) return error.ShapeMismatch;
        if (save) |z| if (z.len < m * cols) return error.ShapeMismatch;
        if (back) |d| {
            if (d.x.len < m * cols or d.z.len < m * inner or d.du.len != cols or d.dv.len != inner) return error.ShapeMismatch;
        }
        if (m == 0) return;
        const hs_flag: u32 = @as(u32, @intFromBool(narrow)) | (@as(u32, @intFromBool(add_y)) << 1) | (@as(u32, @intFromBool(round_bf16)) << 2);
        if (self.ctx) |ctx| {
            var scope = try self.openBatch(ctx, true, 11);
            defer scope.deinit();
            const b_ctx = scope.get();
            const y_arg = if (add_y) update(y[0 .. m * cols]) else write(y[0 .. m * cols]);
            const b = try b_ctx.prepare(.{ read(x[0 .. m * inner]), read(a[0 .. inner * n]), read(left), read(right), y_arg, Arg{ .size = m * inner * @sizeOf(@TypeOf(a[0])) }, if (save) |s| write(s[0 .. m * cols]) else scratch(m * cols) });
            const grads = if (back) |d| try b_ctx.prepare(.{ read(d.z[0 .. m * inner]), read(d.x[0 .. m * cols]), update(d.dv), update(d.du) }) else undefined;
            const nt = back != null;
            try b_ctx.encode(if (narrow) "scale_had_f16" else "scale_had", m * inner / 128, .{ .n = inner }, &.{ b[0], b[2], b[5] });
            if (narrow) {
                try encodeLinearMmF16(b_ctx, b[5], b[1], b[6], m, g, k, n, nt);
            } else {
                const p = Params{ .rows = m, .n = n, .k = k, .groups = g, .flag = @intFromBool(nt) };
                if (nt) {
                    try b_ctx.encode("linear_mm_nt", g * tiles64(m) * tiles64(n), p, &.{ b[5], b[1], b[6] });
                } else {
                    try b_ctx.encode("linear_mm", g * tiles64(m) * tiles64(n), p, &.{ b[5], b[1], b[6] });
                }
            }
            try b_ctx.encode("had_scale", m * cols / 128, .{ .n = cols, .flag = hs_flag }, &.{ b[6], b[3], b[4] });
            if (back != null) {
                try b_ctx.encode("scale_grad", blocks(inner), .{ .n = inner, .rows = m }, &.{ b[0], grads[0], grads[2] });
                try b_ctx.encode("scale_grad", blocks(cols), .{ .n = cols, .rows = m }, &.{ b[6], grads[1], grads[3] });
            }
            return scope.finish();
        }
        const tmp = try self.allocator.alloc(f32, m * inner);
        defer self.allocator.free(tmp);
        for (0..tmp.len) |i| {
            tmp[i] = x[i] * operand(narrow, left[i % inner]);
            if (back) |d| d.dv[i % inner] += x[i] * d.z[i];
        }
        try self.hadamard128(tmp, m, inner);
        if (narrow) for (tmp) |*v| {
            v.* = operand(true, v.*);
        };
        const z_tmp = if (save == null and add_y) try self.allocator.alloc(f32, m * cols) else null;
        defer if (z_tmp) |zt| self.allocator.free(zt);
        const z = save orelse z_tmp orelse y;
        if (comptime @import("builtin").os.tag == .macos) {
            const max_c_int: usize = std.math.maxInt(c_int);
            const gk = g *| k;
            const gn = g *| n;
            if (narrow and m *| n *| k >= 4096 and m <= max_c_int and n <= max_c_int and k <= max_c_int and gk <= max_c_int and gn <= max_c_int) {
                const blas = struct {
                    extern "c" fn cblas_sgemm(order: c_int, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
                };
                const bank_f32 = try self.allocator.alloc(f32, k * n);
                defer self.allocator.free(bank_f32);
                const tb = back != null;
                for (0..g) |grp| {
                    const bank = a[grp * k * n ..][0 .. k * n];
                    for (bank_f32, bank) |*dst, v| dst.* = v;
                    blas.cblas_sgemm(
                        101,
                        111,
                        if (tb) 112 else 111,
                        @intCast(m),
                        @intCast(n),
                        @intCast(k),
                        1.0,
                        tmp.ptr + grp * k,
                        @intCast(g * k),
                        bank_f32.ptr,
                        @intCast(if (tb) k else n),
                        0.0,
                        z.ptr + grp * n,
                        @intCast(g * n),
                    );
                }
                for (z[0 .. m * cols]) |*v| v.* = operand(true, v.*);
            } else {
                for (0..m * g) |r| {
                    const bank = a[r % g * k * n ..];
                    for (0..n) |j| {
                        const Acc = if (narrow) f32 else f64;
                        var acc: Acc = 0;
                        for (0..k) |i| acc += @as(Acc, tmp[r * k + i]) * bank[if (back != null) j * k + i else i * n + j];
                        z[r * n + j] = operand(narrow, @floatCast(acc));
                    }
                }
            }
        } else {
            for (0..m * g) |r| {
                const bank = a[r % g * k * n ..];
                for (0..n) |j| {
                    const Acc = if (narrow) f32 else f64;
                    var acc: Acc = 0;
                    for (0..k) |i| acc += @as(Acc, tmp[r * k + i]) * bank[if (back != null) j * k + i else i * n + j];
                    z[r * n + j] = operand(narrow, @floatCast(acc));
                }
            }
        }
        try self.hadamard128(z, m, cols);
        for (0..m * cols) |i| {
            if (back) |d| d.du[i % cols] += z[i] * d.x[i];
            const out_v = z[i] * operand(narrow, right[i % cols]);
            const fin = if (round_bf16) bf16RoundF32(out_v) else out_v;
            y[i] = if (add_y) y[i] + fin else fin;
        }
    }

    pub fn decodePair1Inner(self: *Ops, codes: []const u16, out: []f16, b: Bank) !void {
        return self.decode(codes, out, b, true);
    }
    pub fn decodeSpec1Inner(self: *Ops, codes: []const u16, out: []f16, b: Bank) !void {
        return self.decode(codes, out, b, false);
    }

    /// Decode compressed STQ codes directly into a caller-owned GPU buffer (zero host F16 copy).
    pub fn decodeCodesIntoBound(self: *Ops, codes: Codes, dst: Bound) !void {
        const dp = try decodeParams(codes.words.len, codes.bank, codes.codebook == .pair1, codes.expert_ids);
        const ctx = self.ctx orelse return error.ShapeMismatch;
        var scope = try self.openBatch(ctx, false, 3);
        defer scope.deinit();
        const b_ctx = scope.get();
        const b = try b_ctx.prepare(.{ readOrBound(codes.words, codes.bound), boundRead(dst), read(codes.expert_ids orelse &.{}) });
        try b_ctx.encode("decode_inner", dp.count, dp.p, &b);
        return scope.finish();
    }

    fn decode(self: *Ops, codes: []const u16, out: []f16, b: Bank, pair: bool) !void {
        return self.decodeIndexed(codes, out, b, pair, null);
    }

    fn decodeIndexed(self: *Ops, codes: []const u16, out: []f16, b: Bank, pair: bool, expert_ids: ?[]const u32) !void {
        const dp = try decodeParams(codes.len, b, pair, expert_ids);
        if (out.len != dp.count * 256) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runGpuSync(ctx, "decode_inner", dp.count, dp.p, .{ read(codes), write(out), read(expert_ids orelse &.{}) });
        var tile: [256]u16 = undefined;
        for (0..b.experts) |e| {
            const src_e: usize = if (expert_ids) |ids| ids[e] else e;
            for (0..b.it) |i| for (0..b.ot) |o| {
                const t = src_e * b.it * b.ot + switch (b.order) {
                    .pack => i * b.ot + o,
                    .pair_major => (o / 2 * b.it + i) * 2 + o % 2,
                };
                fmt.decodeTile(codes[t * b.n ..][0..b.n], dp.rate, dp.dec, &tile);
                for (0..16) |r| for (0..16) |c| {
                    out[((e * b.it + i) * 16 + r) * b.ot * 16 + o * 16 + c] = @bitCast(tile[r * 16 + c]);
                };
            };
        }
    }

    /// Fused STQ forward from compressed codes: decodes inner F16 weights into GPU-only scratch
    /// inside one Metal Batch (zero host F16 weight bounce).
    pub fn stqLinearCodesFwd(
        self: *Ops,
        x: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        y_out: []f32,
        z_out: ?[]f32,
        rows: usize,
        groups: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.linearCodes(x, codes, suh, svh, y_out, z_out, null, rows, groups, in_dim, out_dim, false, false);
    }

    pub fn stqLinearCodesFwdOpt(
        self: *Ops,
        x: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        y_out: []f32,
        z_out: ?[]f32,
        rows: usize,
        groups: usize,
        in_dim: usize,
        out_dim: usize,
        round_bf16: bool,
    ) !void {
        return self.linearCodes(x, codes, suh, svh, y_out, z_out, null, rows, groups, in_dim, out_dim, round_bf16, false);
    }

    /// Fused STQ backward from compressed codes: decodes inner F16 weights into GPU-only scratch
    /// inside one Metal Batch (zero host F16 weight bounce).
    pub fn stqLinearCodesBwd(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        rows: usize,
        groups: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.linearCodes(dy, codes, svh, suh, dx_out, null, .{ .x = x, .z = z, .du = d_suh_accum, .dv = d_svh_accum }, rows, groups, out_dim, in_dim, false, false);
    }

    pub fn stqLinearCodesBwdOpt(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        rows: usize,
        groups: usize,
        in_dim: usize,
        out_dim: usize,
        add_dx: bool,
    ) !void {
        return self.linearCodes(dy, codes, svh, suh, dx_out, null, .{ .x = x, .z = z, .du = d_suh_accum, .dv = d_svh_accum }, rows, groups, out_dim, in_dim, false, add_dx);
    }

    fn linearCodes(
        self: *Ops,
        x: []const f32,
        codes: Codes,
        left: []const f32,
        right: []const f32,
        y: []f32,
        save: ?[]f32,
        back: ?Back,
        m: usize,
        g: usize,
        k: usize,
        n: usize,
        round_bf16: bool,
        add_y: bool,
    ) !void {
        if (g == 0 or k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or left.len != g *| k or right.len != g *| n) return error.ShapeMismatch;
        const in_dim = if (back != null) n else k;
        const out_dim = if (back != null) k else n;
        if (codes.bank.experts != g or codes.bank.it * 16 != in_dim or codes.bank.ot * 16 != out_dim) return error.ShapeMismatch;
        const dp = try decodeParams(codes.words.len, codes.bank, codes.codebook == .pair1, codes.expert_ids);
        const cols = right.len;
        const inner = left.len;
        if (x.len < m *| inner or y.len < m *| cols) return error.ShapeMismatch;
        if (save) |z| if (z.len < m * cols) return error.ShapeMismatch;
        if (back) |d| {
            if (d.x.len < m * cols or d.z.len < m * inner or d.du.len != cols or d.dv.len != inner) return error.ShapeMismatch;
        }
        if (m == 0) return;
        const hs_flag: u32 = 1 | (@as(u32, @intFromBool(add_y)) << 1) | (@as(u32, @intFromBool(round_bf16)) << 2);
        if (self.ctx) |ctx| {
            var scope = try self.openBatch(ctx, true, 13);
            defer scope.deinit();
            const b_ctx = scope.get();
            const y_arg = if (add_y) update(y[0 .. m * cols]) else write(y[0 .. m * cols]);
            // For large-M trunk projections (m >= 256) with compact decoded weights (<= 128 MiB),
            // decoding ONCE into pooled GPU scratch + zero-TG BM=128xBN=64 `nax_linear_f16` avoids
            // re-decoding SPEC1 weights 64x-128x across M-tiles!
            const decode_bytes = dp.count * 256 * @sizeOf(f16);
            const prefer_decode_once = tune_nax.available(ctx) and m >= 256 and decode_bytes <= 128 << 20;
            if (canUseNaxStq(ctx, codes) and codes.expert_ids == null and !prefer_decode_once) {
                const spec = try naxStqSpec(codes);
                const b = try b_ctx.prepare(.{
                    read(x[0 .. m * inner]),
                    readOrBound(codes.words, codes.bound),
                    read(left),
                    read(right),
                    y_arg,
                    Arg{ .size = m * inner * @sizeOf(f16) },
                    if (save) |s| write(s[0 .. m * cols]) else scratch(m * cols),
                });
                const grads = if (back) |d| try b_ctx.prepare(.{ read(d.z[0 .. m * inner]), read(d.x[0 .. m * cols]), update(d.dv), update(d.du) }) else undefined;
                try b_ctx.encode("scale_had_f16", m * inner / 128, .{ .n = inner }, &.{ b[0], b[2], b[5] });
                try tune_nax.encodeStqLinear(ctx, b_ctx.beginPass(), b[5], b[1], b[6], spec, m, g, back != null);
                try b_ctx.encode("had_scale", m * cols / 128, .{ .n = cols, .flag = hs_flag }, &.{ b[6], b[3], b[4] });
                if (back != null) {
                    try b_ctx.encode("scale_grad", blocks(inner), .{ .n = inner, .rows = m }, &.{ b[0], grads[0], grads[2] });
                    try b_ctx.encode("scale_grad", blocks(cols), .{ .n = cols, .rows = m }, &.{ b[6], grads[1], grads[3] });
                }
                return scope.finish();
            }
            const b = try b_ctx.prepare(.{
                read(x[0 .. m * inner]),
                readOrBound(codes.words, codes.bound),
                read(left),
                read(right),
                y_arg,
                Arg{ .size = m * inner * @sizeOf(f16) },
                if (save) |s| write(s[0 .. m * cols]) else scratch(m * cols),
                Arg{ .size = decode_bytes },
                read(codes.expert_ids orelse &.{}),
            });
            const grads = if (back) |d| try b_ctx.prepare(.{ read(d.z[0 .. m * inner]), read(d.x[0 .. m * cols]), update(d.dv), update(d.du) }) else undefined;
            try b_ctx.encode("decode_inner", dp.count, dp.p, &.{ b[1], b[7], b[8] });
            try b_ctx.encode("scale_had_f16", m * inner / 128, .{ .n = inner }, &.{ b[0], b[2], b[5] });
            try encodeLinearMmF16(b_ctx, b[5], b[7], b[6], m, g, k, n, back != null);
            try b_ctx.encode("had_scale", m * cols / 128, .{ .n = cols, .flag = hs_flag }, &.{ b[6], b[3], b[4] });
            if (back != null) {
                try b_ctx.encode("scale_grad", blocks(inner), .{ .n = inner, .rows = m }, &.{ b[0], grads[0], grads[2] });
                try b_ctx.encode("scale_grad", blocks(cols), .{ .n = cols, .rows = m }, &.{ b[6], grads[1], grads[3] });
            }
            return scope.finish();
        }
        const a_f16 = try self.allocator.alloc(f16, dp.count * 256);
        defer self.allocator.free(a_f16);
        try self.decodeIndexed(codes.words, a_f16, codes.bank, codes.codebook == .pair1, codes.expert_ids);
        return self.linear(x, @as([]const f16, a_f16), left, right, y, save, back, m, g, k, n, round_bf16, add_y);
    }

    /// Fused ragged STQ forward from compressed codes: decodes expert weights directly into
    /// GPU-only scratch and executes scale_had -> ragged_mm -> had_scale in one Batch.
    pub fn stqRaggedCodesFwd(
        self: *Ops,
        x: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        seg_starts: []const u32,
        y_out: []f32,
        z_out: ?[]f32,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.raggedCodes(x, codes, suh, svh, seg_starts, y_out, z_out, null, in_dim, out_dim);
    }

    /// Fused ragged STQ backward from compressed codes: decodes expert weights directly into
    /// GPU-only scratch and executes backward + scale grads in one Batch.
    pub fn stqRaggedCodesBwd(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        codes: Codes,
        suh: []const f32,
        svh: []const f32,
        seg_starts: []const u32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        return self.raggedCodes(dy, codes, svh, suh, seg_starts, dx_out, null, .{ .x = x, .z = z, .du = d_suh_accum, .dv = d_svh_accum }, out_dim, in_dim);
    }

    fn raggedCodes(
        self: *Ops,
        x: []const f32,
        codes: Codes,
        left: []const f32,
        right: []const f32,
        seg_starts: []const u32,
        y: []f32,
        save: ?[]f32,
        back: ?Back,
        k: usize,
        n: usize,
    ) !void {
        if (seg_starts.len < 2 or seg_starts[0] != 0 or k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.ShapeMismatch;
        const e = seg_starts.len - 1;
        const rows: usize = seg_starts[e];
        const in_dim = if (back != null) n else k;
        const out_dim = if (back != null) k else n;
        if (codes.bank.experts != e or codes.bank.it * 16 != in_dim or codes.bank.ot * 16 != out_dim) return error.ShapeMismatch;
        if (left.len != e * k or right.len != e * n or x.len != rows * k or y.len != rows * n) return error.ShapeMismatch;
        if (save) |z| if (z.len != rows * n) return error.ShapeMismatch;
        if (back) |d| {
            if (d.x.len != rows * n or d.z.len != rows * k or d.du.len != e * n or d.dv.len != e * k) return error.ShapeMismatch;
        }
        const dp = try decodeParams(codes.words.len, codes.bank, codes.codebook == .pair1, codes.expert_ids);
        var height: usize = 0;
        for (0..e) |i| {
            if (seg_starts[i] > seg_starts[i + 1]) return error.ShapeMismatch;
            height = @max(height, seg_starts[i + 1] - seg_starts[i]);
        }
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            if (self.stream != null) try self.flush();
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            if (canUseNaxStq(ctx, codes)) {
                const spec = try naxStqSpec(codes);
                const bm = tune_nax.chooseRaggedBm(height);
                const n_tiles = tune_nax.raggedTileMapLen(seg_starts, bm);
                var tm_stack: [1024]tune_nax.TileMapEntry = undefined;
                const tm_heap = if (n_tiles > tm_stack.len) try self.allocator.alloc(tune_nax.TileMapEntry, n_tiles) else null;
                defer if (tm_heap) |h_buf| self.allocator.free(h_buf);
                const tmap = if (tm_heap) |h_buf| h_buf else tm_stack[0..n_tiles];
                _ = tune_nax.fillRaggedTileMap(seg_starts, bm, tmap);

                var id_stack: [512]u32 = undefined;
                const id_heap = if (codes.expert_ids == null and e > id_stack.len) try self.allocator.alloc(u32, e) else null;
                defer if (id_heap) |h_buf| self.allocator.free(h_buf);
                const ids_slice: []const u32 = codes.expert_ids orelse blk: {
                    const dst = if (id_heap) |h_buf| h_buf else id_stack[0..e];
                    for (dst, 0..) |*v, i| v.* = @intCast(i);
                    break :blk dst;
                };

                const b = try b_ctx.prepare(.{
                    read(x),
                    readOrBound(codes.words, codes.bound),
                    read(left),
                    read(right),
                    read(seg_starts),
                    write(y),
                    Arg{ .size = rows * k * @sizeOf(f16) },
                    if (save) |s| write(s) else scratch(rows * n),
                    read(ids_slice),
                    read(tmap),
                });
                const grads = if (back) |d| try b_ctx.prepare(.{ read(d.z), read(d.x), update(d.dv), update(d.du) }) else undefined;
                try b_ctx.encode("ragged_scale_had_f16", rows * (k / 128), .{ .n = k, .groups = e }, &.{ b[0], b[2], b[4], b[6] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), b[6], b[1], b[8], b[4], b[9], b[7], spec, tmap.len, bm, back != null);
                try b_ctx.encode("ragged_had_scale", rows * (n / 128), .{ .n = n, .groups = e, .flag = 0 }, &.{ b[7], b[3], b[4], b[5] });
                if (back != null) {
                    try b_ctx.encode("ragged_scale_grad", e * blocks(k), .{ .n = k, .groups = e }, &.{ b[0], grads[0], b[4], grads[2] });
                    try b_ctx.encode("ragged_scale_grad", e * blocks(n), .{ .n = n, .groups = e }, &.{ b[7], grads[1], b[4], grads[3] });
                }
                return b_ctx.finish();
            }
            const b = try b_ctx.prepare(.{
                read(x),
                readOrBound(codes.words, codes.bound),
                read(left),
                read(right),
                read(seg_starts),
                write(y),
                Arg{ .size = rows * k * @sizeOf(f16) },
                if (save) |s| write(s) else scratch(rows * n),
                Arg{ .size = dp.count * 256 * @sizeOf(f16) },
                read(codes.expert_ids orelse &.{}),
            });
            const grads = if (back) |d| try b_ctx.prepare(.{ read(d.z), read(d.x), update(d.dv), update(d.du) }) else undefined;
            try b_ctx.encode("decode_inner", dp.count, dp.p, &.{ b[1], b[8], b[9] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (k / 128), .{ .n = k, .groups = e }, &.{ b[0], b[2], b[4], b[6] });
            try encodeRaggedMm(&b_ctx, b[6], b[8], b[4], b[7], e, height, k, n, back != null);
            try b_ctx.encode("ragged_had_scale", rows * (n / 128), .{ .n = n, .groups = e, .flag = 0 }, &.{ b[7], b[3], b[4], b[5] });
            if (back != null) {
                try b_ctx.encode("ragged_scale_grad", e * blocks(k), .{ .n = k, .groups = e }, &.{ b[0], grads[0], b[4], grads[2] });
                try b_ctx.encode("ragged_scale_grad", e * blocks(n), .{ .n = n, .groups = e }, &.{ b[7], grads[1], b[4], grads[3] });
            }
            return b_ctx.finish();
        }
        const a_f16 = try self.allocator.alloc(f16, dp.count * 256);
        defer self.allocator.free(a_f16);
        try self.decodeIndexed(codes.words, a_f16, codes.bank, codes.codebook == .pair1, codes.expert_ids);
        const buf = try self.allocator.alloc(f32, rows * k);
        defer self.allocator.free(buf);
        for (0..e) |exp| for (seg_starts[exp]..seg_starts[exp + 1]) |r| for (0..k) |j| {
            const idx = r * k + j;
            buf[idx] = x[idx] * operand(true, left[exp * k + j]);
            if (back) |d| d.dv[exp * k + j] += x[idx] * d.z[idx];
        };
        try self.hadamard128(buf, rows, k);
        const narrow = try self.allocator.alloc(f16, rows * k);
        defer self.allocator.free(narrow);
        for (narrow, buf) |*v, u| v.* = @floatCast(u);
        const z_tmp = if (save == null) try self.allocator.alloc(f32, rows * n) else null;
        defer if (z_tmp) |zt| self.allocator.free(zt);
        const z_buf = save orelse z_tmp.?;
        try self.groupedGemmF16(narrow, a_f16, seg_starts, z_buf, k, n, back != null);
        for (z_buf) |*v| v.* = operand(true, v.*);
        try self.hadamard128(z_buf, rows, n);
        for (0..e) |exp| for (seg_starts[exp]..seg_starts[exp + 1]) |r| for (0..n) |j| {
            const idx = r * n + j;
            if (back) |d| d.du[exp * n + j] += z_buf[idx] * d.x[idx];
            y[idx] = z_buf[idx] * operand(true, right[exp * n + j]);
        };
    }

    /// Fused ragged expert MLP forward (gate + up + weighted clamped SwiGLU + down) in ONE Metal Batch.
    /// Reuses a single decoded-weight scratch buffer sequentially across gate/up/down so peak GPU scratch
    /// stays <= ~256 MiB for 8 experts. When `gpu_io` is non-null on GPU, also fuses gather/scatter_active.
    pub fn stqRaggedMlpFwd(
        self: *Ops,
        x_rows: []const f32,
        route_w: []const f32,
        seg_starts: []const u32,
        banks: RaggedMlpBanks,
        y_rows_out: []f32,
        gpu_io: ?RaggedMlpIO,
    ) !void {
        const d = banks.in_dim;
        const h = banks.inter_dim;
        if (seg_starts.len < 2 or seg_starts[0] != 0 or d == 0 or h == 0 or d % 128 != 0 or h % 128 != 0) return error.ShapeMismatch;
        const e = seg_starts.len - 1;
        const rows: usize = seg_starts[e];
        if (route_w.len != rows) return error.ShapeMismatch;
        if (gpu_io == null and (x_rows.len != rows * d or y_rows_out.len != rows * d)) return error.ShapeMismatch;
        if (gpu_io) |io| {
            if (io.sel.len != rows or io.csr_starts.len != io.active_tokens.len + 1 or io.csr_indices.len != rows) return error.ShapeMismatch;
        }
        if (banks.su_gate.len != e * d or banks.sv_gate.len != e * h or
            banks.su_up.len != e * d or banks.sv_up.len != e * h or
            banks.su_down.len != e * h or banks.sv_down.len != e * d) return error.ShapeMismatch;
        if (banks.gate.bank.experts != e or banks.gate.bank.it * 16 != d or banks.gate.bank.ot * 16 != h or
            banks.up.bank.experts != e or banks.up.bank.it * 16 != d or banks.up.bank.ot * 16 != h or
            banks.down.bank.experts != e or banks.down.bank.it * 16 != h or banks.down.bank.ot * 16 != d) return error.ShapeMismatch;
        const dp_gate = try decodeParams(banks.gate.words.len, banks.gate.bank, banks.gate.codebook == .pair1, banks.gate.expert_ids);
        const dp_up = try decodeParams(banks.up.words.len, banks.up.bank, banks.up.codebook == .pair1, banks.up.expert_ids);
        const dp_down = try decodeParams(banks.down.words.len, banks.down.bank, banks.down.codebook == .pair1, banks.down.expert_ids);
        var height: usize = 0;
        for (0..e) |i| {
            if (seg_starts[i] > seg_starts[i + 1]) return error.ShapeMismatch;
            height = @max(height, seg_starts[i + 1] - seg_starts[i]);
        }
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            if (self.stream != null) try self.flush();
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            const max_dim = @max(d, h);
            const use_nax = canUseNaxStq(ctx, banks.gate) and canUseNaxStq(ctx, banks.up) and canUseNaxStq(ctx, banks.down);
            if (use_nax) {
                const spec_gate = try naxStqSpec(banks.gate);
                const spec_up = try naxStqSpec(banks.up);
                const spec_down = try naxStqSpec(banks.down);
                const bm = tune_nax.chooseRaggedBm(height);
                const n_tiles = tune_nax.raggedTileMapLen(seg_starts, bm);
                var tm_stack: [1024]tune_nax.TileMapEntry = undefined;
                const tm_heap = if (n_tiles > tm_stack.len) try self.allocator.alloc(tune_nax.TileMapEntry, n_tiles) else null;
                defer if (tm_heap) |h_buf| self.allocator.free(h_buf);
                const tmap = if (tm_heap) |h_buf| h_buf else tm_stack[0..n_tiles];
                _ = tune_nax.fillRaggedTileMap(seg_starts, bm, tmap);

                const need_id = banks.gate.expert_ids == null or banks.up.expert_ids == null or banks.down.expert_ids == null;
                var id_stack: [512]u32 = undefined;
                const id_heap = if (need_id and e > id_stack.len) try self.allocator.alloc(u32, e) else null;
                defer if (id_heap) |h_buf| self.allocator.free(h_buf);
                const id_ident: []const u32 = if (need_id) blk: {
                    const dst = if (id_heap) |h_buf| h_buf else id_stack[0..e];
                    for (dst, 0..) |*v, i| v.* = @intCast(i);
                    break :blk dst;
                } else &.{};

                const common = try b_ctx.prepare(.{
                    read(seg_starts), // 0
                    read(route_w), // 1
                    read(banks.su_gate), // 2
                    read(banks.sv_gate), // 3
                    read(banks.su_up), // 4
                    read(banks.sv_up), // 5
                    read(banks.su_down), // 6
                    read(banks.sv_down), // 7
                    readOrBound(banks.gate.words, banks.gate.bound), // 8
                    readOrBound(banks.up.words, banks.up.bound), // 9
                    readOrBound(banks.down.words, banks.down.bound), // 10
                    read(tmap), // 11
                    Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 12: x_h
                    scratch(rows * h), // 13: g_buf (and z_gate)
                    scratch(rows * h), // 14: u_buf (and z_up)
                    scratch(rows * h), // 15: weighted
                    scratch(rows * d), // 16: z_down
                    read(banks.gate.expert_ids orelse id_ident), // 17
                    read(banks.up.expert_ids orelse id_ident), // 18
                    read(banks.down.expert_ids orelse id_ident), // 19
                });
                const x_buf: Bound = if (gpu_io) |io| blk: {
                    const gb = try b_ctx.prepare(.{ boundRead(io.x_full), read(io.sel), scratch(rows * d) });
                    try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[0], gb[1], gb[2] });
                    break :blk gb[2];
                } else (try b_ctx.prepare(.{read(x_rows)}))[0];
                const y_buf: Bound = if (gpu_io != null)
                    (try b_ctx.prepare(.{scratch(rows * d)}))[0]
                else
                    (try b_ctx.prepare(.{write(y_rows_out)}))[0];

                // Gate: scale_had -> fused NAX STQ ragged -> had_scale (in-place on g_buf)
                try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, common[2], common[0], common[12] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), common[12], common[8], common[17], common[0], common[11], common[13], spec_gate, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[13], common[3], common[0], common[13] });

                // Up: scale_had -> fused NAX STQ ragged -> had_scale (in-place on u_buf)
                try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, common[4], common[0], common[12] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), common[12], common[9], common[18], common[0], common[11], common[14], spec_up, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[14], common[5], common[0], common[14] });

                // Fused clamped SwiGLU * route_w -> weighted
                try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = banks.swiglu_limit }, &.{ common[13], common[14], common[1], common[15] });

                // Down: scale_had -> fused NAX STQ ragged -> had_scale -> y_buf
                try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ common[15], common[6], common[0], common[12] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), common[12], common[10], common[19], common[0], common[11], common[16], spec_down, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ common[16], common[7], common[0], y_buf });

                if (gpu_io) |io| {
                    const sb = try b_ctx.prepare(.{ read(io.active_tokens), read(io.csr_starts), read(io.csr_indices), boundRead(io.y_full) });
                    try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ y_buf, sb[0], sb[1], sb[2], sb[3] });
                }
                return b_ctx.finish();
            }
            const bank_bytes = e * d * h * @sizeOf(f16);
            const common = try b_ctx.prepare(.{
                read(seg_starts),
                read(route_w),
                read(banks.su_gate),
                read(banks.sv_gate),
                read(banks.su_up),
                read(banks.sv_up),
                read(banks.su_down),
                read(banks.sv_down),
                readOrBound(banks.gate.words, banks.gate.bound),
                readOrBound(banks.up.words, banks.up.bound),
                readOrBound(banks.down.words, banks.down.bound),
                Arg{ .size = bank_bytes }, // 11: shared decoded F16 scratch
                Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 12: x_h
                scratch(rows * h), // 13: g_buf (and z_gate)
                scratch(rows * h), // 14: u_buf (and z_up)
                scratch(rows * h), // 15: weighted
                scratch(rows * d), // 16: z_down
                read(banks.gate.expert_ids orelse &.{}), // 17
                read(banks.up.expert_ids orelse &.{}), // 18
                read(banks.down.expert_ids orelse &.{}), // 19
            });
            const x_buf: Bound = if (gpu_io) |io| blk: {
                const gb = try b_ctx.prepare(.{ boundRead(io.x_full), read(io.sel), scratch(rows * d) });
                try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[0], gb[1], gb[2] });
                break :blk gb[2];
            } else (try b_ctx.prepare(.{read(x_rows)}))[0];
            const y_buf: Bound = if (gpu_io != null)
                (try b_ctx.prepare(.{scratch(rows * d)}))[0]
            else
                (try b_ctx.prepare(.{write(y_rows_out)}))[0];

            // Gate: decode -> scale_had -> ragged_mm -> had_scale (in-place on g_buf)
            try b_ctx.encode("decode_inner", dp_gate.count, dp_gate.p, &.{ common[8], common[11], common[17] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, common[2], common[0], common[12] });
            try encodeRaggedMm(&b_ctx, common[12], common[11], common[0], common[13], e, height, d, h, false);
            try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[13], common[3], common[0], common[13] });

            // Up: decode (reuses scratch A) -> scale_had -> ragged_mm -> had_scale (in-place on u_buf)
            try b_ctx.encode("decode_inner", dp_up.count, dp_up.p, &.{ common[9], common[11], common[18] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, common[4], common[0], common[12] });
            try encodeRaggedMm(&b_ctx, common[12], common[11], common[0], common[14], e, height, d, h, false);
            try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[14], common[5], common[0], common[14] });

            // Fused clamped SwiGLU * route_w -> weighted
            try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = banks.swiglu_limit }, &.{ common[13], common[14], common[1], common[15] });

            // Down: decode (reuses scratch A) -> scale_had -> ragged_mm -> had_scale -> y_buf
            try b_ctx.encode("decode_inner", dp_down.count, dp_down.p, &.{ common[10], common[11], common[19] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ common[15], common[6], common[0], common[12] });
            try encodeRaggedMm(&b_ctx, common[12], common[11], common[0], common[16], e, height, h, d, false);
            try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ common[16], common[7], common[0], y_buf });

            if (gpu_io) |io| {
                const sb = try b_ctx.prepare(.{ read(io.active_tokens), read(io.csr_starts), read(io.csr_indices), boundRead(io.y_full) });
                try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ y_buf, sb[0], sb[1], sb[2], sb[3] });
            }
            return b_ctx.finish();
        }
        // CPU reference path (also used when gpu_io is null)
        const g_buf = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(g_buf);
        const u_buf = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(u_buf);
        const mid = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(mid);
        try self.stqRaggedCodesFwd(x_rows, banks.gate, banks.su_gate, banks.sv_gate, seg_starts, g_buf, null, d, h);
        try self.stqRaggedCodesFwd(x_rows, banks.up, banks.su_up, banks.sv_up, seg_starts, u_buf, null, d, h);
        try self.clampedSwigluFwd(g_buf, u_buf, mid, banks.swiglu_limit);
        for (0..rows) |r| {
            const w = route_w[r];
            for (mid[r * h ..][0..h]) |*v| v.* *= w;
        }
        try self.stqRaggedCodesFwd(mid, banks.down, banks.su_down, banks.sv_down, seg_starts, y_rows_out, null, h, d);
    }

    /// Fused ragged expert MLP recompute+backward in ONE Metal Batch.
    /// Decodes each of gate/up/down ONCE when 3× decoded weight scratch fits cleanly in budget,
    /// eliminating double-decoding and all host weight/activation bounces.
    pub fn stqRaggedMlpBwd(
        self: *Ops,
        x_rows: []const f32,
        route_w: []const f32,
        seg_starts: []const u32,
        banks: RaggedMlpBanks,
        dy_rows: []const f32,
        dx_rows_out: []f32,
        grads: RaggedMlpGrads,
        gpu_io: ?RaggedMlpIO,
    ) !void {
        const d = banks.in_dim;
        const h = banks.inter_dim;
        if (seg_starts.len < 2 or seg_starts[0] != 0 or d == 0 or h == 0 or d % 128 != 0 or h % 128 != 0) return error.ShapeMismatch;
        const e = seg_starts.len - 1;
        const rows: usize = seg_starts[e];
        if (route_w.len != rows or grads.d_route_w_out.len != rows) return error.ShapeMismatch;
        if (gpu_io == null and (x_rows.len != rows * d or dy_rows.len != rows * d or dx_rows_out.len != rows * d)) return error.ShapeMismatch;
        if (gpu_io) |io| {
            if (io.dy_full == null or io.dx_full == null or io.sel.len != rows or io.csr_starts.len != io.active_tokens.len + 1 or io.csr_indices.len != rows) return error.ShapeMismatch;
        }
        if (banks.su_gate.len != e * d or banks.sv_gate.len != e * h or
            banks.su_up.len != e * d or banks.sv_up.len != e * h or
            banks.su_down.len != e * h or banks.sv_down.len != e * d or
            grads.d_su_gate.len != e * d or grads.d_sv_gate.len != e * h or
            grads.d_su_up.len != e * d or grads.d_sv_up.len != e * h or
            grads.d_su_down.len != e * h or grads.d_sv_down.len != e * d) return error.ShapeMismatch;
        if (banks.gate.bank.experts != e or banks.gate.bank.it * 16 != d or banks.gate.bank.ot * 16 != h or
            banks.up.bank.experts != e or banks.up.bank.it * 16 != d or banks.up.bank.ot * 16 != h or
            banks.down.bank.experts != e or banks.down.bank.it * 16 != h or banks.down.bank.ot * 16 != d) return error.ShapeMismatch;
        const dp_gate = try decodeParams(banks.gate.words.len, banks.gate.bank, banks.gate.codebook == .pair1, banks.gate.expert_ids);
        const dp_up = try decodeParams(banks.up.words.len, banks.up.bank, banks.up.codebook == .pair1, banks.up.expert_ids);
        const dp_down = try decodeParams(banks.down.words.len, banks.down.bank, banks.down.codebook == .pair1, banks.down.expert_ids);
        var height: usize = 0;
        for (0..e) |i| {
            if (seg_starts[i] > seg_starts[i + 1]) return error.ShapeMismatch;
            height = @max(height, seg_starts[i + 1] - seg_starts[i]);
        }
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            if (self.stream != null) try self.flush();
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            const max_dim = @max(d, h);
            const use_nax = canUseNaxStq(ctx, banks.gate) and canUseNaxStq(ctx, banks.up) and canUseNaxStq(ctx, banks.down);
            if (use_nax) {
                const spec_gate = try naxStqSpec(banks.gate);
                const spec_up = try naxStqSpec(banks.up);
                const spec_down = try naxStqSpec(banks.down);
                const bm = tune_nax.chooseRaggedBm(height);
                const n_tiles = tune_nax.raggedTileMapLen(seg_starts, bm);
                var tm_stack: [1024]tune_nax.TileMapEntry = undefined;
                const tm_heap = if (n_tiles > tm_stack.len) try self.allocator.alloc(tune_nax.TileMapEntry, n_tiles) else null;
                defer if (tm_heap) |h_buf| self.allocator.free(h_buf);
                const tmap = if (tm_heap) |h_buf| h_buf else tm_stack[0..n_tiles];
                _ = tune_nax.fillRaggedTileMap(seg_starts, bm, tmap);

                const need_id = banks.gate.expert_ids == null or banks.up.expert_ids == null or banks.down.expert_ids == null;
                var id_stack: [512]u32 = undefined;
                const id_heap = if (need_id and e > id_stack.len) try self.allocator.alloc(u32, e) else null;
                defer if (id_heap) |h_buf| self.allocator.free(h_buf);
                const id_ident: []const u32 = if (need_id) blk: {
                    const dst = if (id_heap) |h_buf| h_buf else id_stack[0..e];
                    for (dst, 0..) |*v, i| v.* = @intCast(i);
                    break :blk dst;
                } else &.{};

                const b = try b_ctx.prepare(.{
                    read(seg_starts), // 0
                    read(route_w), // 1
                    read(banks.su_gate), // 2
                    read(banks.sv_gate), // 3
                    read(banks.su_up), // 4
                    read(banks.sv_up), // 5
                    read(banks.su_down), // 6
                    read(banks.sv_down), // 7
                    readOrBound(banks.gate.words, banks.gate.bound), // 8
                    readOrBound(banks.up.words, banks.up.bound), // 9
                    readOrBound(banks.down.words, banks.down.bound), // 10
                    update(grads.d_su_gate), // 11
                    update(grads.d_sv_gate), // 12
                    update(grads.d_su_up), // 13
                    update(grads.d_sv_up), // 14
                    update(grads.d_su_down), // 15
                    update(grads.d_sv_down), // 16
                    write(grads.d_route_w_out), // 17
                    read(banks.gate.expert_ids orelse id_ident), // 18
                    read(banks.up.expert_ids orelse id_ident), // 19
                    read(banks.down.expert_ids orelse id_ident), // 20
                    read(tmap), // 21
                });
                const sc = try b_ctx.prepare(.{
                    Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 0: x_h
                    scratch(rows * h), // 1: z_gate
                    scratch(rows * h), // 2: g_buf
                    scratch(rows * h), // 3: z_up
                    scratch(rows * h), // 4: u_buf
                    scratch(rows * h), // 5: weighted -> reused as d_g
                    scratch(rows * d), // 6: z_down -> reused as zb_up / zb_gate
                    scratch(rows * h), // 7: zb_down -> reused as d_u
                    scratch(rows * h), // 8: d_weighted
                });

                var x_buf: Bound = undefined;
                var dy_buf: Bound = undefined;
                var dx_buf: Bound = undefined;
                if (gpu_io) |io| {
                    const gb = try b_ctx.prepare(.{ boundRead(io.x_full), boundRead(io.dy_full.?), read(io.sel), scratch(rows * d), scratch(rows * d) });
                    x_buf = gb[3];
                    dy_buf = gb[4];
                    dx_buf = gb[4];
                    try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[0], gb[2], x_buf });
                    try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[1], gb[2], dy_buf });
                } else {
                    const hb = try b_ctx.prepare(.{ read(x_rows), read(dy_rows), write(dx_rows_out) });
                    x_buf = hb[0];
                    dy_buf = hb[1];
                    dx_buf = hb[2];
                }

                // 1. Gate forward -> z_gate, g_buf (zero decoded weight DRAM!)
                try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, b[2], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[8], b[18], b[0], b[21], sc[1], spec_gate, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[1], b[3], b[0], sc[2] });

                // 2. Up forward -> z_up, u_buf
                try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, b[4], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[9], b[19], b[0], b[21], sc[3], spec_up, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[3], b[5], b[0], sc[4] });

                // 3. Weighted clamped SwiGLU -> weighted (sc[5])
                try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = banks.swiglu_limit }, &.{ sc[2], sc[4], b[1], sc[5] });

                // 4. Down forward (z_down only, flag=2) + Down backward
                try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[5], b[6], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[10], b[20], b[0], b[21], sc[6], spec_down, tmap.len, bm, false);
                try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 2 }, &.{ sc[6], b[7], b[0], sc[6] });

                try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ dy_buf, sc[6], b[0], b[16] });
                try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ dy_buf, b[7], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[10], b[20], b[0], b[21], sc[7], spec_down, tmap.len, bm, true);
                try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[7], b[6], b[0], sc[8] });
                try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[7], sc[5], b[0], b[15] });

                // 5. Fused weighted SwiGLU backward -> d_g (sc[5]), d_u (sc[7]), d_route_w (b[17])
                try b_ctx.encode("swiglu_weighted_bwd", rows, .{ .n = h, .value = banks.swiglu_limit }, &.{ sc[2], sc[4], b[1], sc[8], sc[5], sc[7], b[17] });

                // 6. Up backward -> dx_buf, d_su_up, d_sv_up
                try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[7], sc[3], b[0], b[14] });
                try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[7], b[5], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[9], b[19], b[0], b[21], sc[6], spec_up, tmap.len, bm, true);
                try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ sc[6], b[4], b[0], dx_buf });
                try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ sc[6], x_buf, b[0], b[13] });

                // 7. Gate backward -> adds into dx_buf (flag=1), d_su_gate, d_sv_gate
                try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[5], sc[1], b[0], b[12] });
                try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[5], b[3], b[0], sc[0] });
                try tune_nax.encodeStqRagged(ctx, b_ctx.beginPass(), sc[0], b[8], b[18], b[0], b[21], sc[6], spec_gate, tmap.len, bm, true);
                try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[6], b[2], b[0], dx_buf });
                try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ sc[6], x_buf, b[0], b[11] });

                if (gpu_io) |io| {
                    const sb = try b_ctx.prepare(.{ read(io.active_tokens), read(io.csr_starts), read(io.csr_indices), boundRead(io.dx_full.?) });
                    try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ dx_buf, sb[0], sb[1], sb[2], sb[3] });
                }
                return b_ctx.finish();
            }
            const bank_bytes = e * d * h * @sizeOf(f16);
            const ws = metal.Device.recommendedMaxWorkingSetSize();
            const keep_3 = bank_bytes * 3 <= 64 << 20 or
                (bank_bytes * 3 <= 768 << 20 and ws >= 24 << 30) or
                (bank_bytes * 3 <= 1280 << 20 and ws >= 48 << 30);

            const b = try b_ctx.prepare(.{
                read(seg_starts), // 0
                read(route_w), // 1
                read(banks.su_gate), // 2
                read(banks.sv_gate), // 3
                read(banks.su_up), // 4
                read(banks.sv_up), // 5
                read(banks.su_down), // 6
                read(banks.sv_down), // 7
                readOrBound(banks.gate.words, banks.gate.bound), // 8
                readOrBound(banks.up.words, banks.up.bound), // 9
                readOrBound(banks.down.words, banks.down.bound), // 10
                update(grads.d_su_gate), // 11
                update(grads.d_sv_gate), // 12
                update(grads.d_su_up), // 13
                update(grads.d_sv_up), // 14
                update(grads.d_su_down), // 15
                update(grads.d_sv_down), // 16
                write(grads.d_route_w_out), // 17
                read(banks.gate.expert_ids orelse &.{}), // 18
                read(banks.up.expert_ids orelse &.{}), // 19
                read(banks.down.expert_ids orelse &.{}), // 20
            });
            const sc = try b_ctx.prepare(.{
                Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 0: x_h
                scratch(rows * h), // 1: z_gate
                scratch(rows * h), // 2: g_buf
                scratch(rows * h), // 3: z_up
                scratch(rows * h), // 4: u_buf
                scratch(rows * h), // 5: weighted -> reused as d_g
                scratch(rows * d), // 6: z_down -> reused as zb_up / zb_gate
                scratch(rows * h), // 7: zb_down -> reused as d_u
                scratch(rows * h), // 8: d_weighted
            });
            const a_gate: Bound = (try b_ctx.prepare(.{Arg{ .size = bank_bytes }}))[0];
            const a_up: Bound = if (keep_3) (try b_ctx.prepare(.{Arg{ .size = bank_bytes }}))[0] else a_gate;
            const a_down: Bound = if (keep_3) (try b_ctx.prepare(.{Arg{ .size = bank_bytes }}))[0] else a_gate;

            var x_buf: Bound = undefined;
            var dy_buf: Bound = undefined;
            var dx_buf: Bound = undefined;
            if (gpu_io) |io| {
                const gb = try b_ctx.prepare(.{ boundRead(io.x_full), boundRead(io.dy_full.?), read(io.sel), scratch(rows * d), scratch(rows * d) });
                x_buf = gb[3];
                dy_buf = gb[4];
                dx_buf = gb[4]; // dy_buf is dead after down_bwd, safe to reuse for dx_buf!
                try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[0], gb[2], x_buf });
                try b_ctx.encode("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ gb[1], gb[2], dy_buf });
            } else {
                const hb = try b_ctx.prepare(.{ read(x_rows), read(dy_rows), write(dx_rows_out) });
                x_buf = hb[0];
                dy_buf = hb[1];
                dx_buf = hb[2];
            }

            // 1. Gate forward -> z_gate, g_buf
            try b_ctx.encode("decode_inner", dp_gate.count, dp_gate.p, &.{ b[8], a_gate, b[18] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, b[2], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_gate, b[0], sc[1], e, height, d, h, false);
            try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[1], b[3], b[0], sc[2] });

            // 2. Up forward -> z_up, u_buf
            try b_ctx.encode("decode_inner", dp_up.count, dp_up.p, &.{ b[9], a_up, b[19] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ x_buf, b[4], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_up, b[0], sc[3], e, height, d, h, false);
            try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[3], b[5], b[0], sc[4] });

            // 3. Weighted clamped SwiGLU -> weighted (sc[5])
            try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = banks.swiglu_limit }, &.{ sc[2], sc[4], b[1], sc[5] });

            // 4. Down forward (z_down only, flag=2 skips y_down) + Down backward (reuses a_down!)
            try b_ctx.encode("decode_inner", dp_down.count, dp_down.p, &.{ b[10], a_down, b[20] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[5], b[6], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_down, b[0], sc[6], e, height, h, d, false);
            try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 2 }, &.{ sc[6], b[7], b[0], sc[6] });

            try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ dy_buf, sc[6], b[0], b[16] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ dy_buf, b[7], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_down, b[0], sc[7], e, height, d, h, true);
            try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[7], b[6], b[0], sc[8] });
            try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[7], sc[5], b[0], b[15] });

            // 5. Fused weighted SwiGLU backward -> d_g (sc[5]), d_u (sc[7]), d_route_w (b[17])
            try b_ctx.encode("swiglu_weighted_bwd", rows, .{ .n = h, .value = banks.swiglu_limit }, &.{ sc[2], sc[4], b[1], sc[8], sc[5], sc[7], b[17] });

            // 6. Up backward (reuses a_up when keep_3, else decodes) -> dx_buf, d_su_up, d_sv_up
            if (!keep_3) try b_ctx.encode("decode_inner", dp_up.count, dp_up.p, &.{ b[9], a_up, b[19] });
            try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[7], sc[3], b[0], b[14] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[7], b[5], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_up, b[0], sc[6], e, height, h, d, true);
            try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ sc[6], b[4], b[0], dx_buf });
            try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ sc[6], x_buf, b[0], b[13] });

            // 7. Gate backward (reuses a_gate when keep_3, else decodes) -> adds into dx_buf (flag=1), d_su_gate, d_sv_gate
            if (!keep_3) try b_ctx.encode("decode_inner", dp_gate.count, dp_gate.p, &.{ b[8], a_gate, b[18] });
            try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e }, &.{ sc[5], sc[1], b[0], b[12] });
            try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[5], b[3], b[0], sc[0] });
            try encodeRaggedMm(&b_ctx, sc[0], a_gate, b[0], sc[6], e, height, h, d, true);
            try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[6], b[2], b[0], dx_buf });
            try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e }, &.{ sc[6], x_buf, b[0], b[11] });

            if (gpu_io) |io| {
                const sb = try b_ctx.prepare(.{ read(io.active_tokens), read(io.csr_starts), read(io.csr_indices), boundRead(io.dx_full.?) });
                try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ dx_buf, sb[0], sb[1], sb[2], sb[3] });
            }
            return b_ctx.finish();
        }
        // CPU reference path
        const g_buf = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(g_buf);
        const z_gate = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(z_gate);
        const u_buf = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(u_buf);
        const z_up = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(z_up);
        const mid = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(mid);
        const weighted = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(weighted);
        const y_down = try self.allocator.alloc(f32, rows * d);
        defer self.allocator.free(y_down);
        const z_down = try self.allocator.alloc(f32, rows * d);
        defer self.allocator.free(z_down);
        const d_weighted = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(d_weighted);
        const d_mid = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(d_mid);
        const d_g = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(d_g);
        const d_u = try self.allocator.alloc(f32, rows * h);
        defer self.allocator.free(d_u);
        const dx_gate = try self.allocator.alloc(f32, rows * d);
        defer self.allocator.free(dx_gate);

        try self.stqRaggedCodesFwd(x_rows, banks.gate, banks.su_gate, banks.sv_gate, seg_starts, g_buf, z_gate, d, h);
        try self.stqRaggedCodesFwd(x_rows, banks.up, banks.su_up, banks.sv_up, seg_starts, u_buf, z_up, d, h);
        try self.clampedSwigluFwd(g_buf, u_buf, mid, banks.swiglu_limit);
        for (0..rows) |r| {
            const w = route_w[r];
            for (weighted[r * h ..][0..h], mid[r * h ..][0..h]) |*dst, mv| dst.* = mv * w;
        }
        try self.stqRaggedCodesFwd(weighted, banks.down, banks.su_down, banks.sv_down, seg_starts, y_down, z_down, h, d);
        try self.stqRaggedCodesBwd(weighted, z_down, banks.down, banks.su_down, banks.sv_down, seg_starts, dy_rows, d_weighted, grads.d_su_down, grads.d_sv_down, h, d);
        for (0..rows) |r| {
            const w = route_w[r];
            const mr = mid[r * h ..][0..h];
            const dwr = d_weighted[r * h ..][0..h];
            const dmr = d_mid[r * h ..][0..h];
            grads.d_route_w_out[r] = dot32(dwr, mr);
            for (dmr, dwr) |*dst, gv| dst.* = gv * w;
        }
        try self.clampedSwigluBwd(g_buf, u_buf, d_mid, d_g, d_u, banks.swiglu_limit);
        try self.stqRaggedCodesBwd(x_rows, z_up, banks.up, banks.su_up, banks.sv_up, seg_starts, d_u, dx_rows_out, grads.d_su_up, grads.d_sv_up, d, h);
        try self.stqRaggedCodesBwd(x_rows, z_gate, banks.gate, banks.su_gate, banks.sv_gate, seg_starts, d_g, dx_gate, grads.d_su_gate, grads.d_sv_gate, d, h);
        for (dx_rows_out, dx_gate) |*dst, gv| dst.* += gv;
    }

    /// Fused student STQ head + teacher BF16 head + KL loss & dLogits + optional student head backward
    /// in ONE Metal Batch with GPU-only logits scratch (eliminates multi-GB logits CPU<->GPU bounces).
    pub fn stqHeadKlStep(
        self: *Ops,
        x: []const f32,
        head_a_f16: []const f16,
        head_a_bound: ?Bound,
        suh: []const f32,
        svh: []const f32,
        teacher_top: []const f32,
        teacher_bf16: []const u16,
        teacher_bound: ?Bound,
        rows: usize,
        in_dim: usize,
        vocab: usize,
        seed: f32,
        denom: f64,
        grads: ?HeadKlGrads,
    ) !f64 {
        if (!(denom > 0) or !std.math.isFinite(denom) or !std.math.isFinite(seed)) return error.ShapeMismatch;
        if (in_dim == 0 or vocab == 0 or in_dim % 128 != 0 or vocab % 128 != 0) return error.ShapeMismatch;
        if (suh.len != in_dim or svh.len != vocab or head_a_f16.len < in_dim *| vocab or teacher_bf16.len < vocab *| in_dim) return error.ShapeMismatch;
        if (x.len < rows *| in_dim or teacher_top.len < rows *| in_dim) return error.ShapeMismatch;
        if (grads) |g| {
            if (g.dx_out.len < rows *| in_dim or g.d_suh_accum.len != in_dim or g.d_svh_accum.len != vocab) return error.ShapeMismatch;
        }
        if (rows == 0) return 0;
        const scale = @as(f64, seed) / denom;
        if (self.ctx) |ctx| {
            if (self.stream != null) try self.flush();
            const losses = try self.allocator.alloc(f32, rows);
            defer self.allocator.free(losses);
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            const b = try b_ctx.prepare(.{
                read(x[0 .. rows * in_dim]), // 0
                readOrBound(head_a_f16[0 .. in_dim * vocab], head_a_bound), // 1
                read(suh), // 2
                read(svh), // 3
                read(teacher_top[0 .. rows * in_dim]), // 4
                readOrBound(teacher_bf16[0 .. vocab * in_dim], teacher_bound), // 5
                write(losses), // 6
                Arg{ .size = rows * in_dim * @sizeOf(f16) }, // 7: x_h
                scratch(rows * vocab), // 8: z_head (reused as d_h f16 in bwd)
                scratch(@max(rows * vocab, rows * in_dim)), // 9: t_logits (reused as zb f32 in bwd)
                read(@as([]const u32, &.{})), // 10: dummy ids for kl
            });
            const s_logits: Bound = if (grads != null) (try b_ctx.prepare(.{scratch(rows * vocab)}))[0] else b[8];

            // 1. Student STQ head forward
            try b_ctx.encode("scale_had_f16", rows * (in_dim / 128), .{ .n = in_dim }, &.{ b[0], b[2], b[7] });
            try encodeLinearMmF16(&b_ctx, b[7], b[1], b[8], rows, 1, in_dim, vocab, false);
            try b_ctx.encode("had_scale", rows * (vocab / 128), .{ .n = vocab, .flag = 1 }, &.{ b[8], b[3], s_logits });

            // 2. Teacher BF16 head forward (trans_b = true)
            if (tune_nax.available(ctx)) {
                try tune_nax.encodeDenseBf16Nt(ctx, b_ctx.beginPass(), b[4], b[5], b[9], rows, vocab, in_dim, false);
            } else {
                try b_ctx.encode("dense_bf16_nt", tiles64(rows) * tiles64(vocab), .{
                    .rows = rows,
                    .n = vocab,
                    .k = in_dim,
                    .groups = 1,
                    .flag = 1,
                }, &.{ b[4], b[5], b[9] });
            }

            // 3. Full-vocab KL loss & in-place dLogits on s_logits
            try b_ctx.encode("kl", rows, .{ .n = vocab, .k = vocab, .flag = 0, .value = @floatCast(scale) }, &.{ s_logits, b[9], b[10], b[6] });

            // 4. Optional student STQ head backward directly from s_logits (dLogits)
            if (grads) |g| {
                const gb = try b_ctx.prepare(.{ write(g.dx_out[0 .. rows * in_dim]), update(g.d_suh_accum), update(g.d_svh_accum) });
                try b_ctx.encode("scale_grad", blocks(vocab), .{ .n = vocab, .rows = rows }, &.{ s_logits, b[8], gb[2] });
                try b_ctx.encode("scale_had_f16", rows * (vocab / 128), .{ .n = vocab }, &.{ s_logits, b[3], b[8] });
                try encodeLinearMmF16(&b_ctx, b[8], b[1], b[9], rows, 1, vocab, in_dim, true);
                try b_ctx.encode("had_scale", rows * (in_dim / 128), .{ .n = in_dim, .flag = 1 }, &.{ b[9], b[2], gb[0] });
                try b_ctx.encode("scale_grad", blocks(in_dim), .{ .n = in_dim, .rows = rows }, &.{ b[9], b[0], gb[1] });
            }
            try b_ctx.finish();
            var total: f64 = 0;
            for (losses) |loss| total += loss;
            return total;
        }
        // CPU reference path
        const s_logits = try self.allocator.alloc(f32, rows * vocab);
        defer self.allocator.free(s_logits);
        const t_logits = try self.allocator.alloc(f32, rows * vocab);
        defer self.allocator.free(t_logits);
        const z_head = if (grads != null) try self.allocator.alloc(f32, rows * vocab) else null;
        defer if (z_head) |z| self.allocator.free(z);
        try self.stqLinearF16Fwd(x, head_a_f16, suh, svh, s_logits, z_head, rows, in_dim, vocab);
        try self.gemmBf16ToF32(teacher_top, teacher_bf16, t_logits, rows, vocab, in_dim, true);
        const total = try self.klLossAndDLogits(s_logits, t_logits, rows, vocab, seed, denom);
        if (grads) |g| {
            try self.stqLinearF16Bwd(x, z_head.?, head_a_f16, suh, svh, s_logits, g.dx_out, g.d_suh_accum, g.d_svh_accum, rows, in_dim, vocab);
        }
        return total;
    }

    /// [rows,k] times [experts,k,n] (NT stores [experts,n,k]), FP32 result.
    pub fn groupedGemmF16(self: *Ops, x: []const f16, a: []const f16, seg_starts: []const u32, y: []f32, k: usize, n: usize, nt: bool) !void {
        if (seg_starts.len == 0 or seg_starts[0] != 0 or k == 0 or n == 0) return error.ShapeMismatch;
        const e = seg_starts.len - 1;
        const m: usize = seg_starts[e];
        if (x.len != m * k or a.len != e * k * n or y.len != m * n) return error.ShapeMismatch;
        var height: usize = 0;
        for (0..e) |i| {
            if (seg_starts[i] > seg_starts[i + 1]) return error.ShapeMismatch;
            height = @max(height, seg_starts[i + 1] - seg_starts[i]);
        }
        if (self.ctx) |ctx| {
            if (height == 0) return;
            if (self.stream != null) try self.flush();
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            const b = try b_ctx.prepare(.{ read(x), read(a), read(seg_starts), write(y) });
            try encodeRaggedMm(&b_ctx, b[0], b[1], b[2], b[3], e, height, k, n, nt);
            return b_ctx.finish();
        }
        for (0..e) |b| for (seg_starts[b]..seg_starts[b + 1]) |r| for (0..n) |j| {
            var sum: f32 = 0;
            for (0..k) |i| sum += @as(f32, x[r * k + i]) * @as(f32, a[b * k * n + if (nt) j * k + i else i * n + j]);
            y[r * n + j] = sum;
        };
    }

    pub fn foldGroupScales(self: *Ops, f: Fold, out: []f32) !void {
        const n = try f.width();
        if (out.len != f.base.len) return error.ShapeMismatch;
        if (self.ctx) |ctx| {
            try self.runGpuSync(ctx, "fold", blocks(out.len), .{ .n = n, .rows = out.len, .flag = @intFromBool(f.delta != null) }, .{ read(f.base), read(f.delta orelse &.{}), read(f.keep), read(f.ids), read(f.scales), write(out) });
        } else for (out, 0..) |*v, i| {
            const e = i / n;
            v.* = @as(f16, @floatCast(f.unfolded(i, e) * f.scales[f.ids[e]]));
        }
        try checkFold(f.base, out);
    }

    /// Straight-through derivative of the single half rounding. Coverage only
    /// weights the individual relative deltas, never the group multiplier.
    pub fn expertGradFold(self: *Ops, f: Fold, grad: []const f32, dd: []f32, ds: []f32) !void {
        const n = try f.width();
        if (grad.len != f.base.len or dd.len != (if (f.delta != null) grad.len else 0) or ds.len != f.scales.len) return error.ShapeMismatch;
        if (self.ctx) |ctx| {
            if (self.stream != null) try self.flush();
            var b_ctx = self.batch(ctx);
            defer b_ctx.deinit();
            const p = Params{ .n = n, .rows = f.ids.len, .flag = @intFromBool(f.delta != null) };
            const b = try b_ctx.prepare(.{ read(f.base), read(f.delta orelse &.{}), read(f.keep), read(f.ids), read(f.scales), read(grad), write(dd), scratch(f.ids.len), write(ds) });
            try b_ctx.encode("fold_grad", f.ids.len, p, b[0..8]);
            try b_ctx.encode("fold_sum", ds.len, p, &.{ b[3], b[7], b[8] });
            return b_ctx.finish();
        }
        @memset(ds, 0);
        for (f.ids, 0..) |id, e| {
            var sum: f32 = 0;
            for (e * n..(e + 1) * n) |i| {
                sum += grad[i] * f.unfolded(i, e);
                if (f.delta != null) dd[i] = grad[i] * f.scales[id] * f.base[i] * f.keep[e];
            }
            ds[id] += sum;
        }
    }

    pub fn checkFold(base_svh: []const f32, eff_svh: []const f32) !void {
        if (base_svh.len != eff_svh.len) return error.ShapeMismatch;
        for (base_svh, eff_svh) |b, e| {
            const h: f16 = @floatCast(e);
            if (!std.math.isFinite(b) or !std.math.isFinite(h)) return error.FoldNonFinite;
            if ((b == 0) != (h == 0) or (b != 0 and (b > 0) != (h > 0))) return error.FoldSignOrZeroCorrupt;
        }
    }

    pub fn fp8Round(self: *Ops, x: []f32, block: usize) !void {
        return self.qat(x, block, 0);
    }

    pub fn fp4Round(self: *Ops, x: []f32, block: usize, e4m3_scale: bool) !void {
        return self.qat(x, block, if (e4m3_scale) 2 else 1);
    }

    fn qat(self: *Ops, x: []f32, block: usize, mode: u32) !void {
        if (block == 0 or x.len % block != 0) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runGpu(ctx, "qat", x.len / block, .{ .n = block, .flag = mode }, .{update(x)});
        for (0..x.len / block) |i| {
            const row = x[i * block ..][0..block];
            var mx: f32 = 0;
            for (row) |v| {
                if (std.math.isNan(v)) {
                    mx = v;
                    break;
                }
                mx = @max(mx, @abs(v));
            }
            const scale = if (std.math.isNan(mx)) mx else switch (mode) {
                0 => ceilPow2(@max(mx, 1e-4) * (1.0 / 448.0)),
                1 => ceilPow2(@max(mx, 6 * 0x1p-126) * (1.0 / 6.0)),
                else => e4(@max(mx, 6 * 0x1p-9) / 6),
            };
            for (row) |*v| {
                const q = v.* / scale;
                v.* = scale * if (mode == 0) e4(q) else e2(q);
            }
        }
    }

    /// Adjacent pairs in the last rd channels. Tables [positions,rd/2]
    /// broadcast over heads and repeat for each batch.
    pub fn ropeRotate(self: *Ops, x: []f32, c: []const f32, s: []const f32, heads: usize, dim: usize, rd: usize, inverse: bool) !void {
        return self.ropeRotateOpt(x, c, s, heads, dim, rd, inverse, false);
    }

    /// In-place RoPE rotation on the last `rd` columns (+ optional BF16 rounding of rotated columns).
    pub fn ropeRotateOpt(self: *Ops, x: []f32, c: []const f32, s: []const f32, heads: usize, dim: usize, rd: usize, inverse: bool, round_out: bool) !void {
        if (rd == 0) return;
        if (rd % 2 != 0 or rd > dim or heads == 0 or c.len == 0 or c.len != s.len or c.len % (rd / 2) != 0 or x.len % (dim * heads * (c.len / (rd / 2))) != 0) return error.ShapeMismatch;
        const pairs = rd / 2;
        const flag: u32 = @as(u32, @intFromBool(inverse)) | (@as(u32, @intFromBool(round_out)) << 1);
        if (self.ctx) |ctx| return self.runGpu(ctx, "rope", blocks(x.len / dim * pairs), .{ .n = dim, .k = pairs, .groups = heads, .rows = x.len / dim, .length = c.len, .flag = flag }, .{ update(x), read(c), read(s) });
        for (0..x.len / dim) |r| for (0..pairs) |j| {
            const t = (r / heads * pairs + j) % c.len;
            const i = (r + 1) * dim - rd + 2 * j;
            const a = x[i];
            const b = x[i + 1];
            const sn = if (inverse) -s[t] else s[t];
            var ra = a * c[t] - b * sn;
            var rb = a * sn + b * c[t];
            if (round_out) {
                ra = bf16RoundF32(ra);
                rb = bf16RoundF32(rb);
            }
            x[i] = ra;
            x[i + 1] = rb;
        };
    }

    pub fn sparseMqaAttnFwd(self: *Ops, a: Mqa, y: []f32, lse: []f32) !void {
        const p = try a.params(y, lse);
        if (self.ctx) |ctx| {
            if (p.n <= 512) return mqaGpu(self, ctx, a, p, y, lse, null);
        }
        if (self.stream != null) try self.flush();
        const prob = try self.allocator.alloc(f32, p.mult + p.k);
        defer self.allocator.free(prob);
        @memset(y, 0);
        for (0..lse.len / p.groups) |r| {
            const win = @min((r + a.row_offset) % a.seq_len + 1, p.mult);
            for (a.sink, 0..) |sink, h| {
                const row = r * p.groups + h;
                const q = a.q[row * p.n ..][0..p.n];
                const out = y[row * p.n ..][0..p.n];
                var m = sink;
                for (0..win + p.k) |j| {
                    const key = a.key(p, r, j, win) orelse continue;
                    prob[j] = dot32(q, key.x[key.offset..][0..p.n]) * p.value;
                    m = @max(m, prob[j]);
                }
                var sum: f32 = 0;
                for (0..win + p.k) |j| {
                    if (a.key(p, r, j, win) == null) continue;
                    prob[j] = @exp(prob[j] - m);
                    sum += prob[j];
                }
                sum += @exp(sink - m);
                lse[row] = m + @log(sum);
                const inv = 1 / sum;
                for (0..win + p.k) |j| {
                    const key = a.key(p, r, j, win) orelse continue;
                    for (out, key.x[key.offset..][0..p.n]) |*v, x| v.* += x * (prob[j] * inv);
                }
            }
        }
    }

    /// Accumulate every gradient, including shared keys from previous chunks or layers.
    pub fn sparseMqaAttnBwd(self: *Ops, a: Mqa, y: []const f32, dy: []const f32, lse: []const f32, g: MqaGrad) !void {
        const p = try a.params(y, lse);
        if (dy.len != y.len or g.dq.len != y.len or g.dkv.len != a.kv.len or
            g.dckv.len != a.ckv.len or g.dsink.len != a.sink.len) return error.ShapeMismatch;
        if (self.ctx) |ctx| {
            if (p.n <= 512) return mqaGpu(self, ctx, a, p, y, lse, .{ .dy = dy, .g = g });
        }
        if (self.stream != null) try self.flush();
        for (0..lse.len / p.groups) |r| {
            const win = @min((r + a.row_offset) % a.seq_len + 1, p.mult);
            for (a.sink, 0..) |sink, h| {
                const row = r * p.groups + h;
                const start = row * p.n;
                const q = a.q[start..][0..p.n];
                const dout = dy[start..][0..p.n];
                const center = dot32(dout, y[start..][0..p.n]);
                g.dsink[h] -= @exp(sink - lse[row]) * center;
                for (0..win + p.k) |j| {
                    const key = a.key(p, r, j, win) orelse continue;
                    const x = key.x[key.offset..][0..p.n];
                    const dk = (if (key.compressed) g.dckv else g.dkv)[key.offset..][0..p.n];
                    const prob = @exp(dot32(q, x) * p.value - lse[row]);
                    const ds = prob * (dot32(dout, x) - center) * p.value;
                    for (g.dq[start..][0..p.n], dk, q, x, dout) |*u, *v, z, k, b| {
                        u.* += ds * k;
                        v.* += ds * z + prob * b;
                    }
                }
            }
        }
    }

    pub fn dsaIndexScores(self: *Ops, s: IndexShape, qi: []const f32, keys: []const f32, w: []const f32, cand: []const bool, scores: []f32) !void {
        if (s.heads == 0 or s.dim == 0 or s.ratio == 0 or s.seq_len < s.ratio or s.block_width == 0 or
            w.len % s.heads != 0 or qi.len != w.len * s.dim) return error.ShapeMismatch;
        const rows = w.len / s.heads;
        const n = s.seq_len / s.ratio;
        const nb = (n - 1) / s.block_width + 1;
        const total = keys.len / s.dim / n * s.seq_len;
        if (keys.len % s.dim != 0 or keys.len / s.dim % n != 0 or rows > total or s.row_offset > total - rows or
            scores.len != rows * n or (cand.len != 0 and cand.len != rows * nb)) return error.ShapeMismatch;
        if (self.ctx) |ctx| return self.runGpuSync(ctx, "dsa_index_scores", rows * ((n + 31) / 32), .{
            .n = s.dim,
            .groups = s.heads,
            .length = s.seq_len,
            .rows = s.row_offset,
            .k = n,
            .value = s.scale,
            .mask = @intCast(nb),
            .mult = @intCast(s.block_width),
            .rot = @intCast(s.ratio),
            .flag = @intFromBool(cand.len != 0),
        }, .{ read(qi), read(keys), read(w), read(cand), write(scores) });
        for (0..rows) |r| {
            const i = r + s.row_offset;
            const limit = (i % s.seq_len + 1) / s.ratio;
            for (0..n) |j| {
                const dst = &scores[r * n + j];
                if (j >= limit or (cand.len != 0 and !cand[r * nb + j / s.block_width])) {
                    dst.* = -std.math.inf(f32);
                    continue;
                }
                const key = keys[(i / s.seq_len * n + j) * s.dim ..][0..s.dim];
                var sum: f32 = 0;
                for (r * s.heads..(r + 1) * s.heads) |u| sum += @max(0, dot32(qi[u * s.dim ..][0..s.dim], key)) * w[u] * s.scale;
                dst.* = sum;
            }
        }
    }

    pub fn gatherRows(self: *Ops, x: []const f32, sel: []const i32, y: []f32, dim: usize) !void {
        try validateRows(x, sel, y, dim);
        if (self.ctx) |ctx| return self.runGpu(ctx, "gather", blocks(y.len), .{ .n = dim, .rows = sel.len }, .{ read(x), read(sel), write(y) });
        for (sel, 0..) |id, r| {
            const dst = y[r * dim ..][0..dim];
            if (id < 0) @memset(dst, 0) else @memcpy(dst, x[@as(usize, @intCast(id)) * dim ..][0..dim]);
        }
    }

    pub fn scatterAddRows(self: *Ops, x: []const f32, sel: []const i32, y: []f32, dim: usize) !void {
        try validateRows(y, sel, x, dim);
        if (self.ctx) |ctx| {
            // Stable CSR avoids racing atomics and keeps repeated additions in input order.
            const starts = try self.allocator.alloc(u32, y.len / dim + 1);
            defer self.allocator.free(starts);
            const indices = try self.allocator.alloc(u32, sel.len);
            defer self.allocator.free(indices);
            @memset(starts, 0);
            for (sel) |id| if (id >= 0) {
                starts[@intCast(id)] += 1;
            };
            for (1..starts.len) |i| starts[i] += starts[i - 1];
            var i = sel.len;
            while (i > 0) {
                i -= 1;
                if (sel[i] < 0) continue;
                const id: usize = @intCast(sel[i]);
                starts[id] -= 1;
                indices[starts[id]] = @intCast(i);
            }
            return self.runGpu(ctx, "scatter", blocks(y.len), .{ .n = dim, .rows = y.len / dim }, .{ read(x), read(starts), read(indices[0..starts[starts.len - 1]]), update(y) });
        }
        for (sel, 0..) |id, r| if (id >= 0) {
            const off = @as(usize, @intCast(id)) * dim;
            for (y[off..][0..dim], x[r * dim ..][0..dim]) |*v, a| v.* += a;
        };
    }

    pub fn rescaledCotangent(self: *Ops, grad: []f32, target: f32) f32 {
        if (grad.len == 0 or target <= 0 or !std.math.isFinite(target)) return 1;
        if (self.ctx) |ctx| {
            var factor = [_]f32{1};
            // The original infallible API can retry on host since publication
            // happens only after a successful wait.
            gpuRescale(self, ctx, grad, target, &factor) catch return rescaleHost(grad, target);
            return factor[0];
        }
        return rescaleHost(grad, target);
    }

    /// In-place IEEE-754 RNE BF16 rounding (bit-exact match to `pack.bf16FromF32`).
    pub fn roundBf16(self: *Ops, x: []f32) !void {
        if (x.len == 0) return;
        if (self.ctx) |ctx| return self.runCommon1D(ctx, "round_bf16", x.len, .{x.len}, .{update(x)});
        for (x) |*v| v.* = bf16RoundF32(v.*);
    }

    pub fn bf16Pack(self: *Ops, src: []const f32, dst: []u16) !void {
        return self.bf16PackBound(src, dst, null, null);
    }

    pub fn bf16PackBound(self: *Ops, src: []const f32, dst: []u16, dst_bound: ?Bound, pool: ?*Pool) !void {
        if (src.len != dst.len) return error.ShapeMismatch;
        if (src.len == 0) return;
        if (self.ctx) |ctx| {
            const dst_zc = dst_bound != null or self.lookupBound(std.mem.sliceAsBytes(dst).ptr, dst.len * @sizeOf(u16)) != null;
            if (!dst_zc and pool != null and src.len >= (1 << 20)) {
                try self.flush();
                bf16PackHostMt(src, dst, pool.?);
                return;
            }
            return self.runGpu(ctx, "bf16_pack", blocks(src.len), .{ .n = src.len }, .{ read(src), writeOrBound(dst, dst_bound) });
        }
        if (pool != null and src.len >= (1 << 20)) {
            bf16PackHostMt(src, dst, pool.?);
            return;
        }
        for (dst, src) |*d, v| d.* = f32ToBf16(v);
    }

    pub fn bf16Unpack(self: *Ops, src: []const u16, dst: []f32) !void {
        return self.bf16UnpackBound(src, null, dst, null);
    }

    pub fn bf16UnpackBound(self: *Ops, src: []const u16, src_bound: ?Bound, dst: []f32, pool: ?*Pool) !void {
        if (src.len != dst.len) return error.ShapeMismatch;
        if (src.len == 0) return;
        if (self.ctx) |ctx| {
            const src_zc = src_bound != null or self.lookupBound(std.mem.sliceAsBytes(src).ptr, src.len * @sizeOf(u16)) != null;
            if (!src_zc and pool != null and src.len >= (1 << 20)) {
                try self.flush();
                bf16UnpackHostMt(src, dst, pool.?);
                return;
            }
            return self.runGpu(ctx, "bf16_unpack", blocks(src.len), .{ .n = src.len }, .{ readOrBound(src, src_bound), write(dst) });
        }
        if (pool != null and src.len >= (1 << 20)) {
            bf16UnpackHostMt(src, dst, pool.?);
            return;
        }
        for (dst, src) |*d, u| d.* = @bitCast(@as(u32, u) << 16);
    }

    pub const UnscaleDecomp = metal_common.UnscaleDecomp;
    pub const decomposeUnscaleDivisor = metal_common.decomposeUnscaleDivisor;
    pub const unscaleElemF32 = metal_common.unscaleElemF32Decomp;

    /// Wide-divisor FP32 unscaling (`x[i] = RNE_f32(x[i] / denom)` with single-rounded exact
    /// quotient on both CPU and GPU, or NaN if `!isFinite(denom) || denom == 0`).
    /// Uses full 53-bit `u64` integer division so CPU and GPU match bit-for-bit on all normals,
    /// subnormals, wide exponents, and midpoint ties without intermediate `f64` double-rounding.
    pub fn unscaleSlices(self: *Ops, slices: []const []f32, denom: f64) !void {
        if (slices.len == 0) return;
        const dc = decomposeUnscaleDivisor(denom);
        if (self.ctx) |ctx| {
            const d_bits: u64 = @bitCast(if (dc.bad) std.math.nan(f64) else denom);
            const d_lo: u32 = @truncate(d_bits);
            const d_hi: u32 = @truncate(d_bits >> 32);
            var idx: usize = 0;
            while (idx < slices.len) {
                var scope = try self.openBatch(ctx, true, 32);
                defer scope.deinit();
                const b_ctx = scope.get();
                var batch_n: usize = 0;
                while (idx < slices.len and batch_n < 32 and b_ctx.used + 1 < 64) : (idx += 1) {
                    const sl = slices[idx];
                    if (sl.len < 4096) continue;
                    const b = try b_ctx.prepare(.{update(sl)});
                    try b_ctx.encodeCommon1D("unscale_f32", sl.len, .{ sl.len, d_lo, d_hi, @as(u32, 0) }, &.{ b[0], b[0] }, batch_n == 0);
                    batch_n += 1;
                }
                try scope.finish();
            }
            var any_small = false;
            for (slices) |sl| if (sl.len > 0 and sl.len < 4096) {
                any_small = true;
                break;
            };
            if (any_small) {
                try self.flush();
                for (slices) |sl| {
                    if (sl.len == 0 or sl.len >= 4096) continue;
                    if (dc.bad) {
                        @memset(sl, std.math.nan(f32));
                    } else for (sl) |*v| v.* = unscaleElemF32(v.*, dc);
                }
            }
            return;
        }
        for (slices) |sl| {
            if (sl.len == 0) continue;
            if (dc.bad) {
                @memset(sl, std.math.nan(f32));
            } else for (sl) |*v| v.* = unscaleElemF32(v.*, dc);
        }
    }

    pub const AdamwResult = struct { x: f32, m: f32, v: f32, ok: bool };

    /// Exact elementwise AdamW formula matching the Metal `adamw_check`/`adamw_apply` shaders.
    pub fn adamwElem(x: f32, g: f32, m: f32, v: f32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32) AdamwResult {
        const gg = g * g;
        if (!std.math.isFinite(g) or !std.math.isFinite(gg)) return .{ .x = x, .m = m, .v = v, .ok = false };
        const one_m_b1: f32 = 1.0 - beta1;
        const one_m_b2: f32 = 1.0 - beta2;
        const decay: f32 = 1.0 - lr * wd;
        const first = beta1 * m + one_m_b1 * g;
        const second = beta2 * v + (one_m_b2 * g) * g;
        const nx = x * decay - (lr * first) / (@sqrt(second) + eps);
        const ok = std.math.isFinite(first) and std.math.isFinite(second) and std.math.isFinite(nx);
        return .{ .x = nx, .m = first, .v = second, .ok = ok };
    }

    /// Pre-compiles/checks GPU AdamW PSOs (pure pre-submission check; zero GPU state mutation).
    pub fn ensureAdamwPipelines(self: *Ops) bool {
        const ctx = self.ctx orelse return false;
        if (ctx.getCached("tune:adamw_check") != null and ctx.getCached("tune:adamw_apply") != null) return true;
        ctx.compileEntries("tune", shader, &entries, true) catch return false;
        return ctx.getCached("tune:adamw_check") != null and ctx.getCached("tune:adamw_apply") != null;
    }

    /// Fused two-phase GPU AdamW (`adamw_check` -> barrier -> `adamw_apply`) in ONE Metal command buffer.
    /// Guarantees atomic per-unit rollback if any element in a unit produces a non-finite value.
    /// Sets `committed.* = true` immediately before submitting the command buffer so callers never
    /// fall back to CPU and double-update after submission.
    pub fn adamwStepBound(
        self: *Ops,
        p_bound: Bound,
        g_bound: Bound,
        m_bound: Bound,
        v_bound: Bound,
        descs: []const AdamwTensorDesc,
        total_blocks: usize,
        unit_bad_out: []u32,
        hyper: AdamwHyper,
        committed: *bool,
    ) !void {
        committed.* = false;
        if (descs.len == 0 or total_blocks == 0) {
            @memset(unit_bad_out, 0);
            return;
        }
        const ctx = self.ctx orelse return error.ShapeMismatch;
        if (self.stream != null) try self.flush();
        @memset(unit_bad_out, 0);
        var b_ctx = self.batch(ctx);
        defer b_ctx.deinit();
        const hyper_arr = [_]AdamwHyper{hyper};
        const b = try b_ctx.prepare(.{
            boundRead(p_bound), // 0
            boundRead(g_bound), // 1
            boundRead(m_bound), // 2
            boundRead(v_bound), // 3
            read(descs), // 4
            update(unit_bad_out), // 5
            read(&hyper_arr), // 6
        });
        const p = Params{ .n = total_blocks, .k = descs.len };
        try b_ctx.encode("adamw_check", total_blocks, p, &b);
        try b_ctx.encode("adamw_apply", total_blocks, p, &b);
        committed.* = true;
        try b_ctx.finish();
    }

    pub fn axpyF32(self: *Ops, y: []f32, x: []const f32, s: f32) !void {
        if (y.len != x.len) return error.ShapeMismatch;
        if (y.len == 0) return;
        if (self.ctx) |ctx| {
            if (y.len >= 4096 or self.stream != null) return self.runCommon1D(ctx, "axpy", y.len, .{ y.len, @as(u32, @bitCast(s)) }, .{ update(y), read(x) });
        }
        for (y, x) |*dst, v| dst.* += v * s;
    }

    pub fn scaleF32(self: *Ops, x: []f32, s: f32) !void {
        if (x.len == 0) return;
        if (self.ctx) |ctx| {
            if (x.len >= 4096 or self.stream != null) return self.runGpu(ctx, "scale_f32", blocks(x.len), .{ .n = x.len, .value = s }, .{update(x)});
        }
        for (x) |*v| v.* *= s;
    }

    fn shouldZeroOnGpu(self: *const Ops, len: usize) bool {
        return self.ctx != null and (len >= 65536 or self.stream != null);
    }

    /// Zero a float slice on GPU when large (`>= 65536` floats = `256 KiB`) or a GPU stream is active, else CPU `@memset`.
    pub fn zeroF32(self: *Ops, x: []f32) !void {
        if (x.len == 0) return;
        if (self.shouldZeroOnGpu(x.len)) {
            return self.runCommon1D(self.ctx.?, "zero", x.len, .{x.len}, .{write(x)});
        }
        @memset(x, 0);
    }

    /// Copy a float slice on GPU when large (`>= 65536` floats = `256 KiB`), else CPU `@memcpy`.
    pub fn copyF32(self: *Ops, src: []const f32, dst: []f32) !void {
        if (src.len != dst.len) return error.ShapeMismatch;
        if (src.len == 0) return;
        if (self.ctx) |ctx| {
            if (src.len >= 65536 or self.stream != null) return self.runCommon1D(ctx, "copy", src.len, .{src.len}, .{ read(src), write(dst) });
        }
        @memcpy(dst, src);
    }

    /// GPU token embedding lookup + 4-stream replication + `pre = [1, 0, 0, 0]`.
    /// Supports BF16 (`bits == 0`), 8-bit (`bits == 8`), and 4-bit (`bits == 4`) affine-quantized embeddings.
    pub fn embedLookup(
        self: *Ops,
        ids: []const u32,
        weight_bytes: []const u8,
        weight_bound: ?Bound,
        scales_bf16: ?[]const u16,
        scales_bound: ?Bound,
        biases_bf16: ?[]const u16,
        biases_bound: ?Bound,
        x_out: []f32,
        pre_out: []f32,
        dim: usize,
        bits: usize,
        groups: usize,
    ) !void {
        if (dim == 0 or x_out.len != ids.len * 4 * dim or pre_out.len != ids.len * 4) return error.ShapeMismatch;
        if (bits != 0 and bits != 4 and bits != 8) return error.ShapeMismatch;
        if (bits != 0 and (groups == 0 or dim % groups != 0 or scales_bf16 == null or biases_bf16 == null)) return error.ShapeMismatch;
        if (ids.len == 0) return;
        if (self.ctx) |ctx| {
            const gsize = if (bits != 0) dim / groups else 1;
            const sc_slice: []const u16 = scales_bf16 orelse &.{};
            const bi_slice: []const u16 = biases_bf16 orelse &.{};
            return self.runGpu(ctx, "embed_lookup", blocks(ids.len * dim), .{
                .n = dim,
                .rows = ids.len,
                .groups = groups,
                .k = gsize,
                .flag = @intCast(bits),
            }, .{
                read(ids),
                readOrBound(weight_bytes, weight_bound),
                readOrBound(sc_slice, scales_bound),
                readOrBound(bi_slice, biases_bound),
                write(x_out),
                write(pre_out),
            });
        }
        const gsize = if (bits != 0) dim / groups else 1;
        for (ids, 0..) |id, i| {
            const base = i * 4 * dim;
            for (0..dim) |j| {
                const k = @as(usize, id) * dim + j;
                const val: f32 = if (bits != 0) blk: {
                    const byte = weight_bytes[k * bits / 8];
                    const code: u32 = if (bits == 8) byte else if (k % 2 == 0) byte & 15 else byte >> 4;
                    const gi = k / gsize;
                    const sc: f32 = @bitCast(@as(u32, scales_bf16.?[gi]) << 16);
                    const bi: f32 = @bitCast(@as(u32, biases_bf16.?[gi]) << 16);
                    break :blk bf16RoundF32(@as(f32, @floatFromInt(code)) * sc + bi);
                } else blk: {
                    const u = std.mem.readInt(u16, weight_bytes[k * 2 ..][0..2], .little);
                    break :blk @bitCast(@as(u32, u) << 16);
                };
                x_out[base + j] = val;
                x_out[base + dim + j] = val;
                x_out[base + 2 * dim + j] = val;
                x_out[base + 3 * dim + j] = val;
            }
            pre_out[4 * i] = 1;
            pre_out[4 * i + 1] = 0;
            pre_out[4 * i + 2] = 0;
            pre_out[4 * i + 3] = 0;
        }
    }

    /// Dequantize Engram FP8 E4M3 weights + E8M0 block-32 scales into BF16-rounded F32.
    pub fn engramDequantFp8(self: *Ops, w: []const u8, s: []const u8, out: []f32) !void {
        if (w.len != out.len or w.len % 32 != 0 or s.len != w.len / 32) return error.ShapeMismatch;
        if (w.len == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "engram_dequant_fp8", blocks(w.len), .{ .n = w.len }, .{ read(w), read(s), write(out) });
        }
        for (out, w, 0..) |*dst, raw_w, j| {
            const e: u32 = (raw_w >> 3) & 15;
            const m: f32 = @floatFromInt((raw_w & 7) + (if (e == 0) @as(u32, 0) else 8));
            const w_sc: f32 = @bitCast((@max(e, 1) + 117) << 23);
            const w_val = if (raw_w >= 128) -(m * w_sc) else (m * w_sc);
            const sb = s[j / 32];
            const e8: f32 = if (sb == 0) @bitCast(@as(u32, 0x0040_0000)) else @bitCast(@as(u32, sb) << 23);
            dst.* = bf16RoundF32(w_val * e8);
        }
    }

    /// Out-of-place RoPE copy + rotate (+ optional BF16 rounding before/after rotation).
    pub fn ropeRotateOut(
        self: *Ops,
        src: []const f32,
        dst: []f32,
        c: []const f32,
        s: []const f32,
        heads: usize,
        dim: usize,
        rd: usize,
        inverse: bool,
        round_in: bool,
        round_out: bool,
    ) !void {
        if (src.len != dst.len) return error.ShapeMismatch;
        if (rd == 0) {
            try self.copyF32(src, dst);
            if (round_in or round_out) try self.roundBf16(dst);
            return;
        }
        if (rd % 2 != 0 or rd > dim or heads == 0 or c.len == 0 or c.len != s.len or c.len % (rd / 2) != 0 or src.len % (dim * heads * (c.len / (rd / 2))) != 0) return error.ShapeMismatch;
        const pairs = rd / 2;
        const rows = src.len / dim;
        if (rows == 0) return;
        const flag: u32 = @as(u32, @intFromBool(inverse)) | (@as(u32, @intFromBool(round_in)) << 1) | (@as(u32, @intFromBool(round_out)) << 2);
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "rope_copy", blocks(src.len), .{
                .n = dim,
                .k = pairs,
                .rows = rows,
                .groups = heads,
                .length = c.len,
                .flag = flag,
            }, .{ read(src), read(c), read(s), write(dst) });
        }
        @memcpy(dst, src);
        if (round_in) for (dst) |*v| {
            v.* = bf16RoundF32(v.*);
        };
        try self.ropeRotate(dst, c, s, heads, dim, rd, inverse);
        if (round_out) for (dst) |*v| {
            v.* = bf16RoundF32(v.*);
        };
    }

    /// Fused inverse RoPE + accumulate (`dx_accum += rotate(dy, !inverse)`) in one GPU pass.
    pub fn ropeBwdAdd(
        self: *Ops,
        dy: []const f32,
        dx_accum: []f32,
        c: []const f32,
        s: []const f32,
        heads: usize,
        dim: usize,
        rd: usize,
        inverse: bool,
    ) !void {
        if (dy.len != dx_accum.len) return error.ShapeMismatch;
        if (rd == 0) return self.axpyF32(dx_accum, dy, 1);
        if (rd % 2 != 0 or rd > dim or heads == 0 or c.len == 0 or c.len != s.len or c.len % (rd / 2) != 0 or dy.len % (dim * heads * (c.len / (rd / 2))) != 0) return error.ShapeMismatch;
        const pairs = rd / 2;
        const rows = dy.len / dim;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "rope_bwd_add", blocks(dy.len), .{
                .n = dim,
                .k = pairs,
                .rows = rows,
                .groups = heads,
                .length = c.len,
                .flag = @intFromBool(!inverse),
            }, .{ read(dy), read(c), read(s), update(dx_accum) });
        }
        const tmp = try self.allocator.dupe(f32, dy);
        defer self.allocator.free(tmp);
        try self.ropeRotate(tmp, c, s, heads, dim, rd, !inverse);
        for (dx_accum, tmp) |*d, v| d.* += v;
    }

    /// Fused router projection + top-k sqrt-softplus routing in ONE Metal Batch (NAX FP32 GEMM + router_fwd).
    pub fn routerGemmFwd(
        self: *Ops,
        x: []const f32,
        router_w: []const f32,
        router_bound: ?Bound,
        bias: []const f32,
        bias_bound: ?Bound,
        logits_out: []f32,
        ids_out: []u32,
        scores_out: []f32,
        w_out: []f32,
        rows: usize,
        dim: usize,
        experts: usize,
        top_k: usize,
        route_scale: f32,
    ) !void {
        if (dim == 0 or experts == 0 or top_k == 0 or top_k > experts or top_k > 64 or
            x.len != rows * dim or router_w.len != experts * dim or bias.len != experts or
            logits_out.len != rows * experts or ids_out.len != rows * top_k or
            scores_out.len != rows * top_k or w_out.len != rows * top_k) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            var scope = try self.openBatch(ctx, true, 7);
            defer scope.deinit();
            const b_ctx = scope.get();
            const b = try b_ctx.prepare(.{
                read(x), // 0
                readOrBound(router_w, router_bound), // 1
                readOrBound(bias, bias_bound), // 2
                write(logits_out), // 3
                write(ids_out), // 4
                write(scores_out), // 5
                write(w_out), // 6
            });
            // Use true IEEE-754 FP32 `linear_mm_nt` (no TF32 truncation) for exact top-k routing parity.
            try b_ctx.encode("linear_mm_nt", tiles64(rows) * tiles64(experts), .{
                .rows = rows,
                .n = experts,
                .k = dim,
                .groups = 1,
                .flag = 1,
            }, &.{ b[0], b[1], b[3] });
            try b_ctx.encode("router_fwd", rows, .{
                .n = experts,
                .k = top_k,
                .rows = rows,
                .value = route_scale,
            }, &.{ b[3], b[2], b[4], b[5], b[6] });
            try scope.finish();
            // CPU immediately reads `ids_out` and `w_out` for expert counting sort.
            return self.flush();
        }
        try self.gemmF32(x, router_w, logits_out, rows, experts, dim, false, true, false);
        try self.routerFwd(logits_out, bias, ids_out, scores_out, w_out, rows, experts, top_k, route_scale);
    }

    /// Fused router backward + NAX FP32 dx (+ optional d_router) GEMMs in ONE Metal Batch.
    /// Skips `dz^T @ x` completely when `d_router_accum == null` (frozen router).
    pub fn routerGemmBwd(
        self: *Ops,
        x: []const f32,
        router_w: []const f32,
        router_bound: ?Bound,
        logits: []const f32,
        ids: []const u32,
        scores: []const f32,
        w: []const f32,
        dw: []const f32,
        dx_accum: []f32,
        d_router_accum: ?[]f32,
        rows: usize,
        dim: usize,
        experts: usize,
        top_k: usize,
        route_scale: f32,
    ) !void {
        if (dim == 0 or experts == 0 or top_k == 0 or top_k > experts or
            x.len != rows * dim or dx_accum.len != x.len or router_w.len != experts * dim or
            logits.len != rows * experts or ids.len != rows * top_k or
            scores.len != rows * top_k or w.len != rows * top_k or dw.len != rows * top_k) return error.ShapeMismatch;
        if (d_router_accum) |dr| if (dr.len != experts * dim) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            var scope = try self.openBatch(ctx, true, 10);
            defer scope.deinit();
            const b_ctx = scope.get();
            const b = try b_ctx.prepare(.{
                read(logits), // 0
                read(ids), // 1
                read(scores), // 2
                read(w), // 3
                read(dw), // 4
                scratch(rows * experts), // 5: dz
                readOrBound(router_w, router_bound), // 6
                update(dx_accum), // 7
            });
            try b_ctx.encode("router_bwd", rows, .{
                .n = experts,
                .k = top_k,
                .rows = rows,
                .value = route_scale,
            }, b[0..6]);
            try b_ctx.encode("linear_mm", tiles64(rows) * tiles64(dim), .{
                .rows = rows,
                .n = dim,
                .k = experts,
                .groups = 1,
                .mult = 1,
            }, &.{ b[5], b[6], b[7] });
            if (d_router_accum) |dr| {
                const gb = try b_ctx.prepare(.{ read(x), update(dr) });
                try b_ctx.encode("linear_mm", tiles64(experts) * tiles64(dim), .{
                    .rows = experts,
                    .n = dim,
                    .k = rows,
                    .groups = 1,
                    .mask = 1,
                    .mult = 1,
                }, &.{ b[5], gb[0], gb[1] });
            }
            return scope.finish();
        }
        const dz = try self.allocator.alloc(f32, rows * experts);
        defer self.allocator.free(dz);
        try self.routerBwd(logits, ids, scores, w, dw, dz, rows, experts, top_k, route_scale);
        try self.gemmF32(dz, router_w, dx_accum, rows, dim, experts, false, false, true);
        if (d_router_accum) |dr| {
            try self.gemmF32(dz, x, dr, experts, dim, rows, true, false, true);
        }
    }

    /// Single-CB multi-group NAX layer experts forward:
    /// Folds all 6 expert scale banks on GPU, runs 1 `gather`, 1 `ragged_scale_had_f16` per proj,
    /// launches ALL rate groups concurrently with zero inter-group barriers via `tune_nax.encodeStqRagged`,
    /// runs 1 `swiglu_weighted` and 1 `scatter_active` — ONE Metal command buffer for the whole layer!
    pub fn stqLayerExpertsFwd(
        self: *Ops,
        route_w: []const f32,
        seg_starts: []const u32,
        lp: LayerExpertsParams,
        io: RaggedMlpIO,
    ) !void {
        const ctx = self.ctx orelse return error.ShapeMismatch;
        if (!tune_nax.available(ctx)) return error.ShapeMismatch;
        const e = lp.experts;
        const d = lp.in_dim;
        const h = lp.inter_dim;
        if (e == 0 or e > 1024 or d == 0 or h == 0 or d % 128 != 0 or h % 128 != 0 or
            seg_starts.len != e + 1 or seg_starts[0] != 0 or lp.groups.len == 0 or lp.groups.len > 32) return error.ShapeMismatch;
        const rows: usize = seg_starts[e];
        if (rows == 0) return;
        if (route_w.len != rows or io.sel.len != rows or io.csr_starts.len != io.active_tokens.len + 1 or io.csr_indices.len != rows) return error.ShapeMismatch;

        // Precompute per-group decode specs and compact tile maps into one concatenated buffer.
        var specs_g: [32]tune_nax.StqDecodeSpec = undefined;
        var specs_u: [32]tune_nax.StqDecodeSpec = undefined;
        var specs_d: [32]tune_nax.StqDecodeSpec = undefined;
        var grp_bm: [32]u32 = undefined;
        var grp_tm_off: [32]usize = undefined;
        var grp_tm_len: [32]usize = undefined;
        var total_tiles: usize = 0;
        var max_group_e: usize = 0;
        for (lp.groups, 0..) |g, gi| {
            if (!canUseNaxStq(ctx, g.gate) or !canUseNaxStq(ctx, g.up) or !canUseNaxStq(ctx, g.down)) return error.ShapeMismatch;
            specs_g[gi] = try naxStqSpec(g.gate);
            specs_u[gi] = try naxStqSpec(g.up);
            specs_d[gi] = try naxStqSpec(g.down);
            const g_seg = seg_starts[g.first_expert .. g.first_expert + g.n_experts + 1];
            var gh: usize = 0;
            for (0..g.n_experts) |le| gh = @max(gh, g_seg[le + 1] - g_seg[le]);
            const bm = tune_nax.chooseRaggedBm(gh);
            grp_bm[gi] = bm;
            grp_tm_off[gi] = total_tiles;
            const n_t = tune_nax.raggedTileMapLen(g_seg, bm);
            grp_tm_len[gi] = n_t;
            total_tiles += n_t;
            max_group_e = @max(max_group_e, g.n_experts);
        }
        if (total_tiles == 0) return;

        var tm_stack: [2048]tune_nax.TileMapEntry = undefined;
        const tm_heap = if (total_tiles > tm_stack.len) try self.allocator.alloc(tune_nax.TileMapEntry, total_tiles) else null;
        defer if (tm_heap) |buf| self.allocator.free(buf);
        const tmap_all = if (tm_heap) |buf| buf else tm_stack[0..total_tiles];
        for (lp.groups, 0..) |g, gi| {
            if (grp_tm_len[gi] == 0) continue;
            const g_seg = seg_starts[g.first_expert .. g.first_expert + g.n_experts + 1];
            _ = tune_nax.fillRaggedTileMap(g_seg, grp_bm[gi], tmap_all[grp_tm_off[gi]..][0..grp_tm_len[gi]]);
        }

        var id_stack: [1024]u32 = undefined;
        const id_ident = id_stack[0..max_group_e];
        for (id_ident, 0..) |*v, i| v.* = @intCast(i);

        var err_flag = [_]u32{0};
        if (self.stream != null) try self.flush();
        var b_ctx = self.batch(ctx);
        defer b_ctx.deinit();

        const max_dim = @max(d, h);
        const common = try b_ctx.prepare(.{
            read(seg_starts), // 0
            read(route_w), // 1
            read(id_ident), // 2
            read(tmap_all), // 3
            readOrBound(lp.keep, lp.keep_bound), // 4
            readOrBound(lp.group_ids, lp.group_ids_bound), // 5
            update(&err_flag), // 6
            Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 7: x_h
            scratch(rows * h), // 8: g_buf
            scratch(rows * h), // 9: u_buf
            scratch(rows * h), // 10: weighted
            scratch(rows * d), // 11: z_down
            scratch(rows * d), // 12: x_buf
            scratch(rows * d), // 13: y_buf
            boundRead(io.x_full), // 14
            read(io.sel), // 15
            read(io.active_tokens), // 16
            read(io.csr_starts), // 17
            read(io.csr_indices), // 18
            boundRead(io.y_full), // 19
        });

        // Fold all 6 scale banks concurrently (no inter-dispatch barriers!) + gather x concurrently!
        const scale_specs = [6]ExpertScaleSpec{ lp.su_gate, lp.sv_gate, lp.su_up, lp.sv_up, lp.su_down, lp.sv_down };
        const scale_widths = [6]usize{ d, h, d, h, h, d };
        var folded: [6]Bound = undefined;
        var fold_base: [6]Bound = undefined;
        var fold_delta: [6]Bound = undefined;
        var fold_gsc: [6]Bound = undefined;
        var fold_flags: [6]u32 = undefined;
        for (scale_specs, scale_widths, 0..) |sp, w, si| {
            fold_flags[si] = @as(u32, @intFromBool(sp.delta != null)) | (@as(u32, @intFromBool(sp.group_scales != null)) << 1);
            const sb = try b_ctx.prepare(.{
                boundRead(sp.base_f16),
                read(sp.delta orelse &.{}),
                read(sp.group_scales orelse &.{}),
                scratch(e * w),
            });
            fold_base[si] = sb[0];
            fold_delta[si] = sb[1];
            fold_gsc[si] = sb[2];
            folded[si] = sb[3];
        }
        for (scale_widths, 0..) |w, si| {
            try b_ctx.encodeOpt("fold_expert_scales_f16", blocks(e * w), .{
                .n = w,
                .rows = e * w,
                .flag = fold_flags[si],
            }, &.{ fold_base[si], fold_delta[si], common[4], common[5], fold_gsc[si], folded[si], common[6] }, si == 0);
        }

        // Gather all active rows concurrently with scale folds (reads common[14..15], writes common[12]).
        try b_ctx.encodeOpt("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ common[14], common[15], common[12] }, false);

        // Gate: scale_had -> concurrent all-group NAX STQ ragged -> had_scale
        try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ common[12], folded[0], common[0], common[7] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const g_codes = g.gate.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, common[7], g_codes, common[2], seg_b, tm_b, common[8], specs_g[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[8], folded[1], common[0], common[8] });

        // Up: scale_had -> concurrent all-group NAX STQ ragged -> had_scale
        try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ common[12], folded[2], common[0], common[7] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const u_codes = g.up.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, common[7], u_codes, common[2], seg_b, tm_b, common[9], specs_u[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ common[9], folded[3], common[0], common[9] });

        // Weighted SwiGLU
        try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = lp.swiglu_limit }, &.{ common[8], common[9], common[1], common[10] });

        // Down: scale_had -> concurrent all-group NAX STQ ragged -> had_scale -> scatter_active
        try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ common[10], folded[4], common[0], common[7] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const d_codes = g.down.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, common[7], d_codes, common[2], seg_b, tm_b, common[11], specs_d[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ common[11], folded[5], common[0], common[13] });
        try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ common[13], common[16], common[17], common[18], common[19] });

        try b_ctx.finish();
        if ((err_flag[0] & 1) != 0) return error.FoldNonFinite;
        if ((err_flag[0] & 2) != 0) return error.FoldSignOrZeroCorrupt;
    }

    /// Single-CB multi-group NAX layer experts recompute+backward with fused GPU scale fold & grad!
    pub fn stqLayerExpertsBwd(
        self: *Ops,
        route_w: []const f32,
        seg_starts: []const u32,
        lp: LayerExpertsParams,
        grads: LayerExpertsGrads,
        io: RaggedMlpIO,
    ) !void {
        const ctx = self.ctx orelse return error.ShapeMismatch;
        if (!tune_nax.available(ctx)) return error.ShapeMismatch;
        const e = lp.experts;
        const d = lp.in_dim;
        const h = lp.inter_dim;
        if (e == 0 or e > 1024 or d == 0 or h == 0 or d % 128 != 0 or h % 128 != 0 or
            seg_starts.len != e + 1 or seg_starts[0] != 0 or lp.groups.len == 0 or lp.groups.len > 32 or
            io.dy_full == null or io.dx_full == null) return error.ShapeMismatch;
        const rows: usize = seg_starts[e];
        if (rows == 0) return;
        if (route_w.len != rows or grads.d_route_w_out.len != rows or io.sel.len != rows or
            io.csr_starts.len != io.active_tokens.len + 1 or io.csr_indices.len != rows) return error.ShapeMismatch;

        var specs_g: [32]tune_nax.StqDecodeSpec = undefined;
        var specs_u: [32]tune_nax.StqDecodeSpec = undefined;
        var specs_d: [32]tune_nax.StqDecodeSpec = undefined;
        var grp_bm: [32]u32 = undefined;
        var grp_tm_off: [32]usize = undefined;
        var grp_tm_len: [32]usize = undefined;
        var total_tiles: usize = 0;
        var max_group_e: usize = 0;
        for (lp.groups, 0..) |g, gi| {
            if (!canUseNaxStq(ctx, g.gate) or !canUseNaxStq(ctx, g.up) or !canUseNaxStq(ctx, g.down)) return error.ShapeMismatch;
            specs_g[gi] = try naxStqSpec(g.gate);
            specs_u[gi] = try naxStqSpec(g.up);
            specs_d[gi] = try naxStqSpec(g.down);
            const g_seg = seg_starts[g.first_expert .. g.first_expert + g.n_experts + 1];
            var gh: usize = 0;
            for (0..g.n_experts) |le| gh = @max(gh, g_seg[le + 1] - g_seg[le]);
            const bm = tune_nax.chooseRaggedBm(gh);
            grp_bm[gi] = bm;
            grp_tm_off[gi] = total_tiles;
            const n_t = tune_nax.raggedTileMapLen(g_seg, bm);
            grp_tm_len[gi] = n_t;
            total_tiles += n_t;
            max_group_e = @max(max_group_e, g.n_experts);
        }
        if (total_tiles == 0) return;

        var tm_stack: [2048]tune_nax.TileMapEntry = undefined;
        const tm_heap = if (total_tiles > tm_stack.len) try self.allocator.alloc(tune_nax.TileMapEntry, total_tiles) else null;
        defer if (tm_heap) |buf| self.allocator.free(buf);
        const tmap_all = if (tm_heap) |buf| buf else tm_stack[0..total_tiles];
        for (lp.groups, 0..) |g, gi| {
            if (grp_tm_len[gi] == 0) continue;
            const g_seg = seg_starts[g.first_expert .. g.first_expert + g.n_experts + 1];
            _ = tune_nax.fillRaggedTileMap(g_seg, grp_bm[gi], tmap_all[grp_tm_off[gi]..][0..grp_tm_len[gi]]);
        }

        var id_stack: [1024]u32 = undefined;
        const id_ident = id_stack[0..max_group_e];
        for (id_ident, 0..) |*v, i| v.* = @intCast(i);

        var err_flag = [_]u32{0};
        if (self.stream != null) try self.flush();
        var b_ctx = self.batch(ctx);
        defer b_ctx.deinit();

        const max_dim = @max(d, h);
        const common = try b_ctx.prepare(.{
            read(seg_starts), // 0
            read(route_w), // 1
            read(id_ident), // 2
            read(tmap_all), // 3
            readOrBound(lp.keep, lp.keep_bound), // 4
            readOrBound(lp.group_ids, lp.group_ids_bound), // 5
            update(&err_flag), // 6
            write(grads.d_route_w_out), // 7
            boundRead(io.x_full), // 8
            boundRead(io.dy_full.?), // 9
            read(io.sel), // 10
            read(io.active_tokens), // 11
            read(io.csr_starts), // 12
            read(io.csr_indices), // 13
            boundRead(io.dx_full.?), // 14
        });
        const sc = try b_ctx.prepare(.{
            Arg{ .size = rows * max_dim * @sizeOf(f16) }, // 0: x_h
            scratch(rows * h), // 1: z_gate
            scratch(rows * h), // 2: g_buf -> overwritten in-place with d_g
            scratch(rows * h), // 3: z_up
            scratch(rows * h), // 4: u_buf -> overwritten in-place with d_u
            scratch(rows * h), // 5: weighted
            scratch(rows * max_dim), // 6: z_down -> reused as zb_down / zb_up / zb_gate
            scratch(rows * h), // 7: d_weighted
            scratch(rows * d), // 8: x_buf
            scratch(rows * d), // 9: dy_buf -> reused as dx_buf
        });

        const scale_specs = [6]ExpertScaleSpec{ lp.su_gate, lp.sv_gate, lp.su_up, lp.sv_up, lp.su_down, lp.sv_down };
        const grad_specs = [6]ExpertScaleGradSpec{ grads.su_gate, grads.sv_gate, grads.su_up, grads.sv_up, grads.su_down, grads.sv_down };
        const scale_widths = [6]usize{ d, h, d, h, h, d };
        var folded: [6]Bound = undefined;
        var base_b: [6]Bound = undefined;
        var delta_b: [6]Bound = undefined;
        var gsc_b: [6]Bound = undefined;
        var d_eff_b: [6]Bound = undefined;
        var s_flags: [6]u32 = undefined;
        for (scale_specs, scale_widths, 0..) |sp, w, si| {
            const flag: u32 = @as(u32, @intFromBool(sp.delta != null)) | (@as(u32, @intFromBool(sp.group_scales != null)) << 1);
            s_flags[si] = flag;
            const sb = try b_ctx.prepare(.{
                boundRead(sp.base_f16),
                read(sp.delta orelse &.{}),
                read(sp.group_scales orelse &.{}),
                scratch(e * w), // folded eff
                scratch(e * w), // d_eff
            });
            base_b[si] = sb[0];
            delta_b[si] = sb[1];
            gsc_b[si] = sb[2];
            folded[si] = sb[3];
            d_eff_b[si] = sb[4];
            try b_ctx.encodeOpt("fold_expert_scales_f16", blocks(e * w), .{
                .n = w,
                .rows = e * w,
                .flag = flag,
            }, &.{ sb[0], sb[1], common[4], common[5], sb[2], sb[3], common[6] }, si == 0);
        }

        // Gather x and dy concurrently with scale folds (all disjoint outputs!).
        try b_ctx.encodeOpt("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ common[8], common[10], sc[8] }, false);
        try b_ctx.encodeOpt("gather", blocks(rows * d), .{ .n = d, .rows = rows }, &.{ common[9], common[10], sc[9] }, false);

        // 1. Gate fwd
        try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ sc[8], folded[0], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const g_codes = g.gate.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], g_codes, common[2], seg_b, tm_b, sc[1], specs_g[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[1], folded[1], common[0], sc[2] });

        // 2. Up fwd
        try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ sc[8], folded[2], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const u_codes = g.up.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], u_codes, common[2], seg_b, tm_b, sc[3], specs_u[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[3], folded[3], common[0], sc[4] });

        // 3. Weighted SwiGLU
        try b_ctx.encode("swiglu_weighted", blocks(rows * h), .{ .n = rows * h, .k = h, .value = lp.swiglu_limit }, &.{ sc[2], sc[4], common[1], sc[5] });

        // 4. Down fwd (z_down only) + Down bwd (reuses sc[6] for zb_down after sv_down grad)
        try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[5], folded[4], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const d_codes = g.down.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], d_codes, common[2], seg_b, tm_b, sc[6], specs_d[gi], grp_tm_len[gi], grp_bm[gi], false);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 2 }, &.{ sc[6], folded[5], common[0], sc[6] });

        try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[9], sc[6], common[0], d_eff_b[5] });
        try b_ctx.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ sc[9], folded[5], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const d_codes = g.down.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], d_codes, common[2], seg_b, tm_b, sc[6], specs_d[gi], grp_tm_len[gi], grp_bm[gi], true);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ sc[6], folded[4], common[0], sc[7] });
        try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e, .flag = 1 }, &.{ sc[6], sc[5], common[0], d_eff_b[4] });

        // 5. Weighted SwiGLU bwd (overwrites sc[2]=d_g and sc[4]=d_u in place!)
        try b_ctx.encode("swiglu_weighted_bwd", rows, .{ .n = h, .value = lp.swiglu_limit }, &.{ sc[2], sc[4], common[1], sc[7], sc[2], sc[4], common[7] });

        // 6. Up bwd
        try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e, .flag = 1 }, &.{ sc[4], sc[3], common[0], d_eff_b[3] });
        try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[4], folded[3], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const u_codes = g.up.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], u_codes, common[2], seg_b, tm_b, sc[6], specs_u[gi], grp_tm_len[gi], grp_bm[gi], true);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 0 }, &.{ sc[6], folded[2], common[0], sc[9] });
        try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[6], sc[8], common[0], d_eff_b[2] });

        // 7. Gate bwd -> adds into dx_buf (sc[9])
        try b_ctx.encode("ragged_scale_grad", e * blocks(h), .{ .n = h, .groups = e, .flag = 1 }, &.{ sc[2], sc[1], common[0], d_eff_b[1] });
        try b_ctx.encode("ragged_scale_had_f16", rows * (h / 128), .{ .n = h, .groups = e }, &.{ sc[2], folded[1], common[0], sc[0] });
        {
            const pass = b_ctx.beginPass();
            for (lp.groups, 0..) |g, gi| {
                if (grp_tm_len[gi] == 0) continue;
                const g_codes = g.gate.bound orelse return error.ShapeMismatch;
                const seg_b = Bound{ .buffer = common[0].buffer, .offset = common[0].offset + @as(usize, g.first_expert) * @sizeOf(u32) };
                const tm_b = Bound{ .buffer = common[3].buffer, .offset = common[3].offset + grp_tm_off[gi] * @sizeOf(tune_nax.TileMapEntry) };
                try tune_nax.encodeStqRagged(ctx, pass, sc[0], g_codes, common[2], seg_b, tm_b, sc[6], specs_g[gi], grp_tm_len[gi], grp_bm[gi], true);
            }
        }
        try b_ctx.encode("ragged_had_scale", rows * (d / 128), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[6], folded[0], common[0], sc[9] });
        try b_ctx.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e, .flag = 1 }, &.{ sc[6], sc[8], common[0], d_eff_b[0] });

        // 8. Scatter dx back into full layer dx_full
        try b_ctx.encode("scatter_active", blocks(io.active_tokens.len * d), .{ .n = d, .rows = io.active_tokens.len }, &.{ sc[9], common[11], common[12], common[13], common[14] });

        // 9. Accumulate d_delta and d_group_scales concurrently with scatter_active and each other (disjoint outputs)!
        for (grad_specs, scale_widths, 0..) |gs, w, si| {
            const want_delta = gs.d_delta_accum != null;
            const want_gsc = gs.d_group_scales_accum != null;
            if (!want_delta and !want_gsc) continue;
            const g_flag: u32 = (s_flags[si] & 3) | (@as(u32, @intFromBool(want_delta)) << 2) | (@as(u32, @intFromBool(want_gsc)) << 3);
            const gb = try b_ctx.prepare(.{
                if (gs.d_delta_accum) |dd| update(dd) else read(@as([]const f32, &.{})),
                if (gs.d_group_scales_accum) |dg| update(dg) else read(@as([]const f32, &.{})),
            });
            try b_ctx.encodeOpt("grad_expert_scales_f16", e * blocks(w), .{
                .n = w,
                .groups = e,
                .flag = g_flag,
            }, &.{ base_b[si], delta_b[si], common[4], common[5], gsc_b[si], d_eff_b[si], gb[0], gb[1] }, false);
        }

        try b_ctx.finish();
        if ((err_flag[0] & 1) != 0) return error.FoldNonFinite;
        if ((err_flag[0] & 2) != 0) return error.FoldSignOrZeroCorrupt;
    }

    /// 4-stream HC collapse: y[r, j] = sum_{h=0..3} x[4*r+h, j] * pre[4*r+h] (+ optional BF16 round).
    pub fn collapseFwd(self: *Ops, x: []const f32, pre: []const f32, y: []f32, rows: usize, dim: usize, round_bf16: bool) !void {
        if (dim == 0 or x.len != rows * 4 * dim or pre.len != rows * 4 or y.len != rows * dim) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "collapse_fwd", blocks(rows * dim), .{ .n = dim, .rows = rows, .flag = @intFromBool(round_bf16) }, .{ read(x), read(pre), write(y) });
        }
        for (0..rows) |r| {
            const yr = y[r * dim ..][0..dim];
            @memset(yr, 0);
            for (0..4) |h| {
                const p = pre[4 * r + h];
                const xr = x[(4 * r + h) * dim ..][0..dim];
                for (yr, xr) |*dst, xv| dst.* += xv * p;
            }
            if (round_bf16) for (yr) |*dst| {
                dst.* = bf16RoundF32(dst.*);
            };
        }
    }

    /// 4-stream HC collapse backward: accumulates into dx_accum and dpre_accum.
    pub fn collapseBwd(self: *Ops, x: []const f32, pre: []const f32, dy: []const f32, dx_accum: []f32, dpre_accum: []f32, rows: usize, dim: usize) !void {
        if (dim == 0 or x.len != rows * 4 * dim or pre.len != rows * 4 or dy.len != rows * dim or
            dx_accum.len != x.len or dpre_accum.len != pre.len) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "collapse_bwd", rows, .{ .n = dim, .rows = rows }, .{ read(x), read(pre), read(dy), update(dx_accum), update(dpre_accum) });
        }
        for (0..rows) |r| {
            const dyr = dy[r * dim ..][0..dim];
            for (0..4) |h| {
                const idx = 4 * r + h;
                const p = pre[idx];
                const xr = x[idx * dim ..][0..dim];
                const dxr = dx_accum[idx * dim ..][0..dim];
                dpre_accum[idx] += dot32(dyr, xr);
                for (dxr, dyr) |*dst, g| dst.* += g * p;
            }
        }
    }

    /// 4-stream HC expand: out[4*r+h, j] = y[r, j]*mix[r, 4+h] + sum_k x[4*r+k, j]*mix[r, 8+4*k+h].
    pub fn expandFwd(self: *Ops, x: []const f32, y: []const f32, mix: []const f32, out: []f32, rows: usize, dim: usize, round_bf16: bool) !void {
        if (dim == 0 or x.len != rows * 4 * dim or y.len != rows * dim or mix.len != rows * 24 or out.len != x.len) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "expand_fwd", blocks(rows * dim), .{ .n = dim, .rows = rows, .flag = @intFromBool(round_bf16) }, .{ read(x), read(y), read(mix), write(out) });
        }
        for (0..rows) |r| {
            const m = mix[r * 24 ..][0..24];
            const yr = y[r * dim ..][0..dim];
            for (0..4) |h| {
                const z = out[(4 * r + h) * dim ..][0..dim];
                @memset(z, 0);
                for (z, yr) |*dst, yv| dst.* += yv * m[4 + h];
                for (0..4) |k| {
                    const xk = x[(4 * r + k) * dim ..][0..dim];
                    const mk = m[8 + 4 * k + h];
                    for (z, xk) |*dst, xv| dst.* += xv * mk;
                }
                if (round_bf16) for (z) |*dst| {
                    dst.* = bf16RoundF32(dst.*);
                };
            }
        }
    }

    /// 4-stream HC expand backward: accumulates into dx_accum, dy_accum, and dmix_accum.
    pub fn expandBwd(self: *Ops, x: []const f32, y: []const f32, mix: []const f32, dout: []const f32, dx_accum: []f32, dy_accum: []f32, dmix_accum: []f32, rows: usize, dim: usize) !void {
        if (dim == 0 or x.len != rows * 4 * dim or y.len != rows * dim or mix.len != rows * 24 or
            dout.len != x.len or dx_accum.len != x.len or dy_accum.len != y.len or dmix_accum.len != mix.len) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "expand_bwd", rows, .{ .n = dim, .rows = rows }, .{ read(x), read(y), read(mix), read(dout), update(dx_accum), update(dy_accum), update(dmix_accum) });
        }
        for (0..rows) |r| {
            const m = mix[r * 24 ..][0..24];
            const dm = dmix_accum[r * 24 ..][0..24];
            const yr = y[r * dim ..][0..dim];
            const dyr = dy_accum[r * dim ..][0..dim];
            for (0..4) |h| {
                const g = dout[(4 * r + h) * dim ..][0..dim];
                for (dyr, g) |*dst, gv| dst.* += gv * m[4 + h];
                dm[4 + h] += dot32(g, yr);
                for (0..4) |k| {
                    const xk = x[(4 * r + k) * dim ..][0..dim];
                    const dxk = dx_accum[(4 * r + k) * dim ..][0..dim];
                    const mk = m[8 + 4 * k + h];
                    for (dxk, g) |*dst, gv| dst.* += gv * mk;
                    dm[8 + 4 * k + h] += dot32(g, xk);
                }
            }
        }
    }

    /// 4-stream HC Sinkhorn mix forward.
    pub fn mixFwd(
        self: *Ops,
        x: []const f32,
        projected: []const f32,
        sc: []const f32,
        base: []const f32,
        y: []f32,
        pre: []f32,
        rows: usize,
        dim4: usize,
        hc_iters: usize,
        eps: f32,
        hc_eps: f32,
    ) !void {
        const steps = 2 * hc_iters;
        if (dim4 == 0 or steps == 0 or steps > 200 or sc.len != 3 or base.len != 24 or
            x.len != rows * dim4 or projected.len != rows * 24 or y.len != rows * 24 or pre.len != rows * 4) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "mix_fwd", rows, .{
                .n = dim4,
                .k = steps,
                .rows = rows,
                .value = eps,
                .lo = @bitCast(hc_eps),
            }, .{ read(x), read(projected), read(sc), read(base), write(y), write(pre) });
        }
        var hist: [200][16]f32 = undefined;
        var denom: [200][4]f32 = undefined;
        for (0..rows) |r| {
            const xr = x[r * dim4 ..][0..dim4];
            const inv = 1.0 / @sqrt(dot32(xr, xr) / @as(f32, @floatFromInt(dim4)) + eps);
            const yr = y[r * 24 ..][0..24];
            @memset(yr[0..4], 0);
            for (0..24) |i| {
                const a = projected[r * 24 + i] * inv * sc[@min(i / 4, 2)] + base[i];
                if (i < 4) {
                    pre[4 * r + i] = sigmoid32(a) + hc_eps;
                } else if (i < 8) {
                    yr[i] = 2.0 * sigmoid32(a);
                } else hist[0][i - 8] = a;
            }
            for (0..4) |j| softmax4(hist[0][4 * j ..][0..4]);
            for (&hist[0]) |*v| v.* += hc_eps;
            for (1..steps) |s| {
                denom[s] = @splat(hc_eps);
                for (hist[s - 1], 0..) |v, i| denom[s][if (s % 2 == 1) i % 4 else i / 4] += v;
                for (&hist[s], 0..) |*v, i| v.* = hist[s - 1][i] / denom[s][if (s % 2 == 1) i % 4 else i / 4];
            }
            @memcpy(yr[8..24], &hist[steps - 1]);
        }
    }

    /// 4-stream HC Sinkhorn mix backward (recomputes tiny Sinkhorn history per row on device).
    pub fn mixBwd(
        self: *Ops,
        x: []const f32,
        projected: []const f32,
        sc: []const f32,
        base: []const f32,
        y: []const f32,
        pre: []const f32,
        dy: []const f32,
        dpre: []const f32,
        dx_accum: []f32,
        dprojected: []f32,
        dsc_accum: []f32,
        dbase_accum: []f32,
        rows: usize,
        dim4: usize,
        hc_iters: usize,
        eps: f32,
        hc_eps: f32,
    ) !void {
        const steps = 2 * hc_iters;
        if (dim4 == 0 or steps == 0 or steps > 200 or sc.len != 3 or base.len != 24 or
            dsc_accum.len != 3 or dbase_accum.len != 24 or
            x.len != rows * dim4 or dx_accum.len != x.len or
            projected.len != rows * 24 or dprojected.len != projected.len or
            y.len != rows * 24 or dy.len != y.len or
            pre.len != rows * 4 or dpre.len != pre.len) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            var scope = try self.openBatch(ctx, true, 13);
            defer scope.deinit();
            const b_ctx = scope.get();
            const p = Params{ .n = dim4, .k = steps, .rows = rows, .value = eps, .lo = @bitCast(hc_eps) };
            const b = try b_ctx.prepare(.{
                read(x), // 0
                read(projected), // 1
                read(sc), // 2
                read(base), // 3
                read(y), // 4
                read(pre), // 5
                read(dy), // 6
                read(dpre), // 7
                update(dx_accum), // 8
                write(dprojected), // 9
                scratch(rows * 27), // 10: per-row partial [dbase(24), dsc(3)]
                update(dbase_accum), // 11
                update(dsc_accum), // 12
            });
            try b_ctx.encode("mix_bwd", rows, p, b[0..11]);
            try b_ctx.encode("mix_bwd_reduce", 1, p, &.{ b[10], b[11], b[12] });
            return scope.finish();
        }
        var hist: [200][16]f32 = undefined;
        var denom: [200][4]f32 = undefined;
        for (0..rows) |r| {
            const xr = x[r * dim4 ..][0..dim4];
            const dxr = dx_accum[r * dim4 ..][0..dim4];
            const inv = 1.0 / @sqrt(dot32(xr, xr) / @as(f32, @floatFromInt(dim4)) + eps);
            const yr = y[r * 24 ..][0..24];
            const dyr = dy[r * 24 ..][0..24];
            var raw: [24]f32 = undefined;
            for (&raw, 0..) |*v, i| {
                v.* = projected[r * 24 + i] * inv;
                const a = v.* * sc[@min(i / 4, 2)] + base[i];
                if (i >= 8) hist[0][i - 8] = a;
            }
            for (0..4) |j| softmax4(hist[0][4 * j ..][0..4]);
            for (&hist[0]) |*v| v.* += hc_eps;
            for (1..steps) |s| {
                denom[s] = @splat(hc_eps);
                for (hist[s - 1], 0..) |v, i| denom[s][if (s % 2 == 1) i % 4 else i / 4] += v;
                for (&hist[s], 0..) |*v, i| v.* = hist[s - 1][i] / denom[s][if (s % 2 == 1) i % 4 else i / 4];
            }
            var g: [24]f32 = dyr[0..24].*;
            for (0..4) |j| {
                const pv = pre[4 * r + j] - hc_eps;
                g[j] = dpre[4 * r + j] * pv * (1.0 - pv);
                g[4 + j] *= yr[4 + j] * (1.0 - yr[4 + j] / 2.0);
            }
            var s = steps - 1;
            while (s > 0) : (s -= 1) {
                var sums: [4]f32 = @splat(0);
                for (hist[s], 0..) |v, i| sums[if (s % 2 == 1) i % 4 else i / 4] += v * g[8 + i];
                for (g[8..], 0..) |*v, i| {
                    const j = if (s % 2 == 1) i % 4 else i / 4;
                    v.* = (v.* - sums[j]) / denom[s][j];
                }
            }
            for (&hist[0]) |*v| v.* -= hc_eps;
            for (0..4) |j| {
                const pv = hist[0][4 * j ..][0..4];
                const grad = g[8 + 4 * j ..][0..4];
                const sum = dot32(pv, grad);
                for (grad, pv) |*v, u| v.* = (v.* - sum) * u;
            }
            var dr: f32 = 0;
            for (g, raw, 0..) |v, u, i| {
                const j = @min(i / 4, 2);
                dbase_accum[i] += v;
                dsc_accum[j] += v * u;
                const ds = v * sc[j];
                dprojected[r * 24 + i] = ds * inv;
                dr += ds * u;
            }
            const coeff = -dr * inv * inv / @as(f32, @floatFromInt(dim4));
            for (dxr, xr) |*dst, xv| dst.* += xv * coeff;
        }
    }

    /// Sqrt-softplus + bias top-k routing forward (tie-breaks by lower expert index).
    pub fn routerFwd(
        self: *Ops,
        logits: []const f32,
        bias: []const f32,
        ids_out: []u32,
        scores_out: []f32,
        w_out: []f32,
        rows: usize,
        experts: usize,
        top_k: usize,
        route_scale: f32,
    ) !void {
        if (experts == 0 or top_k == 0 or top_k > experts or bias.len != experts or
            logits.len != rows * experts or ids_out.len != rows * top_k or
            scores_out.len != rows * top_k or w_out.len != rows * top_k) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            if (top_k <= 64) {
                return self.runGpu(ctx, "router_fwd", rows, .{
                    .n = experts,
                    .k = top_k,
                    .rows = rows,
                    .value = route_scale,
                }, .{ read(logits), read(bias), write(ids_out), write(scores_out), write(w_out) });
            }
        }
        const scores = try self.allocator.alloc(f32, experts);
        defer self.allocator.free(scores);
        const biased = try self.allocator.alloc(f32, experts);
        defer self.allocator.free(biased);
        const used = try self.allocator.alloc(bool, experts);
        defer self.allocator.free(used);
        for (0..rows) |i| {
            @memset(used, false);
            for (0..experts) |j| {
                const z = logits[i * experts + j];
                scores[j] = @sqrt(@max(z, 0.0) + std.math.log1p(@exp(-@abs(z))));
                biased[j] = scores[j] + bias[j];
            }
            var sum: f32 = 1e-20;
            for (0..top_k) |u| {
                var best_id: usize = 0;
                var best_val: f32 = -std.math.inf(f32);
                var found = false;
                for (0..experts) |j| {
                    if (used[j]) continue;
                    if (!found or biased[j] > best_val or (biased[j] == best_val and j < best_id)) {
                        best_id = j;
                        best_val = biased[j];
                        found = true;
                    }
                }
                used[best_id] = true;
                ids_out[i * top_k + u] = @intCast(best_id);
                scores_out[i * top_k + u] = scores[best_id];
                sum += scores[best_id];
            }
            for (0..top_k) |u| {
                w_out[i * top_k + u] = scores_out[i * top_k + u] / sum * route_scale;
            }
        }
    }

    /// Sqrt-softplus routing backward: writes dense `dz_out` (`[rows, experts]`).
    pub fn routerBwd(
        self: *Ops,
        logits: []const f32,
        ids: []const u32,
        scores: []const f32,
        w: []const f32,
        dw: []const f32,
        dz_out: []f32,
        rows: usize,
        experts: usize,
        top_k: usize,
        route_scale: f32,
    ) !void {
        if (experts == 0 or top_k == 0 or top_k > experts or
            logits.len != rows * experts or dz_out.len != rows * experts or
            ids.len != rows * top_k or scores.len != rows * top_k or
            w.len != rows * top_k or dw.len != rows * top_k) return error.ShapeMismatch;
        if (rows == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "router_bwd", rows, .{
                .n = experts,
                .k = top_k,
                .rows = rows,
                .value = route_scale,
            }, .{ read(logits), read(ids), read(scores), read(w), read(dw), write(dz_out) });
        }
        @memset(dz_out, 0);
        for (0..rows) |i| {
            var sum: f32 = 1e-20;
            for (scores[i * top_k ..][0..top_k]) |s| sum += s;
            const center = dot32(w[i * top_k ..][0..top_k], dw[i * top_k ..][0..top_k]);
            for (0..top_k) |u| {
                const s = scores[i * top_k + u];
                if (s == 0) continue;
                const j = i * experts + ids[i * top_k + u];
                dz_out[j] = (route_scale * dw[i * top_k + u] - center) / sum * sigmoid32(logits[j]) / (2.0 * s);
            }
        }
    }

    /// Signed-sqrt Engram gate forward (`x: [4*n_tokens, dim]`, `kv: [5*n_tokens, dim]`, `qk: [4, dim]`).
    pub fn gateFwd(
        self: *Ops,
        x: []const f32,
        kv: []const f32,
        qk: []const f32,
        y: []f32,
        n_tokens: usize,
        dim: usize,
        eps: f32,
        round_bf16: bool,
    ) !void {
        if (dim == 0 or x.len != n_tokens * 4 * dim or kv.len != n_tokens * 5 * dim or
            qk.len != 4 * dim or y.len != x.len) return error.ShapeMismatch;
        if (n_tokens == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "gate_fwd", n_tokens * 4, .{
                .n = dim,
                .rows = n_tokens * 4,
                .value = eps,
                .flag = @intFromBool(round_bf16),
            }, .{ read(x), read(kv), read(qk), write(y) });
        }
        const df: f32 = @floatFromInt(dim);
        for (0..n_tokens * 4) |i| {
            const xr = x[i * dim ..][0..dim];
            const yr = y[i * dim ..][0..dim];
            const kr = kv[(i / 4 * 5 + i % 4) * dim ..][0..dim];
            const vr = kv[(i / 4 * 5 + 4) * dim ..][0..dim];
            const wr = qk[(i % 4) * dim ..][0..dim];
            const a = 1.0 / @sqrt(dot32(xr, xr) / df + eps);
            const b = 1.0 / @sqrt(dot32(kr, kr) / df + eps);
            const s = a * b / @sqrt(df);
            var z: f32 = 0;
            for (xr, kr, wr) |u, h, f| z += u * h * f;
            z *= s;
            const mag = @sqrt(@max(@abs(z), 1e-6));
            const g = sigmoid32(if (z < 0) -mag else mag);
            for (yr, xr, vr) |*dst, xv, vv| {
                const out_v = xv + vv * g;
                dst.* = if (round_bf16) bf16RoundF32(out_v) else out_v;
            }
        }
    }

    /// Signed-sqrt Engram gate backward (accumulates into `dx_accum` and `dkv_accum`).
    pub fn gateBwd(
        self: *Ops,
        x: []const f32,
        kv: []const f32,
        qk: []const f32,
        dy: []const f32,
        dx_accum: []f32,
        dkv_accum: []f32,
        n_tokens: usize,
        dim: usize,
        eps: f32,
    ) !void {
        if (dim == 0 or x.len != n_tokens * 4 * dim or kv.len != n_tokens * 5 * dim or
            qk.len != 4 * dim or dy.len != x.len or dx_accum.len != x.len or dkv_accum.len != kv.len) return error.ShapeMismatch;
        if (n_tokens == 0) return;
        if (self.ctx) |ctx| {
            return self.runGpu(ctx, "gate_bwd", n_tokens, .{
                .n = dim,
                .rows = n_tokens,
                .value = eps,
            }, .{ read(x), read(kv), read(qk), read(dy), update(dx_accum), update(dkv_accum) });
        }
        const df: f32 = @floatFromInt(dim);
        for (0..n_tokens * 4) |i| {
            const xr = x[i * dim ..][0..dim];
            const dxr = dx_accum[i * dim ..][0..dim];
            const dyr = dy[i * dim ..][0..dim];
            const k_off = (i / 4 * 5 + i % 4) * dim;
            const v_off = (i / 4 * 5 + 4) * dim;
            const kr = kv[k_off..][0..dim];
            const dkr = dkv_accum[k_off..][0..dim];
            const vr = kv[v_off..][0..dim];
            const dvr = dkv_accum[v_off..][0..dim];
            const wr = qk[(i % 4) * dim ..][0..dim];
            const a = 1.0 / @sqrt(dot32(xr, xr) / df + eps);
            const b = 1.0 / @sqrt(dot32(kr, kr) / df + eps);
            const s = a * b / @sqrt(df);
            var z: f32 = 0;
            for (xr, kr, wr) |u, h, f| z += u * h * f;
            z *= s;
            const mag = @sqrt(@max(@abs(z), 1e-6));
            const g = sigmoid32(if (z < 0) -mag else mag);
            for (dxr, dvr, dyr) |*dxv, *dvv, gv| {
                dxv.* += gv;
                dvv.* += gv * g;
            }
            if (@abs(z) <= 1e-6) continue;
            const dz = dot32(dyr, vr) * g * (1.0 - g) * 0.5 / mag;
            for (0..dim) |j| {
                dxr[j] += dz * (s * wr[j] * kr[j] - z * a * a * xr[j] / df);
                dkr[j] += dz * (s * wr[j] * xr[j] - z * b * b * kr[j] / df);
            }
        }
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16RoundF32(v: f32) f32 {
    return @bitCast(@as(u32, f32ToBf16(v)) << 16);
}

fn sigmoid32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn softmax4(x: []f32) void {
    const mx = std.mem.max(f32, x);
    var sum: f32 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - mx);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (x) |*v| v.* *= inv;
}

fn mqaGpu(ops: *Ops, ctx: *metal_ctx.Ctx, a: Mqa, params: Params, y: anytype, lse: anytype, back: anytype) !void {
    const rows = lse.len / params.groups;
    if (rows == 0) return;
    if (ops.stream != null) try ops.flush();
    // Keep DSv4.1 sparse MQA on the FP32 Metal kernels (`mqa_attn_fwd` /
    // `mqa_attn_bwd_dq` / `mqa_attn_bwd_dkv`) by default: the NAX MQA path
    // narrows Q/K, softmax weights, and score gradients to FP16, which loses
    // precision on near-tied scores and overflows finite FP32 values > 65504.
    var start: usize = 0;
    while (start < rows) : (start += Q_CHUNK) {
        const end = @min(rows, start + Q_CHUNK);
        var p = params;
        p.rows += start;
        const lo = start * p.groups;
        const hi = end * p.groups;
        const first = lo * p.n;
        const last = hi * p.n;
        const groups = (end - start) * ((p.groups + 7) / 8);
        const common = .{ read(a.q[first..last]), read(a.kv), read(a.ckv), read(a.sel[start * p.k .. end * p.k]), read(a.sink) };
        if (comptime @TypeOf(back) == @TypeOf(null)) {
            try ops.runGpu(ctx, "mqa_attn_fwd", groups, p, common ++ .{ write(y[first..last]), write(lse[lo..hi]) });
        } else {
            const g = back.g;
            var b_ctx = ops.batch(ctx);
            defer b_ctx.deinit();
            const buffers = try b_ctx.prepare(common ++ .{
                read(y[first..last]), read(lse[lo..hi]),         read(back.dy[first..last]),
                scratch(hi - lo),     update(g.dq[first..last]), update(g.dsink),
                update(g.dkv),        update(g.dckv),
            });
            try b_ctx.encode("mqa_attn_bwd_dq", groups, p, &buffers);
            try b_ctx.encode("mqa_attn_bwd_dkv", end - start, p, &buffers);
            try b_ctx.finish();
        }
    }
}

fn validateRows(full: []const f32, sel: []const i32, selected: []const f32, dim: usize) !void {
    if (dim == 0 or full.len % dim != 0 or selected.len != dim * sel.len or sel.len > std.math.maxInt(u32)) return error.ShapeMismatch;
    for (sel) |id| if (id >= 0 and @as(usize, @intCast(id)) >= full.len / dim) return error.ShapeMismatch;
}

fn ceilPow2(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    return @bitCast((bits + 0x7fffff) & 0x7f800000);
}

fn e4(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    const a = @min(@abs(x), 448);
    const exp = @as(u32, @bitCast(a)) & 0x7f800000;
    const step = @as(f32, @bitCast(@max(exp, 121 << 23))) * 0.125;
    const v = a / step;
    const lo = @floor(v);
    const tie = v - lo == 0.5 and @as(u32, @intFromFloat(lo)) % 2 == 1;
    const q = if (v - lo > 0.5 or tie) lo + 1 else lo;
    return std.math.copysign(q * step, x);
}

fn e2(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    const a = @abs(x);
    const q: f32 = if (a <= 0.25) 0 else if (a < 0.75) 0.5 else if (a <= 1.25) 1 else if (a < 1.75) 1.5 else if (a <= 2.5) 2 else if (a < 3.5) 3 else if (a <= 5) 4 else 6;
    return if (x < 0) -q else q;
}

fn rescaleHost(x: []f32, target: f32) f32 {
    var mx: f32 = 0;
    for (x) |v| {
        if (!std.math.isFinite(v)) return 1;
        mx = @max(mx, @abs(v));
    }
    if (mx == 0 or !std.math.isFinite(mx)) return 1;
    const e = std.math.clamp(@floor(@log2(target / mx)), -126, 127);
    const factor: f32 = @bitCast(@as(u32, @intFromFloat(e + 127)) << 23);
    for (x) |*v| v.* *= factor;
    return factor;
}

fn gpuRescale(ops: *Ops, ctx: *metal_ctx.Ctx, x: []f32, target: f32, factor: []f32) !void {
    if (ops.stream != null) try ops.flush();
    var b_ctx = ops.batch(ctx);
    defer b_ctx.deinit();
    const count = blocks(x.len);
    const b = try b_ctx.prepare(.{ update(x), scratch(count), write(factor) });
    try b_ctx.encode("peak", count, .{ .n = x.len }, b[0..2]);
    try b_ctx.encode("factor", 1, .{ .n = count, .value = target }, b[1..3]);
    try b_ctx.encode("scale", count, .{ .n = x.len }, &.{ b[0], b[2] });
    try b_ctx.finish();
}

fn blocks(n: usize) usize {
    return (n + 127) / 128;
}
fn tiles16(n: usize) usize {
    return (n + 15) / 16;
}
fn tiles32(n: usize) usize {
    return (n + 31) / 32;
}
fn tiles64(n: usize) usize {
    return (n + 63) / 64;
}

const DecodePlan = struct {
    count: usize,
    rate: fmt.Rate,
    dec: fmt.Decode,
    p: Params,
};

fn decodeParams(codes_len: usize, b: Bank, pair: bool, expert_ids: ?[]const u32) !DecodePlan {
    const count = b.experts * b.it * b.ot;
    if (b.order == .pair_major and b.ot % 2 != 0) return error.ShapeMismatch;
    if (expert_ids) |ids| {
        if (ids.len != b.experts) return error.ShapeMismatch;
        const per_expert = b.it * b.ot * b.n;
        if (per_expert == 0 or codes_len % per_expert != 0) return error.ShapeMismatch;
        const total_experts = codes_len / per_expert;
        for (ids) |id| if (id >= total_experts) return error.ShapeMismatch;
    } else if (codes_len != count * b.n) return error.ShapeMismatch;
    const rate = fmt.kFromPackedDim(b.n) orelse return error.InvalidRate;
    const win = b.window.effectiveForRate(rate);
    const dec = fmt.Decode{
        .codebook = if (pair) .pair1 else .spec1,
        .window = win,
        .table = if (pair) null else b.table orelse if (win == .w16) exl3.codebook_tables.indexOf("spec1-w16") else exl3.codebook_tables.indexOf("spec1-w15"),
    };
    const flag: u32 = @as(u32, @intFromBool(b.order == .pair_major)) | (@as(u32, @intFromBool(expert_ids != null)) << 1);
    var p = Params{ .n = b.n, .k = b.it, .groups = b.ot, .flag = flag, .mask = win.mask() };
    if (pair) {
        if (win != .w16 and win != .w18) return error.InvalidWindow;
        if (win == .w18 and b.n < 44) return error.InvalidRate;
        const row = fmt.pair1Pair(rate) orelse return error.InvalidRate;
        p.mult = row.mult;
        p.rot = row.rot;
        p.lo = row.mask0;
        p.hi = row.mask1;
        p.value = @floatFromInt(row.scale);
    } else {
        if (win == .w18 or b.window == .w16_18) return error.InvalidWindow;
        const row = dec.hashMask(rate) orelse return error.InvalidRate;
        p.mult = row.mult;
        p.lo = row.mask;
        p.value = @floatFromInt(row.scale);
    }
    return .{ .count = count, .rate = rate, .dec = dec, .p = p };
}

fn canUseNaxStq(ctx: *metal_ctx.Ctx, codes: Codes) bool {
    if (!tune_nax.available(ctx)) return false;
    if (codes.bank.n % 2 != 0) return false;
    if (codes.bound) |b| if (b.offset % 4 != 0) return false;
    return true;
}

fn naxStqSpec(codes: Codes) !tune_nax.StqDecodeSpec {
    var full = codes;
    if (codes.expert_ids != null) {
        const per_expert = codes.bank.it * codes.bank.ot * codes.bank.n;
        if (per_expert == 0 or codes.words.len % per_expert != 0) return error.ShapeMismatch;
        full.bank.experts = codes.words.len / per_expert;
    }
    return tune_nax.stqDecodeSpec(full);
}

fn encodeLinearMmF16(batch: *Batch, x_buf: Bound, a_buf: Bound, y_buf: Bound, m: usize, g: usize, k: usize, n: usize, nt: bool) !void {
    if (tune_nax.available(batch.ctx)) {
        return tune_nax.encodeLinearF16(batch.ctx, batch.beginPass(), x_buf, a_buf, y_buf, m, g, k, n, nt);
    }
    const p = Params{ .rows = m, .n = n, .k = k, .groups = g, .flag = @intFromBool(nt) };
    const bufs = [_]Bound{ x_buf, a_buf, y_buf };
    if (m <= 16) {
        const count = g * tiles16(m) * tiles64(n);
        if (nt) try batch.encode("linear_mm_f16_16_nt", count, p, &bufs) else try batch.encode("linear_mm_f16_16", count, p, &bufs);
    } else {
        const count = g * tiles64(m) * tiles64(n);
        if (nt) try batch.encode("linear_mm_f16_nt", count, p, &bufs) else try batch.encode("linear_mm_f16", count, p, &bufs);
    }
}

fn encodeRaggedMm(batch: *Batch, x_buf: Bound, a_buf: Bound, starts_buf: Bound, y_buf: Bound, e: usize, height: usize, k: usize, n: usize, nt: bool) !void {
    if (height == 0) return;
    const p = Params{ .rows = height, .n = n, .k = k, .flag = @intFromBool(nt) };
    const bufs = [_]Bound{ x_buf, a_buf, starts_buf, y_buf };
    if (height <= 16) {
        const count = e * tiles16(height) * tiles64(n);
        if (nt) try batch.encode("ragged_mm_16_nt", count, p, &bufs) else try batch.encode("ragged_mm_16", count, p, &bufs);
    } else if (height <= 32) {
        const count = e * tiles32(height) * tiles64(n);
        if (nt) try batch.encode("ragged_mm_32_nt", count, p, &bufs) else try batch.encode("ragged_mm_32", count, p, &bufs);
    } else {
        const count = e * tiles64(height) * tiles64(n);
        if (nt) try batch.encode("ragged_mm_nt", count, p, &bufs) else try batch.encode("ragged_mm", count, p, &bufs);
    }
}

const Params = extern struct {
    n: u64 = 0,
    k: u64 = 0,
    rows: u64 = 0,
    groups: u64 = 0,
    length: u64 = 0,
    flag: u32 = 0,
    value: f32 = 0,
    mask: u32 = 0,
    mult: u32 = 0,
    rot: u32 = 0,
    lo: u32 = 0,
    hi: u32 = 0,
};
const Arg = struct { size: usize = 0, src: ?[]const u8 = null, dst: ?[]u8 = null, bound: ?Bound = null };
fn read(x: anytype) Arg {
    const bytes = std.mem.sliceAsBytes(x);
    return .{ .size = bytes.len, .src = bytes };
}
fn boundRead(b: Bound) Arg {
    return .{ .bound = b };
}
fn readOrBound(x: anytype, b: ?Bound) Arg {
    if (b) |ref| {
        if (ref.offset % 16 == 0) return boundRead(ref);
    }
    return read(x);
}
fn writeOrBound(x: anytype, b: ?Bound) Arg {
    if (b) |ref| {
        if (ref.offset % 16 == 0) return boundRead(ref);
    }
    return write(x);
}

fn bf16PackHostMt(src: []const f32, dst: []u16, pool: *Pool) void {
    const V8u = @Vector(8, u32);
    const Job = struct {
        src: []const f32,
        dst: []u16,
        workers: usize,
        fn run(j: *@This(), w: usize) void {
            const n = j.src.len;
            const chunk = (n + j.workers - 1) / j.workers;
            const lo = @min(w * chunk, n);
            const hi = @min(lo + chunk, n);
            var i = lo;
            while (i + 8 <= hi) : (i += 8) {
                const vf: @Vector(8, f32) = j.src[i..][0..8].*;
                const bits: V8u = @bitCast(vf);
                const abs_bits = bits & @as(V8u, @splat(0x7FFF_FFFF));
                const is_nan = abs_bits > @as(V8u, @splat(0x7F80_0000));
                const nan_res = (bits >> @splat(16)) | @as(V8u, @splat(0x0040));
                const rounded = (bits +% @as(V8u, @splat(0x7FFF)) +% ((bits >> @splat(16)) & @as(V8u, @splat(1)))) >> @splat(16);
                const out_u32 = @select(u32, is_nan, nan_res, rounded);
                const out_u16: @Vector(8, u16) = @truncate(out_u32);
                j.dst[i..][0..8].* = out_u16;
            }
            while (i < hi) : (i += 1) j.dst[i] = f32ToBf16(j.src[i]);
        }
    };
    const workers = pool.threads.len + 1;
    var job = Job{ .src = src, .dst = dst, .workers = workers };
    if (workers > 1) pool.run(workers, &job, Job.run) else job.run(0);
}

fn bf16UnpackHostMt(src: []const u16, dst: []f32, pool: *Pool) void {
    const V8u = @Vector(8, u32);
    const Job = struct {
        src: []const u16,
        dst: []f32,
        workers: usize,
        fn run(j: *@This(), w: usize) void {
            const n = j.src.len;
            const chunk = (n + j.workers - 1) / j.workers;
            const lo = @min(w * chunk, n);
            const hi = @min(lo + chunk, n);
            var i = lo;
            while (i + 8 <= hi) : (i += 8) {
                const in_u16: @Vector(8, u16) = j.src[i..][0..8].*;
                const shifted: V8u = @as(V8u, in_u16) << @splat(16);
                j.dst[i..][0..8].* = @bitCast(shifted);
            }
            while (i < hi) : (i += 1) j.dst[i] = @bitCast(@as(u32, j.src[i]) << 16);
        }
    };
    const workers = pool.threads.len + 1;
    var job = Job{ .src = src, .dst = dst, .workers = workers };
    if (workers > 1) pool.run(workers, &job, Job.run) else job.run(0);
}
fn write(x: anytype) Arg {
    const bytes = std.mem.sliceAsBytes(x);
    return .{ .size = bytes.len, .dst = bytes };
}
fn update(x: anytype) Arg {
    var a = write(x);
    a.src = a.dst;
    return a;
}
fn scratch(count: usize) Arg {
    return .{ .size = count * @sizeOf(f32) };
}

const entries = [_][:0]const u8{
    "kl",
    "swiglu",
    "swiglu_grad",
    "swiglu_weighted",
    "swiglu_weighted_bwd",
    "scale_had",
    "had_scale",
    "scale_grad",
    "ragged_scale_had_f16",
    "ragged_had_scale",
    "ragged_scale_grad",
    "linear_mm",
    "linear_mm_nt",
    "linear_mm_f16",
    "linear_mm_f16_nt",
    "linear_mm_f16_16",
    "linear_mm_f16_16_nt",
    "dense_bf16",
    "dense_bf16_nt",
    "scale_had_f16",
    "ragged_mm",
    "ragged_mm_nt",
    "ragged_mm_32",
    "ragged_mm_32_nt",
    "ragged_mm_16",
    "ragged_mm_16_nt",
    "decode_inner",
    "fold",
    "fold_grad",
    "fold_sum",
    "qat",
    "rope",
    "rope_copy",
    "rope_bwd_add",
    "gather",
    "scatter",
    "scatter_active",
    "peak",
    "factor",
    "scale",
    "embed_lookup",
    "engram_dequant_fp8",
    "fold_expert_scales_f16",
    "grad_expert_scales_f16",
    "bf16_pack",
    "bf16_unpack",
    "scale_f32",
    "adamw_check",
    "adamw_apply",
    "collapse_fwd",
    "collapse_bwd",
    "expand_fwd",
    "expand_bwd",
    "mix_fwd",
    "mix_bwd",
    "mix_bwd_reduce",
    "router_fwd",
    "router_bwd",
    "gate_fwd",
    "gate_bwd",
    "mqa_attn_fwd",
    "mqa_attn_bwd_dq",
    "mqa_attn_bwd_dkv",
    "dsa_index_scores",
};

/// Stage slices once per command buffer (or bind zero-copy caller-owned / UnifiedArena buffers).
/// The context owns the pipeline cache and quarantines pooled buffers on a stalled queue.
const Batch = struct {
    ctx: *metal_ctx.Ctx,
    ops: ?*const Ops = null,
    slots: [96]struct { entry: metal_ctx.PoolEntry, dst: ?[]u8 } = undefined,
    used: usize = 0,
    pooled_bytes: usize = 0,
    has_host_dst: bool = false,
    pass: ?metal.Pass = null,

    fn tryZeroCopy(self: *const Batch, arg: Arg) ?Bound {
        const ops = self.ops orelse return null;
        if (arg.dst) |dst| {
            if (arg.src) |src| if (src.ptr != dst.ptr or src.len != dst.len) return null;
            return ops.lookupBound(dst.ptr, dst.len);
        }
        if (arg.src) |src| return ops.lookupBound(src.ptr, src.len);
        return null;
    }

    fn prepare(self: *Batch, args: anytype) ![args.len]Bound {
        var buffers: [args.len]Bound = undefined;
        inline for (args, 0..) |arg, i| {
            if (arg.bound) |ref| {
                buffers[i] = ref;
            } else if (self.tryZeroCopy(arg)) |ref| {
                buffers[i] = ref;
            } else {
                std.debug.assert(self.used < self.slots.len);
                const entry = try self.ctx.acquirePooled(arg.size);
                self.slots[self.used] = .{ .entry = entry, .dst = arg.dst };
                self.used += 1;
                self.pooled_bytes += entry.cap;
                if (arg.dst != null) self.has_host_dst = true;
                buffers[i] = .{ .buffer = entry.buf, .offset = 0 };
                if (arg.src) |src| @memcpy(entry.buf.bytes()[0..src.len], src);
            }
        }
        return buffers;
    }

    fn beginPass(self: *Batch) metal.Pass {
        return self.beginPassOpt(true);
    }

    fn beginPassOpt(self: *Batch, barrier: bool) metal.Pass {
        if (self.pass) |pass| {
            if (barrier) pass.memoryBarrier();
            return pass;
        }
        const pass = self.ctx.begin();
        self.pass = pass;
        return pass;
    }

    fn encode(self: *Batch, comptime name: [:0]const u8, count: usize, p: Params, b: []const Bound) !void {
        return self.encodeOpt(name, count, p, b, true);
    }

    fn encodeOpt(self: *Batch, comptime name: [:0]const u8, count: usize, p: Params, b: []const Bound, barrier: bool) !void {
        if (count == 0) return;
        const is_had = comptime (std.mem.eql(u8, name, "scale_had") or
            std.mem.eql(u8, name, "scale_had_f16") or
            std.mem.eql(u8, name, "had_scale") or
            std.mem.eql(u8, name, "ragged_scale_had_f16") or
            std.mem.eql(u8, name, "ragged_had_scale"));
        const is_vec4_1d = comptime (std.mem.eql(u8, name, "scale_f32") or
            std.mem.eql(u8, name, "bf16_pack") or
            std.mem.eql(u8, name, "bf16_unpack") or
            std.mem.eql(u8, name, "swiglu") or
            std.mem.eql(u8, name, "swiglu_grad") or
            std.mem.eql(u8, name, "swiglu_weighted"));
        const is_vec4_2d = comptime (std.mem.eql(u8, name, "gather") or
            std.mem.eql(u8, name, "scatter_active") or
            std.mem.eql(u8, name, "collapse_fwd") or
            std.mem.eql(u8, name, "expand_fwd"));
        const is_vec4_rope = comptime (std.mem.eql(u8, name, "rope_copy") or
            std.mem.eql(u8, name, "rope_bwd_add"));
        const is_split_r = comptime std.mem.eql(u8, name, "scale_grad");
        const is_rag_sg = comptime std.mem.eql(u8, name, "ragged_scale_grad");
        var p_eff = p;
        var dispatch_count = count;
        if (is_had) {
            p_eff.length = count;
            dispatch_count = (count + 3) / 4;
        } else if (is_vec4_1d) {
            dispatch_count = (p.n + 511) / 512;
        } else if (is_vec4_2d) {
            if (p.n % 4 == 0) {
                p_eff.mask = 1;
                dispatch_count = (p.rows * (p.n / 4) + 127) / 128;
            }
        } else if (is_vec4_rope) {
            if (p.n % 4 == 0 and p.k % 2 == 0) {
                p_eff.mask = 1;
                dispatch_count = (p.rows * (p.n / 4) + 127) / 128;
            }
        } else if (is_split_r) {
            if (p.rows >= 256 and p.n <= 16384) {
                const splits: usize = 8;
                p_eff.groups = splits;
                p_eff.length = count;
                dispatch_count = count * splits;
            }
        } else if (is_rag_sg) {
            if (p.n % 4 == 0) {
                p_eff.mask = 1;
                dispatch_count = p.groups * (((p.n / 4) + 127) / 128);
            }
        }
        if (dispatch_count == 0) return;
        if (dispatch_count > std.math.maxInt(u32)) return error.ShapeMismatch;
        const key = "tune:" ++ name;
        const pipe = self.ctx.getCached(key) orelse blk: {
            try self.ctx.compileEntries("tune", shader, &entries, true);
            break :blk self.ctx.getCached(key).?;
        };
        const pass = self.beginPassOpt(barrier);
        pass.pipeline(pipe);
        for (b, 0..) |buf, i| pass.buffer(buf.buffer, buf.offset, if (i < 8) i else i + 1); // Params occupies slot 8.
        pass.constant(p_eff, 8);
        pass.dispatchGroups(.{ .x = dispatch_count }, .{ .x = 128 });
    }

    fn ensureCommon(self: *Batch) !void {
        if (self.ctx.getCached(metal_common.common_prefix ++ ":zero") != null) return;
        try self.ctx.compileEntriesVersion(metal_common.common_prefix, metal_common.common_msl_source, &metal_common.common_entries, true, false);
    }

    fn encodeCommon1D(self: *Batch, comptime name: [:0]const u8, threads: usize, params: anytype, b: []const Bound, barrier: bool) !void {
        if (threads == 0) return;
        if (threads > std.math.maxInt(u32)) return error.ShapeMismatch;
        try self.ensureCommon();
        const pipe = self.ctx.getCached(metal_common.common_prefix ++ ":" ++ name) orelse return error.MetalCompile;
        const pass = self.beginPassOpt(barrier);
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (b, 1..) |buf, i| pass.buffer(buf.buffer, buf.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
    }

    fn encodeCommonSimdRows(self: *Batch, comptime name: [:0]const u8, num_rows: usize, params: anytype, b: []const Bound, barrier: bool) !void {
        if (num_rows == 0) return;
        const threads = std.math.mul(usize, num_rows, 32) catch return error.ShapeMismatch;
        if (threads > std.math.maxInt(u32)) return error.ShapeMismatch;
        try self.ensureCommon();
        const pipe = self.ctx.getCached(metal_common.common_prefix ++ ":" ++ name) orelse return error.MetalCompile;
        const pass = self.beginPassOpt(barrier);
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (b, 1..) |buf, i| pass.buffer(buf.buffer, buf.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads - (pipe.max_threads % 32)));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
    }

    fn finish(self: *Batch) !void {
        if (self.pass) |pass| {
            self.pass = null;
            try pass.commit().wait();
            for (self.slots[0..self.used]) |s| if (s.dst) |dst| {
                @memcpy(dst, s.entry.buf.bytes()[0..dst.len]);
            };
        }
    }

    fn deinit(self: *Batch) void {
        if (self.pass) |pass| pass.commit().wait() catch {};
        for (self.slots[0..self.used]) |s| self.ctx.releasePooled(s.entry);
    }
};

const shader: [:0]const u8 = metal_common.common_msl_prelude ++
    \\#include <metal_simdgroup_matrix>
    \\
    \\struct Params {
    \\    ulong n, k, rows, groups, length;
    \\    uint flag;
    \\    float value;
    \\    uint mask, mult, rot, lo, hi;
    \\};
    \\#define GRID constant Params& p [[buffer(8)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
    \\#define INDEX (ulong(group)*128 + lane)
    \\#define IN(i,name) device const float* name [[buffer(i)]]
    \\#define OUT(i,name) device float* name [[buffer(i)]]
    \\
    \\template<bool Max = false>
    \\inline float reduce(float x, threadgroup float* tmp, uint tid) {
    \\    x = Max ? simd_max(x) : simd_sum(x);
    \\    if ((tid&31)==0) tmp[tid>>5]=x;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float v = Max ? max(max(tmp[0],tmp[1]),max(tmp[2],tmp[3])) : (tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    return v;
    \\}
    \\
    \\kernel void kl(OUT(0,s), IN(1,t), device const uint* ids [[buffer(2)]], OUT(3,loss), GRID) {
    \\    threadgroup float tmp[4];
    \\    s += ulong(group)*p.n;
    \\    t += ulong(group)*p.k;
    \\    if (p.flag) ids += ulong(group)*p.k;
    \\    float a=-INFINITY,b=-INFINITY;
    \\    for(ulong j=lane;j<p.n;j+=128) a=max(a,s[j]);
    \\    for(ulong j=lane;j<p.k;j+=128) b=max(b,t[j]);
    \\    a=reduce<true>(a,tmp,lane);
    \\    b=reduce<true>(b,tmp,lane);
    \\    float u=0,v=0;
    \\    for(ulong j=lane;j<p.n;j+=128) u+=exp(s[j]-a);
    \\    for(ulong j=lane;j<p.k;j+=128) v+=exp(t[j]-b);
    \\    u=log(reduce(u,tmp,lane));
    \\    v=log(reduce(v,tmp,lane));
    \\    float sum=0;
    \\    for(ulong j=lane;j<p.k;j+=128) {
    \\        ulong col=p.flag ? ids[j] : j;
    \\        float ls=(s[col]-a)-u, lt=(t[j]-b)-v;
    \\        float pt=exp(lt);
    \\        sum+=pt*(lt-ls);
    \\        if(!p.flag) s[col]=(exp(ls)-pt)*p.value;
    \\    }
    \\    if(p.flag) {
    \\        threadgroup_barrier(mem_flags::mem_device);
    \\        for(ulong j=lane;j<p.n;j+=128) s[j]=exp((s[j]-a)-u)*p.value;
    \\        threadgroup_barrier(mem_flags::mem_device);
    \\        for(ulong j=lane;j<p.k;j+=128) s[ids[j]]-=exp((t[j]-b)-v)*p.value;
    \\    }
    \\    sum=reduce(sum,tmp,lane);
    \\    if(lane==0) loss[group]=sum;
    \\}
    \\
    \\inline float limit_of(float l) { return l>0 && isfinite(l) ? l : INFINITY; }
    \\inline float4 bf16_round4(float4 v) {
    \\    return float4(bf16_to_f32(f32_to_bf16(v.x)), bf16_to_f32(f32_to_bf16(v.y)),
    \\                  bf16_to_f32(f32_to_bf16(v.z)), bf16_to_f32(f32_to_bf16(v.w)));
    \\}
    \\inline float swiglu_elem(float g, float u, float l) {
    \\    float a=g>l ? l : g;
    \\    return a/(1.0f+exp(-a))*(u>l ? l : (u<-l ? -l : u));
    \\}
    \\kernel void swiglu(IN(0,g), IN(1,u), OUT(2,y), GRID) {
    \\    ulong i=INDEX*4ul;
    \\    float l=limit_of(p.value);
    \\    if(i+4ul<=p.n) {
    \\        float4 g4=*(device const float4*)(g+i);
    \\        float4 u4=*(device const float4*)(u+i);
    \\        float4 v4=float4(swiglu_elem(g4.x,u4.x,l), swiglu_elem(g4.y,u4.y,l),
    \\                         swiglu_elem(g4.z,u4.z,l), swiglu_elem(g4.w,u4.w,l));
    \\        *(device float4*)(y+i)=(p.flag & 1u) ? bf16_round4(v4) : v4;
    \\    } else {
    \\        for(ulong k=i;k<p.n;++k) {
    \\            float v=swiglu_elem(g[k],u[k],l);
    \\            y[k]=(p.flag & 1u) ? bf16_to_f32(f32_to_bf16(v)) : v;
    \\        }
    \\    }
    \\}
    \\inline float2 swiglu_grad_elem(float gv, float uv, float dv, float l) {
    \\    if(isnan(gv) || isnan(uv)) return float2(NAN, NAN);
    \\    float a=gv>l ? l : gv, sig=1.0f/(1.0f+exp(-a));
    \\    return float2(gv>l ? 0.0f : dv*(uv>l ? l : (uv<-l ? -l : uv))*sig*(1.0f+a*(1.0f-sig)),
    \\                  abs(uv)>l ? 0.0f : dv*a*sig);
    \\}
    \\kernel void swiglu_grad(IN(0,g), IN(1,u), IN(2,dy), OUT(3,dg), OUT(4,du), GRID) {
    \\    ulong i=INDEX*4ul;
    \\    float l=limit_of(p.value);
    \\    if(i+4ul<=p.n) {
    \\        float4 g4=*(device const float4*)(g+i);
    \\        float4 u4=*(device const float4*)(u+i);
    \\        float4 d4=*(device const float4*)(dy+i);
    \\        float2 r0=swiglu_grad_elem(g4.x,u4.x,d4.x,l);
    \\        float2 r1=swiglu_grad_elem(g4.y,u4.y,d4.y,l);
    \\        float2 r2=swiglu_grad_elem(g4.z,u4.z,d4.z,l);
    \\        float2 r3=swiglu_grad_elem(g4.w,u4.w,d4.w,l);
    \\        *(device float4*)(dg+i)=float4(r0.x,r1.x,r2.x,r3.x);
    \\        *(device float4*)(du+i)=float4(r0.y,r1.y,r2.y,r3.y);
    \\    } else {
    \\        for(ulong k=i;k<p.n;++k) {
    \\            float2 r=swiglu_grad_elem(g[k],u[k],dy[k],l);
    \\            dg[k]=r.x; du[k]=r.y;
    \\        }
    \\    }
    \\}
    \\kernel void swiglu_weighted(IN(0,g), IN(1,u), IN(2,rw), OUT(3,y), GRID) {
    \\    ulong i=INDEX*4ul;
    \\    float l=limit_of(p.value);
    \\    if(i+4ul<=p.n && (p.k & 3ul)==0ul) {
    \\        float w=rw[i/p.k];
    \\        float4 g4=*(device const float4*)(g+i);
    \\        float4 u4=*(device const float4*)(u+i);
    \\        float4 v4=float4(swiglu_elem(g4.x,u4.x,l), swiglu_elem(g4.y,u4.y,l),
    \\                         swiglu_elem(g4.z,u4.z,l), swiglu_elem(g4.w,u4.w,l))*w;
    \\        *(device float4*)(y+i)=v4;
    \\    } else {
    \\        for(ulong k=i;k<p.n && k<i+4ul;++k) {
    \\            y[k]=swiglu_elem(g[k],u[k],l)*rw[k/p.k];
    \\        }
    \\    }
    \\}
    \\kernel void swiglu_weighted_bwd(IN(0,g), IN(1,u), IN(2,rw), IN(3,dy), OUT(4,dg), OUT(5,du), OUT(6,drw), GRID) {
    \\    threadgroup float tmp[4];
    \\    ulong off=ulong(group)*p.n;
    \\    float l=limit_of(p.value);
    \\    float w=rw[group];
    \\    float dw=0.0f;
    \\    for(ulong j=lane;j<p.n;j+=128) {
    \\        ulong i=off+j;
    \\        float gv=g[i], uv=u[i], dv=dy[i];
    \\        if(isnan(gv) || isnan(uv)) {
    \\            dg[i]=NAN;
    \\            du[i]=NAN;
    \\            dw+=NAN;
    \\            continue;
    \\        }
    \\        float a=gv>l ? l : gv;
    \\        float uc=uv>l ? l : (uv<-l ? -l : uv);
    \\        float sig=1.0f/(1.0f+exp(-a));
    \\        float silu=a*sig;
    \\        dw+=dv*(silu*uc);
    \\        float dmid=dv*w;
    \\        dg[i]=gv>l ? 0.0f : dmid*uc*sig*(1.0f+a*(1.0f-sig));
    \\        du[i]=abs(uv)>l ? 0.0f : dmid*silu;
    \\    }
    \\    dw=reduce(dw,tmp,lane);
    \\    if(lane==0) drw[group]=dw;
    \\}
    \\
    \\kernel void scale_had(IN(0,x), IN(1,w), OUT(2,y), GRID) {
    \\    ulong blk=ulong(group)*4ul+(lane>>5);
    \\    if(blk>=p.length) return;
    \\    uint sl=lane & 31u;
    \\    ulong bpr=p.n>>7;
    \\    ulong col=(blk%bpr)*128ul+ulong(sl)*4ul;
    \\    ulong base=blk*128ul+ulong(sl)*4ul;
    \\    float4 x4=*(device const float4*)(x+base);
    \\    float4 w4=*(device const float4*)(w+col);
    \\    *(device float4*)(y+base)=walsh128_simd(x4*w4,sl);
    \\}
    \\kernel void scale_had_f16(IN(0,x), IN(1,w), device half* y [[buffer(2)]], GRID) {
    \\    ulong blk=ulong(group)*4ul+(lane>>5);
    \\    if(blk>=p.length) return;
    \\    uint sl=lane & 31u;
    \\    ulong bpr=p.n>>7;
    \\    ulong col=(blk%bpr)*128ul+ulong(sl)*4ul;
    \\    ulong base=blk*128ul+ulong(sl)*4ul;
    \\    float4 x4=*(device const float4*)(x+base);
    \\    float4 w4=float4(half4(*(device const float4*)(w+col)));
    \\    *(device half4*)(y+base)=half4(walsh128_simd(x4*w4,sl));
    \\}
    \\kernel void had_scale(OUT(0,z), IN(1,w), OUT(2,y), GRID) {
    \\    ulong blk=ulong(group)*4ul+(lane>>5);
    \\    if(blk>=p.length) return;
    \\    uint sl=lane & 31u;
    \\    ulong bpr=p.n>>7;
    \\    ulong col=(blk%bpr)*128ul+ulong(sl)*4ul;
    \\    ulong base=blk*128ul+ulong(sl)*4ul;
    \\    bool narrow=(p.flag & 1u)!=0u;
    \\    float4 z4=*(device const float4*)(z+base);
    \\    float4 v4=walsh128_simd(narrow ? float4(half4(z4)) : z4,sl);
    \\    *(device float4*)(z+base)=v4;
    \\    float4 w4=*(device const float4*)(w+col);
    \\    float4 out4=v4*(narrow ? float4(half4(w4)) : w4);
    \\    if(p.flag & 4u) out4=bf16_round4(out4);
    \\    if(p.flag & 2u) *(device float4*)(y+base)+=out4;
    \\    else *(device float4*)(y+base)=out4;
    \\}
    \\kernel void scale_grad(IN(0,x), IN(1,z), device atomic<float>* dw [[buffer(2)]], GRID) {
    \\    if(p.groups>1ul) {
    \\        ulong col_blocks=p.length;
    \\        ulong s=group/col_blocks;
    \\        ulong j=(group%col_blocks)*128ul+lane;
    \\        if(j>=p.n) return;
    \\        ulong r0=(p.rows*s)/p.groups;
    \\        ulong r1=(p.rows*(s+1ul))/p.groups;
    \\        float d=0.0f;
    \\        for(ulong r=r0;r<r1;++r) {
    \\            ulong idx=r*p.n+j;
    \\            d+=x[idx]*z[idx];
    \\        }
    \\        atomic_fetch_add_explicit(dw+j,d,memory_order_relaxed);
    \\        return;
    \\    }
    \\    ulong j=INDEX;
    \\    if(j>=p.n) return;
    \\    float d=atomic_load_explicit(dw+j,memory_order_relaxed);
    \\    for(ulong i=j;i<p.rows*p.n;i+=p.n) d+=x[i]*z[i];
    \\    atomic_store_explicit(dw+j,d,memory_order_relaxed);
    \\}
    \\
    \\inline ulong find_expert(device const uint* starts, ulong e_count, ulong row) {
    \\    ulong lo=0, hi=e_count;
    \\    while(lo+1<hi) {
    \\        ulong mid=(lo+hi)>>1;
    \\        if(row>=starts[mid]) lo=mid; else hi=mid;
    \\    }
    \\    return lo;
    \\}
    \\kernel void ragged_scale_had_f16(IN(0,x), IN(1,w), device const uint* starts [[buffer(2)]], device half* y [[buffer(3)]], GRID) {
    \\    ulong blk=ulong(group)*4ul+(lane>>5);
    \\    if(blk>=p.length) return;
    \\    uint sl=lane & 31u;
    \\    ulong bpr=p.n>>7;
    \\    ulong r=blk/bpr;
    \\    ulong col=(blk-r*bpr)*128ul+ulong(sl)*4ul;
    \\    ulong base=blk*128ul+ulong(sl)*4ul;
    \\    uint e0=(sl==0u) ? uint(find_expert(starts,p.groups,r)) : 0u;
    \\    ulong e=ulong(simd_broadcast_first(e0));
    \\    float4 x4=*(device const float4*)(x+base);
    \\    float4 w4=float4(half4(*(device const float4*)(w+e*p.n+col)));
    \\    *(device half4*)(y+base)=half4(walsh128_simd(x4*w4,sl));
    \\}
    \\kernel void ragged_had_scale(OUT(0,z), IN(1,w), device const uint* starts [[buffer(2)]], OUT(3,y), GRID) {
    \\    ulong blk=ulong(group)*4ul+(lane>>5);
    \\    if(blk>=p.length) return;
    \\    uint sl=lane & 31u;
    \\    ulong base=blk*128ul+ulong(sl)*4ul;
    \\    float4 z4=*(device const float4*)(z+base);
    \\    float4 v4=walsh128_simd(float4(half4(z4)),sl);
    \\    *(device float4*)(z+base)=v4;
    \\    if(!(p.flag & 2u)) {
    \\        ulong bpr=p.n>>7;
    \\        ulong r=blk/bpr;
    \\        ulong col=(blk-r*bpr)*128ul+ulong(sl)*4ul;
    \\        uint e0=(sl==0u) ? uint(find_expert(starts,p.groups,r)) : 0u;
    \\        ulong e=ulong(simd_broadcast_first(e0));
    \\        float4 w4=float4(half4(*(device const float4*)(w+e*p.n+col)));
    \\        float4 out4=v4*w4;
    \\        if(p.flag & 1u) *(device float4*)(y+base)+=out4;
    \\        else *(device float4*)(y+base)=out4;
    \\    }
    \\}
    \\kernel void ragged_scale_grad(IN(0,x), IN(1,z), device const uint* starts [[buffer(2)]], OUT(3,dw), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong n4=p.n>>2;
    \\        ulong blocks_per_e=(n4+127)/128;
    \\        ulong e=group/blocks_per_e;
    \\        ulong j4=(group%blocks_per_e)*128+lane;
    \\        if(e>=p.groups || j4>=n4) return;
    \\        ulong col=j4<<2;
    \\        float4 d=(p.flag & 1u) ? float4(0.0f) : *(device const float4*)(dw+e*p.n+col);
    \\        for(ulong r=starts[e];r<starts[e+1];++r) {
    \\            ulong off=r*p.n+col;
    \\            d+=*(device const float4*)(x+off) * *(device const float4*)(z+off);
    \\        }
    \\        *(device float4*)(dw+e*p.n+col)=d;
    \\        return;
    \\    }
    \\    ulong blocks_per_e=(p.n+127)/128;
    \\    ulong e=group/blocks_per_e;
    \\    ulong j=(group%blocks_per_e)*128+lane;
    \\    if(e>=p.groups || j>=p.n) return;
    \\    float d=(p.flag & 1u) ? 0.0f : dw[e*p.n+j];
    \\    for(ulong r=starts[e];r<starts[e+1];++r) d+=x[r*p.n+j]*z[r*p.n+j];
    \\    dw[e*p.n+j]=d;
    \\}
    \\
    \\template<typename T> struct Vec4Of;
    \\template<> struct Vec4Of<float> { using type = float4; };
    \\template<> struct Vec4Of<half> { using type = half4; };
    \\inline float expand_w(float v) { return v; }
    \\inline half expand_w(half v) { return v; }
    \\inline float expand_w(ushort v) { return as_type<float>(uint(v)<<16); }
    \\inline void load_b_vec4(device const float* src, threadgroup float* dst) {
    \\    *(threadgroup float4*)dst=*(device const float4*)src;
    \\}
    \\inline void load_b_vec4(device const half* src, threadgroup half* dst) {
    \\    *(threadgroup half4*)dst=*(device const half4*)src;
    \\}
    \\inline void load_b_vec4(device const ushort* src, threadgroup float* dst) {
    \\    ushort4 w4=*(device const ushort4*)src;
    \\    *(threadgroup float4*)dst=float4(as_type<float>(uint(w4.x)<<16),
    \\                                     as_type<float>(uint(w4.y)<<16),
    \\                                     as_type<float>(uint(w4.z)<<16),
    \\                                     as_type<float>(uint(w4.w)<<16));
    \\}
    \\
    \\template<typename T, uint BM, uint BN, bool NT>
    \\union MmShared {
    \\    enum : uint {
    \\        BK = 32,
    \\        PAD = is_same_v<T,half> ? 8 : 4,
    \\        AS_STRIDE = BK + PAD,
    \\        BS_ROWS = NT ? BN : BK,
    \\        BS_COLS = NT ? BK : BN,
    \\        BS_STRIDE = BS_COLS + PAD,
    \\    };
    \\    struct {
    \\        T A[BM][AS_STRIDE];
    \\        T B[BS_ROWS][BS_STRIDE];
    \\    } tile;
    \\    float out[4][64];
    \\};
    \\
    \\// Threadgroup-staged simdgroup_matrix GEMM (128 threads = 4 simdgroups, BK = 32).
    \\// BM in {16, 32, 64}, BN = 64. NT=true keeps Bs as [64][32+PAD] and uses hardware
    \\// transpose on simdgroup_load for coalesced DRAM + TG accesses.
    \\template<typename T, typename W, uint BM, uint BN, bool NT>
    \\inline void mm_tiled(device const T* x, device const W* a, device float* y,
    \\                     ulong m, ulong k, ulong n, ulong x_stride, ulong y_stride,
    \\                     ulong row, ulong col, uint tid, threadgroup MmShared<T,BM,BN,NT>& tg,
    \\                     bool ta=false, bool add=false) {
    \\    constexpr uint BK=32;
    \\    constexpr uint PAD=is_same_v<T,half> ? 8 : 4;
    \\    constexpr uint AS_STRIDE=BK+PAD;
    \\    constexpr uint BS_ROWS=NT ? BN : BK;
    \\    constexpr uint BS_COLS=NT ? BK : BN;
    \\    constexpr uint BS_STRIDE=BS_COLS+PAD;
    \\    constexpr uint SG_N=(BM==16) ? 4 : 2;
    \\    constexpr uint TM=(BM==64) ? 4 : 2;
    \\    constexpr uint TN=(BM==16) ? 2 : 4;
    \\    uint sg=tid>>5, sg_lane=tid&31;
    \\    uint sg_r=(sg/SG_N)*(TM*8), sg_c=(sg%SG_N)*(TN*8);
    \\    simdgroup_float8x8 acc[TM][TN];
    \\    #pragma unroll
    \\    for(uint rm=0;rm<TM;++rm)
    \\        #pragma unroll
    \\        for(uint rn=0;rn<TN;++rn)
    \\            acc[rm][rn]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\    bool full_m=(row+BM<=m), full_n=(col+BN<=n);
    \\    bool aligned_a=((k&3)==0) && ((x_stride&3)==0);
    \\    bool aligned_b=((k&3)==0) && ((n&3)==0);
    \\    uint a_r=tid>>3, a_c=(tid&7)*4;
    \\    uint ta_k=tid>>4, ta_m=(tid&15)*4;
    \\    uint b_r=NT ? (tid>>3) : (tid>>4);
    \\    uint b_c=NT ? ((tid&7)*4) : ((tid&15)*4);
    \\    constexpr uint B_STEP=NT ? 16 : 8;
    \\    using VecT = typename Vec4Of<T>::type;
    \\    for(ulong t=0;t<k;t+=BK) {
    \\        bool full_k=(t+BK<=k);
    \\        if(!ta && full_m && full_k && aligned_a) {
    \\            #pragma unroll
    \\            for(uint s=0;s<BM;s+=16)
    \\                *(threadgroup VecT*)(&tg.tile.A[s+a_r][a_c])=*(device const VecT*)(x+(row+s+a_r)*x_stride+t+a_c);
    \\        } else if(!ta) {
    \\            #pragma unroll
    \\            for(uint s=0;s<BM;s+=16) {
    \\                ulong rr=row+s+a_r;
    \\                bool ok_r=rr<m;
    \\                #pragma unroll
    \\                for(uint j=0;j<4;++j) {
    \\                    ulong kk=t+a_c+j;
    \\                    tg.tile.A[s+a_r][a_c+j]=(ok_r && kk<k) ? x[rr*x_stride+kk] : T(0);
    \\                }
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for(uint s=0;s<BK;s+=8) {
    \\                if(ta_m<BM) {
    \\                    ulong kk=t+s+ta_k;
    \\                    bool ok_k=kk<k;
    \\                    #pragma unroll
    \\                    for(uint j=0;j<4;++j) {
    \\                        ulong rr=row+ta_m+j;
    \\                        tg.tile.A[ta_m+j][s+ta_k]=(ok_k && rr<m) ? x[kk*m+rr] : T(0);
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        if(full_n && full_k && aligned_b) {
    \\            #pragma unroll
    \\            for(uint s=0;s<BS_ROWS;s+=B_STEP) {
    \\                ulong base=NT ? ((col+s+b_r)*k+(t+b_c)) : ((t+s+b_r)*n+(col+b_c));
    \\                load_b_vec4(a+base,&tg.tile.B[s+b_r][b_c]);
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for(uint s=0;s<BS_ROWS;s+=B_STEP) {
    \\                if(NT) {
    \\                    ulong cc=col+s+b_r;
    \\                    bool ok_c=cc<n;
    \\                    #pragma unroll
    \\                    for(uint j=0;j<4;++j) {
    \\                        ulong kk=t+b_c+j;
    \\                        W wv=(ok_c && kk<k) ? a[cc*k+kk] : W(0);
    \\                        tg.tile.B[s+b_r][b_c+j]=expand_w(wv);
    \\                    }
    \\                } else {
    \\                    ulong kk=t+s+b_r;
    \\                    bool ok_k=kk<k;
    \\                    #pragma unroll
    \\                    for(uint j=0;j<4;++j) {
    \\                        ulong cc=col+b_c+j;
    \\                        W wv=(ok_k && cc<n) ? a[kk*n+cc] : W(0);
    \\                        tg.tile.B[s+b_r][b_c+j]=expand_w(wv);
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma unroll
    \\        for(uint kk=0;kk<BK;kk+=8) {
    \\            simdgroup_matrix<T,8,8> lhs[TM];
    \\            #pragma unroll
    \\            for(uint rm=0;rm<TM;++rm)
    \\                simdgroup_load(lhs[rm],&tg.tile.A[sg_r+rm*8][kk],AS_STRIDE);
    \\            #pragma unroll
    \\            for(uint rn=0;rn<TN;++rn) {
    \\                simdgroup_matrix<T,8,8> rhs;
    \\                if(NT) simdgroup_load(rhs,&tg.tile.B[sg_c+rn*8][kk],BS_STRIDE,ulong2(0),true);
    \\                else simdgroup_load(rhs,&tg.tile.B[kk][sg_c+rn*8],BS_STRIDE);
    \\                #pragma unroll
    \\                for(uint rm=0;rm<TM;++rm)
    \\                    simdgroup_multiply_accumulate(acc[rm][rn],lhs[rm],rhs,acc[rm][rn]);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(full_m && full_n && !add) {
    \\        #pragma unroll
    \\        for(uint rm=0;rm<TM;++rm)
    \\            #pragma unroll
    \\            for(uint rn=0;rn<TN;++rn)
    \\                simdgroup_store(acc[rm][rn],y+(row+sg_r+rm*8)*y_stride+(col+sg_c+rn*8),y_stride);
    \\    } else {
    \\        #pragma unroll
    \\        for(uint rm=0;rm<TM;++rm) {
    \\            #pragma unroll
    \\            for(uint rn=0;rn<TN;++rn) {
    \\                ulong r0=row+sg_r+rm*8, c0=col+sg_c+rn*8;
    \\                if(r0+8<=m && c0+8<=n && !add) {
    \\                    simdgroup_store(acc[rm][rn],y+r0*y_stride+c0,y_stride);
    \\                } else if(r0<m && c0<n) {
    \\                    simdgroup_store(acc[rm][rn],tg.out[sg],8);
    \\                    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\                    for(uint idx=sg_lane;idx<64;idx+=32) {
    \\                        ulong rr=r0+(idx>>3), cc=c0+(idx&7);
    \\                        if(rr<m && cc<n) {
    \\                            ulong dst=rr*y_stride+cc;
    \\                            float v=tg.out[sg][idx];
    \\                            y[dst]=add ? y[dst]+v : v;
    \\                        }
    \\                    }
    \\                    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\template<typename T, typename W, uint BM, bool NT>
    \\inline void dispatch_linear(device const T* x, device const W* a, device float* y, constant Params& p, uint group, uint lane, threadgroup MmShared<T,BM,64,NT>& tg) {
    \\    ulong width=(p.n+63)/64, height=(p.rows+BM-1)/BM;
    \\    ulong bank=group/(width*height), rem=group%(width*height);
    \\    mm_tiled<T,W,BM,64,NT>(x+bank*p.k,a+bank*p.k*p.n,y+bank*p.n,p.rows,p.k,p.n,
    \\                           p.groups*p.k,p.groups*p.n,(rem/width)*BM,(rem%width)*64,lane,tg,p.mask!=0,p.mult!=0);
    \\}
    \\template<uint BM, bool NT>
    \\inline void dispatch_ragged(device const half* x, device const half* a, device const uint* starts, device float* y, constant Params& p, uint group, uint lane, threadgroup MmShared<half,BM,64,NT>& tg) {
    \\    ulong width=(p.n+63)/64, height=(p.rows+BM-1)/BM;
    \\    ulong bank=group/(width*height), rem=group%(width*height);
    \\    ulong row=(rem/width)*BM;
    \\    ulong start=starts[bank], cnt=starts[bank+1]-start;
    \\    if(row>=cnt) return;
    \\    mm_tiled<half,half,BM,64,NT>(x+start*p.k,a+bank*p.k*p.n,y+start*p.n,cnt,p.k,p.n,
    \\                                 p.k,p.n,row,(rem%width)*64,lane,tg);
    \\}
    \\kernel void linear_mm(IN(0,x), IN(1,a), OUT(2,y), GRID) { threadgroup MmShared<float,64,64,false> tg; dispatch_linear<float,float,64,false>(x,a,y,p,group,lane,tg); }
    \\kernel void linear_mm_nt(IN(0,x), IN(1,a), OUT(2,y), GRID) { threadgroup MmShared<float,64,64,true> tg; dispatch_linear<float,float,64,true>(x,a,y,p,group,lane,tg); }
    \\kernel void linear_mm_f16(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<half,64,64,false> tg; dispatch_linear<half,half,64,false>(x,a,y,p,group,lane,tg); }
    \\kernel void linear_mm_f16_nt(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<half,64,64,true> tg; dispatch_linear<half,half,64,true>(x,a,y,p,group,lane,tg); }
    \\kernel void linear_mm_f16_16(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<half,16,64,false> tg; dispatch_linear<half,half,16,false>(x,a,y,p,group,lane,tg); }
    \\kernel void linear_mm_f16_16_nt(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<half,16,64,true> tg; dispatch_linear<half,half,16,true>(x,a,y,p,group,lane,tg); }
    \\kernel void dense_bf16(IN(0,x), device const ushort* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<float,64,64,false> tg; dispatch_linear<float,ushort,64,false>(x,a,y,p,group,lane,tg); }
    \\kernel void dense_bf16_nt(IN(0,x), device const ushort* a [[buffer(1)]], OUT(2,y), GRID) { threadgroup MmShared<float,64,64,true> tg; dispatch_linear<float,ushort,64,true>(x,a,y,p,group,lane,tg); }
    \\kernel void ragged_mm(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,64,64,false> tg; dispatch_ragged<64,false>(x,a,starts,y,p,group,lane,tg); }
    \\kernel void ragged_mm_nt(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,64,64,true> tg; dispatch_ragged<64,true>(x,a,starts,y,p,group,lane,tg); }
    \\kernel void ragged_mm_32(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,32,64,false> tg; dispatch_ragged<32,false>(x,a,starts,y,p,group,lane,tg); }
    \\kernel void ragged_mm_32_nt(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,32,64,true> tg; dispatch_ragged<32,true>(x,a,starts,y,p,group,lane,tg); }
    \\kernel void ragged_mm_16(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,16,64,false> tg; dispatch_ragged<16,false>(x,a,starts,y,p,group,lane,tg); }
    \\kernel void ragged_mm_16_nt(device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device const uint* starts [[buffer(2)]], OUT(3,y), GRID) { threadgroup MmShared<half,16,64,true> tg; dispatch_ragged<16,true>(x,a,starts,y,p,group,lane,tg); }
    \\
    \\kernel void decode_inner(device const uint* codes [[buffer(0)]], device half* out [[buffer(1)]],
    \\                         device const uint* expert_ids [[buffer(2)]], GRID) {
    \\    ulong band=group/p.groups, o=group%p.groups, e=band/p.k, i=band%p.k;
    \\    ulong src_e=(p.flag & 2u) ? ulong(expert_ids[e]) : e;
    \\    ulong tile=(p.flag & 1u) ? ((src_e*(p.groups/2)+o/2)*p.k+i)*2+(o&1) : ((src_e*p.k+i)*p.groups+o);
    \\    ulong words=p.n/2;
    \\    codes+=tile*words;
    \\    for(uint pos=lane;pos<256;pos+=128) {
    \\        uint r=pos/16,c=pos%16;
    \\        uint t=(c%8)*32+((r%8)/2)*8+(c/8)*4+(r/8)*2+r%2;
    \\        uint end=((t+(p.rot ? 2-t%2 : 1))*uint(p.n))>>4;
    \\        uint last=(end-1)/32;
    \\        ulong bits=(ulong(codes[last ? last-1 : words-1])<<32)|codes[last];
    \\        uint hash=(uint(bits>>(32*(last+1)-end))&p.mask)*p.mult;
    \\        uint v=(p.rot && (t&1)) ? rotate(hash,p.rot)&p.hi : hash&p.lo;
    \\        half2 h=as_type<half2>(v);
    \\        out[((band*16+r)*p.groups+o)*16+c]=(h.x+h.y)*half(p.value);
    \\    }
    \\}
    \\
    \\#define FOLD_ARGS IN(0,base), IN(1,delta), IN(2,keep), device const uint* ids [[buffer(3)]], IN(4,scales)
    \\kernel void fold(FOLD_ARGS, OUT(5,y), GRID) {
    \\    ulong i=INDEX;
    \\    if(i>=p.rows) return;
    \\    ulong e=i/p.n;
    \\    float v=base[i]*(p.flag && keep[e]!=0 ? 1+delta[i] : 1);
    \\    y[i]=float(half(v*scales[ids[e]]));
    \\}
    \\kernel void fold_grad(FOLD_ARGS, IN(5,grad), OUT(6,dd), OUT(7,partial), GRID) {
    \\    threadgroup float tmp[4];
    \\    float sum=0;
    \\    ulong e=group;
    \\    for(ulong j=lane;j<p.n;j+=128) {
    \\        ulong i=e*p.n+j;
    \\        float v=base[i]*(p.flag && keep[e]!=0 ? 1+delta[i] : 1);
    \\        sum+=grad[i]*v;
    \\        if(p.flag) dd[i]=grad[i]*scales[ids[e]]*base[i]*keep[e];
    \\    }
    \\    sum=reduce(sum,tmp,lane);
    \\    if(!lane) partial[e]=sum;
    \\}
    \\kernel void fold_sum(device const uint* ids [[buffer(0)]], IN(1,partial), OUT(2,ds), GRID) {
    \\    threadgroup float tmp[4];
    \\    float sum=0;
    \\    for(ulong e=lane;e<p.rows;e+=128) if(ids[e]==group) sum+=partial[e];
    \\    sum=reduce(sum,tmp,lane);
    \\    if(!lane) ds[group]=sum;
    \\}
    \\
    \\inline float ceil_pow2(float v) {
    \\    return as_type<float>((as_type<uint>(v)+0x7fffffu)&0x7f800000u);
    \\}
    \\inline float e4(float x) {
    \\    if(isnan(x)) return x;
    \\    float a=min(abs(x),448.f);
    \\    float step=as_type<float>(max(as_type<uint>(a)&0x7f800000u,121u<<23))*0.125f;
    \\    return copysign(rint(a/step)*step,x);
    \\}
    \\inline float e2(float v) {
    \\    if(isnan(v)) return v;
    \\    float a=abs(v);
    \\    float q=a<=0.25f ? 0.f : a<0.75f ? 0.5f : a<=1.25f ? 1.f :
    \\            a<1.75f ? 1.5f : a<=2.5f ? 2.f : a<3.5f ? 3.f : a<=5.f ? 4.f : 6.f;
    \\    return v<0 ? -q : q;
    \\}
    \\kernel void qat(OUT(0,x), GRID) {
    \\    threadgroup float tmp[4];
    \\    x+=ulong(group)*p.n;
    \\    float mx=0;
    \\    for(ulong i=lane;i<p.n;i+=128) {
    \\        float v=abs(x[i]);
    \\        if(isnan(v)) { mx=v; break; }
    \\        mx=max(mx,v);
    \\    }
    \\    // simd_max can discard NaNs, so reduce the invalid flag separately.
    \\    bool invalid=reduce(isnan(mx) ? 1.f : 0.f,tmp,lane)>0;
    \\    mx=reduce<true>(mx,tmp,lane);
    \\    float s=invalid ? NAN : p.flag==0 ? ceil_pow2(max(mx,1e-4f)*(1.f/448.f)) :
    \\            p.flag==1 ? ceil_pow2(max(mx,6.f*0x1p-126f)*(1.f/6.f)) :
    \\            e4(max(mx,6.f*0x1p-9f)/6.f);
    \\    for(ulong i=lane;i<p.n;i+=128) x[i]=s*(p.flag ? e2(x[i]/s) : e4(x[i]/s));
    \\}
    \\kernel void rope(OUT(0,x), IN(1,c), IN(2,s), GRID) {
    \\    ulong r=INDEX/p.k, j=INDEX%p.k;
    \\    if(r>=p.rows) return;
    \\    ulong t=(r/p.groups*p.k+j)%p.length;
    \\    ulong i=(r+1)*p.n-2*p.k+2*j;
    \\    float a=x[i], b=x[i+1], sn=(p.flag & 1u) ? -s[t] : s[t];
    \\    float ra=a*c[t]-b*sn, rb=a*sn+b*c[t];
    \\    if(p.flag & 2u) { ra=bf16_to_f32(f32_to_bf16(ra)); rb=bf16_to_f32(f32_to_bf16(rb)); }
    \\    x[i]=ra;
    \\    x[i+1]=rb;
    \\}
    \\kernel void rope_copy(IN(0,src), IN(1,c), IN(2,s), OUT(3,dst), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        if(idx>=p.rows*n4) return;
    \\        ulong r=idx/n4, col=(idx-r*n4)<<2;
    \\        ulong off=r*p.n+col;
    \\        float4 v=*(device const float4*)(src+off);
    \\        if(p.flag & 2u) v=bf16_round4(v);
    \\        ulong rot_start=p.n-2*p.k;
    \\        if(col>=rot_start) {
    \\            ulong j=(col-rot_start)>>1;
    \\            ulong t=(r/p.groups*p.k+j)%p.length;
    \\            float c0=c[t], c1=c[t+1];
    \\            float s0=(p.flag & 1u) ? -s[t] : s[t];
    \\            float s1=(p.flag & 1u) ? -s[t+1] : s[t+1];
    \\            v=float4(v.x*c0-v.y*s0, v.x*s0+v.y*c0, v.z*c1-v.w*s1, v.z*s1+v.w*c1);
    \\        }
    \\        if(p.flag & 4u) v=bf16_round4(v);
    \\        *(device float4*)(dst+off)=v;
    \\        return;
    \\    }
    \\    ulong i=INDEX;
    \\    if(i>=p.rows*p.n) return;
    \\    ulong r=i/p.n, col=i%p.n;
    \\    ulong rot_start=p.n-2*p.k;
    \\    float v=src[i];
    \\    if(p.flag & 2u) v=bf16_to_f32(f32_to_bf16(v));
    \\    if(col>=rot_start) {
    \\        ulong rel=col-rot_start;
    \\        ulong j=rel>>1;
    \\        ulong base=r*p.n+rot_start+2*j;
    \\        float a=src[base], b=src[base+1];
    \\        if(p.flag & 2u) { a=bf16_to_f32(f32_to_bf16(a)); b=bf16_to_f32(f32_to_bf16(b)); }
    \\        ulong t=(r/p.groups*p.k+j)%p.length;
    \\        float sn=(p.flag & 1u) ? -s[t] : s[t];
    \\        v=((rel & 1u)==0u) ? (a*c[t]-b*sn) : (a*sn+b*c[t]);
    \\    }
    \\    if(p.flag & 4u) v=bf16_to_f32(f32_to_bf16(v));
    \\    dst[i]=v;
    \\}
    \\kernel void rope_bwd_add(IN(0,dy), IN(1,c), IN(2,s), OUT(3,dx), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        if(idx>=p.rows*n4) return;
    \\        ulong r=idx/n4, col=(idx-r*n4)<<2;
    \\        ulong off=r*p.n+col;
    \\        float4 v=*(device const float4*)(dy+off);
    \\        ulong rot_start=p.n-2*p.k;
    \\        if(col>=rot_start) {
    \\            ulong j=(col-rot_start)>>1;
    \\            ulong t=(r/p.groups*p.k+j)%p.length;
    \\            float c0=c[t], c1=c[t+1];
    \\            float s0=(p.flag & 1u) ? -s[t] : s[t];
    \\            float s1=(p.flag & 1u) ? -s[t+1] : s[t+1];
    \\            v=float4(v.x*c0-v.y*s0, v.x*s0+v.y*c0, v.z*c1-v.w*s1, v.z*s1+v.w*c1);
    \\        }
    \\        *(device float4*)(dx+off)+=v;
    \\        return;
    \\    }
    \\    ulong i=INDEX;
    \\    if(i>=p.rows*p.n) return;
    \\    ulong r=i/p.n, col=i%p.n;
    \\    ulong rot_start=p.n-2*p.k;
    \\    float v=dy[i];
    \\    if(col>=rot_start) {
    \\        ulong rel=col-rot_start;
    \\        ulong j=rel>>1;
    \\        ulong base=r*p.n+rot_start+2*j;
    \\        float a=dy[base], b=dy[base+1];
    \\        ulong t=(r/p.groups*p.k+j)%p.length;
    \\        float sn=(p.flag & 1u) ? -s[t] : s[t];
    \\        v=((rel & 1u)==0u) ? (a*c[t]-b*sn) : (a*sn+b*c[t]);
    \\    }
    \\    dx[i]+=v;
    \\}
    \\kernel void gather(IN(0,x), device const int* sel [[buffer(1)]], OUT(2,y), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        if(idx>=p.rows*n4) return;
    \\        ulong r=idx/n4, col=(idx-r*n4)<<2;
    \\        int id=sel[r];
    \\        *(device float4*)(y+r*p.n+col)=id<0 ? float4(0.0f) : *(device const float4*)(x+ulong(id)*p.n+col);
    \\        return;
    \\    }
    \\    ulong i=INDEX;
    \\    if(i>=p.rows*p.n) return;
    \\    int id=sel[i/p.n];
    \\    y[i]=id<0 ? 0 : x[ulong(id)*p.n+i%p.n];
    \\}
    \\kernel void scatter(IN(0,x), device const uint* starts [[buffer(1)]],
    \\                    device const uint* indices [[buffer(2)]], OUT(3,y), GRID) {
    \\    ulong i=INDEX,r=i/p.n;
    \\    if(r>=p.rows) return;
    \\    float sum=y[i];
    \\    for(ulong j=starts[r];j<starts[r+1];j++) sum+=x[ulong(indices[j])*p.n+i%p.n];
    \\    y[i]=sum;
    \\}
    \\kernel void scatter_active(IN(0,x), device const uint* active [[buffer(1)]],
    \\                           device const uint* starts [[buffer(2)]],
    \\                           device const uint* indices [[buffer(3)]], OUT(4,y), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        ulong u=idx/n4;
    \\        if(u>=p.rows) return;
    \\        ulong col=(idx-u*n4)<<2;
    \\        ulong dst=ulong(active[u])*p.n+col;
    \\        float4 sum=*(device float4*)(y+dst);
    \\        for(ulong j=starts[u];j<starts[u+1];++j) sum+=*(device const float4*)(x+ulong(indices[j])*p.n+col);
    \\        *(device float4*)(y+dst)=sum;
    \\        return;
    \\    }
    \\    ulong i=INDEX, u=i/p.n;
    \\    if(u>=p.rows) return;
    \\    ulong col=i%p.n;
    \\    ulong dst=ulong(active[u])*p.n+col;
    \\    float sum=y[dst];
    \\    for(ulong j=starts[u];j<starts[u+1];++j) sum+=x[ulong(indices[j])*p.n+col];
    \\    y[dst]=sum;
    \\}
    \\kernel void peak(IN(0,x), OUT(1,y), GRID) {
    \\    threadgroup float tmp[4];
    \\    float v=INDEX<p.n ? abs(x[INDEX]) : 0.f;
    \\    v=reduce<true>(isfinite(v) ? v : INFINITY,tmp,lane);
    \\    if(!lane) y[group]=v;
    \\}
    \\kernel void factor(IN(0,x), OUT(1,y), GRID) {
    \\    threadgroup float tmp[4];
    \\    float mx=0;
    \\    for(ulong i=lane;i<p.n;i+=128) mx=max(mx,x[i]);
    \\    mx=reduce<true>(mx,tmp,lane);
    \\    if(!lane) {
    \\        if(mx>0 && isfinite(mx)) {
    \\            float e=clamp(floor(log2(p.value/mx)),-126.f,127.f);
    \\            y[0]=as_type<float>(uint(e+127)<<23);
    \\        } else y[0]=1.f;
    \\    }
    \\}
    \\kernel void scale(OUT(0,x), IN(1,y), GRID) {
    \\    if(INDEX<p.n) x[INDEX]*=y[0];
    \\}
    \\
    \\inline float log1p_f32(float x) {
    \\    float u=1.0f+x;
    \\    return (u==1.0f) ? x : log(u)*(x/(u-1.0f));
    \\}
    \\
    \\kernel void embed_lookup(device const uint* ids [[buffer(0)]], device const uchar* w [[buffer(1)]],
    \\                         device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    \\                         OUT(4,x), OUT(5,pre), GRID) {
    \\    ulong idx=INDEX;
    \\    if(idx>=p.rows*p.n) return;
    \\    ulong r=idx/p.n, j=idx%p.n;
    \\    ulong k=ulong(ids[r])*p.n+j;
    \\    float val;
    \\    if(p.flag!=0u) {
    \\        uchar byte=w[(k*p.flag)>>3];
    \\        uint code=(p.flag==8u) ? uint(byte) : ((k & 1ul)==0ul ? uint(byte & 15u) : uint(byte >> 4));
    \\        ulong gi=k/p.k;
    \\        val=bf16_to_f32(f32_to_bf16(float(code)*bf16_to_f32(sc[gi])+bf16_to_f32(bi[gi])));
    \\    } else {
    \\        ulong b_off=k*2ul;
    \\        ushort u=ushort(w[b_off]) | (ushort(w[b_off+1ul])<<8);
    \\        val=bf16_to_f32(u);
    \\    }
    \\    ulong base=4ul*r*p.n+j;
    \\    x[base]=val;
    \\    x[base+p.n]=val;
    \\    x[base+2ul*p.n]=val;
    \\    x[base+3ul*p.n]=val;
    \\    if(j==0ul) {
    \\        pre[4ul*r]=1.0f;
    \\        pre[4ul*r+1ul]=0.0f;
    \\        pre[4ul*r+2ul]=0.0f;
    \\        pre[4ul*r+3ul]=0.0f;
    \\    }
    \\}
    \\kernel void engram_dequant_fp8(device const uchar* w [[buffer(0)]], device const uchar* s [[buffer(1)]],
    \\                               OUT(2,out), GRID) {
    \\    ulong i=INDEX;
    \\    if(i>=p.n) return;
    \\    uchar raw_w=w[i];
    \\    uint e=(uint(raw_w)>>3) & 15u;
    \\    float m=float((uint(raw_w) & 7u) + (e==0u ? 0u : 8u));
    \\    uchar sb=s[i>>5];
    \\    float mag;
    \\    if(sb==255u) {
    \\        mag=m*INFINITY;
    \\    } else if(m==0.0f) {
    \\        mag=0.0f;
    \\    } else {
    \\        int exp_b=int(max(e,1u))+int(sb)-10;
    \\        if(exp_b>=255) mag=INFINITY;
    \\        else if(exp_b>=1) mag=m*as_type<float>(uint(exp_b)<<23);
    \\        else mag=(m*as_type<float>(uint(exp_b+24)<<23))*0x1p-24f;
    \\    }
    \\    float val=(raw_w>=128u) ? -mag : mag;
    \\    out[i]=bf16_to_f32(f32_to_bf16(val));
    \\}
    \\kernel void fold_expert_scales_f16(device const ushort* base_f16 [[buffer(0)]], IN(1,delta), IN(2,keep),
    \\                                   device const uint* gids [[buffer(3)]], IN(4,gscales),
    \\                                   OUT(5,out), device atomic_uint* err_flag [[buffer(6)]], GRID) {
    \\    ulong i=INDEX;
    \\    if(i>=p.rows) return;
    \\    ulong e=i/p.n;
    \\    float b=float(as_type<half>(base_f16[i]));
    \\    float u=((p.flag & 1u) && keep[e]!=0.0f) ? b*(1.0f+delta[i]) : b;
    \\    float sc=(p.flag & 2u) ? gscales[gids[e]] : 1.0f;
    \\    half h=half(u*sc);
    \\    float hf=float(h);
    \\    if(!isfinite(b) || !isfinite(hf)) {
    \\        atomic_fetch_or_explicit(err_flag,1u,memory_order_relaxed);
    \\    } else if(((b==0.0f)!=(hf==0.0f)) || (b!=0.0f && (b>0.0f)!=(hf>0.0f))) {
    \\        atomic_fetch_or_explicit(err_flag,2u,memory_order_relaxed);
    \\    }
    \\    out[i]=hf;
    \\}
    \\kernel void grad_expert_scales_f16(device const ushort* base_f16 [[buffer(0)]], IN(1,delta), IN(2,keep),
    \\                                   device const uint* gids [[buffer(3)]], IN(4,gscales), IN(5,grad),
    \\                                   OUT(6,d_delta), device atomic<float>* d_gscales [[buffer(7)]], GRID) {
    \\    threadgroup float tmp[4];
    \\    ulong blocks_per_e=(p.n+127)/128;
    \\    ulong e=group/blocks_per_e;
    \\    ulong j=(group%blocks_per_e)*128+lane;
    \\    bool in_bounds=(e<p.groups && j<p.n);
    \\    float g_sum=0.0f;
    \\    uint gid=in_bounds ? gids[e] : 0u;
    \\    if(in_bounds) {
    \\        ulong i=e*p.n+j;
    \\        float b=float(as_type<half>(base_f16[i]));
    \\        float gv=grad[i];
    \\        float k_cov=keep[e];
    \\        float sc=(p.flag & 2u) ? gscales[gid] : 1.0f;
    \\        if(p.flag & 8u) {
    \\            float u=((p.flag & 1u) && k_cov!=0.0f) ? b*(1.0f+delta[i]) : b;
    \\            g_sum=gv*u;
    \\        }
    \\        if(p.flag & 4u) {
    \\            d_delta[i]+=gv*sc*b*k_cov;
    \\        }
    \\    }
    \\    if(p.flag & 8u) {
    \\        float total=reduce(g_sum,tmp,lane);
    \\        if(lane==0 && e<p.groups) {
    \\            atomic_fetch_add_explicit(d_gscales+gids[e],total,memory_order_relaxed);
    \\        }
    \\    }
    \\}
    \\
    \\kernel void bf16_pack(IN(0,x), device ushort* out [[buffer(1)]], GRID) {
    \\    ulong i=INDEX*4ul;
    \\    if(i+4ul<=p.n) {
    \\        float4 v=*(device const float4*)(x+i);
    \\        *(device ushort4*)(out+i)=ushort4(f32_to_bf16(v.x),f32_to_bf16(v.y),f32_to_bf16(v.z),f32_to_bf16(v.w));
    \\    } else { for(ulong k=i;k<p.n;++k) out[k]=f32_to_bf16(x[k]); }
    \\}
    \\kernel void bf16_unpack(device const ushort* x [[buffer(0)]], OUT(1,out), GRID) {
    \\    ulong i=INDEX*4ul;
    \\    if(i+4ul<=p.n) {
    \\        ushort4 u=*(device const ushort4*)(x+i);
    \\        *(device float4*)(out+i)=float4(bf16_to_f32(u.x),bf16_to_f32(u.y),bf16_to_f32(u.z),bf16_to_f32(u.w));
    \\    } else { for(ulong k=i;k<p.n;++k) out[k]=bf16_to_f32(x[k]); }
    \\}
    \\kernel void scale_f32(OUT(0,x), GRID) {
    \\    ulong i=INDEX*4ul;
    \\    if(i+4ul<=p.n) { *(device float4*)(x+i)*=p.value; }
    \\    else { for(ulong k=i;k<p.n;++k) x[k]*=p.value; }
    \\}
    \\
    \\kernel void collapse_fwd(IN(0,x), IN(1,pre), OUT(2,y), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        if(idx>=p.rows*n4) return;
    \\        ulong r=idx/n4, col=(idx-r*n4)<<2;
    \\        ulong base=4ul*r*p.n+col;
    \\        float4 v=*(device const float4*)(x+base)*pre[4ul*r]
    \\                +*(device const float4*)(x+base+p.n)*pre[4ul*r+1]
    \\                +*(device const float4*)(x+base+2ul*p.n)*pre[4ul*r+2]
    \\                +*(device const float4*)(x+base+3ul*p.n)*pre[4ul*r+3];
    \\        *(device float4*)(y+r*p.n+col)=p.flag ? bf16_round4(v) : v;
    \\        return;
    \\    }
    \\    ulong i=INDEX;
    \\    if(i>=p.rows*p.n) return;
    \\    ulong r=i/p.n, j=i%p.n;
    \\    ulong base=4*r*p.n+j;
    \\    float v=x[base]*pre[4*r]
    \\           +x[base+p.n]*pre[4*r+1]
    \\           +x[base+2*p.n]*pre[4*r+2]
    \\           +x[base+3*p.n]*pre[4*r+3];
    \\    y[i]=p.flag ? bf16_to_f32(f32_to_bf16(v)) : v;
    \\}
    \\kernel void collapse_bwd(IN(0,x), IN(1,pre), IN(2,dy), OUT(3,dx), OUT(4,dpre), GRID) {
    \\    threadgroup float tmp[4];
    \\    ulong r=group, d=p.n;
    \\    ulong dy_off=r*d, x_base=4*r*d;
    \\    float p0=pre[4*r], p1=pre[4*r+1], p2=pre[4*r+2], p3=pre[4*r+3];
    \\    float s0=0, s1=0, s2=0, s3=0;
    \\    for(ulong j=lane;j<d;j+=128) {
    \\        float g=dy[dy_off+j];
    \\        s0+=g*x[x_base+j];       dx[x_base+j]+=g*p0;
    \\        s1+=g*x[x_base+d+j];     dx[x_base+d+j]+=g*p1;
    \\        s2+=g*x[x_base+2*d+j];   dx[x_base+2*d+j]+=g*p2;
    \\        s3+=g*x[x_base+3*d+j];   dx[x_base+3*d+j]+=g*p3;
    \\    }
    \\    s0=reduce(s0,tmp,lane); s1=reduce(s1,tmp,lane);
    \\    s2=reduce(s2,tmp,lane); s3=reduce(s3,tmp,lane);
    \\    if(lane==0) {
    \\        dpre[4*r]+=s0; dpre[4*r+1]+=s1; dpre[4*r+2]+=s2; dpre[4*r+3]+=s3;
    \\    }
    \\}
    \\kernel void expand_fwd(IN(0,x), IN(1,y), IN(2,mix), OUT(3,out), GRID) {
    \\    if(p.mask!=0u) {
    \\        ulong idx=INDEX, n4=p.n>>2;
    \\        if(idx>=p.rows*n4) return;
    \\        ulong r=idx/n4, col=(idx-r*n4)<<2;
    \\        ulong base=4ul*r*p.n+col;
    \\        device const float* m=mix+r*24ul;
    \\        float4 yv=*(device const float4*)(y+r*p.n+col);
    \\        float4 x0=*(device const float4*)(x+base);
    \\        float4 x1=*(device const float4*)(x+base+p.n);
    \\        float4 x2=*(device const float4*)(x+base+2ul*p.n);
    \\        float4 x3=*(device const float4*)(x+base+3ul*p.n);
    \\        #pragma unroll
    \\        for(uint h=0;h<4;++h) {
    \\            float4 v=yv*m[4+h]+x0*m[8+h]+x1*m[12+h]+x2*m[16+h]+x3*m[20+h];
    \\            *(device float4*)(out+base+h*p.n)=p.flag ? bf16_round4(v) : v;
    \\        }
    \\        return;
    \\    }
    \\    ulong i=INDEX;
    \\    if(i>=p.rows*p.n) return;
    \\    ulong r=i/p.n, col=i%p.n;
    \\    ulong base=4*r*p.n+col;
    \\    device const float* m=mix+r*24;
    \\    float yv=y[i];
    \\    float x0=x[base], x1=x[base+p.n], x2=x[base+2*p.n], x3=x[base+3*p.n];
    \\    #pragma unroll
    \\    for(uint h=0;h<4;++h) {
    \\        float v=yv*m[4+h]+x0*m[8+h]+x1*m[12+h]+x2*m[16+h]+x3*m[20+h];
    \\        out[base+h*p.n]=p.flag ? bf16_to_f32(f32_to_bf16(v)) : v;
    \\    }
    \\}
    \\kernel void expand_bwd(IN(0,x), IN(1,y), IN(2,mix), IN(3,dout), OUT(4,dx), OUT(5,dy), OUT(6,dmix), GRID) {
    \\    threadgroup float tmp[4][20];
    \\    ulong r=group, d=p.n;
    \\    ulong y_off=r*d, x_base=4*r*d;
    \\    device const float* m=mix+r*24;
    \\    float m4=m[4], m5=m[5], m6=m[6], m7=m[7];
    \\    float m8=m[8], m9=m[9], m10=m[10], m11=m[11];
    \\    float m12=m[12], m13=m[13], m14=m[14], m15=m[15];
    \\    float m16=m[16], m17=m[17], m18=m[18], m19=m[19];
    \\    float m20=m[20], m21=m[21], m22=m[22], m23=m[23];
    \\    float dy0=0,dy1=0,dy2=0,dy3=0;
    \\    float dx00=0,dx01=0,dx02=0,dx03=0;
    \\    float dx10=0,dx11=0,dx12=0,dx13=0;
    \\    float dx20=0,dx21=0,dx22=0,dx23=0;
    \\    float dx30=0,dx31=0,dx32=0,dx33=0;
    \\    for(ulong j=lane;j<d;j+=128) {
    \\        float g0=dout[x_base+j], g1=dout[x_base+d+j], g2=dout[x_base+2*d+j], g3=dout[x_base+3*d+j];
    \\        float yv=y[y_off+j];
    \\        float x0=x[x_base+j], x1=x[x_base+d+j], x2=x[x_base+2*d+j], x3=x[x_base+3*d+j];
    \\        dy[y_off+j]+=g0*m4+g1*m5+g2*m6+g3*m7;
    \\        dx[x_base+j]+=g0*m8+g1*m9+g2*m10+g3*m11;
    \\        dx[x_base+d+j]+=g0*m12+g1*m13+g2*m14+g3*m15;
    \\        dx[x_base+2*d+j]+=g0*m16+g1*m17+g2*m18+g3*m19;
    \\        dx[x_base+3*d+j]+=g0*m20+g1*m21+g2*m22+g3*m23;
    \\        dy0+=g0*yv; dy1+=g1*yv; dy2+=g2*yv; dy3+=g3*yv;
    \\        dx00+=g0*x0; dx01+=g1*x0; dx02+=g2*x0; dx03+=g3*x0;
    \\        dx10+=g0*x1; dx11+=g1*x1; dx12+=g2*x1; dx13+=g3*x1;
    \\        dx20+=g0*x2; dx21+=g1*x2; dx22+=g2*x2; dx23+=g3*x2;
    \\        dx30+=g0*x3; dx31+=g1*x3; dx32+=g2*x3; dx33+=g3*x3;
    \\    }
    \\    uint sg=lane>>5;
    \\    float s0=simd_sum(dy0), s1=simd_sum(dy1), s2=simd_sum(dy2), s3=simd_sum(dy3);
    \\    float s4=simd_sum(dx00), s5=simd_sum(dx01), s6=simd_sum(dx02), s7=simd_sum(dx03);
    \\    float s8=simd_sum(dx10), s9=simd_sum(dx11), s10=simd_sum(dx12), s11=simd_sum(dx13);
    \\    float s12=simd_sum(dx20), s13=simd_sum(dx21), s14=simd_sum(dx22), s15=simd_sum(dx23);
    \\    float s16=simd_sum(dx30), s17=simd_sum(dx31), s18=simd_sum(dx32), s19=simd_sum(dx33);
    \\    if((lane&31)==0) {
    \\        tmp[sg][0]=s0; tmp[sg][1]=s1; tmp[sg][2]=s2; tmp[sg][3]=s3;
    \\        tmp[sg][4]=s4; tmp[sg][5]=s5; tmp[sg][6]=s6; tmp[sg][7]=s7;
    \\        tmp[sg][8]=s8; tmp[sg][9]=s9; tmp[sg][10]=s10; tmp[sg][11]=s11;
    \\        tmp[sg][12]=s12; tmp[sg][13]=s13; tmp[sg][14]=s14; tmp[sg][15]=s15;
    \\        tmp[sg][16]=s16; tmp[sg][17]=s17; tmp[sg][18]=s18; tmp[sg][19]=s19;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(lane<20) dmix[r*24+4+lane]+=(tmp[0][lane]+tmp[1][lane])+(tmp[2][lane]+tmp[3][lane]);
    \\}
    \\
    \\kernel void mix_fwd(IN(0,x), IN(1,proj), IN(2,sc), IN(3,base), OUT(4,y), OUT(5,pre), GRID) {
    \\    threadgroup float tmp[4];
    \\    threadgroup float cur[16], nxt[16], dn[4];
    \\    ulong r=group, d=p.n, off=r*d;
    \\    float sq=0;
    \\    for(ulong j=lane;j<d;j+=128) sq+=x[off+j]*x[off+j];
    \\    float inv=rsqrt(reduce(sq,tmp,lane)/float(d)+p.value);
    \\    if(lane!=0) return;
    \\    float hc_eps=as_type<float>(p.lo);
    \\    for(uint i=0;i<4;++i) y[r*24+i]=0.0f;
    \\    for(uint i=0;i<24;++i) {
    \\        float a=proj[r*24+i]*inv*sc[min(i/4u,2u)]+base[i];
    \\        if(i<4) pre[4*r+i]=sig(a)+hc_eps;
    \\        else if(i<8) y[r*24+i]=2.0f*sig(a);
    \\        else cur[i-8]=a;
    \\    }
    \\    for(uint j=0;j<4;++j) {
    \\        float mx=max(max(cur[4*j],cur[4*j+1]),max(cur[4*j+2],cur[4*j+3]));
    \\        float s=0;
    \\        for(uint u=0;u<4;++u) { cur[4*j+u]=exp(cur[4*j+u]-mx); s+=cur[4*j+u]; }
    \\        float is=1.0f/s;
    \\        for(uint u=0;u<4;++u) cur[4*j+u]=cur[4*j+u]*is+hc_eps;
    \\    }
    \\    for(ulong s=1;s<p.k;++s) {
    \\        for(uint j=0;j<4;++j) dn[j]=hc_eps;
    \\        for(uint i=0;i<16;++i) dn[(s&1) ? (i&3) : (i>>2)]+=cur[i];
    \\        for(uint i=0;i<16;++i) nxt[i]=cur[i]/dn[(s&1) ? (i&3) : (i>>2)];
    \\        for(uint i=0;i<16;++i) cur[i]=nxt[i];
    \\    }
    \\    for(uint i=0;i<16;++i) y[r*24+8+i]=cur[i];
    \\}
    \\kernel void mix_bwd(IN(0,x), IN(1,proj), IN(2,sc), IN(3,base), IN(4,y), IN(5,pre), IN(6,dy), IN(7,dpre),
    \\                    OUT(9,dx), OUT(10,dproj), OUT(11,partial), GRID) {
    \\    threadgroup float tmp[4];
    \\    threadgroup float hist[200][16];
    \\    threadgroup float denom[200][4];
    \\    threadgroup float raw[24], g[24], sums[4], dsc[3];
    \\    ulong r=group, d=p.n, off=r*d;
    \\    float sq=0;
    \\    for(ulong j=lane;j<d;j+=128) sq+=x[off+j]*x[off+j];
    \\    float inv=rsqrt(reduce(sq,tmp,lane)/float(d)+p.value);
    \\    if(lane==0) {
    \\        float hc_eps=as_type<float>(p.lo);
    \\        for(uint i=0;i<24;++i) {
    \\            raw[i]=proj[r*24+i]*inv;
    \\            float a=raw[i]*sc[min(i/4u,2u)]+base[i];
    \\            if(i>=8) hist[0][i-8]=a;
    \\        }
    \\        for(uint j=0;j<4;++j) {
    \\            float mx=max(max(hist[0][4*j],hist[0][4*j+1]),max(hist[0][4*j+2],hist[0][4*j+3]));
    \\            float s=0;
    \\            for(uint u=0;u<4;++u) { hist[0][4*j+u]=exp(hist[0][4*j+u]-mx); s+=hist[0][4*j+u]; }
    \\            float is=1.0f/s;
    \\            for(uint u=0;u<4;++u) hist[0][4*j+u]=hist[0][4*j+u]*is+hc_eps;
    \\        }
    \\        for(ulong s=1;s<p.k;++s) {
    \\            for(uint j=0;j<4;++j) denom[s][j]=hc_eps;
    \\            for(uint i=0;i<16;++i) denom[s][(s&1) ? (i&3) : (i>>2)]+=hist[s-1][i];
    \\            for(uint i=0;i<16;++i) hist[s][i]=hist[s-1][i]/denom[s][(s&1) ? (i&3) : (i>>2)];
    \\        }
    \\        for(uint i=0;i<24;++i) g[i]=dy[r*24+i];
    \\        for(uint j=0;j<4;++j) {
    \\            float pv=pre[4*r+j]-hc_eps;
    \\            g[j]=dpre[4*r+j]*pv*(1.0f-pv);
    \\            float yv=y[r*24+4+j];
    \\            g[4+j]*=yv*(1.0f-yv*0.5f);
    \\        }
    \\        for(ulong s=p.k-1;s>0;--s) {
    \\            for(uint j=0;j<4;++j) sums[j]=0;
    \\            for(uint i=0;i<16;++i) sums[(s&1) ? (i&3) : (i>>2)]+=hist[s][i]*g[8+i];
    \\            for(uint i=0;i<16;++i) {
    \\                uint j=(s&1) ? (i&3) : (i>>2);
    \\                g[8+i]=(g[8+i]-sums[j])/denom[s][j];
    \\            }
    \\        }
    \\        for(uint i=0;i<16;++i) hist[0][i]-=hc_eps;
    \\        for(uint j=0;j<4;++j) {
    \\            float sum=0;
    \\            for(uint u=0;u<4;++u) sum+=hist[0][4*j+u]*g[8+4*j+u];
    \\            for(uint u=0;u<4;++u) g[8+4*j+u]=(g[8+4*j+u]-sum)*hist[0][4*j+u];
    \\        }
    \\        float dr=0;
    \\        for(uint j=0;j<3;++j) dsc[j]=0;
    \\        for(uint i=0;i<24;++i) {
    \\            uint j=min(i/4u,2u);
    \\            partial[r*27+i]=g[i];
    \\            dsc[j]+=g[i]*raw[i];
    \\            float ds=g[i]*sc[j];
    \\            dproj[r*24+i]=ds*inv;
    \\            dr+=ds*raw[i];
    \\        }
    \\        for(uint j=0;j<3;++j) partial[r*27+24+j]=dsc[j];
    \\        tmp[0]=-dr*inv*inv/float(d);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float coeff=tmp[0];
    \\    for(ulong j=lane;j<d;j+=128) dx[off+j]+=x[off+j]*coeff;
    \\}
    \\kernel void mix_bwd_reduce(IN(0,partial), OUT(1,dbase), OUT(2,dsc), GRID) {
    \\    if(lane>=27) return;
    \\    float sum=0;
    \\    for(ulong r=0;r<p.rows;++r) sum+=partial[r*27+lane];
    \\    if(lane<24) dbase[lane]+=sum;
    \\    else dsc[lane-24]+=sum;
    \\}
    \\
    \\inline bool better_pick(float va, uint ia, float vb, uint ib) {
    \\    if(ib==0xFFFFFFFFu) return ia!=0xFFFFFFFFu;
    \\    if(ia==0xFFFFFFFFu) return false;
    \\    return (va > vb) || (va == vb && ia < ib);
    \\}
    \\kernel void router_fwd(IN(0,logits), IN(1,bias), device uint* ids [[buffer(2)]],
    \\                       OUT(3,scores_out), OUT(4,w_out), GRID) {
    \\    threadgroup float tmp_v[4];
    \\    threadgroup uint tmp_i[4];
    \\    threadgroup uint picked[64];
    \\    threadgroup float picked_sc[64];
    \\    ulong r=group, e=p.n, k=p.k;
    \\    device const float* row=logits+r*e;
    \\    uint sg=lane>>5, sg_l=lane&31;
    \\    for(uint u=0;u<k;++u) {
    \\        float bv=-INFINITY;
    \\        uint bi=0xFFFFFFFFu;
    \\        for(ulong j=lane;j<e;j+=128) {
    \\            uint jj=uint(j);
    \\            bool skip=false;
    \\            for(uint t=0;t<u;++t) if(picked[t]==jj) { skip=true; break; }
    \\            if(skip) continue;
    \\            float z=row[j];
    \\            float sc=sqrt(max(z,0.0f)+log1p_f32(exp(-abs(z))));
    \\            float bsc=sc+bias[j];
    \\            if(better_pick(bsc,jj,bv,bi)) { bv=bsc; bi=jj; }
    \\        }
    \\        for(ushort off=16;off>0;off>>=1) {
    \\            float ov=simd_shuffle_xor(bv,off);
    \\            uint oi=simd_shuffle_xor(bi,off);
    \\            if(better_pick(ov,oi,bv,bi)) { bv=ov; bi=oi; }
    \\        }
    \\        if(sg_l==0) { tmp_v[sg]=bv; tmp_i[sg]=bi; }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if(lane==0) {
    \\            float best_v=tmp_v[0]; uint best_i=tmp_i[0];
    \\            for(uint s=1;s<4;++s) if(better_pick(tmp_v[s],tmp_i[s],best_v,best_i)) { best_v=tmp_v[s]; best_i=tmp_i[s]; }
    \\            picked[u]=best_i;
    \\            float z=row[best_i];
    \\            picked_sc[u]=sqrt(max(z,0.0f)+log1p_f32(exp(-abs(z))));
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(lane==0) {
    \\        float sum=1e-20f;
    \\        for(uint u=0;u<k;++u) sum+=picked_sc[u];
    \\        for(uint u=0;u<k;++u) {
    \\            ids[r*k+u]=picked[u];
    \\            scores_out[r*k+u]=picked_sc[u];
    \\            w_out[r*k+u]=picked_sc[u]/sum*p.value;
    \\        }
    \\    }
    \\}
    \\kernel void router_bwd(IN(0,logits), device const uint* ids [[buffer(1)]], IN(2,scores),
    \\                       IN(3,w), IN(4,dw), OUT(5,dz), GRID) {
    \\    ulong r=group, e=p.n, k=p.k;
    \\    for(ulong j=lane;j<e;j+=128) dz[r*e+j]=0.0f;
    \\    threadgroup_barrier(mem_flags::mem_device);
    \\    if(lane!=0) return;
    \\    float sum=1e-20f, center=0.0f;
    \\    for(uint u=0;u<k;++u) {
    \\        sum+=scores[r*k+u];
    \\        center+=w[r*k+u]*dw[r*k+u];
    \\    }
    \\    for(uint u=0;u<k;++u) {
    \\        float s=scores[r*k+u];
    \\        if(s==0.0f) continue;
    \\        ulong j=r*e+ulong(ids[r*k+u]);
    \\        dz[j]=(p.value*dw[r*k+u]-center)/sum*sig(logits[j])/(2.0f*s);
    \\    }
    \\}
    \\
    \\kernel void gate_fwd(IN(0,x), IN(1,kv), IN(2,qk), OUT(3,y), GRID) {
    \\    threadgroup float tmp[4];
    \\    ulong i=group, d=p.n;
    \\    ulong tok=i/4, h=i%4;
    \\    ulong x_off=i*d, k_off=(tok*5+h)*d, v_off=(tok*5+4)*d, w_off=h*d;
    \\    float sq_x=0, sq_k=0, zr=0;
    \\    for(ulong j=lane;j<d;j+=128) {
    \\        float xv=x[x_off+j], kvv=kv[k_off+j];
    \\        sq_x+=xv*xv;
    \\        sq_k+=kvv*kvv;
    \\        zr+=xv*kvv*qk[w_off+j];
    \\    }
    \\    float df=float(d);
    \\    float a=rsqrt(reduce(sq_x,tmp,lane)/df+p.value);
    \\    float b=rsqrt(reduce(sq_k,tmp,lane)/df+p.value);
    \\    float s=a*b*rsqrt(df);
    \\    float z=reduce(zr,tmp,lane)*s;
    \\    float mag=sqrt(max(abs(z),1e-6f));
    \\    float g=sig(z<0 ? -mag : mag);
    \\    for(ulong j=lane;j<d;j+=128) {
    \\        float out_v=x[x_off+j]+kv[v_off+j]*g;
    \\        y[x_off+j]=p.flag ? bf16_to_f32(f32_to_bf16(out_v)) : out_v;
    \\    }
    \\}
    \\kernel void gate_bwd(IN(0,x), IN(1,kv), IN(2,qk), IN(3,dy), OUT(4,dx), OUT(5,dkv), GRID) {
    \\    threadgroup float tmp[4];
    \\    ulong tok=group, d=p.n;
    \\    float df=float(d);
    \\    ulong v_off=(tok*5+4)*d;
    \\    for(ulong h=0;h<4;++h) {
    \\        ulong i=tok*4+h;
    \\        ulong x_off=i*d, k_off=(tok*5+h)*d, w_off=h*d;
    \\        float sq_x=0, sq_k=0, zr=0, dv_dot=0;
    \\        for(ulong j=lane;j<d;j+=128) {
    \\            float xv=x[x_off+j], kvv=kv[k_off+j], dyv=dy[x_off+j], vv=kv[v_off+j];
    \\            sq_x+=xv*xv;
    \\            sq_k+=kvv*kvv;
    \\            zr+=xv*kvv*qk[w_off+j];
    \\            dv_dot+=dyv*vv;
    \\        }
    \\        float a=rsqrt(reduce(sq_x,tmp,lane)/df+p.value);
    \\        float b=rsqrt(reduce(sq_k,tmp,lane)/df+p.value);
    \\        float s=a*b*rsqrt(df);
    \\        float z=reduce(zr,tmp,lane)*s;
    \\        float gv_dot=reduce(dv_dot,tmp,lane);
    \\        float mag=sqrt(max(abs(z),1e-6f));
    \\        float g=sig(z<0 ? -mag : mag);
    \\        bool active=abs(z)>1e-6f;
    \\        float dz=active ? (gv_dot*g*(1.0f-g)*0.5f/mag) : 0.0f;
    \\        for(ulong j=lane;j<d;j+=128) {
    \\            float dyv=dy[x_off+j];
    \\            dkv[v_off+j]+=dyv*g;
    \\            if(active) {
    \\                float xv=x[x_off+j], kvv=kv[k_off+j], wv=qk[w_off+j];
    \\                dx[x_off+j]+=dyv+dz*(s*wv*kvv-z*a*a*xv/df);
    \\                dkv[k_off+j]+=dz*(s*wv*xv-z*b*b*kvv/df);
    \\            } else {
    \\                dx[x_off+j]+=dyv;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// Apple 8x8 float fragments hold two adjacent columns per lane.
    \\using Tile = simdgroup_float8x8;
    \\inline uint tile_row(uint tid) { return ((tid>>2)&4) + ((tid>>1)&3); }
    \\inline uint tile_col(uint tid) { return ((tid>>1)&4) + (tid&1)*2; }
    \\inline Tile zero_tile() { return make_filled_simdgroup_matrix<float,8,8>(0); }
    \\
    \\inline Tile heads_tile(device const float* x, ulong base, uint h, uint d,
    \\                       constant Params& p, uint tid) {
    \\    Tile a;
    \\    if (h+8<=p.groups && d+8<=p.n) {
    \\        simdgroup_load(a,x+(base+h)*p.n+d,p.n);
    \\    } else {
    \\        uint u=h+tile_row(tid), col=d+tile_col(tid);
    \\        for (uint i=0;i<2;i++)
    \\            a.thread_elements()[i]=(u<p.groups && col+i<p.n) ? x[(base+u)*p.n+col+i] : 0.f;
    \\    }
    \\    return a;
    \\}
    \\
    \\// A group spans 32 keys. Each SIMD group sums the head dimension for eight keys.
    \\kernel void dsa_index_scores(IN(0,q), IN(1,keys), IN(2,w), device const uchar* cand [[buffer(3)]],
    \\                             OUT(4,scores), GRID) {
    \\    uint tiles=(p.k+31)/32, r=group/tiles, j0=(group%tiles)*32;
    \\    ulong i=p.rows+r, limit=(i%p.length+1)/p.rot;
    \\    scores+=r*p.k;
    \\    if (j0>=limit) {
    \\        if (lane<32 && j0+lane<p.k) scores[j0+lane]=-INFINITY;
    \\        return;
    \\    }
    \\    uint sg=lane/32, t=lane%32, j=j0+8*sg;
    \\    threadgroup float tmp[4][64];
    \\    float sum=0;
    \\    for (uint h=0;h<p.groups;h+=8) {
    \\        Tile s=zero_tile();
    \\        for (uint d=0;d<p.n;d+=8) {
    \\            Tile a=heads_tile(q,r*p.groups,h,d,p,lane), b;
    \\            ulong batch=i/p.length*p.k;
    \\            if (j+8<=p.k && d+8<=p.n) {
    \\                simdgroup_load(b,keys+(batch+j)*p.n+d,p.n,ulong2(0),true);
    \\            } else {
    \\                uint col=d+tile_row(lane), key=j+tile_col(lane);
    \\                for (uint z=0;z<2;z++)
    \\                    b.thread_elements()[z]=(col<p.n && key+z<p.k) ? keys[(batch+key+z)*p.n+col] : 0.f;
    \\            }
    \\            simdgroup_multiply_accumulate(s,a,b,s);
    \\        }
    \\        simdgroup_store(s,tmp[sg],8);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (t<8) for (uint u=0;u<8 && h+u<p.groups;u++)
    \\            sum+=max(0.f,tmp[sg][u*8+t])*w[r*p.groups+h+u]*p.value;
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (t<8 && j+t<p.k)
    \\        scores[j+t]=(j+t<limit && (!p.flag || cand[ulong(r)*p.mask+(j+t)/p.mult])) ? sum : -INFINITY;
    \\}
    \\
    \\struct MqaShared {
    \\    float keys[8][512];
    \\    float score[4][64], dp[4][64], prob[64], ds[64];
    \\    float m[8], l[8], alpha[8], center[8];
    \\    bool valid[8];
    \\};
    \\
    \\struct KeyRef {
    \\    ulong offset;
    \\    bool sparse, valid;
    \\};
    \\
    \\inline KeyRef key_ref(constant Params& p, device const int* sel, uint r, uint win, uint j) {
    \\    ulong i=p.rows+r;
    \\    if (j<win) return {(i+1-win+j)*p.n,false,true};
    \\    int id=j-win<p.k ? sel[r*p.k+j-win] : -1;
    \\    return {(i/p.length*p.mask+ulong(max(0,id)))*p.n,true,id>=0};
    \\}
    \\
    \\inline float sum4(threadgroup float a[4][64], uint i) {
    \\    return (a[0][i]+a[1][i])+(a[2][i]+a[3][i]);
    \\}
    \\
    \\enum PassKind { Forward, QueryGrad, KeyGrad };
    \\
    \\// Four SIMD groups own interleaved 8-column slices. Only KeyGrad traverses all heads.
    \\template<PassKind mode>
    \\inline void mqa(constant Params& p, uint group, uint tid, threadgroup MqaShared& tg,
    \\                device const float* q, device const float* kv, device const float* ck,
    \\                device const int* sel, device const float* sink, device float* y, device float* lse,
    \\                device const float* dy, device float* centers, device float* dq,
    \\                device atomic<float>* dsink, device atomic<float>* dk, device atomic<float>* dc) {
    \\    constexpr bool back=mode!=Forward, keys=mode==KeyGrad;
    \\    uint blocks=(p.groups+7)/8, r=keys ? group : group/blocks, h0=keys ? 0 : 8*(group%blocks);
    \\    uint sg=tid/32, lane=tid%32, row=tile_row(tid), col=tile_col(tid);
    \\    ulong base=r*p.groups;
    \\    uint win=min(uint((p.rows+r)%p.length+1),p.mult);
    \\    Tile out[16], kt[16];
    \\    if (!keys) {
    \\        #pragma unroll
    \\        for (uint b=0;b<16;b++) out[b]=zero_tile();
    \\        if (!back && tid<8) {
    \\            tg.m[tid]=h0+tid<p.groups ? sink[h0+tid] : 0.f;
    \\            tg.l[tid]=1;
    \\        }
    \\        if (back) for (uint u=sg;u<8;u+=4) {
    \\            uint h=h0+u;
    \\            float x=0;
    \\            if (h<p.groups) for (uint d=lane;d<p.n;d+=32) {
    \\                ulong idx=(base+h)*p.n+d;
    \\                x+=dy[idx]*y[idx];
    \\            }
    \\            x=simd_sum(x);
    \\            if (!lane && h<p.groups) {
    \\                centers[base+h]=x;
    \\                tg.center[u]=x;
    \\                atomic_fetch_add_explicit(dsink+h,-exp(sink[h]-lse[base+h])*x,memory_order_relaxed);
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint j=0;j<win+p.k;j+=8) {
    \\        if (j>=win && !simd_any(lane<8 && key_ref(p,sel,r,win,j+lane).valid)) continue;
    \\        // Padding is zero for MMA and masked separately in softmax.
    \\        for (uint u=sg;u<8;u+=4) {
    \\            KeyRef key=key_ref(p,sel,r,win,j+u);
    \\            if (!lane) tg.valid[u]=key.valid;
    \\            for (uint d=lane;d<((p.n+7)&~7ul);d+=32)
    \\                tg.keys[u][d]=(key.valid && d<p.n) ? (key.sparse ? ck : kv)[key.offset+d] : 0.f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (keys) {
    \\            #pragma unroll
    \\            for (uint b=0;b<16;b++) {
    \\                uint d=sg*8+b*32;
    \\                out[b]=zero_tile();
    \\                if (d<p.n) simdgroup_load(kt[b],&tg.keys[0][d],512,ulong2(0),true);
    \\            }
    \\        }
    \\        for (uint h=h0;h<(keys ? p.groups : h0+8);h+=8) {
    \\            Tile s=zero_tile(), dp=zero_tile();
    \\            #pragma unroll
    \\            for (uint b=0;b<16;b++) {
    \\                uint d=sg*8+b*32;
    \\                if (d>=p.n) continue;
    \\                Tile k;
    \\                if (keys) k=kt[b];
    \\                else simdgroup_load(k,&tg.keys[0][d],512,ulong2(0),true);
    \\                Tile a=heads_tile(q,base,h,d,p,tid);
    \\                simdgroup_multiply_accumulate(s,a,k,s);
    \\                if (back) {
    \\                    Tile g=heads_tile(dy,base,h,d,p,tid);
    \\                    simdgroup_multiply_accumulate(dp,g,k,dp);
    \\                }
    \\            }
    \\            simdgroup_store(s,tg.score[sg],8);
    \\            if (back) simdgroup_store(dp,tg.dp[sg],8);
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            if (!back && tid<8) {
    \\                float mx=tg.m[tid], v[8];
    \\                for (uint u=0;u<8;u++) {
    \\                    v[u]=tg.valid[u] ? sum4(tg.score,8*tid+u)*p.value : -INFINITY;
    \\                    mx=max(mx,v[u]);
    \\                }
    \\                float scale=exp(tg.m[tid]-mx), l=tg.l[tid]*scale;
    \\                for (uint u=0;u<8;u++) {
    \\                    float e=exp(v[u]-mx);
    \\                    tg.prob[8*tid+u]=e;
    \\                    l+=e;
    \\                }
    \\                tg.m[tid]=mx;
    \\                tg.l[tid]=l;
    \\                tg.alpha[tid]=scale;
    \\            }
    \\            if (back && tid<64) {
    \\                uint u=tid/8;
    \\                float prob=0, ds=0;
    \\                if (h+u<p.groups && tg.valid[tid%8]) {
    \\                    ulong idx=base+h+u;
    \\                    prob=exp(sum4(tg.score,tid)*p.value-lse[idx]);
    \\                    ds=prob*(sum4(tg.dp,tid)-(keys ? centers[idx] : tg.center[u]))*p.value;
    \\                }
    \\                tg.prob[tid]=prob;
    \\                tg.ds[tid]=ds;
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            Tile weights, pt;
    \\            simdgroup_load(weights,back ? tg.ds : tg.prob,8,ulong2(0),keys);
    \\            if (keys) simdgroup_load(pt,tg.prob,8,ulong2(0),true);
    \\            #pragma unroll
    \\            for (uint b=0;b<16;b++) {
    \\                uint d=sg*8+b*32;
    \\                if (d>=p.n) continue;
    \\                Tile a;
    \\                if (keys) a=heads_tile(q,base,h,d,p,tid);
    \\                else simdgroup_load(a,&tg.keys[0][d],512);
    \\                if (!back) out[b].thread_elements()*=tg.alpha[row];
    \\                simdgroup_multiply_accumulate(out[b],weights,a,out[b]);
    \\                if (keys) {
    \\                    Tile g=heads_tile(dy,base,h,d,p,tid);
    \\                    simdgroup_multiply_accumulate(out[b],pt,g,out[b]);
    \\                }
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        if (keys) {
    \\            KeyRef key=key_ref(p,sel,r,win,j+row);
    \\
    \\            #pragma unroll
    \\            for (uint b=0;b<16;b++) {
    \\                uint d=sg*8+b*32+col;
    \\                for (uint z=0;key.valid && z<2 && d+z<p.n;z++)
    \\                    atomic_fetch_add_explicit((key.sparse ? dc : dk)+key.offset+d+z,
    \\                                              out[b].thread_elements()[z],memory_order_relaxed);
    \\            }
    \\        }
    \\    }
    \\    if (!keys && h0+row<p.groups) {
    \\        ulong idx=base+h0+row;
    \\        if (!back && sg==0 && !col) lse[idx]=tg.m[row]+log(tg.l[row]);
    \\        #pragma unroll
    \\        for (uint b=0;b<16;b++) {
    \\            uint d=sg*8+b*32+col;
    \\            for (uint z=0;z<2 && d+z<p.n;z++) {
    \\                float v=out[b].thread_elements()[z];
    \\                if (back) dq[idx*p.n+d+z]+=v;
    \\                else y[idx*p.n+d+z]=v/tg.l[row];
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\#define MQA_INPUT IN(0,q), IN(1,kv), IN(2,ck), device const int* sel [[buffer(3)]], IN(4,sink), OUT(5,y), OUT(6,lse)
    \\#define MQA_GRADS IN(7,dy), OUT(9,centers), OUT(10,dq), device atomic<float>* dsink [[buffer(11)]], device atomic<float>* dk [[buffer(12)]], device atomic<float>* dc [[buffer(13)]]
    \\kernel void mqa_attn_fwd(MQA_INPUT, GRID) {
    \\    threadgroup MqaShared tg;
    \\    mqa<Forward>(p,group,lane,tg,q,kv,ck,sel,sink,y,lse,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
    \\}
    \\kernel void mqa_attn_bwd_dq(MQA_INPUT, MQA_GRADS, GRID) {
    \\    threadgroup MqaShared tg;
    \\    mqa<QueryGrad>(p,group,lane,tg,q,kv,ck,sel,sink,y,lse,dy,centers,dq,dsink,dk,dc);
    \\}
    \\kernel void mqa_attn_bwd_dkv(MQA_INPUT, MQA_GRADS, GRID) {
    \\    threadgroup MqaShared tg;
    \\    mqa<KeyGrad>(p,group,lane,tg,q,kv,ck,sel,sink,y,lse,dy,centers,dq,dsink,dk,dc);
    \\}
    \\
    \\struct AdamwTensorDesc {
    \\    ulong offset;
    \\    ulong numel;
    \\    uint start_block;
    \\    uint end_block;
    \\    uint unit_idx;
    \\    float lr;
    \\};
    \\struct AdamwHyper {
    \\    uint n_descs;
    \\    uint _pad;
    \\    float beta1;
    \\    float beta2;
    \\    float one_minus_b1;
    \\    float one_minus_b2;
    \\    float eps;
    \\    float weight_decay;
    \\};
    \\inline uint adamw_find_desc(device const AdamwTensorDesc* descs, uint n_descs, uint grp) {
    \\    uint lo = 0u, hi = n_descs;
    \\    while (lo < hi) {
    \\        uint mid = (lo + hi) >> 1;
    \\        if (grp < descs[mid].end_block) hi = mid;
    \\        else lo = mid + 1u;
    \\    }
    \\    return lo;
    \\}
    \\kernel void adamw_check(
    \\    device const float* p_buf [[buffer(0)]],
    \\    device const float* g_buf [[buffer(1)]],
    \\    device const float* m_buf [[buffer(2)]],
    \\    device const float* v_buf [[buffer(3)]],
    \\    device const AdamwTensorDesc* descs [[buffer(4)]],
    \\    device atomic_uint* unit_bad [[buffer(5)]],
    \\    constant AdamwHyper& h [[buffer(6)]],
    \\    GRID) {
    \\    if (h.n_descs == 0u) return;
    \\    uint ti = adamw_find_desc(descs, h.n_descs, group);
    \\    if (ti >= h.n_descs) return;
    \\    AdamwTensorDesc d = descs[ti];
    \\    ulong base = ulong(group - d.start_block) * 512ul + ulong(lane);
    \\    float lr = d.lr;
    \\    float decay = 1.0f - lr * h.weight_decay;
    \\    uint bad = 0u;
    \\    for (ulong s = 0ul; s < 512ul; s += 128ul) {
    \\        ulong i = base + s;
    \\        if (i < d.numel) {
    \\            ulong idx = d.offset + i;
    \\            float xv = p_buf[idx];
    \\            float gv = g_buf[idx];
    \\            float mv = m_buf[idx];
    \\            float vv = v_buf[idx];
    \\            float gg = gv * gv;
    \\            bool ok = isfinite(gv) && isfinite(gg);
    \\            if (ok) {
    \\                float first = h.beta1 * mv + h.one_minus_b1 * gv;
    \\                float second = h.beta2 * vv + (h.one_minus_b2 * gv) * gv;
    \\                float nx = xv * decay - (lr * first) / (sqrt(second) + h.eps);
    \\                ok = isfinite(first) && isfinite(second) && isfinite(nx);
    \\            }
    \\            if (!ok) bad = 1u;
    \\        }
    \\    }
    \\    if (simd_any(bad != 0u) && (lane & 31u) == 0u) {
    \\        atomic_store_explicit(&unit_bad[d.unit_idx], 1u, memory_order_relaxed);
    \\    }
    \\}
    \\kernel void adamw_apply(
    \\    device float* p_buf [[buffer(0)]],
    \\    device const float* g_buf [[buffer(1)]],
    \\    device float* m_buf [[buffer(2)]],
    \\    device float* v_buf [[buffer(3)]],
    \\    device const AdamwTensorDesc* descs [[buffer(4)]],
    \\    device const uint* unit_bad [[buffer(5)]],
    \\    constant AdamwHyper& h [[buffer(6)]],
    \\    GRID) {
    \\    if (h.n_descs == 0u) return;
    \\    uint ti = adamw_find_desc(descs, h.n_descs, group);
    \\    if (ti >= h.n_descs) return;
    \\    AdamwTensorDesc d = descs[ti];
    \\    if (unit_bad[d.unit_idx] != 0u) return;
    \\    ulong base = ulong(group - d.start_block) * 512ul + ulong(lane);
    \\    float lr = d.lr;
    \\    float decay = 1.0f - lr * h.weight_decay;
    \\    for (ulong s = 0ul; s < 512ul; s += 128ul) {
    \\        ulong i = base + s;
    \\        if (i < d.numel) {
    \\            ulong idx = d.offset + i;
    \\            float xv = p_buf[idx];
    \\            float gv = g_buf[idx];
    \\            float mv = m_buf[idx];
    \\            float vv = v_buf[idx];
    \\            float first = h.beta1 * mv + h.one_minus_b1 * gv;
    \\            float second = h.beta2 * vv + (h.one_minus_b2 * gv) * gv;
    \\            float nx = xv * decay - (lr * first) / (sqrt(second) + h.eps);
    \\            m_buf[idx] = first;
    \\            v_buf[idx] = second;
    \\            p_buf[idx] = nx;
    \\        }
    \\    }
    \\}
;

test "tune_host: fold guards the stored half, including overflow and original zeros" {
    try Ops.checkFold(&.{ -1, 0, 1 }, &.{ -0x1p-24, -0.0, 65504 });
    try expectError(error.FoldNonFinite, Ops.checkFold(&.{1}, &.{65520}));
    try expectError(error.FoldSignOrZeroCorrupt, Ops.checkFold(&.{1}, &.{0x1p-25}));
    try expectError(error.FoldSignOrZeroCorrupt, Ops.checkFold(&.{0}, &.{1}));
    try expectError(error.FoldSignOrZeroCorrupt, Ops.checkFold(&.{1}, &.{-1}));
}

const testing = std.testing;

fn dot(a: []const f32, b: []const f32) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @as(f64, x) * y;
    return sum;
}

fn gradient(actual: f32, losses: [2]f64, step: f32) !void {
    const expected = (losses[1] - losses[0]) / (2 * @as(f64, step));
    try testing.expectApproxEqRel(expected, @as(f64, actual), 0.000999);
}

test "tune_host: full and sparse teacher KL gradients with nonunit seed and denominator" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const x = [_]f32{ 1000, 999, 1002 };
    for ([_]bool{ false, true }) |sparse| {
        var dx = x;
        const loss = try klProbe(&ops, &dx, sparse);
        try testing.expect(loss > 0);
        for (dx, 0..) |g, i| {
            var l: [2]f64 = undefined;
            for (0..2) |j| {
                var y = x;
                y[i] += if (j == 0) @as(f32, -0.0078125) else 0.0078125;
                l[j] = try klProbe(&ops, &y, sparse);
            }
            try gradient(g, l, 0.0078125);
        }
    }
}

fn klProbe(ops: *Ops, x: []f32, sparse: bool) !f64 {
    return 0.5 * (if (sparse) try ops.klTopKLossAndDLogits(x, &.{ -1, 1 }, &.{ 2, 0 }, 1, 3, 2, 2, 4) else try ops.klLossAndDLogits(x, &.{ 1, 2, -1 }, 1, 3, 2, 4));
}

test "tune_host: RMSNorm, saturation masks and inverse RoPE gradients" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    var x = [_]f32{ 0.5, -0.75, 2, -2 };
    var w = [_]f32{ 1.25, -0.5 };
    var up = [_]f32{ 2, 0.5, -0.5, -2 };
    const dy = [_]f32{ 1, -2, 1, 0.5 };
    var y: [4]f32 = undefined;
    var inv: [2]f32 = undefined;
    var dx: [4]f32 = undefined;
    var dw = [_]f32{ 0, 0 };
    var dg: [4]f32 = undefined;
    var du: [4]f32 = undefined;
    const c = [_]f32{ 0.6, 0.8 };
    const s = [_]f32{ 0.8, -0.6 };
    try ops.rmsNormFwd(&x, &w, &y, &inv, 2, 2, 0.125);
    try ops.rmsNormBwd(&x, &w, &inv, &dy, &dx, &dw, 2, 2);
    try ops.clampedSwigluBwd(&x, &up, &dy, &dg, &du, 1);
    try testing.expect(dg[2] == 0 and du[0] == 0 and du[3] == 0 and dg[3] != 0);
    var dr = dy;
    try ops.ropeRotate(&dr, &c, &s, 1, 2, 2, true);
    const h = 0.00390625;
    for ([_][]f32{ &x, &w, &x, &up, &x }, [_][]const f32{ &dx, &dw, &dg, &du, &dr }, 0..) |param, grad, kind| {
        for (param, grad) |*v, g| {
            const orig = v.*;
            var l: [2]f64 = undefined;
            for (0..2) |j| {
                v.* = orig + if (j == 0) @as(f32, -h) else h;
                switch (kind) {
                    0, 1 => try ops.rmsNormFwd(&x, &w, &y, &inv, 2, 2, 0.125),
                    2, 3 => try ops.clampedSwigluFwd(&x, &up, &y, 1),
                    else => {
                        y = x;
                        try ops.ropeRotate(&y, &c, &s, 1, 2, 2, false);
                    },
                }
                l[j] = dot(&y, &dy);
            }
            v.* = orig;
            try gradient(g, l, h);
        }
    }
    try ops.clampedSwigluBwd(&.{1}, &.{-1}, &.{1}, dg[0..1], du[0..1], 1);
    try testing.expect(dg[0] != 0 and du[0] != 0);
}

test "tune_host: group fold rounds once and differentiates kept and frozen experts" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const base = [_]f32{ 1, -2, 4, -1 };
    var delta = [_]f32{ 0.25, 0, 1, 1 };
    var scales = [_]f32{1.5};
    const grad = [_]f32{ 1, 2, -1, 1 };
    var dd: [4]f32 = undefined;
    var ds: [1]f32 = undefined;
    var out: [4]f32 = undefined;
    const f = Fold{ .base = &base, .delta = &delta, .scales = &scales, .keep = &.{ 1, 0 }, .ids = &.{ 0, 0 } };
    try ops.expertGradFold(f, &grad, &dd, &ds);
    const h = 0.015625;
    for ([_]*f32{ &delta[0], &delta[1], &delta[2], &scales[0] }, [_]f32{ dd[0], dd[1], dd[2], ds[0] }) |p, g| {
        const orig = p.*;
        var l: [2]f64 = undefined;
        for (0..2) |j| {
            p.* = orig + if (j == 0) @as(f32, -h) else h;
            try ops.foldGroupScales(f, &out);
            l[j] = dot(&out, &grad);
        }
        p.* = orig;
        try gradient(g, l, h);
    }
    delta[0] = 0.0004;
    try ops.foldGroupScales(f, &out);
    try testing.expectEqual(@as(f32, 1.5009765625), out[0]);
}

test "tune_host: STQ single and interleaved grouped NT gradients" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    for (1..3) |groups| {
        const n = groups * 128;
        const a = try testing.allocator.alloc(f32, n * 128);
        defer testing.allocator.free(a);
        @memset(a, 0);
        for (0..n) |i| a[i * 128 + (i + 1) % 128] = if (i < 128) 1 else -2;
        var x = @as([512]f32, @splat(0));
        var dy = x;
        var dx = x;
        var y = x;
        var z = x;
        var u = @as([256]f32, @splat(1));
        var v = @as([256]f32, @splat(0.75));
        var du = @as([256]f32, @splat(0));
        var dv = du;
        for (0..2 * n) |i| {
            x[i] = if (i % 2 == 0) 0.5 else 1;
            dy[i] = if (i >= n) 0.5 else 1;
        }
        if (groups == 1) {
            try ops.stqLinearFwd(x[0..256], a, u[0..128], v[0..128], y[0..256], z[0..256], 2, 128, 128);
            try ops.stqLinearBwd(x[0..256], z[0..256], a, u[0..128], v[0..128], dy[0..256], dx[0..256], du[0..128], dv[0..128], 2, 128, 128);
        } else {
            try ops.stqGroupedLinearFwd(&x, a, &u, &v, &y, &z, 2, groups, 128, 128);
            try ops.stqGroupedLinearBwd(&x, &z, a, &u, &v, &dy, &dx, &du, &dv, 2, groups, 128, 128);
        }
        const h = 0.125;
        for ([_]*f32{ &x[2 * n - 1], &u[n - 1], &v[n - 1] }, [_]f32{ dx[2 * n - 1], du[n - 1], dv[n - 1] }) |p, g| {
            const orig = p.*;
            var l: [2]f64 = undefined;
            for (0..2) |j| {
                p.* = orig + if (j == 0) @as(f32, -h) else h;
                try ops.stqGroupedLinearFwd(x[0 .. 2 * n], a, u[0..n], v[0..n], y[0 .. 2 * n], null, 2, groups, 128, 128);
                l[j] = dot(y[0 .. 2 * n], dy[0 .. 2 * n]);
            }
            p.* = orig;
            try gradient(g, l, h);
        }
    }
}

fn exactCases(ops: *Ops) !void {
    var x = [_]f32{ 448, 1.0625, 1.1875, -1.1875, 0x1p-10, 0x1.8p-9 };
    try ops.fp8Round(&x, 6);
    try testing.expectEqualSlices(f32, &.{ 448, 1, 1.25, -1.25, 0, 0x1p-8 }, &x);
    for ([_]bool{ true, false }) |use_e4| {
        var y = [_]f32{ 6, 0.25, 0.75, 1.25, 1.75, -2.5, 3.5, 5 };
        try ops.fp4Round(&y, 8, use_e4);
        try testing.expectEqualSlices(f32, &.{ 6, 0, 1, 1, 2, -2, 4, 4 }, &y);
    }
    var scaled = [_]f32{ 512, 0x1p-9, 448, 0x1p-9 };
    try ops.fp8Round(&scaled, 2);
    try testing.expectEqualSlices(f32, &.{ 512, 0, 448, 0x1p-9 }, &scaled);
    var power = [_]f32{ 4.5, 1.125 };
    var fraction = power;
    try ops.fp4Round(&power, 2, false);
    try ops.fp4Round(&fraction, 2, true);
    try testing.expectEqualSlices(f32, &.{ 4, 1 }, &power);
    try testing.expectEqualSlices(f32, &.{ 4.5, 1.125 }, &fraction);
    var out = [_]f32{ 3, 4, 5, 6 };
    var rows: [6]f32 = undefined;
    try ops.gatherRows(&out, &.{ 1, -1, 1 }, &rows, 2);
    try testing.expectEqualSlices(f32, &.{ 5, 6, 0, 0, 5, 6 }, &rows);
    rows[2] = 100;
    try ops.scatterAddRows(&rows, &.{ 1, -1, 1 }, &out, 2);
    try testing.expectEqualSlices(f32, &.{ 3, 4, 15, 18 }, &out);
    try testing.expectEqual(@as(f32, 4), ops.rescaledCotangent(&out, 100));
    try testing.expectEqualSlices(f32, &.{ 12, 16, 60, 72 }, &out);
    const lhs: [16 * 16]f16 = @splat(1);
    var rhs: [16 * 16]f16 = @splat(0);
    // Cancellation exposes any intermediate rounding of the accumulator to half.
    rhs[0] = 4096;
    rhs[16] = 1;
    rhs[32] = -4096;
    var product: [16 * 16]f32 = undefined;
    try ops.groupedGemmF16(&lhs, &rhs, &.{ 0, 16 }, &product, 16, 16, false);
    for (0..16) |r| try testing.expectEqual(@as(f32, 1), product[16 * r]);
    for ([_]bool{ false, true }) |nt| {
        var y: [4]f32 = undefined;
        try ops.groupedGemmF16(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 4, 0, 0, 0, 0, 2, 3, 4, 5 }, &.{ 0, 1, 1, 2 }, &y, 2, 2, nt);
        try testing.expectEqualSlices(f32, if (nt) &.{ 5, 11, 18, 32 } else &.{ 7, 10, 22, 29 }, &y);
    }
}

test "tune_host: half-even QAT, ragged GEMM, selection and cotangent" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    try exactCases(&ops);
}

test "tune_host: Metal 3.2 safe math offline compilation" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "tune.metal", .data = shader });
    const result = try std.process.run(testing.allocator, testing.io, .{
        .cwd = .{ .dir = tmp.dir },
        .argv = &.{ "xcrun", "metal", "-std=metal3.2", "-Werror", "-fno-fast-math", "-c", "tune.metal", "-o", "tune.air" },
    });
    defer testing.allocator.free(result.stdout);
    defer testing.allocator.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("{s}", .{result.stderr});
        return error.MetalCompile;
    }
}

fn decodeCases(ops: *Ops) !void {
    var packed_codes: [2 * 2 * 4 * 48]u16 = undefined;
    var pm: [2 * 2 * 4 * 48]u16 = undefined;
    for (&packed_codes, 0..) |*v, i| v.* = @truncate(i * 7919 + 157);
    for (0..2) |e| for (0..2) |i| for (0..4) |o| {
        const src = ((e * 2 + i) * 4 + o) * 48;
        const dst = (((e * 2 + o / 2) * 2 + i) * 2 + o % 2) * 48;
        @memcpy(pm[dst..][0..48], packed_codes[src..][0..48]);
    };
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    try expectError(error.InvalidRate, ops.decodePair1Inner(&.{}, &.{}, .{ .experts = 0, .it = 1, .ot = 2, .n = 32, .window = .w18 }));
    var expected: [16 * 256]f16 = undefined;
    var actual: [16 * 256]f16 = undefined;
    for ([_]fmt.Window{ .w16, .w18, .w15, .w16 }, 0..) |window, j| {
        const method = if (j < 2) &Ops.decodePair1Inner else &Ops.decodeSpec1Inner;
        var b = Bank{ .experts = 2, .it = 2, .ot = 4, .n = 48, .window = window };
        try method(&cpu, &packed_codes, &expected, b);
        b.order = .pair_major;
        try method(ops, &pm, &actual, b);
        try testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&actual));
        if (ops.ctx != null) {
            b.order = .pack;
            try method(ops, &packed_codes, &actual, b);
            try testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&actual));
        }
    }
}

test "tune_host: PAIR1 and SPEC1 pack and pair-major agree across banks" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    try decodeCases(&ops);
}

test "tune_host: identical logits, H128 self-adjoint and clamped cotangent" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const logits = [_]f32{ 1, 2, 0.5, -1 };
    var s = logits;
    try testing.expectEqual(@as(f64, 0), try ops.klLossAndDLogits(&s, &logits, 1, 4, 1, 1));
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &s);
    var x: [256]f32 = @splat(0);
    x[5] = 1;
    x[150] = -2;
    const orig = x;
    try ops.hadamard128(&x, 1, 256);
    try ops.hadamard128(&x, 1, 256);
    for (x, orig) |a, b| try testing.expectApproxEqAbs(b, a, 1e-6);
    var tiny = [_]f32{0x1p-126};
    try testing.expectEqual(@as(f32, 0x1p127), ops.rescaledCotangent(&tiny, 16));
    try testing.expectEqual(@as(f32, 2), tiny[0]);
}

fn parity(ops: *Ops, values: []f32) !void {
    const x = [_]f32{ 0.25, -2, 1.25, 3, -0.5, 1 };
    const dy = [_]f32{ 1, 2, 3, 1, -1, 0.5 };
    const w = [_]f32{ 1.25, 1, 0.5 };
    @memset(values, 0.25);
    for ([_]bool{ true, false }, 0..) |sparse, i| {
        const off = i * 4;
        @memcpy(values[off..][0..3], x[0..3]);
        values[off + 3] = @floatCast(try klProbe(ops, values[off..][0..3], sparse));
    }
    try ops.rmsNormFwd(&x, &w, values[8..14], values[14..16], 2, 3, 0.01);
    try ops.rmsNormBwd(&x, &w, values[14..16], &dy, values[16..22], values[22..25], 2, 3);
    try ops.clampedSwigluFwd(&x, &dy, values[25..31], 1);
    try ops.clampedSwigluBwd(&x, &dy, &x, values[31..37], values[37..43], 1);
    @memcpy(values[43..49], &x);
    try ops.ropeRotate(values[43..49], &.{ 0.8, 0.6 }, &.{ 0.6, -0.8 }, 1, 3, 2, false);
    const f = Fold{ .base = &x, .delta = &dy, .scales = &.{ 0.75, 1.5 }, .ids = &.{ 1, 0 }, .keep = &.{ 1, 0 } };
    try ops.foldGroupScales(f, values[49..55]);
    try ops.expertGradFold(f, &dy, values[55..61], values[61..63]);
    values[63 + 29] = 2;
    try ops.hadamard128(values[63..191], 1, 128);
}

fn linearParity(ops: *Ops, values: []f32) !void {
    const a = try testing.allocator.alloc(f32, 2 * 128 * 256);
    defer testing.allocator.free(a);
    @memset(a, 0);
    for (0..256) |i| a[i * 256 + (i * 3) % 256] = if (i < 128) 0.5 else -0.25;
    var x: [256]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 16;
    const u: [256]f32 = @splat(0.75);
    const v: [512]f32 = @splat(1.25);
    const y = values[0..512];
    const z = values[512..1024];
    @memset(values, 0.125);
    try ops.stqGroupedLinearFwd(&x, a, &u, &v, y, z, 1, 2, 128, 256);
    try ops.stqGroupedLinearBwd(&x, z, a, &u, &v, y, values[1024..1280], values[1280..1536], values[1536..2048], 1, 2, 128, 256);
}

test "tune_gpu: direct Metal primitive and grouped NT parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    try exactCases(&gpu);
    try decodeCases(&gpu);
    var a: [2048]f32 = undefined;
    var b: [2048]f32 = undefined;
    try parity(&cpu, &a);
    try parity(&gpu, &b);
    for (a[0..191], b[0..191]) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-5);
    try linearParity(&cpu, &a);
    try linearParity(&gpu, &b);
    for (a, b) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-5);
}

test "tune_host: nonfinite cotangents and QAT blocks stay visible" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const nan = std.math.nan(f32);
    for ([_]f32{ nan, std.math.inf(f32) }) |bad| {
        var grad = [_]f32{ 2, bad, 1 };
        try testing.expectEqual(@as(f32, 1), ops.rescaledCotangent(&grad, 16));
        try testing.expect(grad[0] == 2 and !std.math.isFinite(grad[1]));
    }
    for (0..3) |mode| {
        var x = [_]f32{ nan, 1, 2, 3 };
        if (mode == 0) try ops.fp8Round(&x, 2) else try ops.fp4Round(&x, 2, mode == 2);
        try testing.expect(std.math.isNan(x[0]) and std.math.isNan(x[1]) and std.math.isFinite(x[2]));
    }
}

test "tune_host: clamped SwiGLU retains NaN inputs" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const nan = std.math.nan(f32);
    const g = [_]f32{ nan, 1 };
    const u = [_]f32{ 1, nan };
    var y: [2]f32 = undefined;
    var dg: [2]f32 = undefined;
    var du: [2]f32 = undefined;
    try ops.clampedSwigluFwd(&g, &u, &y, 2);
    try ops.clampedSwigluBwd(&g, &u, &.{ 1, 1 }, &dg, &du, 2);
    for (y ++ dg ++ du) |v| try testing.expect(std.math.isNan(v));
}

test "tune_host: KL rejects nonfinite scaling before touching logits" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    var s = [_]f32{1};
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try expectError(error.ShapeMismatch, ops.klTopKLossAndDLogits(&s, &.{0}, null, 1, 1, 1, 1, bad));
        try expectError(error.ShapeMismatch, ops.klTopKLossAndDLogits(&s, &.{0}, null, 1, 1, 1, bad, 1));
    }
    try testing.expectEqual(@as(f32, 1), s[0]);
}

test "tune_host: narrow STQ single and grouped NT adjoints and scale gradients" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    var a = @as([2 * 128 * 128]f16, @splat(0));
    // Rotate the seven Walsh index bits so channel 1 maps to 2, not 64.
    for (0..256) |i| a[i * 128 + (i % 128 * 2) % 128 + (i % 128) / 64] = if (i < 128) 1 else -2;
    for (1..3) |groups| {
        const n = groups * 128;
        const i = n - 127;
        const j = n - 126;
        var x = @as([512]f32, @splat(0));
        var dy = x;
        var dx = x;
        var y = x;
        var z = x;
        var u = @as([256]f32, @splat(1.0001));
        var v = @as([256]f32, @splat(0.5001));
        var du = @as([256]f32, @splat(1));
        var dv = du;
        x[n + i] = 1;
        dy[n + j] = 2;
        if (groups == 1) {
            try ops.stqLinearF16Fwd(&x, &a, u[0..n], v[0..n], &y, &z, 2, 128, 128);
            try ops.stqLinearF16Bwd(&x, &z, &a, u[0..n], v[0..n], &dy, &dx, du[0..n], dv[0..n], 2, 128, 128);
        } else {
            try ops.stqGroupedLinearF16Fwd(&x, &a, &u, &v, &y, &z, 2, groups, 128, 128);
            try ops.stqGroupedLinearF16Bwd(&x, &z, &a, &u, &v, &dy, &dx, &du, &dv, 2, groups, 128, 128);
        }
        const expected: f32 = if (groups == 1) 0.9998932 else -1.9997864;
        try testing.expectApproxEqAbs(expected, z[n + j], 1e-6);
        try testing.expectEqual(z[n + j] * 0.5, y[n + j]);
        try testing.expectApproxEqAbs(expected, dx[n + i], 1e-6);
        try testing.expectEqual(@as(f32, 0), dx[i]);
        for ([_]*f32{ &x[n + i], &u[i], &v[j] }, [_]f32{ dx[n + i], du[i] - 1, dv[j] - 1 }) |p, d| {
            const orig = p.*;
            var losses: [2]f64 = undefined;
            for ([_]f32{ -0.5, 0.5 }, 0..) |delta, t| {
                p.* = orig + delta;
                try ops.stqGroupedLinearF16Fwd(&x, &a, u[0..n], v[0..n], &y, null, 2, groups, 128, 128);
                losses[t] = dot(&y, &dy);
            }
            p.* = orig;
            try gradient(d, losses, 0.5);
        }
    }
}

test "tune_host: dense GEMM orientations, accumulation and BF16 parity" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const a = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const b = [_]f32{ 1, -2, 3, 4, 5, 6 };
    const bt = [_]f32{ 1, 3, 5, -2, 4, 6 };
    var out = [_]f32{ 0, 0, 0, 0, 99 };
    for ([_]bool{ false, true }) |nt| {
        const w = if (nt) bt else b;
        try ops.gemmF32(&a, &w, &out, 2, 2, 3, false, nt, false);
        try testing.expectEqualSlices(f32, &.{ 22, 24, 49, 48, 99 }, &out);
        var bits: [6]u16 = undefined;
        for (&bits, w) |*u, v| u.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        @memset(out[0..4], 0);
        try ops.gemmBf16ToF32(&a, &bits, &out, 2, 2, 3, nt);
        try testing.expectEqualSlices(f32, &.{ 22, 24, 49, 48, 99 }, &out);
    }
    try ops.gemmF32(&.{ 1, 4, 2, 5, 3, 6 }, &b, &out, 2, 2, 3, true, false, true);
    try testing.expectEqualSlices(f32, &.{ 44, 48, 98, 96, 99 }, &out);
}

test "tune_host: GEMM NT and TN gradients match BF16 and FP32 forward differences" {
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    const dy = [_]f32{ 1, -2, 3, 4 };
    var a = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var b = [_]f32{ 1, -2, 3, 4, 5, 6 };
    var da: [6]f32 = undefined;
    var db: [6]f32 = undefined;
    try ops.gemmF32(&dy, &b, &da, 2, 3, 2, false, true, false);
    try ops.gemmF32(&a, &dy, &db, 3, 2, 2, true, false, false);
    for ([_]*f32{ &a[4], &b[3] }, [_]f32{ da[4], db[3] }, 0..) |v, d, i| {
        const orig = v.*;
        var losses: [2]f64 = undefined;
        for ([_]f32{ -0.125, 0.125 }, 0..) |delta, j| {
            v.* = orig + delta;
            var y: [4]f32 = undefined;
            if (i == 0) {
                try ops.gemmBf16ToF32(&a, &.{ 0x3f80, 0xc000, 0x4040, 0x4080, 0x40a0, 0x40c0 }, &y, 2, 2, 3, false);
            } else try ops.gemmF32(&a, &b, &y, 2, 2, 3, false, false, false);
            losses[j] = dot(&y, &dy);
        }
        v.* = orig;
        try gradient(d, losses, 0.125);
    }
}

fn fillProbe(x: []f32, seed: usize) void {
    for (x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 37 + i / 11 + seed) % 97)) - 48) / 128;
}

test "tune_host: sparseMqaAttnFwd/Bwd finite differences across batches" {
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    var q: [4 * 2 * 3]f32 = undefined;
    var kv: [6 * 3]f32 = undefined;
    var ckv: [4 * 3]f32 = undefined;
    var sink = [_]f32{ 0.1, -0.2 };
    var dy: [q.len]f32 = undefined;
    fillProbe(&q, 1);
    fillProbe(&kv, 17);
    fillProbe(&ckv, 31);
    fillProbe(&dy, 43);
    var sel = [_]i32{ 0, -1, 1, 1, -1, -1, 0, 1 };
    var y: [q.len]f32 = undefined;
    var lse: [8]f32 = undefined;
    for ([_]bool{ false, true }) |sparse| {
        const a = Mqa{ .q = &q, .kv = &kv, .ckv = if (sparse) &ckv else &.{}, .sink = &sink, .sel = if (sparse) &sel else &.{}, .dim = 3, .seq_len = 3, .row_offset = 1, .window = 2 };
        var dq = @as([q.len]f32, @splat(0.125));
        var dk = @as([kv.len]f32, @splat(0.125));
        var dc = @as([ckv.len]f32, @splat(0.125));
        var ds = @as([sink.len]f32, @splat(0.125));
        try cpu.sparseMqaAttnFwd(a, &y, &lse);
        try cpu.sparseMqaAttnBwd(a, &y, &dy, &lse, .{ .dq = &dq, .dkv = &dk, .dckv = if (sparse) &dc else &.{}, .dsink = &ds });
        for ([_][]f32{ &q, &kv, &ckv, &sink }, [_][]f32{ &dq, &dk, &dc, &ds }) |x, g| {
            for (x, g) |*v, grad| {
                const orig = v.*;
                const step = 0.004;
                v.* = orig - step;
                try cpu.sparseMqaAttnFwd(a, &y, &lse);
                const lo = dot(&y, &dy);
                v.* = orig + step;
                try cpu.sparseMqaAttnFwd(a, &y, &lse);
                try testing.expectApproxEqAbs((dot(&y, &dy) - lo) / (2 * step), @as(f64, grad - 0.125), 2e-5);
                v.* = orig;
            }
        }
        if (sparse) {
            sel[0] = 2;
            try expectError(error.IndexShapeMismatch, cpu.sparseMqaAttnFwd(a, &y, &lse));
        }
    }
}

fn indexProbe(ops: *Ops, comptime h: usize, comptime d: usize) !void {
    const len = 35;
    const rows = 2 * len;
    const qi = try testing.allocator.alloc(f32, rows * h * d);
    defer testing.allocator.free(qi);
    var keys: [rows * d]f32 = undefined;
    var w: [rows * h]f32 = undefined;
    fillProbe(qi, 7);
    fillProbe(&keys, 13);
    fillProbe(&w, 29);
    var cand: [rows * 9]bool = undefined;
    for (&cand, 0..) |*v, i| v.* = i % 3 != 1;
    var scores: [rows * len]f32 = undefined;
    for ([_]usize{ 1, 2 }) |ratio| {
        const n = len / ratio;
        const nb = (n + 3) / 4;
        for ([_]bool{ false, true }) |masked| {
            const start: usize = if (masked) 3 else 0;
            try ops.dsaIndexScores(.{
                .seq_len = len,
                .heads = h,
                .dim = d,
                .ratio = ratio,
                .block_width = 4,
                .scale = 0.03125,
                .row_offset = start,
            }, qi[start * h * d ..], keys[0 .. 2 * n * d], w[start * h ..], if (masked) cand[start * nb .. rows * nb] else &.{}, scores[start * n .. rows * n]);
            for (start..rows) |i| for (0..n) |j| {
                const s = scores[i * n + j];
                if (j >= (i % len + 1) / ratio or (masked and !cand[i * nb + j / 4])) {
                    try testing.expectEqual(-std.math.inf(f32), s);
                    continue;
                }
                var expected: f64 = 0;
                for (0..h) |u| expected += @max(0, dot(qi[(i * h + u) * d ..][0..d], keys[(i / len * n + j) * d ..][0..d])) * w[i * h + u] / 32;
                try testing.expectApproxEqAbs(expected, @as(f64, s), 2e-6);
            };
        }
    }
}

test "tune_host: dsaIndexScores causal and candidate masks" {
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    try indexProbe(&cpu, 3, 5);
}

test "tune_gpu: dsaIndexScores parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    try indexProbe(&gpu, 32, 128);
    try indexProbe(&gpu, 3, 5);
}

fn attentionParity(gpu: *Ops, rows: usize, h: usize, d: usize, window: usize, k: usize) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const q = try alloc.alloc(f32, rows * h * d);
    const kv = try alloc.alloc(f32, rows * d);
    const ck = try alloc.alloc(f32, if (k > 0) 2 * rows * d else 0);
    const sink = try alloc.alloc(f32, h);
    const dy = try alloc.alloc(f32, q.len);
    const sel = try alloc.alloc(i32, rows * k);
    for (sel, 0..) |*id, i| id.* = if (i % 5 == 0) -1 else @intCast((i / k + i % k / 2) % rows);
    fillProbe(q, 9);
    fillProbe(kv, 23);
    fillProbe(ck, 31);
    fillProbe(sink, 55);
    fillProbe(dy, 67);
    for (dy) |*v| v.* /= 8;
    const a = Mqa{ .q = q, .kv = kv, .ckv = ck, .sink = sink, .sel = sel, .seq_len = rows / 2, .window = window, .dim = d };
    var results: [2][6][]f32 = undefined;
    for (&results) |*out| {
        for (out, [_]usize{ q.len, rows * h, q.len, kv.len, ck.len, h }) |*buf, n| {
            buf.* = try alloc.alloc(f32, n);
            @memset(buf.*, 0.0625);
        }
    }
    // Run GPU while parallelizing large-H CPU MQA reference across head shards (MQA heads share KV/CKV linearly).
    if (h >= 16) {
        const n_workers: usize = @min(h, 16);
        const HeadJob = struct {
            h0: usize,
            hc: usize,
            rows: usize,
            h: usize,
            d: usize,
            window: usize,
            q: []const f32,
            kv: []const f32,
            ck: []const f32,
            sink: []const f32,
            dy: []const f32,
            sel: []const i32,
            out_y: []f32,
            out_lse: []f32,
            out_dq: []f32,
            out_dsink: []f32,
            dkv_loc: ?[]f32 = null,
            dckv_loc: ?[]f32 = null,
            err: ?anyerror = null,

            fn run(self: *@This()) void {
                var loc_arena = std.heap.ArenaAllocator.init(testing.allocator);
                defer loc_arena.deinit();
                const la = loc_arena.allocator();
                var cpu_loc = Ops.init(la, null) catch |e| {
                    self.err = e;
                    return;
                };
                defer cpu_loc.deinit();
                const q_sub = la.alloc(f32, self.rows * self.hc * self.d) catch |e| {
                    self.err = e;
                    return;
                };
                const dy_sub = la.alloc(f32, self.rows * self.hc * self.d) catch |e| {
                    self.err = e;
                    return;
                };
                for (0..self.rows) |r| {
                    const src_off = (r * self.h + self.h0) * self.d;
                    const dst_off = r * self.hc * self.d;
                    @memcpy(q_sub[dst_off..][0 .. self.hc * self.d], self.q[src_off..][0 .. self.hc * self.d]);
                    @memcpy(dy_sub[dst_off..][0 .. self.hc * self.d], self.dy[src_off..][0 .. self.hc * self.d]);
                }
                const y_sub = la.alloc(f32, q_sub.len) catch |e| {
                    self.err = e;
                    return;
                };
                const lse_sub = la.alloc(f32, self.rows * self.hc) catch |e| {
                    self.err = e;
                    return;
                };
                const dq_sub = la.alloc(f32, q_sub.len) catch |e| {
                    self.err = e;
                    return;
                };
                @memset(dq_sub, 0.0625);
                const dkv_sub = testing.allocator.alloc(f32, self.kv.len) catch |e| {
                    self.err = e;
                    return;
                };
                @memset(dkv_sub, 0);
                self.dkv_loc = dkv_sub;
                const dckv_sub = testing.allocator.alloc(f32, self.ck.len) catch |e| {
                    self.err = e;
                    return;
                };
                @memset(dckv_sub, 0);
                self.dckv_loc = dckv_sub;
                const dsink_sub = self.out_dsink[self.h0..][0..self.hc];
                const sub_mqa = Mqa{
                    .q = q_sub,
                    .kv = self.kv,
                    .ckv = self.ck,
                    .sink = self.sink[self.h0..][0..self.hc],
                    .sel = self.sel,
                    .seq_len = self.rows / 2,
                    .window = self.window,
                    .dim = self.d,
                };
                cpu_loc.sparseMqaAttnFwd(sub_mqa, y_sub, lse_sub) catch |e| {
                    self.err = e;
                    return;
                };
                cpu_loc.sparseMqaAttnBwd(sub_mqa, y_sub, dy_sub, lse_sub, .{
                    .dq = dq_sub,
                    .dkv = dkv_sub,
                    .dckv = dckv_sub,
                    .dsink = dsink_sub,
                }) catch |e| {
                    self.err = e;
                    return;
                };
                for (0..self.rows) |r| {
                    const dst_off = (r * self.h + self.h0) * self.d;
                    const src_off = r * self.hc * self.d;
                    @memcpy(self.out_y[dst_off..][0 .. self.hc * self.d], y_sub[src_off..][0 .. self.hc * self.d]);
                    @memcpy(self.out_dq[dst_off..][0 .. self.hc * self.d], dq_sub[src_off..][0 .. self.hc * self.d]);
                    @memcpy(self.out_lse[r * self.h + self.h0 ..][0..self.hc], lse_sub[r * self.hc ..][0..self.hc]);
                }
            }
        };
        var jobs: [16]HeadJob = undefined;
        var n_jobs: usize = 0;
        for (0..n_workers) |wi| {
            const h0 = wi * h / n_workers;
            const h1 = (wi + 1) * h / n_workers;
            if (h0 == h1) continue;
            jobs[n_jobs] = .{
                .h0 = h0,
                .hc = h1 - h0,
                .rows = rows,
                .h = h,
                .d = d,
                .window = window,
                .q = q,
                .kv = kv,
                .ck = ck,
                .sink = sink,
                .dy = dy,
                .sel = sel,
                .out_y = results[0][0],
                .out_lse = results[0][1],
                .out_dq = results[0][2],
                .out_dsink = results[0][5],
            };
            n_jobs += 1;
        }
        defer for (jobs[0..n_jobs]) |*j| {
            if (j.dkv_loc) |b| testing.allocator.free(b);
            if (j.dckv_loc) |b| testing.allocator.free(b);
        };
        var threads: [16]std.Thread = undefined;
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        for (0..n_jobs) |ji| {
            threads[spawned] = std.Thread.spawn(.{}, HeadJob.run, .{&jobs[ji]}) catch {
                jobs[ji].run();
                continue;
            };
            spawned += 1;
        }
        try gpu.sparseMqaAttnFwd(a, results[1][0], results[1][1]);
        try gpu.sparseMqaAttnBwd(a, results[1][0], dy, results[1][1], .{ .dq = results[1][2], .dkv = results[1][3], .dckv = results[1][4], .dsink = results[1][5] });
        for (threads[0..spawned]) |th| th.join();
        spawned = 0;
        for (jobs[0..n_jobs]) |*j| {
            if (j.err) |e| return e;
            for (results[0][3], j.dkv_loc.?) |*dst, v| dst.* += v;
            for (results[0][4], j.dckv_loc.?) |*dst, v| dst.* += v;
        }
    } else {
        var cpu = try Ops.init(alloc, null);
        defer cpu.deinit();
        for ([_]*Ops{ &cpu, gpu }, &results) |ops, *out| {
            try ops.sparseMqaAttnFwd(a, out[0], out[1]);
            try ops.sparseMqaAttnBwd(a, out[0], dy, out[1], .{ .dq = out[2], .dkv = out[3], .dckv = out[4], .dsink = out[5] });
        }
    }
    const tol: f32 = if (gpu.ctx) |ctx| (if (tune_nax.available(ctx)) 2e-3 else 3e-5) else 3e-5;
    for (results[0], results[1]) |ref, got| for (ref, got) |x, v| {
        try testing.expectApproxEqAbs(x, v, tol * (1 + @abs(x)));
    };
}

test "tune_gpu: sparseMqaAttnFwd/Bwd parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    try attentionParity(&gpu, 20, 2, 8, 9, 0);
    try attentionParity(&gpu, 22, 3, 16, 7, 6);
    try attentionParity(&gpu, 16, 9, 13, 4, 7);
    try attentionParity(&gpu, 514, 64, 512, 7, 2);
}

test "tune_host: sparseMqaAttnFwd counts duplicate keys and resets the window at sequence boundaries" {
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    const a = Mqa{
        .q = &.{ 0, 0 },
        .kv = &.{ 1, 3, 7, 9 },
        .ckv = &.{ 4, 20 },
        .sel = &.{ 0, 0, -1, 0 },
        .sink = &.{0},
        .seq_len = 2,
        .window = 2,
        .row_offset = 1,
        .dim = 1,
    };
    var y: [2]f32 = undefined;
    var lse: [2]f32 = undefined;
    try cpu.sparseMqaAttnFwd(a, &y, &lse);
    try testing.expectApproxEqAbs(@as(f32, 12.0 / 5.0), y[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 9), y[1], 1e-6);
    try testing.expectApproxEqAbs(@log(@as(f32, 5)), lse[0], 1e-6);
    try testing.expectApproxEqAbs(@log(@as(f32, 3)), lse[1], 1e-6);
}

fn fillCodes(words: []u16, seed: usize) void {
    for (words, 0..) |*v, i| v.* = @truncate(i * 7919 + seed * 313 + 157);
}

fn gemmEdgeParity(gpu: *Ops, cpu: *Ops) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // Covering set hitting every edge M (1,7,16,17,32,33,64,65), N (16,64,65,128), and K (3,32,128)
    // across every 16x64 / 32x64 / 64x64 tile-tier transition and all 8 (ta, tb, add) + 2 bf16 modes.
    const shapes = [_][3]usize{
        .{ 1, 16, 3 },   .{ 1, 65, 32 },  .{ 1, 128, 128 },
        .{ 7, 64, 3 },   .{ 7, 65, 128 }, .{ 16, 16, 32 },
        .{ 16, 64, 128 }, .{ 17, 16, 3 }, .{ 17, 65, 32 },
        .{ 17, 128, 128 }, .{ 32, 64, 3 }, .{ 32, 128, 32 },
        .{ 33, 16, 128 }, .{ 33, 64, 32 }, .{ 33, 65, 3 },
        .{ 64, 16, 32 }, .{ 64, 65, 128 }, .{ 64, 128, 3 },
        .{ 65, 16, 3 },  .{ 65, 64, 128 }, .{ 65, 65, 32 },
        .{ 65, 128, 128 },
    };
    for (shapes) |sh| {
        const m = sh[0];
        const n = sh[1];
        const k = sh[2];
        const a = try alloc.alloc(f32, m * k);
        const b = try alloc.alloc(f32, k * n);
        const b_bf = try alloc.alloc(u16, k * n);
        const ref = try alloc.alloc(f32, m * n);
        const got = try alloc.alloc(f32, m * n);
        fillProbe(a, m * 17 + k);
        fillProbe(b, n * 31 + k);
        for (b_bf, b) |*dst, v| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        for ([_]bool{ false, true }) |ta| for ([_]bool{ false, true }) |tb| for ([_]bool{ false, true }) |add| {
            @memset(ref, 0.25);
            @memset(got, 0.25);
            try cpu.gemmF32(a, b, ref, m, n, k, ta, tb, add);
            try gpu.gemmF32(a, b, got, m, n, k, ta, tb, add);
            for (ref, got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-4 * (1 + @abs(e)));
        };
        for ([_]bool{ false, true }) |tb| {
            try cpu.gemmBf16ToF32(a, b_bf, ref, m, n, k, tb);
            try gpu.gemmBf16ToF32(a, b_bf, got, m, n, k, tb);
            for (ref, got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-4 * (1 + @abs(e)));
        }
    }
    // Ragged GEMM across height <= 16, 16 < height <= 32, and height > 32 (including empty expert).
    const cases = [_][]const u32{
        &.{ 0, 1, 1, 7, 16 }, // height = 9 (16x64 path)
        &.{ 0, 5, 29, 29, 41 }, // height = 24 (32x64 path)
        &.{ 0, 65, 65, 82 }, // height = 65 (64x64 path)
    };
    for (cases) |starts| {
        const e = starts.len - 1;
        const total = starts[e];
        for ([_]usize{ 32, 128 }) |k| for ([_]usize{ 16, 65, 128 }) |n| {
            const x_f32 = try alloc.alloc(f32, total * k);
            const a_f32 = try alloc.alloc(f32, e * k * n);
            const x_h = try alloc.alloc(f16, total * k);
            const a_h = try alloc.alloc(f16, e * k * n);
            fillProbe(x_f32, total + k);
            fillProbe(a_f32, e + n);
            for (x_h, x_f32) |*d, v| d.* = @floatCast(v);
            for (a_h, a_f32) |*d, v| d.* = @floatCast(v);
            const ref = try alloc.alloc(f32, total * n);
            const got = try alloc.alloc(f32, total * n);
            for ([_]bool{ false, true }) |nt| {
                try cpu.groupedGemmF16(x_h, a_h, starts, ref, k, n, nt);
                try gpu.groupedGemmF16(x_h, a_h, starts, got, k, n, nt);
                for (ref, got) |ex, g| try testing.expectApproxEqAbs(ex, g, 2e-4 * (1 + @abs(ex)));
            }
        };
    }
}

fn stqCodesParity(ops: *Ops, ref_ops: *Ops, use_bound: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const d: usize = 128;
    const h: usize = 128;
    const n_words: usize = 48;
    for ([_]usize{ 1, 2 }) |groups| {
        const rows: usize = 17;
        const bank = Bank{ .experts = groups, .it = d / 16, .ot = h / 16, .n = n_words, .order = .pair_major, .window = .w16 };
        const words = try alloc.alloc(u16, groups * bank.it * bank.ot * n_words);
        fillCodes(words, groups * 11);
        var bound: ?Bound = null;
        var owned_buf: ?metal.Buffer = null;
        defer if (owned_buf) |b| ops.ctx.?.releaseTracked(b, std.mem.sliceAsBytes(words).len);
        if (use_bound and ops.ctx != null) {
            const bytes = std.mem.sliceAsBytes(words);
            const mb = try ops.ctx.?.allocArenaTracked(bytes.len);
            @memcpy(mb.bytes()[0..bytes.len], bytes);
            owned_buf = mb;
            bound = .{ .buffer = mb, .offset = 0 };
        }
        const codes = Codes{ .words = words, .bank = bank, .codebook = .pair1, .bound = bound };
        const a_f16 = try alloc.alloc(f16, groups * d * h);
        try ref_ops.decodePair1Inner(words, a_f16, bank);

        const x = try alloc.alloc(f32, rows * groups * d);
        const dy = try alloc.alloc(f32, rows * groups * h);
        const su = try alloc.alloc(f32, groups * d);
        const sv = try alloc.alloc(f32, groups * h);
        fillProbe(x, 3);
        fillProbe(dy, 7);
        for (su, 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i % 7)) * 0.125;
        for (sv, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i % 5)) * 0.125;

        const y_ref = try alloc.alloc(f32, rows * groups * h);
        const z_ref = try alloc.alloc(f32, rows * groups * h);
        const dx_ref = try alloc.alloc(f32, rows * groups * d);
        const du_ref = try alloc.alloc(f32, groups * d);
        const dv_ref = try alloc.alloc(f32, groups * h);
        @memset(du_ref, 0.25);
        @memset(dv_ref, -0.125);
        try ref_ops.stqGroupedLinearF16Fwd(x, a_f16, su, sv, y_ref, z_ref, rows, groups, d, h);
        try ref_ops.stqGroupedLinearF16Bwd(x, z_ref, a_f16, su, sv, dy, dx_ref, du_ref, dv_ref, rows, groups, d, h);

        const y_got = try alloc.alloc(f32, rows * groups * h);
        const z_got = try alloc.alloc(f32, rows * groups * h);
        const dx_got = try alloc.alloc(f32, rows * groups * d);
        const du_got = try alloc.alloc(f32, groups * d);
        const dv_got = try alloc.alloc(f32, groups * h);
        @memset(du_got, 0.25);
        @memset(dv_got, -0.125);
        try ops.stqLinearCodesFwd(x, codes, su, sv, y_got, z_got, rows, groups, d, h);
        try ops.stqLinearCodesBwd(x, z_got, codes, su, sv, dy, dx_got, du_got, dv_got, rows, groups, d, h);

        for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-3 * (1 + @abs(e)));
        for (z_ref, z_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-3 * (1 + @abs(e)));
        for (dx_ref, dx_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-3 * (1 + @abs(e)));
        for (du_ref, du_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-3 * (1 + @abs(e)));
        for (dv_ref, dv_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-3 * (1 + @abs(e)));
    }
}

fn raggedMlpParity(ops: *Ops, ref_ops: *Ops, with_gpu_io: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const d: usize = 128;
    const h: usize = 128;
    const n_words: usize = 48;
    const starts = [_]u32{ 0, 3, 3, 21 }; // 3 experts (middle empty), height=18 (>16 -> 32x64 path)
    const e = starts.len - 1;
    const rows: usize = starts[e];

    const bank_gh = Bank{ .experts = e, .it = d / 16, .ot = h / 16, .n = n_words, .order = .pair_major, .window = .w16 };
    const bank_dn = Bank{ .experts = e, .it = h / 16, .ot = d / 16, .n = n_words, .order = .pair_major, .window = .w16 };
    const w_gate = try alloc.alloc(u16, e * bank_gh.it * bank_gh.ot * n_words);
    const w_up = try alloc.alloc(u16, e * bank_gh.it * bank_gh.ot * n_words);
    const w_down = try alloc.alloc(u16, e * bank_dn.it * bank_dn.ot * n_words);
    fillCodes(w_gate, 1);
    fillCodes(w_up, 2);
    fillCodes(w_down, 3);

    const su_g = try alloc.alloc(f32, e * d);
    const sv_g = try alloc.alloc(f32, e * h);
    const su_u = try alloc.alloc(f32, e * d);
    const sv_u = try alloc.alloc(f32, e * h);
    const su_d = try alloc.alloc(f32, e * h);
    const sv_d = try alloc.alloc(f32, e * d);
    for ([_][]f32{ su_g, sv_g, su_u, sv_u, su_d, sv_d }, 0..) |s, k| {
        for (s, 0..) |*v, i| v.* = @floatCast(@as(f16, @floatCast(0.25 + @as(f32, @floatFromInt((i + k) % 5)) * 0.0625)));
    }

    const banks = RaggedMlpBanks{
        .gate = .{ .words = w_gate, .bank = bank_gh, .codebook = .pair1 },
        .up = .{ .words = w_up, .bank = bank_gh, .codebook = .pair1 },
        .down = .{ .words = w_down, .bank = bank_dn, .codebook = .pair1 },
        .su_gate = su_g,
        .sv_gate = sv_g,
        .su_up = su_u,
        .sv_up = sv_u,
        .su_down = su_d,
        .sv_down = sv_d,
        .in_dim = d,
        .inter_dim = h,
        .swiglu_limit = 7.0,
    };

    const n_tokens: usize = 12;
    const x_full = try alloc.alloc(f32, n_tokens * d);
    const dy_full = try alloc.alloc(f32, n_tokens * d);
    fillProbe(x_full, 13);
    fillProbe(dy_full, 29);
    var sel: [rows]i32 = undefined;
    var rw: [rows]f32 = undefined;
    for (0..rows) |r| {
        sel[r] = @intCast((r * 5) % n_tokens); // deliberate duplicate tokens across rows
        rw[r] = 0.2 + @as(f32, @floatFromInt(r % 7)) * 0.1;
    }

    // Reference CPU run via gather -> stqRaggedMlpFwd/Bwd -> scatter
    const x_rows = try alloc.alloc(f32, rows * d);
    const dy_rows = try alloc.alloc(f32, rows * d);
    const y_rows_ref = try alloc.alloc(f32, rows * d);
    const dx_rows_ref = try alloc.alloc(f32, rows * d);
    try ref_ops.gatherRows(x_full, &sel, x_rows, d);
    try ref_ops.gatherRows(dy_full, &sel, dy_rows, d);

    const ref_g = RaggedMlpGrads{
        .d_route_w_out = try alloc.alloc(f32, rows),
        .d_su_gate = try alloc.alloc(f32, e * d),
        .d_sv_gate = try alloc.alloc(f32, e * h),
        .d_su_up = try alloc.alloc(f32, e * d),
        .d_sv_up = try alloc.alloc(f32, e * h),
        .d_su_down = try alloc.alloc(f32, e * h),
        .d_sv_down = try alloc.alloc(f32, e * d),
    };
    for ([_][]f32{ ref_g.d_su_gate, ref_g.d_sv_gate, ref_g.d_su_up, ref_g.d_sv_up, ref_g.d_su_down, ref_g.d_sv_down }) |buf| @memset(buf, 0);
    try ref_ops.stqRaggedMlpFwd(x_rows, &rw, &starts, banks, y_rows_ref, null);
    try ref_ops.stqRaggedMlpBwd(x_rows, &rw, &starts, banks, dy_rows, dx_rows_ref, ref_g, null);

    const y_full_ref = try alloc.alloc(f32, n_tokens * d);
    const dx_full_ref = try alloc.alloc(f32, n_tokens * d);
    @memset(y_full_ref, 0.5);
    @memset(dx_full_ref, -0.25);
    try ref_ops.scatterAddRows(y_rows_ref, &sel, y_full_ref, d);
    try ref_ops.scatterAddRows(dx_rows_ref, &sel, dx_full_ref, d);

    const got_g = RaggedMlpGrads{
        .d_route_w_out = try alloc.alloc(f32, rows),
        .d_su_gate = try alloc.alloc(f32, e * d),
        .d_sv_gate = try alloc.alloc(f32, e * h),
        .d_su_up = try alloc.alloc(f32, e * d),
        .d_sv_up = try alloc.alloc(f32, e * h),
        .d_su_down = try alloc.alloc(f32, e * h),
        .d_sv_down = try alloc.alloc(f32, e * d),
    };
    for ([_][]f32{ got_g.d_su_gate, got_g.d_sv_gate, got_g.d_su_up, got_g.d_sv_up, got_g.d_su_down, got_g.d_sv_down }) |buf| @memset(buf, 0);

    if (with_gpu_io and ops.ctx != null) {
        const ctx = ops.ctx.?;
        const bytes = n_tokens * d * @sizeOf(f32);
        const bx = try ctx.acquirePooled(bytes);
        defer ctx.releasePooled(bx);
        const by = try ctx.acquirePooled(bytes);
        defer ctx.releasePooled(by);
        const bdy = try ctx.acquirePooled(bytes);
        defer ctx.releasePooled(bdy);
        const bdx = try ctx.acquirePooled(bytes);
        defer ctx.releasePooled(bdx);
        const y_init = try alloc.alloc(f32, n_tokens * d);
        const dx_init = try alloc.alloc(f32, n_tokens * d);
        @memset(y_init, 0.5);
        @memset(dx_init, -0.25);
        @memcpy(bx.buf.bytes()[0..bytes], std.mem.sliceAsBytes(x_full));
        @memcpy(by.buf.bytes()[0..bytes], std.mem.sliceAsBytes(y_init));
        @memcpy(bdy.buf.bytes()[0..bytes], std.mem.sliceAsBytes(dy_full));
        @memcpy(bdx.buf.bytes()[0..bytes], std.mem.sliceAsBytes(dx_init));

        // Build compact active CSR
        var tok_slot: [n_tokens]u32 = @splat(std.math.maxInt(u32));
        var active: [n_tokens]u32 = undefined;
        var csr_starts: [n_tokens + 1]u32 = undefined;
        var csr_idx: [rows]u32 = undefined;
        var na: usize = 0;
        for (sel) |id| {
            const tok: usize = @intCast(id);
            if (tok_slot[tok] == std.math.maxInt(u32)) {
                tok_slot[tok] = @intCast(na);
                active[na] = @intCast(tok);
                csr_starts[na] = 0;
                na += 1;
            }
            csr_starts[tok_slot[tok]] += 1;
        }
        for (1..na) |u| csr_starts[u] += csr_starts[u - 1];
        csr_starts[na] = if (na > 0) csr_starts[na - 1] else 0;
        var ri: usize = rows;
        while (ri > 0) {
            ri -= 1;
            const u = tok_slot[@intCast(sel[ri])];
            csr_starts[u] -= 1;
            csr_idx[csr_starts[u]] = @intCast(ri);
        }

        const io = RaggedMlpIO{
            .x_full = .{ .buffer = bx.buf, .offset = 0 },
            .y_full = .{ .buffer = by.buf, .offset = 0 },
            .dy_full = .{ .buffer = bdy.buf, .offset = 0 },
            .dx_full = .{ .buffer = bdx.buf, .offset = 0 },
            .sel = &sel,
            .active_tokens = active[0..na],
            .csr_starts = csr_starts[0 .. na + 1],
            .csr_indices = &csr_idx,
        };
        try ops.stqRaggedMlpFwd(&.{}, &rw, &starts, banks, &.{}, io);
        try ops.stqRaggedMlpBwd(&.{}, &rw, &starts, banks, &.{}, &.{}, got_g, io);
        const y_got_full = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(by.buf.bytes()[0..bytes])));
        const dx_got_full = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bdx.buf.bytes()[0..bytes])));
        for (y_full_ref, y_got_full) |ex, g| try testing.expectApproxEqAbs(ex, g, 4e-4 * (1 + @abs(ex)));
        for (dx_full_ref, dx_got_full) |ex, g| try testing.expectApproxEqAbs(ex, g, 4e-4 * (1 + @abs(ex)));
    } else {
        const y_got = try alloc.alloc(f32, rows * d);
        const dx_got = try alloc.alloc(f32, rows * d);
        try ops.stqRaggedMlpFwd(x_rows, &rw, &starts, banks, y_got, null);
        try ops.stqRaggedMlpBwd(x_rows, &rw, &starts, banks, dy_rows, dx_got, got_g, null);
        for (y_rows_ref, y_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 4e-4 * (1 + @abs(ex)));
        for (dx_rows_ref, dx_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 4e-4 * (1 + @abs(ex)));
    }
    for (ref_g.d_route_w_out, got_g.d_route_w_out) |ex, g| try testing.expectApproxEqAbs(ex, g, 4e-4 * (1 + @abs(ex)));
    for ([_][]const f32{ ref_g.d_su_gate, ref_g.d_sv_gate, ref_g.d_su_up, ref_g.d_sv_up, ref_g.d_su_down, ref_g.d_sv_down }, [_][]const f32{ got_g.d_su_gate, got_g.d_sv_gate, got_g.d_su_up, got_g.d_sv_up, got_g.d_su_down, got_g.d_sv_down }) |r, g| {
        for (r, g) |ex, gv| try testing.expectApproxEqAbs(ex, gv, 5e-4 * (1 + @abs(ex)));
    }
}

fn headKlParity(ops: *Ops, ref_ops: *Ops, use_bound: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    for ([_]struct { rows: usize, d: usize, v: usize }{
        .{ .rows = 5, .d = 128, .v = 256 },
        .{ .rows = 19, .d = 256, .v = 128 }, // vocab < in_dim edge case
    }) |shape| {
        const x = try alloc.alloc(f32, shape.rows * shape.d);
        const top = try alloc.alloc(f32, shape.rows * shape.d);
        const su = try alloc.alloc(f32, shape.d);
        const sv = try alloc.alloc(f32, shape.v);
        const a_f32 = try alloc.alloc(f32, shape.d * shape.v);
        const a_f16 = try alloc.alloc(f16, shape.d * shape.v);
        const t_f32 = try alloc.alloc(f32, shape.v * shape.d);
        const t_bf16 = try alloc.alloc(u16, shape.v * shape.d);
        fillProbe(x, 5);
        fillProbe(top, 11);
        fillProbe(a_f32, 19);
        fillProbe(t_f32, 23);
        for (a_f16, a_f32) |*dst, v| dst.* = @floatCast(v);
        for (t_bf16, t_f32) |*dst, v| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        for (su, 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i % 7)) * 0.0625;
        for (sv, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i % 5)) * 0.0625;

        var head_bound: ?Bound = null;
        var teacher_bound: ?Bound = null;
        var hb_owned: ?metal.Buffer = null;
        var tb_owned: ?metal.Buffer = null;
        defer if (hb_owned) |b| ops.ctx.?.releaseTracked(b, std.mem.sliceAsBytes(a_f16).len);
        defer if (tb_owned) |b| ops.ctx.?.releaseTracked(b, std.mem.sliceAsBytes(t_bf16).len);
        if (use_bound and ops.ctx != null) {
            const h_bytes = std.mem.sliceAsBytes(a_f16);
            const hb = try ops.ctx.?.allocArenaTracked(h_bytes.len);
            @memcpy(hb.bytes()[0..h_bytes.len], h_bytes);
            hb_owned = hb;
            head_bound = .{ .buffer = hb, .offset = 0 };
            const t_bytes = std.mem.sliceAsBytes(t_bf16);
            const tb = try ops.ctx.?.allocArenaTracked(t_bytes.len);
            @memcpy(tb.bytes()[0..t_bytes.len], t_bytes);
            tb_owned = tb;
            teacher_bound = .{ .buffer = tb, .offset = 0 };
        }

        // Eval-only (grads = null)
        const loss_eval_ref = try ref_ops.stqHeadKlStep(x, a_f16, null, su, sv, top, t_bf16, null, shape.rows, shape.d, shape.v, 10.0, 10.0, null);
        const loss_eval_got = try ops.stqHeadKlStep(x, a_f16, head_bound, su, sv, top, t_bf16, teacher_bound, shape.rows, shape.d, shape.v, 10.0, 10.0, null);
        try testing.expectApproxEqAbs(loss_eval_ref, loss_eval_got, 2e-4 * (1 + @abs(loss_eval_ref)));

        // Full fwd + bwd vs unfused reference
        const dx_ref = try alloc.alloc(f32, shape.rows * shape.d);
        const du_ref = try alloc.alloc(f32, shape.d);
        const dv_ref = try alloc.alloc(f32, shape.v);
        @memset(du_ref, 0.125);
        @memset(dv_ref, -0.25);
        const loss_ref = try ref_ops.stqHeadKlStep(x, a_f16, null, su, sv, top, t_bf16, null, shape.rows, shape.d, shape.v, 10.0, 10.0, .{ .dx_out = dx_ref, .d_suh_accum = du_ref, .d_svh_accum = dv_ref });

        const dx_got = try alloc.alloc(f32, shape.rows * shape.d);
        const du_got = try alloc.alloc(f32, shape.d);
        const dv_got = try alloc.alloc(f32, shape.v);
        @memset(du_got, 0.125);
        @memset(dv_got, -0.25);
        const loss_got = try ops.stqHeadKlStep(x, a_f16, head_bound, su, sv, top, t_bf16, teacher_bound, shape.rows, shape.d, shape.v, 10.0, 10.0, .{ .dx_out = dx_got, .d_suh_accum = du_got, .d_svh_accum = dv_got });

        try testing.expectApproxEqAbs(loss_ref, loss_got, 2e-4 * (1 + @abs(loss_ref)));
        for (dx_ref, dx_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 3e-4 * (1 + @abs(ex)));
        for (du_ref, du_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 3e-4 * (1 + @abs(ex)));
        for (dv_ref, dv_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 3e-4 * (1 + @abs(ex)));
    }
}

test "tune_host: fused STQ codes linear, ragged MLP, and head KL parity and finite differences" {
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    try stqCodesParity(&cpu, &cpu, false);
    try raggedMlpParity(&cpu, &cpu, false);
    try headKlParity(&cpu, &cpu, false);

    // Finite-difference check on stqRaggedMlpBwd route weights and input activations
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const d: usize = 128;
    const h: usize = 128;
    const n_words: usize = 48;
    const starts = [_]u32{ 0, 2, 4 };
    const bank = Bank{ .experts = 2, .it = d / 16, .ot = h / 16, .n = n_words, .order = .pair_major, .window = .w16 };
    const w_gate = try alloc.alloc(u16, 2 * bank.it * bank.ot * n_words);
    const w_up = try alloc.alloc(u16, 2 * bank.it * bank.ot * n_words);
    const w_down = try alloc.alloc(u16, 2 * bank.it * bank.ot * n_words);
    fillCodes(w_gate, 10);
    fillCodes(w_up, 20);
    fillCodes(w_down, 30);
    const su: [2 * d]f32 = @splat(0.5);
    const sv: [2 * h]f32 = @splat(0.5);
    const banks = RaggedMlpBanks{
        .gate = .{ .words = w_gate, .bank = bank, .codebook = .pair1 },
        .up = .{ .words = w_up, .bank = bank, .codebook = .pair1 },
        .down = .{ .words = w_down, .bank = bank, .codebook = .pair1 },
        .su_gate = &su,
        .sv_gate = &sv,
        .su_up = &su,
        .sv_up = &sv,
        .su_down = &sv,
        .sv_down = &su,
        .in_dim = d,
        .inter_dim = h,
        .swiglu_limit = 10.0,
    };
    const x = try alloc.alloc(f32, 4 * d);
    const dy = try alloc.alloc(f32, 4 * d);
    const y = try alloc.alloc(f32, 4 * d);
    const dx = try alloc.alloc(f32, 4 * d);
    fillProbe(x, 7);
    fillProbe(dy, 13);
    var rw = [_]f32{ 0.4, 0.7, 0.3, 0.9 };
    var drw = [_]f32{ 0, 0, 0, 0 };
    var z_su: [2 * d]f32 = @splat(0);
    var z_sv: [2 * h]f32 = @splat(0);
    var z_su2: [2 * d]f32 = @splat(0);
    var z_sv2: [2 * h]f32 = @splat(0);
    var z_su3: [2 * h]f32 = @splat(0);
    var z_sv3: [2 * d]f32 = @splat(0);
    try cpu.stqRaggedMlpBwd(x, &rw, &starts, banks, dy, dx, .{
        .d_route_w_out = &drw,
        .d_su_gate = &z_su,
        .d_sv_gate = &z_sv,
        .d_su_up = &z_su2,
        .d_sv_up = &z_sv2,
        .d_su_down = &z_su3,
        .d_sv_down = &z_sv3,
    }, null);
    for (0..rw.len) |r| {
        const orig = rw[r];
        const eps: f32 = 0.5;
        var losses: [2]f64 = undefined;
        for ([_]f32{ -eps, eps }, 0..) |delta, j| {
            rw[r] = orig + delta;
            try cpu.stqRaggedMlpFwd(x, &rw, &starts, banks, y, null);
            losses[j] = dot(y, dy);
        }
        rw[r] = orig;
        const fd = (losses[1] - losses[0]) / (2 * @as(f64, eps));
        try testing.expectApproxEqAbs(fd, @as(f64, drw[r]), 2e-3 * (1 + @abs(fd)));
    }
}

test "tune_gpu: tiled 64x64/32x64/16x64 GEMMs, fused STQ codes, ragged MLP, and head KL parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    try gemmEdgeParity(&gpu, &cpu);
    try stqCodesParity(&gpu, &cpu, false);
    try stqCodesParity(&gpu, &cpu, true);
    try raggedMlpParity(&gpu, &cpu, false);
    try raggedMlpParity(&gpu, &cpu, true);
    try headKlParity(&gpu, &cpu, false);
    try headKlParity(&gpu, &cpu, true);
}

fn wave3OpsParity(ops: *Ops, ref_ops: *Ops, alloc: std.mem.Allocator) !void {
    // 1. roundBf16, bf16Pack, bf16Unpack, axpyF32, scaleF32
    const special = [_]f32{
        0.0,
        -0.0,
        1.0,
        @bitCast(@as(u32, 0x3F80_8000)), // tie to even -> 0x3F80_0000
        @bitCast(@as(u32, 0x3F81_8000)), // tie to odd -> 0x3F82_0000
        @bitCast(@as(u32, 0x3F80_8001)), // above tie -> 0x3F81_0000
        -3.14159265,
        1e-38,
        @bitCast(@as(u32, 0x7FC0_0001)), // qNaN
        @bitCast(@as(u32, 0x7F80_0001)), // sNaN -> quietened
        std.math.inf(f32),
        -std.math.inf(f32),
    };
    const r_ref = try alloc.alloc(f32, special.len);
    const r_got = try alloc.alloc(f32, special.len);
    const p_ref = try alloc.alloc(u16, special.len);
    const p_got = try alloc.alloc(u16, special.len);
    const u_ref = try alloc.alloc(f32, special.len);
    const u_got = try alloc.alloc(f32, special.len);
    @memcpy(r_ref, &special);
    @memcpy(r_got, &special);
    try ref_ops.roundBf16(r_ref);
    try ops.roundBf16(r_got);
    try ref_ops.bf16Pack(&special, p_ref);
    try ops.bf16Pack(&special, p_got);
    try ref_ops.bf16Unpack(p_ref, u_ref);
    try ops.bf16Unpack(p_got, u_got);
    for (p_ref, p_got) |e, g| try testing.expectEqual(e, g);
    for (r_ref, r_got) |e, g| try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
    for (u_ref, u_got) |e, g| try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
    try testing.expectEqual(@as(u16, 0x3F80), p_got[3]);
    try testing.expectEqual(@as(u16, 0x3F82), p_got[4]);
    try testing.expectEqual(@as(u16, 0x3F81), p_got[5]);
    try testing.expect((p_got[9] & 0x0040) != 0);

    const n_vec: usize = 313;
    const ax_x = try alloc.alloc(f32, n_vec);
    const ax_ref = try alloc.alloc(f32, n_vec);
    const ax_got = try alloc.alloc(f32, n_vec);
    fillProbe(ax_x, 41);
    fillProbe(ax_ref, 43);
    @memcpy(ax_got, ax_ref);
    try ref_ops.axpyF32(ax_ref, ax_x, -0.375);
    try ops.axpyF32(ax_got, ax_x, -0.375);
    for (ax_ref, ax_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-6 * (1 + @abs(e)));
    try ref_ops.scaleF32(ax_ref, 1.25);
    try ops.scaleF32(ax_got, 1.25);
    for (ax_ref, ax_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-6 * (1 + @abs(e)));

    // 2. collapseFwd/Bwd & expandFwd/Bwd
    const rows: usize = 7;
    const dim: usize = 192;
    const x4 = try alloc.alloc(f32, rows * 4 * dim);
    const pre = try alloc.alloc(f32, rows * 4);
    const mix = try alloc.alloc(f32, rows * 24);
    const dy1 = try alloc.alloc(f32, rows * dim);
    const dout4 = try alloc.alloc(f32, rows * 4 * dim);
    fillProbe(x4, 1);
    fillProbe(pre, 2);
    fillProbe(mix, 3);
    fillProbe(dy1, 4);
    fillProbe(dout4, 5);

    for ([_]bool{ false, true }) |rb| {
        const y_ref = try alloc.alloc(f32, rows * dim);
        const y_got = try alloc.alloc(f32, rows * dim);
        try ref_ops.collapseFwd(x4, pre, y_ref, rows, dim, rb);
        try ops.collapseFwd(x4, pre, y_got, rows, dim, rb);
        for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, if (rb) 1e-2 * (1 + @abs(e)) else 1e-5 * (1 + @abs(e)));

        const o_ref = try alloc.alloc(f32, rows * 4 * dim);
        const o_got = try alloc.alloc(f32, rows * 4 * dim);
        try ref_ops.expandFwd(x4, dy1, mix, o_ref, rows, dim, rb);
        try ops.expandFwd(x4, dy1, mix, o_got, rows, dim, rb);
        for (o_ref, o_got) |e, g| try testing.expectApproxEqAbs(e, g, if (rb) 1e-2 * (1 + @abs(e)) else 1e-5 * (1 + @abs(e)));
    }

    const dx_ref = try alloc.alloc(f32, rows * 4 * dim);
    const dx_got = try alloc.alloc(f32, rows * 4 * dim);
    const dpre_ref = try alloc.alloc(f32, rows * 4);
    const dpre_got = try alloc.alloc(f32, rows * 4);
    @memset(dx_ref, 0.25);
    @memset(dx_got, 0.25);
    @memset(dpre_ref, -0.5);
    @memset(dpre_got, -0.5);
    try ref_ops.collapseBwd(x4, pre, dy1, dx_ref, dpre_ref, rows, dim);
    try ops.collapseBwd(x4, pre, dy1, dx_got, dpre_got, rows, dim);
    for (dx_ref, dx_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    for (dpre_ref, dpre_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));

    const edx_ref = try alloc.alloc(f32, rows * 4 * dim);
    const edx_got = try alloc.alloc(f32, rows * 4 * dim);
    const edy_ref = try alloc.alloc(f32, rows * dim);
    const edy_got = try alloc.alloc(f32, rows * dim);
    const dmix_ref = try alloc.alloc(f32, rows * 24);
    const dmix_got = try alloc.alloc(f32, rows * 24);
    @memset(edx_ref, 0.125);
    @memset(edx_got, 0.125);
    @memset(edy_ref, -0.25);
    @memset(edy_got, -0.25);
    @memset(dmix_ref, 0.5);
    @memset(dmix_got, 0.5);
    try ref_ops.expandBwd(x4, dy1, mix, dout4, edx_ref, edy_ref, dmix_ref, rows, dim);
    try ops.expandBwd(x4, dy1, mix, dout4, edx_got, edy_got, dmix_got, rows, dim);
    for (edx_ref, edx_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    for (edy_ref, edy_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    for (dmix_ref, dmix_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));

    // 3. mixFwd / mixBwd
    const m_dim: usize = 256;
    const mx = try alloc.alloc(f32, rows * m_dim);
    const proj = try alloc.alloc(f32, rows * 24);
    const sc = try alloc.alloc(f32, 3);
    const base = try alloc.alloc(f32, 24);
    const mdy = try alloc.alloc(f32, rows * 24);
    const mdpre = try alloc.alloc(f32, rows * 4);
    fillProbe(mx, 11);
    fillProbe(proj, 12);
    sc[0] = 0.7;
    sc[1] = 1.1;
    sc[2] = 0.4;
    fillProbe(base, 13);
    fillProbe(mdy, 14);
    fillProbe(mdpre, 15);
    for ([_]usize{ 4, 20 }) |hc_iters| {
        const my_ref = try alloc.alloc(f32, rows * 24);
        const my_got = try alloc.alloc(f32, rows * 24);
        const mpre_ref = try alloc.alloc(f32, rows * 4);
        const mpre_got = try alloc.alloc(f32, rows * 4);
        try ref_ops.mixFwd(mx, proj, sc, base, my_ref, mpre_ref, rows, m_dim, hc_iters, 1e-6, 1e-4);
        try ops.mixFwd(mx, proj, sc, base, my_got, mpre_got, rows, m_dim, hc_iters, 1e-6, 1e-4);
        for (my_ref, my_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));
        for (mpre_ref, mpre_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));

        const mdx_ref = try alloc.alloc(f32, rows * m_dim);
        const mdx_got = try alloc.alloc(f32, rows * m_dim);
        const dproj_ref = try alloc.alloc(f32, rows * 24);
        const dproj_got = try alloc.alloc(f32, rows * 24);
        const dbase_ref = try alloc.alloc(f32, 24);
        const dbase_got = try alloc.alloc(f32, 24);
        const dsc_ref = try alloc.alloc(f32, 3);
        const dsc_got = try alloc.alloc(f32, 3);
        @memset(mdx_ref, 0.25);
        @memset(mdx_got, 0.25);
        @memset(dbase_ref, -0.125);
        @memset(dbase_got, -0.125);
        @memset(dsc_ref, 0.5);
        @memset(dsc_got, 0.5);
        try ref_ops.mixBwd(mx, proj, sc, base, my_ref, mpre_ref, mdy, mdpre, mdx_ref, dproj_ref, dsc_ref, dbase_ref, rows, m_dim, hc_iters, 1e-6, 1e-4);
        try ops.mixBwd(mx, proj, sc, base, my_got, mpre_got, mdy, mdpre, mdx_got, dproj_got, dsc_got, dbase_got, rows, m_dim, hc_iters, 1e-6, 1e-4);
        for (mdx_ref, mdx_got) |e, g| try testing.expectApproxEqAbs(e, g, 5e-5 * (1 + @abs(e)));
        for (dproj_ref, dproj_got) |e, g| try testing.expectApproxEqAbs(e, g, 5e-5 * (1 + @abs(e)));
        for (dbase_ref, dbase_got) |e, g| try testing.expectApproxEqAbs(e, g, 5e-5 * (1 + @abs(e)));
        for (dsc_ref, dsc_got) |e, g| try testing.expectApproxEqAbs(e, g, 5e-5 * (1 + @abs(e)));
    }

    // 4. routerFwd / routerBwd (with explicit tie-breaking check)
    const r_rows: usize = 5;
    const n_exp: usize = 160;
    const top_k: usize = 6;
    const r_logits = try alloc.alloc(f32, r_rows * n_exp);
    const r_bias = try alloc.alloc(f32, n_exp);
    fillProbe(r_logits, 21);
    fillProbe(r_bias, 22);
    // Force exact tie on row 0 between experts 3 and 130 (lower ID 3 must win first).
    r_logits[3] = 5.0;
    r_logits[130] = 5.0;
    r_bias[3] = 2.0;
    r_bias[130] = 2.0;
    const ids_ref = try alloc.alloc(u32, r_rows * top_k);
    const ids_got = try alloc.alloc(u32, r_rows * top_k);
    const sc_ref = try alloc.alloc(f32, r_rows * top_k);
    const sc_got = try alloc.alloc(f32, r_rows * top_k);
    const rw_ref = try alloc.alloc(f32, r_rows * top_k);
    const rw_got = try alloc.alloc(f32, r_rows * top_k);
    try ref_ops.routerFwd(r_logits, r_bias, ids_ref, sc_ref, rw_ref, r_rows, n_exp, top_k, 2.5);
    try ops.routerFwd(r_logits, r_bias, ids_got, sc_got, rw_got, r_rows, n_exp, top_k, 2.5);
    try testing.expectEqual(@as(u32, 3), ids_got[0]);
    try testing.expectEqual(@as(u32, 130), ids_got[1]);
    for (ids_ref, ids_got) |e, g| try testing.expectEqual(e, g);
    for (sc_ref, sc_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    for (rw_ref, rw_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));

    const r_dw = try alloc.alloc(f32, r_rows * top_k);
    const dz_ref = try alloc.alloc(f32, r_rows * n_exp);
    const dz_got = try alloc.alloc(f32, r_rows * n_exp);
    fillProbe(r_dw, 23);
    try ref_ops.routerBwd(r_logits, ids_ref, sc_ref, rw_ref, r_dw, dz_ref, r_rows, n_exp, top_k, 2.5);
    try ops.routerBwd(r_logits, ids_got, sc_got, rw_got, r_dw, dz_got, r_rows, n_exp, top_k, 2.5);
    for (dz_ref, dz_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));

    // 5. gateFwd / gateBwd
    const g_tokens: usize = 6;
    const g_dim: usize = 160;
    const gx = try alloc.alloc(f32, g_tokens * 4 * g_dim);
    const gkv = try alloc.alloc(f32, g_tokens * 5 * g_dim);
    const gqk = try alloc.alloc(f32, 4 * g_dim);
    const gdy = try alloc.alloc(f32, g_tokens * 4 * g_dim);
    fillProbe(gx, 31);
    fillProbe(gkv, 32);
    fillProbe(gqk, 33);
    fillProbe(gdy, 34);
    // Force head 2 of token 0 to have |z| == 0 (< 1e-6 clamp path).
    @memset(gkv[2 * g_dim .. 3 * g_dim], 0);
    for ([_]bool{ false, true }) |rb| {
        const gy_ref = try alloc.alloc(f32, g_tokens * 4 * g_dim);
        const gy_got = try alloc.alloc(f32, g_tokens * 4 * g_dim);
        try ref_ops.gateFwd(gx, gkv, gqk, gy_ref, g_tokens, g_dim, 1e-6, rb);
        try ops.gateFwd(gx, gkv, gqk, gy_got, g_tokens, g_dim, 1e-6, rb);
        for (gy_ref, gy_got) |e, g| try testing.expectApproxEqAbs(e, g, if (rb) 1e-2 * (1 + @abs(e)) else 1e-5 * (1 + @abs(e)));
    }
    const gdx_ref = try alloc.alloc(f32, g_tokens * 4 * g_dim);
    const gdx_got = try alloc.alloc(f32, g_tokens * 4 * g_dim);
    const gdkv_ref = try alloc.alloc(f32, g_tokens * 5 * g_dim);
    const gdkv_got = try alloc.alloc(f32, g_tokens * 5 * g_dim);
    @memset(gdx_ref, 0.25);
    @memset(gdx_got, 0.25);
    @memset(gdkv_ref, -0.125);
    @memset(gdkv_got, -0.125);
    try ref_ops.gateBwd(gx, gkv, gqk, gdy, gdx_ref, gdkv_ref, g_tokens, g_dim, 1e-6);
    try ops.gateBwd(gx, gkv, gqk, gdy, gdx_got, gdkv_got, g_tokens, g_dim, 1e-6);
    for (gdx_ref, gdx_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));
    for (gdkv_ref, gdkv_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));

    // 6. Non-contiguous expert_ids in stqRaggedMlpFwd / stqRaggedMlpBwd (selecting experts [0, 2] out of 3)
    const d_exp: usize = 128;
    const h_exp: usize = 128;
    const nw: usize = 48;
    const bank_full = Bank{ .experts = 3, .it = d_exp / 16, .ot = h_exp / 16, .n = nw, .order = .pair_major, .window = .w16 };
    const bank_sub = Bank{ .experts = 2, .it = d_exp / 16, .ot = h_exp / 16, .n = nw, .order = .pair_major, .window = .w16 };
    const exp_words = bank_full.it * bank_full.ot * nw;
    const wg_full = try alloc.alloc(u16, 3 * exp_words);
    const wu_full = try alloc.alloc(u16, 3 * exp_words);
    const wd_full = try alloc.alloc(u16, 3 * exp_words);
    fillCodes(wg_full, 101);
    fillCodes(wu_full, 102);
    fillCodes(wd_full, 103);
    const wg_sub = try alloc.alloc(u16, 2 * exp_words);
    const wu_sub = try alloc.alloc(u16, 2 * exp_words);
    const wd_sub = try alloc.alloc(u16, 2 * exp_words);
    @memcpy(wg_sub[0..exp_words], wg_full[0..exp_words]);
    @memcpy(wg_sub[exp_words .. 2 * exp_words], wg_full[2 * exp_words .. 3 * exp_words]);
    @memcpy(wu_sub[0..exp_words], wu_full[0..exp_words]);
    @memcpy(wu_sub[exp_words .. 2 * exp_words], wu_full[2 * exp_words .. 3 * exp_words]);
    @memcpy(wd_sub[0..exp_words], wd_full[0..exp_words]);
    @memcpy(wd_sub[exp_words .. 2 * exp_words], wd_full[2 * exp_words .. 3 * exp_words]);

    const su_2 = try alloc.alloc(f32, 2 * d_exp);
    const sv_2 = try alloc.alloc(f32, 2 * h_exp);
    for (su_2, 0..) |*v, i| v.* = 0.25 + @as(f32, @floatFromInt(i % 5)) * 0.0625;
    for (sv_2, 0..) |*v, i| v.* = 0.375 + @as(f32, @floatFromInt(i % 7)) * 0.0625;
    const eids = try alloc.alloc(u32, 2);
    eids[0] = 0;
    eids[1] = 2;
    const estarts = try alloc.alloc(u32, 3);
    estarts[0] = 0;
    estarts[1] = 5;
    estarts[2] = 19;
    const ex_x = try alloc.alloc(f32, 19 * d_exp);
    const ex_dy = try alloc.alloc(f32, 19 * d_exp);
    const ex_rw = try alloc.alloc(f32, 19);
    fillProbe(ex_x, 51);
    fillProbe(ex_dy, 52);
    for (ex_rw, 0..) |*v, i| v.* = 0.2 + @as(f32, @floatFromInt(i % 6)) * 0.1;

    const banks_ref = RaggedMlpBanks{
        .gate = .{ .words = wg_sub, .bank = bank_sub, .codebook = .pair1 },
        .up = .{ .words = wu_sub, .bank = bank_sub, .codebook = .pair1 },
        .down = .{ .words = wd_sub, .bank = bank_sub, .codebook = .pair1 },
        .su_gate = su_2,
        .sv_gate = sv_2,
        .su_up = su_2,
        .sv_up = sv_2,
        .su_down = sv_2,
        .sv_down = su_2,
        .in_dim = d_exp,
        .inter_dim = h_exp,
        .swiglu_limit = 7.0,
    };
    const banks_idx = RaggedMlpBanks{
        .gate = .{ .words = wg_full, .bank = bank_sub, .codebook = .pair1, .expert_ids = eids },
        .up = .{ .words = wu_full, .bank = bank_sub, .codebook = .pair1, .expert_ids = eids },
        .down = .{ .words = wd_full, .bank = bank_sub, .codebook = .pair1, .expert_ids = eids },
        .su_gate = su_2,
        .sv_gate = sv_2,
        .su_up = su_2,
        .sv_up = sv_2,
        .su_down = sv_2,
        .sv_down = su_2,
        .in_dim = d_exp,
        .inter_dim = h_exp,
        .swiglu_limit = 7.0,
    };
    const ey_ref = try alloc.alloc(f32, 19 * d_exp);
    const ey_got = try alloc.alloc(f32, 19 * d_exp);
    const edx2_ref = try alloc.alloc(f32, 19 * d_exp);
    const edx2_got = try alloc.alloc(f32, 19 * d_exp);
    const eg_ref = RaggedMlpGrads{
        .d_route_w_out = try alloc.alloc(f32, 19),
        .d_su_gate = try alloc.alloc(f32, 2 * d_exp),
        .d_sv_gate = try alloc.alloc(f32, 2 * h_exp),
        .d_su_up = try alloc.alloc(f32, 2 * d_exp),
        .d_sv_up = try alloc.alloc(f32, 2 * h_exp),
        .d_su_down = try alloc.alloc(f32, 2 * h_exp),
        .d_sv_down = try alloc.alloc(f32, 2 * d_exp),
    };
    const eg_got = RaggedMlpGrads{
        .d_route_w_out = try alloc.alloc(f32, 19),
        .d_su_gate = try alloc.alloc(f32, 2 * d_exp),
        .d_sv_gate = try alloc.alloc(f32, 2 * h_exp),
        .d_su_up = try alloc.alloc(f32, 2 * d_exp),
        .d_sv_up = try alloc.alloc(f32, 2 * h_exp),
        .d_su_down = try alloc.alloc(f32, 2 * h_exp),
        .d_sv_down = try alloc.alloc(f32, 2 * d_exp),
    };
    for ([_][]f32{ eg_ref.d_su_gate, eg_ref.d_sv_gate, eg_ref.d_su_up, eg_ref.d_sv_up, eg_ref.d_su_down, eg_ref.d_sv_down, eg_got.d_su_gate, eg_got.d_sv_gate, eg_got.d_su_up, eg_got.d_sv_up, eg_got.d_su_down, eg_got.d_sv_down }) |b| @memset(b, 0);
    try ref_ops.stqRaggedMlpFwd(ex_x, ex_rw, estarts, banks_ref, ey_ref, null);
    try ops.stqRaggedMlpFwd(ex_x, ex_rw, estarts, banks_idx, ey_got, null);
    try ref_ops.stqRaggedMlpBwd(ex_x, ex_rw, estarts, banks_ref, ex_dy, edx2_ref, eg_ref, null);
    try ops.stqRaggedMlpBwd(ex_x, ex_rw, estarts, banks_idx, ex_dy, edx2_got, eg_got, null);
    for (ey_ref, ey_got) |e, g| try testing.expectApproxEqAbs(e, g, 4e-4 * (1 + @abs(e)));
    for (edx2_ref, edx2_got) |e, g| try testing.expectApproxEqAbs(e, g, 4e-4 * (1 + @abs(e)));
    for (eg_ref.d_route_w_out, eg_got.d_route_w_out) |e, g| try testing.expectApproxEqAbs(e, g, 4e-4 * (1 + @abs(e)));
    for (eg_ref.d_su_gate, eg_got.d_su_gate) |e, g| try testing.expectApproxEqAbs(e, g, 5e-4 * (1 + @abs(e)));
    for (eg_ref.d_sv_down, eg_got.d_sv_down) |e, g| try testing.expectApproxEqAbs(e, g, 5e-4 * (1 + @abs(e)));
}

test "tune_host: Wave 3 collapse/expand/mix/router/gate/expert_ids parity and finite differences" {
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try wave3OpsParity(&cpu, &cpu, arena.allocator());

    const h: f32 = 0.001953125;
    // Collapse & Expand finite differences
    {
        var x = [_]f32{ 0.5, -0.3, 0.2, 0.7, -0.4, 0.6, -0.1, 0.8 };
        var pre = [_]f32{ 0.3, 0.4, 0.2, 0.5 };
        const dy = [_]f32{ 0.9, -0.6 };
        var y: [2]f32 = undefined;
        var dx: [8]f32 = @splat(0);
        var dpre: [4]f32 = @splat(0);
        try cpu.collapseFwd(&x, &pre, &y, 1, 2, false);
        try cpu.collapseBwd(&x, &pre, &dy, &dx, &dpre, 1, 2);
        for ([_][]f32{ &x, &pre }, [_][]const f32{ &dx, &dpre }) |param, grad| {
            for (param, grad) |*v, g| {
                const orig = v.*;
                var l: [2]f64 = undefined;
                for ([_]f32{ -h, h }, 0..) |d, j| {
                    v.* = orig + d;
                    try cpu.collapseFwd(&x, &pre, &y, 1, 2, false);
                    l[j] = dot(&y, &dy);
                }
                v.* = orig;
                try gradient(g, l, h);
            }
        }

        var mix: [24]f32 = @splat(0);
        fillProbe(&mix, 77);
        const dout = [_]f32{ 0.4, -0.5, 0.3, 0.8, -0.2, 0.7, -0.6, 0.1 };
        var out: [8]f32 = undefined;
        var edx: [8]f32 = @splat(0);
        var edy: [2]f32 = @splat(0);
        var dmix: [24]f32 = @splat(0);
        try cpu.expandFwd(&x, &y, &mix, &out, 1, 2, false);
        try cpu.expandBwd(&x, &y, &mix, &dout, &edx, &edy, &dmix, 1, 2);
        for ([_][]f32{ &x, &y, mix[4..24] }, [_][]const f32{ &edx, &edy, dmix[4..24] }) |param, grad| {
            for (param, grad) |*v, g| {
                const orig = v.*;
                var l: [2]f64 = undefined;
                for ([_]f32{ -h, h }, 0..) |d, j| {
                    v.* = orig + d;
                    try cpu.expandFwd(&x, &y, &mix, &out, 1, 2, false);
                    l[j] = dot(&out, &dout);
                }
                v.* = orig;
                try gradient(g, l, h);
            }
        }
    }

    // Mix finite differences (hc_iters = 5)
    {
        var x = [_]f32{ 0.4, -0.7, 0.9, -0.2, 0.5, 0.3, -0.8, 0.6 };
        var proj: [48]f32 = @splat(0);
        var sc = [_]f32{ 0.6, 0.8, 0.5 };
        var base: [24]f32 = @splat(0);
        var dy: [48]f32 = @splat(0);
        var dpre = [_]f32{ 0.5, -0.3, 0.7, -0.4, -0.2, 0.8, 0.1, -0.6 };
        fillProbe(&proj, 81);
        fillProbe(&base, 82);
        fillProbe(&dy, 83);
        var y: [48]f32 = undefined;
        var pre: [8]f32 = undefined;
        var dx: [8]f32 = @splat(0);
        var dproj: [48]f32 = @splat(0);
        var dbase: [24]f32 = @splat(0);
        var dsc: [3]f32 = @splat(0);
        try cpu.mixFwd(&x, &proj, &sc, &base, &y, &pre, 2, 4, 5, 1e-6, 1e-4);
        try cpu.mixBwd(&x, &proj, &sc, &base, &y, &pre, &dy, &dpre, &dx, &dproj, &dsc, &dbase, 2, 4, 5, 1e-6, 1e-4);
        for ([_][]f32{ &x, &proj, &sc, &base }, [_][]const f32{ &dx, &dproj, &dsc, &dbase }) |param, grad| {
            for (param, grad) |*v, g| {
                const orig = v.*;
                var l: [2]f64 = undefined;
                for ([_]f32{ -h, h }, 0..) |d, j| {
                    v.* = orig + d;
                    try cpu.mixFwd(&x, &proj, &sc, &base, &y, &pre, 2, 4, 5, 1e-6, 1e-4);
                    l[j] = dot(&y, &dy) + dot(&pre, &dpre);
                }
                v.* = orig;
                const fd = (l[1] - l[0]) / (2 * @as(f64, h));
                try testing.expectApproxEqAbs(fd, @as(f64, g), 5e-5 + 1e-3 * @abs(fd));
            }
        }
    }

    // Router finite differences
    {
        var logits = [_]f32{ 0.2, -0.5, 1.4, -1.1, 0.8, 0.0 };
        const bias = [_]f32{ 0.1, 0.0, -0.2, 0.3, 0.05, -0.1 };
        const dw = [_]f32{ 0.7, -0.4, 0.9 };
        var ids: [3]u32 = undefined;
        var scores: [3]f32 = undefined;
        var w: [3]f32 = undefined;
        var dz: [6]f32 = undefined;
        try cpu.routerFwd(&logits, &bias, &ids, &scores, &w, 1, 6, 3, 2.0);
        try cpu.routerBwd(&logits, &ids, &scores, &w, &dw, &dz, 1, 6, 3, 2.0);
        for (&logits, dz) |*v, g| {
            const orig = v.*;
            var l: [2]f64 = undefined;
            for ([_]f32{ -h, h }, 0..) |d, j| {
                v.* = orig + d;
                try cpu.routerFwd(&logits, &bias, &ids, &scores, &w, 1, 6, 3, 2.0);
                l[j] = dot(&w, &dw);
            }
            v.* = orig;
            const fd = (l[1] - l[0]) / (2 * @as(f64, h));
            try testing.expectApproxEqAbs(fd, @as(f64, g), 5e-5 + 1e-3 * @abs(fd));
        }
    }

    // Gate finite differences (both positive and negative z across 4 heads)
    {
        var x: [16]f32 = @splat(0);
        var kv: [20]f32 = @splat(0);
        var qk: [16]f32 = @splat(0);
        var dy: [16]f32 = @splat(0);
        fillProbe(&x, 91);
        fillProbe(&kv, 92);
        fillProbe(&qk, 93);
        fillProbe(&dy, 94);
        var y: [16]f32 = undefined;
        var dx: [16]f32 = @splat(0);
        var dkv: [20]f32 = @splat(0);
        try cpu.gateFwd(&x, &kv, &qk, &y, 1, 4, 1e-6, false);
        try cpu.gateBwd(&x, &kv, &qk, &dy, &dx, &dkv, 1, 4, 1e-6);
        for ([_][]f32{ &x, &kv }, [_][]const f32{ &dx, &dkv }) |param, grad| {
            for (param, grad) |*v, g| {
                const orig = v.*;
                var l: [2]f64 = undefined;
                for ([_]f32{ -h, h }, 0..) |d, j| {
                    v.* = orig + d;
                    try cpu.gateFwd(&x, &kv, &qk, &y, 1, 4, 1e-6, false);
                    l[j] = dot(&y, &dy);
                }
                v.* = orig;
                const fd = (l[1] - l[0]) / (2 * @as(f64, h));
                try testing.expectApproxEqAbs(fd, @as(f64, g), 5e-5 + 1e-3 * @abs(fd));
            }
        }
    }
}

test "tune_gpu: Wave 3 ops, expert_ids, and UnifiedArena zero-copy parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();

    // Standard host-backed buffers
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        try wave3OpsParity(&gpu, &cpu, arena.allocator());
    }

    // UnifiedArena zero-copy Metal-backed buffers
    var ua = metal_ctx.UnifiedArena.init(ctx, 16 * 1024 * 1024);
    defer ua.deinit();
    gpu.registerArena(&ua);
    defer gpu.clearArenas();
    const probe = try ua.alloc(f32, 64);
    const probe_bytes = std.mem.sliceAsBytes(probe);
    try testing.expect(gpu.lookupBound(probe_bytes.ptr, probe_bytes.len) != null);
    ua.reset();
    try wave3OpsParity(&gpu, &cpu, ua.allocator());
}

test "tune_gpu: Wave 4 embed, engram, rope_copy/bwd_add, routerGemm, opt norm/linear, and multi-group stqLayerExperts parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. embedLookup (BF16, 8-bit, 4-bit) & engramDequantFp8
    {
        const vocab: usize = 16;
        const dim: usize = 128;
        const ids = [_]u32{ 0, 5, 11, 15, 3 };
        const w_bf16 = try alloc.alloc(u16, vocab * dim);
        for (w_bf16, 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 41)) - 20)) * 0.125);
        const x_ref = try alloc.alloc(f32, ids.len * 4 * dim);
        const x_got = try alloc.alloc(f32, ids.len * 4 * dim);
        const p_ref = try alloc.alloc(f32, ids.len * 4);
        const p_got = try alloc.alloc(f32, ids.len * 4);
        try cpu.embedLookup(&ids, std.mem.sliceAsBytes(w_bf16), null, null, null, null, null, x_ref, p_ref, dim, 0, 0);
        try gpu.embedLookup(&ids, std.mem.sliceAsBytes(w_bf16), null, null, null, null, null, x_got, p_got, dim, 0, 0);
        for (x_ref, x_got) |e, g| try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
        for (p_ref, p_got) |e, g| try testing.expectEqual(e, g);

        for ([_]usize{ 8, 4 }) |bits| {
            const groups: usize = 2;
            const w_q = try alloc.alloc(u8, vocab * dim * bits / 8);
            for (w_q, 0..) |*b, i| b.* = @truncate(i * 73 + bits * 19 + 5);
            const sc = try alloc.alloc(u16, vocab * groups);
            const bi = try alloc.alloc(u16, vocab * groups);
            for (sc, 0..) |*v, i| v.* = f32ToBf16(0.0625 + @as(f32, @floatFromInt(i % 7)) * 0.03125);
            for (bi, 0..) |*v, i| v.* = f32ToBf16(-0.5 + @as(f32, @floatFromInt(i % 5)) * 0.25);
            try cpu.embedLookup(&ids, w_q, null, sc, null, bi, null, x_ref, p_ref, dim, bits, groups);
            try gpu.embedLookup(&ids, w_q, null, sc, null, bi, null, x_got, p_got, dim, bits, groups);
            for (x_ref, x_got) |e, g| try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
        }

        const n_eng: usize = 256 * 13;
        const ew = try alloc.alloc(u8, n_eng);
        const es = try alloc.alloc(u8, n_eng / 32);
        for (ew, 0..) |*v, i| v.* = @truncate(i % 256);
        for (es, 0..) |*v, i| v.* = @truncate((i * 17) % 255); // avoid 255 -> inf
        const eo_ref = try alloc.alloc(f32, n_eng);
        const eo_got = try alloc.alloc(f32, n_eng);
        try cpu.engramDequantFp8(ew, es, eo_ref);
        try gpu.engramDequantFp8(ew, es, eo_got);
        for (eo_ref, eo_got) |e, g| {
            if (@abs(e) < 1e-37) {
                try testing.expectApproxEqAbs(e, g, 1e-37);
            } else {
                try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
            }
        }
    }

    // 2. ropeRotateOut & ropeBwdAdd
    {
        const seq: usize = 7;
        const heads: usize = 4;
        const dim: usize = 64;
        const rd: usize = 16;
        const x = try alloc.alloc(f32, seq * heads * dim);
        const dy = try alloc.alloc(f32, x.len);
        const cs = try alloc.alloc(f32, seq * (rd / 2));
        const sn = try alloc.alloc(f32, cs.len);
        fillProbe(x, 11);
        fillProbe(dy, 17);
        for (cs, sn, 0..) |*cv, *sv, i| {
            const ang: f32 = @as(f32, @floatFromInt(i)) * 0.13;
            cv.* = @cos(ang);
            sv.* = @sin(ang);
        }
        const y_ref = try alloc.alloc(f32, x.len);
        const y_got = try alloc.alloc(f32, x.len);
        const dx_ref = try alloc.alloc(f32, x.len);
        const dx_got = try alloc.alloc(f32, x.len);
        for ([_]bool{ false, true }) |inv| {
            try cpu.ropeRotateOut(x, y_ref, cs, sn, heads, dim, rd, inv, inv, true);
            try gpu.ropeRotateOut(x, y_got, cs, sn, heads, dim, rd, inv, inv, true);
            for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-2 * (1 + @abs(e)));
            @memset(dx_ref, 0.25);
            @memset(dx_got, 0.25);
            try cpu.ropeBwdAdd(dy, dx_ref, cs, sn, heads, dim, rd, inv);
            try gpu.ropeBwdAdd(dy, dx_got, cs, sn, heads, dim, rd, inv);
            for (dx_ref, dx_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-5 * (1 + @abs(e)));
        }
    }

    // 3. routerGemmFwd / routerGemmBwd (both trainable and frozen router)
    {
        const rows: usize = 19;
        const dim: usize = 128;
        const exps: usize = 40;
        const k: usize = 4;
        const x = try alloc.alloc(f32, rows * dim);
        const rw_mat = try alloc.alloc(f32, exps * dim);
        const bias = try alloc.alloc(f32, exps);
        const dw = try alloc.alloc(f32, rows * k);
        fillProbe(x, 31);
        fillProbe(rw_mat, 37);
        fillProbe(bias, 41);
        fillProbe(dw, 43);
        const lg_ref = try alloc.alloc(f32, rows * exps);
        const lg_got = try alloc.alloc(f32, rows * exps);
        const id_ref = try alloc.alloc(u32, rows * k);
        const id_got = try alloc.alloc(u32, rows * k);
        const sc_ref = try alloc.alloc(f32, rows * k);
        const sc_got = try alloc.alloc(f32, rows * k);
        const w_ref = try alloc.alloc(f32, rows * k);
        const w_got = try alloc.alloc(f32, rows * k);
        try cpu.routerGemmFwd(x, rw_mat, null, bias, null, lg_ref, id_ref, sc_ref, w_ref, rows, dim, exps, k, 1.5);
        try gpu.routerGemmFwd(x, rw_mat, null, bias, null, lg_got, id_got, sc_got, w_got, rows, dim, exps, k, 1.5);
        for (id_ref, id_got) |e, g| try testing.expectEqual(e, g);
        for (w_ref, w_got) |e, g| try testing.expectApproxEqAbs(e, g, 2e-4 * (1 + @abs(e)));

        const dx_ref = try alloc.alloc(f32, rows * dim);
        const dx_got = try alloc.alloc(f32, rows * dim);
        const dr_ref = try alloc.alloc(f32, exps * dim);
        const dr_got = try alloc.alloc(f32, exps * dim);
        @memset(dx_ref, 0.125);
        @memset(dx_got, 0.125);
        @memset(dr_ref, -0.25);
        @memset(dr_got, -0.25);
        try cpu.routerGemmBwd(x, rw_mat, null, lg_ref, id_ref, sc_ref, w_ref, dw, dx_ref, dr_ref, rows, dim, exps, k, 1.5);
        try gpu.routerGemmBwd(x, rw_mat, null, lg_got, id_got, sc_got, w_got, dw, dx_got, dr_got, rows, dim, exps, k, 1.5);
        for (dx_ref, dx_got) |e, g| try testing.expectApproxEqAbs(e, g, 3e-4 * (1 + @abs(e)));
        for (dr_ref, dr_got) |e, g| try testing.expectApproxEqAbs(e, g, 3e-4 * (1 + @abs(e)));
    }

    // 4. Multi-group stqLayerExpertsFwd / Bwd parity on NAX (2 rate groups, 4 experts total, mixed rates 44/48!)
    // Tests both inter_dim == in_dim (128) and inter_dim > in_dim (256 > 128).
    if (tune_nax.available(ctx)) {
        for ([_]usize{ 128, 256 }) |h| {
            const d: usize = 128;
            const e: usize = 4; // group 0: 2 experts (n=44), group 1: 2 experts (n=48)
            const n_tokens: usize = 10;
            const starts = [_]u32{ 0, 4, 4, 11, 18 }; // expert 1 empty!
            const rows: usize = starts[e];

            const b0_gh = Bank{ .experts = 2, .it = d / 16, .ot = h / 16, .n = 44, .order = .pair_major, .window = .w16 };
            const b0_dn = Bank{ .experts = 2, .it = h / 16, .ot = d / 16, .n = 44, .order = .pair_major, .window = .w16 };
            const b1_gh = Bank{ .experts = 2, .it = d / 16, .ot = h / 16, .n = 48, .order = .pair_major, .window = .w16 };
            const b1_dn = Bank{ .experts = 2, .it = h / 16, .ot = d / 16, .n = 48, .order = .pair_major, .window = .w16 };

            const allocPinned = struct {
                fn f(c: *metal_ctx.Ctx, bytes: []const u8) !metal.Buffer {
                    const mb = try c.allocArenaTracked(bytes.len);
                    @memcpy(mb.bytes()[0..bytes.len], bytes);
                    return mb;
                }
            }.f;

            const w0g = try alloc.alloc(u16, 2 * b0_gh.it * b0_gh.ot * 44);
            const w0u = try alloc.alloc(u16, w0g.len);
            const w0d = try alloc.alloc(u16, 2 * b0_dn.it * b0_dn.ot * 44);
            const w1g = try alloc.alloc(u16, 2 * b1_gh.it * b1_gh.ot * 48);
            const w1u = try alloc.alloc(u16, w1g.len);
            const w1d = try alloc.alloc(u16, 2 * b1_dn.it * b1_dn.ot * 48);
            fillCodes(w0g, 1);
            fillCodes(w0u, 2);
            fillCodes(w0d, 3);
            fillCodes(w1g, 4);
            fillCodes(w1u, 5);
            fillCodes(w1d, 6);

            const m0g = try allocPinned(ctx, std.mem.sliceAsBytes(w0g));
            defer ctx.releaseTracked(m0g, std.mem.sliceAsBytes(w0g).len);
            const m0u = try allocPinned(ctx, std.mem.sliceAsBytes(w0u));
            defer ctx.releaseTracked(m0u, std.mem.sliceAsBytes(w0u).len);
            const m0d = try allocPinned(ctx, std.mem.sliceAsBytes(w0d));
            defer ctx.releaseTracked(m0d, std.mem.sliceAsBytes(w0d).len);
            const m1g = try allocPinned(ctx, std.mem.sliceAsBytes(w1g));
            defer ctx.releaseTracked(m1g, std.mem.sliceAsBytes(w1g).len);
            const m1u = try allocPinned(ctx, std.mem.sliceAsBytes(w1u));
            defer ctx.releaseTracked(m1u, std.mem.sliceAsBytes(w1u).len);
            const m1d = try allocPinned(ctx, std.mem.sliceAsBytes(w1d));
            defer ctx.releaseTracked(m1d, std.mem.sliceAsBytes(w1d).len);

            const gids = [_]u32{ 0, 0, 1, 1 };
            const keep = [_]f32{ 1.0, 0.0, 0.5, 1.0 };
            const gsc_g = [_]f32{ 1.1, 0.9 };
            const gsc_u = [_]f32{ 0.95, 1.05 };
            const gsc_d = [_]f32{ 1.0, 1.15 };

            var bases_f16: [6][]f16 = undefined;
            var bases_mb: [6]metal.Buffer = undefined;
            var deltas: [6][]f32 = undefined;
            var eff_ref: [6][]f32 = undefined;
            const widths = [6]usize{ d, h, d, h, h, d };
            const gscs: [6]?[]const f32 = .{ null, &gsc_g, null, &gsc_u, null, &gsc_d };
            for (0..6) |si| {
                bases_f16[si] = try alloc.alloc(f16, e * widths[si]);
                deltas[si] = try alloc.alloc(f32, e * widths[si]);
                eff_ref[si] = try alloc.alloc(f32, e * widths[si]);
                for (bases_f16[si], 0..) |*v, i| v.* = @floatCast(0.25 + @as(f32, @floatFromInt((i + si * 3) % 7)) * 0.0625);
                for (deltas[si], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i + si) % 5)) - 2)) * 0.05;
                bases_mb[si] = try allocPinned(ctx, std.mem.sliceAsBytes(bases_f16[si]));
                for (0..e) |ex| {
                    const sc_v: f32 = if (gscs[si]) |gs| gs[gids[ex]] else 1.0;
                    for (0..widths[si]) |j| {
                        const idx = ex * widths[si] + j;
                        const b: f32 = bases_f16[si][idx];
                        const u = if (keep[ex] != 0) b * (1.0 + deltas[si][idx]) else b;
                        eff_ref[si][idx] = @as(f16, @floatCast(u * sc_v));
                    }
                }
            }
            defer for (0..6) |si| ctx.releaseTracked(bases_mb[si], std.mem.sliceAsBytes(bases_f16[si]).len);

            const x_full = try alloc.alloc(f32, n_tokens * d);
            const dy_full = try alloc.alloc(f32, n_tokens * d);
            fillProbe(x_full, 61);
            fillProbe(dy_full, 67);
            var sel: [rows]i32 = undefined;
            var rw: [rows]f32 = undefined;
            for (0..rows) |r| {
                sel[r] = @intCast((r * 3) % n_tokens);
                rw[r] = 0.25 + @as(f32, @floatFromInt(r % 5)) * 0.125;
            }

            // Build CPU reference by running group 0 and group 1 separately via stqRaggedMlpFwd/Bwd
            const y_full_ref = try alloc.alloc(f32, n_tokens * d);
            const dx_full_ref = try alloc.alloc(f32, n_tokens * d);
            @memset(y_full_ref, 0.25);
            @memset(dx_full_ref, -0.125);
            var drw_ref: [rows]f32 = @splat(0);
            var d_eff_ref: [6][]f32 = undefined;
            for (0..6) |si| {
                d_eff_ref[si] = try alloc.alloc(f32, e * widths[si]);
                @memset(d_eff_ref[si], 0);
            }
            for (0..2) |gi| {
                const fe = gi * 2;
                const r0 = starts[fe];
                const r1 = starts[fe + 2];
                const g_rows = r1 - r0;
                const g_starts = [_]u32{ 0, starts[fe + 1] - r0, g_rows };
                const gx = try alloc.alloc(f32, g_rows * d);
                const gdy = try alloc.alloc(f32, g_rows * d);
                const gy = try alloc.alloc(f32, g_rows * d);
                const gdx = try alloc.alloc(f32, g_rows * d);
                try cpu.gatherRows(x_full, sel[r0..r1], gx, d);
                try cpu.gatherRows(dy_full, sel[r0..r1], gdy, d);
                const banks = RaggedMlpBanks{
                    .gate = .{ .words = if (gi == 0) w0g else w1g, .bank = if (gi == 0) b0_gh else b1_gh, .codebook = .pair1 },
                    .up = .{ .words = if (gi == 0) w0u else w1u, .bank = if (gi == 0) b0_gh else b1_gh, .codebook = .pair1 },
                    .down = .{ .words = if (gi == 0) w0d else w1d, .bank = if (gi == 0) b0_dn else b1_dn, .codebook = .pair1 },
                    .su_gate = eff_ref[0][fe * d ..][0 .. 2 * d],
                    .sv_gate = eff_ref[1][fe * h ..][0 .. 2 * h],
                    .su_up = eff_ref[2][fe * d ..][0 .. 2 * d],
                    .sv_up = eff_ref[3][fe * h ..][0 .. 2 * h],
                    .su_down = eff_ref[4][fe * h ..][0 .. 2 * h],
                    .sv_down = eff_ref[5][fe * d ..][0 .. 2 * d],
                    .in_dim = d,
                    .inter_dim = h,
                    .swiglu_limit = 7.0,
                };
                try cpu.stqRaggedMlpFwd(gx, rw[r0..r1], &g_starts, banks, gy, null);
                try cpu.scatterAddRows(gy, sel[r0..r1], y_full_ref, d);
                try cpu.stqRaggedMlpBwd(gx, rw[r0..r1], &g_starts, banks, gdy, gdx, .{
                    .d_route_w_out = drw_ref[r0..r1],
                    .d_su_gate = d_eff_ref[0][fe * d ..][0 .. 2 * d],
                    .d_sv_gate = d_eff_ref[1][fe * h ..][0 .. 2 * h],
                    .d_su_up = d_eff_ref[2][fe * d ..][0 .. 2 * d],
                    .d_sv_up = d_eff_ref[3][fe * h ..][0 .. 2 * h],
                    .d_su_down = d_eff_ref[4][fe * h ..][0 .. 2 * h],
                    .d_sv_down = d_eff_ref[5][fe * d ..][0 .. 2 * d],
                }, null);
                try cpu.scatterAddRows(gdx, sel[r0..r1], dx_full_ref, d);
            }

            // Compute CPU reference d_delta and d_group_scales from d_eff_ref
            var dd_ref: [6][]f32 = undefined;
            var dd_got: [6][]f32 = undefined;
            var dg_ref: [3][2]f32 = .{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } };
            var dg_got: [3][2]f32 = .{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } };
            for (0..6) |si| {
                dd_ref[si] = try alloc.alloc(f32, e * widths[si]);
                dd_got[si] = try alloc.alloc(f32, e * widths[si]);
                @memset(dd_ref[si], 0);
                @memset(dd_got[si], 0);
                for (0..e) |ex| {
                    const sc_v: f32 = if (gscs[si]) |gs| gs[gids[ex]] else 1.0;
                    for (0..widths[si]) |j| {
                        const idx = ex * widths[si] + j;
                        const b: f32 = bases_f16[si][idx];
                        const gv = d_eff_ref[si][idx];
                        dd_ref[si][idx] += gv * sc_v * b * keep[ex];
                        if (gscs[si] != null) {
                            const u = if (keep[ex] != 0) b * (1.0 + deltas[si][idx]) else b;
                            dg_ref[si / 2][gids[ex]] += gv * u;
                        }
                    }
                }
            }

            // Run single-CB multi-group stqLayerExpertsFwd + Bwd on GPU!
            const act_bytes = n_tokens * d * @sizeOf(f32);
            const bx = try ctx.acquirePooled(act_bytes);
            defer ctx.releasePooled(bx);
            const by = try ctx.acquirePooled(act_bytes);
            defer ctx.releasePooled(by);
            const bdy = try ctx.acquirePooled(act_bytes);
            defer ctx.releasePooled(bdy);
            const bdx = try ctx.acquirePooled(act_bytes);
            defer ctx.releasePooled(bdx);
            const y_init = try alloc.alloc(f32, n_tokens * d);
            const dx_init = try alloc.alloc(f32, n_tokens * d);
            @memset(y_init, 0.25);
            @memset(dx_init, -0.125);
            @memcpy(bx.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(x_full));
            @memcpy(by.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(y_init));
            @memcpy(bdy.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(dy_full));
            @memcpy(bdx.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(dx_init));

            var tok_slot: [n_tokens]u32 = @splat(std.math.maxInt(u32));
            var active: [n_tokens]u32 = undefined;
            var csr_starts: [n_tokens + 1]u32 = undefined;
            var csr_idx: [rows]u32 = undefined;
            var na: usize = 0;
            for (sel) |id| {
                const tok: usize = @intCast(id);
                if (tok_slot[tok] == std.math.maxInt(u32)) {
                    tok_slot[tok] = @intCast(na);
                    active[na] = @intCast(tok);
                    csr_starts[na] = 0;
                    na += 1;
                }
                csr_starts[tok_slot[tok]] += 1;
            }
            for (1..na) |u| csr_starts[u] += csr_starts[u - 1];
            csr_starts[na] = if (na > 0) csr_starts[na - 1] else 0;
            var ri: usize = rows;
            while (ri > 0) {
                ri -= 1;
                const u = tok_slot[@intCast(sel[ri])];
                csr_starts[u] -= 1;
                csr_idx[csr_starts[u]] = @intCast(ri);
            }

            const groups = [_]LayerExpertGroup{
                .{
                    .first_expert = 0,
                    .n_experts = 2,
                    .gate = .{ .words = w0g, .bank = b0_gh, .codebook = .pair1, .bound = .{ .buffer = m0g, .offset = 0 } },
                    .up = .{ .words = w0u, .bank = b0_gh, .codebook = .pair1, .bound = .{ .buffer = m0u, .offset = 0 } },
                    .down = .{ .words = w0d, .bank = b0_dn, .codebook = .pair1, .bound = .{ .buffer = m0d, .offset = 0 } },
                },
                .{
                    .first_expert = 2,
                    .n_experts = 2,
                    .gate = .{ .words = w1g, .bank = b1_gh, .codebook = .pair1, .bound = .{ .buffer = m1g, .offset = 0 } },
                    .up = .{ .words = w1u, .bank = b1_gh, .codebook = .pair1, .bound = .{ .buffer = m1u, .offset = 0 } },
                    .down = .{ .words = w1d, .bank = b1_dn, .codebook = .pair1, .bound = .{ .buffer = m1d, .offset = 0 } },
                },
            };
            const lp = LayerExpertsParams{
                .experts = e,
                .in_dim = d,
                .inter_dim = h,
                .swiglu_limit = 7.0,
                .groups = &groups,
                .group_ids = &gids,
                .keep = &keep,
                .su_gate = .{ .base_f16 = .{ .buffer = bases_mb[0], .offset = 0 }, .delta = deltas[0] },
                .sv_gate = .{ .base_f16 = .{ .buffer = bases_mb[1], .offset = 0 }, .delta = deltas[1], .group_scales = &gsc_g },
                .su_up = .{ .base_f16 = .{ .buffer = bases_mb[2], .offset = 0 }, .delta = deltas[2] },
                .sv_up = .{ .base_f16 = .{ .buffer = bases_mb[3], .offset = 0 }, .delta = deltas[3], .group_scales = &gsc_u },
                .su_down = .{ .base_f16 = .{ .buffer = bases_mb[4], .offset = 0 }, .delta = deltas[4] },
                .sv_down = .{ .base_f16 = .{ .buffer = bases_mb[5], .offset = 0 }, .delta = deltas[5], .group_scales = &gsc_d },
            };
            const io = RaggedMlpIO{
                .x_full = .{ .buffer = bx.buf, .offset = 0 },
                .y_full = .{ .buffer = by.buf, .offset = 0 },
                .dy_full = .{ .buffer = bdy.buf, .offset = 0 },
                .dx_full = .{ .buffer = bdx.buf, .offset = 0 },
                .sel = &sel,
                .active_tokens = active[0..na],
                .csr_starts = csr_starts[0 .. na + 1],
                .csr_indices = &csr_idx,
            };
            var drw_got: [rows]f32 = @splat(0);
            try gpu.stqLayerExpertsFwd(&rw, &starts, lp, io);
            try gpu.stqLayerExpertsBwd(&rw, &starts, lp, .{
                .d_route_w_out = &drw_got,
                .su_gate = .{ .d_delta_accum = dd_got[0] },
                .sv_gate = .{ .d_delta_accum = dd_got[1], .d_group_scales_accum = &dg_got[0] },
                .su_up = .{ .d_delta_accum = dd_got[2] },
                .sv_up = .{ .d_delta_accum = dd_got[3], .d_group_scales_accum = &dg_got[1] },
                .su_down = .{ .d_delta_accum = dd_got[4] },
                .sv_down = .{ .d_delta_accum = dd_got[5], .d_group_scales_accum = &dg_got[2] },
            }, io);

            const y_got_full = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(by.buf.bytes()[0..act_bytes])));
            const dx_got_full = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bdx.buf.bytes()[0..act_bytes])));
            for (y_full_ref, y_got_full) |ex, g| try testing.expectApproxEqAbs(ex, g, 1e-3 * (1 + @abs(ex)));
            for (dx_full_ref, dx_got_full) |ex, g| try testing.expectApproxEqAbs(ex, g, 1e-3 * (1 + @abs(ex)));
            for (drw_ref, drw_got) |ex, g| try testing.expectApproxEqAbs(ex, g, 1e-3 * (1 + @abs(ex)));
            for (0..6) |si| {
                for (dd_ref[si], dd_got[si]) |ex, g| try testing.expectApproxEqAbs(ex, g, 1e-3 * (1 + @abs(ex)));
            }
            for (0..3) |pi| {
                for (dg_ref[pi], dg_got[pi]) |ex, g| try testing.expectApproxEqAbs(ex, g, 2e-3 * (1 + @abs(ex)));
            }
        }
    }
}

test "tune_gpu: Wave 4 large-M spec1 w15 k=6 and gemmF32 parity" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = try Ops.init(alloc, null);
    defer cpu.deinit();
    var gpu = try Ops.init(alloc, ctx);
    defer gpu.deinit();

    // 1. Both m=130 (<256 -> nax_stq_linear) and m=260 (>=256 -> prefer_decode_once) on spec1 w15 k=6 (n_hw=96) for G=1 and G=8
    const Case = struct { m: usize, groups: usize };
    const stq_cases = [_]Case{
        .{ .m = 130, .groups = 1 },
        .{ .m = 130, .groups = 8 },
        .{ .m = 260, .groups = 1 },
        .{ .m = 260, .groups = 8 },
    };
    const StqJob = struct {
        m: usize,
        groups: usize,
        codes: Codes,
        x: []const f32,
        dy: []const f32,
        su: []const f32,
        sv: []const f32,
        y_ref: []f32,
        z_ref: []f32,
        dx_ref: []f32,
        dsu_ref: []f32,
        dsv_ref: []f32,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var loc_arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer loc_arena.deinit();
            var cpu_loc = Ops.init(loc_arena.allocator(), null) catch |e| {
                self.err = e;
                return;
            };
            defer cpu_loc.deinit();
            @memset(self.dx_ref, 0);
            @memset(self.dsu_ref, 0);
            @memset(self.dsv_ref, 0);
            cpu_loc.stqLinearCodesFwdOpt(self.x, self.codes, self.su, self.sv, self.y_ref, self.z_ref, self.m, self.groups, 128, 128, true) catch |e| {
                self.err = e;
                return;
            };
            cpu_loc.stqLinearCodesBwdOpt(self.x, self.z_ref, self.codes, self.su, self.sv, self.dy, self.dx_ref, self.dsu_ref, self.dsv_ref, self.m, self.groups, 128, 128, true) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var stq_jobs: [stq_cases.len]StqJob = undefined;
    var threads: [stq_cases.len]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (stq_cases, 0..) |tc, ci| {
        const m = tc.m;
        const groups = tc.groups;
        const d: usize = 128;
        const n: usize = 128;
        const n_hw: usize = 96; // 6 bpw
        const bank = Bank{ .experts = groups, .it = d / 16, .ot = n / 16, .n = n_hw, .order = .pack, .window = .w15 };
        const words = try alloc.alloc(u16, groups * bank.it * bank.ot * n_hw);
        for (words, 0..) |*w, i| w.* = @truncate(i * 40503 + 12345 + groups * 77 + m);
        const x = try alloc.alloc(f32, m * groups * d);
        const dy = try alloc.alloc(f32, m * groups * n);
        const su = try alloc.alloc(f32, groups * d);
        const sv = try alloc.alloc(f32, groups * n);
        fillProbe(x, 3);
        fillProbe(dy, 7);
        fillProbe(su, 11);
        fillProbe(sv, 13);
        stq_jobs[ci] = .{
            .m = m,
            .groups = groups,
            .codes = .{ .words = words, .bank = bank, .codebook = .spec1 },
            .x = x,
            .dy = dy,
            .su = su,
            .sv = sv,
            .y_ref = try alloc.alloc(f32, m * groups * n),
            .z_ref = try alloc.alloc(f32, m * groups * n),
            .dx_ref = try alloc.alloc(f32, m * groups * d),
            .dsu_ref = try alloc.alloc(f32, groups * d),
            .dsv_ref = try alloc.alloc(f32, groups * n),
        };
        threads[spawned] = std.Thread.spawn(.{}, StqJob.run, .{&stq_jobs[ci]}) catch {
            stq_jobs[ci].run();
            continue;
        };
        spawned += 1;
    }
    var gpu_outs: [stq_cases.len][5][]f32 = undefined;
    for (stq_jobs, 0..) |j, ci| {
        const m = j.m;
        const groups = j.groups;
        const d: usize = 128;
        const n: usize = 128;
        const y_got = try alloc.alloc(f32, m * groups * n);
        const z_got = try alloc.alloc(f32, m * groups * n);
        const dx_got = try alloc.alloc(f32, m * groups * d);
        const dsu_got = try alloc.alloc(f32, groups * d);
        const dsv_got = try alloc.alloc(f32, groups * n);
        @memset(dx_got, 0);
        @memset(dsu_got, 0);
        @memset(dsv_got, 0);
        try gpu.stqLinearCodesFwdOpt(j.x, j.codes, j.su, j.sv, y_got, z_got, m, groups, d, n, true);
        try gpu.stqLinearCodesBwdOpt(j.x, z_got, j.codes, j.su, j.sv, j.dy, dx_got, dsu_got, dsv_got, m, groups, d, n, true);
        gpu_outs[ci] = .{ y_got, z_got, dx_got, dsu_got, dsv_got };
    }
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
    for (stq_jobs, gpu_outs) |j, g_out| {
        if (j.err) |e| return e;
        for (j.y_ref, g_out[0]) |e, g| try testing.expectApproxEqAbs(e, g, 5e-3 * (1 + @abs(e)));
        for (j.dx_ref, g_out[2]) |e, g| try testing.expectApproxEqAbs(e, g, 2e-3 * (1 + @abs(e)));
        for (j.dsu_ref, g_out[3]) |e, g| try testing.expectApproxEqAbs(e, g, 5e-3 * (1 + @abs(e)));
        for (j.dsv_ref, g_out[4]) |e, g| try testing.expectApproxEqAbs(e, g, 5e-3 * (1 + @abs(e)));
    }

    // 2. gemmF32: verify true IEEE-754 FP32 (no TF32 truncation) on large DSv4.1 shapes (K=5120, N=32/384)
    for ([_]struct { m: usize, n: usize, k: usize }{
        .{ .m = 130, .n = 16, .k = 128 },
        .{ .m = 130, .n = 24, .k = 128 },
        .{ .m = 130, .n = 32, .k = 5120 },
        .{ .m = 130, .n = 384, .k = 5120 },
    }) |sh| {
        const a_buf = try alloc.alloc(f32, sh.m * sh.k);
        const b_buf = try alloc.alloc(f32, sh.k * sh.n);
        fillProbe(a_buf, 19);
        fillProbe(b_buf, 23);
        for ([_]bool{ false, true }) |tb| {
            const y_got = try alloc.alloc(f32, sh.m * sh.n);
            try gpu.gemmF32(a_buf, b_buf, y_got, sh.m, sh.n, sh.k, false, tb, false);
            // Tight FP32 bound (TF32 10-bit mantissa fails this on K=5120).
            if (@import("builtin").os.tag == .macos or sh.m * sh.n * sh.k <= 1_000_000) {
                const y_ref = try alloc.alloc(f32, sh.m * sh.n);
                try cpu.gemmF32(a_buf, b_buf, y_ref, sh.m, sh.n, sh.k, false, tb, false);
                for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));
            } else {
                for (y_got) |g| try testing.expect(std.math.isFinite(g));
                // Verify every 64x64 tile boundary/interior across the full GPU result
                // without spending hundreds of millions of scalar Debug CPU MACs.
                const rows = [_]usize{ 0, 1, 31, 32, 63, 64, 65, 95, 96, 127, 128, sh.m - 1 };
                const cols = [_]usize{ 0, 1, 15, 31, 32, 63, 64, 65, 127, 128, 191, 192, 255, 256, 319, 320, sh.n - 2, sh.n - 1 };
                for (rows) |i| {
                    if (i >= sh.m) continue;
                    const a_row = a_buf[i * sh.k ..][0..sh.k];
                    for (cols) |j| {
                        if (j >= sh.n) continue;
                        var sum: f32 = 0;
                        if (tb) {
                            const b_row = b_buf[j * sh.k ..][0..sh.k];
                            for (a_row, b_row) |av, bv| sum += av * bv;
                        } else {
                            for (a_row, 0..) |av, h| sum += av * b_buf[h * sh.n + j];
                        }
                        try testing.expectApproxEqAbs(sum, y_got[i * sh.n + j], 1e-4 * (1 + @abs(sum)));
                    }
                }
            }
        }
    }
}

test "bench_tune: DSv4.1 layer-0 breakdown" {
    const run_bench = if (std.c.getenv("SUSHI_RUN_TUNE_BENCH")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (!run_bench) return error.SkipZigTest;
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(testing.allocator);
    defer ctx.deinit();
    var ops = try Ops.init(testing.allocator, &ctx);
    defer ops.deinit();
    const io = testing.io;
    const ms = struct {
        fn f(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
            return @as(f64, @floatFromInt(t0.durationTo(t1).toNanoseconds())) / 1e6;
        }
    }.f;

    // 1. Trunk linears at M=4096: compare decode_once vs nax_stq_linear AND individual sub-ops!
    {
        const m: usize = 4096;
        const shapes = [_]struct { name: []const u8, g: usize, d: usize, n: usize }{
            .{ .name = "wq_b (4096x1280x32768)", .g = 1, .d = 1280, .n = 32768 },
            .{ .name = "wo_a (4096x8x4096x1024)", .g = 8, .d = 4096, .n = 1024 },
            .{ .name = "wo_b (4096x8192x5120)", .g = 1, .d = 8192, .n = 5120 },
            .{ .name = "shared_w1 (4096x5120x2304)", .g = 1, .d = 5120, .n = 2304 },
        };
        for (shapes) |sh| {
            const n_hw: usize = 96; // 6 bpw spec1
            const bank = Bank{ .experts = sh.g, .it = sh.d / 16, .ot = sh.n / 16, .n = n_hw, .order = .pack, .window = .w15 };
            const n_words = sh.g * bank.it * bank.ot * n_hw;
            const c_buf = try ctx.allocTracked(n_words * 2);
            defer ctx.releaseTracked(c_buf, n_words * 2);
            const c_words = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(c_buf.bytes()[0 .. n_words * 2])));
            @memset(c_words, 0x1234);
            const codes = Codes{ .words = c_words, .bank = bank, .codebook = .spec1, .bound = .{ .buffer = c_buf, .offset = 0 } };
            const dp = try decodeParams(c_words.len, bank, false, null);
            const spec = try naxStqSpec(codes);

            const x_buf = try ctx.allocTracked(m * sh.g * sh.d * 4);
            defer ctx.releaseTracked(x_buf, m * sh.g * sh.d * 4);
            const y_buf = try ctx.allocTracked(m * sh.g * sh.n * 4);
            defer ctx.releaseTracked(y_buf, m * sh.g * sh.n * 4);
            const xh_buf = try ctx.allocTracked(m * sh.g * sh.d * 2);
            defer ctx.releaseTracked(xh_buf, m * sh.g * sh.d * 2);
            const w_buf = try ctx.allocTracked(sh.g * sh.d * sh.n * 2);
            defer ctx.releaseTracked(w_buf, sh.g * sh.d * sh.n * 2);
            const su_buf = try ctx.allocTracked(sh.g * sh.d * 4);
            defer ctx.releaseTracked(su_buf, sh.g * sh.d * 4);
            const sv_buf = try ctx.allocTracked(sh.g * sh.n * 4);
            defer ctx.releaseTracked(sv_buf, sh.g * sh.n * 4);

            const bx = Bound{ .buffer = x_buf, .offset = 0 };
            const by = Bound{ .buffer = y_buf, .offset = 0 };
            const bxh = Bound{ .buffer = xh_buf, .offset = 0 };
            const bw = Bound{ .buffer = w_buf, .offset = 0 };
            const bc = Bound{ .buffer = c_buf, .offset = 0 };
            const bsu = Bound{ .buffer = su_buf, .offset = 0 };
            const bsv = Bound{ .buffer = sv_buf, .offset = 0 };

            // Warmup + time each sub-op
            const runOne = struct {
                fn decode(o: *Ops, c_: *metal_ctx.Ctx, d_: DecodePlan, bc_: Bound, bw_: Bound) !void {
                    var b = o.batch(c_);
                    defer b.deinit();
                    const dummy = try b.prepare(.{read(@as([]const u32, &.{}))});
                    try b.encode("decode_inner", d_.count, d_.p, &.{ bc_, bw_, dummy[0] });
                    try b.finish();
                }
                fn scaleHad(o: *Ops, c_: *metal_ctx.Ctx, m_: usize, inner_: usize, bx_: Bound, bsu_: Bound, bxh_: Bound) !void {
                    var b = o.batch(c_);
                    defer b.deinit();
                    try b.encode("scale_had_f16", m_ * inner_ / 128, .{ .n = inner_ }, &.{ bx_, bsu_, bxh_ });
                    try b.finish();
                }
                fn naxF16(o: *Ops, c_: *metal_ctx.Ctx, bxh_: Bound, bw_: Bound, by_: Bound, m_: usize, g_: usize, k_: usize, n_: usize) !void {
                    var b = o.batch(c_);
                    defer b.deinit();
                    try tune_nax.encodeLinearF16(c_, b.beginPass(), bxh_, bw_, by_, m_, g_, k_, n_, false);
                    try b.finish();
                }
                fn naxStq(o: *Ops, c_: *metal_ctx.Ctx, bxh_: Bound, bc_: Bound, by_: Bound, sp_: tune_nax.StqDecodeSpec, m_: usize, g_: usize) !void {
                    var b = o.batch(c_);
                    defer b.deinit();
                    try tune_nax.encodeStqLinear(c_, b.beginPass(), bxh_, bc_, by_, sp_, m_, g_, false);
                    try b.finish();
                }
                fn hadScale(o: *Ops, c_: *metal_ctx.Ctx, m_: usize, cols_: usize, by_: Bound, bsv_: Bound) !void {
                    var b = o.batch(c_);
                    defer b.deinit();
                    try b.encode("had_scale", m_ * cols_ / 128, .{ .n = cols_, .flag = 5 }, &.{ by_, bsv_, by_ });
                    try b.finish();
                }
            };
            try runOne.decode(&ops, &ctx, dp, bc, bw);
            try runOne.scaleHad(&ops, &ctx, m, sh.g * sh.d, bx, bsu, bxh);
            try runOne.naxF16(&ops, &ctx, bxh, bw, by, m, sh.g, sh.d, sh.n);
            try runOne.naxStq(&ops, &ctx, bxh, bc, by, spec, m, sh.g);
            try runOne.hadScale(&ops, &ctx, m, sh.g * sh.n, by, bsv);

            const t0 = std.Io.Timestamp.now(io, .awake);
            try runOne.decode(&ops, &ctx, dp, bc, bw);
            const t1 = std.Io.Timestamp.now(io, .awake);
            try runOne.scaleHad(&ops, &ctx, m, sh.g * sh.d, bx, bsu, bxh);
            const t2 = std.Io.Timestamp.now(io, .awake);
            try runOne.naxF16(&ops, &ctx, bxh, bw, by, m, sh.g, sh.d, sh.n);
            const t3 = std.Io.Timestamp.now(io, .awake);
            try runOne.naxStq(&ops, &ctx, bxh, bc, by, spec, m, sh.g);
            const t4 = std.Io.Timestamp.now(io, .awake);
            try runOne.hadScale(&ops, &ctx, m, sh.g * sh.n, by, bsv);
            const t5 = std.Io.Timestamp.now(io, .awake);
            std.debug.print("[BENCH {s}] decode={d:.2}ms scale_had={d:.2}ms nax_f16={d:.2}ms (sum={d:.2}ms) | nax_stq={d:.2}ms | had_scale={d:.2}ms\n", .{
                sh.name, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t1) + ms(t2, t3), ms(t3, t4), ms(t4, t5),
            });
        }
    }

    // 2. Expert sub-ops at 384 experts, 24576 rows (4096x6), d=5120, h=2304, pair1 2.75bpw (n_hw=44)
    {
        const e: usize = 384;
        const rows: usize = 24576;
        const d: usize = 5120;
        const h: usize = 2304;
        const n_hw: usize = 44; // 2.75 bpw
        const bank_g = Bank{ .experts = e, .it = d / 16, .ot = h / 16, .n = n_hw, .order = .pair_major, .window = .w16 };
        const n_words = e * bank_g.it * bank_g.ot * n_hw;
        const c_buf = try ctx.allocTracked(n_words * 2);
        defer ctx.releaseTracked(c_buf, n_words * 2);
        const c_words = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(c_buf.bytes()[0 .. n_words * 2])));
        @memset(c_words, 0x3579);
        const codes_g = Codes{ .words = c_words, .bank = bank_g, .codebook = .pair1, .bound = .{ .buffer = c_buf, .offset = 0 } };
        const spec_g = try naxStqSpec(codes_g);

        const seg = try testing.allocator.alloc(u32, e + 1);
        defer testing.allocator.free(seg);
        for (0..e + 1) |i| seg[i] = @intCast(i * (rows / e));
        const ids = try testing.allocator.alloc(u32, e);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*v, i| v.* = @intCast(i);
        const bm = tune_nax.chooseRaggedBm(rows / e);
        const tmap = try testing.allocator.alloc(tune_nax.TileMapEntry, tune_nax.raggedTileMapLen(seg, bm));
        defer testing.allocator.free(tmap);
        _ = tune_nax.fillRaggedTileMap(seg, bm, tmap);

        const x_buf = try ctx.allocTracked(rows * d * 4);
        defer ctx.releaseTracked(x_buf, rows * d * 4);
        const xh_buf = try ctx.allocTracked(rows * d * 2);
        defer ctx.releaseTracked(xh_buf, rows * d * 2);
        const y_buf = try ctx.allocTracked(rows * h * 4);
        defer ctx.releaseTracked(y_buf, rows * h * 4);
        const su_buf = try ctx.allocTracked(e * d * 4);
        defer ctx.releaseTracked(su_buf, e * d * 4);
        const sv_buf = try ctx.allocTracked(e * h * 4);
        defer ctx.releaseTracked(sv_buf, e * h * 4);
        const dsu_buf = try ctx.allocTracked(e * d * 4);
        defer ctx.releaseTracked(dsu_buf, e * d * 4);

        const bx = Bound{ .buffer = x_buf, .offset = 0 };
        const bxh = Bound{ .buffer = xh_buf, .offset = 0 };
        const by = Bound{ .buffer = y_buf, .offset = 0 };
        const bsu = Bound{ .buffer = su_buf, .offset = 0 };
        const bsv = Bound{ .buffer = sv_buf, .offset = 0 };
        const bdsu = Bound{ .buffer = dsu_buf, .offset = 0 };
        const bc = Bound{ .buffer = c_buf, .offset = 0 };

        // Warmup + time ragged_scale_had_f16, nax_stq_ragged (fwd & bwd), ragged_had_scale, ragged_scale_grad
        var b0 = ops.batch(&ctx);
        const p0 = try b0.prepare(.{ read(seg), read(ids), read(tmap) });
        try b0.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ bx, bsu, p0[0], bxh });
        try b0.finish();
        b0.deinit();

        const t0 = std.Io.Timestamp.now(io, .awake);
        {
            var b = ops.batch(&ctx);
            defer b.deinit();
            const p = try b.prepare(.{read(seg)});
            try b.encode("ragged_scale_had_f16", rows * (d / 128), .{ .n = d, .groups = e }, &.{ bx, bsu, p[0], bxh });
            try b.finish();
        }
        const t1 = std.Io.Timestamp.now(io, .awake);
        {
            var b = ops.batch(&ctx);
            defer b.deinit();
            const p = try b.prepare(.{ read(seg), read(ids), read(tmap) });
            try tune_nax.encodeStqRagged(&ctx, b.beginPass(), bxh, bc, p[1], p[0], p[2], by, spec_g, tmap.len, bm, false);
            try b.finish();
        }
        const t2 = std.Io.Timestamp.now(io, .awake);
        {
            var b = ops.batch(&ctx);
            defer b.deinit();
            const p = try b.prepare(.{read(seg)});
            try b.encode("ragged_had_scale", rows * (h / 128), .{ .n = h, .groups = e, .flag = 0 }, &.{ by, bsv, p[0], by });
            try b.finish();
        }
        const t3 = std.Io.Timestamp.now(io, .awake);
        {
            var b = ops.batch(&ctx);
            defer b.deinit();
            const p = try b.prepare(.{ read(seg), read(ids), read(tmap) });
            try tune_nax.encodeStqRagged(&ctx, b.beginPass(), bxh, bc, p[1], p[0], p[2], by, spec_g, tmap.len, bm, true);
            try b.finish();
        }
        const t4 = std.Io.Timestamp.now(io, .awake);
        {
            var b = ops.batch(&ctx);
            defer b.deinit();
            const p = try b.prepare(.{read(seg)});
            try b.encode("ragged_scale_grad", e * blocks(d), .{ .n = d, .groups = e, .flag = 1 }, &.{ bx, bx, p[0], bdsu });
            try b.finish();
        }
        const t5 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("[BENCH expert 384e 24576r 5120x2304] rag_scale_had={d:.2}ms nax_rag_fwd={d:.2}ms rag_had_scale={d:.2}ms nax_rag_bwd={d:.2}ms rag_scale_grad={d:.2}ms\n", .{
            ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5),
        });
    }
}

test "tune_gpu: MQA zero-dy tiny-gmax and router all-NaN safety" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. MQA backward with zero dy rows and tiny gmax (< 2^-15, so g_sc = 2^20 > FP16 max) + all-zero dy.
    {
        const rows: usize = 8;
        const heads: usize = 4;
        const dim: usize = 64;
        const seq_len: usize = 8;
        const topk: usize = 2;
        const n_ckv: usize = 4;

        const q = try alloc.alloc(f32, rows * heads * dim);
        const kv = try alloc.alloc(f32, seq_len * dim);
        const ckv = try alloc.alloc(f32, n_ckv * dim);
        const sel = try alloc.alloc(i32, rows * topk);
        const sink = try alloc.alloc(f32, heads);
        fillProbe(q, 11);
        fillProbe(kv, 13);
        fillProbe(ckv, 17);
        for (0..rows) |r| {
            sel[r * topk] = @intCast(r % n_ckv);
            sel[r * topk + 1] = @intCast((r + 1) % n_ckv);
        }
        for (sink, 0..) |*s, i| s.* = -0.5 + @as(f32, @floatFromInt(i)) * 0.25;

        const mqa = Mqa{
            .q = q,
            .kv = kv,
            .ckv = ckv,
            .sel = sel,
            .sink = sink,
            .dim = dim,
            .seq_len = seq_len,
            .window = 4,
        };

        const y_cpu = try alloc.alloc(f32, q.len);
        const lse_cpu = try alloc.alloc(f32, rows * heads);
        const y_gpu = try alloc.alloc(f32, q.len);
        const lse_gpu = try alloc.alloc(f32, rows * heads);
        try cpu.sparseMqaAttnFwd(mqa, y_cpu, lse_cpu);
        try gpu.sparseMqaAttnFwd(mqa, y_gpu, lse_gpu);

        for ([_]bool{ false, true }) |all_zero| {
            const dy = try alloc.alloc(f32, q.len);
            @memset(dy, 0);
            if (!all_zero) {
                for (0..dim) |d_i| dy[d_i] = 1e-6 * (if (d_i % 2 == 0) @as(f32, 1.0) else @as(f32, -0.5));
            }

            const dq_cpu = try alloc.alloc(f32, q.len);
            const dkv_cpu = try alloc.alloc(f32, kv.len);
            const dckv_cpu = try alloc.alloc(f32, ckv.len);
            const dsink_cpu = try alloc.alloc(f32, heads);
            const dq_gpu = try alloc.alloc(f32, q.len);
            const dkv_gpu = try alloc.alloc(f32, kv.len);
            const dckv_gpu = try alloc.alloc(f32, ckv.len);
            const dsink_gpu = try alloc.alloc(f32, heads);
            @memset(dq_cpu, 0);
            @memset(dkv_cpu, 0);
            @memset(dckv_cpu, 0);
            @memset(dsink_cpu, 0);
            @memset(dq_gpu, 0);
            @memset(dkv_gpu, 0);
            @memset(dckv_gpu, 0);
            @memset(dsink_gpu, 0);

            try cpu.sparseMqaAttnBwd(mqa, y_cpu, dy, lse_cpu, .{ .dq = dq_cpu, .dkv = dkv_cpu, .dckv = dckv_cpu, .dsink = dsink_cpu });
            try gpu.sparseMqaAttnBwd(mqa, y_gpu, dy, lse_gpu, .{ .dq = dq_gpu, .dkv = dkv_gpu, .dckv = dckv_gpu, .dsink = dsink_gpu });

            for (dq_cpu, dq_gpu) |e, g| {
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(e, g, 1e-7 * (1 + @abs(e)));
            }
            for (dkv_cpu, dkv_gpu) |e, g| {
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(e, g, 1e-7 * (1 + @abs(e)));
            }
            for (dckv_cpu, dckv_gpu) |e, g| {
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(e, g, 1e-7 * (1 + @abs(e)));
            }
            for (dsink_cpu, dsink_gpu) |e, g| {
                try testing.expect(std.math.isFinite(g));
                try testing.expectApproxEqAbs(e, g, 1e-7 * (1 + @abs(e)));
            }
        }
    }

    // 2. routerFwd with an all-NaN logit row must never OOB or emit sentinel 0xFFFFFFFF.
    {
        const rows: usize = 2;
        const exps: usize = 8;
        const k: usize = 2;
        const logits = try alloc.alloc(f32, rows * exps);
        const bias = try alloc.alloc(f32, exps);
        @memset(logits[0..exps], std.math.nan(f32));
        for (0..exps) |j| {
            logits[exps + j] = @as(f32, @floatFromInt(j)) * 0.25 - 0.5;
            bias[j] = 0.05 * @as(f32, @floatFromInt(exps - j));
        }
        var ids_cpu: [rows * k]u32 = undefined;
        var sc_cpu: [rows * k]f32 = undefined;
        var w_cpu: [rows * k]f32 = undefined;
        var ids_gpu: [rows * k]u32 = undefined;
        var sc_gpu: [rows * k]f32 = undefined;
        var w_gpu: [rows * k]f32 = undefined;
        try cpu.routerFwd(logits, bias, &ids_cpu, &sc_cpu, &w_cpu, rows, exps, k, 1.5);
        try gpu.routerFwd(logits, bias, &ids_gpu, &sc_gpu, &w_gpu, rows, exps, k, 1.5);
        for (ids_gpu) |id| try testing.expect(id < exps);
        try testing.expectEqualSlices(u32, ids_cpu[k..], ids_gpu[k..]);
        for (w_cpu[k..], w_gpu[k..]) |e, g| try testing.expectApproxEqAbs(e, g, 1e-5);
    }
}

test "tune_host: tune_ops sparseMqa FP32 precision contract (large >65504, sub-FP16, near-tied) and zeroF32 stream ordering (CPU-only)" {
    // 1. Verify zeroF32 routes small slices to GPU whenever a stream is active.
    var fake_ctx: metal_ctx.Ctx = undefined;
    var ops_cpu = try Ops.init(testing.allocator, null);
    defer ops_cpu.deinit();
    try testing.expect(!ops_cpu.shouldZeroOnGpu(128));
    try testing.expect(!ops_cpu.shouldZeroOnGpu(100_000));

    var ops_gpu = Ops{ .allocator = testing.allocator, .ctx = &fake_ctx };
    try testing.expect(!ops_gpu.shouldZeroOnGpu(128));
    try testing.expect(ops_gpu.shouldZeroOnGpu(65536));
    ops_gpu.stream = .{ .ctx = &fake_ctx, .ops = &ops_gpu };
    try testing.expect(ops_gpu.shouldZeroOnGpu(128));
    ops_gpu.stream = null;

    // 2. Verify MQA FP32 contract on inputs that overflow/collapse under FP16:
    //    - Large finite FP32 values > 65504 (100000.0) paired with sub-FP16 normal 1e-5 -> O(1) dot product.
    //    - Near-tied scores differing by ~1e-4 where FP16 would collapse them to equal weights.
    const rows: usize = 2;
    const heads: usize = 2;
    const dim: usize = 4;
    const seq_len: usize = 2;
    const q = [_]f32{
        // row 0, head 0: pairs with kv[0]=1e5 -> score ~ 1.0 * scale; non-FP16-representable 1e-5
        1e-5, 1.0 + 1e-4, 0.0, 0.0,
        // row 0, head 1
        2e-5, 1.0,        0.0, 0.0,
        // row 1, head 0: near-tied scores between kv[0] and kv[1]
        1e-5, 1.0002,     0.0, 0.0,
        // row 1, head 1
        1e-5, 1.0001,     0.0, 0.0,
    };
    const kv = [_]f32{
        100_000.0, 1.0,    0.25,  -0.5,
        100_000.0, 1.0005, -0.25, 0.5,
    };
    // Use sink=0 so row 0 (single causal key) has O(1) sink mass rather than
    // 1-prob ~ 1.7e-5 cancellation magnified by kv[0]=1e5 in dq.
    const sink = [_]f32{ 0.0, 0.0 };
    const mqa = Mqa{
        .q = &q,
        .kv = &kv,
        .ckv = &.{},
        .sel = &.{},
        .sink = &sink,
        .dim = dim,
        .seq_len = seq_len,
        .window = 2,
    };
    var y: [q.len]f32 = undefined;
    var lse: [rows * heads]f32 = undefined;
    try ops_cpu.sparseMqaAttnFwd(mqa, &y, &lse);
    for (y) |v| try testing.expect(std.math.isFinite(v));
    for (lse) |v| try testing.expect(std.math.isFinite(v));
    // Row 1 head 0 has kv[1] score strictly higher than kv[0] by 1.0002 * 0.0005 * 0.5 > 0,
    // so y[row1,h0,2] must shift strictly negative (toward kv[1][2] = -0.25 vs kv[0][2] = +0.25).
    try testing.expect(y[2 * dim + 2] < 0.0);

    var dy: [q.len]f32 = undefined;
    for (&dy, 0..) |*v, i| v.* = if (i % 2 == 0) 0.125 else -0.25;
    var dq: [q.len]f32 = @splat(0);
    var dkv: [kv.len]f32 = @splat(0);
    var dsink: [heads]f32 = @splat(0);
    try ops_cpu.sparseMqaAttnBwd(mqa, &y, &dy, &lse, .{ .dq = &dq, .dkv = &dkv, .dckv = &.{}, .dsink = &dsink });
    for (dq) |v| try testing.expect(std.math.isFinite(v));
    for (dkv) |v| try testing.expect(std.math.isFinite(v));
    for (dsink) |v| try testing.expect(std.math.isFinite(v));
}

test "tune_gpu: sparseMqa default FP32 Metal parity on >65504 and near-tied inputs + zeroF32 stream ordering" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    var cpu = try Ops.init(testing.allocator, null);
    defer cpu.deinit();
    var gpu = try Ops.init(testing.allocator, ctx);
    defer gpu.deinit();

    // 1. MQA FP32 Metal parity on inputs that would overflow or collapse in FP16.
    const rows: usize = 2;
    const heads: usize = 2;
    const dim: usize = 4;
    const q = [_]f32{
        1e-5, 1.0 + 1e-4, 0.0, 0.0,
        2e-5, 1.0,        0.0, 0.0,
        1e-5, 1.0002,     0.0, 0.0,
        1e-5, 1.0001,     0.0, 0.0,
    };
    const kv = [_]f32{
        100_000.0, 1.0,    0.25,  -0.5,
        100_000.0, 1.0005, -0.25, 0.5,
    };
    // Use sink=0 so row 0 (single causal key) has O(1) sink mass rather than
    // 1-prob ~ 1.7e-5 cancellation magnified by kv[0]=1e5 in dq.
    const sink = [_]f32{ 0.0, 0.0 };
    const mqa = Mqa{ .q = &q, .kv = &kv, .ckv = &.{}, .sel = &.{}, .sink = &sink, .dim = dim, .seq_len = 2, .window = 2 };
    var y_cpu: [q.len]f32 = undefined;
    var lse_cpu: [rows * heads]f32 = undefined;
    var y_gpu: [q.len]f32 = undefined;
    var lse_gpu: [rows * heads]f32 = undefined;
    try cpu.sparseMqaAttnFwd(mqa, &y_cpu, &lse_cpu);
    try gpu.sparseMqaAttnFwd(mqa, &y_gpu, &lse_gpu);
    for (y_cpu, y_gpu) |e, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    }
    for (lse_cpu, lse_gpu) |e, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(e, g, 1e-5 * (1 + @abs(e)));
    }
    // Pair coord 0 (kv = 100000) with 1e-5 so dy·kv is O(1) without artificial
    // 16-bit FP32 cancellation in (dy·kv - dy·y) on identical 100000 keys.
    var dy: [q.len]f32 = undefined;
    for (&dy, 0..) |*v, i| v.* = switch (i % dim) {
        0 => 1e-5,
        1 => -0.25,
        2 => 0.125,
        else => -0.5,
    };
    var dq_cpu: [q.len]f32 = @splat(0);
    var dkv_cpu: [kv.len]f32 = @splat(0);
    var dsink_cpu: [heads]f32 = @splat(0);
    var dq_gpu: [q.len]f32 = @splat(0);
    var dkv_gpu: [kv.len]f32 = @splat(0);
    var dsink_gpu: [heads]f32 = @splat(0);
    try cpu.sparseMqaAttnBwd(mqa, &y_cpu, &dy, &lse_cpu, .{ .dq = &dq_cpu, .dkv = &dkv_cpu, .dckv = &.{}, .dsink = &dsink_cpu });
    try gpu.sparseMqaAttnBwd(mqa, &y_gpu, &dy, &lse_gpu, .{ .dq = &dq_gpu, .dkv = &dkv_gpu, .dckv = &.{}, .dsink = &dsink_gpu });
    for (dq_cpu, dq_gpu) |e, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));
    }
    for (dkv_cpu, dkv_gpu) |e, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));
    }
    for (dsink_cpu, dsink_gpu) |e, g| {
        try testing.expect(std.math.isFinite(g));
        try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));
    }

    // 2. zeroF32 inside an open stream must order after queued GPU writes even for <65536 floats.
    var arena = metal_ctx.UnifiedArena.init(ctx, 1 << 20);
    defer arena.deinit();
    gpu.registerArena(&arena);
    defer gpu.clearArenas();
    const dst = try arena.alloc(f32, 256);
    const src = try arena.alloc(f32, 256);
    @memset(dst, 1.0);
    @memset(src, 3.0);
    gpu.beginStream();
    defer gpu.endStreamNoErr();
    try gpu.axpyF32(dst, src, 2.0);
    try gpu.zeroF32(dst);
    try gpu.endStream();
    for (dst) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "tune_host: CPU gemm and narrow linear BLAS path matches scalar reference" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = try Ops.init(alloc, null);
    defer cpu.deinit();

    // 1. gemmF32 and gemmBf16 on non-pow2 shape with m*n*k = 7429 >= 4096 across all (ta, tb, add).
    const m: usize = 17;
    const n: usize = 19;
    const k: usize = 23;
    const a_buf = try alloc.alloc(f32, m * k);
    const b_f32 = try alloc.alloc(f32, k * n);
    const b_bf16 = try alloc.alloc(u16, k * n);
    fillProbe(a_buf, 101);
    fillProbe(b_f32, 203);
    for (b_bf16, b_f32) |*dst, v| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    const y_got = try alloc.alloc(f32, m * n);
    const y_ref = try alloc.alloc(f32, m * n);
    for ([_]bool{ false, true }) |ta| {
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |add| {
                // F32
                fillProbe(y_got, 307);
                @memcpy(y_ref, y_got);
                try cpu.gemmF32(a_buf, b_f32, y_got, m, n, k, ta, tb, add);
                for (0..m) |i| for (0..n) |j| {
                    var sum: f32 = 0;
                    for (0..k) |h| sum += a_buf[if (ta) h * m + i else i * k + h] * b_f32[if (tb) j * k + h else h * n + j];
                    y_ref[i * n + j] = if (add) y_ref[i * n + j] + sum else sum;
                };
                for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));

                // BF16
                fillProbe(y_got, 409);
                @memcpy(y_ref, y_got);
                try cpu.gemm(a_buf, @as([]const u16, b_bf16), y_got, m, n, k, ta, tb, add);
                for (0..m) |i| for (0..n) |j| {
                    var sum: f32 = 0;
                    for (0..k) |h| {
                        const w: f32 = @bitCast(@as(u32, b_bf16[if (tb) j * k + h else h * n + j]) << 16);
                        sum += a_buf[if (ta) h * m + i else i * k + h] * w;
                    }
                    y_ref[i * n + j] = if (add) y_ref[i * n + j] + sum else sum;
                };
                for (y_ref, y_got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * (1 + @abs(e)));
            }
        }
    }

    // 2. narrow (f16) grouped linear with m*n*k = 32768 >= 4096 (g=2 exercises strided lda/ldc).
    const lm: usize = 2;
    const lg: usize = 2;
    const lk: usize = 128;
    const ln: usize = 128;
    const x = try alloc.alloc(f32, lm * lg * lk);
    const w_f16 = try alloc.alloc(f16, lg * lk * ln);
    const left = try alloc.alloc(f32, lg * lk);
    const right = try alloc.alloc(f32, lg * ln);
    fillProbe(x, 503);
    fillProbe(left, 607);
    fillProbe(right, 709);
    for (w_f16, 0..) |*dst, idx| dst.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 29)) - 14)) * 0.05);
    const ly_got = try alloc.alloc(f32, lm * lg * ln);
    const lz_got = try alloc.alloc(f32, lm * lg * ln);
    try cpu.linear(x, @as([]const f16, w_f16), left, right, ly_got, lz_got, null, lm, lg, lk, ln, false, false);
    // Replicate scalar pre-matmul + matmul + post-hadamard/scale
    const tmp = try alloc.alloc(f32, lm * lg * lk);
    for (0..tmp.len) |i| tmp[i] = x[i] * Ops.operand(true, left[i % (lg * lk)]);
    try cpu.hadamard128(tmp, lm, lg * lk);
    for (tmp) |*v| v.* = Ops.operand(true, v.*);
    const lz_ref = try alloc.alloc(f32, lm * lg * ln);
    for (0..lm * lg) |r| {
        const bank = w_f16[r % lg * lk * ln ..];
        for (0..ln) |j| {
            var acc: f32 = 0;
            for (0..lk) |i| acc += tmp[r * lk + i] * @as(f32, bank[i * ln + j]);
            lz_ref[r * ln + j] = Ops.operand(true, acc);
        }
    }
    try cpu.hadamard128(lz_ref, lm, lg * ln);
    for (lz_ref, lz_got) |e, g| try testing.expectApproxEqAbs(e, g, 5e-3 * (1 + @abs(e)));
    for (0..lm * lg * ln) |i| {
        const ref_y = lz_ref[i] * Ops.operand(true, right[i % (lg * ln)]);
        try testing.expectApproxEqAbs(ref_y, ly_got[i], 5e-3 * (1 + @abs(ref_y)));
    }
}
