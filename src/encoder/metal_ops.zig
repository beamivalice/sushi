//! Direct-Metal numerical primitives for `src/encoder/` (Hessians, trunk Grams, zero-copy mmap):
//! - Exact IEEE-754 FP32 GEMM (`NN`, `TN`, `NT`) via `simdgroup_float8x8` compiled with `MTLMathModeSafe`
//!   (TF32 truncation is structurally impossible).
//! - BF16->FP32 GEMM (`NN`) via `simdgroup_bfloat8x8` with FP32 accumulation (for MXFP4->BF16 down projections).
//! - Upper-triangle blocked SYRK (`C = scale * (A^T @ A) + beta * C`) accepting F32 or BF16 inputs directly
//!   and writing bitwise-symmetric output (~1.7-1.9x fewer FLOPs than full GEMM).
//! - Fused `gather_cast_f32`, `gather_bf16`, `fused_swiglu_clamp_f32`, `sub_f32`, and `dot_partial_f32`
//!   (supporting `quadForm` and `relErr`).
//! - Zero-copy `mmap` -> `metal.Device.wrap` (`MappedMatrix`).
const std = @import("std");
const metal_ctx = @import("metal_ctx.zig");
pub const metal = metal_ctx.metal;

pub const Error = error{
    OpsBadShape,
    OpsFileMissing,
    OpsFileShort,
    OpsMmapFailed,
} || metal.Error || std.mem.Allocator.Error;

pub const DType = enum(u8) {
    f32,
    bf16,

    pub fn itemsize(self: DType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

/// Non-owning view of a row-major 2D matrix `[rows, cols]` inside a unified-memory `metal.Buffer`.
pub const MatrixView = struct {
    buf: metal.Buffer,
    byte_offset: usize = 0,
    rows: usize,
    cols: usize,
    dtype: DType,

    pub fn byteLen(self: MatrixView) usize {
        return self.rows * self.cols * self.dtype.itemsize();
    }
};

/// Pooled unified-memory 2D matrix owned by the caller.
pub const OwnedMatrix = struct {
    ctx: *metal_ctx.Ctx,
    entry: metal_ctx.PoolEntry,
    rows: usize,
    cols: usize,
    dtype: DType,

    pub fn view(self: OwnedMatrix) MatrixView {
        return .{
            .buf = self.entry.buf,
            .byte_offset = 0,
            .rows = self.rows,
            .cols = self.cols,
            .dtype = self.dtype,
        };
    }

    pub fn slice(self: OwnedMatrix, comptime T: type) []T {
        const count = self.rows * self.cols;
        const raw = self.entry.buf.bytes()[0 .. count * @sizeOf(T)];
        return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(raw)));
    }

    pub fn deinit(self: *OwnedMatrix) void {
        self.ctx.releasePooled(self.entry);
    }
};

/// Read-only zero-copy `mmap`ped capture matrix wrapped in a `metal.Buffer` (with safe fallback copy
/// if Metal refuses `newBufferWithBytesNoCopy`).
pub const MappedMatrix = struct {
    ctx: *metal_ctx.Ctx,
    buf: metal.Buffer,
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
    tracked_cap: usize = 0,
    rows: usize,
    cols: usize,
    dtype: DType,

    pub fn view(self: MappedMatrix) MatrixView {
        return .{
            .buf = self.buf,
            .byte_offset = 0,
            .rows = self.rows,
            .cols = self.cols,
            .dtype = self.dtype,
        };
    }

    pub fn deinit(self: *MappedMatrix) void {
        // Release (or quarantine on stalled/retired Metal 4 queues) the Metal buffer and commit
        // residency removal BEFORE unmapping the backing pages.
        self.ctx.releaseMapped(self.buf, self.tracked_cap, self.mapped);
        self.mapped = null;
    }
};

pub fn uploadF32(ctx: *metal_ctx.Ctx, data: []const f32, rows: usize, cols: usize) Error!OwnedMatrix {
    if (data.len != rows * cols) return error.OpsBadShape;
    const entry = try ctx.acquirePooled(@max(data.len * @sizeOf(f32), 16));
    if (data.len > 0) @memcpy(entry.buf.bytes()[0 .. data.len * @sizeOf(f32)], std.mem.sliceAsBytes(data));
    return .{ .ctx = ctx, .entry = entry, .rows = rows, .cols = cols, .dtype = .f32 };
}

pub fn uploadBf16(ctx: *metal_ctx.Ctx, data: []const u16, rows: usize, cols: usize) Error!OwnedMatrix {
    if (data.len != rows * cols) return error.OpsBadShape;
    const entry = try ctx.acquirePooled(@max(data.len * @sizeOf(u16), 16));
    if (data.len > 0) @memcpy(entry.buf.bytes()[0 .. data.len * @sizeOf(u16)], std.mem.sliceAsBytes(data));
    return .{ .ctx = ctx, .entry = entry, .rows = rows, .cols = cols, .dtype = .bf16 };
}

/// Maps `path` read-only and wraps the page-aligned mapping into a Metal buffer without copying.
pub fn mapFile(a: std.mem.Allocator, ctx: *metal_ctx.Ctx, path: []const u8, rows: usize, cols: usize, dtype: DType) Error!MappedMatrix {
    const need_bytes = rows * cols * dtype.itemsize();
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpsFileMissing;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.OpsFileMissing;
    if (st.size < 0) return error.OpsFileShort;
    const file_size: usize = @intCast(st.size);
    if (file_size < need_bytes) return error.OpsFileShort;
    if (need_bytes == 0) {
        const buf = try ctx.allocTracked(16);
        return .{ .ctx = ctx, .buf = buf, .mapped = null, .tracked_cap = 16, .rows = rows, .cols = cols, .dtype = dtype };
    }

    const mapped_raw = std.c.mmap(null, need_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    if (mapped_raw == std.c.MAP_FAILED) return error.OpsMmapFailed;
    const mapped_ptr: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(mapped_raw));
    const mapped_slice = mapped_ptr[0..need_bytes];

    if (ctx.dev.wrap(mapped_ptr, need_bytes)) |buf| {
        return .{
            .ctx = ctx,
            .buf = buf,
            .mapped = mapped_slice,
            .tracked_cap = 0,
            .rows = rows,
            .cols = cols,
            .dtype = dtype,
        };
    } else |_| {
        // Fallback when Metal refuses wrapping (e.g. non-page-compatible backing): copy once into tracked buffer.
        defer _ = std.c.munmap(mapped_slice.ptr, mapped_slice.len);
        const buf = try ctx.allocTracked(need_bytes);
        @memcpy(buf.bytes()[0..need_bytes], mapped_slice);
        return .{
            .ctx = ctx,
            .buf = buf,
            .mapped = null,
            .tracked_cap = need_bytes,
            .rows = rows,
            .cols = cols,
            .dtype = dtype,
        };
    }
}

/// Capture rows read asynchronously on a background thread via pure POSIX `mmap(MAP_ANONYMOUS)` +
/// chunked `pread` (zero Metal calls, no page-fault stalls during GPU kernels), then zero-copy
/// wrapped into a `MappedMatrix` on the main thread via `intoMappedMatrix`.
pub const PrefetchedMatrix = struct {
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
    need_bytes: usize = 0,
    rows: usize,
    cols: usize,
    dtype: DType,

    pub fn read(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: DType) Error!PrefetchedMatrix {
        const need_bytes = rows * cols * dtype.itemsize();
        const z = try a.dupeSentinel(u8, path, 0);
        defer a.free(z);
        const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpsFileMissing;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.OpsFileMissing;
        if (st.size < 0) return error.OpsFileShort;
        const file_size: usize = @intCast(st.size);
        if (file_size < need_bytes) return error.OpsFileShort;
        if (need_bytes == 0) {
            return .{ .mapped = null, .need_bytes = 0, .rows = rows, .cols = cols, .dtype = dtype };
        }
        const page = std.heap.pageSize();
        const mapped_len = std.mem.alignForward(usize, need_bytes, page);
        const mapped_raw = std.c.mmap(null, mapped_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        if (mapped_raw == std.c.MAP_FAILED) return error.OpsMmapFailed;
        const mapped_ptr: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(mapped_raw));
        const mapped_slice = mapped_ptr[0..mapped_len];
        errdefer _ = std.c.munmap(mapped_slice.ptr, mapped_slice.len);

        var done: usize = 0;
        const chunk: usize = 16 * 1024 * 1024;
        while (done < need_bytes) {
            const req = @min(need_bytes - done, chunk);
            const got = std.c.pread(fd, mapped_slice[done..].ptr, req, @intCast(done));
            if (got < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.OpsFileShort;
            }
            if (got == 0) return error.OpsFileShort;
            done += @intCast(got);
        }
        return .{ .mapped = mapped_slice, .need_bytes = need_bytes, .rows = rows, .cols = cols, .dtype = dtype };
    }

    pub fn rawBytes(self: *const PrefetchedMatrix) []const u8 {
        if (self.mapped) |m| return m[0..self.need_bytes];
        return &.{};
    }

    /// Main-thread Metal wrap; consumes the underlying mapping on every path.
    pub fn intoMappedMatrix(self: *PrefetchedMatrix, ctx: *metal_ctx.Ctx) Error!MappedMatrix {
        if (self.need_bytes == 0) {
            const buf = try ctx.allocTracked(16);
            return .{ .ctx = ctx, .buf = buf, .mapped = null, .tracked_cap = 16, .rows = self.rows, .cols = self.cols, .dtype = self.dtype };
        }
        const mapped_slice = self.mapped orelse return error.OpsFileMissing;
        self.mapped = null;
        if (ctx.dev.wrap(mapped_slice.ptr, mapped_slice.len)) |buf| {
            return .{
                .ctx = ctx,
                .buf = buf,
                .mapped = mapped_slice,
                .tracked_cap = 0,
                .rows = self.rows,
                .cols = self.cols,
                .dtype = self.dtype,
            };
        } else |_| {
            defer _ = std.c.munmap(mapped_slice.ptr, mapped_slice.len);
            const buf = try ctx.allocTracked(self.need_bytes);
            @memcpy(buf.bytes()[0..self.need_bytes], mapped_slice[0..self.need_bytes]);
            return .{
                .ctx = ctx,
                .buf = buf,
                .mapped = null,
                .tracked_cap = self.need_bytes,
                .rows = self.rows,
                .cols = self.cols,
                .dtype = self.dtype,
            };
        }
    }

    pub fn deinit(self: *PrefetchedMatrix) void {
        if (self.mapped) |m| {
            _ = std.c.munmap(m.ptr, m.len);
            self.mapped = null;
        }
    }
};

// ── Metal shader library (compiled once with MTLMathModeSafe = exact IEEE-754 FP32) ─────────────────

const ops_prefix = "encoder_ops_v2";
const ops_entries = [_][:0]const u8{
    "gather_cast_f32",
    "gather_bf16",
    "fused_swiglu_clamp_f32",
    "syrk_ata_f32",
    "syrk_grouped_ata_f32",
    "syrk_indexed_batched_f32",
    "syrk_batched_ata_f32",
    "gemm_f32_nn",
    "gemm_f32_tn",
    "gemm_f32_nt",
    "gemm_f32_nn_batched_gu",
    "gemm_bf16_to_f32_nn_fallback",
    "gemm_bf16_to_f32_nn_batched_gu_fallback",
    "sub_f32",
    "dot_partial_f32",
};

const bf16_nax_prefix = ops_prefix ++ "_bf16_nax";
const bf16_nax_entries = [_][:0]const u8{
    "gemm_bf16_to_f32_nn_nax",
    "gemm_bf16_to_f32_nn_batched_gu_nax",
};
var bf16_nax_unavailable: std.atomic.Value(bool) = .init(false);

const bf16_fast_prefix = ops_prefix ++ "_bf16_fast";
const bf16_fast_entries = [_][:0]const u8{
    "gemm_bf16_to_f32_nn_fast",
    "gemm_bf16_to_f32_nn_batched_gu_fast",
};
var bf16_fast_unavailable: std.atomic.Value(bool) = .init(false);

pub const Pipelines = struct {
    gather_cast_f32: metal.Pipeline,
    gather_bf16: metal.Pipeline,
    fused_swiglu_clamp_f32: metal.Pipeline,
    syrk_ata_f32: metal.Pipeline,
    syrk_grouped_ata_f32: metal.Pipeline,
    syrk_indexed_batched_f32: metal.Pipeline,
    syrk_batched_ata_f32: metal.Pipeline,
    gemm_f32_nn: metal.Pipeline,
    gemm_f32_tn: metal.Pipeline,
    gemm_f32_nt: metal.Pipeline,
    gemm_f32_nn_batched_gu: metal.Pipeline,
    gemm_bf16_to_f32_nn: metal.Pipeline,
    gemm_bf16_to_f32_nn_batched_gu: metal.Pipeline,
    sub_f32: metal.Pipeline,
    dot_partial_f32: metal.Pipeline,
};

pub fn pipelines(ctx: *metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!Pipelines {
    return downPipelines(ctx, false);
}

pub fn downPipelines(ctx: *metal_ctx.Ctx, prefer_nax: bool) (metal.Error || error{OutOfMemory})!Pipelines {
    try ctx.compileEntries(ops_prefix, ops_msl, &ops_entries, true);
    const bf16_fallback = ctx.getCached(ops_prefix ++ ":gemm_bf16_to_f32_nn_fallback").?;
    const bf16_batched_fallback = ctx.getCached(ops_prefix ++ ":gemm_bf16_to_f32_nn_batched_gu_fallback").?;
    var bf16_pipe = bf16_fallback;
    var bf16_batched_pipe = bf16_batched_fallback;
    var nax = false;
    if (prefer_nax and !bf16_nax_unavailable.load(.acquire) and ctx.dev.supportsNax()) {
        if (ctx.compileEntriesVersion(bf16_nax_prefix, bf16_nax_msl, &bf16_nax_entries, true, true)) |_| {
            bf16_pipe = ctx.getCached(bf16_nax_prefix ++ ":gemm_bf16_to_f32_nn_nax").?;
            bf16_batched_pipe = ctx.getCached(bf16_nax_prefix ++ ":gemm_bf16_to_f32_nn_batched_gu_nax").?;
            nax = true;
        } else |err| {
            if (err != error.MetalCompile) return err;
            bf16_nax_unavailable.store(true, .release);
        }
    }
    if (!nax and !bf16_fast_unavailable.load(.acquire)) {
        if (ctx.compileEntries(bf16_fast_prefix, bf16_fast_msl, &bf16_fast_entries, true)) |_| {
            bf16_pipe = ctx.getCached(bf16_fast_prefix ++ ":gemm_bf16_to_f32_nn_fast").?;
            bf16_batched_pipe = ctx.getCached(bf16_fast_prefix ++ ":gemm_bf16_to_f32_nn_batched_gu_fast").?;
        } else |err| {
            if (err != error.MetalCompile) return err;
            bf16_fast_unavailable.store(true, .release);
        }
    }
    return .{
        .gather_cast_f32 = ctx.getCached(ops_prefix ++ ":gather_cast_f32").?,
        .gather_bf16 = ctx.getCached(ops_prefix ++ ":gather_bf16").?,
        .fused_swiglu_clamp_f32 = ctx.getCached(ops_prefix ++ ":fused_swiglu_clamp_f32").?,
        .syrk_ata_f32 = ctx.getCached(ops_prefix ++ ":syrk_ata_f32").?,
        .syrk_grouped_ata_f32 = ctx.getCached(ops_prefix ++ ":syrk_grouped_ata_f32").?,
        .syrk_indexed_batched_f32 = ctx.getCached(ops_prefix ++ ":syrk_indexed_batched_f32").?,
        .syrk_batched_ata_f32 = ctx.getCached(ops_prefix ++ ":syrk_batched_ata_f32").?,
        .gemm_f32_nn = ctx.getCached(ops_prefix ++ ":gemm_f32_nn").?,
        .gemm_f32_tn = ctx.getCached(ops_prefix ++ ":gemm_f32_tn").?,
        .gemm_f32_nt = ctx.getCached(ops_prefix ++ ":gemm_f32_nt").?,
        .gemm_f32_nn_batched_gu = ctx.getCached(ops_prefix ++ ":gemm_f32_nn_batched_gu").?,
        .gemm_bf16_to_f32_nn = bf16_pipe,
        .gemm_bf16_to_f32_nn_batched_gu = bf16_batched_pipe,
        .sub_f32 = ctx.getCached(ops_prefix ++ ":sub_f32").?,
        .dot_partial_f32 = ctx.getCached(ops_prefix ++ ":dot_partial_f32").?,
    };
}

pub const ExpertSyrkMeta = extern struct {
    row_off: u32,
    m: u32,
    out_idx: u32,
    scale: f32,
};

pub const ExpertGemmMeta = extern struct {
    row_off: u32,
    m: u32,
    w_idx: u32,
    _pad: u32 = 0,
};

const SyrkIndexedBatchedParams = extern struct {
    src_rows: u32,
    n: u32,
    nb: u32,
    is_bf16: u32,
    nv: u32,
    _pad: u32 = 0,
};

const SyrkBatchedParams = extern struct {
    n: u32,
    nb: u32,
    nv: u32,
    _pad: u32 = 0,
};

const GemmBatchedGuParams = extern struct {
    n: u32,
    k: u32,
    nb_n: u32,
    nv: u32,
};

const GatherParams = extern struct {
    m: u32,
    cols: u32,
    src_rows: u32,
    is_bf16: u32,
};

const SwigluParams = extern struct {
    rows: u32,
    cols: u32,
    limit: f32,
    post_silu_clamp: u32,
    /// 0: SwiGLU of `g` and `u`; 1: NemoChonk's `relu(limit tanh(g / limit))^2`, no `u`.
    relu2: u32 = 0,
};

const SyrkParams = extern struct {
    m: u32,
    n: u32,
    nb: u32,
    is_bf16: u32,
    scale: f32,
    beta: f32,
};

const SyrkGroupedParams = extern struct {
    m: u32,
    groups: u32,
    n: u32,
    nb: u32,
    is_bf16: u32,
    _pad: u32 = 0,
    scale: f32,
    beta: f32,
};

const GemmParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
    alpha: f32,
    beta: f32,
};

const SubParams = extern struct {
    rows: u32,
    cols: u32,
};

const DotParams = extern struct {
    count: u64,
};

pub inline fn barrierIfM3(pass: metal.Pass) void {
    if (!pass.isMetal4()) pass.memoryBarrier();
}

pub const Trans = enum { nn, tn, nt };

// ── Pass-level encoders (composable inside a single command buffer) ──────────────────────────────────

pub fn encodeGatherF32(
    pass: metal.Pass,
    pipes: Pipelines,
    src: MatrixView,
    idx_buf: metal.Buffer,
    idx_offset: usize,
    dst_buf: metal.Buffer,
    dst_offset: usize,
    m: usize,
) void {
    if (m == 0 or src.cols == 0) return;
    const p = GatherParams{
        .m = @intCast(m),
        .cols = @intCast(src.cols),
        .src_rows = @intCast(src.rows),
        .is_bf16 = @intFromBool(src.dtype == .bf16),
    };
    pass.pipeline(pipes.gather_cast_f32);
    pass.buffer(src.buf, src.byte_offset, 0);
    pass.buffer(idx_buf, idx_offset, 1);
    pass.buffer(dst_buf, dst_offset, 2);
    pass.constant(p, 3);
    const tx: usize = @min(src.cols, 256);
    pass.dispatch(.{ .x = src.cols, .y = m }, .{ .x = tx, .y = 1 });
}

pub fn encodeGatherBf16(
    pass: metal.Pass,
    pipes: Pipelines,
    src: MatrixView,
    idx_buf: metal.Buffer,
    idx_offset: usize,
    dst_buf: metal.Buffer,
    dst_offset: usize,
    m: usize,
) void {
    if (m == 0 or src.cols == 0) return;
    std.debug.assert(src.dtype == .bf16);
    const p = GatherParams{
        .m = @intCast(m),
        .cols = @intCast(src.cols),
        .src_rows = @intCast(src.rows),
        .is_bf16 = 1,
    };
    pass.pipeline(pipes.gather_bf16);
    pass.buffer(src.buf, src.byte_offset, 0);
    pass.buffer(idx_buf, idx_offset, 1);
    pass.buffer(dst_buf, dst_offset, 2);
    pass.constant(p, 3);
    const tx: usize = @min(src.cols, 256);
    pass.dispatch(.{ .x = src.cols, .y = m }, .{ .x = tx, .y = 1 });
}

pub fn encodeSwiglu(
    pass: metal.Pass,
    pipes: Pipelines,
    g_buf: metal.Buffer,
    g_offset: usize,
    u_buf: metal.Buffer,
    u_offset: usize,
    out_buf: metal.Buffer,
    out_offset: usize,
    rows: usize,
    cols: usize,
    limit: f32,
    post_silu_clamp: bool,
) void {
    if (rows == 0 or cols == 0) return;
    const p = SwigluParams{
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .limit = limit,
        .post_silu_clamp = @intFromBool(post_silu_clamp),
    };
    pass.pipeline(pipes.fused_swiglu_clamp_f32);
    pass.buffer(g_buf, g_offset, 0);
    pass.buffer(u_buf, u_offset, 1);
    pass.buffer(out_buf, out_offset, 2);
    pass.constant(p, 3);
    const tx: usize = @min(cols, 256);
    pass.dispatch(.{ .x = cols, .y = rows }, .{ .x = tx, .y = 1 });
}

/// `out[rows, cols] = relu(c tanh(g / c))^2` in f32: a two-projection (NemoChonk) expert's down input from its gate
/// products, through `fused_swiglu_clamp_f32`'s `relu2` mode.
pub fn encodeRelu2Clamp(pass: metal.Pass, pipes: Pipelines, g_buf: metal.Buffer, g_offset: usize, out_buf: metal.Buffer, out_offset: usize, rows: usize, cols: usize, c: f32) void {
    if (rows == 0 or cols == 0) return;
    const p = SwigluParams{ .rows = @intCast(rows), .cols = @intCast(cols), .limit = c, .post_silu_clamp = 0, .relu2 = 1 };
    pass.pipeline(pipes.fused_swiglu_clamp_f32);
    pass.buffer(g_buf, g_offset, 0);
    pass.buffer(g_buf, g_offset, 1);
    pass.buffer(out_buf, out_offset, 2);
    pass.constant(p, 3);
    const tx: usize = @min(cols, 256);
    pass.dispatch(.{ .x = cols, .y = rows }, .{ .x = tx, .y = 1 });
}

/// Encodes upper-triangle blocked SYRK: `C[n, n] = scale * (A^T @ A) + beta * C` (mirrored to lower triangle).
/// `A` has shape `[m, n]` with dtype `f32` or `bf16`.
pub fn encodeSyrkAta(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    a_dtype: DType,
    c_buf: metal.Buffer,
    c_offset: usize,
    m: usize,
    n: usize,
    scale: f32,
    beta: f32,
) void {
    if (n == 0) return;
    const nb: usize = (n + 63) / 64;
    const n_tri: usize = nb * (nb + 1) / 2;
    const p = SyrkParams{
        .m = @intCast(m),
        .n = @intCast(n),
        .nb = @intCast(nb),
        .is_bf16 = @intFromBool(a_dtype == .bf16),
        .scale = scale,
        .beta = beta,
    };
    pass.pipeline(pipes.syrk_ata_f32);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(c_buf, c_offset, 1);
    pass.constant(p, 2);
    pass.dispatchGroups(.{ .x = n_tri }, .{ .x = 128 });
}

/// Encodes grouped upper-triangle blocked SYRK:
/// `C[g, n, n] = scale * (A[:, g, :]^T @ A[:, g, :]) + beta * C[g, n, n]`
/// where `A` is row-major `[m, groups, n]` (`f32` or `bf16`) and `C` is `[groups, n, n]` (`f32`).
pub fn encodeSyrkGroupedAta(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    a_dtype: DType,
    c_buf: metal.Buffer,
    c_offset: usize,
    m: usize,
    groups: usize,
    n: usize,
    scale: f32,
    beta: f32,
) void {
    if (groups == 0 or n == 0) return;
    const nb: usize = (n + 63) / 64;
    const n_tri: usize = nb * (nb + 1) / 2;
    const p = SyrkGroupedParams{
        .m = @intCast(m),
        .groups = @intCast(groups),
        .n = @intCast(n),
        .nb = @intCast(nb),
        .is_bf16 = @intFromBool(a_dtype == .bf16),
        .scale = scale,
        .beta = beta,
    };
    pass.pipeline(pipes.syrk_grouped_ata_f32);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(c_buf, c_offset, 1);
    pass.constant(p, 2);
    pass.dispatchGroups(.{ .x = n_tri, .y = groups }, .{ .x = 128 });
}

/// Encodes exact IEEE-754 FP32 GEMM: `C[m, n] = alpha * op(A) @ op(B) + beta * C`.
pub fn encodeGemmF32(
    pass: metal.Pass,
    pipes: Pipelines,
    trans: Trans,
    a_buf: metal.Buffer,
    a_offset: usize,
    b_buf: metal.Buffer,
    b_offset: usize,
    c_buf: metal.Buffer,
    c_offset: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) void {
    if (m == 0 or n == 0) return;
    const p = GemmParams{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .alpha = alpha,
        .beta = beta,
    };
    const pipe = switch (trans) {
        .nn => pipes.gemm_f32_nn,
        .tn => pipes.gemm_f32_tn,
        .nt => pipes.gemm_f32_nt,
    };
    pass.pipeline(pipe);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(b_buf, b_offset, 1);
    pass.buffer(c_buf, c_offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = (n + 63) / 64, .y = (m + 63) / 64 }, .{ .x = 128 });
}

/// Encodes BF16->FP32 GEMM: `C_f32[m, n] = A_bf16[m, k] @ B_bf16[k, n]`.
pub fn encodeGemmBf16ToF32(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    b_buf: metal.Buffer,
    b_offset: usize,
    c_buf: metal.Buffer,
    c_offset: usize,
    m: usize,
    n: usize,
    k: usize,
) void {
    if (m == 0 or n == 0) return;
    const p = GemmParams{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .alpha = 1.0,
        .beta = 0.0,
    };
    pass.pipeline(pipes.gemm_bf16_to_f32_nn);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(b_buf, b_offset, 1);
    pass.buffer(c_buf, c_offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = (n + 63) / 64, .y = (m + 63) / 64 }, .{ .x = 128 });
}

pub fn encodeSubF32(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    b_buf: metal.Buffer,
    b_offset: usize,
    out_buf: metal.Buffer,
    out_offset: usize,
    rows: usize,
    cols: usize,
) void {
    if (rows == 0 or cols == 0) return;
    const p = SubParams{ .rows = @intCast(rows), .cols = @intCast(cols) };
    pass.pipeline(pipes.sub_f32);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(b_buf, b_offset, 1);
    pass.buffer(out_buf, out_offset, 2);
    pass.constant(p, 3);
    const tx: usize = @min(cols, 256);
    pass.dispatch(.{ .x = cols, .y = rows }, .{ .x = tx, .y = 1 });
}

const dot_max_tgs: usize = 256;

pub fn encodeDotPartialF32(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    b_buf: metal.Buffer,
    b_offset: usize,
    partials_buf: metal.Buffer,
    partials_offset: usize,
    count: usize,
) usize {
    if (count == 0) return 0;
    const n_tgs: usize = @min(dot_max_tgs, (count + 255) / 256);
    const p = DotParams{ .count = @intCast(count) };
    pass.pipeline(pipes.dot_partial_f32);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(b_buf, b_offset, 1);
    pass.buffer(partials_buf, partials_offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = n_tgs }, .{ .x = 256 });
    return n_tgs;
}

pub fn encodeSyrkIndexedBatched(
    pass: metal.Pass,
    pipes: Pipelines,
    src: MatrixView,
    idx_buf: metal.Buffer,
    idx_offset: usize,
    meta_buf: metal.Buffer,
    meta_offset: usize,
    c_buf: metal.Buffer,
    c_offset: usize,
    nv: usize,
) void {
    if (nv == 0 or src.cols == 0) return;
    const nb: usize = (src.cols + 63) / 64;
    const n_tri: usize = nb * (nb + 1) / 2;
    const p = SyrkIndexedBatchedParams{
        .src_rows = @intCast(src.rows),
        .n = @intCast(src.cols),
        .nb = @intCast(nb),
        .is_bf16 = @intFromBool(src.dtype == .bf16),
        .nv = @intCast(nv),
    };
    pass.pipeline(pipes.syrk_indexed_batched_f32);
    pass.buffer(src.buf, src.byte_offset, 0);
    pass.buffer(idx_buf, idx_offset, 1);
    pass.buffer(meta_buf, meta_offset, 2);
    pass.buffer(c_buf, c_offset, 3);
    pass.constant(p, 4);
    pass.dispatchGroups(.{ .x = n_tri, .y = nv }, .{ .x = 128 });
}

pub fn encodeSyrkBatchedAta(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    meta_buf: metal.Buffer,
    meta_offset: usize,
    c_buf: metal.Buffer,
    c_offset: usize,
    n: usize,
    nv: usize,
) void {
    if (nv == 0 or n == 0) return;
    const nb: usize = (n + 63) / 64;
    const n_tri: usize = nb * (nb + 1) / 2;
    const p = SyrkBatchedParams{
        .n = @intCast(n),
        .nb = @intCast(nb),
        .nv = @intCast(nv),
    };
    pass.pipeline(pipes.syrk_batched_ata_f32);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(meta_buf, meta_offset, 1);
    pass.buffer(c_buf, c_offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = n_tri, .y = nv }, .{ .x = 128 });
}

pub fn encodeGemmF32BatchedGu(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    w_buf: metal.Buffer,
    w_offset: usize,
    g_buf: metal.Buffer,
    g_offset: usize,
    u_buf: metal.Buffer,
    u_offset: usize,
    meta_buf: metal.Buffer,
    meta_offset: usize,
    max_m: usize,
    n: usize,
    k: usize,
    nv: usize,
) void {
    if (nv == 0 or max_m == 0 or n == 0) return;
    const nb_n: usize = (n + 63) / 64;
    const p = GemmBatchedGuParams{
        .n = @intCast(n),
        .k = @intCast(k),
        .nb_n = @intCast(nb_n),
        .nv = @intCast(nv),
    };
    pass.pipeline(pipes.gemm_f32_nn_batched_gu);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(w_buf, w_offset, 1);
    pass.buffer(g_buf, g_offset, 2);
    pass.buffer(u_buf, u_offset, 3);
    pass.buffer(meta_buf, meta_offset, 4);
    pass.constant(p, 5);
    pass.dispatchGroups(.{ .x = 2 * nb_n, .y = (max_m + 63) / 64, .z = nv }, .{ .x = 128 });
}

pub fn encodeGemmBf16ToF32BatchedGu(
    pass: metal.Pass,
    pipes: Pipelines,
    a_buf: metal.Buffer,
    a_offset: usize,
    w_buf: metal.Buffer,
    w_offset: usize,
    g_buf: metal.Buffer,
    g_offset: usize,
    u_buf: metal.Buffer,
    u_offset: usize,
    meta_buf: metal.Buffer,
    meta_offset: usize,
    max_m: usize,
    n: usize,
    k: usize,
    nv: usize,
) void {
    if (nv == 0 or max_m == 0 or n == 0) return;
    const nb_n: usize = (n + 63) / 64;
    const p = GemmBatchedGuParams{
        .n = @intCast(n),
        .k = @intCast(k),
        .nb_n = @intCast(nb_n),
        .nv = @intCast(nv),
    };
    pass.pipeline(pipes.gemm_bf16_to_f32_nn_batched_gu);
    pass.buffer(a_buf, a_offset, 0);
    pass.buffer(w_buf, w_offset, 1);
    pass.buffer(g_buf, g_offset, 2);
    pass.buffer(u_buf, u_offset, 3);
    pass.buffer(meta_buf, meta_offset, 4);
    pass.constant(p, 5);
    pass.dispatchGroups(.{ .x = 2 * nb_n, .y = (max_m + 63) / 64, .z = nv }, .{ .x = 128 });
}

// ── Standalone synchronous helpers ───────────────────────────────────────────────────────────────────

fn fillChunkWAndDiff(dst_w: []f32, dst_e: []f32, src_w: []const f32, src_deq: []const f32) void {
    const n = src_w.len;
    const Vec = @Vector(8, f32);
    const Worker = struct {
        dw: []f32,
        de: []f32,
        sw: []const f32,
        sd: []const f32,
        fn slice(self: *const @This(), lo: usize, hi: usize) void {
            var i = lo;
            while (i + 8 <= hi) : (i += 8) {
                const wv: Vec = self.sw[i..][0..8].*;
                const dv: Vec = self.sd[i..][0..8].*;
                self.dw[i..][0..8].* = wv;
                self.de[i..][0..8].* = dv - wv;
            }
            while (i < hi) : (i += 1) {
                const wv = self.sw[i];
                self.dw[i] = wv;
                self.de[i] = self.sd[i] - wv;
            }
        }
    };
    const work = Worker{ .dw = dst_w, .de = dst_e, .sw = src_w, .sd = src_deq };
    if (n < (1 << 19)) {
        work.slice(0, n);
        return;
    }
    const n_threads: usize = 4;
    const per = (n + n_threads - 1) / n_threads;
    var threads: [n_threads - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_threads - 1) |ti| {
        const lo = ti * per;
        const hi = @min(n, lo + per);
        if (lo >= hi) continue;
        threads[spawned] = std.Thread.spawn(.{}, Worker.slice, .{ &work, lo, hi }) catch {
            work.slice(lo, hi);
            continue;
        };
        spawned += 1;
    }
    const lo_last = (n_threads - 1) * per;
    if (lo_last < n) work.slice(lo_last, n);
    for (threads[0..spawned]) |th| th.join();
}

/// Computes `tr(E H E^T) / tr(W H W^T)` on the secondary Metal queue where `E = deq - w`,
/// `deq` and `w` are row-major `[out, in]`, and `h_buf` holds symmetric `H` (`[in, in]` F32).
/// When `out >= in` and `in <= 4096` (e.g. `lm_head` `248,320 x 2048`), uses the exact identity
/// `tr(A H A^T) = <A^T A, H>_F` via double-buffered upper-triangle SYRK (2x fewer FLOPs, zero
/// `A @ H` intermediate, CPU-overlapped staging). Otherwise runs chunked `E @ H` / `W @ H`.
pub fn relErr(ctx: *metal_ctx.Ctx, deq: []const f32, w: []const f32, out: usize, in: usize, h_buf: metal.Buffer, h_offset: usize) Error!f64 {
    if (deq.len != out * in or w.len != out * in) return error.OpsBadShape;
    if (out == 0 or in == 0) return 0;
    const pipes = try pipelines(ctx);
    const row_bytes = in * @sizeOf(f32);

    if (out >= in and in <= 4096) {
        const chunk_rows = @min(out, @max(@as(usize, 1), (16 << 20) / row_bytes));
        const max_chunk_bytes = chunk_rows * row_bytes;
        const multi_chunk = out > chunk_rows;
        const n_slots: usize = if (multi_chunk) 2 else 1;
        const gram_bytes = in * in * @sizeOf(f32);

        const ge_entry = try ctx.acquirePooled(gram_bytes);
        defer ctx.releasePooled(ge_entry);
        const gw_entry = try ctx.acquirePooled(gram_bytes);
        defer ctx.releasePooled(gw_entry);
        const part_entry = try ctx.acquirePooled(2 * dot_max_tgs * @sizeOf(f32));
        defer ctx.releasePooled(part_entry);

        var w_slots: [2]?metal_ctx.PoolEntry = .{ null, null };
        var e_slots: [2]?metal_ctx.PoolEntry = .{ null, null };
        defer for (0..n_slots) |s| {
            if (e_slots[s]) |e| ctx.releasePooled(e);
            if (w_slots[s]) |e| ctx.releasePooled(e);
        };
        for (0..n_slots) |s| {
            w_slots[s] = try ctx.acquirePooled(max_chunk_bytes);
            e_slots[s] = try ctx.acquirePooled(max_chunk_bytes);
        }

        // Wait on any in-flight command buffer BEFORE releasing pooled staging/gram buffers (LIFO defer).
        var prev_cb: ?metal.Committed = null;
        defer if (prev_cb) |c| {
            c.wait() catch {};
            prev_cb = null;
        };

        var chunk_idx: usize = 0;
        var row0: usize = 0;
        while (row0 < out) : ({
            row0 += chunk_rows;
            chunk_idx += 1;
        }) {
            const s = chunk_idx % n_slots;
            const chunk = @min(chunk_rows, out - row0);
            const elem_count = chunk * in;
            const start = row0 * in;
            const dst_w: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_slots[s].?.buf.bytes()[0 .. elem_count * @sizeOf(f32)]));
            const dst_e: []f32 = @alignCast(std.mem.bytesAsSlice(f32, e_slots[s].?.buf.bytes()[0 .. elem_count * @sizeOf(f32)]));
            fillChunkWAndDiff(dst_w, dst_e, w[start .. start + elem_count], deq[start .. start + elem_count]);

            // Drain previous chunk BEFORE launching next accumulation into ge_entry/gw_entry (safe on Metal 4 & Metal 3).
            if (prev_cb) |c| {
                prev_cb = null;
                try c.wait();
            }
            const beta: f32 = if (chunk_idx == 0) 0.0 else 1.0;
            const pass = try ctx.beginSecondary();
            encodeSyrkAta(pass, pipes, e_slots[s].?.buf, 0, .f32, ge_entry.buf, 0, chunk, in, 1.0, beta);
            encodeSyrkAta(pass, pipes, w_slots[s].?.buf, 0, .f32, gw_entry.buf, 0, chunk, in, 1.0, beta);
            prev_cb = pass.commit();
        }
        if (prev_cb) |c| {
            prev_cb = null;
            try c.wait();
        }

        const dot_pass = try ctx.beginSecondary();
        const n_tgs = encodeDotPartialF32(dot_pass, pipes, ge_entry.buf, 0, h_buf, h_offset, part_entry.buf, 0, in * in);
        _ = encodeDotPartialF32(dot_pass, pipes, gw_entry.buf, 0, h_buf, h_offset, part_entry.buf, dot_max_tgs * @sizeOf(f32), in * in);
        try dot_pass.commit().wait();

        const parts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, part_entry.buf.bytes()[0 .. 2 * dot_max_tgs * @sizeOf(f32)]));
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..n_tgs) |k| {
            num += parts[k];
            den += parts[dot_max_tgs + k];
        }
        return num / den;
    }

    const chunk_rows = @min(out, @max(@as(usize, 1), (32 << 20) / row_bytes));
    const max_chunk_bytes = chunk_rows * row_bytes;

    const w_entry = try ctx.acquirePooled(max_chunk_bytes);
    defer ctx.releasePooled(w_entry);
    const e_entry = try ctx.acquirePooled(max_chunk_bytes);
    defer ctx.releasePooled(e_entry);
    const ah_entry = try ctx.acquirePooled(max_chunk_bytes);
    defer ctx.releasePooled(ah_entry);
    const part_entry = try ctx.acquirePooled(2 * dot_max_tgs * @sizeOf(f32));
    defer ctx.releasePooled(part_entry);

    var num: f64 = 0;
    var den: f64 = 0;
    var row0: usize = 0;
    while (row0 < out) : (row0 += chunk_rows) {
        const chunk = @min(chunk_rows, out - row0);
        const elem_count = chunk * in;
        const start = row0 * in;
        const dst_w: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_entry.buf.bytes()[0 .. elem_count * @sizeOf(f32)]));
        const dst_e: []f32 = @alignCast(std.mem.bytesAsSlice(f32, e_entry.buf.bytes()[0 .. elem_count * @sizeOf(f32)]));
        fillChunkWAndDiff(dst_w, dst_e, w[start .. start + elem_count], deq[start .. start + elem_count]);

        const pass = try ctx.beginSecondary();
        // 1. AH = E @ H
        encodeGemmF32(pass, pipes, .nn, e_entry.buf, 0, h_buf, h_offset, ah_entry.buf, 0, chunk, in, in, 1.0, 0.0);
        barrierIfM3(pass);
        // 2. num_partials = dot(AH, E)
        const n_tgs = encodeDotPartialF32(pass, pipes, ah_entry.buf, 0, e_entry.buf, 0, part_entry.buf, 0, elem_count);
        barrierIfM3(pass);
        // 3. AH = W @ H (reuses ah_entry)
        encodeGemmF32(pass, pipes, .nn, w_entry.buf, 0, h_buf, h_offset, ah_entry.buf, 0, chunk, in, in, 1.0, 0.0);
        barrierIfM3(pass);
        // 4. den_partials = dot(AH, W)
        _ = encodeDotPartialF32(pass, pipes, ah_entry.buf, 0, w_entry.buf, 0, part_entry.buf, dot_max_tgs * @sizeOf(f32), elem_count);
        try pass.commit().wait();

        const parts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, part_entry.buf.bytes()[0 .. 2 * dot_max_tgs * @sizeOf(f32)]));
        for (0..n_tgs) |k| {
            num += parts[k];
            den += parts[dot_max_tgs + k];
        }
    }
    return num / den;
}

/// Computes `tr(A H A^T)` on the secondary Metal queue for `A[rows, cols]` (`f32`) and `H[cols, cols]` (`f32`).
pub fn quadForm(ctx: *metal_ctx.Ctx, a_buf: metal.Buffer, a_offset: usize, h_buf: metal.Buffer, h_offset: usize, rows: usize, cols: usize) Error!f64 {
    if (rows == 0 or cols == 0) return 0;
    const pipes = try pipelines(ctx);
    const elem_bytes = rows * cols * @sizeOf(f32);
    const ah_entry = try ctx.acquirePooled(elem_bytes);
    defer ctx.releasePooled(ah_entry);
    const part_entry = try ctx.acquirePooled(dot_max_tgs * @sizeOf(f32));
    defer ctx.releasePooled(part_entry);

    const pass = try ctx.beginSecondary();
    encodeGemmF32(pass, pipes, .nn, a_buf, a_offset, h_buf, h_offset, ah_entry.buf, 0, rows, cols, cols, 1.0, 0.0);
    barrierIfM3(pass);
    const n_tgs = encodeDotPartialF32(pass, pipes, ah_entry.buf, 0, a_buf, a_offset, part_entry.buf, 0, rows * cols);
    try pass.commit().wait();

    const parts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, part_entry.buf.bytes()[0 .. dot_max_tgs * @sizeOf(f32)]));
    var sum: f64 = 0;
    for (0..n_tgs) |k| sum += parts[k];
    return sum;
}

// ── MSL Kernel Source ────────────────────────────────────────────────────────────────────────────────

const ops_msl: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\struct GatherParams {
    \\    uint m;
    \\    uint cols;
    \\    uint src_rows;
    \\    uint is_bf16;
    \\};
    \\
    \\kernel void gather_cast_f32(
    \\    const device uchar* src_raw [[buffer(0)]],
    \\    const device int* idx [[buffer(1)]],
    \\    device float* dst [[buffer(2)]],
    \\    constant GatherParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= p.cols || gid.y >= p.m) return;
    \\    const int sr = idx[gid.y];
    \\    const ulong dst_off = ulong(gid.y) * ulong(p.cols) + ulong(gid.x);
    \\    if (sr < 0 || uint(sr) >= p.src_rows) {
    \\        dst[dst_off] = 0.0f;
    \\        return;
    \\    }
    \\    const ulong src_off = ulong(uint(sr)) * ulong(p.cols) + ulong(gid.x);
    \\    if (p.is_bf16 != 0u) {
    \\        const device bfloat* sb = (const device bfloat*)src_raw;
    \\        dst[dst_off] = float(sb[src_off]);
    \\    } else {
    \\        const device float* sf = (const device float*)src_raw;
    \\        dst[dst_off] = sf[src_off];
    \\    }
    \\}
    \\
    \\kernel void gather_bf16(
    \\    const device bfloat* src [[buffer(0)]],
    \\    const device int* idx [[buffer(1)]],
    \\    device bfloat* dst [[buffer(2)]],
    \\    constant GatherParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= p.cols || gid.y >= p.m) return;
    \\    const int sr = idx[gid.y];
    \\    const ulong dst_off = ulong(gid.y) * ulong(p.cols) + ulong(gid.x);
    \\    if (sr < 0 || uint(sr) >= p.src_rows) {
    \\        dst[dst_off] = bfloat(0.0f);
    \\        return;
    \\    }
    \\    const ulong src_off = ulong(uint(sr)) * ulong(p.cols) + ulong(gid.x);
    \\    dst[dst_off] = src[src_off];
    \\}
    \\
    \\struct SwigluParams {
    \\    uint rows;
    \\    uint cols;
    \\    float limit;
    \\    uint post_silu_clamp;
    \\    uint relu2;
    \\};
    \\
    \\kernel void fused_swiglu_clamp_f32(
    \\    const device float* g [[buffer(0)]],
    \\    const device float* u [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant SwigluParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= p.cols || gid.y >= p.rows) return;
    \\    const ulong off = ulong(gid.y) * ulong(p.cols) + ulong(gid.x);
    \\    const float gv = g[off];
    \\    if (p.relu2 != 0u) {
    \\        const float r = max(p.limit * precise::tanh(gv / p.limit), 0.0f);
    \\        out[off] = r * r;
    \\        return;
    \\    }
    \\    const float uv = u[off];
    \\    const float uc = (p.limit > 0.0f) ? clamp(uv, -p.limit, p.limit) : uv;
    \\    float sv;
    \\    if (p.limit > 0.0f && p.post_silu_clamp == 0u) {
    \\        const float gc = isnan(gv) ? gv : min(gv, p.limit);
    \\        sv = (gc <= -88.0f) ? 0.0f : (gc / (1.0f + exp(-gc)));
    \\    } else {
    \\        sv = (gv <= -88.0f) ? 0.0f : (gv / (1.0f + exp(-gv)));
    \\        if (p.limit > 0.0f) sv = isnan(sv) ? sv : min(sv, p.limit);
    \\    }
    \\    out[off] = sv * uc;
    \\}
    \\
    \\struct SyrkParams {
    \\    uint m;
    \\    uint n;
    \\    uint nb;
    \\    uint is_bf16;
    \\    float scale;
    \\    float beta;
    \\};
    \\
    \\// Upper-triangle blocked simdgroup_float8x8 SYRK:
    \\// C[n, n] = scale * (A^T @ A) + beta * C, where A is [m, n] (f32 or bf16).
    \\// Writes bitwise-symmetric upper and lower triangles.
    \\kernel void syrk_ata_f32(
    \\    const device uchar* a_raw [[buffer(0)]],
    \\    device float* C [[buffer(1)]],
    \\    constant SyrkParams& p [[buffer(2)]],
    \\    uint tg_id [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint n_tri = p.nb * (p.nb + 1u) / 2u;
    \\    if (tg_id >= n_tri) return;
    \\    const uint rem = n_tri - 1u - tg_id;
    \\    uint r_idx = uint((sqrt(8.0f * float(rem) + 1.0f) - 1.0f) * 0.5f);
    \\    while ((r_idx + 1u) * (r_idx + 2u) / 2u <= rem) r_idx++;
    \\    while (r_idx * (r_idx + 1u) / 2u > rem) r_idx--;
    \\    const uint bi = p.nb - 1u - r_idx;
    \\    const uint bj = p.nb - 1u - (rem - r_idx * (r_idx + 1u) / 2u);
    \\    const uint row0 = bi * 64u;
    \\    const uint col0 = bj * 64u;
    \\    const bool diag = (bi == bj);
    \\    const bool full_c = (row0 + 64u <= p.n) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(a_raw) & (p.is_bf16 != 0u ? 7ul : 15ul)) == 0ul);
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    alignas(16) threadgroup float smem[4352];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2176u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device float* Af = (const device float*)a_raw;
    \\    const device ushort* Au = (const device ushort*)a_raw;
    \\    const device bfloat* Ab = (const device bfloat*)a_raw;
    \\
    \\    const uint rk = tid >> 4u;        // 0..7
    \\    const uint rc = (tid & 15u) * 4u; // 0..60
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.m; k0 += 32u) {
    \\        if (full_c && k0 + 32u <= p.m) {
    \\            if (p.is_bf16 == 0u) {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const ulong base_row = ulong(k0 + k) * n_ul;
    \\                    *((threadgroup float4*)(As + k * 68u + rc)) = *((const device float4*)(Af + base_row + row0 + rc));
    \\                    if (!diag) {
    \\                        *((threadgroup float4*)(Bs + k * 68u + rc)) = *((const device float4*)(Af + base_row + col0 + rc));
    \\                    }
    \\                }
    \\            } else {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const ulong base_row = ulong(k0 + k) * n_ul;
    \\                    const ushort4 ua = *((const device ushort4*)(Au + base_row + row0 + rc));
    \\                    *((threadgroup float4*)(As + k * 68u + rc)) = as_type<float4>(uint4(ua) << 16u);
    \\                    if (!diag) {
    \\                        const ushort4 ub = *((const device ushort4*)(Au + base_row + col0 + rc));
    \\                        *((threadgroup float4*)(Bs + k * 68u + rc)) = as_type<float4>(uint4(ub) << 16u);
    \\                    }
    \\                }
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.m);
    \\                const ulong base_row = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint c_a = row0 + rc + d;
    \\                    float va = 0.0f;
    \\                    if (k_ok && c_a < p.n) {
    \\                        va = (p.is_bf16 != 0u) ? float(Ab[base_row + c_a]) : Af[base_row + c_a];
    \\                    }
    \\                    As[k * 68u + rc + d] = va;
    \\                    if (!diag) {
    \\                        const uint c_b = col0 + rc + d;
    \\                        float vb = 0.0f;
    \\                        if (k_ok && c_b < p.n) {
    \\                            vb = (p.is_bf16 != 0u) ? float(Ab[base_row + c_b]) : Af[base_row + c_b];
    \\                        }
    \\                        Bs[k * 68u + rc + d] = vb;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + kk * 68u + sg_r * 32u + ir * 8u, 68, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], As + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.n && gc < p.n) {
    \\            if (!diag || gr <= gc) {
    \\                float val = p.scale * smem[e];
    \\                if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                C[ulong(gr) * n_ul + gc] = val;
    \\                if (gr != gc) C[ulong(gc) * n_ul + gr] = val;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct SyrkGroupedParams {
    \\    uint m;
    \\    uint groups;
    \\    uint n;
    \\    uint nb;
    \\    uint is_bf16;
    \\    uint _pad;
    \\    float scale;
    \\    float beta;
    \\};
    \\
    \\// Grouped upper-triangle blocked simdgroup_float8x8 SYRK:
    \\// C[g, n, n] = scale * (A[:, g, :]^T @ A[:, g, :]) + beta * C[g, n, n],
    \\// where A is [m, groups, n] (f32 or bf16). Writes bitwise-symmetric output.
    \\kernel void syrk_grouped_ata_f32(
    \\    const device uchar* a_raw [[buffer(0)]],
    \\    device float* C [[buffer(1)]],
    \\    constant SyrkGroupedParams& p [[buffer(2)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tg_id = tg_pos.x;
    \\    const uint g_idx = tg_pos.y;
    \\    const uint tid = tid2.x;
    \\    const uint n_tri = p.nb * (p.nb + 1u) / 2u;
    \\    if (tg_id >= n_tri || g_idx >= p.groups) return;
    \\    const uint rem = n_tri - 1u - tg_id;
    \\    uint r_idx = uint((sqrt(8.0f * float(rem) + 1.0f) - 1.0f) * 0.5f);
    \\    while ((r_idx + 1u) * (r_idx + 2u) / 2u <= rem) r_idx++;
    \\    while (r_idx * (r_idx + 1u) / 2u > rem) r_idx--;
    \\    const uint bi = p.nb - 1u - r_idx;
    \\    const uint bj = p.nb - 1u - (rem - r_idx * (r_idx + 1u) / 2u);
    \\    const uint row0 = bi * 64u;
    \\    const uint col0 = bj * 64u;
    \\    const bool diag = (bi == bj);
    \\    const bool full_c = (row0 + 64u <= p.n) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(a_raw) & (p.is_bf16 != 0u ? 7ul : 15ul)) == 0ul);
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    alignas(16) threadgroup float smem[4352];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2176u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device float* Af = (const device float*)a_raw;
    \\    const device ushort* Au = (const device ushort*)a_raw;
    \\    const device bfloat* Ab = (const device bfloat*)a_raw;
    \\
    \\    const uint rk = tid >> 4u;
    \\    const uint rc = (tid & 15u) * 4u;
    \\    const ulong n_ul = ulong(p.n);
    \\    const ulong g_ul = ulong(p.groups);
    \\    const ulong g_off = ulong(g_idx);
    \\    const ulong c_base = g_off * n_ul * n_ul;
    \\
    \\    for (uint k0 = 0; k0 < p.m; k0 += 32u) {
    \\        if (full_c && k0 + 32u <= p.m) {
    \\            if (p.is_bf16 == 0u) {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const ulong base_row = (ulong(k0 + k) * g_ul + g_off) * n_ul;
    \\                    *((threadgroup float4*)(As + k * 68u + rc)) = *((const device float4*)(Af + base_row + row0 + rc));
    \\                    if (!diag) {
    \\                        *((threadgroup float4*)(Bs + k * 68u + rc)) = *((const device float4*)(Af + base_row + col0 + rc));
    \\                    }
    \\                }
    \\            } else {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const ulong base_row = (ulong(k0 + k) * g_ul + g_off) * n_ul;
    \\                    const ushort4 ua = *((const device ushort4*)(Au + base_row + row0 + rc));
    \\                    *((threadgroup float4*)(As + k * 68u + rc)) = as_type<float4>(uint4(ua) << 16u);
    \\                    if (!diag) {
    \\                        const ushort4 ub = *((const device ushort4*)(Au + base_row + col0 + rc));
    \\                        *((threadgroup float4*)(Bs + k * 68u + rc)) = as_type<float4>(uint4(ub) << 16u);
    \\                    }
    \\                }
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.m);
    \\                const ulong base_row = (ulong(gk) * g_ul + g_off) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint c_a = row0 + rc + d;
    \\                    float va = 0.0f;
    \\                    if (k_ok && c_a < p.n) {
    \\                        va = (p.is_bf16 != 0u) ? float(Ab[base_row + c_a]) : Af[base_row + c_a];
    \\                    }
    \\                    As[k * 68u + rc + d] = va;
    \\                    if (!diag) {
    \\                        const uint c_b = col0 + rc + d;
    \\                        float vb = 0.0f;
    \\                        if (k_ok && c_b < p.n) {
    \\                            vb = (p.is_bf16 != 0u) ? float(Ab[base_row + c_b]) : Af[base_row + c_b];
    \\                        }
    \\                        Bs[k * 68u + rc + d] = vb;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + kk * 68u + sg_r * 32u + ir * 8u, 68, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], As + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.n && gc < p.n) {
    \\            if (!diag || gr <= gc) {
    \\                float val = p.scale * smem[e];
    \\                if (p.beta != 0.0f) val += p.beta * C[c_base + ulong(gr) * n_ul + gc];
    \\                C[c_base + ulong(gr) * n_ul + gc] = val;
    \\                if (gr != gc) C[c_base + ulong(gc) * n_ul + gr] = val;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct ExpertSyrkMeta {
    \\    uint row_off;
    \\    uint m;
    \\    uint out_idx;
    \\    float scale;
    \\};
    \\
    \\struct SyrkIndexedBatchedParams {
    \\    uint src_rows;
    \\    uint n;
    \\    uint nb;
    \\    uint is_bf16;
    \\    uint nv;
    \\    uint _pad;
    \\};
    \\
    \\// Fused multi-expert indexed upper-triangle SYRK (zero gather buffer, 1 dispatch for all experts):
    \\// C[meta[e].out_idx, n, n] = meta[e].scale * (X[idx[row_off..row_off+m]]^T @ X[idx[row_off..row_off+m]]).
    \\kernel void syrk_indexed_batched_f32(
    \\    const device uchar* a_raw [[buffer(0)]],
    \\    const device int* idx [[buffer(1)]],
    \\    const device ExpertSyrkMeta* meta [[buffer(2)]],
    \\    device float* C [[buffer(3)]],
    \\    constant SyrkIndexedBatchedParams& p [[buffer(4)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    \\    const uint tg_id = tg_pos.x;
    \\    const uint exp_i = tg_pos.y;
    \\    const uint tid = tid2.x;
    \\    const uint n_tri = p.nb * (p.nb + 1u) / 2u;
    \\    if (tg_id >= n_tri || exp_i >= p.nv) return;
    \\    const ExpertSyrkMeta me = meta[exp_i];
    \\    const uint rem = n_tri - 1u - tg_id;
    \\    uint r_idx = uint((sqrt(8.0f * float(rem) + 1.0f) - 1.0f) * 0.5f);
    \\    while ((r_idx + 1u) * (r_idx + 2u) / 2u <= rem) r_idx++;
    \\    while (r_idx * (r_idx + 1u) / 2u > rem) r_idx--;
    \\    const uint bi = p.nb - 1u - r_idx;
    \\    const uint bj = p.nb - 1u - (rem - r_idx * (r_idx + 1u) / 2u);
    \\    const uint row0 = bi * 64u;
    \\    const uint col0 = bj * 64u;
    \\    const bool diag = (bi == bj);
    \\    const bool full_c = (row0 + 64u <= p.n) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(a_raw) & (p.is_bf16 != 0u ? 7ul : 15ul)) == 0ul);
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup int tg_idx[32];
    \\    alignas(16) threadgroup float smem[4352];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2176u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device float* Af = (const device float*)a_raw;
    \\    const device ushort* Au = (const device ushort*)a_raw;
    \\    const device bfloat* Ab = (const device bfloat*)a_raw;
    \\
    \\    const uint rk = tid >> 4u;
    \\    const uint rc = (tid & 15u) * 4u;
    \\    const ulong n_ul = ulong(p.n);
    \\    const ulong c_base = ulong(me.out_idx) * n_ul * n_ul;
    \\
    \\    for (uint k0 = 0; k0 < me.m; k0 += 32u) {
    \\        if (tid < 32u) {
    \\            tg_idx[tid] = (k0 + tid < me.m) ? idx[me.row_off + k0 + tid] : -1;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (full_c) {
    \\            if (p.is_bf16 == 0u) {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const int sr = tg_idx[k];
    \\                    if (sr >= 0 && uint(sr) < p.src_rows) {
    \\                        const ulong base_row = ulong(uint(sr)) * n_ul;
    \\                        *((threadgroup float4*)(As + k * 68u + rc)) = *((const device float4*)(Af + base_row + row0 + rc));
    \\                        if (!diag) {
    \\                            *((threadgroup float4*)(Bs + k * 68u + rc)) = *((const device float4*)(Af + base_row + col0 + rc));
    \\                        }
    \\                    } else {
    \\                        *((threadgroup float4*)(As + k * 68u + rc)) = float4(0.0f);
    \\                        if (!diag) *((threadgroup float4*)(Bs + k * 68u + rc)) = float4(0.0f);
    \\                    }
    \\                }
    \\            } else {
    \\                #pragma clang loop unroll(full)
    \\                for (uint s = 0; s < 4u; ++s) {
    \\                    const uint k = rk + s * 8u;
    \\                    const int sr = tg_idx[k];
    \\                    if (sr >= 0 && uint(sr) < p.src_rows) {
    \\                        const ulong base_row = ulong(uint(sr)) * n_ul;
    \\                        const ushort4 ua = *((const device ushort4*)(Au + base_row + row0 + rc));
    \\                        *((threadgroup float4*)(As + k * 68u + rc)) = as_type<float4>(uint4(ua) << 16u);
    \\                        if (!diag) {
    \\                            const ushort4 ub = *((const device ushort4*)(Au + base_row + col0 + rc));
    \\                            *((threadgroup float4*)(Bs + k * 68u + rc)) = as_type<float4>(uint4(ub) << 16u);
    \\                        }
    \\                    } else {
    \\                        *((threadgroup float4*)(As + k * 68u + rc)) = float4(0.0f);
    \\                        if (!diag) *((threadgroup float4*)(Bs + k * 68u + rc)) = float4(0.0f);
    \\                    }
    \\                }
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const int sr = tg_idx[k];
    \\                const bool row_ok = (sr >= 0 && uint(sr) < p.src_rows);
    \\                const ulong base_row = row_ok ? (ulong(uint(sr)) * n_ul) : 0ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint c_a = row0 + rc + d;
    \\                    float va = 0.0f;
    \\                    if (row_ok && c_a < p.n) {
    \\                        va = (p.is_bf16 != 0u) ? float(Ab[base_row + c_a]) : Af[base_row + c_a];
    \\                    }
    \\                    As[k * 68u + rc + d] = va;
    \\                    if (!diag) {
    \\                        const uint c_b = col0 + rc + d;
    \\                        float vb = 0.0f;
    \\                        if (row_ok && c_b < p.n) {
    \\                            vb = (p.is_bf16 != 0u) ? float(Ab[base_row + c_b]) : Af[base_row + c_b];
    \\                        }
    \\                        Bs[k * 68u + rc + d] = vb;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + kk * 68u + sg_r * 32u + ir * 8u, 68, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], As + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.n && gc < p.n) {
    \\            if (!diag || gr <= gc) {
    \\                const float val = me.scale * smem[e];
    \\                C[c_base + ulong(gr) * n_ul + gc] = val;
    \\                if (gr != gc) C[c_base + ulong(gc) * n_ul + gr] = val;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct SyrkBatchedParams {
    \\    uint n;
    \\    uint nb;
    \\    uint nv;
    \\    uint _pad;
    \\};
    \\
    \\// Batched ragged-M upper-triangle SYRK over contiguous FP32 activation buffer:
    \\// C[meta[e].out_idx, n, n] = meta[e].scale * (A[row_off..row_off+m]^T @ A[row_off..row_off+m]).
    \\kernel void syrk_batched_ata_f32(
    \\    const device float* A [[buffer(0)]],
    \\    const device ExpertSyrkMeta* meta [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant SyrkBatchedParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    \\    const uint tg_id = tg_pos.x;
    \\    const uint exp_i = tg_pos.y;
    \\    const uint tid = tid2.x;
    \\    const uint n_tri = p.nb * (p.nb + 1u) / 2u;
    \\    if (tg_id >= n_tri || exp_i >= p.nv) return;
    \\    const ExpertSyrkMeta me = meta[exp_i];
    \\    const uint rem = n_tri - 1u - tg_id;
    \\    uint r_idx = uint((sqrt(8.0f * float(rem) + 1.0f) - 1.0f) * 0.5f);
    \\    while ((r_idx + 1u) * (r_idx + 2u) / 2u <= rem) r_idx++;
    \\    while (r_idx * (r_idx + 1u) / 2u > rem) r_idx--;
    \\    const uint bi = p.nb - 1u - r_idx;
    \\    const uint bj = p.nb - 1u - (rem - r_idx * (r_idx + 1u) / 2u);
    \\    const uint row0 = bi * 64u;
    \\    const uint col0 = bj * 64u;
    \\    const bool diag = (bi == bj);
    \\    const bool full_c = (row0 + 64u <= p.n) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 15ul) == 0ul);
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    alignas(16) threadgroup float smem[4352];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2176u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint rk = tid >> 4u;
    \\    const uint rc = (tid & 15u) * 4u;
    \\    const ulong n_ul = ulong(p.n);
    \\    const device float* Ae = A + ulong(me.row_off) * n_ul;
    \\    const ulong c_base = ulong(me.out_idx) * n_ul * n_ul;
    \\
    \\    for (uint k0 = 0; k0 < me.m; k0 += 32u) {
    \\        if (full_c && k0 + 32u <= me.m) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const ulong base_row = ulong(k0 + k) * n_ul;
    \\                *((threadgroup float4*)(As + k * 68u + rc)) = *((const device float4*)(Ae + base_row + row0 + rc));
    \\                if (!diag) {
    \\                    *((threadgroup float4*)(Bs + k * 68u + rc)) = *((const device float4*)(Ae + base_row + col0 + rc));
    \\                }
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < me.m);
    \\                const ulong base_row = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint c_a = row0 + rc + d;
    \\                    As[k * 68u + rc + d] = (k_ok && c_a < p.n) ? Ae[base_row + c_a] : 0.0f;
    \\                    if (!diag) {
    \\                        const uint c_b = col0 + rc + d;
    \\                        Bs[k * 68u + rc + d] = (k_ok && c_b < p.n) ? Ae[base_row + c_b] : 0.0f;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + kk * 68u + sg_r * 32u + ir * 8u, 68, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], As + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.n && gc < p.n) {
    \\            if (!diag || gr <= gc) {
    \\                const float val = me.scale * smem[e];
    \\                C[c_base + ulong(gr) * n_ul + gc] = val;
    \\                if (gr != gc) C[c_base + ulong(gc) * n_ul + gr] = val;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct GemmParams {
    \\    uint m;
    \\    uint n;
    \\    uint k;
    \\    uint _pad;
    \\    float alpha;
    \\    float beta;
    \\};
    \\
    \\// Exact FP32 GEMM NN: C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C[m, n]
    \\kernel void gemm_f32_nn(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= p.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 15ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(B) & 15ul) == 0ul);
    \\    const bool full_c_store = (row0 + 64u <= p.m) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(C) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4480];
    \\    threadgroup float* As = smem;          // [64][36]
    \\    threadgroup float* Bs = smem + 2304u;  // [32][68]
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;       // 0..15
    \\    const uint a_c0 = (tid & 7u) * 4u; // 0..28
    \\    const uint b_r0 = tid >> 4u;       // 0..7
    \\    const uint b_c0 = (tid & 15u) * 4u;// 0..60
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const ulong a_base = ulong(row0 + r) * k_ul + k0 + a_c0;
    \\                *((threadgroup float4*)(As + r * 36u + a_c0)) = *((const device float4*)(A + a_base));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < p.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 36u + a_c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const ulong b_base = ulong(k0 + k) * n_ul + col0 + b_c0;
    \\                *((threadgroup float4*)(Bs + k * 68u + b_c0)) = *((const device float4*)(B + b_base));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 68u + b_c0 + d] = (k_ok && gc < p.n) ? B[b_base + gc] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 36u + kk, 36, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (full_c_store && p.beta == 0.0f && p.alpha == 1.0f) {
    \\        for (uint e4 = tid; e4 < 1024u; e4 += 128u) {
    \\            const uint lr = e4 >> 4u;
    \\            const uint lc = (e4 & 15u) * 4u;
    \\            *((device float4*)(C + ulong(row0 + lr) * n_ul + col0 + lc)) = ((const threadgroup float4*)smem)[e4];
    \\        }
    \\    } else {
    \\        for (uint e = tid; e < 4096u; e += 128u) {
    \\            const uint lr = e >> 6u;
    \\            const uint lc = e & 63u;
    \\            const uint gr = row0 + lr;
    \\            const uint gc = col0 + lc;
    \\            if (gr < p.m && gc < p.n) {
    \\                float val = p.alpha * smem[e];
    \\                if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                C[ulong(gr) * n_ul + gc] = val;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct ExpertGemmMeta {
    \\    uint row_off;
    \\    uint m;
    \\    uint w_idx;
    \\    uint _pad;
    \\};
    \\
    \\struct GemmBatchedGuParams {
    \\    uint n;
    \\    uint k;
    \\    uint nb_n;
    \\    uint nv;
    \\};
    \\
    \\// Fused batched ragged-M FP32 gate+up GEMM:
    \\// G[row_off..row_off+m, n] = A[row_off..row_off+m, k] @ W[2*w_idx + 0, k, n]
    \\// U[row_off..row_off+m, n] = A[row_off..row_off+m, k] @ W[2*w_idx + 1, k, n]
    \\kernel void gemm_f32_nn_batched_gu(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* W [[buffer(1)]],
    \\    device float* G [[buffer(2)]],
    \\    device float* U [[buffer(3)]],
    \\    const device ExpertGemmMeta* meta [[buffer(4)]],
    \\    constant GemmBatchedGuParams& p [[buffer(5)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint3 tid3 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    \\    const uint exp_i = tg_pos.z;
    \\    if (exp_i >= p.nv) return;
    \\    const ExpertGemmMeta me = meta[exp_i];
    \\    const uint side = (tg_pos.x >= p.nb_n) ? 1u : 0u;
    \\    const uint col0 = (tg_pos.x - side * p.nb_n) * 64u;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    if (row0 >= me.m || col0 >= p.n) return;
    \\    const uint tid = tid3.x;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= me.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 15ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(W) & 15ul) == 0ul);
    \\
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\    const device float* Ae = A + ulong(me.row_off) * k_ul;
    \\    const device float* Be = W + (ulong(me.w_idx) * 2u + side) * k_ul * n_ul;
    \\    device float* Ce = ((side == 0u) ? G : U) + ulong(me.row_off) * n_ul;
    \\    const bool full_c_store = (row0 + 64u <= me.m) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(Ce) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4480];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2304u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                *((threadgroup float4*)(As + r * 36u + a_c0)) = *((const device float4*)(Ae + ulong(row0 + r) * k_ul + k0 + a_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < me.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 36u + a_c0 + d] = (r_ok && gk < p.k) ? Ae[a_base + gk] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                *((threadgroup float4*)(Bs + k * 68u + b_c0)) = *((const device float4*)(Be + ulong(k0 + k) * n_ul + col0 + b_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 68u + b_c0 + d] = (k_ok && gc < p.n) ? Be[b_base + gc] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 36u + kk, 36, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (full_c_store) {
    \\        for (uint e4 = tid; e4 < 1024u; e4 += 128u) {
    \\            const uint lr = e4 >> 4u;
    \\            const uint lc = (e4 & 15u) * 4u;
    \\            *((device float4*)(Ce + ulong(row0 + lr) * n_ul + col0 + lc)) = ((const threadgroup float4*)smem)[e4];
    \\        }
    \\    } else {
    \\        for (uint e = tid; e < 4096u; e += 128u) {
    \\            const uint lr = e >> 6u;
    \\            const uint lc = e & 63u;
    \\            const uint gr = row0 + lr;
    \\            const uint gc = col0 + lc;
    \\            if (gr < me.m && gc < p.n) {
    \\                Ce[ulong(gr) * n_ul + gc] = smem[e];
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// Exact FP32 GEMM TN: C[m, n] = alpha * A[k, m]^T @ B[k, n] + beta * C[m, n]
    \\kernel void gemm_f32_tn(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= p.m) && ((p.m & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 15ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(B) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4352];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2176u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint rk = tid >> 4u;
    \\    const uint rc = (tid & 15u) * 4u;
    \\    const ulong m_ul = ulong(p.m);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        if (full_m && full_n && k0 + 32u <= p.k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const uint gk = k0 + k;
    \\                *((threadgroup float4*)(As + k * 68u + rc)) = *((const device float4*)(A + ulong(gk) * m_ul + row0 + rc));
    \\                *((threadgroup float4*)(Bs + k * 68u + rc)) = *((const device float4*)(B + ulong(gk) * n_ul + col0 + rc));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = rk + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong a_base = ulong(gk) * m_ul;
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gr = row0 + rc + d;
    \\                    const uint gc = col0 + rc + d;
    \\                    As[k * 68u + rc + d] = (k_ok && gr < p.m) ? A[a_base + gr] : 0.0f;
    \\                    Bs[k * 68u + rc + d] = (k_ok && gc < p.n) ? B[b_base + gc] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + kk * 68u + sg_r * 32u + ir * 8u, 68, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.m && gc < p.n) {
    \\            float val = p.alpha * smem[e];
    \\            if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\            C[ulong(gr) * n_ul + gc] = val;
    \\        }
    \\    }
    \\}
    \\
    \\// Exact FP32 GEMM NT: C[m, n] = alpha * A[m, k] @ B[n, k]^T + beta * C[m, n]
    \\kernel void gemm_f32_nt(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_mnk = (row0 + 64u <= p.m) && (col0 + 64u <= p.n) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 15ul) == 0ul) && ((reinterpret_cast<ulong>(B) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4608];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2304u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint r0 = tid >> 3u;
    \\    const uint c0 = (tid & 7u) * 4u;
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        if (full_mnk && k0 + 32u <= p.k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = r0 + s * 16u;
    \\                *((threadgroup float4*)(As + r * 36u + c0)) = *((const device float4*)(A + ulong(row0 + r) * k_ul + k0 + c0));
    \\                *((threadgroup float4*)(Bs + r * 36u + c0)) = *((const device float4*)(B + ulong(col0 + r) * k_ul + k0 + c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const uint gc = col0 + r;
    \\                const bool r_ok = (gr < p.m);
    \\                const bool c_ok = (gc < p.n);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                const ulong b_base = ulong(gc) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + c0 + d;
    \\                    As[r * 36u + c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : 0.0f;
    \\                    Bs[r * 36u + c0 + d] = (c_ok && gk < p.k) ? B[b_base + gk] : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 36u + kk, 36, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + (sg_c * 32u + ic * 8u) * 36u + kk, 36, ulong2(0, 0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.m && gc < p.n) {
    \\            float val = p.alpha * smem[e];
    \\            if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\            C[ulong(gr) * n_ul + gc] = val;
    \\        }
    \\    }
    \\}
    \\
    \\// BF16 -> FP32 GEMM NN (portable FP32 simdgroup_float8x8 fallback for Apple7/Apple8 GPUs).
    \\kernel void gemm_bf16_to_f32_nn_fallback(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= p.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 7ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(B) & 7ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4480];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2304u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device ushort* Au = (const device ushort*)A;
    \\    const device ushort* Bu = (const device ushort*)B;
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const ushort4 ua = *((const device ushort4*)(Au + ulong(row0 + r) * k_ul + k0 + a_c0));
    \\                *((threadgroup float4*)(As + r * 36u + a_c0)) = as_type<float4>(uint4(ua) << 16u);
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < p.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 36u + a_c0 + d] = (r_ok && gk < p.k) ? float(A[a_base + gk]) : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const ushort4 ub = *((const device ushort4*)(Bu + ulong(k0 + k) * n_ul + col0 + b_c0));
    \\                *((threadgroup float4*)(Bs + k * 68u + b_c0)) = as_type<float4>(uint4(ub) << 16u);
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 68u + b_c0 + d] = (k_ok && gc < p.n) ? float(B[b_base + gc]) : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 36u + kk, 36, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = row0 + lr;
    \\        const uint gc = col0 + lc;
    \\        if (gr < p.m && gc < p.n) {
    \\            C[ulong(gr) * n_ul + gc] = smem[e];
    \\        }
    \\    }
    \\}
    \\
    \\// Batched ragged-M BF16 -> FP32 gate+up GEMM fallback.
    \\kernel void gemm_bf16_to_f32_nn_batched_gu_fallback(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device float* G [[buffer(2)]],
    \\    device float* U [[buffer(3)]],
    \\    const device ExpertGemmMeta* meta [[buffer(4)]],
    \\    constant GemmBatchedGuParams& p [[buffer(5)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint3 tid3 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    \\    const uint exp_i = tg_pos.z;
    \\    if (exp_i >= p.nv) return;
    \\    const ExpertGemmMeta me = meta[exp_i];
    \\    const uint side = (tg_pos.x >= p.nb_n) ? 1u : 0u;
    \\    const uint col0 = (tg_pos.x - side * p.nb_n) * 64u;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    if (row0 >= me.m || col0 >= p.n) return;
    \\    const uint tid = tid3.x;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= me.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 7ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(W) & 7ul) == 0ul);
    \\
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\    const device bfloat* Ae = A + ulong(me.row_off) * k_ul;
    \\    const device bfloat* Be = W + (ulong(me.w_idx) * 2u + side) * k_ul * n_ul;
    \\    const device ushort* Au = (const device ushort*)Ae;
    \\    const device ushort* Bu = (const device ushort*)Be;
    \\    device float* Ce = ((side == 0u) ? G : U) + ulong(me.row_off) * n_ul;
    \\    const bool full_c_store = (row0 + 64u <= me.m) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(Ce) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4480];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2304u;
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const ushort4 ua = *((const device ushort4*)(Au + ulong(row0 + r) * k_ul + k0 + a_c0));
    \\                *((threadgroup float4*)(As + r * 36u + a_c0)) = as_type<float4>(uint4(ua) << 16u);
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < me.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 36u + a_c0 + d] = (r_ok && gk < p.k) ? float(Ae[a_base + gk]) : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const ushort4 ub = *((const device ushort4*)(Bu + ulong(k0 + k) * n_ul + col0 + b_c0));
    \\                *((threadgroup float4*)(Bs + k * 68u + b_c0)) = as_type<float4>(uint4(ub) << 16u);
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 68u + b_c0 + d] = (k_ok && gc < p.n) ? float(Be[b_base + gc]) : 0.0f;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 36u + kk, 36, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 68u + sg_c * 32u + ic * 8u, 68, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (full_c_store) {
    \\        for (uint e4 = tid; e4 < 1024u; e4 += 128u) {
    \\            const uint lr = e4 >> 4u;
    \\            const uint lc = (e4 & 15u) * 4u;
    \\            *((device float4*)(Ce + ulong(row0 + lr) * n_ul + col0 + lc)) = ((const threadgroup float4*)smem)[e4];
    \\        }
    \\    } else {
    \\        for (uint e = tid; e < 4096u; e += 128u) {
    \\            const uint lr = e >> 6u;
    \\            const uint lc = e & 63u;
    \\            const uint gr = row0 + lr;
    \\            const uint gc = col0 + lc;
    \\            if (gr < me.m && gc < p.n) {
    \\                Ce[ulong(gr) * n_ul + gc] = smem[e];
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct SubParams {
    \\    uint rows;
    \\    uint cols;
    \\};
    \\
    \\kernel void sub_f32(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* B [[buffer(1)]],
    \\    device float* Out [[buffer(2)]],
    \\    constant SubParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= p.cols || gid.y >= p.rows) return;
    \\    const ulong off = ulong(gid.y) * ulong(p.cols) + ulong(gid.x);
    \\    Out[off] = A[off] - B[off];
    \\}
    \\
    \\struct DotParams {
    \\    ulong count;
    \\};
    \\
    \\kernel void dot_partial_f32(
    \\    const device float* A [[buffer(0)]],
    \\    const device float* B [[buffer(1)]],
    \\    device float* partials [[buffer(2)]],
    \\    constant DotParams& p [[buffer(3)]],
    \\    uint tg_id [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_position_in_threadgroup]],
    \\    uint num_tgs [[threadgroups_per_grid]]) {
    \\    threadgroup float scratch[256];
    \\    const ulong stride = ulong(num_tgs) * 256ul;
    \\    float acc = 0.0f;
    \\    for (ulong i = ulong(tg_id) * 256ul + ulong(tid); i < p.count; i += stride) {
    \\        acc = fma(A[i], B[i], acc);
    \\    }
    \\    scratch[tid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 128u; s > 0u; s >>= 1u) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (tid == 0u) partials[tg_id] = scratch[0];
    \\}
;

const bf16_params =
    \\struct GemmParams {
    \\    uint m;
    \\    uint n;
    \\    uint k;
    \\    uint _pad;
    \\    float alpha;
    \\    float beta;
    \\};
    \\struct ExpertGemmMeta {
    \\    uint row_off;
    \\    uint m;
    \\    uint w_idx;
    \\    uint _pad;
    \\};
    \\struct GemmBatchedGuParams {
    \\    uint n;
    \\    uint k;
    \\    uint nb_n;
    \\    uint nv;
    \\};
;

// MPP requires unqualified bfloat tensor elements even for read-only inputs.
// Packed inline tensors use the contiguous dimension first and retain the expert's bounds.
const bf16_nax_msl =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
++ "\n" ++ bf16_params ++ "\n" ++
    \\inline void bf16_tile(const device bfloat* a, const device bfloat* b, device float* c,
    \\                      uint m, uint n, uint k, uint row, uint col) {
    \\    if (row >= m || col >= n) return;
    \\    using shape = dextents<int, 2>;
    \\    tensor<device bfloat, shape, tensor_inline> A(const_cast<device bfloat*>(a), shape(k, m));
    \\    tensor<device bfloat, shape, tensor_inline> B(const_cast<device bfloat*>(b), shape(n, k));
    \\    tensor<device float, shape, tensor_inline> C(c, shape(n, m));
    \\    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\        64, 64, int(dynamic_extent), false, false, false,
    \\        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    \\    if (m - row >= 64 && n - col >= 64) {
    \\        auto left = A.slice<dynamic_extent, 64>(0, row);
    \\        auto right = B.slice<64, dynamic_extent>(col, 0);
    \\        auto dest = C.slice<64, 64>(col, row);
    \\        op.run(left, right, dest);
    \\    } else {
    \\        auto left = A.slice(0, row);
    \\        auto right = B.slice(col, 0);
    \\        auto dest = C.slice(col, row);
    \\        op.run(left, right, dest);
    \\    }
    \\}
    \\kernel void gemm_bf16_to_f32_nn_nax(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg [[threadgroup_position_in_grid]]) {
    \\    bf16_tile(A, B, C, p.m, p.n, p.k, tg.y * 64u, tg.x * 64u);
    \\}
    \\kernel void gemm_bf16_to_f32_nn_batched_gu_nax(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device float* G [[buffer(2)]],
    \\    device float* U [[buffer(3)]],
    \\    const device ExpertGemmMeta* meta [[buffer(4)]],
    \\    constant GemmBatchedGuParams& p [[buffer(5)]],
    \\    uint3 tg [[threadgroup_position_in_grid]]) {
    \\    if (tg.z >= p.nv) return;
    \\    const ExpertGemmMeta me = meta[tg.z];
    \\    const uint side = tg.x >= p.nb_n;
    \\    const uint col = (tg.x - side * p.nb_n) * 64u;
    \\    bf16_tile(A + ulong(me.row_off) * p.k,
    \\              W + (ulong(me.w_idx) * 2 + side) * p.k * p.n,
    \\              (side ? U : G) + ulong(me.row_off) * p.n,
    \\              me.m, p.n, p.k, tg.y * 64u, col);
    \\}
;

// Hardware BF16 simdgroup_bfloat8x8 MMA fast path (compiled independently so Apple7/Apple8 GPUs
// cleanly fall back to `gemm_bf16_to_f32_nn_fallback` without failing `ops_msl` compilation).
const bf16_fast_msl: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\#if !defined(__HAVE_BFLOAT__)
    \\#error "simdgroup_bfloat8x8 requires __HAVE_BFLOAT__"
    \\#endif
++ "\n" ++ bf16_params ++ "\n" ++
    \\kernel void gemm_bf16_to_f32_nn_fast(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    (void)lane;
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= p.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 7ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(B) & 7ul) == 0ul);
    \\    const bool full_c_store = (row0 + 64u <= p.m) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(C) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4096];
    \\    threadgroup bfloat* As = (threadgroup bfloat*)smem;            // [64][40] = 5120 bytes
    \\    threadgroup bfloat* Bs = (threadgroup bfloat*)(smem + 1280u);  // [32][72] = 4608 bytes
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device ushort* Au = (const device ushort*)A;
    \\    const device ushort* Bu = (const device ushort*)B;
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                *((threadgroup ushort4*)(As + r * 40u + a_c0)) = *((const device ushort4*)(Au + ulong(row0 + r) * k_ul + k0 + a_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < p.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 40u + a_c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : bfloat(0.0f);
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                *((threadgroup ushort4*)(Bs + k * 72u + b_c0)) = *((const device ushort4*)(Bu + ulong(k0 + k) * n_ul + col0 + b_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 72u + b_c0 + d] = (k_ok && gc < p.n) ? B[b_base + gc] : bfloat(0.0f);
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_bfloat8x8 af[4];
    \\            simdgroup_bfloat8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 40u + kk, 40, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 72u + sg_c * 32u + ic * 8u, 72, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (full_c_store) {
    \\        for (uint e4 = tid; e4 < 1024u; e4 += 128u) {
    \\            const uint lr = e4 >> 4u;
    \\            const uint lc = (e4 & 15u) * 4u;
    \\            *((device float4*)(C + ulong(row0 + lr) * n_ul + col0 + lc)) = ((const threadgroup float4*)smem)[e4];
    \\        }
    \\    } else {
    \\        for (uint e = tid; e < 4096u; e += 128u) {
    \\            const uint lr = e >> 6u;
    \\            const uint lc = e & 63u;
    \\            const uint gr = row0 + lr;
    \\            const uint gc = col0 + lc;
    \\            if (gr < p.m && gc < p.n) {
    \\                C[ulong(gr) * n_ul + gc] = smem[e];
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemm_bf16_to_f32_nn_batched_gu_fast(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device float* G [[buffer(2)]],
    \\    device float* U [[buffer(3)]],
    \\    const device ExpertGemmMeta* meta [[buffer(4)]],
    \\    constant GemmBatchedGuParams& p [[buffer(5)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint3 tid3 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]) {
    \\    const uint exp_i = tg_pos.z;
    \\    if (exp_i >= p.nv) return;
    \\    const ExpertGemmMeta me = meta[exp_i];
    \\    const uint side = (tg_pos.x >= p.nb_n) ? 1u : 0u;
    \\    const uint col0 = (tg_pos.x - side * p.nb_n) * 64u;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    if (row0 >= me.m || col0 >= p.n) return;
    \\    const uint tid = tid3.x;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\    const bool full_m = (row0 + 64u <= me.m) && ((p.k & 3u) == 0u) && ((reinterpret_cast<ulong>(A) & 7ul) == 0ul);
    \\    const bool full_n = (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(W) & 7ul) == 0ul);
    \\
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\    const device bfloat* Ae = A + ulong(me.row_off) * k_ul;
    \\    const device bfloat* Be = W + (ulong(me.w_idx) * 2u + side) * k_ul * n_ul;
    \\    const device ushort* Au = (const device ushort*)Ae;
    \\    const device ushort* Bu = (const device ushort*)Be;
    \\    device float* Ce = ((side == 0u) ? G : U) + ulong(me.row_off) * n_ul;
    \\    const bool full_c_store = (row0 + 64u <= me.m) && (col0 + 64u <= p.n) && ((p.n & 3u) == 0u) && ((reinterpret_cast<ulong>(Ce) & 15ul) == 0ul);
    \\
    \\    alignas(16) threadgroup float smem[4096];
    \\    threadgroup bfloat* As = (threadgroup bfloat*)smem;
    \\    threadgroup bfloat* Bs = (threadgroup bfloat*)(smem + 1280u);
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        const bool full_k = (k0 + 32u <= p.k);
    \\        if (full_m && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                *((threadgroup ushort4*)(As + r * 40u + a_c0)) = *((const device ushort4*)(Au + ulong(row0 + r) * k_ul + k0 + a_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint r = a_r0 + s * 16u;
    \\                const uint gr = row0 + r;
    \\                const bool r_ok = (gr < me.m);
    \\                const ulong a_base = ulong(gr) * k_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gk = k0 + a_c0 + d;
    \\                    As[r * 40u + a_c0 + d] = (r_ok && gk < p.k) ? Ae[a_base + gk] : bfloat(0.0f);
    \\                }
    \\            }
    \\        }
    \\        if (full_n && full_k) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                *((threadgroup ushort4*)(Bs + k * 72u + b_c0)) = *((const device ushort4*)(Bu + ulong(k0 + k) * n_ul + col0 + b_c0));
    \\            }
    \\        } else {
    \\            for (uint s = 0; s < 4u; ++s) {
    \\                const uint k = b_r0 + s * 8u;
    \\                const uint gk = k0 + k;
    \\                const bool k_ok = (gk < p.k);
    \\                const ulong b_base = ulong(gk) * n_ul;
    \\                for (uint d = 0; d < 4u; ++d) {
    \\                    const uint gc = col0 + b_c0 + d;
    \\                    Bs[k * 72u + b_c0 + d] = (k_ok && gc < p.n) ? Be[b_base + gc] : bfloat(0.0f);
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_bfloat8x8 af[4];
    \\            simdgroup_bfloat8x8 bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], As + (sg_r * 32u + ir * 8u) * 40u + kk, 40, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], Bs + kk * 72u + sg_c * 32u + ic * 8u, 72, ulong2(0, 0), false);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                #pragma clang loop unroll(full)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint ir = 0; ir < 4u; ++ir)
    \\        #pragma clang loop unroll(full)
    \\        for (uint ic = 0; ic < 4u; ++ic)
    \\            simdgroup_store(acc[ir][ic], smem + (sg_r * 32u + ir * 8u) * 64u + (sg_c * 32u + ic * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (full_c_store) {
    \\        for (uint e4 = tid; e4 < 1024u; e4 += 128u) {
    \\            const uint lr = e4 >> 4u;
    \\            const uint lc = (e4 & 15u) * 4u;
    \\            *((device float4*)(Ce + ulong(row0 + lr) * n_ul + col0 + lc)) = ((const threadgroup float4*)smem)[e4];
    \\        }
    \\    } else {
    \\        for (uint e = tid; e < 4096u; e += 128u) {
    \\            const uint lr = e >> 6u;
    \\            const uint lc = e & 63u;
    \\            const uint gr = row0 + lr;
    \\            const uint gc = col0 + lc;
    \\            if (gr < me.m && gc < p.n) {
    \\                Ce[ulong(gr) * n_ul + gc] = smem[e];
    \\            }
    \\        }
    \\    }
    \\}
;

// ── Unit tests ───────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "metal_ops: exact FP32 GEMM (NN, TN, NT) resists TF32 truncation and matches CPU f64" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    const pipes = try pipelines(ctx);
    var prng = std.Random.DefaultPrng.init(0x095_F32);
    const rng = prng.random();

    // 1. TF32 resistance probe: (1 + 2^-12)^2 * 64 differs from 64 by ~0.03125 in exact FP32 (0 in TF32).
    {
        const n: usize = 64;
        var a_vals: [n * n]f32 = @splat(1.0 + 1.0 / 4096.0);
        var ma = try uploadF32(ctx, &a_vals, n, n);
        defer ma.deinit();
        const c_entry = try ctx.acquirePooled(n * n * @sizeOf(f32));
        defer ctx.releasePooled(c_entry);
        const pass = try ctx.beginSecondary();
        encodeGemmF32(pass, pipes, .nn, ma.entry.buf, 0, ma.entry.buf, 0, c_entry.buf, 0, n, n, n, 1.0, 0.0);
        try pass.commit().wait();
        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_entry.buf.bytes()[0 .. n * n * @sizeOf(f32)]));
        const want_val: f64 = @as(f64, n) * (1.0 + 1.0 / 4096.0) * (1.0 + 1.0 / 4096.0);
        try testing.expect(got[0] != @as(f32, @floatFromInt(n)));
        try testing.expectApproxEqAbs(@as(f32, @floatCast(want_val)), got[0], 1e-4);
    }

    // 2. Ragged NN, TN, NT vs f64 CPU reference (including alpha/beta accumulation).
    const M: usize = 73;
    const N: usize = 131;
    const K: usize = 95;

    for ([_]Trans{ .nn, .tn, .nt }) |trans| {
        const a_rows = if (trans == .tn) K else M;
        const a_cols = if (trans == .tn) M else K;
        const b_rows = if (trans == .nt) N else K;
        const b_cols = if (trans == .nt) K else N;
        const a = try testing.allocator.alloc(f32, a_rows * a_cols);
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(f32, b_rows * b_cols);
        defer testing.allocator.free(b);
        const c0 = try testing.allocator.alloc(f32, M * N);
        defer testing.allocator.free(c0);
        for (a) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (b) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (c0) |*v| v.* = rng.floatNorm(f32) * 0.2;

        var ma = try uploadF32(ctx, a, a_rows, a_cols);
        defer ma.deinit();
        var mb = try uploadF32(ctx, b, b_rows, b_cols);
        defer mb.deinit();
        var mc = try uploadF32(ctx, c0, M, N);
        defer mc.deinit();

        const alpha: f32 = 1.25;
        const beta: f32 = 0.5;
        const pass = try ctx.beginSecondary();
        encodeGemmF32(pass, pipes, trans, ma.entry.buf, 0, mb.entry.buf, 0, mc.entry.buf, 0, M, N, K, alpha, beta);
        try pass.commit().wait();

        const got = mc.slice(f32);
        for (0..M) |r| {
            for (0..N) |c| {
                var sum: f64 = 0;
                for (0..K) |k| {
                    const av: f64 = switch (trans) {
                        .nn, .nt => a[r * K + k],
                        .tn => a[k * M + r],
                    };
                    const bv: f64 = switch (trans) {
                        .nn, .tn => b[k * N + c],
                        .nt => b[c * K + k],
                    };
                    sum += av * bv;
                }
                const want = @as(f64, alpha) * sum + @as(f64, beta) * @as(f64, c0[r * N + c]);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got[r * N + c], 2e-4);
            }
        }
    }
}

test "metal_ops: upper-triangle SYRK (F32 & BF16 inputs, scale & beta accum) matches CPU f64 and is bitwise symmetric" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    const pipes = try pipelines(ctx);
    var prng = std.Random.DefaultPrng.init(0x572C_0001);
    const rng = prng.random();

    const M: usize = 197;
    const N: usize = 135; // > 2 blocks (nb = 3), ragged tail
    const a_f32 = try testing.allocator.alloc(f32, M * N);
    defer testing.allocator.free(a_f32);
    const a_bf16 = try testing.allocator.alloc(u16, M * N);
    defer testing.allocator.free(a_bf16);
    for (a_f32, a_bf16) |*vf, *vb| {
        const x = rng.floatNorm(f32) * 0.7;
        vf.* = x;
        vb.* = bf16FromF32(x);
    }

    // 1. F32 input with scale=1.5, then accumulate a second pass with beta=1.0, scale=0.5 (total scale=2.0).
    var ma = try uploadF32(ctx, a_f32, M, N);
    defer ma.deinit();
    const c_entry = try ctx.acquirePooled(N * N * @sizeOf(f32));
    defer ctx.releasePooled(c_entry);
    {
        const pass = try ctx.beginSecondary();
        encodeSyrkAta(pass, pipes, ma.entry.buf, 0, .f32, c_entry.buf, 0, M, N, 1.5, 0.0);
        barrierIfM3(pass);
        encodeSyrkAta(pass, pipes, ma.entry.buf, 0, .f32, c_entry.buf, 0, M, N, 0.5, 1.0);
        try pass.commit().wait();
    }
    const got_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_entry.buf.bytes()[0 .. N * N * @sizeOf(f32)]));
    for (0..N) |i| {
        for (0..N) |j| {
            try testing.expectEqual(got_f32[i * N + j], got_f32[j * N + i]);
            var dot: f64 = 0;
            for (0..M) |k| dot += @as(f64, a_f32[k * N + i]) * @as(f64, a_f32[k * N + j]);
            const want = 2.0 * dot;
            try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got_f32[i * N + j], 5e-4);
        }
    }

    // 2. BF16 input directly into SYRK (zero cast pass).
    var mb = try uploadBf16(ctx, a_bf16, M, N);
    defer mb.deinit();
    {
        const pass = try ctx.beginSecondary();
        encodeSyrkAta(pass, pipes, mb.entry.buf, 0, .bf16, c_entry.buf, 0, M, N, 1.0, 0.0);
        try pass.commit().wait();
    }
    const got_bf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_entry.buf.bytes()[0 .. N * N * @sizeOf(f32)]));
    for (0..N) |i| {
        for (0..N) |j| {
            try testing.expectEqual(got_bf[i * N + j], got_bf[j * N + i]);
            var dot: f64 = 0;
            for (0..M) |k| dot += @as(f64, f32FromBf16(a_bf16[k * N + i])) * @as(f64, f32FromBf16(a_bf16[k * N + j]));
            try testing.expectApproxEqAbs(@as(f32, @floatCast(dot)), got_bf[i * N + j], 5e-4);
        }
    }
}

test "metal_ops: BF16->FP32 GEMM, gather_cast_f32, fused_swiglu_clamp_f32, relErr, and mapFile match CPU f64" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    const pipes = try pipelines(ctx);
    var prng = std.Random.DefaultPrng.init(0xBF16_CAFE);
    const rng = prng.random();

    // 1. BF16 -> FP32 GEMM NN on ragged dimensions.
    {
        const M: usize = 71;
        const N: usize = 69;
        const K: usize = 101;
        const a = try testing.allocator.alloc(u16, M * K);
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(u16, K * N);
        defer testing.allocator.free(b);
        for (a) |*v| v.* = bf16FromF32(rng.floatNorm(f32) * 0.5);
        for (b) |*v| v.* = bf16FromF32(rng.floatNorm(f32) * 0.5);

        var ma = try uploadBf16(ctx, a, M, K);
        defer ma.deinit();
        var mb = try uploadBf16(ctx, b, K, N);
        defer mb.deinit();
        const c_entry = try ctx.acquirePooled(M * N * @sizeOf(f32));
        defer ctx.releasePooled(c_entry);

        const pass = try ctx.beginSecondary();
        encodeGemmBf16ToF32(pass, pipes, ma.entry.buf, 0, mb.entry.buf, 0, c_entry.buf, 0, M, N, K);
        try pass.commit().wait();

        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_entry.buf.bytes()[0 .. M * N * @sizeOf(f32)]));
        for (0..M) |r| {
            for (0..N) |c| {
                var sum: f64 = 0;
                for (0..K) |k| sum += @as(f64, f32FromBf16(a[r * K + k])) * @as(f64, f32FromBf16(b[k * N + c]));
                try testing.expectApproxEqAbs(@as(f32, @floatCast(sum)), got[r * N + c], 5e-4);
            }
        }
    }

    // 2. mapFile + gather_cast_f32 (from BF16 file) + fused_swiglu_clamp_f32 (pre & post clamp).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const total_rows: usize = 17;
        const cols: usize = 35;
        const src_bf16 = try testing.allocator.alloc(u16, total_rows * cols);
        defer testing.allocator.free(src_bf16);
        for (src_bf16) |*v| v.* = bf16FromF32((rng.float(f32) - 0.5) * 20.0);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "rows.bf16", .data = std.mem.sliceAsBytes(src_bf16) });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
        const full_path = try std.fmt.allocPrint(testing.allocator, "{s}/rows.bf16", .{dir_path});
        defer testing.allocator.free(full_path);

        var mapped = try mapFile(testing.allocator, ctx, full_path, total_rows, cols, .bf16);
        defer mapped.deinit();
        // Verify PROT_READ|PROT_WRITE + MAP_PRIVATE enabled zero-copy dev.wrap without silent fallback copy.
        try testing.expect(mapped.mapped != null and mapped.tracked_cap == 0);

        const idx_vals = [_]i32{ 16, 3, 0, 12, 3, 7 };
        const idx_entry = try ctx.acquirePooled(idx_vals.len * @sizeOf(i32));
        defer ctx.releasePooled(idx_entry);
        @memcpy(idx_entry.buf.bytes()[0 .. idx_vals.len * @sizeOf(i32)], std.mem.sliceAsBytes(&idx_vals));

        const g_entry = try ctx.acquirePooled(idx_vals.len * cols * @sizeOf(f32));
        defer ctx.releasePooled(g_entry);
        const out_pre = try ctx.acquirePooled(idx_vals.len * cols * @sizeOf(f32));
        defer ctx.releasePooled(out_pre);
        const out_post = try ctx.acquirePooled(idx_vals.len * cols * @sizeOf(f32));
        defer ctx.releasePooled(out_post);

        const pass = try ctx.beginSecondary();
        encodeGatherF32(pass, pipes, mapped.view(), idx_entry.buf, 0, g_entry.buf, 0, idx_vals.len);
        barrierIfM3(pass);
        encodeSwiglu(pass, pipes, g_entry.buf, 0, g_entry.buf, 0, out_pre.buf, 0, idx_vals.len, cols, 7.0, false);
        encodeSwiglu(pass, pipes, g_entry.buf, 0, g_entry.buf, 0, out_post.buf, 0, idx_vals.len, cols, 7.0, true);
        try pass.commit().wait();

        const got_g: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, g_entry.buf.bytes()[0 .. idx_vals.len * cols * @sizeOf(f32)]));
        const got_pre: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_pre.buf.bytes()[0 .. idx_vals.len * cols * @sizeOf(f32)]));
        const got_post: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, out_post.buf.bytes()[0 .. idx_vals.len * cols * @sizeOf(f32)]));
        for (idx_vals, 0..) |sr, r| {
            for (0..cols) |c| {
                const want_g = f32FromBf16(src_bf16[@as(usize, @intCast(sr)) * cols + c]);
                try testing.expectEqual(want_g, got_g[r * cols + c]);
                const uc = std.math.clamp(want_g, -7.0, 7.0);
                const gc = @min(want_g, @as(f32, 7.0));
                const want_pre = (gc / (1.0 + @exp(-gc))) * uc;
                const want_post = @min(want_g / (1.0 + @exp(-want_g)), @as(f32, 7.0)) * uc;
                try testing.expectApproxEqAbs(want_pre, got_pre[r * cols + c], 1e-4);
                try testing.expectApproxEqAbs(want_post, got_post[r * cols + c], 1e-4);
            }
        }
        // Verify NaN gate propagates instead of silently zeroing.
        const nan_g = [_]f32{ std.math.nan(f32), -90.0 };
        const one_u = [_]f32{ 1.0, 1.0 };
        var mg = try uploadF32(ctx, &nan_g, 1, 2);
        defer mg.deinit();
        var mu = try uploadF32(ctx, &one_u, 1, 2);
        defer mu.deinit();
        const nan_out = try ctx.acquirePooled(2 * @sizeOf(f32));
        defer ctx.releasePooled(nan_out);
        const npass = try ctx.beginSecondary();
        encodeSwiglu(npass, pipes, mg.entry.buf, 0, mu.entry.buf, 0, nan_out.buf, 0, 1, 2, 7.0, false);
        try npass.commit().wait();
        const got_nan: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, nan_out.buf.bytes()[0 .. 2 * @sizeOf(f32)]));
        try testing.expect(std.math.isNan(got_nan[0]));
        try testing.expectEqual(@as(f32, 0.0), got_nan[1]);
    }

    // 3. relErr matches CPU f64 tr(E H E^T) / tr(W H W^T).
    {
        const out_d: usize = 33;
        const in_d: usize = 41;
        const w = try testing.allocator.alloc(f32, out_d * in_d);
        defer testing.allocator.free(w);
        const deq = try testing.allocator.alloc(f32, out_d * in_d);
        defer testing.allocator.free(deq);
        const x = try testing.allocator.alloc(f32, 50 * in_d);
        defer testing.allocator.free(x);
        const h = try testing.allocator.alloc(f32, in_d * in_d);
        defer testing.allocator.free(h);
        for (w, deq) |*wv, *dv| {
            const v = rng.floatNorm(f32) * 0.5;
            wv.* = v;
            dv.* = v + rng.floatNorm(f32) * 0.05;
        }
        for (x) |*v| v.* = rng.floatNorm(f32);
        @memset(h, 0);
        for (0..in_d) |i| for (0..in_d) |j| {
            var s: f64 = 0;
            for (0..50) |k| s += @as(f64, x[k * in_d + i]) * @as(f64, x[k * in_d + j]);
            h[i * in_d + j] = @floatCast(s);
        };
        var mh = try uploadF32(ctx, h, in_d, in_d);
        defer mh.deinit();
        const got = try relErr(ctx, deq, w, out_d, in_d, mh.entry.buf, 0);
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..out_d) |r| {
            for (0..in_d) |i| {
                var ehi: f64 = 0;
                var whi: f64 = 0;
                for (0..in_d) |j| {
                    ehi += @as(f64, deq[r * in_d + j] - w[r * in_d + j]) * @as(f64, h[j * in_d + i]);
                    whi += @as(f64, w[r * in_d + j]) * @as(f64, h[j * in_d + i]);
                }
                num += ehi * @as(f64, deq[r * in_d + i] - w[r * in_d + i]);
                den += whi * @as(f64, w[r * in_d + i]);
            }
        }
        try testing.expectApproxEqRel(num / den, got, 1e-4);
    }

    // 4. Grouped SYRK [m=77, groups=4, n=69] (BF16 input + beta=1.0 accum) matches CPU f64.
    {
        const M: usize = 77;
        const G: usize = 4;
        const N: usize = 69;
        const a_bf16 = try testing.allocator.alloc(u16, M * G * N);
        defer testing.allocator.free(a_bf16);
        for (a_bf16) |*v| v.* = bf16FromF32(rng.floatNorm(f32) * 0.5);
        var ma = try uploadBf16(ctx, a_bf16, M * G, N);
        defer ma.deinit();
        const c_entry = try ctx.acquirePooled(G * N * N * @sizeOf(f32));
        defer ctx.releasePooled(c_entry);
        const pass = try ctx.beginSecondary();
        encodeSyrkGroupedAta(pass, pipes, ma.entry.buf, 0, .bf16, c_entry.buf, 0, M, G, N, 1.0, 0.0);
        barrierIfM3(pass);
        encodeSyrkGroupedAta(pass, pipes, ma.entry.buf, 0, .bf16, c_entry.buf, 0, M, G, N, 0.5, 1.0);
        try pass.commit().wait();
        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_entry.buf.bytes()[0 .. G * N * N * @sizeOf(f32)]));
        for (0..G) |g| {
            for (0..N) |i| {
                for (0..N) |j| {
                    try testing.expectEqual(got[g * N * N + i * N + j], got[g * N * N + j * N + i]);
                    var dot: f64 = 0;
                    for (0..M) |k| {
                        const ai: f64 = f32FromBf16(a_bf16[(k * G + g) * N + i]);
                        const aj: f64 = f32FromBf16(a_bf16[(k * G + g) * N + j]);
                        dot += ai * aj;
                    }
                    try testing.expectApproxEqAbs(@as(f32, @floatCast(1.5 * dot)), got[g * N * N + i * N + j], 5e-4);
                }
            }
        }
    }
}

test "metal_ops: relErr SYRK (out>=in) and GEMM (out<in) paths plus batched Hessian kernels match CPU f64" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    const pipes = try pipelines(ctx);
    var prng = std.Random.DefaultPrng.init(0xBA7C_1122);
    const rng = prng.random();

    // 1. relErr for both out >= in (SYRK path, aligned & ragged) and out < in (GEMM path).
    for ([_][2]usize{ .{ 192, 64 }, .{ 137, 69 }, .{ 33, 73 } }) |dims| {
        const out_d = dims[0];
        const in_d = dims[1];
        const w = try testing.allocator.alloc(f32, out_d * in_d);
        defer testing.allocator.free(w);
        const deq = try testing.allocator.alloc(f32, out_d * in_d);
        defer testing.allocator.free(deq);
        const x = try testing.allocator.alloc(f32, 60 * in_d);
        defer testing.allocator.free(x);
        const h = try testing.allocator.alloc(f32, in_d * in_d);
        defer testing.allocator.free(h);
        for (w, deq) |*wv, *dv| {
            const v = rng.floatNorm(f32) * 0.5;
            wv.* = v;
            dv.* = v + rng.floatNorm(f32) * 0.05;
        }
        for (x) |*v| v.* = rng.floatNorm(f32);
        for (0..in_d) |i| for (0..in_d) |j| {
            var s: f64 = 0;
            for (0..60) |k| s += @as(f64, x[k * in_d + i]) * @as(f64, x[k * in_d + j]);
            h[i * in_d + j] = @floatCast(s);
        };
        var mh = try uploadF32(ctx, h, in_d, in_d);
        defer mh.deinit();
        const got = try relErr(ctx, deq, w, out_d, in_d, mh.entry.buf, 0);
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..out_d) |r| {
            for (0..in_d) |i| {
                var ehi: f64 = 0;
                var whi: f64 = 0;
                for (0..in_d) |j| {
                    ehi += @as(f64, deq[r * in_d + j] - w[r * in_d + j]) * @as(f64, h[j * in_d + i]);
                    whi += @as(f64, w[r * in_d + j]) * @as(f64, h[j * in_d + i]);
                }
                num += ehi * @as(f64, deq[r * in_d + i] - w[r * in_d + i]);
                den += whi * @as(f64, w[r * in_d + i]);
            }
        }
        try testing.expectApproxEqRel(num / den, got, 1e-4);
    }

    // 2. Batched indexed SYRK (f32 + bf16), batched gate+up GEMM (f32 + bf16), and batched SYRK on ragged M/N/K.
    const nv: usize = 3;
    const ms = [nv]usize{ 71, 17, 132 };
    const scales = [nv]f32{ 1.0, 1.5, 0.75 };
    const src_rows: usize = 95;
    const K: usize = 72; // multiple of 4 to also exercise float4 interior + ragged tail
    const N: usize = 68;
    var total_m: usize = 0;
    var max_m: usize = 0;
    for (ms) |m| {
        total_m += m;
        max_m = @max(max_m, m);
    }
    const x_f32 = try testing.allocator.alloc(f32, src_rows * K);
    defer testing.allocator.free(x_f32);
    const x_bf16 = try testing.allocator.alloc(u16, src_rows * K);
    defer testing.allocator.free(x_bf16);
    for (x_f32, x_bf16) |*vf, *vb| {
        const v = rng.floatNorm(f32) * 0.5;
        vf.* = v;
        vb.* = bf16FromF32(v);
    }
    const idx_all = try testing.allocator.alloc(i32, total_m);
    defer testing.allocator.free(idx_all);
    for (idx_all) |*id| id.* = @intCast(rng.uintLessThan(usize, src_rows));

    var mx_f = try uploadF32(ctx, x_f32, src_rows, K);
    defer mx_f.deinit();
    var mx_b = try uploadBf16(ctx, x_bf16, src_rows, K);
    defer mx_b.deinit();
    const idx_entry = try ctx.acquirePooled(total_m * @sizeOf(i32));
    defer ctx.releasePooled(idx_entry);
    @memcpy(idx_entry.buf.bytes()[0 .. total_m * @sizeOf(i32)], std.mem.sliceAsBytes(idx_all));

    const syrk_meta_entry = try ctx.acquirePooled(nv * @sizeOf(ExpertSyrkMeta));
    defer ctx.releasePooled(syrk_meta_entry);
    const syrk_meta: []ExpertSyrkMeta = @alignCast(std.mem.bytesAsSlice(ExpertSyrkMeta, syrk_meta_entry.buf.bytes()[0 .. nv * @sizeOf(ExpertSyrkMeta)]));
    const gemm_meta_entry = try ctx.acquirePooled(nv * @sizeOf(ExpertGemmMeta));
    defer ctx.releasePooled(gemm_meta_entry);
    const gemm_meta: []ExpertGemmMeta = @alignCast(std.mem.bytesAsSlice(ExpertGemmMeta, gemm_meta_entry.buf.bytes()[0 .. nv * @sizeOf(ExpertGemmMeta)]));
    var roff: u32 = 0;
    for (0..nv) |e| {
        syrk_meta[e] = .{ .row_off = roff, .m = @intCast(ms[e]), .out_idx = @intCast(e), .scale = scales[e] };
        gemm_meta[e] = .{ .row_off = roff, .m = @intCast(ms[e]), .w_idx = @intCast(e) };
        roff += @intCast(ms[e]);
    }

    // 2a. syrk_indexed_batched_f32 (bf16 input)
    const c_idx_entry = try ctx.acquirePooled(nv * K * K * @sizeOf(f32));
    defer ctx.releasePooled(c_idx_entry);
    {
        const pass = try ctx.beginSecondary();
        encodeSyrkIndexedBatched(pass, pipes, mx_b.view(), idx_entry.buf, 0, syrk_meta_entry.buf, 0, c_idx_entry.buf, 0, nv);
        try pass.commit().wait();
    }
    const got_idx: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_idx_entry.buf.bytes()[0 .. nv * K * K * @sizeOf(f32)]));
    for (0..nv) |e| {
        const me = syrk_meta[e];
        for (0..K) |i| for (0..K) |j| {
            try testing.expectEqual(got_idx[e * K * K + i * K + j], got_idx[e * K * K + j * K + i]);
            var dot: f64 = 0;
            for (0..me.m) |r| {
                const sr: usize = @intCast(idx_all[me.row_off + r]);
                dot += @as(f64, f32FromBf16(x_bf16[sr * K + i])) * @as(f64, f32FromBf16(x_bf16[sr * K + j]));
            }
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, me.scale) * dot)), got_idx[e * K * K + i * K + j], 5e-4);
        };
    }

    // 2b. gemm_f32_nn_batched_gu + syrk_batched_ata_f32
    const w_f32 = try testing.allocator.alloc(f32, nv * 2 * K * N);
    defer testing.allocator.free(w_f32);
    for (w_f32) |*v| v.* = rng.floatNorm(f32) * 0.3;
    var mw_f = try uploadF32(ctx, w_f32, nv * 2 * K, N);
    defer mw_f.deinit();
    const gathered_entry = try ctx.acquirePooled(total_m * K * @sizeOf(f32));
    defer ctx.releasePooled(gathered_entry);
    const g_entry = try ctx.acquirePooled(total_m * N * @sizeOf(f32));
    defer ctx.releasePooled(g_entry);
    const u_entry = try ctx.acquirePooled(total_m * N * @sizeOf(f32));
    defer ctx.releasePooled(u_entry);
    const c_dn_entry = try ctx.acquirePooled(nv * N * N * @sizeOf(f32));
    defer ctx.releasePooled(c_dn_entry);
    {
        const pass = try ctx.beginSecondary();
        encodeGatherF32(pass, pipes, mx_f.view(), idx_entry.buf, 0, gathered_entry.buf, 0, total_m);
        barrierIfM3(pass);
        encodeGemmF32BatchedGu(pass, pipes, gathered_entry.buf, 0, mw_f.entry.buf, 0, g_entry.buf, 0, u_entry.buf, 0, gemm_meta_entry.buf, 0, max_m, N, K, nv);
        barrierIfM3(pass);
        encodeSyrkBatchedAta(pass, pipes, g_entry.buf, 0, syrk_meta_entry.buf, 0, c_dn_entry.buf, 0, N, nv);
        try pass.commit().wait();
    }
    const got_g: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, g_entry.buf.bytes()[0 .. total_m * N * @sizeOf(f32)]));
    const got_u: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, u_entry.buf.bytes()[0 .. total_m * N * @sizeOf(f32)]));
    const got_dn: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c_dn_entry.buf.bytes()[0 .. nv * N * N * @sizeOf(f32)]));
    for (0..nv) |e| {
        const me = gemm_meta[e];
        const wg = w_f32[(e * 2) * K * N ..][0 .. K * N];
        const wu = w_f32[(e * 2 + 1) * K * N ..][0 .. K * N];
        for (0..me.m) |r| {
            const sr: usize = @intCast(idx_all[me.row_off + r]);
            for (0..N) |c| {
                var sg: f64 = 0;
                var su: f64 = 0;
                for (0..K) |k| {
                    const xv: f64 = x_f32[sr * K + k];
                    sg += xv * @as(f64, wg[k * N + c]);
                    su += xv * @as(f64, wu[k * N + c]);
                }
                try testing.expectApproxEqAbs(@as(f32, @floatCast(sg)), got_g[(me.row_off + r) * N + c], 2e-4);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(su)), got_u[(me.row_off + r) * N + c], 2e-4);
            }
        }
        for (0..N) |i| for (0..N) |j| {
            try testing.expectEqual(got_dn[e * N * N + i * N + j], got_dn[e * N * N + j * N + i]);
            var dot: f64 = 0;
            for (0..me.m) |r| {
                dot += @as(f64, got_g[(me.row_off + r) * N + i]) * @as(f64, got_g[(me.row_off + r) * N + j]);
            }
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, syrk_meta[e].scale) * dot)), got_dn[e * N * N + i * N + j], 5e-4);
        };
    }
}

test "metal_search_cpu: BF16 GEMM records ragged grids and wide byte offsets without a device" {
    const a = std.heap.c_allocator;
    var rec: metal.Recorder = .{};
    defer rec.cmds.deinit(a);
    defer rec.binds.deinit(a);
    defer rec.byte_recs.deinit(a);
    defer rec.arena.deinit(a);
    var queue: metal.Queue = undefined;
    const pass: metal.Pass = .{ .cmd = null, .encoder = null, .rec = &rec, .queue = &queue };
    var pipes: Pipelines = undefined;
    pipes.gemm_bf16_to_f32_nn = .{ .raw = null, .max_threads = 128, .pso_id = 1 };
    pipes.gemm_bf16_to_f32_nn_batched_gu = .{ .raw = null, .max_threads = 128, .pso_id = 2 };
    const buf: metal.Buffer = .{ .raw = null };
    const off = (1 << 32) + 16;
    for ([_]usize{ 1, 7, 15, 31, 63, 64, 65 }) |m| {
        rec.clear();
        encodeGemmBf16ToF32(pass, pipes, buf, off, buf, off, buf, off, m, 65, 33);
        encodeGemmBf16ToF32BatchedGu(pass, pipes, buf, off, buf, off, buf, off, buf, off, buf, off, m, 128, 64, 3);
        try testing.expectEqual(2, rec.cmds.items.len);
        for (rec.cmds.items, 0..) |cmd, i| {
            try testing.expect(cmd.groups and cmd.group.x == 128);
            try testing.expectEqual(i + 1, cmd.pso_id);
            try testing.expectEqual(2 + 2 * i, cmd.grid.x);
            try testing.expectEqual(1 + @as(usize, @intFromBool(m > 64)), cmd.grid.y);
            try testing.expectEqual(1 + 2 * i, cmd.grid.z);
        }
        for (rec.binds.items) |bind| try testing.expectEqual(off, bind.offset);
    }
}
