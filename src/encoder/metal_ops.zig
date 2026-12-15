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
        // Release Metal buffer and commit residency removal BEFORE unmapping the backing pages.
        if (self.tracked_cap > 0) {
            self.ctx.releaseTracked(self.buf, self.tracked_cap);
        } else {
            self.buf.release();
        }
        if (self.mapped) |m| {
            metal.commitResident();
            _ = std.c.munmap(m.ptr, m.len);
            self.mapped = null;
        }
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

// ── Metal shader library (compiled once with MTLMathModeSafe = exact IEEE-754 FP32) ─────────────────

const ops_prefix = "encoder_ops_v1";
const ops_entries = [_][:0]const u8{
    "gather_cast_f32",
    "gather_bf16",
    "fused_swiglu_clamp_f32",
    "syrk_ata_f32",
    "syrk_grouped_ata_f32",
    "gemm_f32_nn",
    "gemm_f32_tn",
    "gemm_f32_nt",
    "gemm_bf16_to_f32_nn_fallback",
    "sub_f32",
    "dot_partial_f32",
};

const bf16_fast_key = ops_prefix ++ ":gemm_bf16_to_f32_nn_fast";
var bf16_fast_unavailable: std.atomic.Value(bool) = .init(false);

pub const Pipelines = struct {
    gather_cast_f32: metal.Pipeline,
    gather_bf16: metal.Pipeline,
    fused_swiglu_clamp_f32: metal.Pipeline,
    syrk_ata_f32: metal.Pipeline,
    syrk_grouped_ata_f32: metal.Pipeline,
    gemm_f32_nn: metal.Pipeline,
    gemm_f32_tn: metal.Pipeline,
    gemm_f32_nt: metal.Pipeline,
    gemm_bf16_to_f32_nn: metal.Pipeline,
    sub_f32: metal.Pipeline,
    dot_partial_f32: metal.Pipeline,
};

pub fn pipelines(ctx: *metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!Pipelines {
    try ctx.compileEntries(ops_prefix, ops_msl, &ops_entries, true);
    const bf16_fallback = ctx.getCached(ops_prefix ++ ":gemm_bf16_to_f32_nn_fallback").?;
    const bf16_pipe = if (bf16_fast_unavailable.load(.acquire))
        bf16_fallback
    else
        ctx.getOrCompile(bf16_fast_key, bf16_fast_msl, "gemm_bf16_to_f32_nn_fast", true) catch blk: {
            bf16_fast_unavailable.store(true, .release);
            break :blk bf16_fallback;
        };
    return .{
        .gather_cast_f32 = ctx.getCached(ops_prefix ++ ":gather_cast_f32").?,
        .gather_bf16 = ctx.getCached(ops_prefix ++ ":gather_bf16").?,
        .fused_swiglu_clamp_f32 = ctx.getCached(ops_prefix ++ ":fused_swiglu_clamp_f32").?,
        .syrk_ata_f32 = ctx.getCached(ops_prefix ++ ":syrk_ata_f32").?,
        .syrk_grouped_ata_f32 = ctx.getCached(ops_prefix ++ ":syrk_grouped_ata_f32").?,
        .gemm_f32_nn = ctx.getCached(ops_prefix ++ ":gemm_f32_nn").?,
        .gemm_f32_tn = ctx.getCached(ops_prefix ++ ":gemm_f32_tn").?,
        .gemm_f32_nt = ctx.getCached(ops_prefix ++ ":gemm_f32_nt").?,
        .gemm_bf16_to_f32_nn = bf16_pipe,
        .sub_f32 = ctx.getCached(ops_prefix ++ ":sub_f32").?,
        .dot_partial_f32 = ctx.getCached(ops_prefix ++ ":dot_partial_f32").?,
    };
}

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

// ── Standalone synchronous helpers ───────────────────────────────────────────────────────────────────

/// Computes `tr(E H E^T) / tr(W H W^T)` on the secondary Metal queue where `E = deq - w`,
/// `deq` and `w` are row-major `[out, in]`, and `h_buf` holds `H` (`[in, in]` F32).
/// Chunks along `out` (~32 MiB/chunk) and computes `E = deq - w` in place to bound peak GPU memory
/// even on full-vocabulary `lm_head` matrices (e.g. `248,320 x 2560`).
pub fn relErr(ctx: *metal_ctx.Ctx, deq: []const f32, w: []const f32, out: usize, in: usize, h_buf: metal.Buffer, h_offset: usize) Error!f64 {
    if (deq.len != out * in or w.len != out * in) return error.OpsBadShape;
    if (out == 0 or in == 0) return 0;
    const pipes = try pipelines(ctx);
    const row_bytes = in * @sizeOf(f32);
    const chunk_rows = @min(out, @max(@as(usize, 1), (32 << 20) / row_bytes));
    const max_chunk_bytes = chunk_rows * row_bytes;

    const w_entry = try ctx.acquirePooled(max_chunk_bytes);
    defer ctx.releasePooled(w_entry);
    const d_entry = try ctx.acquirePooled(max_chunk_bytes);
    defer ctx.releasePooled(d_entry);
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
        const elem_bytes = elem_count * @sizeOf(f32);
        const start = row0 * in;
        @memcpy(w_entry.buf.bytes()[0..elem_bytes], std.mem.sliceAsBytes(w[start .. start + elem_count]));
        @memcpy(d_entry.buf.bytes()[0..elem_bytes], std.mem.sliceAsBytes(deq[start .. start + elem_count]));

        const pass = try ctx.beginSecondary();
        // 1. E = deq - w in place inside d_entry
        encodeSubF32(pass, pipes, d_entry.buf, 0, w_entry.buf, 0, d_entry.buf, 0, chunk, in);
        barrierIfM3(pass);
        // 2. AH = E @ H
        encodeGemmF32(pass, pipes, .nn, d_entry.buf, 0, h_buf, h_offset, ah_entry.buf, 0, chunk, in, in, 1.0, 0.0);
        barrierIfM3(pass);
        // 3. num_partials = dot(AH, E)
        const n_tgs = encodeDotPartialF32(pass, pipes, ah_entry.buf, 0, d_entry.buf, 0, part_entry.buf, 0, elem_count);
        barrierIfM3(pass);
        // 4. AH = W @ H (reuses ah_entry)
        encodeGemmF32(pass, pipes, .nn, w_entry.buf, 0, h_buf, h_offset, ah_entry.buf, 0, chunk, in, in, 1.0, 0.0);
        barrierIfM3(pass);
        // 5. den_partials = dot(AH, W)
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
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[32][68];
    \\    threadgroup float Bs[32][68];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device float* Af = (const device float*)a_raw;
    \\    const device bfloat* Ab = (const device bfloat*)a_raw;
    \\
    \\    const uint rk = tid >> 4u;        // 0..7
    \\    const uint rc = (tid & 15u) * 4u; // 0..60
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.m; k0 += 32u) {
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = rk + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.m);
    \\            const ulong base_row = ulong(gk) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint c_a = row0 + rc + d;
    \\                float va = 0.0f;
    \\                if (k_ok && c_a < p.n) {
    \\                    va = (p.is_bf16 != 0u) ? float(Ab[base_row + c_a]) : Af[base_row + c_a];
    \\                }
    \\                As[k][rc + d] = va;
    \\                if (!diag) {
    \\                    const uint c_b = col0 + rc + d;
    \\                    float vb = 0.0f;
    \\                    if (k_ok && c_b < p.n) {
    \\                        vb = (p.is_bf16 != 0u) ? float(Ab[base_row + c_b]) : Af[base_row + c_b];
    \\                    }
    \\                    Bs[k][rc + d] = vb;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir) {
    \\                simdgroup_load(af[ir], &As[kk][sg_r * 32u + ir * 8u], 68, ulong2(0, 0), true);
    \\            }
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], &As[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            for (uint ir = 0; ir < 4u; ++ir) {
    \\                for (uint ic = 0; ic < 4u; ++ic) {
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint lr = idx >> 3u;
    \\                const uint lc = idx & 7u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + lr;
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + lc;
    \\                if (gr < p.n && gc < p.n) {
    \\                    if (!diag || gr <= gc) {
    \\                        float val = p.scale * OutTile[sg_id][idx];
    \\                        if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                        C[ulong(gr) * n_ul + gc] = val;
    \\                        if (gr != gc) C[ulong(gc) * n_ul + gr] = val;
    \\                    }
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
    \\
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[32][68];
    \\    threadgroup float Bs[32][68];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const device float* Af = (const device float*)a_raw;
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
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = rk + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.m);
    \\            const ulong base_row = (ulong(gk) * g_ul + g_off) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint c_a = row0 + rc + d;
    \\                float va = 0.0f;
    \\                if (k_ok && c_a < p.n) {
    \\                    va = (p.is_bf16 != 0u) ? float(Ab[base_row + c_a]) : Af[base_row + c_a];
    \\                }
    \\                As[k][rc + d] = va;
    \\                if (!diag) {
    \\                    const uint c_b = col0 + rc + d;
    \\                    float vb = 0.0f;
    \\                    if (k_ok && c_b < p.n) {
    \\                        vb = (p.is_bf16 != 0u) ? float(Ab[base_row + c_b]) : Af[base_row + c_b];
    \\                    }
    \\                    Bs[k][rc + d] = vb;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[kk][sg_r * 32u + ir * 8u], 68, ulong2(0, 0), true);
    \\            for (uint ic = 0; ic < 4u; ++ic) {
    \\                if (diag) {
    \\                    simdgroup_load(bf[ic], &As[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\                } else {
    \\                    simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\                }
    \\            }
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.n && gc < p.n) {
    \\                    if (!diag || gr <= gc) {
    \\                        float val = p.scale * OutTile[sg_id][idx];
    \\                        if (p.beta != 0.0f) val += p.beta * C[c_base + ulong(gr) * n_ul + gc];
    \\                        C[c_base + ulong(gr) * n_ul + gc] = val;
    \\                        if (gr != gc) C[c_base + ulong(gc) * n_ul + gr] = val;
    \\                    }
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[64][36];
    \\    threadgroup float Bs[32][68];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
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
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint r = a_r0 + s * 16u;
    \\            const uint gr = row0 + r;
    \\            const bool r_ok = (gr < p.m);
    \\            const ulong a_base = ulong(gr) * k_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gk = k0 + a_c0 + d;
    \\                As[r][a_c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : 0.0f;
    \\            }
    \\        }
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = b_r0 + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.k);
    \\            const ulong b_base = ulong(gk) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gc = col0 + b_c0 + d;
    \\                Bs[k][b_c0 + d] = (k_ok && gc < p.n) ? B[b_base + gc] : 0.0f;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[sg_r * 32u + ir * 8u][kk], 36, ulong2(0, 0), false);
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.m && gc < p.n) {
    \\                    float val = p.alpha * OutTile[sg_id][idx];
    \\                    if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                    C[ulong(gr) * n_ul + gc] = val;
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[32][68];
    \\    threadgroup float Bs[32][68];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint rk = tid >> 4u;
    \\    const uint rc = (tid & 15u) * 4u;
    \\    const ulong m_ul = ulong(p.m);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = rk + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.k);
    \\            const ulong a_base = ulong(gk) * m_ul;
    \\            const ulong b_base = ulong(gk) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gr = row0 + rc + d;
    \\                const uint gc = col0 + rc + d;
    \\                As[k][rc + d] = (k_ok && gr < p.m) ? A[a_base + gr] : 0.0f;
    \\                Bs[k][rc + d] = (k_ok && gc < p.n) ? B[b_base + gc] : 0.0f;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[kk][sg_r * 32u + ir * 8u], 68, ulong2(0, 0), true);
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.m && gc < p.n) {
    \\                    float val = p.alpha * OutTile[sg_id][idx];
    \\                    if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                    C[ulong(gr) * n_ul + gc] = val;
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[64][36];
    \\    threadgroup float Bs[64][36];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint r0 = tid >> 3u;        // 0..15
    \\    const uint c0 = (tid & 7u) * 4u;  // 0..28
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint r = r0 + s * 16u;
    \\            const uint gr = row0 + r;
    \\            const uint gc = col0 + r;
    \\            const bool r_ok = (gr < p.m);
    \\            const bool c_ok = (gc < p.n);
    \\            const ulong a_base = ulong(gr) * k_ul;
    \\            const ulong b_base = ulong(gc) * k_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gk = k0 + c0 + d;
    \\                As[r][c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : 0.0f;
    \\                Bs[r][c0 + d] = (c_ok && gk < p.k) ? B[b_base + gk] : 0.0f;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[sg_r * 32u + ir * 8u][kk], 36, ulong2(0, 0), false);
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], &Bs[sg_c * 32u + ic * 8u][kk], 36, ulong2(0, 0), true);
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.m && gc < p.n) {
    \\                    float val = p.alpha * OutTile[sg_id][idx];
    \\                    if (p.beta != 0.0f) val += p.beta * C[ulong(gr) * n_ul + gc];
    \\                    C[ulong(gr) * n_ul + gc] = val;
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup float As[64][36];
    \\    threadgroup float Bs[32][68];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint r = a_r0 + s * 16u;
    \\            const uint gr = row0 + r;
    \\            const bool r_ok = (gr < p.m);
    \\            const ulong a_base = ulong(gr) * k_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gk = k0 + a_c0 + d;
    \\                As[r][a_c0 + d] = (r_ok && gk < p.k) ? float(A[a_base + gk]) : 0.0f;
    \\            }
    \\        }
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = b_r0 + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.k);
    \\            const ulong b_base = ulong(gk) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gc = col0 + b_c0 + d;
    \\                Bs[k][b_c0 + d] = (k_ok && gc < p.n) ? float(B[b_base + gc]) : 0.0f;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4];
    \\            simdgroup_float8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[sg_r * 32u + ir * 8u][kk], 36, ulong2(0, 0), false);
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 68, ulong2(0, 0), false);
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.m && gc < p.n) {
    \\                    C[ulong(gr) * n_ul + gc] = OutTile[sg_id][idx];
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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

// Hardware BF16 simdgroup_bfloat8x8 MMA fast path (compiled independently so Apple7/Apple8 GPUs
// cleanly fall back to `gemm_bf16_to_f32_nn_fallback` without failing `ops_msl` compilation).
const bf16_fast_msl: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\#if !defined(__HAVE_BFLOAT__)
    \\#error "simdgroup_bfloat8x8 requires __HAVE_BFLOAT__"
    \\#endif
    \\struct GemmParams {
    \\    uint m;
    \\    uint n;
    \\    uint k;
    \\    uint _pad;
    \\    float alpha;
    \\    float beta;
    \\};
    \\kernel void gemm_bf16_to_f32_nn_fast(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* B [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\    const uint tid = tid2.x;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    const uint sg_r = sg_id >> 1u;
    \\    const uint sg_c = sg_id & 1u;
    \\
    \\    threadgroup bfloat As[64][40];
    \\    threadgroup bfloat Bs[32][72];
    \\    threadgroup float OutTile[4][64];
    \\
    \\    simdgroup_float8x8 acc[4][4];
    \\    for (uint ir = 0; ir < 4; ++ir)
    \\        for (uint ic = 0; ic < 4; ++ic)
    \\            acc[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint a_r0 = tid >> 3u;
    \\    const uint a_c0 = (tid & 7u) * 4u;
    \\    const uint b_r0 = tid >> 4u;
    \\    const uint b_c0 = (tid & 15u) * 4u;
    \\    const ulong k_ul = ulong(p.k);
    \\    const ulong n_ul = ulong(p.n);
    \\
    \\    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint r = a_r0 + s * 16u;
    \\            const uint gr = row0 + r;
    \\            const bool r_ok = (gr < p.m);
    \\            const ulong a_base = ulong(gr) * k_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gk = k0 + a_c0 + d;
    \\                As[r][a_c0 + d] = (r_ok && gk < p.k) ? A[a_base + gk] : bfloat(0.0f);
    \\            }
    \\        }
    \\        for (uint s = 0; s < 4u; ++s) {
    \\            const uint k = b_r0 + s * 8u;
    \\            const uint gk = k0 + k;
    \\            const bool k_ok = (gk < p.k);
    \\            const ulong b_base = ulong(gk) * n_ul;
    \\            for (uint d = 0; d < 4u; ++d) {
    \\                const uint gc = col0 + b_c0 + d;
    \\                Bs[k][b_c0 + d] = (k_ok && gc < p.n) ? B[b_base + gc] : bfloat(0.0f);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32u; kk += 8u) {
    \\            simdgroup_bfloat8x8 af[4];
    \\            simdgroup_bfloat8x8 bf[4];
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                simdgroup_load(af[ir], &As[sg_r * 32u + ir * 8u][kk], 40, ulong2(0, 0), false);
    \\            for (uint ic = 0; ic < 4u; ++ic)
    \\                simdgroup_load(bf[ic], &Bs[kk][sg_c * 32u + ic * 8u], 72, ulong2(0, 0), false);
    \\            for (uint ir = 0; ir < 4u; ++ir)
    \\                for (uint ic = 0; ic < 4u; ++ic)
    \\                    simdgroup_multiply_accumulate(acc[ir][ic], af[ir], bf[ic], acc[ir][ic]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint ir = 0; ir < 4u; ++ir) {
    \\        for (uint ic = 0; ic < 4u; ++ic) {
    \\            simdgroup_store(acc[ir][ic], &OutTile[sg_id][0], 8);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint pass_i = 0; pass_i < 2u; ++pass_i) {
    \\                const uint idx = lane + pass_i * 32u;
    \\                const uint gr = row0 + sg_r * 32u + ir * 8u + (idx >> 3u);
    \\                const uint gc = col0 + sg_c * 32u + ic * 8u + (idx & 7u);
    \\                if (gr < p.m && gc < p.n) {
    \\                    C[ulong(gr) * n_ul + gc] = OutTile[sg_id][idx];
    \\                }
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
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
