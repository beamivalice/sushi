//! Lightweight cross-unit data types, enums, error sets, and pure leaf helpers shared
//! across the `bento_codecs.o` C-ABI boundary.
//!
//! Deliberately imports ONLY `src/bento/core/` leaves and `encode_common.zig` — never any
//! heavy GPU search, Metal shader, or quantization implementation — so callers (`bento.o`,
//! per-arch units) stay completely decoupled from heavy codec bodies.
const std = @import("std");
const builtin = @import("builtin");
const format = @import("sushi_trellis").format;
const codebook_tables = @import("sushi_trellis").codebook_tables;
const metal_ctx = @import("../core/metal_ctx.zig");
const source = @import("../core/source.zig");
const encode_common = @import("encode_common.zig");
pub const metal = metal_ctx.metal;

// ── Encode predicates & constants ────────────────────────────────────────────────────────────────────

pub const encode = struct {
    pub const tile_len = encode_common.tile_len;

    pub const Error = error{
        RateUnsupported,
        WindowTooNarrow,
        WindowUnsupported,
        ShapeMismatch,
        CodebookUnsupported,
        PinPassUnsupported,
    } || std.mem.Allocator.Error;

    pub const full_pin_pass: u32 = tile_len / 2;
    pub const default_pin_pass: u32 = 64;

    pub fn validPinPass(pin_pass: u32) bool {
        return pin_pass >= 16 and pin_pass <= full_pin_pass and pin_pass % 16 == 0;
    }

    pub const Code = union(enum) {
        hash_mask: format.HashMask,

        pub fn of(dec: format.Decode, rate: format.Rate) ?Code {
            return switch (dec.codebook) {
                .spec1 => if (dec.hashMask(rate)) |hm| .{ .hash_mask = hm } else null,
                .pair1, .mcg, .mul1, .std1, .alpha => null,
            };
        }

        pub fn value(self: Code, cw: u16) u16 {
            return switch (self) {
                .hash_mask => |hm| format.decodeHashMask(cw, hm),
            };
        }
    };

    pub fn needsTable(cb: format.Codebook) bool {
        return cb == .spec1;
    }

    pub fn tableSearchable(t: *const codebook_tables.Table) bool {
        return t.codebook == .spec1;
    }

    pub fn runnableRate(rate: format.Rate) bool {
        return rate.n % 2 == 0 and rate.n >= 24 and rate.n <= format.Rate.max_n;
    }

    pub fn searchable(dec: format.Decode, rate: format.Rate) bool {
        if (pairSearchable(dec, rate)) return true;
        if (dec.codebook != .spec1) return false;
        if (dec.window == .w16_18) return false;
        const w = dec.window.bits();
        if (w < 12 or w > 16) return false;
        if (rate.n % 2 != 0 or rate.n < format.Rate.min_n or rate.n > format.Rate.max_n) return false;
        const kmax = (rate.n + 15) / 16;
        if (kmax >= w) return false;
        return Code.of(dec, rate) != null;
    }

    pub fn pairSearchable(policy: format.Decode, rate: format.Rate) bool {
        const dec = policy.effectiveForRate(rate);
        if (dec.codebook != .pair1 or (dec.window != .w16 and !(dec.window == .w18 and rate.n >= 44))) return false;
        return dec.pairForRate(rate) != null;
    }

    pub fn tableSearchableAny(t: *const codebook_tables.Table) bool {
        return t.codebook == .spec1 or t.codebook == .pair1;
    }
};

// ── GPU Factor types ─────────────────────────────────────────────────────────────────────────────────

pub const gpu_factor = struct {
    pub const Precision = enum { f64, f32 };

    pub const Stats = struct {
        retries: usize = 0,
        fallbacks: usize = 0,
        ns: u64 = 0,
    };
};

// ── Pair Search types ────────────────────────────────────────────────────────────────────────────────

pub const pair_search = struct {
    pub const Pair1I8Aware = enum { off, blend, pure };
};

// ── Quantize types & sign generator ──────────────────────────────────────────────────────────────────

pub const quantize = struct {
    pub const OutScales = enum { auto, always, never };

    pub const Regularized = struct {
        inner: []f32,
        suh: []f32,
        svh: []f32,

        pub fn deinit(self: *Regularized, allocator: std.mem.Allocator) void {
            allocator.free(self.inner);
            allocator.free(self.suh);
            allocator.free(self.svh);
        }
    };

    pub const Quantized = struct {
        packed_out: []u16,
        suh: []u16,
        svh: []u16,
        g: f32,

        pub fn deinit(self: *Quantized, allocator: std.mem.Allocator) void {
            allocator.free(self.packed_out);
            allocator.free(self.suh);
            allocator.free(self.svh);
        }
    };

    pub fn signs(allocator: std.mem.Allocator, seed: u64, name: []const u8, len: usize) ![]f32 {
        var state = seed;
        for (name) |b| state = splitmix(state ^ b);
        state = splitmix(state);
        const out = try allocator.alloc(f32, len);
        for (out) |*v| {
            state = splitmix(state);
            v.* = if (state & 1 == 0) 1 else -1;
        }
        return out;
    }

    fn splitmix(x: u64) u64 {
        var z = x +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
};

// ── Metal Search types ───────────────────────────────────────────────────────────────────────────────

pub const metal_search = struct {
    pub const Error = encode.Error || metal.Error || error{
        EmptyTensor,
        GeometryUnsupported,
        MetalKernelCompileFailed,
        HessianNotPositiveDefinite,
    };

    pub const TensorJob = struct {
        w: []const f32,
        h: []const f32,
        sign_in: []const f32,
        sign_out: []const f32,
        out_scales: ?[]const f32 = null,
    };

    pub const Prepared = struct {
        allocator: std.mem.Allocator,
        in: usize,
        out: usize,
        reg: []quantize.Regularized,
        l: [][]f32,
        diag_b: [][]f32,
        damped: [][]f32,
        means: []f64,
        factor_owner: []usize,
        precision: gpu_factor.Precision,
        factor_stats: gpu_factor.Stats = .{},

        pub fn deinit(self: *Prepared) void {
            for (self.reg, self.l, self.diag_b, self.damped) |*r, l, db, d| {
                r.deinit(self.allocator);
                self.allocator.free(l);
                self.allocator.free(db);
                self.allocator.free(d);
            }
            self.allocator.free(self.reg);
            self.allocator.free(self.l);
            self.allocator.free(self.diag_b);
            self.allocator.free(self.damped);
            self.allocator.free(self.means);
            self.allocator.free(self.factor_owner);
        }
    };

    pub const Side = struct {
        ctx: *anyopaque,
        step: *const fn (*anyopaque) anyerror!bool,
    };

    /// C-ABI error-marshaled side callback passed across compile units (zero raw `anyerror`).
    pub const CabiSide = struct {
        ctx: *anyopaque,
        step: *const fn (*anyopaque, *bool, *[*]const u8, *usize) callconv(.c) bool,
    };

    /// Opaque handle to a heap-allocated `metal_search.Batch` owned by `bento_codecs.o`.
    pub const BatchHandle = opaque {};
};

// ── Metal Ops types ──────────────────────────────────────────────────────────────────────────────────

pub const metal_ops = struct {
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

    pub const GpuSlice = struct {
        buf: metal.Buffer,
        offset: usize = 0,

        pub inline fn at(buf: metal.Buffer, offset: usize) GpuSlice {
            return .{ .buf = buf, .offset = offset };
        }

        pub inline fn whole(buf: metal.Buffer) GpuSlice {
            return .{ .buf = buf, .offset = 0 };
        }

        pub inline fn advance(self: GpuSlice, byte_delta: usize) GpuSlice {
            return .{ .buf = self.buf, .offset = self.offset + byte_delta };
        }

        pub inline fn bind(self: GpuSlice, pass: metal.Pass, slot: usize) void {
            pass.buffer(self.buf, self.offset, slot);
        }
    };

    pub const MatrixBuf = struct {
        data: GpuSlice,
        rows: u32,
        cols: u32,

        pub inline fn init(data: GpuSlice, rows: usize, cols: usize) MatrixBuf {
            return .{ .data = data, .rows = @intCast(rows), .cols = @intCast(cols) };
        }

        pub inline fn whole(buf: metal.Buffer, rows: usize, cols: usize) MatrixBuf {
            return .{ .data = GpuSlice.whole(buf), .rows = @intCast(rows), .cols = @intCast(cols) };
        }

        pub inline fn numel(self: MatrixBuf) usize {
            return @as(usize, self.rows) * @as(usize, self.cols);
        }

        pub inline fn byteLen(self: MatrixBuf, dtype: DType) usize {
            return self.numel() * dtype.itemsize();
        }

        pub inline fn toView(self: MatrixBuf, dtype: DType) MatrixView {
            return .{
                .buf = self.data.buf,
                .byte_offset = self.data.offset,
                .rows = self.rows,
                .cols = self.cols,
                .dtype = dtype,
            };
        }
    };

    pub const MatrixView = struct {
        buf: metal.Buffer,
        byte_offset: usize = 0,
        rows: usize,
        cols: usize,
        dtype: DType,

        pub fn byteLen(self: MatrixView) usize {
            return self.rows * self.cols * self.dtype.itemsize();
        }

        pub inline fn gpuSlice(self: MatrixView) GpuSlice {
            return .{ .buf = self.buf, .offset = self.byte_offset };
        }

        pub inline fn matrixBuf(self: MatrixView) MatrixBuf {
            return MatrixBuf.init(self.gpuSlice(), self.rows, self.cols);
        }
    };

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

        pub inline fn gpuSlice(self: OwnedMatrix) GpuSlice {
            return GpuSlice.whole(self.entry.buf);
        }

        pub inline fn matrixBuf(self: OwnedMatrix) MatrixBuf {
            return MatrixBuf.whole(self.entry.buf, self.rows, self.cols);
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

        pub inline fn gpuSlice(self: MappedMatrix) GpuSlice {
            return GpuSlice.whole(self.buf);
        }

        pub inline fn matrixBuf(self: MappedMatrix) MatrixBuf {
            return MatrixBuf.whole(self.buf, self.rows, self.cols);
        }

        pub fn deinit(self: *MappedMatrix) void {
            self.ctx.releaseMapped(self.buf, self.tracked_cap, self.mapped);
            self.mapped = null;
        }
    };

    pub const PrefetchedMatrix = struct {
        mapped: ?[]align(std.heap.page_size_min) u8 = null,
        need_bytes: usize = 0,
        rows: usize,
        cols: usize,
        dtype: DType,

        pub fn rawBytes(self: *const PrefetchedMatrix) []const u8 {
            if (self.mapped) |m| return m[0..self.need_bytes];
            return &.{};
        }

        pub fn deinit(self: *PrefetchedMatrix) void {
            if (self.mapped) |m| {
                _ = std.c.munmap(m.ptr, m.len);
                self.mapped = null;
            }
        }
    };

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

    pub const Trans = enum { nn, tn, nt };

    pub inline fn barrierIfM3(pass: metal.Pass) void {
        if (!pass.isMetal4()) pass.memoryBarrier();
    }
};

// ── STQ Tensor types ─────────────────────────────────────────────────────────────────────────────────

pub const stq_tensor = struct {
    /// Parses a bit rate `K` in `1..8.0` (0.125 steps) into a `format.Rate` (`n = 16 * K`, even).
    pub fn parseRateFloat(k: f64) ?format.Rate {
        if (!std.math.isFinite(k) or k < 1.0 or k > 8.0) return null;
        const n = k * 16.0;
        const rounded = @round(n);
        if (@abs(n - rounded) > 1e-6) return null;
        const as_int: u32 = @intFromFloat(rounded);
        if (as_int % 2 != 0 or as_int < format.Rate.min_n or as_int > format.Rate.max_n) return null;
        return .{ .n = as_int };
    }

    pub fn parseRateText(text: []const u8) ?format.Rate {
        const k = std.fmt.parseFloat(f64, text) catch return null;
        return parseRateFloat(k);
    }

    /// Validates and fills defaults for a `(rate, codebook, table, window)` tuple (`pair1` or `spec1` only).
    pub fn resolveDecodeSpec(rate: format.Rate, cb: format.Codebook, table_name: []const u8, window_opt: ?format.Window) !format.Decode {
        if (cb != .pair1 and cb != .spec1) return error.CodebookUnsupported;
        const default_table: []const u8 = if (cb == .pair1)
            if (window_opt == .w16 and rate.n >= 48) "pair1-w16-v1" else "pair1-v2"
        else if (window_opt == null or window_opt == .w16) "spec1-w16" else "spec1-w15";
        const table = codebook_tables.lookup(if (table_name.len > 0) table_name else default_table) orelse return error.TrellisCodebookTableUnknown;
        if (table.codebook != cb) return error.CodebookTableMismatch;
        const win = window_opt orelse table.window;
        if (!table.admits(win)) return if (cb == .pair1) error.Pair1WindowNot16 else error.WindowUnsupported;
        if (cb == .spec1) {
            if (!encode.runnableRate(rate)) return error.RateUnsupported;
            if (win.bits() < 12) return error.WindowUnsupported;
        }
        const dec: format.Decode = .{ .codebook = cb, .window = win, .table = codebook_tables.index(table) };
        if (!encode.searchable(dec, rate)) return if (cb == .pair1) error.Pair1RateUnsupported else error.RateUnsupported;
        return dec;
    }

    pub const Mode = enum { quantize, dequantize, verify };
    pub const OutDtype = enum { bf16, f16, f32 };

    pub const Rule = struct {
        pattern: []const u8,
        skip: bool = false,
        rate: ?format.Rate = null,
        codebook: ?format.Codebook = null,
        table_name: []const u8 = "",
        window: ?format.Window = null,
    };

    pub const ResolvedSpec = struct {
        rate: format.Rate,
        dec: format.Decode,
    };

    pub const Options = struct {
        mode: Mode = .quantize,
        in_path: []const u8 = "",
        out_path: []const u8 = "",
        stq_path: []const u8 = "",
        hessians_path: []const u8 = "",
        recipe_path: []const u8 = "",
        implicit_pair_table: bool = false,
        implicit_pair_window: bool = false,
        rate: format.Rate = .{ .n = 64 },
        dec: format.Decode = .{ .codebook = .spec1, .window = .w16, .table = null },
        tile_order: format.TileOrder = .pair_major,
        pin_pass: u32 = encode.default_pin_pass,
        seed: u64 = 0,
        min_numel: usize = 16384,
        transpose: bool = true,
        include: []const []const u8 = &.{},
        exclude: []const []const u8 = &.{},
        rules: []const Rule = &.{},
        out_dtype: OutDtype = .bf16,
        version: []const u8 = "sushi-encoder-1",

        /// A rule can move a fixed-W16 request across the boundary between v2 and legacy rows.
        pub fn ruleBase(self: *const Options, rule: Rule) format.Decode {
            var base = self.dec;
            if (self.implicit_pair_table) base.table = null;
            if (self.implicit_pair_window) {
                if (codebook_tables.lookup(rule.table_name)) |table| base.window = table.window;
            }
            return base;
        }
    };

    pub const Summary = struct {
        shards: usize = 0,
        quantized: usize = 0,
        passthrough: usize = 0,
        hessian_used: usize = 0,
        bytes_before: u64 = 0,
        bytes_after: u64 = 0,
        weighted_nmse: f64 = 0,
        max_abs_err: f32 = 0,
    };

    pub const Error = error{
        SameInOutPath,
        InputNotFound,
        InputDirEmpty,
        OutputExists,
        BadSafetensorsHeader,
        BadStqMetadata,
        BadStqRecipe,
        UnsupportedDtype,
        MissingStqTensor,
        ShapeMismatch,
        HessianShapeMismatch,
        SourceOpenFailed,
        ReadFailed,
        ShortRead,
        EmptyTensor,
        GeometryUnsupported,
        RateUnsupported,
        WindowUnsupported,
        CodebookUnsupported,
        CodebookTableMismatch,
        Pair1WindowNot16,
        Pair1RateUnsupported,
        PinPassUnsupported,
        TrellisCodebookTableUnknown,
        TensorError,
        SyncFailed,
        OutOfMemory,
    };

    pub const ReportFn = *const fn (ctx: ?*anyopaque, line: []const u8) void;
};

// ── Affine types ─────────────────────────────────────────────────────────────────────────────────────

pub const affine = struct {
    pub const AffineTriple = source.AffineTriple;

    pub const Error = error{
        EmptyTensor,
        GeometryUnsupported,
        ShapeMismatch,
        NonFiniteSourceWeight,
        NonFiniteAffineGrid,
    } || std.mem.Allocator.Error;

    pub const Quantized = struct {
        weight: []u32,
        scales: []u16,
        biases: []u16,
        rows: usize,
        w_cols: usize,
        s_cols: usize,

        pub fn deinit(self: *Quantized, allocator: std.mem.Allocator) void {
            allocator.free(self.weight);
            allocator.free(self.scales);
            allocator.free(self.biases);
            self.* = undefined;
        }
    };

    pub inline fn bf16ToF32(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }

    pub inline fn bf16FromF32(v: f32) u16 {
        if (std.math.isNan(v)) return 0x7FC0;
        const bits: u32 = @bitCast(v);
        const out: u32 = (bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16;
        return @truncate(out);
    }
};

// ── GPTQ types & Accelerate BLAS scope ───────────────────────────────────────────────────────────────

pub const gptq = struct {
    const blas_threading_single: c_uint = 1;

    extern "c" fn BLASSetThreading(threading: c_uint) c_int;
    extern "c" fn BLASGetThreading() c_uint;
    pub extern "c" fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: [*]const f32,
        lda: c_int,
        b: [*]const f32,
        ldb: c_int,
        beta: f32,
        c: [*]f32,
        ldc: c_int,
    ) void;

    pub const Error = error{
        GptqNotPositiveDefinite,
        GptqShape,
    } || std.mem.Allocator.Error;

    pub const BlasSingleThreadScope = struct {
        active: bool,
        prev: c_uint,

        pub fn enter(enable: bool) BlasSingleThreadScope {
            if (comptime builtin.os.tag != .macos) return .{ .active = false, .prev = 0 };
            if (!enable) return .{ .active = false, .prev = 0 };
            const prev = BLASGetThreading();
            if (prev == blas_threading_single) return .{ .active = false, .prev = prev };
            _ = BLASSetThreading(blas_threading_single);
            return .{ .active = true, .prev = prev };
        }

        pub fn exit(self: BlasSingleThreadScope) void {
            if (comptime builtin.os.tag != .macos) return;
            if (self.active) _ = BLASSetThreading(self.prev);
        }
    };

    pub const Grid = struct { bits: u8, group: usize };

    pub const Factor = struct {
        n: usize,
        u: []f32,
        dead: []bool,

        pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
            allocator.free(self.u);
            allocator.free(self.dead);
        }
    };

    pub const Rounded = struct {
        codes: []u8,
        scales: []u16,
        biases: []u16,
        deq: []f32,

        pub fn deinit(self: *Rounded, allocator: std.mem.Allocator) void {
            allocator.free(self.codes);
            allocator.free(self.scales);
            allocator.free(self.biases);
            allocator.free(self.deq);
        }
    };

    pub fn bitsRounded(bits: u32) bool {
        return bits >= 1 and bits <= 8 and 32 % bits == 0;
    }
};

// ── Target compensation types ────────────────────────────────────────────────────────────────────────

pub const target = struct {
    pub const alpha: f64 = 0.2;
    pub const damp: f64 = 0.01;
    pub const thin_rows: u64 = 2560;

    pub const Error = error{
        TargetNotPositiveDefinite,
    } || std.mem.Allocator.Error;

    pub fn alphaForRows(rows: u64, n_in: usize) f64 {
        const full: u64 = @max(4 * @as(u64, n_in), thin_rows);
        if (rows <= thin_rows) return 0;
        if (rows >= full) return alpha;
        return alpha * @as(f64, @floatFromInt(rows - thin_rows)) / @as(f64, @floatFromInt(full - thin_rows));
    }

    pub const Factor = struct {
        m: []f64,
        n: usize,

        pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
            allocator.free(self.m);
        }
    };
};

// ── Fast Dense codec types ───────────────────────────────────────────────────────────────────────────

pub const fast_dense = struct {
    pub const DenseCodec = enum { fast6_g1, fast8 };
    pub const OutputCodec = enum { fast8, bf16, fast6_g1 };

    pub const Accuracy = struct {
        signal: f64 = 0,
        noise: f64 = 0,
        max_abs_err: f64 = 0,

        pub fn add(self: *Accuracy, x: f64, y: f64) void {
            self.signal += x * x;
            self.noise += (x - y) * (x - y);
            self.max_abs_err = @max(self.max_abs_err, @abs(x - y));
        }

        pub fn sqnr(self: Accuracy) f64 {
            return if (self.noise == 0) std.math.inf(f64) else 10 * @log10(self.signal / self.noise);
        }
    };
};
