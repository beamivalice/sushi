//! Cross-unit C-ABI client facade for `bento_codecs.o` (`src/bento/codecs_unit.zig`).
//!
//! Under `-Dunits=true` (`split.call_bento_codecs_extern`):
//! - Invokes `sushi_bento_codecs_<name>` via `unit_call.callTyped`, never evaluating
//!   `@import("exports.zig")` so `bento.o` (and per-arch units) never compile or cache-watch
//!   heavy GPU codec implementations (`metal_search`, `pair_kernel`, `spec1_kernel`,
//!   `metal_ops`, `stq_tensor`, `quantize`, `gpu_factor`, `vision_affine`, etc.).
//! Under `-Dunits=false` and tests (`!remote`):
//! - Calls `exports.fns.<name>` directly with zero overhead.
const std = @import("std");
const host = @import("tensor_host");
const format = @import("sushi_trellis").format;
const metal_ctx = @import("../core/metal_ctx.zig");
const pool_mod = @import("../core/pool.zig");
const sink_mod = @import("../core/sink.zig");
const stages_mod = @import("../core/stages.zig");
const types = @import("types.zig");
const sigs = @import("sigs.zig");

pub const remote: bool = @hasDecl(host, "unit_split") and host.unit_split.call_bento_codecs_extern;

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(sigs.Sigs, name))) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    if (comptime remote) {
        return host.unit_call.callTyped("sushi_bento_codecs_" ++ name, @field(sigs.Sigs, name), args);
    } else {
        const exports = @import("exports.zig");
        return @call(.auto, @field(exports.fns, name), args);
    }
}

/// Ensures `bento_codecs.o`'s shared cells remain linked in `ReleaseFast` builds.
pub fn keepShared() void {
    if (comptime remote) {
        const abi = struct {
            extern fn sushi_bento_codecs_keep_shared() callconv(.c) void;
        };
        abi.sushi_bento_codecs_keep_shared();
    }
}

const SideAdapter = struct {
    side: types.metal_search.Side,

    fn stepCabi(raw: *anyopaque, out_more: *bool, err_ptr: *[*]const u8, err_len: *usize) callconv(.c) bool {
        const self: *SideAdapter = @ptrCast(@alignCast(raw));
        out_more.* = self.side.step(self.side.ctx) catch |e| {
            const ename = host.unit_call.err_name.format(e);
            err_ptr.* = ename.ptr;
            err_len.* = ename.len;
            return false;
        };
        return true;
    }
};

// ── Namespaced client wrappers matching `src/bento/codecs/*.zig` ─────────────────────────────────────

pub const encode = types.encode;
pub const gpu_factor = types.gpu_factor;

pub const pair_search = struct {
    pub const Pair1I8Aware = types.pair_search.Pair1I8Aware;

    pub fn getI8Aware() Pair1I8Aware {
        return call("pair_search_getI8Aware", .{});
    }

    pub fn setI8Aware(v: Pair1I8Aware) void {
        call("pair_search_setI8Aware", .{v});
    }
};

pub const quantize = struct {
    pub const OutScales = types.quantize.OutScales;
    pub const Regularized = types.quantize.Regularized;
    pub const Quantized = types.quantize.Quantized;
    pub const signs = types.quantize.signs;

    pub fn hadamardRows(comptime T: type, m: []T, rows: usize, cols: usize) void {
        comptime std.debug.assert(T == f32);
        call("quantize_hadamardRowsF32", .{ m, rows, cols });
    }

    pub fn hadamardCols(comptime T: type, m: []T, rows: usize, cols: usize) void {
        comptime std.debug.assert(T == f32);
        call("quantize_hadamardColsF32", .{ m, rows, cols });
    }
};

pub const metal_search = struct {
    pub const Pool = pool_mod.Pool;
    pub const Error = types.metal_search.Error;
    pub const TensorJob = types.metal_search.TensorJob;
    pub const Prepared = types.metal_search.Prepared;
    pub const Side = types.metal_search.Side;
    pub const Batch = types.metal_search.BatchHandle;

    pub fn prepareBatch(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        jobs: []const TensorJob,
        in: usize,
        out: usize,
        mode: quantize.OutScales,
        precision: gpu_factor.Precision,
    ) Error!Prepared {
        return call("metal_search_prepareBatch", .{ allocator, pool, jobs, in, out, mode, precision });
    }

    pub fn finishBatch(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        prepared: *Prepared,
        rate: format.Rate,
        dec: format.Decode,
        pin_pass: u32,
        stages: ?*stages_mod.Stages,
        results: []quantize.Quantized,
        side: ?Side,
    ) anyerror!void {
        if (comptime !remote) {
            return @import("metal_search.zig").finishBatch(allocator, pool, prepared, rate, dec, pin_pass, stages, results, side);
        }
        var adapter = SideAdapter{ .side = undefined };
        const cabi_side: ?types.metal_search.CabiSide = if (side) |s| blk: {
            adapter.side = s;
            break :blk .{ .ctx = &adapter, .step = SideAdapter.stepCabi };
        } else null;
        return call("metal_search_finishBatch", .{ allocator, pool, prepared, rate, dec, pin_pass, stages, results, cabi_side });
    }

    pub fn startBatch(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        prepared: *Prepared,
        rate: format.Rate,
        dec: format.Decode,
        pin_pass: u32,
        stages: ?*stages_mod.Stages,
        results: []quantize.Quantized,
        previous: ?*Batch,
    ) Error!*Batch {
        return call("metal_search_startBatch", .{ allocator, pool, prepared, rate, dec, pin_pass, stages, results, previous });
    }

    pub fn runBatch(batch: *Batch, side: ?Side, next: ?*pool_mod.Event) anyerror!void {
        if (comptime !remote) {
            const impl: *@import("metal_search.zig").Batch = @ptrCast(@alignCast(batch));
            return impl.run(side, next);
        }
        var adapter = SideAdapter{ .side = undefined };
        const cabi_side: ?types.metal_search.CabiSide = if (side) |s| blk: {
            adapter.side = s;
            break :blk .{ .ctx = &adapter, .step = SideAdapter.stepCabi };
        } else null;
        return call("metal_search_batchRun", .{ batch, cabi_side, next });
    }

    pub fn deinitBatch(batch: *Batch) void {
        call("metal_search_batchDeinit", .{batch});
    }

    pub fn envEnabled(name: [*:0]const u8) bool {
        return call("metal_search_envEnabled", .{name});
    }

    pub fn defaultOn(raw: ?[*:0]const u8) bool {
        return call("metal_search_defaultOn", .{raw});
    }

    pub fn activePairBeam(n: u32) u32 {
        return call("metal_search_activePairBeam", .{n});
    }

    pub fn pairUseFastScale(pin_pass: u32) bool {
        return call("metal_search_pairUseFastScale", .{pin_pass});
    }

    pub fn pairUseSphere(n: u32) bool {
        return call("metal_search_pairUseSphere", .{n});
    }

    pub fn getPairFp16Override() ?bool {
        return call("metal_search_getPairFp16Override", .{});
    }

    pub fn setPairFp16Override(v: ?bool) void {
        call("metal_search_setPairFp16Override", .{v});
    }

    pub fn getPairWavaOverride() ?u32 {
        return call("metal_search_getPairWavaOverride", .{});
    }

    pub fn setPairWavaOverride(v: ?u32) void {
        call("metal_search_setPairWavaOverride", .{v});
    }

    pub fn getPairScaleFastOverride() ?bool {
        return call("metal_search_getPairScaleFastOverride", .{});
    }

    pub fn setPairScaleFastOverride(v: ?bool) void {
        call("metal_search_setPairScaleFastOverride", .{v});
    }

    pub fn getPairSphereOverride() ?bool {
        return call("metal_search_getPairSphereOverride", .{});
    }

    pub fn setPairSphereOverride(v: ?bool) void {
        call("metal_search_setPairSphereOverride", .{v});
    }
};

pub const metal_ops = struct {
    pub const metal = types.metal;
    pub const Error = types.metal_ops.Error;
    pub const DType = types.metal_ops.DType;
    pub const MatrixView = types.metal_ops.MatrixView;
    pub const OwnedMatrix = types.metal_ops.OwnedMatrix;
    pub const MappedMatrix = types.metal_ops.MappedMatrix;
    pub const PrefetchedMatrix = types.metal_ops.PrefetchedMatrix;
    pub const Pipelines = types.metal_ops.Pipelines;
    pub const ExpertSyrkMeta = types.metal_ops.ExpertSyrkMeta;
    pub const ExpertGemmMeta = types.metal_ops.ExpertGemmMeta;
    pub const Trans = types.metal_ops.Trans;
    pub const barrierIfM3 = types.metal_ops.barrierIfM3;

    pub fn pipelines(ctx: *metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!Pipelines {
        return call("metal_ops_pipelines", .{ctx});
    }

    pub fn downPipelines(ctx: *metal_ctx.Ctx, prefer_nax: bool) (metal.Error || error{OutOfMemory})!Pipelines {
        return call("metal_ops_downPipelines", .{ ctx, prefer_nax });
    }

    pub fn uploadF32(ctx: *metal_ctx.Ctx, data: []const f32, rows: usize, cols: usize) Error!OwnedMatrix {
        return call("metal_ops_uploadF32", .{ ctx, data, rows, cols });
    }

    pub fn uploadBf16(ctx: *metal_ctx.Ctx, data: []const u16, rows: usize, cols: usize) Error!OwnedMatrix {
        return call("metal_ops_uploadBf16", .{ ctx, data, rows, cols });
    }

    pub fn mapFile(a: std.mem.Allocator, ctx: *metal_ctx.Ctx, path: []const u8, rows: usize, cols: usize, dtype: DType) Error!MappedMatrix {
        return call("metal_ops_mapFile", .{ a, ctx, path, rows, cols, dtype });
    }

    pub fn prefetchedRead(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: DType) Error!PrefetchedMatrix {
        return call("metal_ops_prefetchedRead", .{ a, path, rows, cols, dtype });
    }

    pub fn prefetchedIntoMapped(self: *PrefetchedMatrix, ctx: *metal_ctx.Ctx) Error!MappedMatrix {
        return call("metal_ops_prefetchedIntoMapped", .{ self, ctx });
    }

    pub fn encodeGatherF32(pass: metal.Pass, pipes: Pipelines, src: MatrixView, idx_buf: metal.Buffer, idx_offset: usize, dst_buf: metal.Buffer, dst_offset: usize, m: usize) void {
        call("metal_ops_encodeGatherF32", .{ pass, pipes, src, idx_buf, idx_offset, dst_buf, dst_offset, m });
    }

    pub fn encodeGatherBf16(pass: metal.Pass, pipes: Pipelines, src: MatrixView, idx_buf: metal.Buffer, idx_offset: usize, dst_buf: metal.Buffer, dst_offset: usize, m: usize) void {
        call("metal_ops_encodeGatherBf16", .{ pass, pipes, src, idx_buf, idx_offset, dst_buf, dst_offset, m });
    }

    pub fn encodeSwiglu(pass: metal.Pass, pipes: Pipelines, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, out_buf: metal.Buffer, out_offset: usize, rows: usize, cols: usize, limit: f32, post_silu_clamp: bool) void {
        call("metal_ops_encodeSwiglu", .{ pass, pipes, g_buf, g_offset, u_buf, u_offset, out_buf, out_offset, rows, cols, limit, post_silu_clamp });
    }

    pub fn encodeSyrkAta(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, a_dtype: DType, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, scale: f32, beta: f32) void {
        call("metal_ops_encodeSyrkAta", .{ pass, pipes, a_buf, a_offset, a_dtype, c_buf, c_offset, m, n, scale, beta });
    }

    pub fn encodeSyrkGroupedAta(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, a_dtype: DType, c_buf: metal.Buffer, c_offset: usize, m: usize, groups: usize, n: usize, scale: f32, beta: f32) void {
        call("metal_ops_encodeSyrkGroupedAta", .{ pass, pipes, a_buf, a_offset, a_dtype, c_buf, c_offset, m, groups, n, scale, beta });
    }

    pub fn encodeSyrkIndexedBatched(pass: metal.Pass, pipes: Pipelines, src: MatrixView, idx_buf: metal.Buffer, idx_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, c_buf: metal.Buffer, c_offset: usize, nv: usize) void {
        call("metal_ops_encodeSyrkIndexedBatched", .{ pass, pipes, src, idx_buf, idx_offset, meta_buf, meta_offset, c_buf, c_offset, nv });
    }

    pub fn encodeSyrkBatchedAta(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, c_buf: metal.Buffer, c_offset: usize, n: usize, nv: usize) void {
        call("metal_ops_encodeSyrkBatchedAta", .{ pass, pipes, a_buf, a_offset, meta_buf, meta_offset, c_buf, c_offset, n, nv });
    }

    pub fn encodeGemmF32(pass: metal.Pass, pipes: Pipelines, trans: Trans, a_buf: metal.Buffer, a_offset: usize, b_buf: metal.Buffer, b_offset: usize, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, k: usize, alpha: f32, beta: f32) void {
        call("metal_ops_encodeGemmF32", .{ pass, pipes, trans, a_buf, a_offset, b_buf, b_offset, c_buf, c_offset, m, n, k, alpha, beta });
    }

    pub fn encodeGemmBf16ToF32(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, b_buf: metal.Buffer, b_offset: usize, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, k: usize) void {
        call("metal_ops_encodeGemmBf16ToF32", .{ pass, pipes, a_buf, a_offset, b_buf, b_offset, c_buf, c_offset, m, n, k });
    }

    pub fn encodeGemmF32BatchedGu(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, w_buf: metal.Buffer, w_offset: usize, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, max_m: usize, n: usize, k: usize, nv: usize) void {
        call("metal_ops_encodeGemmF32BatchedGu", .{ pass, pipes, a_buf, a_offset, w_buf, w_offset, g_buf, g_offset, u_buf, u_offset, meta_buf, meta_offset, max_m, n, k, nv });
    }

    pub fn encodeGemmBf16ToF32BatchedGu(pass: metal.Pass, pipes: Pipelines, a_buf: metal.Buffer, a_offset: usize, w_buf: metal.Buffer, w_offset: usize, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, max_m: usize, n: usize, k: usize, nv: usize) void {
        call("metal_ops_encodeGemmBf16ToF32BatchedGu", .{ pass, pipes, a_buf, a_offset, w_buf, w_offset, g_buf, g_offset, u_buf, u_offset, meta_buf, meta_offset, max_m, n, k, nv });
    }

    pub fn relErr(ctx: *metal_ctx.Ctx, deq: []const f32, w: []const f32, out: usize, in: usize, h_buf: metal.Buffer, h_offset: usize) Error!f64 {
        return call("metal_ops_relErr", .{ ctx, deq, w, out, in, h_buf, h_offset });
    }
};

pub const stq_tensor = struct {
    pub const Mode = types.stq_tensor.Mode;
    pub const OutDtype = types.stq_tensor.OutDtype;
    pub const Rule = types.stq_tensor.Rule;
    pub const ResolvedSpec = types.stq_tensor.ResolvedSpec;
    pub const Options = types.stq_tensor.Options;
    pub const Summary = types.stq_tensor.Summary;
    pub const Error = types.stq_tensor.Error;
    pub const ReportFn = types.stq_tensor.ReportFn;

    pub fn parseRuleSpec(spec: []const u8) Error!Rule {
        return call("stq_tensor_parseRuleSpec", .{spec});
    }

    pub fn resolveRuleSpec(rule: Rule, base_rate: format.Rate, base_dec: format.Decode) Error!ResolvedSpec {
        return call("stq_tensor_resolveRuleSpec", .{ rule, base_rate, base_dec });
    }

    pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, report: ?ReportFn, report_ctx: ?*anyopaque) anyerror!Summary {
        var adapter = sink_mod.Adapter{};
        const sink: ?sink_mod.Sink = if (report) |r| .{ .ctx = report_ctx, .write = r } else null;
        return call("stq_tensor_run", .{ allocator, io, opts, adapter.bind(sink) });
    }
};

pub const vision_affine = struct {
    pub const vision_file = types.vision_affine.vision_file;
    pub const Options = types.vision_affine.Options;
    pub const Summary = types.vision_affine.Summary;

    pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options) anyerror!Summary {
        return call("vision_affine_run", .{ a, io, opts });
    }
};

pub const affine = struct {
    pub const AffineTriple = types.affine.AffineTriple;
    pub const Error = types.affine.Error;
    pub const Quantized = types.affine.Quantized;
    pub const bf16ToF32 = types.affine.bf16ToF32;
    pub const bf16FromF32 = types.affine.bf16FromF32;

    pub fn quantizeAffineBf16(allocator: std.mem.Allocator, raw_bf16: []const u16, rows: usize, cols: usize, bits: u32, group_size: u32) Error!AffineTriple {
        return call("affine_quantizeAffineBf16", .{ allocator, raw_bf16, rows, cols, bits, group_size });
    }

    pub fn quantizeF32(allocator: std.mem.Allocator, raw_f32: []const f32, rows: usize, cols: usize, bits: u32, group_size: u32, pool: ?*pool_mod.Pool) Error!Quantized {
        return call("affine_quantizeF32", .{ allocator, raw_f32, rows, cols, bits, group_size, pool });
    }

    pub fn dequantizeToF32(weight: []const u32, scales: []const u16, biases: []const u16, rows: usize, cols: usize, bits: u32, group_size: u32, dst: []f32) Error!void {
        return call("affine_dequantizeToF32", .{ weight, scales, biases, rows, cols, bits, group_size, dst });
    }
};

pub const gptq = struct {
    pub const Error = types.gptq.Error;
    pub const BlasSingleThreadScope = types.gptq.BlasSingleThreadScope;
    pub const cblas_sgemm = types.gptq.cblas_sgemm;
    pub const Grid = types.gptq.Grid;
    pub const Factor = types.gptq.Factor;
    pub const Rounded = types.gptq.Rounded;
    pub const bitsRounded = types.gptq.bitsRounded;

    pub fn factorInit(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, h: []const f32, n: usize) Error!Factor {
        return call("gptq_factorInit", .{ allocator, pool, h, n });
    }

    pub fn quantizeRows(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, w: []const f32, out: usize, in: usize, f: *const Factor, grid: Grid) Error!Rounded {
        return call("gptq_quantizeRows", .{ allocator, pool, w, out, in, f, grid });
    }

    pub fn roundedPacked32(self: *const Rounded, allocator: std.mem.Allocator, bits: u8) Error![]u32 {
        return call("gptq_roundedPacked32", .{ self, allocator, bits });
    }
};

pub const target = struct {
    pub const alpha = types.target.alpha;
    pub const damp = types.target.damp;
    pub const thin_rows = types.target.thin_rows;
    pub const Error = types.target.Error;
    pub const Factor = types.target.Factor;
    pub const alphaForRows = types.target.alphaForRows;

    pub fn factorInit(allocator: std.mem.Allocator, h: []const f32, n: usize) Error!Factor {
        return call("target_factorInit", .{ allocator, h, n });
    }

    pub fn factorApply(self: *const Factor, allocator: std.mem.Allocator, w: []f32, cw: []const f32, k: usize, c0: usize, c1: usize, a: f64) Error!void {
        return call("target_factorApply", .{ self, allocator, w, cw, k, c0, c1, a });
    }
};
