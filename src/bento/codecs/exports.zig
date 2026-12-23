//! Callee-side C-ABI exports (`sushi_bento_codecs_*`) compiled exclusively inside `bento_codecs.o`
//! (`src/bento/codecs_unit.zig`) under `-Dunits=true` (and called directly in `-Dunits=false`/tests).
//!
//! Every entry is comptime-checked against `codecs/sigs.zig` via `unit_call.verifySigs`.
const std = @import("std");
const host = @import("tensor_host");
const format = @import("sushi_trellis").format;
const metal_ctx = @import("../core/metal_ctx.zig");
const pool_mod = @import("../core/pool.zig");
const sink_mod = @import("../core/sink.zig");
const stages_mod = @import("../core/stages.zig");
const types = @import("types.zig");
const sigs = @import("sigs.zig");

const metal_search = @import("metal_search.zig");
const metal_ops = @import("metal_ops.zig");
const stq_tensor = @import("stq_tensor.zig");
const vision_affine = @import("vision_affine.zig");
const pair_search = @import("pair_search.zig");
const affine = @import("affine.zig");
const gptq = @import("gptq.zig");
const target = @import("target.zig");
const quantize = @import("quantize.zig");

const metal = types.metal;
const ms = types.metal_search;
const mo = types.metal_ops;
const stq = types.stq_tensor;
const vis = types.vision_affine;
const aff = types.affine;
const gptq_t = types.gptq;
const tgt = types.target;
const qnt = types.quantize;
const gf = types.gpu_factor;
const ps = types.pair_search;

const SideBridge = struct {
    cabi: ms.CabiSide,

    fn step(raw: *anyopaque) anyerror!bool {
        const self: *SideBridge = @ptrCast(@alignCast(raw));
        var more: bool = false;
        var err_ptr: [*]const u8 = "";
        var err_len: usize = 0;
        if (!self.cabi.step(self.cabi.ctx, &more, &err_ptr, &err_len)) {
            return host.unit_call.err_name.toError(err_ptr[0..err_len]);
        }
        return more;
    }
};

pub const fns = struct {
    // ── Metal Search ─────────────────────────────────────────────────────────────────────────────────

    pub fn metal_search_prepareBatch(
        allocator: std.mem.Allocator,
        pool: ?*pool_mod.Pool,
        jobs: []const ms.TensorJob,
        in: usize,
        out: usize,
        mode: qnt.OutScales,
        precision: gf.Precision,
    ) ms.Error!ms.Prepared {
        return metal_search.prepareBatch(allocator, pool, jobs, in, out, mode, precision);
    }

    pub fn metal_search_finishBatch(
        allocator: std.mem.Allocator,
        pool: ?*pool_mod.Pool,
        prepared: *ms.Prepared,
        rate: format.Rate,
        dec: format.Decode,
        pin_pass: u32,
        stages: ?*stages_mod.Stages,
        results: []qnt.Quantized,
        cabi_side: ?ms.CabiSide,
    ) anyerror!void {
        var bridge = SideBridge{ .cabi = undefined };
        const side: ?ms.Side = if (cabi_side) |cs| blk: {
            bridge.cabi = cs;
            break :blk .{ .ctx = &bridge, .step = SideBridge.step };
        } else null;
        return metal_search.finishBatch(allocator, pool, prepared, rate, dec, pin_pass, stages, results, side);
    }

    pub fn metal_search_startBatch(
        allocator: std.mem.Allocator,
        pool: ?*pool_mod.Pool,
        prepared: *ms.Prepared,
        rate: format.Rate,
        dec: format.Decode,
        pin_pass: u32,
        stages: ?*stages_mod.Stages,
        results: []qnt.Quantized,
        previous: ?*ms.BatchHandle,
    ) ms.Error!*ms.BatchHandle {
        const prev_batch: ?*metal_search.Batch = if (previous) |p| @ptrCast(@alignCast(p)) else null;
        const batch = try metal_search.startBatch(allocator, pool, prepared, rate, dec, pin_pass, stages, results, prev_batch);
        return @ptrCast(batch);
    }

    pub fn metal_search_batchRun(
        handle: *ms.BatchHandle,
        cabi_side: ?ms.CabiSide,
        next: ?*pool_mod.Event,
    ) anyerror!void {
        const batch: *metal_search.Batch = @ptrCast(@alignCast(handle));
        var bridge = SideBridge{ .cabi = undefined };
        const side: ?ms.Side = if (cabi_side) |cs| blk: {
            bridge.cabi = cs;
            break :blk .{ .ctx = &bridge, .step = SideBridge.step };
        } else null;
        return batch.run(side, next);
    }

    pub fn metal_search_batchDeinit(handle: *ms.BatchHandle) void {
        const batch: *metal_search.Batch = @ptrCast(@alignCast(handle));
        batch.deinit();
    }

    pub fn metal_search_envEnabled(name: [*:0]const u8) bool {
        return metal_search.envEnabled(name);
    }

    pub fn metal_search_defaultOn(raw: ?[*:0]const u8) bool {
        return metal_search.defaultOn(raw);
    }

    pub fn metal_search_activePairBeam(n: u32) u32 {
        return metal_search.activePairBeam(n);
    }

    pub fn metal_search_pairUseFastScale(pin_pass: u32) bool {
        return metal_search.pairUseFastScale(pin_pass);
    }

    pub fn metal_search_pairUseSphere(n: u32) bool {
        return metal_search.pairUseSphere(n);
    }

    pub fn metal_search_getPairFp16Override() ?bool {
        return metal_search.pair_fp16_override;
    }

    pub fn metal_search_setPairFp16Override(v: ?bool) void {
        metal_search.pair_fp16_override = v;
    }

    pub fn metal_search_getPairWavaOverride() ?u32 {
        return metal_search.pair_wava_override;
    }

    pub fn metal_search_setPairWavaOverride(v: ?u32) void {
        metal_search.pair_wava_override = v;
    }

    pub fn metal_search_getPairScaleFastOverride() ?bool {
        return metal_search.pair_scale_fast_override;
    }

    pub fn metal_search_setPairScaleFastOverride(v: ?bool) void {
        metal_search.pair_scale_fast_override = v;
    }

    pub fn metal_search_getPairSphereOverride() ?bool {
        return metal_search.pair_sphere_override;
    }

    pub fn metal_search_setPairSphereOverride(v: ?bool) void {
        metal_search.pair_sphere_override = v;
    }

    // ── Pair Search ──────────────────────────────────────────────────────────────────────────────────

    pub fn pair_search_getI8Aware() ps.Pair1I8Aware {
        return pair_search.i8_aware;
    }

    pub fn pair_search_setI8Aware(v: ps.Pair1I8Aware) void {
        pair_search.i8_aware = v;
    }

    // ── Metal Ops ────────────────────────────────────────────────────────────────────────────────────

    pub fn metal_ops_pipelines(ctx: *metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!mo.Pipelines {
        return metal_ops.pipelines(ctx);
    }

    pub fn metal_ops_downPipelines(ctx: *metal_ctx.Ctx, prefer_nax: bool) (metal.Error || error{OutOfMemory})!mo.Pipelines {
        return metal_ops.downPipelines(ctx, prefer_nax);
    }

    pub fn metal_ops_uploadF32(ctx: *metal_ctx.Ctx, data: []const f32, rows: usize, cols: usize) mo.Error!mo.OwnedMatrix {
        return metal_ops.uploadF32(ctx, data, rows, cols);
    }

    pub fn metal_ops_uploadBf16(ctx: *metal_ctx.Ctx, data: []const u16, rows: usize, cols: usize) mo.Error!mo.OwnedMatrix {
        return metal_ops.uploadBf16(ctx, data, rows, cols);
    }

    pub fn metal_ops_mapFile(a: std.mem.Allocator, ctx: *metal_ctx.Ctx, path: []const u8, rows: usize, cols: usize, dtype: mo.DType) mo.Error!mo.MappedMatrix {
        return metal_ops.mapFile(a, ctx, path, rows, cols, dtype);
    }

    pub fn metal_ops_prefetchedRead(a: std.mem.Allocator, path: []const u8, rows: usize, cols: usize, dtype: mo.DType) mo.Error!mo.PrefetchedMatrix {
        return metal_ops.prefetchedRead(a, path, rows, cols, dtype);
    }

    pub fn metal_ops_prefetchedIntoMapped(self: *mo.PrefetchedMatrix, ctx: *metal_ctx.Ctx) mo.Error!mo.MappedMatrix {
        return metal_ops.prefetchedIntoMapped(self, ctx);
    }

    pub fn metal_ops_encodeGatherF32(pass: metal.Pass, pipes: mo.Pipelines, src: mo.MatrixView, idx_buf: metal.Buffer, idx_offset: usize, dst_buf: metal.Buffer, dst_offset: usize, m: usize) void {
        metal_ops.encodeGatherF32(pass, pipes, src, idx_buf, idx_offset, dst_buf, dst_offset, m);
    }

    pub fn metal_ops_encodeGatherBf16(pass: metal.Pass, pipes: mo.Pipelines, src: mo.MatrixView, idx_buf: metal.Buffer, idx_offset: usize, dst_buf: metal.Buffer, dst_offset: usize, m: usize) void {
        metal_ops.encodeGatherBf16(pass, pipes, src, idx_buf, idx_offset, dst_buf, dst_offset, m);
    }

    pub fn metal_ops_encodeSwiglu(pass: metal.Pass, pipes: mo.Pipelines, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, out_buf: metal.Buffer, out_offset: usize, rows: usize, cols: usize, limit: f32, post_silu_clamp: bool) void {
        metal_ops.encodeSwiglu(pass, pipes, g_buf, g_offset, u_buf, u_offset, out_buf, out_offset, rows, cols, limit, post_silu_clamp);
    }

    pub fn metal_ops_encodeSyrkAta(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, a_dtype: mo.DType, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, scale: f32, beta: f32) void {
        metal_ops.encodeSyrkAta(pass, pipes, a_buf, a_offset, a_dtype, c_buf, c_offset, m, n, scale, beta);
    }

    pub fn metal_ops_encodeSyrkGroupedAta(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, a_dtype: mo.DType, c_buf: metal.Buffer, c_offset: usize, m: usize, groups: usize, n: usize, scale: f32, beta: f32) void {
        metal_ops.encodeSyrkGroupedAta(pass, pipes, a_buf, a_offset, a_dtype, c_buf, c_offset, m, groups, n, scale, beta);
    }

    pub fn metal_ops_encodeSyrkIndexedBatched(pass: metal.Pass, pipes: mo.Pipelines, src: mo.MatrixView, idx_buf: metal.Buffer, idx_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, c_buf: metal.Buffer, c_offset: usize, nv: usize) void {
        metal_ops.encodeSyrkIndexedBatched(pass, pipes, src, idx_buf, idx_offset, meta_buf, meta_offset, c_buf, c_offset, nv);
    }

    pub fn metal_ops_encodeSyrkBatchedAta(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, c_buf: metal.Buffer, c_offset: usize, n: usize, nv: usize) void {
        metal_ops.encodeSyrkBatchedAta(pass, pipes, a_buf, a_offset, meta_buf, meta_offset, c_buf, c_offset, n, nv);
    }

    pub fn metal_ops_encodeGemmF32(pass: metal.Pass, pipes: mo.Pipelines, trans: mo.Trans, a_buf: metal.Buffer, a_offset: usize, b_buf: metal.Buffer, b_offset: usize, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, k: usize, alpha: f32, beta: f32) void {
        metal_ops.encodeGemmF32(pass, pipes, trans, a_buf, a_offset, b_buf, b_offset, c_buf, c_offset, m, n, k, alpha, beta);
    }

    pub fn metal_ops_encodeGemmBf16ToF32(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, b_buf: metal.Buffer, b_offset: usize, c_buf: metal.Buffer, c_offset: usize, m: usize, n: usize, k: usize) void {
        metal_ops.encodeGemmBf16ToF32(pass, pipes, a_buf, a_offset, b_buf, b_offset, c_buf, c_offset, m, n, k);
    }

    pub fn metal_ops_encodeGemmF32BatchedGu(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, w_buf: metal.Buffer, w_offset: usize, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, max_m: usize, n: usize, k: usize, nv: usize) void {
        metal_ops.encodeGemmF32BatchedGu(pass, pipes, a_buf, a_offset, w_buf, w_offset, g_buf, g_offset, u_buf, u_offset, meta_buf, meta_offset, max_m, n, k, nv);
    }

    pub fn metal_ops_encodeGemmBf16ToF32BatchedGu(pass: metal.Pass, pipes: mo.Pipelines, a_buf: metal.Buffer, a_offset: usize, w_buf: metal.Buffer, w_offset: usize, g_buf: metal.Buffer, g_offset: usize, u_buf: metal.Buffer, u_offset: usize, meta_buf: metal.Buffer, meta_offset: usize, max_m: usize, n: usize, k: usize, nv: usize) void {
        metal_ops.encodeGemmBf16ToF32BatchedGu(pass, pipes, a_buf, a_offset, w_buf, w_offset, g_buf, g_offset, u_buf, u_offset, meta_buf, meta_offset, max_m, n, k, nv);
    }

    pub fn metal_ops_relErr(ctx: *metal_ctx.Ctx, deq: []const f32, w: []const f32, out: usize, in: usize, h_buf: metal.Buffer, h_offset: usize) mo.Error!f64 {
        return metal_ops.relErr(ctx, deq, w, out, in, h_buf, h_offset);
    }

    // ── STQ Tensor ───────────────────────────────────────────────────────────────────────────────────

    pub fn stq_tensor_parseRuleSpec(spec: []const u8) stq.Error!stq.Rule {
        return stq_tensor.parseRuleSpec(spec);
    }

    pub fn stq_tensor_resolveRuleSpec(rule: stq.Rule, base_rate: format.Rate, base_dec: format.Decode) stq.Error!stq.ResolvedSpec {
        return stq_tensor.resolveRuleSpec(rule, base_rate, base_dec);
    }

    pub fn stq_tensor_run(allocator: std.mem.Allocator, io: std.Io, opts: stq.Options, cabi_sink: ?sink_mod.CabiSink) anyerror!stq.Summary {
        var bridge = sink_mod.Bridge{};
        const local_sink = bridge.bind(cabi_sink);
        const report: ?stq.ReportFn = if (local_sink) |s| s.write else null;
        const report_ctx: ?*anyopaque = if (local_sink) |s| s.ctx else null;
        return stq_tensor.run(allocator, host.io_util.local(io), opts, report, report_ctx);
    }

    // ── Vision Affine ────────────────────────────────────────────────────────────────────────────────

    pub fn vision_affine_run(a: std.mem.Allocator, io: std.Io, opts: vis.Options) anyerror!vis.Summary {
        return vision_affine.run(a, host.io_util.local(io), opts);
    }

    // ── Affine ───────────────────────────────────────────────────────────────────────────────────────

    pub fn affine_quantizeAffineBf16(allocator: std.mem.Allocator, raw_bf16: []const u16, rows: usize, cols: usize, bits: u32, group_size: u32) aff.Error!aff.AffineTriple {
        return affine.quantizeAffineBf16(allocator, raw_bf16, rows, cols, bits, group_size);
    }

    pub fn affine_quantizeF32(allocator: std.mem.Allocator, raw_f32: []const f32, rows: usize, cols: usize, bits: u32, group_size: u32, pool: ?*pool_mod.Pool) aff.Error!aff.Quantized {
        return affine.quantizeF32(allocator, raw_f32, rows, cols, bits, group_size, pool);
    }

    pub fn affine_dequantizeToF32(weight: []const u32, scales: []const u16, biases: []const u16, rows: usize, cols: usize, bits: u32, group_size: u32, dst: []f32) aff.Error!void {
        return affine.dequantizeToF32(weight, scales, biases, rows, cols, bits, group_size, dst);
    }

    // ── GPTQ ─────────────────────────────────────────────────────────────────────────────────────────

    pub fn gptq_factorInit(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, h: []const f32, n: usize) gptq_t.Error!gptq_t.Factor {
        return gptq.factorInit(allocator, pool, h, n);
    }

    pub fn gptq_quantizeRows(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, w: []const f32, out: usize, in: usize, f: *const gptq_t.Factor, grid: gptq_t.Grid) gptq_t.Error!gptq_t.Rounded {
        return gptq.quantizeRows(allocator, pool, w, out, in, f, grid);
    }

    pub fn gptq_roundedPacked32(self: *const gptq_t.Rounded, allocator: std.mem.Allocator, bits: u8) gptq_t.Error![]u32 {
        return gptq.roundedPacked32(self, allocator, bits);
    }

    // ── Target Compensation ──────────────────────────────────────────────────────────────────────────

    pub fn target_factorInit(allocator: std.mem.Allocator, h: []const f32, n: usize) tgt.Error!tgt.Factor {
        return target.factorInit(allocator, h, n);
    }

    pub fn target_factorApply(self: *const tgt.Factor, allocator: std.mem.Allocator, w: []f32, cw: []const f32, k: usize, c0: usize, c1: usize, a: f64) tgt.Error!void {
        return target.factorApply(self, allocator, w, cw, k, c0, c1, a);
    }

    // ── Quantize Hadamard ────────────────────────────────────────────────────────────────────────────

    pub fn quantize_hadamardRowsF32(m: []f32, rows: usize, cols: usize) void {
        quantize.hadamardRows(f32, m, rows, cols);
    }

    pub fn quantize_hadamardColsF32(m: []f32, rows: usize, cols: usize) void {
        quantize.hadamardCols(f32, m, rows, cols);
    }
};

pub fn exportAll() void {
    comptime {
        host.unit_call.err_name.assertNoRawErrors(ms.CabiSide);
        host.unit_call.err_name.assertNoRawErrors(sink_mod.CabiSink);
        for (std.meta.declarations(fns)) |decl_name| {
            if (!@hasDecl(sigs.Sigs, decl_name)) {
                @compileError("bento/codecs/exports: fns." ++ decl_name ++ " missing from codecs/sigs.Sigs");
            }
        }
    }
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_bento_codecs_", fns);
}
