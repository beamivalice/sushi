//! Exact C-ABI function signatures for `bento_codecs.o` (`sushi_bento_codecs_*`).
//!
//! Imported by both `codecs/call.zig` (caller side, using `unit_call.callTyped`) and
//! `codecs/exports.zig` (callee side, verified via `unit_call.verifySigs`). Every signature
//! uses an explicit return type (never inferred `!T`).
const std = @import("std");
const format = @import("sushi_trellis").format;
const metal_ctx = @import("../core/metal_ctx.zig");
const pool_mod = @import("../core/pool.zig");
const sink_mod = @import("../core/sink.zig");
const stages_mod = @import("../core/stages.zig");
const types = @import("types.zig");

const metal = types.metal;
const ms = types.metal_search;
const mo = types.metal_ops;
const stq = types.stq_tensor;
const vis = types.vision_affine;
const aff = types.affine;
const gptq = types.gptq;
const tgt = types.target;
const qnt = types.quantize;
const gf = types.gpu_factor;
const ps = types.pair_search;

pub const Sigs = struct {
    // Metal Search
    pub const metal_search_prepareBatch = fn (std.mem.Allocator, ?*pool_mod.Pool, []const ms.TensorJob, usize, usize, qnt.OutScales, gf.Precision) ms.Error!ms.Prepared;
    pub const metal_search_finishBatch = fn (std.mem.Allocator, ?*pool_mod.Pool, *ms.Prepared, format.Rate, format.Decode, u32, ?*stages_mod.Stages, []qnt.Quantized, ?ms.CabiSide) anyerror!void;
    pub const metal_search_startBatch = fn (std.mem.Allocator, ?*pool_mod.Pool, *ms.Prepared, format.Rate, format.Decode, u32, ?*stages_mod.Stages, []qnt.Quantized, ?*ms.BatchHandle) ms.Error!*ms.BatchHandle;
    pub const metal_search_batchRun = fn (*ms.BatchHandle, ?ms.CabiSide, ?*pool_mod.Event) anyerror!void;
    pub const metal_search_batchDeinit = fn (*ms.BatchHandle) void;
    pub const metal_search_envEnabled = fn ([*:0]const u8) bool;
    pub const metal_search_defaultOn = fn (?[*:0]const u8) bool;
    pub const metal_search_activePairBeam = fn (u32) u32;
    pub const metal_search_pairUseFastScale = fn (u32) bool;
    pub const metal_search_pairUseSphere = fn (u32) bool;
    pub const metal_search_getPairFp16Override = fn () ?bool;
    pub const metal_search_setPairFp16Override = fn (?bool) void;
    pub const metal_search_getPairWavaOverride = fn () ?u32;
    pub const metal_search_setPairWavaOverride = fn (?u32) void;
    pub const metal_search_getPairScaleFastOverride = fn () ?bool;
    pub const metal_search_setPairScaleFastOverride = fn (?bool) void;
    pub const metal_search_getPairSphereOverride = fn () ?bool;
    pub const metal_search_setPairSphereOverride = fn (?bool) void;

    // Pair Search
    pub const pair_search_getI8Aware = fn () ps.Pair1I8Aware;
    pub const pair_search_setI8Aware = fn (ps.Pair1I8Aware) void;

    // Metal Ops
    pub const metal_ops_pipelines = fn (*metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!mo.Pipelines;
    pub const metal_ops_downPipelines = fn (*metal_ctx.Ctx, bool) (metal.Error || error{OutOfMemory})!mo.Pipelines;
    pub const metal_ops_uploadF32 = fn (*metal_ctx.Ctx, []const f32, usize, usize) mo.Error!mo.OwnedMatrix;
    pub const metal_ops_uploadBf16 = fn (*metal_ctx.Ctx, []const u16, usize, usize) mo.Error!mo.OwnedMatrix;
    pub const metal_ops_mapFile = fn (std.mem.Allocator, *metal_ctx.Ctx, []const u8, usize, usize, mo.DType) mo.Error!mo.MappedMatrix;
    pub const metal_ops_prefetchedRead = fn (std.mem.Allocator, []const u8, usize, usize, mo.DType) mo.Error!mo.PrefetchedMatrix;
    pub const metal_ops_prefetchedIntoMapped = fn (*mo.PrefetchedMatrix, *metal_ctx.Ctx) mo.Error!mo.MappedMatrix;
    pub const metal_ops_encodeGatherF32 = fn (metal.Pass, mo.Pipelines, mo.MatrixView, metal.Buffer, usize, metal.Buffer, usize, usize) void;
    pub const metal_ops_encodeGatherBf16 = fn (metal.Pass, mo.Pipelines, mo.MatrixView, metal.Buffer, usize, metal.Buffer, usize, usize) void;
    pub const metal_ops_encodeSwiglu = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize, f32, bool) void;
    pub const metal_ops_encodeSyrkAta = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, mo.DType, metal.Buffer, usize, usize, usize, f32, f32) void;
    pub const metal_ops_encodeSyrkGroupedAta = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, mo.DType, metal.Buffer, usize, usize, usize, usize, f32, f32) void;
    pub const metal_ops_encodeSyrkIndexedBatched = fn (metal.Pass, mo.Pipelines, mo.MatrixView, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize) void;
    pub const metal_ops_encodeSyrkBatchedAta = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize) void;
    pub const metal_ops_encodeGemmF32 = fn (metal.Pass, mo.Pipelines, mo.Trans, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize, usize, f32, f32) void;
    pub const metal_ops_encodeGemmBf16ToF32 = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize, usize) void;
    pub const metal_ops_encodeGemmF32BatchedGu = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize, usize, usize) void;
    pub const metal_ops_encodeGemmBf16ToF32BatchedGu = fn (metal.Pass, mo.Pipelines, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, metal.Buffer, usize, usize, usize, usize, usize) void;
    pub const metal_ops_relErr = fn (*metal_ctx.Ctx, []const f32, []const f32, usize, usize, metal.Buffer, usize) mo.Error!f64;

    // STQ Tensor
    pub const stq_tensor_parseRuleSpec = fn ([]const u8) stq.Error!stq.Rule;
    pub const stq_tensor_resolveRuleSpec = fn (stq.Rule, format.Rate, format.Decode) stq.Error!stq.ResolvedSpec;
    pub const stq_tensor_run = fn (std.mem.Allocator, std.Io, stq.Options, ?sink_mod.CabiSink) anyerror!stq.Summary;

    // Vision Affine
    pub const vision_affine_run = fn (std.mem.Allocator, std.Io, vis.Options) anyerror!vis.Summary;

    // Affine
    pub const affine_quantizeAffineBf16 = fn (std.mem.Allocator, []const u16, usize, usize, u32, u32) aff.Error!aff.AffineTriple;
    pub const affine_quantizeF32 = fn (std.mem.Allocator, []const f32, usize, usize, u32, u32, ?*pool_mod.Pool) aff.Error!aff.Quantized;
    pub const affine_dequantizeToF32 = fn ([]const u32, []const u16, []const u16, usize, usize, u32, u32, []f32) aff.Error!void;

    // GPTQ
    pub const gptq_factorInit = fn (std.mem.Allocator, ?*pool_mod.Pool, []const f32, usize) gptq.Error!gptq.Factor;
    pub const gptq_quantizeRows = fn (std.mem.Allocator, ?*pool_mod.Pool, []const f32, usize, usize, *const gptq.Factor, gptq.Grid) gptq.Error!gptq.Rounded;
    pub const gptq_roundedPacked32 = fn (*const gptq.Rounded, std.mem.Allocator, u8) gptq.Error![]u32;

    // Target Compensation
    pub const target_factorInit = fn (std.mem.Allocator, []const f32, usize) tgt.Error!tgt.Factor;
    pub const target_factorApply = fn (*const tgt.Factor, std.mem.Allocator, []f32, []const f32, usize, usize, usize, f64) tgt.Error!void;

    // Quantize Hadamard helpers
    pub const quantize_hadamardRowsF32 = fn ([]f32, usize, usize) void;
    pub const quantize_hadamardColsF32 = fn ([]f32, usize, usize) void;
};
