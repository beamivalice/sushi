//! Zero-tensor, zero-model, zero-arch process-wide kernel & diagnostic cells owned by
//! `shared_cells.o` (`.shared_cells`).
//!
//! Imports ONLY `std`, `shared_cell.zig`, `sushi_device`, and `tensor/types.zig` (all in
//! `COMMON_LEAVES`), preserving `shared_cells.o` at `MaxSCC = 1` with zero `tensor.zig`,
//! `metal.zig`, `model.zig`, or architecture imports.
const std = @import("std");
const err_name = @import("err_name.zig");
const shared_cell = @import("shared_cell.zig");
const device = @import("sushi_device");
const tensor_types = @import("tensor/types.zig");

// ── forward_diag.zig ──
pub const DecodeProf = struct {
    calls: u64 = 0,
    embed_ns: u64 = 0,
    attn_ns: u64 = 0,
    mlp_ns: u64 = 0,
    lmhead_ns: u64 = 0,
    // MoE internals (summed across all MoE layers per token)
    moe_router_ns: u64 = 0,
    moe_experts_ns: u64 = 0,
    moe_shared_ns: u64 = 0,
};
pub const ForwardDiagState = struct {
    decode_prof: DecodeProf = .{},
    decode_prof_enabled: ?bool = null,
    decode_prof_forced_rows: c_int = 0,
    moe_dump_warmup_depth: u32 = 0,
};
pub const forward_diag_state_cell = shared_cell.SharedOwned(.shared_cells, ForwardDiagState, "forward_diag_state", .{});

// ── moe_gqmv.zig ──
pub const MoeGqmvState = struct {
    mtp_head_row_dispatches: usize = 0,
};
pub const moe_gqmv_state_cell = shared_cell.SharedOwned(.shared_cells, MoeGqmvState, "moe_gqmv_state", .{});

// ── sampler_draw.zig ──
pub const SamplerDrawLadderState = struct {
    ladder: device.ThreadLadder = .{ .rungs = &.{ 1024, 512, 256 } },
    reject_ladder: device.ThreadLadder = .{ .rungs = &.{ 1024, 512, 256 } },
    grant_for_test: usize = std.math.maxInt(usize),
};
pub const sampler_draw_ladder_cell = shared_cell.SharedOwned(.shared_cells, SamplerDrawLadderState, "sampler_draw_ladder", .{});

// ── affine_int8_nax.zig ──
pub const AffineInt8NaxState = struct {
    override: ?bool = null,
    engaged: u64 = 0,
    gather_engaged: u64 = 0,
    quant_calls: u64 = 0,
    fused_swiglu_quant_calls: u64 = 0,
    fused_rmsnorm_quant_calls: u64 = 0,
};
pub const affine_int8_nax_state_cell = shared_cell.SharedOwned(.shared_cells, AffineInt8NaxState, "affine_int8_nax_state", .{});

// ── fp8_int8_nax.zig ──
pub const Fp8Int8NaxState = struct {
    block_min_m: usize = 129,
    block_max_m: usize = std.math.maxInt(usize),
    mxfp8_min_m: usize = 64,
    mxfp8_max_m: usize = std.math.maxInt(usize),
    mxfp8_wide_n_threshold: usize = 8192,
    mxfp8_wide_n_max_m: usize = std.math.maxInt(usize),
    mxfp8_batched_min_m: usize = 512,
    mxfp8_min_k: usize = 1024,
    block_gather_min_avg_rows: usize = 8,
    mxfp8_gather_min_avg_rows: usize = 1,
    mxfp8_gather_max_avg_rows: usize = 0,
    gather_min_total_rows: usize = 64,
    block_override: ?bool = null,
    mxfp8_override: ?bool = null,
    block_engaged: u64 = 0,
    block_gather_engaged: u64 = 0,
    mxfp8_engaged: u64 = 0,
    mxfp8_gather_engaged: u64 = 0,
    quant_calls: u64 = 0,
    fused_swiglu_quant_calls: u64 = 0,
    fused_rmsnorm_quant_calls: u64 = 0,
};
pub const fp8_int8_nax_state_cell = shared_cell.SharedOwned(.shared_cells, Fp8Int8NaxState, "fp8_int8_nax_state", .{});

// ── fp8_block.zig ──
pub const Fp8BlockState = struct {
    tile_nax: bool = false,
    reference_route: bool = false,
};
pub const fp8_block_state_cell = shared_cell.SharedOwned(.shared_cells, Fp8BlockState, "fp8_block_state", .{});

// ── attn_kernels.zig ──
pub const AttnKernelsState = struct {
    fused256_override: ?bool = null,
    sliding_prefill_fused_override: ?bool = null,
};
pub const attn_kernels_state_cell = shared_cell.SharedOwned(.shared_cells, AttnKernelsState, "attn_kernels_state", .{});

// ── hc_kernels.zig ──
pub const hc_tg_widest: usize = 1024;
pub const HcMixTile = struct { rows: usize, cols: usize };
pub const HcKernelsState = struct {
    hc_tg: usize = hc_tg_widest,
    hc_mix_tile: HcMixTile = .{ .rows = 2, .cols = 12 },
};
pub const hc_kernels_state_cell = shared_cell.SharedOwned(.shared_cells, HcKernelsState, "hc_kernels_state", .{});

// ── sparse_select.zig ──
pub const SparseSelectState = struct {
    topk_tg: usize = 1024,
};
pub const sparse_select_state_cell = shared_cell.SharedOwned(.shared_cells, SparseSelectState, "sparse_select_state", .{});

// ── imatrix.zig ──
pub const ImatrixState = struct {
    rows_request: ?usize = null,
};
pub const imatrix_state_cell = shared_cell.SharedOwned(.shared_cells, ImatrixState, "imatrix_state", .{});

// ── trunk.zig ──
pub const LinearTap = struct {
    ctx: *anyopaque,
    record: *const fn (ctx: *anyopaque, w: tensor_types.Array, x: tensor_types.Array) callconv(.c) void,
};

comptime {
    err_name.assertNoRawErrors(LinearTap);
}
pub const TrunkState = struct {
    linear_tap: ?LinearTap = null,
    mtp_head_kv_quant_flag: bool = false,
};
pub const trunk_state_cell = shared_cell.SharedOwned(.shared_cells, TrunkState, "trunk_state", .{});

// ── verify_moe.zig ──
pub const VerifyMoeState = struct {
    prefill_dq_gemm_override: ?bool = null,
    group_rows: usize = 1,
    mtp_verify_kernel_calls: [3]u64 = @splat(0),
};
pub const verify_moe_state_cell = shared_cell.SharedOwned(.shared_cells, VerifyMoeState, "verify_moe_state", .{});

// ── rep_stage.zig ──
pub const RepStageState = struct {
    cached_state: std.atomic.Value(u32) = .init(0),
};
pub const rep_stage_state_cell = shared_cell.SharedOwned(.shared_cells, RepStageState, "rep_stage_state", .{});

// ── router_pf_nax.zig ──
pub const RouterPfNaxState = struct {
    env_cached: std.atomic.Value(i8) = .init(-1),
    kernel: ?*anyopaque = null,
    override: ?bool = null,
    calls: usize = 0,
    announced: bool = false,
    ready_cache: [2]u8 = .{ 0, 0 },
};
pub const router_pf_nax_state_cell = shared_cell.SharedOwned(.shared_cells, RouterPfNaxState, "router_pf_nax_state", .{});

pub const cells = .{
    forward_diag_state_cell,
    moe_gqmv_state_cell,
    sampler_draw_ladder_cell,
    affine_int8_nax_state_cell,
    fp8_int8_nax_state_cell,
    fp8_block_state_cell,
    attn_kernels_state_cell,
    hc_kernels_state_cell,
    sparse_select_state_cell,
    imatrix_state_cell,
    trunk_state_cell,
    verify_moe_state_cell,
    rep_stage_state_cell,
    router_pf_nax_state_cell,
};
