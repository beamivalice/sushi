//! Test-only cross-unit shared cells (`test_seams = true` ONLY; 0 bytes / 0 symbols in
//! production `test_seams = false` builds).
//!
//! Owned by `shared_cells_test.o` (or `.host` when `unit_local_shared_cells = true`) so test
//! harnesses in one compile unit and domain implementations in `scheduler_test.o`,
//! `model_load_billing_test.o`, `trunk_kld_test.o`, `kv_cache_io_test.o`, `expert_io_tp_test.o`,
//! or `<arch>_test.o` read and write the exact same test-seam counters/hooks without split-brain.
const std = @import("std");
const build_options = @import("build_options");
const shared_cell = @import("shared_cell.zig");

pub const LongestReading = struct {
    asked: u64 = 0,
    held: u64 = 0,
    bill: u64 = 0,
};

pub const TpDigestEnvForTest = struct {
    mb: ?[]const u8 = null,
    sp: ?[]const u8 = null,
    prof: ?[]const u8 = null,
    vprof: ?[]const u8 = null,
    ced: ?[]const u8 = null,
    logits_dtype: ?[]const u8 = null,
    composed: ?[]const u8 = null,
    tp_sum: ?[]const u8 = null,
    ordered_rs: ?[]const u8 = null,
    force_ring: ?[]const u8 = null,
    wired_limit_mb: ?u64 = null,
    wired_margin_gib: ?u64 = null,
    loop_ring_window: ?[]const u8 = null,
    burst_edit: ?[]const u8 = null,
    burst_max_rows: ?[]const u8 = null,
};

pub const BurstEditOverride = struct {
    enabled: bool = false,
    max_rows: u32 = 16,
    exact_t0: bool = true,
};

pub const State = struct {
    cooler_warm_beside_rows: u32 = 0,
    cooler_warm_runs: u32 = 0,
    cooler_warm_arch_runs: u32 = 0,
    cooler_warm_bill: ?u64 = null,
    cooler_warm_longest: ?LongestReading = null,
    trunk_head_rows: u64 = 0,
    trunk_mtp_head_kv_quant_override: ?bool = null,
    model_load_unwire_wait_max_ms: u32 = 3000,
    prefix_cache_delete_gate_hook: ?*const anyopaque = null,
    log_clock_ms: ?u64 = null,
    load_clock_now: ?u64 = null,
    wired_lock_hook: ?*const anyopaque = null,
    wired_unlock_hook: ?*const anyopaque = null,
    cooler_plan_envelope: bool = false,
    cooler_verify_plan: bool = false,
    stochastic_draft_override: ?bool = null,
    burst_edit_override: ?BurstEditOverride = null,
    surv_cutoff_override: ?f32 = null,
    verify_mask_tau_override: ?f32 = null,
    tp_sp_sim: ?usize = null,
    force_tp_microbatch: bool = false,
    tp_microbatch_min_rows: ?usize = null,
    markov_head_gathers: usize = 0,
    arena_force_alias: bool = false,
    qsa_cap_buf_allocs: usize = 0,
    qsa_history_seeds: usize = 0,
    fp8_tile_max_rows: c_int = 128,
    mtp_dense_rows_override: ?bool = null,
    mtp_dense_rows_calls: [2]usize = .{ 0, 0 },
    mtp_qmv_rows_arm_calls: [4]u64 = @splat(0),
    nax_verify_qmm_override: ?bool = null,
    verify_moe_prefill_dq_gemm_engaged: u64 = 0,
    vqmm_bn_override: ?c_int = null,
    vqmm_mixed_plain_force: ?bool = null,
    trellis_smat_min_rows: ?c_int = null,
    trellis_shared_smat_min_rows: ?c_int = null,
    slot_vision_free_hook: ?*const anyopaque = null,
    tp_digest_env: ?TpDigestEnvForTest = null,
    prefill_record_restore_only: bool = false,
    http_conn_send_limit_ms: i64 = 30_000,
    scheduler_unload_drain_ms: i64 = 30_000,
    qsa_gather_override: ?bool = null,
    qsa_decode_gather_override: ?bool = null,
    qsa_batched_gather_override: ?bool = null,
    qsa_tiled_gather_override: ?bool = null,
    qsa_verify_gather_override: ?bool = null,
};

pub const state_cell = shared_cell.SharedOwned(.shared_cells, State, "test_seam_state", .{});
pub const on_started_tls = shared_cell.SharedThreadLocalOwned(.shared_cells, ?*const anyopaque, "test_seam_model_load_on_started", null);

pub inline fn state() *State {
    comptime std.debug.assert(build_options.test_seams);
    return state_cell.get();
}

pub inline fn onStartedSlot() *?*const anyopaque {
    comptime std.debug.assert(build_options.test_seams);
    return on_started_tls.get();
}

fn trellisSmatMinRowsPtrExport() callconv(.c) *?c_int {
    return &state().trellis_smat_min_rows;
}

fn trellisSharedSmatMinRowsPtrExport() callconv(.c) *?c_int {
    return &state().trellis_shared_smat_min_rows;
}

pub fn exportTrellisPolicySeams() void {
    comptime {
        if (build_options.test_seams) {
            @export(&trellisSmatMinRowsPtrExport, .{ .name = "sushi_test_seam_trellis_smat_min_rows_ptr", .visibility = .hidden });
            @export(&trellisSharedSmatMinRowsPtrExport, .{ .name = "sushi_test_seam_trellis_shared_smat_min_rows_ptr", .visibility = .hidden });
        }
    }
}
