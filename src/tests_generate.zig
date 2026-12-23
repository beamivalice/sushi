// Test root for the `generate` domain (`test-generate`).
// Run with: zig build test -Dtest-step=test-generate

// src/exl3 reaches these through `tensor_host`.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = if (unit_split.call_scheduler_extern) struct {} else @import("engine_backend.zig");
pub const scheduler_backend = if (unit_split.call_scheduler_extern) struct {} else @import("scheduler_backend.zig");
pub const model_load_billing_backend = if (unit_split.call_model_load_billing_extern) struct {} else @import("model_load_billing_backend.zig");
pub const adaptive_static_bill_test = @import("billing/static_bill.zig");
pub const trunk_kld_backend = if (unit_split.call_trunk_kld_extern) struct {} else @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = if (unit_split.call_engram_extern) struct {} else @import("engram_backend.zig");
pub const kv_cache_io_backend = if (unit_split.call_kv_cache_io_extern) struct {} else @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = if (unit_split.call_expert_io_tp_extern) struct {} else @import("expert_io_tp_backend.zig");
pub const media_backend = if (unit_split.call_media_extern) struct {} else @import("media_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    if (unit_split.units_enabled) {
        @import("test_units_host.zig").exportGpuTestHost();
        @import("arch/units_link.zig").exportFor(@import("build_options").archs);
    } else {
        @import("arch/registry.zig").exportAlways();
    }
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("adaptive_serving.zig");
    _ = @import("arch/sample_rows.zig");
    _ = @import("arm_trial.zig");
    _ = @import("degenerate.zig");
    _ = @import("drafter_round.zig");
    _ = @import("forward_diag.zig");
    _ = @import("generate.zig");
    _ = @import("group_sched.zig");
    _ = @import("hc_prefill.zig");
    _ = @import("kv_cache_test.zig");
    _ = @import("kv_quant.zig");
    _ = @import("mtp.zig");
    _ = @import("mtp_gate.zig");
    _ = @import("mtp_plan.zig");
    _ = @import("mtp_policy.zig");
    _ = @import("mtp_round.zig");
    _ = @import("mtp_tick.zig");
    _ = @import("prefill_job.zig");
    _ = @import("prefill_plan.zig");
    _ = @import("rep_stage.zig");
    _ = @import("restore_dump.zig");
    _ = @import("row_store.zig");
    _ = @import("sampler_test.zig");
    _ = @import("scheduler_test.zig");
    _ = @import("scheduler/control_plane.zig");
    _ = @import("scheduler/prefill_driver.zig");
    _ = @import("scheduler/prefix_ops.zig");
    _ = @import("scheduler/services.zig");
    _ = @import("scheduler/token_sink.zig");
    _ = @import("slot_admission.zig");
    _ = @import("slot_outcome.zig");
    _ = @import("spec/commit.zig");
    _ = @import("spec_commit.zig");
    _ = @import("spec_types.zig");
    _ = @import("ssm_cache.zig");
    _ = @import("trunk_helpers_test.zig");
    _ = @import("trunk_stq.zig");
    _ = @import("trunk_test.zig");
}
