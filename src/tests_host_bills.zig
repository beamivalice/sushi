// Host-tier test root (MLX-free): bills, arch host_tests, policies, planners, and tensor plans.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-bills)

// src/exl3 reaches these through its host root.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");

const registry = @import("arch/registry.zig");

comptime {
    _ = @import("test_note.zig");
}

test {
    // Each arch's `host_tests` read nothing of MLX; kept here instead of `src/arch/registry.zig`
    // so non-test binaries and other test domains do not AstGen-scan every arch's `arch_tests.zig`.
    if (comptime @hasField(registry.Tag, "dsv41")) {
        inline for (@import("dsv41/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:dsv41
    if (comptime @hasField(registry.Tag, "glm5")) {
        inline for (@import("glm5/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:glm5
    if (comptime @hasField(registry.Tag, "hy4flash")) {
        inline for (@import("hy4flash/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:hy4flash
    if (comptime @hasField(registry.Tag, "mimo2")) {
        inline for (@import("mimo2/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:mimo2
    if (comptime @hasField(registry.Tag, "qwen4")) {
        inline for (@import("qwen4/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:qwen4
    if (comptime @hasField(registry.Tag, "step5")) {
        inline for (@import("step5/arch_tests.zig").host_tests) |file| _ = file;
    } // arch:step5
    _ = @import("metallib_path.zig");
    _ = @import("round_cost.zig");
    _ = @import("billing/bills_test.zig");
    _ = @import("billing/machine_test.zig");
    _ = @import("billing/refusal_test.zig");
    _ = @import("billing/policy_test.zig");
    _ = @import("billing/ledger_plan_test.zig");
    _ = @import("billing/legacy_mlx_test.zig");
    _ = @import("billing/budget_test.zig");
    _ = @import("memory_bill.zig");
    _ = @import("memory_bill_test.zig");
    _ = @import("arch/chat.zig");
    _ = @import("arch/config.zig");
    _ = @import("arch/prefix_controller.zig");
    _ = @import("arch/flags.zig");
    _ = @import("arch/memory_bill.zig");
    _ = @import("arch/traits.zig");
    _ = @import("expert_drop.zig");
    _ = @import("expert_plan.zig");
    _ = @import("expert_stream/cache.zig");
    _ = @import("expert_stream/metrics.zig");
    _ = @import("engram_store.zig");
    _ = @import("pipeline_manifest.zig");
    _ = @import("expert_usage.zig");
    _ = @import("mtp_acceptance.zig");
    _ = @import("mtp_depth_bounds.zig");
    _ = @import("mtp_group_cost.zig");
    _ = @import("mtp_group_planner.zig");
    _ = @import("mtp_lookup.zig");
    _ = @import("spec_kind.zig");
    _ = @import("spec_cost_gate.zig");
    _ = @import("group_spec_policy.zig");
    _ = @import("drafter_rows.zig");
    _ = @import("dflash_policy.zig");
    _ = @import("prefix_policy.zig");
    _ = @import("billing/residency_test.zig");
    _ = @import("sched_policy.zig");
    _ = @import("sdpa_split.zig");
    _ = @import("scheduler/slot.zig");
    _ = @import("prefetch_plan.zig");
    _ = @import("fill_marks.zig");
    _ = @import("billing/ledger_test.zig");
    _ = @import("load_clock.zig");
    _ = @import("model_load/settings.zig");
    _ = @import("billing/static_bill_test.zig");
    _ = @import("tensor/plan/plan_trace.zig");
    _ = @import("tensor/plan/plan_region.zig");
    _ = @import("tensor/plan/plan_api.zig");
    _ = @import("tensor/plan/dispatch.zig");
    _ = @import("tensor/plan/cliffs.zig");
    _ = @import("tensor/plan/probe_driver.zig");
    _ = @import("tensor/plan/envelope_hash.zig");
}
