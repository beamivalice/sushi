// Host-tier test root (MLX-free): bills, arch host_tests, policies, planners, and tensor plans.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-bills)

// src/exl3 reaches these through its host root.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");

const registry = @import("arch/registry.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    if (unit_split.units_enabled) @import("test_units_host.zig").exportCpuTestHost();
    @import("arch/registry.zig").exportHostAlways();
    _ = @import("test_note.zig");
}

fn refHostTests(comptime files: anytype) void {
    inline for (files) |file| _ = file;
}

test {
    _ = @import("trellis_bn64_test.zig");
    // Each arch's `host_tests` read nothing of MLX; kept here instead of `src/arch/registry.zig`
    // so non-test binaries and other test domains do not AstGen-scan every arch's `arch_tests.zig`.
    if (comptime @hasField(registry.Tag, "dsv41")) refHostTests(@import("dsv41/arch_tests.zig").host_tests); // arch:dsv41
    if (comptime @hasField(registry.Tag, "qwen4")) refHostTests(@import("qwen4/arch_tests.zig").host_tests); // arch:qwen4
    if (comptime @hasField(registry.Tag, "step5")) refHostTests(@import("step5/arch_tests.zig").host_tests); // arch:step5
    if (comptime @hasField(registry.Tag, "mistral5")) refHostTests(@import("mistral5/arch_tests.zig").host_tests); // arch:mistral5
    _ = @import("bento/arch/mistral5_lossless_pack.zig");
    _ = @import("bento/arch/mistral5_stq_plan.zig");
    _ = @import("bento/codecs/fast_dense.zig");
    _ = @import("bento/core/safetensors_dir.zig");
    _ = @import("metallib_path.zig");
    _ = @import("tensor/metallib_shared.zig");
    _ = @import("round_cost.zig");
    _ = @import("billing/bills_test.zig");
    _ = @import("billing/machine_test.zig");
    _ = @import("billing/refusal_test.zig");
    _ = @import("billing/policy_test.zig");
    _ = @import("billing/ledger_plan_test.zig");
    _ = @import("billing/budget_test.zig");
    _ = @import("memory_bill.zig");
    _ = @import("memory_bill_test.zig");
    _ = @import("arch/chat.zig");
    _ = @import("arch/config.zig");
    _ = @import("arch/catalog_loader.zig");
    _ = @import("arch/prefix_controller.zig");
    _ = @import("arch/flags.zig");
    _ = @import("arch/memory_bill.zig");
    _ = @import("arch/kv_offload.zig");
    _ = @import("arch/traits.zig");
    _ = @import("expert_drop.zig");
    _ = @import("expert_plan.zig");
    _ = @import("expert_stream/cache.zig");
    _ = @import("expert_stream/bias_auto.zig");
    _ = @import("expert_stream/metrics.zig");
    _ = @import("engram_store.zig");
    _ = @import("pipeline_manifest.zig");
    _ = @import("expert_usage.zig");
    _ = @import("mtp_gate_test.zig");
    _ = @import("mtp_acceptance.zig");
    _ = @import("mtp_depth_bounds.zig");
    _ = @import("mtp_group_cost.zig");
    _ = @import("mtp_group_planner.zig");
    _ = @import("mtp_lookup.zig");
    _ = @import("lookup_spec.zig");
    _ = @import("spec_kind.zig");
    _ = @import("spec_cost_gate.zig");
    _ = @import("spec/planner.zig");
    _ = @import("group_spec_policy.zig");
    _ = @import("drafter_rows.zig");
    _ = @import("prefix_policy.zig");
    _ = @import("billing/residency_test.zig");
    _ = @import("sched_policy.zig");
    _ = @import("prefill_rows.zig");
    _ = @import("sdpa_split.zig");
    _ = @import("scheduler/slot.zig");
    _ = @import("prefetch_plan.zig");
    _ = @import("fill_marks.zig");
    _ = @import("timeline_trace.zig");
    _ = @import("billing/ledger_test.zig");
    _ = @import("load_clock.zig");
    _ = @import("model_load/settings.zig");
    _ = @import("billing/static_bill_test.zig");
    _ = @import("tensor/packed_copy.zig");
    _ = @import("tensor/plan/plan_trace.zig");
    _ = @import("tensor/plan/plan_region.zig");
    _ = @import("tensor/plan/plan_api.zig");
    _ = @import("tensor/plan/plan_host_test.zig");
    _ = @import("tensor/plan/dispatch.zig");
    _ = @import("tensor/plan/cliffs.zig");
    _ = @import("tensor/plan/probe_driver.zig");
    _ = @import("tensor/plan/envelope_hash.zig");
}

test "round_cost: sparse long-context accept policy leaves dense .legacy packs byte-identical" {
    const round_cost = @import("round_cost.zig");
    const testing = @import("std").testing;
    try testing.expect(round_cost.longCtxAcceptFor(.long, true));
    try testing.expect(!round_cost.longCtxAcceptFor(.legacy, true));
    // A dense `.legacy` pack never takes the warm 1-round probe, whatever the box.
    var t = round_cost.Table{ .layout = .legacy };
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(4, 1000, 20.0, 4.0, true, false);
    const b = t.bucketToRead(1000).?;
    try testing.expectEqual(round_cost.EXPLORE_BLOCK, t.probeBlockFor(4, b, round_cost.longCtxAcceptFor(t.layout, true)));
    // The `.long` grid does, once the width is trusted and fresh.
    var long = round_cost.Table{ .layout = .long };
    for (0..round_cost.MIN_SAMPLES) |_| _ = long.observe(4, 262144, 20.0, 4.0, true, false);
    const lb = long.bucketToRead(262144).?;
    try testing.expectEqual(@as(u32, 1), long.probeBlockFor(4, lb, round_cost.longCtxAcceptFor(long.layout, true)));
}
