// Test root for the `load` domain (`test-load`).
// Each MLX domain compiles its own `src/tests*.zig` root so editing one domain's test files only
// recompiles that domain's binary while all other domain binaries hit zig-cache.
// Run with: zig build test

// src/exl3 reaches these through `tensor_host`.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const report = @import("ubench_report.zig");
pub const engine_backend = if (unit_split.call_scheduler_extern) struct {} else @import("engine_backend.zig");
pub const scheduler_backend = if (unit_split.call_scheduler_extern) struct {} else @import("scheduler_backend.zig");
pub const model_load_billing_backend = if (unit_split.call_model_load_billing_extern) struct {} else @import("model_load_billing_backend.zig");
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
    _ = @import("arch_host_stub.zig");
    _ = @import("billing/bills_live_test.zig");
    _ = @import("cooler_side.zig");
    _ = @import("cooler_warm.zig");
    _ = @import("engram.zig");
    _ = @import("model_discovery.zig");
    _ = @import("model_load.zig");
    _ = @import("model_load/streaming.zig");
    _ = @import("model_load/weights.zig");
    _ = @import("model_load/prefix_attach.zig");
    _ = @import("model_load/cooler_lifecycle.zig");
    _ = @import("model_registry_test.zig");
    _ = @import("model_test.zig");
    _ = @import("pack_index.zig");
    _ = @import("arch/cooler_pipelines.zig");
    _ = @import("arch/cooler_kit.zig");
    _ = @import("arch/drafter.zig");
    _ = @import("arch/handle.zig");
    _ = @import("arch/host.zig");
    _ = @import("arch/media.zig");
    _ = @import("arch/offline.zig");
    _ = @import("arch/prefix.zig");
    _ = @import("arch/registry_test.zig");
    _ = @import("arch/sched.zig");
    _ = @import("arch/spec_dispatch.zig");
}
