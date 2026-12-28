// Test root for the `qwen-ext` domain (split `qwen4` integration tests with local `qwen4` + shared non-qwen units).
// Run with: zig build test -Dtest-step=test-qwen

pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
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
        @import("arch/registry.zig").exportForTestUnits();
    } else {
        @import("arch/registry.zig").exportAlways();
    }
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("qwen4/qwen4_offload_test.zig");
    _ = @import("qwen4/qwen4_generate_test.zig");
    _ = @import("qwen4/qwen4_fixture_test.zig");
    _ = @import("qwen4/qwen4_trunk_stq_test.zig");
    _ = @import("qwen4/qwen4_hc_prefill_test.zig");
    _ = @import("qwen4/qwen4_hc_gate_test.zig");
    _ = @import("qwen4/qwen4_query_count_test.zig");
    _ = @import("qwen4/qwen4_scheduler_test.zig");
    _ = @import("qwen4/qwen4_pack_test.zig");
    _ = @import("qwen4/qwen4_bill_live_test.zig");
    _ = @import("qwen4/qwen4_cache_bias_test.zig");
    _ = @import("qwen4/qwen4_loop_test.zig");
    _ = @import("qwen4/qwen4_lora_test.zig");
    _ = @import("qwen4/qwen4_store_test.zig");
}
