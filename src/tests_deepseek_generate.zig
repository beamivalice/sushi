// Test root for the `deepseek-generate` domain (external `dsv41` integration tests sharing `dsv41*_test.o`).
// Run with: zig build test -Dtest-step=test-deepseek-generate

pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = if (unit_split.call_scheduler_extern) struct {} else @import("engine_backend.zig");
pub const scheduler_backend = if (unit_split.call_scheduler_extern) struct {} else @import("scheduler_backend.zig");
pub const model_load_billing_backend = if (unit_split.call_model_load_billing_extern) struct {} else @import("model_load_billing_backend.zig");
pub const kld_mlb_backend = @import("kld_mlb_backend.zig");
pub const trunk_kld_backend = if (unit_split.call_trunk_kld_extern) struct {} else @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = if (unit_split.call_engram_extern) struct {} else @import("engram_backend.zig");
pub const kv_cache_io_backend = if (unit_split.call_kv_cache_io_extern) struct {} else @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = if (unit_split.call_expert_io_tp_extern) struct {} else @import("expert_io_tp_backend.zig");
pub const media_backend = if (unit_split.call_media_extern) struct {} else @import("media_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const trunk = @import("trunk.zig");
pub const dsv41_model = if (unit_split.isLocal(.dsv41_forward)) @import("dsv41/dsv41_model.zig") else @import("dsv41/dsv41_forward_call.zig");
pub const dsv41_state = @import("dsv41/dsv41_state.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
pub const model_weights = @import("model_weights.zig");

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
    _ = @import("dsv41/dsv41_generate_test.zig");
    _ = @import("dsv41/dsv41_close_test.zig");
    _ = @import("dsv41/dsv41_offload_test.zig");
    _ = @import("dsv41/dsv41_loop_wire_test.zig");
    _ = @import("dsv41/dsv41_bills_live_test.zig");
    _ = @import("dsv41/dsv41_wide_bytes_test.zig");
    _ = @import("dsv41/dsv41_mode_test.zig");
    _ = @import("dsv41/dsv41_plan_test.zig");
    _ = @import("dsv41/dsv41_sample_plan_test.zig");
    _ = @import("dsv41/dsv41_encode_plan_test.zig");
    _ = @import("dsv41/dsv41_query_count_test.zig");
    _ = @import("dsv41/dsv41_stq_real_test.zig");
    _ = @import("dsv41/repack_test.zig");
}
