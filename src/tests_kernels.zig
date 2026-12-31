// Test root for the `kernels` domain (`test-kernels`).
// Run with: zig build test -Dtest-step=test-kernels

// src/exl3 reaches these through `tensor_host`.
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
        @import("arch/units_link.zig").exportFor(@import("build_options").archs);
    } else {
        @import("arch/registry.zig").exportAlways();
    }
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("affine_int8_nax.zig");
    _ = @import("attn_kernels.zig");
    _ = @import("dense_linear.zig");
    _ = @import("expert_bf16_kernels.zig");
    _ = @import("fast6_dense.zig");
    _ = @import("fast8_dense.zig");
    _ = @import("fp8_block.zig");
    _ = @import("fp8_int8_nax.zig");
    _ = @import("hc_kernels.zig");
    _ = @import("kv_offload_gpu_test.zig");
    _ = @import("linear.zig");
    _ = @import("metal.zig");
    _ = @import("metal_def.zig");
    _ = @import("nax_gate.zig");
    _ = @import("qad_int4.zig");
    _ = @import("tensor.zig");
    _ = @import("tensor_pages.zig");
    _ = @import("tensor_util.zig");
    _ = @import("moe_gqmv.zig");
    _ = @import("moe_router.zig");
    _ = @import("router_pf_nax.zig");
    _ = @import("moe_stream_compute.zig");
    _ = @import("trunk_moe.zig");
    _ = @import("mtp_dense_rows.zig");
    _ = @import("mtp_qmv.zig");
    _ = @import("sampler_draw.zig");
    _ = @import("verify_moe.zig");
    _ = @import("verify_qmm.zig");
    _ = @import("tensor/arena.zig");
    _ = @import("tensor/core_test.zig");
    _ = @import("tensor/ops.zig");
    _ = @import("tensor/pass.zig");
    _ = @import("tensor/pool.zig");
    _ = @import("tensor/route_test.zig");
    _ = @import("tensor/stock_test.zig");
    _ = @import("tensor/kernel_test.zig");
    _ = @import("tensor/metallib_trellis.zig");
    _ = @import("tensor/metallib_trellis_test.zig");
    _ = @import("tensor/pipeline_cache_test.zig");
    _ = @import("tensor/pipeline_registry.zig");
    _ = @import("tensor/plan/encode_media.zig");
    _ = @import("tensor/plan/fixed_ring.zig");
}
