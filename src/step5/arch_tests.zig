//! The test files of `src/step5/`, read by `src/tests_step5.zig` and `src/tests_host.zig`. One
//! `@import("<file>.zig"),` a line: build.zig reads `host_tests` as text.

/// The test files the MLX root runs for this arch.
pub const tests = .{
    @import("arch.zig"),
    @import("step5_norm.zig"),
    @import("step5_rope.zig"),
    @import("step5_route.zig"),
    @import("step5_index.zig"),
    @import("step5_kv.zig"),
    @import("step5_store.zig"),
    @import("step5_attn.zig"),
    @import("step5_expert_mv.zig"),
    @import("step5_stq.zig"),
    @import("step5_model.zig"),
    @import("step5_state.zig"),
    @import("step5_load.zig"),
    @import("step5_vision.zig"),
    @import("step5_encode_plan.zig"),
    @import("step5_media.zig"),
    @import("step5_mtp_test.zig"),
    @import("step5_plan.zig"),
    @import("step5_plan_test.zig"),
    @import("step5_sample_plan.zig"),
    @import("step5_prefix.zig"),
    @import("step5_prefix_test.zig"),
    @import("step5_sched.zig"),
    @import("step5_late_test.zig"),
    @import("step5_layer_major.zig"),
    @import("step5_kld_capture.zig"),
    @import("step5_oracle_test.zig"),
    @import("step5_offload_test.zig"),
};

/// The MLX-free test files `src/tests_host.zig` runs for this arch.
pub const host_tests = .{
    @import("step5_config.zig"),
    @import("step5_census.zig"),
    @import("step5_chat.zig"),
    @import("step5_flags.zig"),
    @import("step5_bill.zig"),
    @import("step5_slab_layout.zig"),
};
