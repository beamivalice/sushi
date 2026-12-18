//! Keep one import per line for build/test_plan.zig.
pub const tests = .{
    @import("arch.zig"),
    @import("mistral5_weights.zig"),
    @import("mistral5_store.zig"),
    @import("mistral5_state.zig"),
    @import("mistral5_wide_res.zig"),
    @import("mistral5_gdp.zig"),
    @import("mistral5_attn.zig"),
    @import("mistral5_index.zig"),
    @import("mistral5_mlp.zig"),
    @import("mistral5_moe.zig"),
    @import("mistral5_stream.zig"),
    @import("mistral5_lossless_kernels.zig"),
    @import("mistral5_mxfp4_nax.zig"),
    @import("mistral5_model.zig"),
    @import("mistral5_forward.zig"),
    @import("mistral5_mtp.zig"),
    @import("mistral5_drafter.zig"),
    @import("mistral5_sched.zig"),
    @import("mistral5_prefix.zig"),
    @import("mistral5_vision.zig"),
    @import("mistral5_media.zig"),
    @import("metallib.zig"),
};

pub const host_tests = .{
    @import("mistral5_batch_test.zig"),
    @import("mistral5_load.zig"),
    @import("mistral5_config.zig"),
    @import("mistral5_chat.zig"),
    @import("mistral5_flags.zig"),
    @import("mistral5_bill.zig"),
};
