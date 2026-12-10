//! The test files of `src/inkling2/`, read by `src/tests_inkling2.zig` and `src/tests_host_bills.zig`.
//! One `@import("<file>.zig"),` a line: build.zig reads `host_tests` as text.

/// The test files the MLX root runs for this arch.
pub const tests = .{
    @import("inkling2_forward_ops.zig"),
    @import("arch.zig"),
    @import("inkling2_ops.zig"),
    @import("inkling2_load.zig"),
    @import("inkling2_mtp_load.zig"),
    @import("inkling2_drafter.zig"),
    @import("inkling2_experts.zig"),
    @import("inkling2_real.zig"),
};

/// The MLX-free test files the host tier runs for this arch.
pub const host_tests = .{
    @import("inkling2_config.zig"),
    @import("inkling2_census.zig"),
    @import("inkling2_chat.zig"),
    @import("inkling2_reply.zig"),
    @import("inkling2_ref_ops.zig"),
    @import("inkling2_ref_attn.zig"),
    @import("inkling2_ref_model.zig"),
};
