//! Test roots for Muse-Glimmer-1.5: MLX-free `host_tests` and full GPU/unit `tests`.
pub const host_tests = .{
    @import("arch.zig"),
    @import("metallib.zig"),
    @import("glimmer_config.zig"),
    @import("glimmer_bill.zig"),
    @import("glimmer_flags.zig"),
    @import("glimmer_plan.zig"),
    @import("glimmer_kld_capture.zig"),
};

pub const tests = .{
    @import("arch.zig"),
    @import("metallib.zig"),
    @import("glimmer_config.zig"),
    @import("glimmer_bill.zig"),
    @import("glimmer_flags.zig"),
    @import("glimmer_plan.zig"),
    @import("glimmer_kld_capture.zig"),
    @import("glimmer_attn.zig"),
    @import("glimmer_model.zig"),
    @import("glimmer_contract.zig"),
    @import("glimmer_chat.zig"),
    @import("glimmer_vision.zig"),
    @import("glimmer_media.zig"),
    @import("glimmer_dflash2.zig"),
    @import("glimmer_drafter.zig"),
    @import("glimmer_sched.zig"),
};
