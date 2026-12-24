//! Test registry for `src/hy4flash/` (read by `src/tests.zig` and `src/tests_host.zig`).
//! One `@import("<file>.zig"),` per line: `build.zig` parses `host_tests` as text.
//! Consolidated zero-MLX Cooler test suites replacing the 16 legacy MLX-heavy test files.

/// Cooler/GPU test files run by `src/tests.zig` (`zig build test-hy4`).
pub const tests = .{
    @import("arch.zig"),
    @import("hy4_config.zig"),
    @import("hy4_forward.zig"),
    @import("hy4_state.zig"),
    @import("hy4_prefix.zig"),
    @import("hy4_load.zig"),
    @import("hy4_contract.zig"),
    @import("hy4_ledger.zig"),
    @import("hy4_dfly.zig"),
    @import("hy4_dfly21_test.zig"),
    @import("hy4_kernels_test.zig"),
    @import("hy4_runtime_test.zig"),
    @import("hy4_vision_test.zig"),
    @import("hy4_stq_pack_test.zig"),
    @import("hy4_drafter.zig"),
};

/// Host-only (zero-GPU, zero-MLX) test files run by `src/tests_host.zig`.
pub const host_tests = .{
    @import("hy4_host_test.zig"),
    @import("hy4_chat.zig"),
    @import("hy4_census.zig"),
    @import("hy4_flags.zig"),
    @import("hy4_vision.zig"),
    @import("hy4_vision_test.zig"),
    @import("hy4_stq_pack_test.zig"),
};
