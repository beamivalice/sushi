//! Test registry for `src/hy4flash/` (read by `src/tests.zig` and `src/tests_host.zig`).
//! One `@import("<file>.zig"),` per line: `build.zig` parses `host_tests` as text.
//! Consolidated zero-MLX Cooler test suites replacing the 16 legacy MLX-heavy test files.

/// Cooler/GPU test files run by `src/tests.zig` (`zig build test-hy4`).
pub const tests = .{
    @import("arch.zig"),
    @import("hy4_config.zig"),
    @import("hy4_kv.zig"),
    @import("hy4_forward.zig"),
    @import("hy4_state.zig"),
    @import("hy4_prefix.zig"),
    @import("hy4_macro.zig"),
    @import("hy4_packed_prefill.zig"),
    @import("hy4_load.zig"),
    @import("hy4_contract.zig"),
    @import("hy4_ledger.zig"),
    @import("hy4_dfly.zig"),
    @import("hy4_dfly21_test.zig"),
    @import("hy4_absorb.zig"),
    @import("hy4_attn.zig"),
    @import("hy4_chain.zig"),
    @import("hy4_engram_gate.zig"),
    @import("hy4_front.zig"),
    @import("hy4_hc.zig"),
    @import("hy4_index.zig"),
    @import("hy4_latent.zig"),
    @import("hy4_metallib_test.zig"),
    @import("hy4_moe.zig"),
    @import("hy4_norm.zig"),
    @import("hy4_rope.zig"),
    @import("hy4_route.zig"),
    @import("hy4_row.zig"),
    @import("hy4_media.zig"),
    @import("hy4_vision_test.zig"),
    @import("hy4_drafter.zig"),
    @import("hy4_warm.zig"),
    @import("hy4_layer_major.zig"),
    @import("hy4_kld_capture.zig"),
};

/// Host-only (zero-GPU, zero-MLX) test files run by `src/tests_host.zig`.
pub const host_tests = .{
    @import("hy4_host_test.zig"),
    @import("hy4_chat.zig"),
    @import("hy4_census.zig"),
    @import("hy4_flags.zig"),
    @import("hy4_stq_pack_test.zig"),
    @import("hy4_tp.zig"),
};
