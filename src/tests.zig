// Test root for the `load` domain (`test-load`).
// Each MLX domain compiles its own `src/tests*.zig` root so editing one domain's test files only
// recompiles that domain's binary while all other domain binaries hit zig-cache.
// Run with: zig build test

// src/exl3 reaches these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("arch_host_stub.zig");
    _ = @import("bills_live_test.zig");
    _ = @import("cooler_side.zig");
    _ = @import("cooler_warm.zig");
    _ = @import("engram.zig");
    _ = @import("exl3_flat_layout_test.zig");
    _ = @import("expert_io.zig");
    _ = @import("expert_store.zig");
    _ = @import("expert_stream.zig");
    _ = @import("expert_stream/store.zig");
    _ = @import("expert_stream/slabs.zig");
    _ = @import("expert_stream/txn.zig");
    _ = @import("expert_stream/prefetch.zig");
    _ = @import("hidden_capture.zig");
    _ = @import("imatrix.zig");
    _ = @import("kld.zig");
    _ = @import("kld_calib.zig");
    _ = @import("layer_weights.zig");
    _ = @import("model_discovery.zig");
    _ = @import("model_load.zig");
    _ = @import("model_load/streaming.zig");
    _ = @import("model_load/weights.zig");
    _ = @import("model_load/prefix_attach.zig");
    _ = @import("model_load/cooler_lifecycle.zig");
    _ = @import("model_registry.zig");
    _ = @import("model_test.zig");
    _ = @import("ngram_store.zig");
    _ = @import("owned_weights.zig");
    _ = @import("pack_index.zig");
    _ = @import("repack_stamp_test.zig");
    _ = @import("transient_peak.zig");
    _ = @import("vision_common.zig");
    _ = @import("arch/admission.zig");
    _ = @import("arch/arch_state.zig");
    _ = @import("arch/config.zig");
    _ = @import("arch/cooler.zig");
    _ = @import("arch/cooler_pipelines.zig");
    _ = @import("arch/drafter.zig");
    _ = @import("arch/handle.zig");
    _ = @import("arch/life.zig");
    _ = @import("arch/load.zig");
    _ = @import("arch/media.zig");
    _ = @import("arch/offline.zig");
    _ = @import("arch/prefix.zig");
    _ = @import("arch/registry_test.zig");
    _ = @import("arch/sched.zig");
    _ = @import("arch/spec.zig");
    _ = @import("arch/spec_dispatch.zig");
    _ = @import("tp.zig");
}
