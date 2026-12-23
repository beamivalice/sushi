// Test root for the `prefix-cache` domain (`test-prefix-cache`).
// Run with: zig build test -Dtest-step=test-prefix-cache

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

const registry = @import("arch/meta.zig");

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
    _ = @import("disk_placement.zig");
    _ = @import("disk_placement_test.zig");
    _ = @import("kv_disk_fs.zig");
    _ = @import("kv_disk_index.zig");
    _ = @import("kv_disk_index_test.zig");
    _ = @import("kv_disk_persist_test.zig");
    _ = @import("kv_disk_restore_test.zig");
    _ = @import("live_points.zig");
    _ = @import("prefix_cache.zig");
    _ = @import("prefix_cache_admin.zig");
    _ = @import("prefix_cache_commit.zig");
    _ = @import("prefix_cache_commit_test.zig");
    _ = @import("prefix_cache_evict_test.zig");
    _ = @import("prefix_cache_index_test.zig");
    _ = @import("prefix_vfs_tensors_test.zig");
    _ = @import("safetensors.zig");
    if (comptime @hasField(registry.Tag, "dsv41")) { _ = @import("dsv41/dsv41_prefix_cache_test.zig"); } // arch:dsv41
    if (comptime @hasField(registry.Tag, "qwen4")) { _ = @import("qwen4/qwen4_disk_qsa.zig"); } // arch:qwen4
    if (comptime @hasField(registry.Tag, "qwen4")) { _ = @import("qwen4/qwen4_prefix_cache_test.zig"); } // arch:qwen4
}
