// Host-tier test root (MLX-free): per-arch `host_tests`, `<arch>_bill.zig`, and pure-CPU bento/trellis tests.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-bills-arch)

// src/exl3 reaches these through its host root.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");

const registry = @import("arch/registry.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    if (unit_split.units_enabled) @import("test_units_host.zig").exportCpuTestHost();
    @import("arch/registry.zig").exportHostAlways();
    _ = @import("test_note.zig");
}

fn refHostTests(comptime files: anytype) void {
    inline for (files) |file| _ = file;
}

test {
    // Each arch's `host_tests` read nothing of MLX; `dsv41` lives in `tests_host_bills_dsv41.zig`
    // so both arch-bill host binaries compile in parallel.
    if (comptime @hasField(registry.Tag, "qwen4")) refHostTests(@import("qwen4/arch_tests.zig").host_tests); // arch:qwen4
    if (comptime @hasField(registry.Tag, "step5")) refHostTests(@import("step5/arch_tests.zig").host_tests); // arch:step5
    if (comptime @hasField(registry.Tag, "mistral5")) refHostTests(@import("mistral5/arch_tests.zig").host_tests); // arch:mistral5
    if (comptime @hasField(registry.Tag, "glimmer")) refHostTests(@import("glimmer/arch_tests.zig").host_tests); // arch:glimmer
}
