// Test root for the `mistral5` domain (`test-mistral5`).
// Run with: zig build test -Dmodel=mistral5 -Dtest-step=test-mistral5

// src/exl3 and src/encoder reach these through `tensor_host`.
pub const tensor = @import("tensor.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const has_mistral5 = true;
pub const mistral5_config = @import("mistral5/mistral5_config.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (@import("unit_split.zig").call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    @import("arch/registry.zig").exportAlways();
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("mistral5/arch_tests.zig").tests) |file| _ = file;
}
