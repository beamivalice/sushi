//! `tensor_host` root for `test-encoder`: exposes the host modules `sushi_bento` reads without
//! importing any other domain's test files.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = @import("dsv41/dsv41_model.zig");
pub const dsv41_state = @import("dsv41/dsv41_state.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_engram = @import("dsv41/dsv41_engram.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");
pub const has_step5 = @hasField(@import("arch/registry.zig").Tag, "step5");
pub const step5_config = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_config else struct {};
pub const step5_census = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_census else struct {};
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
pub const mistral5_calib_capture = @import("mistral5/mistral5_calib_capture.zig");
pub const mistral5_fixtures = @import("mistral5/mistral5_fixtures.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (@import("unit_split.zig").call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    @import("arch/registry.zig").exportAlways();
}
