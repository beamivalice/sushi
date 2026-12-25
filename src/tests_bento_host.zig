//! `tensor_host` root for `test-encoder`: exposes the host modules `sushi_bento` reads without
//! importing any other domain's test files.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const scheduler_backend = if (unit_split.call_scheduler_extern) struct {} else @import("scheduler_backend.zig");
pub const model_load_billing_backend = if (unit_split.call_model_load_billing_extern) struct {} else @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = if (unit_split.call_trunk_kld_extern) struct {} else @import("trunk_kld_backend.zig");
pub const engine_backend = if (unit_split.call_scheduler_extern) struct {} else @import("engine_backend.zig");
pub const engram_backend = if (unit_split.call_engram_extern) struct {} else @import("engram_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const kv_cache_io_backend = if (unit_split.call_kv_cache_io_extern) struct {} else @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = if (unit_split.call_expert_io_tp_extern) struct {} else @import("expert_io_tp_backend.zig");
pub const media_backend = if (unit_split.call_media_extern) struct {} else @import("media_backend.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = if (unit_split.units_enabled) @import("dsv41/dsv41_forward_call.zig") else @import("dsv41/dsv41_model.zig");
pub const dsv41_state = @import("dsv41/dsv41_state.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_engram = @import("dsv41/dsv41_engram.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
pub const mistral5_calib_capture = @import("mistral5/mistral5_calib_capture.zig");
pub const mistral5_fixtures = @import("mistral5/mistral5_fixtures.zig");
const hy4_decls = struct {
    pub const config = @import("hy4flash/hy4_config.zig"); // arch:hy4flash
    pub const census = @import("hy4flash/hy4_census.zig"); // arch:hy4flash
};
pub const has_hy4: bool = @hasDecl(hy4_decls, "config");
pub const hy4_config = if (has_hy4) hy4_decls.config else struct {};
pub const hy4_census = if (has_hy4) hy4_decls.census else struct {};

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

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
}
