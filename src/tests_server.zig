// Test root for the `server` domain (`test-server`).
// Run with: zig build test -Dtest-step=test-server

// src/exl3 and src/encoder reach these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = @import("dsv41/dsv41_model.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const cooler_side = @import("cooler_side.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");
pub const hy4_config = @import("hy4flash/hy4_config.zig");
pub const hy4_census = @import("hy4flash/hy4_census.zig");
pub const has_step5 = @hasField(@import("arch/registry.zig").Tag, "step5");
pub const step5_config = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_config else struct {};
pub const step5_census = if (has_step5) @import("arch/registry.zig").Mod(.step5).step5_census else struct {};
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
pub const model_weights = @import("model_weights.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("adaptive_serving.zig");
    _ = @import("anthropic.zig");
    _ = @import("bench.zig");
    _ = @import("byte_budget.zig");
    _ = @import("chat_completions.zig");
    _ = @import("cli_test.zig");
    _ = @import("cli_dispatch.zig");
    _ = @import("cli_flags.zig");
    _ = @import("cli_serve.zig");
    _ = @import("completions.zig");
    _ = @import("downloads.zig");
    _ = @import("gemini_api.zig");
    _ = @import("generation_stream.zig");
    _ = @import("http_conn_test.zig");
    _ = @import("http_head.zig");
    _ = @import("launch.zig");
    _ = @import("loop_download.zig");
    _ = @import("main.zig");
    _ = @import("metrics.zig");
    _ = @import("model_settings.zig");
    _ = @import("models_api.zig");
    _ = @import("repack.zig");
    _ = @import("request_admission.zig");
    _ = @import("request_ingress.zig");
    _ = @import("request_media.zig");
    _ = @import("request_policy.zig");
    _ = @import("responses.zig");
    _ = @import("responses_api.zig");
    _ = @import("server.zig");
    _ = @import("server_test.zig");
    _ = @import("settings_api.zig");
    _ = @import("sleep_inhibit.zig");
    _ = @import("status.zig");
    _ = @import("stream_pump.zig");
    _ = @import("version.zig");
    _ = @import("vision_queue.zig");
}
