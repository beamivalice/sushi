//! HTTP inference-API handlers compilation unit (`server_api_infer.o`) under `-Dunits=true`.
//!
//! Owns `src/chat_completions.zig`, `src/responses_api.zig`, `src/responses.zig`,
//! `src/anthropic.zig`, `src/gemini_api.zig`, `src/completions.zig`,
//! `src/generation_stream.zig`, `src/stream_pump.zig`, `src/reply_pump.zig`,
//! `src/request_ingress.zig`, and `src/request_fields.zig`.
//! Exports hidden C-ABI `sushi_server_api_infer_*` symbols consumed by `host_http.o` and
//! `host_cli_ops.o` via `src/exe.zig`. Omitted from `libsushi_engine.dylib`.
pub const sushi_unit = .server_api_infer;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const server_api_infer_backend = @import("server_api_infer_backend.zig");
pub const server_api_admin_backend = struct {};
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const text_chat_backend = struct {};
pub const media_backend = struct {};
pub const engram_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const arch_registry_test = struct {};

comptime {
    @import("server_api_infer_exports.zig").exportAll();
}
