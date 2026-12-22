//! HTTP/WebUI API handlers compilation unit (`server_api.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host_http.o`, `host_cli_ops.o`, `mcp.o`, `engine.o`, `engram.o`,
//! `media.o`, `cooler.o`, `trellis.o`, per-arch `.o` units, and `bento*.o`. Owns `src/settings_api.zig`,
//! `src/responses_api.zig`, `src/models_api.zig`, `src/chat_completions.zig`,
//! `src/anthropic.zig`, `src/gemini_api.zig`, and `src/webui.zig` (plus `webui_generated`),
//! exporting hidden C-ABI `sushi_server_api_*` symbols consumed by `host_http.o` via `src/exe.zig`.
pub const sushi_unit = .server_api;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const server_api_backend = @import("server_api_backend.zig");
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
    @import("server_api_exports.zig").exportAll();
}
