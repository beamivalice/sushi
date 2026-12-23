//! Direct local HTTP inference-API backend used inside `server_api_infer.o`, monolithic
//! (`-Dunits=false`), and server/core test builds. Never attached to `host_http.o` or
//! `server_api_admin.o` under `-Dunits=true`.
pub const responses_api = @import("responses_api.zig");
pub const chat_completions = @import("chat_completions.zig");
pub const completions = @import("completions.zig");
pub const anthropic = @import("anthropic.zig");
pub const gemini_api = @import("gemini_api.zig");
pub const generation_stream = @import("generation_stream.zig");
