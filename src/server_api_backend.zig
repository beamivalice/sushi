//! Direct local HTTP/WebUI API backend used inside `server_api.o`, monolithic (`-Dunits=false`),
//! and server/core test builds. Never attached to `host_http.o` under `-Dunits=true` so edits to
//! HTTP/WebUI handlers never invalidate `host_http.o`'s Zig build cache.
pub const settings_api = @import("settings_api.zig");
pub const responses_api = @import("responses_api.zig");
pub const models_api = @import("models_api.zig");
pub const chat_completions = @import("chat_completions.zig");
pub const anthropic = @import("anthropic.zig");
pub const gemini_api = @import("gemini_api.zig");
pub const webui = @import("webui.zig");
