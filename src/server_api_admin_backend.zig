//! Direct local HTTP admin/WebUI API backend used inside `server_api_admin.o`, monolithic
//! (`-Dunits=false`), and server/core test builds. Never attached to `host_http.o` or
//! `server_api_infer.o` under `-Dunits=true`.
pub const settings_api = @import("settings_api.zig");
pub const models_api = @import("models_api.zig");
pub const webui = @import("webui.zig");
pub const prefix_cache_admin = @import("prefix_cache_admin.zig");
pub const admin_handlers = @import("server_admin_handlers.zig");
pub const model_discovery = @import("model_discovery.zig");
