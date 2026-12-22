//! Direct local Host HTTP backend used inside `host_http.o`, monolithic (`-Dunits=false`),
//! and test builds. Never attached to `server_api.o`, `host_cli_ops.o`, or `mcp.o` under
//! `-Dunits=true` so `src/update.zig`, `src/pack_update.zig`, `src/loop_download.zig`,
//! `src/completions.zig`, and `src/http_client_bridge.zig` (and `std.crypto.tls` + host
//! background threads/globals) stay strictly private to `host_http.o`.
pub const update = @import("update.zig");
pub const pack_update = @import("pack_update.zig");
pub const loop_download = @import("loop_download.zig");
pub const completions = @import("completions.zig");
pub const http_client_bridge = @import("http_client_bridge.zig");
