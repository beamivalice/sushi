//! Direct local `mcp` backend used inside `mcp.o`, monolithic (`-Dunits=false`),
//! and test builds. Never attached to `host_http.o`, `host_cli_ops.o`, `server_api.o`,
//! or `engine.o` under `-Dunits=true` so all 13 `src/mcp/*` files stay strictly isolated
//! inside `mcp.o`.
pub const stdio = @import("mcp/stdio.zig");
pub const http_server = @import("mcp/http_server.zig");
