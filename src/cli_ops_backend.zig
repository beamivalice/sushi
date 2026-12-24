//! Direct local `host_cli_ops` backend used inside `host_cli_ops.o`, monolithic (`-Dunits=false`),
//! and test builds. Never attached to `host_http.o`, `server_api.o`, `mcp.o`, or `engine.o`
//! under `-Dunits=true` so CLI/REPL/downloads/bench/launch/repack code stays strictly isolated
//! inside `host_cli_ops.o`.
pub const cli = @import("cli.zig");
pub const launch = @import("launch.zig");
pub const repack = @import("repack.zig");
pub const bench = @import("bench.zig");
pub const web_tools = @import("web_tools.zig");
pub const downloads = @import("downloads.zig");
