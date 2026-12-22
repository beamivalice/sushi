//! Pure type-only leaf shared across `host_http.o` (`cli_dispatch`, `cli_serve`, `server`)
//! and `host_cli_ops.o` (`cli`, `bench`, `launch`, `repack`, `downloads`, `web_tools`).
//!
//! Deliberately imports ZERO `host_cli_ops` implementation files so `host_http.o` never
//! pulls them into its Zig `@import` closure.
const http_conn = @import("http_conn.zig");
const folder_identity = @import("folder_identity.zig");
const cli_parse = @import("cli_parse.zig");

pub const Conn = http_conn.Conn;
pub const FolderId = folder_identity.FolderId;
pub const PullArgs = cli_parse.PullArgs;
pub const ListOptions = cli_parse.ListOptions;
pub const EnsureModelOptions = cli_parse.EnsureModelOptions;
pub const ReplOptions = cli_parse.ReplOptions;

/// Type-erased handle to `*bench.InProcess` owned by `host_cli_ops.o`.
pub const BenchInProcessOpaque = opaque {};
