// Host-tier test root (MLX-free, engine-dep-free): MCP board, stdio, SSE, HTTP server/client, and worker pool.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-mcp)

pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");

comptime {
    _ = @import("test_note.zig");
}

test {
    _ = @import("mcp/board_test.zig");
    _ = @import("mcp/namer.zig");
    _ = @import("mcp/http_client.zig");
    _ = @import("mcp/http_server_test.zig");
    _ = @import("mcp/worker_types.zig");
    _ = @import("mcp/compactor.zig");
    _ = @import("mcp/sse_client.zig");
    _ = @import("mcp/worker_tools.zig");
    _ = @import("mcp/native_worker_test.zig");
    _ = @import("mcp/worker_pool_test.zig");
    _ = @import("mcp/stdio_test.zig");
    _ = @import("mcp/worker_log.zig");
    _ = @import("mcp/external_workers.zig");
}
