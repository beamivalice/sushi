//! The root of an offline tool an arch folder declares (`build_roots.zon` `.tools`, `tools` in its `arch.zig`). A tool
//! lives in its arch's folder and reaches the engine by relative path, which Zig allows only from a root file in `src/`;
//! this file is that root. It carries what the shared modules read from their root (`tensor_host`) and runs the tool the
//! build option names.
const std = @import("std");
const registry = @import("arch/registry.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const server_api_infer_backend = @import("server_api_infer_backend.zig");
pub const server_api_admin_backend = @import("server_api_admin_backend.zig");
pub const host_backend = @import("host_net_tls_backend.zig");
pub const cli_ops_backend = @import("cli_ops_backend.zig");
pub const mcp_backend = @import("mcp_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");

comptime {
    @import("engine_digest_root.zig").exportRoot(@This(), "");
    @import("metallib_resolve_root.zig").exportRoot(@This());
    @import("arch/registry.zig").exportRoot(@This());
}

pub const main = blk: {
    const name = @import("build_options").tool;
    for (std.meta.tags(registry.Tag)) |t| {
        const M = registry.Mod(t);
        if (@hasDecl(M, "tools") and @hasDecl(M.tools, name)) break :blk @field(M.tools, name).main;
    }
    @compileError("no enabled arch builds the tool " ++ name);
};
