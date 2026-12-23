//! Monolithic (`-Dunits=false`) dynamic library root for `libsushi_engine.dylib`.
//! Wires per-build `engine_digest`, `metallib_resolve`, `shared_all`, and static `arch/registry`
//! exports, keeping `src/engine_dylib.zig` (imported by `host.o`) free of `src/arch/registry.zig`.
const dylib = @import("engine_dylib.zig");

pub const tensor = dylib.tensor;
pub const io_util = dylib.io_util;
pub const log = dylib.log;
pub const unit_split = dylib.unit_split;
pub const unit_call = dylib.unit_call;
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
pub const std_options = dylib.std_options;
pub const table = dylib.table;

comptime {
    @import("engine_digest_root.zig").exportRoot(@This(), @import("version_options").git_sha);
    @import("metallib_resolve_root.zig").exportRoot(@This());
    @import("arch/registry.zig").exportRoot(@This());
    _ = table;
}
