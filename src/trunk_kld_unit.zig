//! Trunk, model weights, safetensors, imatrix, hidden-capture, and KLD CLI compilation unit
//! (`trunk_kld.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `scheduler.o`, `model_load_billing.o`, `host.o`, `server_api.o`,
//! `text_chat.o`, `engram.o`, `media.o`, `cooler.o`, `trellis.o`, per-arch `.o` units, and `bento*.o`.
//! Exports hidden C-ABI `sushi_trunk_kld_*` symbols consumed by non-arch/non-bento units.
pub const sushi_unit = .trunk_kld;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const engine_backend = struct {};
pub const text_chat_backend = struct {};
pub const server_api_infer_backend = struct {};
pub const server_api_admin_backend = struct {};
pub const media_backend = struct {};
pub const engram_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const arch_registry_test = struct {};

comptime {
    @import("trunk_kld_exports.zig").exportAll();
}
