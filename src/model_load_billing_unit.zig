//! Model-loading, lifecycle, memory-bill, and static-billing compilation unit
//! (`model_load_billing.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `scheduler.o`, `trunk_kld.o`, `host.o`, `server_api.o`,
//! `text_chat.o`, `engram.o`, `media.o`, `cooler.o`, `trellis.o`, per-arch `.o` units, and `bento*.o`.
//! Owns `model_load.zig`, `model_load/*`, `scheduler/model_lifecycle.zig`, `billing/*`,
//! `memory_bill.zig`, `arch/memory_bill.zig`, `model_{registry,settings,discovery}.zig`, and
//! `settings_resolve.zig`, exporting hidden C-ABI `sushi_mlb_*` symbols.
pub const sushi_unit = .model_load_billing;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const scheduler_backend = struct {};
pub const trunk_kld_backend = struct {};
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
    @import("model_load_billing_exports.zig").exportAll();
}
