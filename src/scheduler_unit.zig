//! Continuous-batching scheduler, generation, sampler, MTP/speculation, adaptive serving,
//! prefix-cache ops, and offline-runner compilation unit (`scheduler.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `model_load_billing.o`, `trunk_kld.o`, `host.o`, `server_api.o`,
//! `text_chat.o`, `engram.o`, `media.o`, `cooler.o`, `trellis.o`, per-arch `.o` units, and `bento*.o`.
//! Owns all `.scheduler` `SharedOwned` cells (retained via `sushi_scheduler_keep_shared`) and
//! exports hidden C-ABI `sushi_scheduler_*` symbols.
pub const sushi_unit = .scheduler;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const engine_backend = @import("engine_backend.zig");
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

const shared_cell = @import("shared_cell.zig");
const adaptive_config = @import("adaptive_config.zig");
const adaptive_serving = @import("adaptive_serving.zig");
const control_plane = @import("scheduler/control_plane.zig");
const prefill_driver = @import("scheduler/prefill_driver.zig");
const prefill_plan = @import("prefill_plan.zig");
const sleep_inhibit = @import("sleep_inhibit.zig");
const spec_stats = @import("spec_stats.zig");
const spec_types = @import("spec_types.zig");
const mtp_group_planner = @import("mtp_group_planner.zig");
const mtp_policy = @import("mtp_policy.zig");
const mtp_round = @import("mtp_round.zig");

const scheduler_cells = .{
    adaptive_config.active_profiles_cell,
    adaptive_serving.current_cell,
    control_plane.state_cell,
    prefill_driver.state_cell,
    prefill_plan.state_cell,
    sleep_inhibit.state_cell,
    spec_stats.state_cell,
    spec_types.state_cell,
    mtp_group_planner.state_cell,
    mtp_policy.state_cell,
    mtp_round.state_cell,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(scheduler_cells);
}

comptime {
    shared_cell.validateRegistry(scheduler_cells);
    for (scheduler_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_scheduler_keep_shared", .visibility = .hidden });
    @import("scheduler_exports.zig").exportAll();
}
