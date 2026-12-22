//! Arch-agnostic engine compilation unit (`engine.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `cooler.o`, `exl3.o`, per-arch `.o` units, and `bento.o`.
//! Owns the continuous-batching scheduler, model loader, prefix cache / SSD disk tier, billing,
//! trunk, KV offload, expert streaming, MTP/drafter orchestration, KLD, offline runner, and TP
//! runtime, exporting hidden C-ABI `sushi_engine_*` symbols consumed by `host.o`.
pub const sushi_unit = .engine;

// What `sushi_trellis` reads from its `tensor_host` root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const engine_backend = @import("engine_backend.zig");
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
const disk_write_stats = @import("disk_write_stats.zig");
const chat = @import("chat.zig");
const reply_tags = @import("reply_tags.zig");

const engine_cells = .{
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
    disk_write_stats.state_cell,
    chat.state_cell,
    chat.refusal_tls,
    reply_tags.work_tls,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(engine_cells);
}

comptime {
    shared_cell.validateRegistry(engine_cells);
    for (engine_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_engine_keep_shared", .visibility = .hidden });
    @import("engine_exports.zig").exportAll();
}
