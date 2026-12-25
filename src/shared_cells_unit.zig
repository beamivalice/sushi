//! Standalone leaf shared-cells compilation unit (`shared_cells.o`) under `-Dunits=true`.
//!
//! Owns ONLY pure cross-cutting leaf `SharedOwned(.shared_cells, ...)` cells (`err_name`, `log`,
//! `device`, `chip`, `wired_pin`, `fill_marks`, `io_util`, `kv_offload/types`, `billing/ledger`,
//! `cache_stats`, `expert_stats`, `load_clock`, `setting_source`, `ssd_io_governor`, `status`,
//! `forward_refusal`) plus the single process-wide `err_name.OwnerKnownLookup` table.
//! Imports ZERO `tensor.zig`, `metal.zig`, `trellis/`, `scheduler/`, `server.zig`, `engram.zig`,
//! or concrete architectures (`<= 20` files, `MaxSCC = 1`), and links into `sushi`, `bento`,
//! and `libsushi_engine.dylib`.
pub const sushi_unit = .shared_cells;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);
pub const unit_split = @import("unit_split.zig");

const shared_cell = @import("shared_cell.zig");
const err_name = @import("err_name.zig");
const log = @import("log.zig");
const device = @import("sushi_device");
const chip = @import("chip.zig");
const wired_pin = @import("wired_pin.zig");
const fill_marks = @import("fill_marks.zig");
const io_util = @import("io_util.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const billing_ledger = @import("billing/ledger.zig");
const cache_stats = @import("cache_stats.zig");
const expert_stats = @import("expert_stats.zig");
const load_clock = @import("load_clock.zig");
const setting_source = @import("setting_source.zig");
const ssd_io_governor = @import("ssd_io_governor.zig");
const status = @import("status.zig");
const forward_refusal = @import("forward_refusal.zig");
const arch_vtable_cell = @import("arch/vtable_cell.zig");
const runtime_cells = @import("runtime_cells.zig");
const kernel_cells = @import("kernel_cells.zig");
const test_seam_cells = @import("test_seam_cells.zig");

pub const cells = .{
    err_name.last_tls,
    log.state_cell,
    device.state_cell,
    chip.state_cell,
    wired_pin.state_cell,
    fill_marks.state_cell,
    io_util.call_id_seq_cell,
    kv_offload_types.slab_bytes_cell,
    kv_offload_types.next_live_instance_id_cell,
    billing_ledger.unseen_total_cell,
    billing_ledger.held_budget_total_cell,
    cache_stats.state_cell,
    expert_stats.state_cell,
    load_clock.state_cell,
    setting_source.config_overrides_cell,
    ssd_io_governor.global_governor_cell,
    status.state_cell,
    forward_refusal.last_tls,
    arch_vtable_cell.arch_raw_cell,
    arch_vtable_cell.prefix_raw_cell,
    arch_vtable_cell.arch_table_ptr_cell,
    arch_vtable_cell.prefix_table_cell,
} ++ runtime_cells.cells ++ kernel_cells.cells ++
    (if (@import("build_options").test_seams) .{ test_seam_cells.state_cell, test_seam_cells.on_started_tls } else .{});

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(cells);
    arch_vtable_cell.keepRegisterRaw();
    err_name.keepLookup();
}

comptime {
    shared_cell.validateRegistry(cells);
    for (cells) |Cell| {
        _ = &Cell.keep;
    }
    if (@import("build_options").test_seams) test_seam_cells.exportTrellisPolicySeams();
    _ = &arch_vtable_cell.keepRegisterRaw;
    err_name.exportLookup();
    _ = &err_name.keepLookup;
    @export(&keepShared, .{ .name = "sushi_shared_cells_keep", .visibility = .hidden });
}
