//! DeepSeek-V4.1 (`deepseek_v41`) standalone parallel compilation unit (`dsv41.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_dsv41` and `sushi_arch_chat_vtable_dsv41` for thin link roots
//! (`exe.zig`, `bento_main.zig`, `engine_dylib_root.zig`).
pub const sushi_unit = .dsv41;

const shared_cell = @import("../shared_cell.zig");
const chat_vtable = @import("../arch/chat_vtable.zig");
const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");
const chat_mod = @import("dsv41_chat.zig");
const loop_catalog = &@import("dsv41_loop.zig").catalog_entries;

const dsv41_cells = .{
    @import("dsv41_model.zig").state_ids_cell,
    @import("dsv41_model.zig").dry_skip_greedy_choose_tls,
    @import("dsv41_projection.zig").spans_tls,
    @import("dsv41_store.zig").state_cell,
    @import("dsv41_mla.zig").state_cell,
    @import("dsv41_moe.zig").state_cell,
    @import("dsv41_weights.zig").state_cell,
    @import("dsv41_kernels.zig").state_cell,
    @import("dsv41_plan.zig").state_cell,
};

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.dsv41, arch_mod, loop_catalog);
const arch_chat_vtable: chat_vtable.ChatVTable = chat_vtable.build(.dsv41, chat_mod);

fn archVtable() callconv(.c) *const anyopaque {
    shared_cell.keepAll(dsv41_cells);
    return @ptrCast(&arch_vtable);
}

fn chatVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_chat_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_dsv41", .visibility = .hidden });
    @export(&chatVtable, .{ .name = "sushi_arch_chat_vtable_dsv41", .visibility = .hidden });
}
