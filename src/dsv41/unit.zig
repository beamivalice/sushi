//! DeepSeek-V4.1 (`deepseek_v41`) standalone parallel compilation unit (`dsv41.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_dsv41` for thin link roots (`exe.zig`, `bento_main.zig`,
//! `engine_dylib_root.zig`); `sushi_arch_chat_vtable_dsv41` is exported by `text_chat.o`.
pub const sushi_unit = .dsv41;

const shared_cell = @import("../shared_cell.zig");
const prefix_vtable = @import("../arch/prefix_vtable.zig");
const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");
const loop_catalog = &@import("dsv41_loop.zig").catalog_entries;

const dsv41_cells = .{
    @import("dsv41_plan.zig").state_cell,
};

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.dsv41, arch_mod, loop_catalog);
const arch_prefix_vtable: prefix_vtable.PrefixEntry = vtable.prefixEntryOf(&arch_vtable);

fn archVtable() callconv(.c) *const anyopaque {
    shared_cell.keepAll(dsv41_cells);
    return @ptrCast(&arch_vtable);
}

fn prefixVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_prefix_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_dsv41", .visibility = .hidden });
    @export(&prefixVtable, .{ .name = "sushi_arch_prefix_vtable_dsv41", .visibility = .hidden });
}
