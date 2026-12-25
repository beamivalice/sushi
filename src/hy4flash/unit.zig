//! Hy4.1-Flash (`hy_v4_flash`) standalone parallel compilation unit (`hy4flash.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_hy4flash` and `sushi_arch_prefix_vtable_hy4flash` for thin link roots;
//! `sushi_arch_chat_vtable_hy4flash` is exported by `text_chat.o`.
pub const sushi_unit = .hy4flash;

const prefix_vtable = @import("../arch/prefix_vtable.zig");
const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.hy4flash, arch_mod, &.{});
const arch_prefix_vtable: prefix_vtable.PrefixEntry = vtable.prefixEntryOf(&arch_vtable);

fn archVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_vtable);
}

fn prefixVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_prefix_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_hy4flash", .visibility = .hidden });
    @export(&prefixVtable, .{ .name = "sushi_arch_prefix_vtable_hy4flash", .visibility = .hidden });
}
