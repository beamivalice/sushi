//! Step-5 (`step5_vl` / `step5`) standalone parallel compilation unit (`step5.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_step5` for thin link roots (`exe.zig`);
//! `sushi_arch_chat_vtable_step5` is exported by `text_chat.o`.
pub const sushi_unit = .step5;

const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.step5, arch_mod, &.{});

fn archVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_step5", .visibility = .hidden });
}
