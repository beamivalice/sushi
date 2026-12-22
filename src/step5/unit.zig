//! Step-5 (`step5_vl` / `step5`) standalone parallel compilation unit (`step5.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_step5` and `sushi_arch_chat_vtable_step5` for thin link roots
//! (`exe.zig`).
pub const sushi_unit = .step5;

const chat_vtable = @import("../arch/chat_vtable.zig");
const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");
const chat_mod = @import("step5_chat.zig");

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.step5, arch_mod, &.{});
const arch_chat_vtable: chat_vtable.ChatVTable = chat_vtable.build(.step5, chat_mod);

fn archVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_vtable);
}

fn chatVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_chat_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_step5", .visibility = .hidden });
    @export(&chatVtable, .{ .name = "sushi_arch_chat_vtable_step5", .visibility = .hidden });
}
