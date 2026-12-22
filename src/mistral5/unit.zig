//! Mistral 5 (`mistral5` / `mistral_large5`) standalone parallel compilation unit (`mistral5.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_mistral5` for thin link roots (`exe.zig`);
//! `sushi_arch_chat_vtable_mistral5` is exported by `text_chat.o`.
pub const sushi_unit = .mistral5;

const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.mistral5, arch_mod, &.{});

fn archVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_mistral5", .visibility = .hidden });
}
