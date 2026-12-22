//! Qwen4 (`qwen4_exp` / `qwen4_moe`) standalone parallel compilation unit (`qwen4.o`) under `-Dunits=true`.
//!
//! Exports `sushi_arch_vtable_qwen4` and `sushi_arch_chat_vtable_qwen4` for thin link roots
//! (`exe.zig`, `bento_main.zig`, `engine_dylib_root.zig`).
pub const sushi_unit = .qwen4;

const shared_cell = @import("../shared_cell.zig");
const chat_vtable = @import("../arch/chat_vtable.zig");
const vtable = @import("../arch/vtable.zig");
const vtable_builder = @import("../arch/vtable_builder.zig");
const arch_mod = @import("arch.zig");
const chat_mod = @import("qwen4_chat.zig");
const loop_catalog = &@import("qwen4_loop.zig").catalog_entries;

const qwen4_cells = .{
    @import("qwen4_plan_exec.zig").dry_logits_cap_cell,
};

const arch_vtable: vtable.ArchVTable = vtable_builder.build(.qwen4, arch_mod, loop_catalog);
const arch_chat_vtable: chat_vtable.ChatVTable = chat_vtable.build(.qwen4, chat_mod);

fn archVtable() callconv(.c) *const anyopaque {
    shared_cell.keepAll(qwen4_cells);
    return @ptrCast(&arch_vtable);
}

fn chatVtable() callconv(.c) *const anyopaque {
    return @ptrCast(&arch_chat_vtable);
}

comptime {
    @export(&archVtable, .{ .name = "sushi_arch_vtable_qwen4", .visibility = .hidden });
    @export(&chatVtable, .{ .name = "sushi_arch_chat_vtable_qwen4", .visibility = .hidden });
}
