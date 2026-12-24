//! Runtime-free chat-only architecture registration file (for `test-host-text`).
//!
//! Imports ONLY `std`, `meta.zig`, `chat_vtable.zig`, and each enabled architecture's
//! MLX-free `<arch>_chat.zig` face — NEVER `src/<arch>/arch.zig` or `src/arch/registry.zig`.
//!
//! Dropping an architecture deletes `src/<arch>/` and its `// arch:<name>` lines here,
//! in `src/arch/meta.zig`, `src/arch/registry.zig`, and `src/arch/metallib_registry.zig`
//! (`tests/test_arch_drop.sh`).
const std = @import("std");
const meta = @import("meta.zig");
const chat_vtable = @import("chat_vtable.zig");

const archs = struct {
    pub const dsv41 = struct { const chat = @import("../dsv41/dsv41_chat.zig"); }; // arch:dsv41
    pub const qwen4 = struct { const chat = @import("../qwen4/qwen4_chat.zig"); }; // arch:qwen4
    pub const step5 = struct { const chat = @import("../step5/step5_chat.zig"); }; // arch:step5
    pub const mistral5 = struct { const chat = @import("../mistral5/mistral5_chat.zig"); }; // arch:mistral5
    pub const glimmer = struct { const chat = @import("../glimmer/glimmer_chat.zig"); }; // arch:glimmer
};

pub const Tag = meta.Tag;

/// The arch's MLX-free chat face (`<arch>_chat.zig`).
pub fn Chat(comptime tag: Tag) type {
    return @field(archs, @tagName(tag)).chat;
}

/// Committed test fixtures of the arch named `name`, or `struct {}` when omitted.
pub fn Fixtures(comptime name: []const u8) type {
    if (comptime !@hasField(Tag, name)) return struct {};
    const face = Chat(@field(Tag, name));
    return if (@hasDecl(face, "fixtures")) face.fixtures else struct {};
}

fn chatVtableFor(comptime tag: Tag) *const chat_vtable.ChatVTable {
    const Holder = struct {
        const entry: chat_vtable.ChatVTable = chat_vtable.build(tag, Chat(tag));
    };
    return &Holder.entry;
}

fn registerChatAll() void {
    const all_chat_vtables = comptime blk: {
        const tags = std.meta.tags(Tag);
        var out: [tags.len]*const chat_vtable.ChatVTable = undefined;
        for (tags, &out) |t, *dst| {
            dst.* = chatVtableFor(t);
        }
        break :blk out;
    };
    chat_vtable.registerAll(&all_chat_vtables);
}

fn registerChatAllC() callconv(.c) void {
    registerChatAll();
}

/// Exports ONLY `sushi_arch_register_chat_all` (100% MLX-free, for `test-host-text`).
pub fn exportChatAlways() void {
    comptime {
        @export(&registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
    }
}

/// Exports per-architecture `sushi_arch_chat_vtable_<arch>` C-ABI accessors from `text_chat.o`
/// so per-arch `.o` units (`dsv41`, `qwen4`, `step5`, `mistral5`) never import `<arch>_chat.zig`.
pub fn exportChatVtables() void {
    comptime {
        for (std.meta.tags(Tag)) |t| {
            const Holder = struct {
                fn get() callconv(.c) *const anyopaque {
                    return @ptrCast(chatVtableFor(t));
                }
            };
            @export(&Holder.get, .{ .name = "sushi_arch_chat_vtable_" ++ @tagName(t), .visibility = .hidden });
        }
    }
}
