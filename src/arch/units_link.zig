//! Thin cross-unit architecture vtable linker for `-Dunits=true` link roots
//! (`src/exe.zig`, `src/engine_dylib_root.zig`, `src/bento_link_host.zig`).
//!
//! Imports ZERO architecture source files: derives the registered architecture list from
//! `src/arch/meta.zig` and calls each selected unit's `sushi_arch_vtable_<arch>` /
//! `sushi_arch_chat_vtable_<arch>` C-ABI accessor.
const meta = @import("meta.zig");

extern fn sushi_arch_vtable_register_raw(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void;
extern fn sushi_arch_chat_vtable_register_raw(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void;
extern fn sushi_arch_prefix_vtable_register_raw(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void;

/// Exports `sushi_arch_register_all`, `sushi_arch_register_chat_all`, and
/// `sushi_arch_register_prefix_all` for the architectures selected in `wanted`
/// (empty slice = all registered architectures).
/// Only references `extern` symbols for selected architectures so unlinked `.o` units are never required.
pub fn exportFor(comptime wanted: []const []const u8) void {
    const Impl = struct {
        fn registerAllC() callconv(.c) void {
            var ptrs: [meta.registered_names.len]*const anyopaque = undefined;
            var n: usize = 0;
            inline for (meta.registered_names) |name| {
                if (comptime meta.selected(wanted, name)) {
                    const getter = @extern(*const fn () callconv(.c) *const anyopaque, .{
                        .name = "sushi_arch_vtable_" ++ name,
                    });
                    ptrs[n] = getter();
                    n += 1;
                }
            }
            sushi_arch_vtable_register_raw(&ptrs, n);
        }

        fn registerChatAllC() callconv(.c) void {
            var ptrs: [meta.registered_names.len]*const anyopaque = undefined;
            var n: usize = 0;
            inline for (meta.registered_names) |name| {
                if (comptime meta.selected(wanted, name)) {
                    const getter = @extern(*const fn () callconv(.c) *const anyopaque, .{
                        .name = "sushi_arch_chat_vtable_" ++ name,
                    });
                    ptrs[n] = getter();
                    n += 1;
                }
            }
            sushi_arch_chat_vtable_register_raw(&ptrs, n);
        }

        fn registerPrefixAllC() callconv(.c) void {
            var ptrs: [meta.registered_names.len]*const anyopaque = undefined;
            var n: usize = 0;
            inline for (meta.registered_names) |name| {
                if (comptime meta.selected(wanted, name)) {
                    const getter = @extern(*const fn () callconv(.c) *const anyopaque, .{
                        .name = "sushi_arch_prefix_vtable_" ++ name,
                    });
                    ptrs[n] = getter();
                    n += 1;
                }
            }
            sushi_arch_prefix_vtable_register_raw(&ptrs, n);
        }
    };
    comptime {
        @export(&Impl.registerAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
        @export(&Impl.registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
        @export(&Impl.registerPrefixAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
    }
}
