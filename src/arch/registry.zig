//! Thin link-root / test-root architecture registration file.
//!
//! The ONE file outside `src/<arch>/` that names enabled architecture runtime modules.
//! Builds each enabled architecture's `*const ArchVTable` via `vtable_builder.build(...)`
//! and exports `sushi_arch_register_all` so `src/arch/vtable.zig` auto-registers all
//! enabled architectures at startup or on first lookup in every executable and test binary.
//!
//! Dropping an architecture deletes `src/<arch>/` and its `// arch:<name>` lines here,
//! in `src/arch/meta.zig`, and in `src/arch/metallib_registry.zig` (`tests/test_arch_drop.sh`).
//! No test lives here: the tests are in `registry_test.zig`.
const std = @import("std");
const meta = @import("meta.zig");
const chat_vtable = @import("chat_vtable.zig");
const vtable = @import("vtable.zig");
const vtable_builder = @import("vtable_builder.zig");
const loop_spec = @import("../loop_spec.zig");
const unit_split = @import("../unit_split.zig");

const archs = struct {
    pub const dsv41 = struct { const name = "dsv41"; pub const mod = @import("../dsv41/arch.zig"); pub const forward_exports = @import("../dsv41/forward_exports.zig"); pub const kld_aux_exports = @import("../dsv41/kld_aux_exports.zig"); pub const host_policy_exports = @import("../dsv41/forward_host_policy_exports.zig"); const chat = @import("../dsv41/dsv41_chat.zig"); const ubench = @import("../dsv41/ubench.zig"); pub const loop_catalog = @import("../dsv41/dsv41_loop.zig").catalog_entries; }; // arch:dsv41
    pub const qwen4 = struct { const name = "qwen4"; pub const mod = @import("../qwen4/arch.zig"); pub const forward_exports = @import("../qwen4/forward_exports.zig"); pub const attn_exports = @import("../qwen4/attn_exports.zig"); pub const host_policy_exports = @import("../qwen4/forward_host_policy_exports.zig"); pub const attn_host_policy_exports = @import("../qwen4/attn_host_policy_exports.zig"); const chat = @import("../qwen4/qwen4_chat.zig"); const ubench = @import("../qwen4/ubench_qwen4.zig"); pub const loop_catalog = @import("../qwen4/qwen4_loop.zig").catalog_entries; }; // arch:qwen4
    pub const step5 = struct { const name = "step5"; pub const mod = @import("../step5/arch.zig"); pub const forward_exports = @import("../step5/forward_exports.zig"); pub const host_policy_exports = @import("../step5/forward_host_policy_exports.zig"); const chat = @import("../step5/step5_chat.zig"); const ubench = @import("../step5/ubench.zig"); pub const config = @import("../step5/step5_config.zig"); pub const census = @import("../step5/step5_census.zig"); }; // arch:step5
    pub const mistral5 = struct { const name = "mistral5"; pub const mod = @import("../mistral5/arch.zig"); pub const forward_exports = @import("../mistral5/forward_exports.zig"); pub const host_policy_exports = @import("../mistral5/forward_host_policy_exports.zig"); const chat = @import("../mistral5/mistral5_chat.zig"); pub const config = @import("../mistral5/mistral5_config.zig"); }; // arch:mistral5
    pub const glimmer = struct { const name = "glimmer"; pub const mod = @import("../glimmer/arch.zig"); pub const forward_exports = @import("../glimmer/forward_exports.zig"); pub const host_policy_exports = @import("../glimmer/forward_host_policy_exports.zig"); const chat = @import("../glimmer/glimmer_chat.zig"); pub const config = @import("../glimmer/glimmer_config.zig"); }; // arch:glimmer
};

pub const registered_names = meta.registered_names;
pub const registered_seam_terms = meta.registered_seam_terms;
pub const selected = meta.selected;
pub const Tag = meta.Tag;
pub const gateRank = meta.gateRank;
pub const ofModelType = meta.ofModelType;
pub const served_model_types = meta.served_model_types;
pub const guest_model_types = meta.guest_model_types;
pub const registered_model_types = meta.registered_model_types;
pub const lineModelTypes = meta.lineModelTypes;

/// The arch module behind a tag (for link roots & tests only).
pub fn Mod(comptime tag: Tag) type {
    return @field(archs, @tagName(tag)).mod;
}

/// The ubench module behind a tag (`sushi-ubench` link root only), or `struct {}` if none.
pub fn Ubench(comptime tag: Tag) type {
    const A = @field(archs, @tagName(tag));
    return if (@hasDecl(A, "ubench")) A.ubench else struct {};
}

/// Pure-host decl from a registered arch (even when omitted from `Tag`), or `struct {}` when dropped.
pub fn RegisteredDecl(comptime arch_name: []const u8, comptime decl: []const u8) type {
    if (@hasDecl(archs, arch_name)) {
        const A = @field(archs, arch_name);
        if (@hasDecl(A, decl)) return @field(A, decl);
    }
    return struct {};
}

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

fn loopCatalogOf(comptime tag: Tag) []const loop_spec.CatalogEntry {
    const A = @field(archs, @tagName(tag));
    return if (@hasDecl(A, "loop_catalog")) &A.loop_catalog else &.{};
}

/// Official `sliderforthewin` Hugging Face loop adapters for every enabled loop-capable architecture.
pub const loop_catalog: []const loop_spec.CatalogEntry = blk: {
    var out: []const loop_spec.CatalogEntry = &.{};
    for (std.meta.tags(Tag)) |t| {
        const A = @field(archs, @tagName(t));
        if (@hasDecl(A, "loop_catalog")) out = out ++ &A.loop_catalog;
    }
    break :blk out;
};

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

fn exportArchHostPolicyAll() void {
    comptime {
        for (std.meta.tags(Tag)) |t| {
            const A = @field(archs, @tagName(t));
            if (@hasDecl(A, "host_policy_exports")) A.host_policy_exports.exportAll();
            if (@hasDecl(A, "attn_host_policy_exports")) A.attn_host_policy_exports.exportAll();
        }
    }
}

fn exportArchForwardAll() void {
    comptime {
        for (std.meta.tags(Tag)) |t| {
            const A = @field(archs, @tagName(t));
            if (@hasDecl(A, "forward_exports")) A.forward_exports.exportAll();
            if (@hasDecl(A, "attn_exports")) A.attn_exports.exportAll();
            if (@hasDecl(A, "kld_aux_exports")) A.kld_aux_exports.exportAll();
        }
    }
}

fn vtableFor(comptime tag: Tag) *const vtable.ArchVTable {
    const Holder = struct {
        const entry: vtable.ArchVTable = vtable_builder.build(tag, Mod(tag), loopCatalogOf(tag));
    };
    return &Holder.entry;
}

fn hostVtableFor(comptime tag: Tag) *const vtable.ArchVTable {
    const Holder = struct {
        const entry: vtable.ArchVTable = vtable_builder.buildHost(tag, Mod(tag), loopCatalogOf(tag));
    };
    return &Holder.entry;
}

fn registerHostAll() void {
    const all_vtables = comptime blk: {
        const tags = std.meta.tags(Tag);
        var out: [tags.len]*const vtable.ArchVTable = undefined;
        for (tags, &out) |t, *dst| {
            dst.* = hostVtableFor(t);
        }
        break :blk out;
    };
    registerChatAll();
    vtable.registerAll(&all_vtables);
}

fn registerHostAllC() callconv(.c) void {
    registerHostAll();
}

extern fn sushi_arch_chat_vtable_register_raw(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void;

fn registerChatAllExternC() callconv(.c) void {
    var ptrs: [meta.enabled.len]*const anyopaque = undefined;
    var n: usize = 0;
    inline for (comptime std.meta.tags(Tag)) |t| {
        const getter = @extern(*const fn () callconv(.c) *const anyopaque, .{
            .name = "sushi_arch_chat_vtable_" ++ @tagName(t),
        });
        ptrs[n] = getter();
        n += 1;
    }
    sushi_arch_chat_vtable_register_raw(&ptrs, n);
}

fn registerHostOnlyAllC() callconv(.c) void {
    const all_vtables = comptime blk: {
        const tags = std.meta.tags(Tag);
        var out: [tags.len]*const vtable.ArchVTable = undefined;
        for (tags, &out) |t, *dst| {
            dst.* = hostVtableFor(t);
        }
        break :blk out;
    };
    registerChatAllExternC();
    vtable.registerAll(&all_vtables);
}

/// Exports CPU-only host `ArchVTable`s (no GPU forward/plan/drafter/offline codegen)
/// for MLX-free host test roots (`test-host-bills`, `test-host-core`).
/// When `text_chat_test.o` is linked (`unit_split.call_text_chat_extern`), chat vtables resolve
/// from `text_chat_test.o` instead of compiling `<arch>_chat.zig` locally.
pub fn exportHostAlways() void {
    comptime {
        exportArchHostPolicyAll();
        if (unit_split.call_text_chat_extern) {
            @export(&registerChatAllExternC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
            @export(&registerHostOnlyAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
            @export(&registerHostOnlyAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
        } else {
            @export(&registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
            @export(&registerHostAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
            @export(&registerHostAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
        }
    }
}

fn archUnitOf(comptime tag: Tag) unit_split.Unit {
    return @field(unit_split.Unit, @tagName(tag));
}

fn registerMixedTestAllC() callconv(.c) void {
    var vtables: [meta.enabled.len]*const vtable.ArchVTable = undefined;
    var n: usize = 0;
    inline for (comptime std.meta.tags(Tag)) |t| {
        if (comptime unit_split.isLocal(archUnitOf(t))) {
            vtables[n] = vtableFor(t);
        } else {
            const getter = @extern(*const fn () callconv(.c) *const anyopaque, .{
                .name = "sushi_arch_vtable_" ++ @tagName(t),
            });
            vtables[n] = @ptrCast(@alignCast(getter()));
        }
        n += 1;
    }
    if (comptime unit_split.call_text_chat_extern) {
        registerChatAllExternC();
    } else {
        registerChatAll();
    }
    vtable.registerAll(vtables[0..n]);
}

/// Exports `sushi_arch_register_all`, `sushi_arch_register_chat_all`, and
/// `sushi_arch_register_prefix_all` for `-Dunits=true` test binaries with selective local
/// architectures (`test-deepseek`, `test-qwen`, `test-step5`, `test-mistral5`): local
/// architectures build their `ArchVTable` and forward exports directly, while non-local
/// architectures resolve `sushi_arch_vtable_<arch>` from their precompiled `*_test.o` units,
/// and chat vtables resolve from `text_chat_test.o` when linked.
pub fn exportForTestUnits() void {
    comptime {
        for (std.meta.tags(Tag)) |t| {
            const A = @field(archs, @tagName(t));
            const fwd_name = @tagName(t) ++ "_forward";
            if (@hasDecl(A, "forward_exports") and @hasField(unit_split.Unit, fwd_name) and unit_split.isLocal(@field(unit_split.Unit, fwd_name))) {
                A.forward_exports.exportAll();
            }
            const attn_name = @tagName(t) ++ "_attn";
            if (@hasDecl(A, "attn_exports") and @hasField(unit_split.Unit, attn_name) and unit_split.isLocal(@field(unit_split.Unit, attn_name))) {
                A.attn_exports.exportAll();
            }
            const kld_aux_name = @tagName(t) ++ "_kld_aux";
            if (@hasDecl(A, "kld_aux_exports") and @hasField(unit_split.Unit, kld_aux_name) and unit_split.isLocal(@field(unit_split.Unit, kld_aux_name))) {
                A.kld_aux_exports.exportAll();
            }
        }
        if (unit_split.call_text_chat_extern) {
            @export(&registerChatAllExternC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
        } else {
            @export(&registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
        }
        @export(&registerMixedTestAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
        @export(&registerMixedTestAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
    }
}

/// Registers all enabled architecture vtables (and chat vtables) into the shared registry cells.
pub fn registerAll() void {
    const all_vtables = comptime blk: {
        const tags = std.meta.tags(Tag);
        var out: [tags.len]*const vtable.ArchVTable = undefined;
        for (tags, &out) |t, *dst| {
            dst.* = vtableFor(t);
        }
        break :blk out;
    };
    registerChatAll();
    vtable.registerAll(&all_vtables);
}

fn registerAllC() callconv(.c) void {
    registerAll();
}

/// Exports `sushi_arch_register_all` and `sushi_arch_register_chat_all` only when `Owner` is the root.
pub fn exportRoot(comptime Owner: type) void {
    if (@import("root") == Owner) {
        comptime {
            exportArchForwardAll();
            @export(&registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
            @export(&registerAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
            @export(&registerAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
        }
    }
}

/// Unconditionally exports `sushi_arch_register_all`, `sushi_arch_register_chat_all`, and `sushi_arch_register_prefix_all`.
pub fn exportAlways() void {
    comptime {
        exportArchForwardAll();
        @export(&registerChatAllC, .{ .name = "sushi_arch_register_chat_all", .visibility = .hidden });
        @export(&registerAllC, .{ .name = "sushi_arch_register_all", .visibility = .hidden });
        @export(&registerAllC, .{ .name = "sushi_arch_register_prefix_all", .visibility = .hidden });
    }
}
