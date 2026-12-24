//! Runtime-free mapping from `arch/meta.Tag` to each architecture's pure MSL metallib catalog
//! (`src/<arch>/metallib.zig`). Imported by `src/metallib_catalog.zig` so `gen-metallib` never
//! touches `src/arch/registry.zig` or any runtime `src/<arch>/arch.zig`.
const meta = @import("meta.zig");

pub const Tag = meta.Tag;

const tables = struct {
    pub const dsv41 = struct { pub const metallib = @import("../dsv41/metallib.zig"); }; // arch:dsv41
    pub const qwen4 = struct { pub const metallib = @import("../qwen4/metallib.zig"); }; // arch:qwen4
    pub const step5 = struct { pub const metallib = @import("../step5/metallib.zig"); }; // arch:step5
    pub const mistral5 = struct { pub const metallib = @import("../mistral5/metallib.zig"); }; // arch:mistral5
    pub const glimmer = struct { pub const metallib = @import("../glimmer/metallib.zig"); }; // arch:glimmer
};

pub fn hasMetallib(comptime tag: Tag) bool {
    return @hasDecl(tables, @tagName(tag)) and @hasDecl(@field(tables, @tagName(tag)), "metallib");
}

pub fn Metallib(comptime tag: Tag) type {
    return @field(tables, @tagName(tag)).metallib;
}
