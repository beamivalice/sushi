//! Runtime-free mapping from `arch/meta.Tag` to each architecture's pure MSL metallib catalog
//! (`src/<arch>/metallib.zig`). Imported by `src/metallib_catalog.zig` so `gen-metallib` never
//! touches `src/arch/registry.zig` or any runtime `src/<arch>/arch.zig`.
const meta = @import("meta.zig");

pub const Tag = meta.Tag;

const tables = struct {
    pub const dsv41 = struct { pub const metallib = @import("../dsv41/metallib.zig"); }; // arch:dsv41
    pub const qwen4 = struct { pub const metallib = @import("../qwen4/metallib.zig"); }; // arch:qwen4
    pub const mistral5 = struct { pub const metallib = @import("../mistral5/metallib.zig"); }; // arch:mistral5
    pub const hy4flash = struct { pub const metallib = @import("../hy4flash/metallib.zig"); }; // arch:hy4flash
};

pub fn hasMetallib(comptime tag: Tag) bool {
    return @hasDecl(tables, @tagName(tag)) and @hasDecl(@field(tables, @tagName(tag)), "metallib");
}

pub fn Metallib(comptime tag: Tag) type {
    return @field(tables, @tagName(tag)).metallib;
}
