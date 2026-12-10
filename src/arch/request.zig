//! Per-request state of the loaded arch. Inference thread only.
const registry = @import("registry.zig");
const Arch = registry.Arch;

/// Prompt tokens the arch's own prefix cache reused in the current request's prefill (0 for archs without one).
pub fn moduleReusedPrefix(a: Arch) usize {
    return switch (a) {
        inline else => |m, t| if (@hasDecl(registry.Mod(t), "moduleReusedPrefix")) registry.Mod(t).moduleReusedPrefix(m) else 0,
    };
}

/// Whether the model keeps decode state of its own, so admission lets one request in at a time.
pub fn ownsModuleDecodeState(a: Arch) bool {
    return switch (a) {
        inline else => |m, t| registry.Mod(t).ownsModuleDecodeState(m),
    };
}
