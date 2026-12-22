//! The sole file in `src/` that `@import("engine_digest")`. Imported ONLY by link roots
//! (`main.zig`, `tool_root.zig`, `bento_main.zig`, `engine_dylib.zig`, `ubench_main.zig`,
//! and `tests*.zig`) so shared `.o` units never cache-bust on `engine_digest` changes.
const ed = @import("engine_digest");
const abi = @import("engine_digest_abi.zig");

/// Exports the C-ABI provider symbols only when `Owner` is the compilation unit's root.
pub fn exportRoot(comptime Owner: type, comptime git_sha: []const u8) void {
    if (@import("root") == Owner) {
        comptime abi.exportProvider(ed, git_sha);
    }
}

/// Unconditionally exports the C-ABI provider symbols (for `tensor_host` roots compiled as
/// dedicated non-root modules such as `tests_bento_host.zig` and `tests_trellis_host.zig`).
pub fn exportAlways(comptime git_sha: []const u8) void {
    comptime abi.exportProvider(ed, git_sha);
}
