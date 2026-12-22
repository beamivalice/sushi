//! Exports `sushi_metallib_resolve` from link roots so `cooler.o` resolves custom kernels
//! against `metallib_catalog.resolve` without importing `metallib_catalog.zig`, any arch
//! `metallib.zig`, or `sushi_trellis`.
const catalog = @import("metallib_catalog.zig");
const abi = @import("metallib_resolve_abi.zig");

/// Exports the C-ABI provider symbol only when `Owner` is the compilation unit's root.
pub fn exportRoot(comptime Owner: type) void {
    if (@import("root") == Owner) {
        comptime abi.exportProvider(catalog);
    }
}

/// Unconditionally exports the C-ABI provider symbol (for `tensor_host` roots compiled as
/// dedicated non-root modules such as `tests_bento_host.zig` and `tests_trellis_host.zig`).
pub fn exportAlways() void {
    comptime abi.exportProvider(catalog);
}
