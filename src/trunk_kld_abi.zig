//! Type-only hashed C-ABI client trampoline for `trunk_kld.o` (`src/trunk_kld_unit.zig`).
//!
//! Deliberately imports ONLY `std` and `unit_call.zig` — ZERO MLX, weight, trunk, or KLD modules —
//! so pure host-tier files (`kld_fixture.zig`, `checkpoint_catalog.zig`, `imatrix.zig`, `kld.zig`)
//! can dispatch heavy bodies into `trunk_kld.o` without adding import cycles or MLX edges.
//!
//! Verified 1-to-1 against `trunk_kld_exports.hashed_fns` at comptime inside `src/trunk_kld_exports.zig`
//! and `src/cross_unit_abi_test.zig`.
const std = @import("std");
const unit_call = @import("unit_call.zig");

pub const hashed_symbol_names = struct {
    pub const catalog_openWithOptions = {};
    pub const weights_loadSingleFile = {};
    pub const weights_loadSafetensorsFile = {};
    pub const kld_fixture_loadPrompts = {};
    pub const kld_fixture_writeBaseline = {};
    pub const kld_loadModel = {};
    pub const imatrix_Collector_flush = {};
};

pub inline fn callHashed(
    comptime name: []const u8,
    comptime Fn: type,
    args: std.meta.ArgsTuple(Fn),
) @typeInfo(Fn).@"fn".return_type.? {
    comptime {
        if (!@hasDecl(hashed_symbol_names, name)) {
            @compileError("trunk_kld_abi.callHashed: unknown symbol '" ++ name ++ "' (not in trunk_kld_abi.hashed_symbol_names)");
        }
    }
    return unit_call.callTyped("sushi_trunk_kld_" ++ name ++ "_" ++ unit_call.abiSigHex(Fn), Fn, args);
}
