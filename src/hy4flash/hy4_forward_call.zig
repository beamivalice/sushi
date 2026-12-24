//! Type-only C-ABI client for `hy4flash_forward.o` (`src/hy4flash/forward_unit.zig`).
//!
//! Pure lower-unit signatures verified at comptime against `forward_exports.fns` and
//! `forward_host_policy_exports.fns` via `unit_call.verifySigs`.
const kv_quant = @import("../kv_quant.zig");
const unit_call = @import("../unit_call.zig");

/// Pure-CPU policy queries exported by `hy4flash_forward.o` and `arch/registry.zig`.
pub const HostPolicySigs = struct {
    pub const joinedRowsMax = fn () c_int;
    pub const verifyRowsMax = fn () c_int;
    pub const groupRows = fn (usize, usize, usize) usize;
};

/// Narrow hidden C-ABI surface exported by `hy4flash_forward.o` for `hy4flash.o`.
pub const Sigs = struct {
    pub const dflyQueryWidth = fn () u32;
    pub const dflyVerifyWidth = fn () u32;
    pub const kvBytesPerSparseToken = fn (kv_quant.KVQuantConfig) u64;
};

pub fn call(comptime name: []const u8, args: anytype) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.call(Sigs, "sushi_hy4flash_forward_", name, args);
}

pub fn callPolicy(comptime name: []const u8, args: anytype) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.call(HostPolicySigs, "sushi_hy4flash_policy_", name, args);
}
