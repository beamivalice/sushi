//! Unified Sushi Cooler precompiled custom-kernel catalog (`sushi.metallib`).
//! Aggregates shared kernels, Trellis kernels, and every built architecture's metallib catalog
//! through `src/arch/registry.zig` (never naming any architecture here).
//!
//! Pure Zig — imported by:
//! - `src/metallib_gen_main.zig` (build-time `.metal` generator),
//! - `src/tensor/kernel.zig` (runtime resolution — zero Metal source compilation),
//! - `src/tensor/stock.zig` (completeness test verifying every function in `sushi.metallib` by construction).

const std = @import("std");
const build_options = @import("build_options");
const registry = @import("arch/metallib_registry.zig");
const custom = @import("tensor/metallib_custom.zig");
const shared = @import("tensor/metallib_shared.zig");
const trellis = @import("tensor/metallib_trellis.zig");

/// True in test and ubench builds; false in shipping `sushi` so test/ubench-only kernels stay out of shipping `sushi.metallib`.
pub const include_test_kernels: bool = @hasDecl(build_options, "include_test_kernels") and build_options.include_test_kernels;

pub const Dtype = custom.Dtype;
pub const CtVal = custom.CtVal;
pub const Resolved = custom.Resolved;
pub const RuntimeInput = custom.RuntimeInput;
pub const RuntimeTarg = custom.RuntimeTarg;
pub const max_fc_ints = custom.max_fc_ints;
pub const max_fc_bools = custom.max_fc_bools;

/// Resolves a custom kernel launch against every registered Cooler kernel table.
/// Returns `true` if found and valid, `false` if unknown or unprecompiled (caller refuses by name).
pub fn resolve(
    name: []const u8,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    if (custom.resolveSpecs(shared.specs, name, inputs, out_dtypes, targs, out)) return true;
    if (trellis.resolve(name, inputs, out_dtypes, targs, out)) return true;
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (comptime registry.hasMetallib(t)) {
            const M = registry.Metallib(t);
            if (custom.resolveSpecs(M.specs, name, inputs, out_dtypes, targs, out)) return true;
        }
    }
    if (comptime include_test_kernels) {
        if (custom.resolveSpecs(shared.test_specs, name, inputs, out_dtypes, targs, out)) return true;
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                const M = registry.Metallib(t);
                if (comptime @hasDecl(M, "test_specs")) {
                    if (custom.resolveSpecs(M.test_specs, name, inputs, out_dtypes, targs, out)) return true;
                }
            }
        }
    }
    return false;
}

/// Visits every precompiled *shipping* custom kernel function name across shared, Trellis, and
/// all built archs (excluding `test_specs` even when compiled with `include_test_kernels = true`,
/// matching shipping `zig-out/lib/sushi.metallib`).
pub fn visitShipping(ctx: anytype, comptime onName: fn (@TypeOf(ctx), []const u8) anyerror!void) !void {
    try custom.visitSpecs(shared.specs, ctx, onName);
    try trellis.visitFunctions(ctx, onName);
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (comptime registry.hasMetallib(t)) {
            try custom.visitSpecs(registry.Metallib(t).specs, ctx, onName);
        }
    }
}

/// Visits every precompiled custom kernel function name across shared, Trellis, and all built archs.
/// Driven by the exact same tables `gen-metallib` emits from — completeness by construction.
pub fn visitAll(ctx: anytype, comptime onName: fn (@TypeOf(ctx), []const u8) anyerror!void) !void {
    try visitShipping(ctx, onName);
    if (comptime include_test_kernels) {
        try custom.visitSpecs(shared.test_specs, ctx, onName);
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                const M = registry.Metallib(t);
                if (comptime @hasDecl(M, "test_specs")) {
                    try custom.visitSpecs(M.test_specs, ctx, onName);
                }
            }
        }
    }
}

fn assertNoNaxTestSpecs(comptime specs: []const custom.KernelSpec) void {
    comptime {
        for (specs) |ks| {
            if (ks.nax) @compileError("metallib_catalog: test_specs entry '" ++ ks.name ++ "' has .nax = true, which test_kernels (SIMD-only) would silently omit");
        }
    }
}

/// Emits one custom `.metal` unit (`shared_{simd,nax}`, `test_kernels`, `trellis_*`, `arch_<name>_{simd,nax}`, `nax_small`),
/// optionally sharded via `_p<idx>of<count>` for parallel Metal compilation.
pub fn emitCustomUnit(out: *std.ArrayList(u8), a: std.mem.Allocator, unit_name: []const u8) !bool {
    const sh = custom.parseShardUnit(unit_name);
    if (std.mem.eql(u8, sh.base, "test_kernels")) {
        var lists: std.ArrayList([]const custom.KernelSpec) = .empty;
        defer lists.deinit(a);
        comptime assertNoNaxTestSpecs(shared.test_specs);
        try lists.append(a, shared.test_specs);
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                const M = registry.Metallib(t);
                if (comptime @hasDecl(M, "test_specs")) {
                    comptime assertNoNaxTestSpecs(M.test_specs);
                    try lists.append(a, M.test_specs);
                }
            }
        }
        try custom.emitSpecListsSharded(out, a, false, lists.items, .by_spec, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "nax_small")) {
        // Combine small NAX units (shared_nax, trellis_gemm_nax, enabled arch_*_nax) into one `.air`
        // to avoid paying per-module `air-lld` link overhead on sub-second units.
        var lists: std.ArrayList([]const custom.KernelSpec) = .empty;
        defer lists.deinit(a);
        try lists.append(a, shared.specs);
        try lists.append(a, trellis.gemmNaxSpecs());
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                try lists.append(a, registry.Metallib(t).specs);
            }
        }
        try custom.emitSpecListsSharded(out, a, true, lists.items, .by_spec, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "shared_simd")) {
        try custom.emitSpecsUnitSharded(out, a, shared.specs, false, .by_spec, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "shared_nax")) {
        try custom.emitSpecsUnitSharded(out, a, shared.specs, true, .by_spec, sh.idx, sh.count);
        return true;
    }
    if (std.mem.startsWith(u8, sh.base, "trellis_")) {
        return trellis.emitUnit(out, a, unit_name);
    }
    if (std.mem.startsWith(u8, sh.base, "arch_")) {
        const rest = sh.base["arch_".len..];
        const is_nax = std.mem.endsWith(u8, rest, "_nax");
        const is_simd = std.mem.endsWith(u8, rest, "_simd");
        if (!is_nax and !is_simd) return false;
        const arch_name = rest[0 .. rest.len - (if (is_nax) "_nax".len else "_simd".len)];
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                if (std.mem.eql(u8, @tagName(t), arch_name)) {
                    try custom.emitSpecsUnitSharded(out, a, registry.Metallib(t).specs, is_nax, .by_spec, sh.idx, sh.count);
                    return true;
                }
            }
        }
    }
    return false;
}

/// Emits a standalone `.metal` slice containing ONLY `target_fname` across shared, Trellis, and all built archs.
pub fn emitSingleKernel(out: *std.ArrayList(u8), a: std.mem.Allocator, target_fname: []const u8) !bool {
    if (try custom.emitSingleKernelFromLists(out, a, &.{shared.specs}, target_fname)) return true;
    if (try trellis.emitSingleKernel(out, a, target_fname)) return true;
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (comptime registry.hasMetallib(t)) {
            if (try custom.emitSingleKernelFromLists(out, a, &.{registry.Metallib(t).specs}, target_fname)) return true;
        }
    }
    if (comptime include_test_kernels) {
        if (try custom.emitSingleKernelFromLists(out, a, &.{shared.test_specs}, target_fname)) return true;
        inline for (comptime std.meta.tags(registry.Tag)) |t| {
            if (comptime registry.hasMetallib(t)) {
                const M = registry.Metallib(t);
                if (comptime @hasDecl(M, "test_specs")) {
                    if (try custom.emitSingleKernelFromLists(out, a, &.{M.test_specs}, target_fname)) return true;
                }
            }
        }
    }
    return false;
}
