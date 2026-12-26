//! Rule `trellis-layer-import`: enforces strict acyclic layering across `src/trellis/` and
//! `src/tensor/metallib_trellis*.zig` (no upward, lateral, host/MLX-in-leaf, `expert_trellis.zig`-in-leaf,
//! or concrete-architecture `@import`s, directly or inside functions/tests):
//!
//!   Trellis pure Metal codegen/source leaves under `src/trellis/sources/` (zero `tensor_host`, zero `sushi_trellis`):
//!     Tier 0: `src/trellis/sources/kernels_source_f16.zig`   -> `std` / `builtin` only
//!     Tier 1: `src/trellis/sources/kernels_source_i8.zig`    -> Tier 0 (disjoint from `kernels_source_fused.zig`)
//!             `src/trellis/sources/kernels_source_fused.zig` -> Tier 0 (disjoint from `kernels_source_i8.zig`)
//!     Tier 2: `src/trellis/sources/rate_groups_kernels.zig`  -> Tiers 0..1 only
//!             `src/trellis/sources/project_rows_source.zig`  -> Tier 0 (`kernels_source_f16.zig`) and `policy.zig` only
//!     Other `src/trellis/sources/*.zig` -> `std`/`builtin`/`sushi_device`/`sushi_trellis_spec` and `src/trellis/sources/*.zig` only
//!
//!   Pure host device/policy leaves (MLX-free, zero `expert_trellis.zig`, zero codegen/dispatch):
//!     `src/device.zig`                 -> `std` / `builtin` / `root` (unit-identity introspection only)
//!     `src/trellis/sources/policy.zig` -> `std` / `builtin` / `build_options` / `sushi_device` only
//!
//!   Trellis host dispatch & rate groups:
//!     `src/trellis/expert_trellis_kernels.zig` -> never imports `rate_groups*`, `project_rows.zig`, `root.zig`,
//!                                                 `linear.zig`, `trunk*.zig`, fold/rider/coop/grid modules, or tests
//!     `src/trellis/rate_groups.zig`            -> never imports test modules, `trunk.zig`, `fold_clamped.zig`,
//!                                                 `fold_gated.zig`, `coop_rows2.zig`, or `prefill_grid.zig`
//!     Every `src/trellis/*.zig`                -> never imports a `.zig` file outside `src/trellis/` (including arch dirs)
//!
//!   Metallib Trellis compilation units (strict 3-tier acyclic DAG, zero runtime `sushi_trellis`):
//!     Tier 0: `src/tensor/metallib_trellis_common.zig` -> `metallib_custom.zig`, `metallib_spec.zig`, `sushi_trellis_sources`
//!     Tier 1: `src/tensor/metallib_trellis_{dense,moe,rg}.zig` (mutually disjoint) -> Tier 0 + Tier 0's allowed
//!     Tier 2: `src/tensor/metallib_trellis.zig`        -> Tiers 0..1 + Tier 0's allowed
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "trellis-layer-import";
pub const reason = "Trellis source/policy/dispatch/rate-groups and metallib_trellis modules obey a strict acyclic layer DAG with zero arch or upward imports";

const Role = enum {
    source_f16,
    source_i8,
    source_fused,
    rg_kernels,
    project_rows_source,
    device_leaf,
    policy_leaf,
    sources_other,
    kernels_dispatch,
    rate_groups_dispatch,
    other_trellis,
    metallib_common,
    metallib_unit,
    metallib_top,
};

fn roleOf(file: []const u8) ?Role {
    if (std.mem.eql(u8, file, "src/trellis/sources/kernels_source_f16.zig")) return .source_f16;
    if (std.mem.eql(u8, file, "src/trellis/sources/kernels_source_i8.zig")) return .source_i8;
    if (std.mem.eql(u8, file, "src/trellis/sources/kernels_source_fused.zig")) return .source_fused;
    if (std.mem.eql(u8, file, "src/trellis/sources/rate_groups_kernels.zig")) return .rg_kernels;
    if (std.mem.eql(u8, file, "src/trellis/sources/project_rows_source.zig")) return .project_rows_source;
    if (std.mem.eql(u8, file, "src/device.zig")) return .device_leaf;
    if (std.mem.eql(u8, file, "src/trellis/sources/policy.zig")) return .policy_leaf;
    if (std.mem.startsWith(u8, file, "src/trellis/sources/")) return .sources_other;
    if (std.mem.eql(u8, file, "src/trellis/expert_trellis_kernels.zig")) return .kernels_dispatch;
    if (std.mem.eql(u8, file, "src/trellis/rate_groups.zig")) return .rate_groups_dispatch;
    if (std.mem.startsWith(u8, file, "src/trellis/")) return .other_trellis;
    if (std.mem.eql(u8, file, "src/tensor/metallib_trellis_common.zig")) return .metallib_common;
    if (std.mem.eql(u8, file, "src/tensor/metallib_trellis_dense.zig") or
        std.mem.eql(u8, file, "src/tensor/metallib_trellis_moe.zig") or
        std.mem.eql(u8, file, "src/tensor/metallib_trellis_rg.zig")) return .metallib_unit;
    if (std.mem.eql(u8, file, "src/tensor/metallib_trellis.zig")) return .metallib_top;
    return null;
}

const std_only_modules = [_][]const u8{ "std", "builtin" };
const device_leaf_modules = [_][]const u8{ "std", "builtin", "root" };
const allowed_sources_modules = [_][]const u8{ "std", "builtin", "sushi_device", "sushi_trellis_spec" };

const allowed_source_tier1 = [_][]const u8{
    "src/trellis/sources/kernels_source_f16.zig",
};

const allowed_rg_kernels = [_][]const u8{
    "src/trellis/sources/kernels_source_f16.zig",
    "src/trellis/sources/kernels_source_i8.zig",
    "src/trellis/sources/kernels_source_fused.zig",
};

const allowed_project_rows_source = [_][]const u8{
    "src/trellis/sources/kernels_source_f16.zig",
    "src/trellis/sources/policy.zig",
};

const allowed_policy_modules = [_][]const u8{ "std", "builtin", "build_options", "sushi_device" };

const forbidden_kernels_dispatch = [_][]const u8{
    "src/trellis/rate_groups.zig",
    "src/trellis/sources/rate_groups_kernels.zig",
    "src/trellis/rate_groups_test.zig",
    "src/trellis/expert_trellis_kernels_test.zig",
    "src/trellis/geometry_5120x2304_test.zig",
    "src/trellis/project_rows.zig",
    "src/trellis/sources/project_rows_source.zig",
    "src/trellis/project_rows_dispatch.zig",
    "src/trellis/project_rows_finish.zig",
    "src/trellis/project_rows_i8.zig",
    "src/trellis/project_rows_test.zig",
    "src/trellis/root.zig",
    "src/trellis/linear.zig",
    "src/trellis/trunk.zig",
    "src/trellis/trunk_gemm.zig",
    "src/trellis/fold_clamped.zig",
    "src/trellis/fold_gated.zig",
    "src/trellis/riders_gated.zig",
    "src/trellis/shared_trellis.zig",
    "src/trellis/coop_rows2.zig",
    "src/trellis/prefill_grid.zig",
    "src/trellis/f32_truth.zig",
    "src/trellis/synth.zig",
};

const forbidden_rate_groups_dispatch = [_][]const u8{
    "src/trellis/expert_trellis_kernels_test.zig",
    "src/trellis/rate_groups_test.zig",
    "src/trellis/project_rows_test.zig",
    "src/trellis/geometry_5120x2304_test.zig",
    "src/trellis/f32_truth.zig",
    "src/trellis/synth.zig",
    "src/trellis/trunk.zig",
    "src/trellis/fold_clamped.zig",
    "src/trellis/fold_gated.zig",
    "src/trellis/coop_rows2.zig",
    "src/trellis/prefill_grid.zig",
};

const allowed_metallib_modules = [_][]const u8{ "std", "builtin", "sushi_trellis_sources", "sushi_device" };

const allowed_metallib_common = [_][]const u8{
    "src/metal_abi.zig",
    "src/metal_compose.zig",
    "src/tensor/metallib_custom.zig",
    "src/tensor/metallib_spec.zig",
};

const allowed_metallib_unit = allowed_metallib_common ++ [_][]const u8{
    "src/tensor/metallib_trellis_common.zig",
};

const allowed_metallib_top = allowed_metallib_unit ++ [_][]const u8{
    "src/tensor/metallib_trellis_dense.zig",
    "src/tensor/metallib_trellis_moe.zig",
    "src/tensor/metallib_trellis_rg.zig",
};

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const role = roleOf(report.file) orelse return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): Trellis/metallib_trellis modules must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, role, dir, target)) orelse continue;
        try report.add(tree, imp.token, key, "forbidden @import(\"{s}\"): {s}", .{ target, why });
    }
}

fn violationFor(arena: std.mem.Allocator, role: Role, dir: []const u8, target: []const u8) !?[]const u8 {
    const is_zig = std.mem.endsWith(u8, target, ".zig");
    const resolved = if (is_zig)
        try std.fs.path.resolvePosix(arena, &.{ dir, target })
    else
        "";

    switch (role) {
        .source_f16 => {
            if (is_zig or !contains(&std_only_modules, target)) {
                return "Trellis Tier-0 leaf must stay pure std-only (zero .zig, tensor_host, expert_trellis, or arch imports)";
            }
            return null;
        },
        .device_leaf => {
            if (is_zig or !contains(&device_leaf_modules, target)) {
                return "device.zig leaf must stay pure std/builtin/root-only (zero .zig, tensor_host, expert_trellis, or arch imports)";
            }
            return null;
        },
        .source_i8, .source_fused => {
            if (!is_zig) {
                if (!contains(&std_only_modules, target)) {
                    return "Trellis Metal source leaf must stay pure (no tensor_host or external module imports)";
                }
                return null;
            }
            if (!contains(&allowed_source_tier1, resolved)) {
                return "Trellis Tier-1 Metal source leaf may only import kernels_source_f16.zig (no peer, upward, expert_trellis, or arch imports)";
            }
            return null;
        },
        .rg_kernels => {
            if (!is_zig) {
                if (!contains(&std_only_modules, target)) {
                    return "rate_groups_kernels.zig must stay pure (no tensor_host or external module imports)";
                }
                return null;
            }
            if (!contains(&allowed_rg_kernels, resolved)) {
                return "rate_groups_kernels.zig may only import kernels_source_{f16,i8,fused}.zig (no expert_trellis, policy, dispatch, rate_groups, or arch imports)";
            }
            return null;
        },
        .project_rows_source => {
            if (!is_zig) {
                if (!contains(&std_only_modules, target)) {
                    return "project_rows_source.zig must stay pure (no tensor_host or external module imports)";
                }
                return null;
            }
            if (!contains(&allowed_project_rows_source, resolved)) {
                return "project_rows_source.zig may only import kernels_source_f16.zig and policy.zig (no expert_trellis, dispatch, finish, i8, test, or arch imports)";
            }
            return null;
        },
        .policy_leaf => {
            if (!is_zig) {
                if (!contains(&allowed_policy_modules, target)) {
                    return "trellis/policy.zig must stay MLX-free (only std/builtin/build_options/sushi_device)";
                }
                return null;
            }
            return "trellis/policy.zig may only import sushi_device (no .zig, codegen, expert_trellis, dispatch, or arch imports)";
        },
        .sources_other => {
            if (!is_zig) {
                if (!contains(&allowed_sources_modules, target)) {
                    return "src/trellis/sources/ modules must stay zero-host (only std, builtin, sushi_device, or sushi_trellis_spec)";
                }
                return null;
            }
            if (!std.mem.startsWith(u8, resolved, "src/trellis/sources/")) {
                return "src/trellis/sources/ modules cannot import runtime src/trellis/ or external .zig files";
            }
            return null;
        },
        .kernels_dispatch => {
            if (!is_zig) return null;
            if (!std.mem.startsWith(u8, resolved, "src/trellis/")) {
                return "src/trellis/ modules cannot import .zig files outside src/trellis/ or any arch folder";
            }
            if (contains(&forbidden_kernels_dispatch, resolved)) {
                return "expert_trellis_kernels.zig cannot import upward into rate_groups, project_rows, root, trunk, fold/rider, or test modules";
            }
            return null;
        },
        .rate_groups_dispatch => {
            if (!is_zig) return null;
            if (!std.mem.startsWith(u8, resolved, "src/trellis/")) {
                return "src/trellis/ modules cannot import .zig files outside src/trellis/ or any arch folder";
            }
            if (contains(&forbidden_rate_groups_dispatch, resolved)) {
                return "rate_groups.zig cannot import test modules, trunk, fold_*, coop_rows2, or prefill_grid";
            }
            return null;
        },
        .other_trellis => {
            if (!is_zig) return null;
            if (!std.mem.startsWith(u8, resolved, "src/trellis/")) {
                return "src/trellis/ modules cannot import .zig files outside src/trellis/ or any arch folder";
            }
            return null;
        },
        .metallib_common => {
            if (!is_zig) {
                if (!contains(&allowed_metallib_modules, target)) {
                    return "metallib_trellis_common.zig may only import std, builtin, sushi_device, or sushi_trellis_sources";
                }
                return null;
            }
            if (!contains(&allowed_metallib_common, resolved)) {
                return "metallib_trellis_common.zig (Tier 0) cannot import metallib_trellis units, catalog, stock, tensor/core, expert_trellis, or arch folders";
            }
            return null;
        },
        .metallib_unit => {
            if (!is_zig) {
                if (!contains(&allowed_metallib_modules, target)) {
                    return "metallib_trellis compilation unit may only import std, builtin, sushi_device, or sushi_trellis_sources";
                }
                return null;
            }
            if (!contains(&allowed_metallib_unit, resolved)) {
                return "metallib_trellis Tier-1 unit cannot import sibling units, metallib_trellis.zig, catalog, stock, tensor/core, or arch folders";
            }
            return null;
        },
        .metallib_top => {
            if (!is_zig) {
                if (!contains(&allowed_metallib_modules, target)) {
                    return "metallib_trellis.zig may only import std, builtin, sushi_device, or sushi_trellis_sources";
                }
                return null;
            }
            if (!contains(&allowed_metallib_top, resolved)) {
                return "metallib_trellis.zig (Tier 2) cannot import metallib_catalog, stock, tensor/core, expert_trellis by path, or arch folders";
            }
            return null;
        },
    }
}
