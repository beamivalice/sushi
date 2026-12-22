//! Rule `arch-model-leaf-import`: enforces the strict acyclic downward DAG among the extracted
//! `src/dsv41/` model modules, blocks upward imports into server/scheduler
//! seams, and forbids cross-architecture imports between `src/dsv41/`, `src/step5/`, and any
//! other concrete architecture folder:
//!
//!   `src/dsv41/` downward DAG:
//!     Tier 0 (leaf):     `dsv41_weights.zig`
//!     Tier 1 (disjoint): `dsv41_mla.zig`, `dsv41_moe.zig` -> Tier 0 + listed dsv41 leaves
//!     Tier 2 (coord):    `dsv41_model.zig` -> Tier 0-1 + listed dsv41 leaves (never Tier 3 or `dsv41_borrow`)
//!     Tier 3a (disjoint):`dsv41_forward.zig`, `dsv41_snapshot.zig` -> Tier 0-2 (never `dsv41_warm`, `dsv41_plan`, `dsv41_borrow`)
//!     Tier 3b (top):     `dsv41_warm.zig` -> Tier 0-3a + `dsv41_borrow`, `dsv41_plan` (never imported by Tier 0-3a or `dsv41_{borrow,plan,prefix,dspark}`)
//!
//!   Cross-architecture isolation:
//!     Every file under `src/dsv41/` or `src/step5/` is forbidden from importing
//!     any foreign concrete architecture folder (including `dsv41` <-> `step5`).
//!
//! Checked across top-level imports, function bodies, and test blocks.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "arch-model-leaf-import";
pub const reason = "dsv41 model split modules obey a strict acyclic downward DAG, and dsv41/step5 never import across architectures or into server/scheduler seams";

const Arch = enum { dsv41, step5 };

const Role = enum {
    // src/dsv41/
    dsv_weights,
    dsv_mla,
    dsv_moe,
    dsv_model,
    dsv_forward,
    dsv_snapshot,
    dsv_warm,
    dsv_no_warm,
    dsv_other,
    // src/step5/
    step5_other,
};

fn roleOf(file: []const u8) ?Role {
    if (std.mem.startsWith(u8, file, "src/dsv41/")) {
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_weights.zig")) return .dsv_weights;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_mla.zig")) return .dsv_mla;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_moe.zig")) return .dsv_moe;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_model.zig")) return .dsv_model;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_forward.zig")) return .dsv_forward;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_snapshot.zig")) return .dsv_snapshot;
        if (std.mem.eql(u8, file, "src/dsv41/dsv41_warm.zig")) return .dsv_warm;
        if (contains(&dsv_no_warm_files, file)) return .dsv_no_warm;
        return .dsv_other;
    }
    if (std.mem.startsWith(u8, file, "src/step5/")) {
        return .step5_other;
    }
    return null;
}

fn archOf(role: Role) Arch {
    return switch (role) {
        .dsv_weights, .dsv_mla, .dsv_moe, .dsv_model, .dsv_forward, .dsv_snapshot, .dsv_warm, .dsv_no_warm, .dsv_other => .dsv41,
        .step5_other => .step5,
    };
}

const forbidden_upper_shared = [_][]const u8{
    "src/scheduler.zig",
    "src/server.zig",
};

const dsv_no_warm_files = [_][]const u8{
    "src/dsv41/dsv41_borrow.zig",
    "src/dsv41/dsv41_plan.zig",
    "src/dsv41/dsv41_prefix.zig",
    "src/dsv41/dsv41_dspark.zig",
};

const allowed_dsv_weights = [_][]const u8{
    "src/dsv41/dsv41_config.zig",
    "src/dsv41/dsv41_engram.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_lora.zig",
    "src/dsv41/dsv41_qat.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_source.zig",
    "src/dsv41/dsv41_store.zig",
};

const allowed_dsv_mla = [_][]const u8{
    "src/dsv41/dsv41_config.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_lora.zig",
    "src/dsv41/dsv41_mla_joined.zig",
    "src/dsv41/dsv41_offload.zig",
    "src/dsv41/dsv41_qat.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_store.zig",
    "src/dsv41/dsv41_weights.zig",
};

const allowed_dsv_moe = [_][]const u8{
    "src/dsv41/msl.zig",
    "src/dsv41/dsv41_projection.zig",
    "src/dsv41/dsv41_config.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_lora.zig",
    "src/dsv41/dsv41_qat.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_weights.zig",
};

const allowed_dsv_model = [_][]const u8{
    "src/dsv41/dsv41_projection.zig",
    "src/dsv41/dsv41_config.zig",
    "src/dsv41/dsv41_engram.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_lora.zig",
    "src/dsv41/dsv41_mla.zig",
    "src/dsv41/dsv41_moe.zig",
    "src/dsv41/dsv41_offload.zig",
    "src/dsv41/dsv41_plan.zig",
    "src/dsv41/dsv41_qat.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_store.zig",
    "src/dsv41/dsv41_weights.zig",
};

const allowed_dsv_forward = [_][]const u8{
    "src/dsv41/dsv41_projection.zig",
    "src/dsv41/dsv41_config.zig",
    "src/dsv41/dsv41_engram.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_lora.zig",
    "src/dsv41/dsv41_mla.zig",
    "src/dsv41/dsv41_model.zig",
    "src/dsv41/dsv41_moe.zig",
    "src/dsv41/dsv41_offload.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_store.zig",
    "src/dsv41/dsv41_weights.zig",
};

const allowed_dsv_snapshot = [_][]const u8{
    "src/dsv41/dsv41_loop.zig",
    "src/dsv41/dsv41_model.zig",
    "src/dsv41/dsv41_moe.zig",
    "src/dsv41/dsv41_offload.zig",
    "src/dsv41/dsv41_scope.zig",
    "src/dsv41/dsv41_store.zig",
    "src/dsv41/dsv41_weights.zig",
};

const forbidden_dsv_warm = [_][]const u8{
    "src/dsv41/arch.zig",
    "src/dsv41/dsv41_pipelines.zig",
    "src/dsv41/dsv41_prefix.zig",
    "src/dsv41/dsv41_sched.zig",
    "src/dsv41/dsv41_serving.zig",
    "src/dsv41/dsv41_state.zig",
    "src/dsv41/dsv41_stream.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` besides the
/// file's own architecture folder is a foreign concrete architecture folder and cannot be imported.
const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "expert_stream",
    "model_load",
    "scheduler",
    "spec",
    "arch",
    "tensor",
    "exl3",
    "exl3_ubench",
    "bento",
    "kernels",
    "template",
    "text",
    "tool_calls",
    "tp",
    "sushibar",
    "assets",
    "fixtures",
    "webui",
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const role = roleOf(report.file) orelse return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): arch model split modules must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, role, report.file, dir, target)) orelse continue;
        try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): {s}", .{ target, why });
    }
}

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

fn isForeignArchPath(own: Arch, path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    const sub = rest[0..slash];
    const own_dir = switch (own) {
        .dsv41 => "dsv41",
        .step5 => "step5",
    };
    if (std.mem.eql(u8, sub, own_dir)) return false;
    return !contains(&shared_subdirs, sub);
}

fn violationFor(
    arena: std.mem.Allocator,
    role: Role,
    self_file: []const u8,
    dir: []const u8,
    target: []const u8,
) !?[]const u8 {
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
    if (std.mem.eql(u8, resolved, self_file)) return null;

    if (isForeignArchPath(archOf(role), resolved)) {
        return "cross-architecture import between concrete arch folders is forbidden";
    }

    if (role == .dsv_other or role == .step5_other) return null;

    if (role != .dsv_no_warm and contains(&forbidden_upper_shared, resolved)) {
        return "model split modules cannot import server.zig or scheduler.zig";
    }

    const in_dsv = std.mem.startsWith(u8, resolved, "src/dsv41/");
    return switch (role) {
        .dsv_weights => if (in_dsv and !contains(&allowed_dsv_weights, resolved)) "violates acyclic dsv41 downward DAG (Tier-0 leaf dsv41_weights)" else null,
        .dsv_mla => if (in_dsv and !contains(&allowed_dsv_mla, resolved)) "violates acyclic dsv41 downward DAG (Tier-1 leaf dsv41_mla)" else null,
        .dsv_moe => if (in_dsv and !contains(&allowed_dsv_moe, resolved)) "violates acyclic dsv41 downward DAG (Tier-1 leaf dsv41_moe)" else null,
        .dsv_model => if (in_dsv and !contains(&allowed_dsv_model, resolved)) "violates acyclic dsv41 downward DAG (Tier-2 coordinator dsv41_model)" else null,
        .dsv_forward => if (in_dsv and !contains(&allowed_dsv_forward, resolved)) "violates acyclic dsv41 downward DAG (Tier-3a dsv41_forward)" else null,
        .dsv_snapshot => if (in_dsv and !contains(&allowed_dsv_snapshot, resolved)) "violates acyclic dsv41 downward DAG (Tier-3a dsv41_snapshot)" else null,
        .dsv_warm => if (contains(&forbidden_dsv_warm, resolved)) "violates acyclic dsv41 downward DAG (Tier-3b dsv41_warm)" else null,
        .dsv_no_warm => if (std.mem.eql(u8, resolved, "src/dsv41/dsv41_warm.zig")) "cannot import Tier-3b dsv41_warm.zig" else null,
        .dsv_other, .step5_other => null,
    };
}
