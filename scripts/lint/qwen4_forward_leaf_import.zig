//! Rule `qwen4-forward-leaf-import`: enforces strict acyclic layering across:
//!
//!   1. Shared SSM cache leaf (`src/ssm_cache.zig`):
//!      - Zero QSA, arch, trunk, cache, test_support, or bill imports; allows only pure utility leaves
//!        (`mlx.zig`, `mlx_util.zig`, `tensor/plan/fixed_ring.zig`, `prefix_policy.zig`).
//!
//!   2. 4-tier QSA DAG (`src/qwen4/qwen4_qsa*.zig`):
//!      - Tier 0 (`qwen4_qsa_state.zig`):  ZERO sibling `src/qwen4/*.zig` imports.
//!      - Tier 1a (`qwen4_qsa_select.zig`): inside `src/qwen4/`, ONLY `qwen4_qsa_state.zig`.
//!      - Tier 1b (`qwen4_qsa_gather.zig`): inside `src/qwen4/`, ONLY `qwen4_qsa_state.zig` (disjoint from `qwen4_qsa_select`).
//!      - Tier 2 (`qwen4_qsa_attn.zig`):   inside `src/qwen4/`, ONLY Tiers 0-1 + `qwen4_common.zig`, `qwen4_attn_kernels.zig`.
//!      - Tier 3 (`qwen4_qsa.zig`):        inside `src/qwen4/`, ONLY Tiers 0-2 + `qwen4_common.zig`.
//!
//!   3. Forward / plan / MTP acyclic DAG (`src/qwen4/`):
//!      - Tier 0 (`qwen4_common.zig`, `qwen4_attn_kernels.zig`): ZERO sibling `src/qwen4/*.zig` imports.
//!      - Plan exec leaf (`qwen4_plan_exec.zig`): inside `src/qwen4/`, ONLY `qwen4_common.zig`.
//!      - Tier 1 (`qwen4_attn.zig`, `qwen4_moe.zig`): disjoint forward leaves, strictly downward.
//!      - Tier 2 (`qwen4_mtp.zig`): strictly downward to `qwen4_{common,attn,moe,hc,qsa_state,store,plan_exec}.zig`
//!        (NEVER `qwen4_forward.zig` or `qwen4_plan.zig`).
//!      - Forward & plan-exec consumers (`qwen4_forward.zig`, `qwen4_sample_plan.zig`, `qwen4_encode_plan.zig`,
//!        `qwen4_state.zig`, `qwen4_drafter.zig`, `qwen_vision.zig`): NEVER import `qwen4_plan.zig`
//!        (top-level or fn-body), preventing any `qwen4_forward <-> qwen4_plan` cycle.
//!      - Decoupled Qwen4 low-level leaves (`qwen4_{exp,gdn,hc,store,bill}.zig`, `metallib.zig`):
//!        NEVER import `qwen4_forward.zig`, `qwen4_plan.zig`, `qwen4_state.zig`, `qwen4_attn.zig`, `qwen4_moe.zig`,
//!        `qwen4_mtp.zig`, or foreign architecture modules.
//!
//! Checked across top-level imports, function bodies, and test blocks.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "qwen4-forward-leaf-import";
pub const reason = "ssm_cache, qwen4_qsa*, qwen4_plan_exec, qwen4_forward, and extracted qwen4 forward leaves obey strict acyclic layering";

const Role = enum {
    ssm_cache,
    msl,
    common,
    attn_kernels,
    qsa_state,
    qsa_select,
    qsa_gather,
    qsa_attn,
    qsa,
    plan_exec,
    attn,
    moe,
    mtp,
    forward_no_plan,
    vision_no_plan,
    decoupled_low,
};

fn roleOf(file: []const u8) ?Role {
    if (std.mem.eql(u8, file, "src/ssm_cache.zig")) return .ssm_cache;
    if (std.mem.eql(u8, file, "src/qwen4/msl.zig")) return .msl;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_common.zig")) return .common;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_attn_kernels.zig")) return .attn_kernels;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa_state.zig")) return .qsa_state;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa_select.zig")) return .qsa_select;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa_gather.zig")) return .qsa_gather;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa_attn.zig")) return .qsa_attn;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa.zig")) return .qsa;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_plan_exec.zig")) return .plan_exec;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_attn.zig")) return .attn;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_moe.zig")) return .moe;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_mtp.zig")) return .mtp;
    if (contains(&forward_no_plan_files, file)) return .forward_no_plan;
    if (std.mem.eql(u8, file, "src/qwen4/qwen_vision.zig")) return .vision_no_plan;
    if (contains(&decoupled_low_leaves, file)) return .decoupled_low;
    return null;
}

const allowed_ssm_cache = [_][]const u8{
    "src/err_name.zig",
    "src/shared_cell.zig",
    "src/mlx.zig",
    "src/mlx_util.zig",
    "src/tensor/plan/fixed_ring.zig",
    "src/prefix_policy.zig",
};

const allowed_qsa_tier1 = [_][]const u8{
    "src/qwen4/qwen4_qsa_state.zig",
};

const allowed_qsa_attn_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_qsa_state.zig",
    "src/qwen4/qwen4_qsa_select.zig",
    "src/qwen4/qwen4_qsa_gather.zig",
    "src/qwen4/qwen4_common.zig",
    "src/qwen4/qwen4_attn_kernels.zig",
};

const allowed_qsa_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_qsa_state.zig",
    "src/qwen4/qwen4_qsa_select.zig",
    "src/qwen4/qwen4_qsa_gather.zig",
    "src/qwen4/qwen4_qsa_attn.zig",
    "src/qwen4/qwen4_common.zig",
};

const allowed_plan_exec_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_common.zig",
};

const forward_no_plan_files = [_][]const u8{
    "src/qwen4/qwen4_forward.zig",
    "src/qwen4/qwen4_sample_plan.zig",
    "src/qwen4/qwen4_encode_plan.zig",
    "src/qwen4/qwen4_state.zig",
    "src/qwen4/qwen4_drafter.zig",
};

const decoupled_low_leaves = [_][]const u8{
    "src/qwen4/qwen4_exp.zig",
    "src/qwen4/qwen4_gdn.zig",
    "src/qwen4/qwen4_hc.zig",
    "src/qwen4/qwen4_store.zig",
    "src/qwen4/qwen4_bill.zig",
    "src/qwen4/metallib.zig",
};

const allowed_attn_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_common.zig",
    "src/qwen4/qwen4_attn_kernels.zig",
    "src/qwen4/qwen4_gdn.zig",
    "src/qwen4/qwen4_qsa.zig",
    "src/qwen4/qwen4_qsa_attn.zig",
    "src/qwen4/qwen4_qsa_gather.zig",
};

const allowed_moe_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_common.zig",
    "src/qwen4/qwen4_hc.zig",
};

const allowed_mtp_qwen4 = [_][]const u8{
    "src/qwen4/qwen4_common.zig",
    "src/qwen4/qwen4_attn.zig",
    "src/qwen4/qwen4_moe.zig",
    "src/qwen4/qwen4_hc.zig",
    "src/qwen4/qwen4_qsa_state.zig",
    "src/qwen4/qwen4_store.zig",
    "src/qwen4/qwen4_plan_exec.zig",
};

const forbidden_upper_shared = [_][]const u8{
    "src/scheduler.zig",
    "src/server.zig",
};

const forbidden_upward_qwen4_low = [_][]const u8{
    "src/qwen4/qwen4_forward.zig",
    "src/qwen4/qwen4_plan.zig",
    "src/qwen4/qwen4_attn.zig",
    "src/qwen4/qwen4_moe.zig",
    "src/qwen4/qwen4_mtp.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` besides `qwen4`
/// is a foreign concrete architecture folder and cannot be imported by a Qwen4 leaf.
const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "qwen4",
    "expert_stream",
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
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): qwen4 forward leaves must use static literal imports", .{});
            continue;
        };
        if (!try isForbiddenImport(arena, role, report.file, dir, target)) continue;
        try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): violates acyclic qwen4 forward leaf layering", .{target});
    }
}

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

fn isOtherArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    return !contains(&shared_subdirs, rest[0..slash]);
}

fn isForbiddenImport(arena: std.mem.Allocator, role: Role, self_file: []const u8, dir: []const u8, target: []const u8) !bool {
    if (!std.mem.endsWith(u8, target, ".zig")) return false;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
    if (std.mem.eql(u8, resolved, self_file)) return false;

    if (role == .ssm_cache) {
        return !contains(&allowed_ssm_cache, resolved);
    }

    if (isOtherArchPath(resolved)) return true;
    if (role != .vision_no_plan and contains(&forbidden_upper_shared, resolved)) return true;

    const in_qwen4 = std.mem.startsWith(u8, resolved, "src/qwen4/");
    const is_msl = std.mem.eql(u8, resolved, "src/qwen4/msl.zig") or std.mem.eql(u8, resolved, "src/qwen4/qwen4_state.zig");
    return switch (role) {
        .ssm_cache => unreachable,
        .msl => in_qwen4,
        .common, .attn_kernels, .qsa_state => in_qwen4 and !is_msl,
        .qsa_select, .qsa_gather => in_qwen4 and !is_msl and !contains(&allowed_qsa_tier1, resolved),
        .qsa_attn => in_qwen4 and !is_msl and !contains(&allowed_qsa_attn_qwen4, resolved),
        .qsa => in_qwen4 and !is_msl and !contains(&allowed_qsa_qwen4, resolved),
        .plan_exec => in_qwen4 and !is_msl and !contains(&allowed_plan_exec_qwen4, resolved),
        .attn => in_qwen4 and !is_msl and !contains(&allowed_attn_qwen4, resolved),
        .moe => in_qwen4 and !is_msl and !contains(&allowed_moe_qwen4, resolved),
        .mtp => in_qwen4 and !is_msl and !contains(&allowed_mtp_qwen4, resolved),
        .forward_no_plan, .vision_no_plan => std.mem.eql(u8, resolved, "src/qwen4/qwen4_plan.zig"),
        .decoupled_low => contains(&forbidden_upward_qwen4_low, resolved),
    };
}
