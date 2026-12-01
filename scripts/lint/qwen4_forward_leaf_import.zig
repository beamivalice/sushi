//! Rule `qwen4-forward-leaf-import`: enforces the strict acyclic downward DAG among the extracted
//! `src/qwen4/` forward leaf modules and guards decoupled Qwen4 low-level leaves against upward
//! imports back into `src/qwen4/qwen4_forward.zig` or cross-architecture imports:
//!
//!   Tier 0 (pure leaves; ZERO sibling `src/qwen4/*.zig` imports):
//!     - `src/qwen4/qwen4_common.zig`
//!     - `src/qwen4/qwen4_attn_kernels.zig`
//!   Tier 1 (disjoint forward leaves; strictly downward to Tier 0 + listed Qwen4 subsystems):
//!     - `src/qwen4/qwen4_attn.zig` -> Tier 0 + `qwen4_{gdn,qsa,qsa_attn,qsa_gather}.zig`
//!     - `src/qwen4/qwen4_moe.zig`  -> `qwen4_common.zig` + `qwen4_hc.zig` (disjoint from `qwen4_attn`)
//!   Tier 2 (MTP head & draft rerank leaf; never imports `qwen4_forward.zig` or upper seams):
//!     - `src/qwen4/qwen4_mtp.zig`  -> Tier 0-1 (`qwen4_common`, `qwen4_attn`, `qwen4_moe`) +
//!                                     `qwen4_{hc,qsa_state,store,plan}.zig`
//!   Decoupled Qwen4 low-level leaves (never import `qwen4_forward.zig`, `qwen4_attn.zig`, `qwen4_moe.zig`,
//!   or cross-arch folders; all except `qwen4_qsa_state.zig` tests also never import `qwen4_mtp.zig`):
//!     - `qwen4_{exp,gdn,hc,qsa,qsa_attn,qsa_gather,qsa_state,store,bill}.zig`, `metallib.zig`
//!
//! Checked across top-level imports, function bodies, and test blocks.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "qwen4-forward-leaf-import";
pub const reason = "extracted qwen4 forward leaves obey a strict acyclic downward DAG and never @import qwen4_forward.zig, upper seams, or other architecture modules";

const Role = enum {
    common,
    attn_kernels,
    attn,
    moe,
    mtp,
    decoupled_low,
    qsa_state,
};

fn roleOf(file: []const u8) ?Role {
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_common.zig")) return .common;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_attn_kernels.zig")) return .attn_kernels;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_attn.zig")) return .attn;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_moe.zig")) return .moe;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_mtp.zig")) return .mtp;
    if (std.mem.eql(u8, file, "src/qwen4/qwen4_qsa_state.zig")) return .qsa_state;
    if (contains(&decoupled_low_leaves, file)) return .decoupled_low;
    return null;
}

const decoupled_low_leaves = [_][]const u8{
    "src/qwen4/qwen4_exp.zig",
    "src/qwen4/qwen4_gdn.zig",
    "src/qwen4/qwen4_hc.zig",
    "src/qwen4/qwen4_qsa.zig",
    "src/qwen4/qwen4_qsa_attn.zig",
    "src/qwen4/qwen4_qsa_gather.zig",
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
    "src/qwen4/qwen4_plan.zig",
};

const forbidden_upper_shared = [_][]const u8{
    "src/scheduler.zig",
    "src/server.zig",
};

const forbidden_upward_qwen4_low = [_][]const u8{
    "src/qwen4/qwen4_forward.zig",
    "src/qwen4/qwen4_attn.zig",
    "src/qwen4/qwen4_moe.zig",
    "src/qwen4/qwen4_mtp.zig",
};

const forbidden_upward_qsa_state = [_][]const u8{
    "src/qwen4/qwen4_forward.zig",
    "src/qwen4/qwen4_attn.zig",
    "src/qwen4/qwen4_moe.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` besides `qwen4`
/// is a foreign concrete architecture folder and cannot be imported by a Qwen4 leaf.
const shared_subdirs = [_][]const u8{
    "qwen4",
    "expert_stream",
    "scheduler",
    "arch",
    "tensor",
    "exl3",
    "exl3_ubench",
    "encoder",
    "kernels",
    "template",
    "tp",
    "sushibar",
    "assets",
    "fixtures",
    "webui",
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const role = roleOf(report.file) orelse return;
    const owners = try rule.owners(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    var t: u32 = 0;
    while (t + 2 < tree.tokens.len) : (t += 1) {
        if (tree.tokenTag(t) != .builtin) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(t), "@import")) continue;
        if (tree.tokenTag(t + 1) != .l_paren) continue;
        if (tree.tokenTag(t + 2) != .string_literal) continue;
        const lit = tree.tokenSlice(t + 2);
        if (lit.len < 2) continue;
        const target = lit[1 .. lit.len - 1];
        if (!isForbiddenImport(arena, role, report.file, dir, target)) continue;
        const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
        try report.add(tree, t, key, "forbidden leaf @import(\"{s}\"): violates acyclic qwen4 forward leaf layering", .{target});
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

fn isForbiddenImport(arena: std.mem.Allocator, role: Role, self_file: []const u8, dir: []const u8, target: []const u8) bool {
    if (!std.mem.endsWith(u8, target, ".zig")) return false;
    const resolved = std.fs.path.resolvePosix(arena, &.{ dir, target }) catch return true;
    if (std.mem.eql(u8, resolved, self_file)) return false;
    if (isOtherArchPath(resolved)) return true;
    if (contains(&forbidden_upper_shared, resolved)) return true;

    const in_qwen4 = std.mem.startsWith(u8, resolved, "src/qwen4/");
    return switch (role) {
        .common, .attn_kernels => in_qwen4,
        .attn => in_qwen4 and !contains(&allowed_attn_qwen4, resolved),
        .moe => in_qwen4 and !contains(&allowed_moe_qwen4, resolved),
        .mtp => in_qwen4 and !contains(&allowed_mtp_qwen4, resolved),
        .decoupled_low => contains(&forbidden_upward_qwen4_low, resolved),
        .qsa_state => contains(&forbidden_upward_qsa_state, resolved),
    };
}
