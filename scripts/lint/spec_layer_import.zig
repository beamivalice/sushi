//! Rule `spec-layer-import`: enforces speculation paradigm separation, cycle elimination,
//! Rank 0..2 arch-neutrality, and zero `anytype` leaks across the speculation seam:
//!
//! 1. **Zero cross-paradigm imports** (autoregressive MTP ↮ parallel block drafters ↮ legacy 1.x DFlash2):
//!    - MTP modules (`mtp_policy`, `mtp_round`, `mtp_tick`, `mtp_group_planner`, `mtp_group_cost`) never
//!      import block-drafter (`drafter_round`, `group_sched`, `drafter_rows`, `group_spec_policy`) or
//!      DFlash2 (`dflash_round`, `dflash_policy`, `dflash`, `glm5_generate`, `glm5_rows_tick`) modules.
//!    - Block-drafter modules (`drafter_round`, `group_sched`, `drafter_rows`, `group_spec_policy`) never
//!      import MTP (`mtp_policy`, `mtp_round`, `mtp_tick`, `mtp_group_planner`, `mtp_group_cost`) or
//!      DFlash2 round (`dflash_round`, `dflash`, `glm5_generate`, `glm5_rows_tick`) modules.
//!    - Legacy DFlash2 modules (`dflash_round`, `dflash_policy`, `glm5_generate`, `glm5_rows_tick`) never
//!      import MTP (`mtp_policy`, `mtp_round`, `mtp_tick`, `mtp_group_planner`, `mtp_group_cost`) or
//!      block-drafter (`drafter_round`, `group_sched`, `group_spec_policy`) modules.
//! 2. **Scheduler & outcome decoupling**: `src/scheduler.zig` and `src/slot_outcome.zig` never directly
//!    import `mtp_round.zig`, `mtp_policy.zig`, `drafter_round.zig`, or `dflash_round.zig`.
//! 3. **Acyclic `generate <-> arch/*` split**:
//!    - `src/generate.zig` never imports `src/arch/spec_dispatch.zig`, `src/arch/registry.zig`, or
//!      `src/arch/drafter_rounds.zig`.
//!    - Trunk-level arch drafters (`dsv41_drafter`, `hy4_drafter_head`, `qwen4_drafter`, `qwen4_mtp_batch`,
//!      `mimo2_drafter`, `glm5_drafter`) never import `generate.zig`, round runners, or `arch/spec_dispatch.zig`.
//! 4. **Rank 0 MLX-free host leaves** (`spec_kind`, `spec_cost_gate`, `spec_stats`, `mtp_depth_bounds`,
//!    `mtp_group_cost`, `mtp_group_planner`, `dflash_policy`, `group_spec_policy`, `sched_policy`):
//!    never import MLX/runtime modules, `src/arch/*`, or concrete `src/<arch>/*`.
//! 5. **Zero arch names in Rank 0..2 shared spec modules** (`spec_kind`, `spec_cost_gate`, `spec_stats`,
//!    `spec_types`, `spec_commit`, `mtp_depth_bounds`, `dflash_policy`, `drafter_rows`,
//!    `group_spec_policy`, `round_meter`): never import concrete `src/<arch>/*` and never mention
//!    concrete architecture names in AST identifier or string-literal tokens.
//! 6. **Zero `anytype`** in `src/arch/drafter.zig` and `src/arch/spec_dispatch.zig`.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "spec-layer-import";
pub const reason = "speculation paradigms remain separated, Rank 0..2 shared spec modules stay arch-free, trunk drafters stay acyclic, and arch/drafter + arch/spec_dispatch forbid anytype";

const mtp_modules = [_][]const u8{
    "src/mtp_policy.zig",
    "src/mtp_round.zig",
    "src/mtp_tick.zig",
    "src/mtp_group_planner.zig",
    "src/mtp_group_cost.zig",
};

const block_modules = [_][]const u8{
    "src/drafter_round.zig",
    "src/group_sched.zig",
    "src/drafter_rows.zig",
    "src/group_spec_policy.zig",
};

const dflash_modules = [_][]const u8{
    "src/dflash_round.zig",
    "src/dflash_policy.zig",
    "src/glm5/glm5_generate.zig",
    "src/glm5/glm5_rows_tick.zig",
};

const mtp_forbidden = [_][]const u8{
    "src/drafter_round.zig",
    "src/group_sched.zig",
    "src/drafter_rows.zig",
    "src/group_spec_policy.zig",
    "src/dflash_round.zig",
    "src/dflash_policy.zig",
    "src/dflash.zig",
    "src/glm5/glm5_generate.zig",
    "src/glm5/glm5_rows_tick.zig",
};

const block_forbidden = [_][]const u8{
    "src/mtp_policy.zig",
    "src/mtp_round.zig",
    "src/mtp_tick.zig",
    "src/mtp_group_planner.zig",
    "src/mtp_group_cost.zig",
    "src/dflash_round.zig",
    "src/dflash.zig",
    "src/glm5/glm5_generate.zig",
    "src/glm5/glm5_rows_tick.zig",
};

const dflash_forbidden = [_][]const u8{
    "src/mtp_policy.zig",
    "src/mtp_round.zig",
    "src/mtp_tick.zig",
    "src/mtp_group_planner.zig",
    "src/mtp_group_cost.zig",
    "src/drafter_round.zig",
    "src/group_sched.zig",
    "src/group_spec_policy.zig",
};

const scheduler_callers = [_][]const u8{
    "src/scheduler.zig",
    "src/slot_outcome.zig",
};

const scheduler_forbidden_spec = [_][]const u8{
    "src/mtp_round.zig",
    "src/mtp_policy.zig",
    "src/drafter_round.zig",
    "src/dflash_round.zig",
};

const trunk_drafters = [_][]const u8{
    "src/dsv41/dsv41_drafter.zig",
    "src/hy4flash/hy4_drafter_head.zig",
    "src/step5/step5_drafter_head.zig",
    "src/qwen4/qwen4_drafter.zig",
    "src/qwen4/qwen4_mtp_batch.zig",
    "src/mimo2/mimo2_drafter.zig",
    "src/glm5/glm5_drafter.zig",
};

const trunk_drafter_forbidden = [_][]const u8{
    "src/generate.zig",
    "src/drafter_round.zig",
    "src/dflash_round.zig",
    "src/mtp_round.zig",
    "src/mtp_policy.zig",
    "src/arch/spec_dispatch.zig",
    "src/arch/drafter_rounds.zig",
    "src/glm5/glm5_generate.zig",
    "src/dsv41/dsv41_dspark.zig",
    "src/hy4flash/hy4_drafter.zig",
    "src/step5/step5_drafter.zig",
};

const generate_forbidden = [_][]const u8{
    "src/arch/spec_dispatch.zig",
    "src/arch/registry.zig",
    "src/arch/drafter_rounds.zig",
};

const rank0_mlx_free_leaves = [_][]const u8{
    "src/spec/types.zig",
    "src/spec/cost_model.zig",
    "src/spec/planner.zig",
    "src/spec_kind.zig",
    "src/spec_cost_gate.zig",
    "src/spec_stats.zig",
    "src/mtp_depth_bounds.zig",
    "src/mtp_group_cost.zig",
    "src/mtp_group_planner.zig",
    "src/dflash_policy.zig",
    "src/group_spec_policy.zig",
    "src/sched_policy.zig",
};

const mlx_runtime_forbidden = [_][]const u8{
    "src/mlx.zig",
    "src/trunk.zig",
    "src/model_handle.zig",
    "src/gpu_mem.zig",
    "src/kv_cache.zig",
    "src/generate.zig",
};

const arch_neutral_shared = [_][]const u8{
    "src/spec/types.zig",
    "src/spec/cost_model.zig",
    "src/spec/planner.zig",
    "src/spec/commit.zig",
    "src/spec/decode_state.zig",
    "src/spec/logprobs.zig",
    "src/spec_kind.zig",
    "src/spec_cost_gate.zig",
    "src/spec_stats.zig",
    "src/spec_types.zig",
    "src/spec_commit.zig",
    "src/mtp_depth_bounds.zig",
    "src/dflash_policy.zig",
    "src/drafter_rows.zig",
    "src/group_spec_policy.zig",
    "src/round_meter.zig",
};

const no_anytype_files = [_][]const u8{
    "src/arch/drafter.zig",
    "src/arch/spec_dispatch.zig",
};

const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "scheduler",
    "arch",
    "tensor",
    "exl3",
    "exl3_ubench",
    "encoder",
    "kernels",
    "template",
    "text",
    "tool_calls",
    "tp",
    "sushibar",
    "assets",
    "fixtures",
    "webui",
    "model_load",
    "expert_stream",
    "spec",
};

const forbidden_arch_names = [_][]const u8{
    "qwen4",
    "qwen",
    "dsv41",
    "deepseek",
    "hy4flash",
    "hy4",
    "step5",
    "glm5",
    "glm",
    "mimo2",
    "mimo",
};

fn containsPath(list: []const []const u8, path: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, path)) return true;
    }
    return false;
}

fn isConcreteArchPath(resolved: []const u8) bool {
    if (!std.mem.startsWith(u8, resolved, "src/")) return false;
    const rest = resolved["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    const subdir = rest[0..slash];
    for (shared_subdirs) |allowed| {
        if (std.mem.eql(u8, subdir, allowed)) return false;
    }
    return true;
}

fn containsArchWord(text: []const u8) ?[]const u8 {
    // Split text on non-alphanumeric boundaries (e.g. `_`, `-`, `/`, `.`, spaces) and check
    // each segment case-insensitively (plus camelCase word starts) for forbidden arch names.
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        const start = i;
        while (i < text.len and std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        if (i == start) break;
        const word = text[start..i];
        // Check whole word and camelCase sub-segments (e.g. `qwen4Head` -> `qwen4`, `Head`).
        var seg_start: usize = 0;
        while (seg_start < word.len) {
            var seg_end: usize = seg_start + 1;
            while (seg_end < word.len and !((std.ascii.isLower(word[seg_end - 1]) or std.ascii.isDigit(word[seg_end - 1])) and std.ascii.isUpper(word[seg_end]))) : (seg_end += 1) {}
            const seg = word[seg_start..seg_end];
            for (forbidden_arch_names) |arch_name| {
                if (std.ascii.eqlIgnoreCase(seg, arch_name) or std.ascii.eqlIgnoreCase(word, arch_name)) return arch_name;
            }
            seg_start = seg_end;
        }
    }
    return null;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const is_mtp = containsPath(&mtp_modules, report.file);
    const is_block = containsPath(&block_modules, report.file);
    const is_dflash = containsPath(&dflash_modules, report.file);
    const is_sched_caller = containsPath(&scheduler_callers, report.file);
    const is_trunk_drafter = containsPath(&trunk_drafters, report.file);
    const is_generate = std.mem.eql(u8, report.file, "src/generate.zig");
    const is_rank0 = containsPath(&rank0_mlx_free_leaves, report.file);
    const is_arch_neutral = containsPath(&arch_neutral_shared, report.file);
    const is_no_anytype = containsPath(&no_anytype_files, report.file);

    if (!is_mtp and !is_block and !is_dflash and !is_sched_caller and !is_trunk_drafter and !is_generate and !is_rank0 and !is_arch_neutral and !is_no_anytype) return;

    const owners = try rule.owners(arena, tree);

    if (is_no_anytype) {
        for (0..tree.tokens.len) |idx| {
            const tok: u32 = @intCast(idx);
            if (tree.tokenTag(tok) != .keyword_anytype) continue;
            const key = if (rule.ownerOf(owners.items, tok)) |o| o.key else "-";
            try report.add(tree, tok, key, "forbidden anytype in speculation seam {s}: use concrete types", .{report.file});
        }
    }

    if (is_arch_neutral) {
        for (0..tree.tokens.len) |idx| {
            const tok: u32 = @intCast(idx);
            const tag = tree.tokenTag(tok);
            if (tag != .identifier and tag != .string_literal and tag != .multiline_string_literal_line) continue;
            const slice = tree.tokenSlice(tok);
            if (containsArchWord(slice)) |arch_name| {
                const key = if (rule.ownerOf(owners.items, tok)) |o| o.key else "-";
                try report.add(tree, tok, key, "forbidden arch name '{s}' in Rank 0..2 shared spec module {s}", .{ arch_name, report.file });
            }
        }
    }

    if (!is_mtp and !is_block and !is_dflash and !is_sched_caller and !is_trunk_drafter and !is_generate and !is_rank0 and !is_arch_neutral) return;

    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): speculation modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (std.mem.eql(u8, resolved, report.file)) continue;

        if (is_mtp and containsPath(&mtp_forbidden, resolved)) {
            try report.add(tree, imp.token, key, "forbidden cross-paradigm @import(\"{s}\"): MTP modules cannot import block-drafter or DFlash2 modules", .{target});
        }
        if (is_block and containsPath(&block_forbidden, resolved)) {
            try report.add(tree, imp.token, key, "forbidden cross-paradigm @import(\"{s}\"): block-drafter modules cannot import MTP or DFlash2 round modules", .{target});
        }
        if (is_dflash and containsPath(&dflash_forbidden, resolved)) {
            try report.add(tree, imp.token, key, "forbidden cross-paradigm @import(\"{s}\"): DFlash2 modules cannot import MTP or block-drafter modules", .{target});
        }
        if (is_sched_caller and containsPath(&scheduler_forbidden_spec, resolved)) {
            try report.add(tree, imp.token, key, "forbidden direct spec-round @import(\"{s}\"): route through arch/spec_dispatch.zig", .{target});
        }
        if (is_trunk_drafter and containsPath(&trunk_drafter_forbidden, resolved)) {
            try report.add(tree, imp.token, key, "forbidden upward/cycle @import(\"{s}\"): trunk-level arch drafter cannot import generate or round runners", .{target});
        }
        if (is_generate and containsPath(&generate_forbidden, resolved)) {
            try report.add(tree, imp.token, key, "forbidden cycle @import(\"{s}\"): generate.zig cannot import arch registry or round dispatch seams", .{target});
        }
        if (is_rank0) {
            if (containsPath(&mlx_runtime_forbidden, resolved) or std.mem.startsWith(u8, resolved, "src/arch/") or isConcreteArchPath(resolved)) {
                try report.add(tree, imp.token, key, "forbidden runtime/arch @import(\"{s}\"): Rank 0 leaf {s} must stay MLX-free and arch-free", .{ target, report.file });
            }
        } else if (is_arch_neutral and isConcreteArchPath(resolved)) {
            try report.add(tree, imp.token, key, "forbidden arch @import(\"{s}\"): shared spec module {s} cannot import concrete arch folders", .{ target, report.file });
        }
    }
}
