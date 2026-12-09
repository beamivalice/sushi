//! Rule `scheduler-leaf-import`: any module under `src/scheduler/` must remain an acyclic leaf and
//! never `@import` `src/scheduler.zig`, `src/server.zig`, scheduler-coupled sibling callers
//! (`slot_outcome.zig`, `slot_admission.zig`, `static_bill.zig`, `vision_queue.zig`, `mtp_tick.zig`),
//! speculation round/policy/dispatch modules (`mtp_round.zig`, `mtp_policy.zig`, `drafter_round.zig`,
//! `dflash_round.zig`, `arch/spec_dispatch.zig`), arch-dispatch/state seams
//! (`arch/{sched,arch_state,registry,prefix,serve,load,cooler}.zig`), or concrete architecture
//! folders (`src/<arch>/...`), directly, via relative paths, or in tests.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "scheduler-leaf-import";
pub const reason = "scheduler/ leaf modules remain acyclic and never @import scheduler.zig, server.zig, spec dispatch/rounds, or architecture modules";

const forbidden_files = [_][]const u8{
    "src/scheduler.zig",
    "src/server.zig",
    "src/slot_outcome.zig",
    "src/slot_admission.zig",
    "src/static_bill.zig",
    "src/billing/static_bill.zig",
    "src/vision_queue.zig",
    "src/mtp_tick.zig",
    "src/mtp_round.zig",
    "src/mtp_policy.zig",
    "src/drafter_round.zig",
    "src/dflash_round.zig",
    "src/arch/spec_dispatch.zig",
    "src/arch/sched.zig",
    "src/arch/arch_state.zig",
    "src/arch/registry.zig",
    "src/arch/prefix.zig",
    "src/arch/serve.zig",
    "src/arch/load.zig",
    "src/arch/cooler.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by a scheduler leaf module.
const shared_subdirs = [_][]const u8{
    "billing",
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
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!std.mem.startsWith(u8, report.file, "src/scheduler/")) return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): scheduler/ leaf modules must use static literal imports", .{});
            continue;
        };
        if (!try isForbiddenImport(arena, dir, target)) continue;
        try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): scheduler/ leaf modules cannot import scheduler.zig, server.zig, or architecture modules", .{target});
    }
}

fn isSharedSubdir(subdir: []const u8) bool {
    for (shared_subdirs) |allowed| {
        if (std.mem.eql(u8, subdir, allowed)) return true;
    }
    return false;
}

fn isForbiddenImport(arena: std.mem.Allocator, dir: []const u8, target: []const u8) !bool {
    if (!std.mem.endsWith(u8, target, ".zig")) return false;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
    for (forbidden_files) |bad| {
        if (std.mem.eql(u8, resolved, bad)) return true;
    }
    if (!std.mem.startsWith(u8, resolved, "src/")) return false;
    const rest = resolved["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    return !isSharedSubdir(rest[0..slash]);
}
