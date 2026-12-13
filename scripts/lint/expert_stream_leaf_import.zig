//! Rule `expert-stream-leaf-import`: modules under `src/expert_stream/` and sibling streaming
//! leaves must remain strictly acyclic:
//! - No module under `src/expert_stream/` may `@import` `src/expert_stream.zig`, runtime/server/
//!   loader callers, arch-dispatch/state seams, or concrete architecture folders (`src/<arch>/...`).
//! - Within `src/expert_stream/`, dependencies flow strictly downward:
//!     `cache.zig` / `metrics.zig` (pure host-tier, MLX/IO-free)
//!       -> `store.zig`
//!       -> `slabs.zig`
//!       -> `txn.zig`
//!       -> `prefetch.zig`
//!       -> orchestrator helpers (`prepare.zig`, `bulk.zig`, `borrow.zig`, `prefetch_ctl.zig`,
//!          `spec.zig`, `decode_overlap.zig` — no lateral cross-imports among themselves)
//! - Sibling streaming leaves (`expert_plan.zig`, `expert_store.zig`, `expert_quant.zig`,
//!   `expert_io.zig`, `expert_drop.zig`, `expert_usage.zig`, `expert_stats.zig`,
//!   `expert_bf16_kernels.zig`, `prefetch_plan.zig`, `ngram_store.zig`, `streaming_budget.zig`)
//!   must never `@import` `src/expert_stream.zig` or anything under `src/expert_stream/`.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "expert-stream-leaf-import";
pub const reason = "expert_stream/ leaf modules and sibling streaming leaves remain acyclic and respect strict host/GPU layering";

const forbidden_files = [_][]const u8{
    "src/expert_stream.zig",
    "src/scheduler.zig",
    "src/server.zig",
    "src/model_load.zig",
    "src/bills.zig",
    "src/billing/root.zig",
    "src/generate.zig",
    "src/trunk.zig",
    "src/trunk_moe.zig",
    "src/cooler_warm.zig",
    "src/arch_host.zig",
    "src/arch_host_stub.zig",
    "src/arch/sched.zig",
    "src/arch/handle.zig",
    "src/arch/config.zig",
    "src/arch/traits.zig",
    "src/arch/registry.zig",
    "src/arch/prefix.zig",
};

const sibling_streaming_leaves = [_][]const u8{
    "src/expert_plan.zig",
    "src/expert_store.zig",
    "src/expert_quant.zig",
    "src/expert_io.zig",
    "src/expert_drop.zig",
    "src/expert_usage.zig",
    "src/expert_stats.zig",
    "src/expert_bf16_kernels.zig",
    "src/prefetch_plan.zig",
    "src/ngram_store.zig",
    "src/streaming_budget.zig",
    "src/billing/budget.zig",
};

const orchestrator_helpers = [_][]const u8{
    "src/expert_stream/prepare.zig",
    "src/expert_stream/bulk.zig",
    "src/expert_stream/borrow.zig",
    "src/expert_stream/prefetch_ctl.zig",
    "src/expert_stream/spec.zig",
    "src/expert_stream/decode_overlap.zig",
};

const store_forbidden = [_][]const u8{
    "src/tensor/core.zig",
    "src/expert_stream/slabs.zig",
    "src/expert_stream/txn.zig",
    "src/expert_stream/prefetch.zig",
} ++ orchestrator_helpers;

const slabs_forbidden = [_][]const u8{
    "src/tensor/core.zig",
    "src/expert_stream/txn.zig",
    "src/expert_stream/prefetch.zig",
} ++ orchestrator_helpers;

const txn_forbidden = [_][]const u8{
    "src/expert_stream/prefetch.zig",
} ++ orchestrator_helpers;

const prefetch_forbidden = orchestrator_helpers;

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by an expert_stream leaf module.
const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "expert_stream",
    "scheduler",
    "spec",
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
    const in_leaf_dir = std.mem.startsWith(u8, report.file, "src/expert_stream/");
    const in_sibling_leaf = !in_leaf_dir and inList(&sibling_streaming_leaves, report.file);
    if (!in_leaf_dir and !in_sibling_leaf) return;

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): expert_stream leaves must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, report.file, dir, target, in_leaf_dir)) orelse continue;
        try report.add(tree, imp.token, key, "forbidden leaf @import(\"{s}\"): {s}", .{ target, why });
    }
}

fn inList(list: []const []const u8, item: []const u8) bool {
    for (list) |entry| {
        if (std.mem.eql(u8, entry, item)) return true;
    }
    return false;
}

fn violationFor(
    arena: std.mem.Allocator,
    file: []const u8,
    dir: []const u8,
    target: []const u8,
    in_leaf_dir: bool,
) !?[]const u8 {
    if (in_leaf_dir and (std.mem.eql(u8, file, "src/expert_stream/cache.zig") or std.mem.eql(u8, file, "src/expert_stream/metrics.zig"))) {
        if (!std.mem.eql(u8, target, "std") and !std.mem.eql(u8, target, "builtin")) {
            return "host-tier expert_stream leaves must stay pure std-only (no MLX/IO/runtime imports)";
        }
        return null;
    }
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

    if (!in_leaf_dir) {
        if (std.mem.eql(u8, resolved, "src/expert_stream.zig") or std.mem.startsWith(u8, resolved, "src/expert_stream/")) {
            return "sibling streaming leaves cannot import expert_stream.zig or expert_stream/*";
        }
        return null;
    }

    if (inList(&forbidden_files, resolved)) {
        return "expert_stream/ leaf modules cannot import expert_stream.zig, runtime/server callers, or arch seams";
    }
    if (std.mem.startsWith(u8, resolved, "src/")) {
        const rest = resolved["src/".len..];
        if (std.mem.indexOfScalar(u8, rest, '/')) |slash| {
            if (!inList(&shared_subdirs, rest[0..slash])) {
                return "expert_stream/ leaf modules cannot import concrete architecture folders";
            }
        }
    }

    if (std.mem.eql(u8, file, "src/expert_stream/store.zig")) {
        if (inList(&store_forbidden, resolved)) {
            return "expert_stream/store.zig cannot import higher expert_stream leaves or tensor/core.zig";
        }
    } else if (std.mem.eql(u8, file, "src/expert_stream/slabs.zig")) {
        if (inList(&slabs_forbidden, resolved)) {
            return "expert_stream/slabs.zig cannot import higher expert_stream leaves or tensor/core.zig";
        }
    } else if (std.mem.eql(u8, file, "src/expert_stream/txn.zig")) {
        if (inList(&txn_forbidden, resolved)) {
            return "expert_stream/txn.zig cannot import prefetch.zig or higher orchestrator helpers";
        }
    } else if (std.mem.eql(u8, file, "src/expert_stream/prefetch.zig")) {
        if (inList(&prefetch_forbidden, resolved)) {
            return "expert_stream/prefetch.zig cannot import higher orchestrator helpers";
        }
    } else if (inList(&orchestrator_helpers, file)) {
        if (!std.mem.eql(u8, file, resolved) and inList(&orchestrator_helpers, resolved)) {
            return "expert_stream orchestrator helpers cannot cross-import each other";
        }
    }
    return null;
}
