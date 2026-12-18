//! Rule `model-load-leaf-import`: modules under `src/model_load/` must remain strictly acyclic
//! and respect host/GPU layering:
//! - No module under `src/model_load/` may `@import` `src/model_load.zig`, `src/server.zig` or
//!   the HTTP layer, `src/scheduler.zig`, `src/slot_admission.zig`, CLI/entrypoint drivers, or
//!   concrete architecture folders (`src/<arch>/...`).
//! - Within `src/model_load/`, dependencies flow strictly downward:
//!     Tier 0: `settings.zig` (host-tier, MLX/GPU-free; no other `model_load/*` imports)
//!     Tier 1: `streaming.zig`, `weights.zig`, `prefix_attach.zig` (only `settings.zig` in `model_load/`)
//!     Tier 2: `cooler_lifecycle.zig` (only `settings.zig`, `weights.zig` in `model_load/`)
//!     Tier 3: `warmup.zig` (only `settings.zig`, `weights.zig`, `cooler_lifecycle.zig` in `model_load/`)
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "model-load-leaf-import";
pub const reason = "model_load/ leaf modules remain strictly acyclic, never import model_load.zig, server/scheduler/arch folders, and keep settings.zig host-tier";

const forbidden_files = [_][]const u8{
    "src/model_load.zig",
    "src/server.zig",
    "src/http_conn.zig",
    "src/anthropic.zig",
    "src/gemini.zig",
    "src/gemini_api.zig",
    "src/responses_api.zig",
    "src/generation_stream.zig",
    "src/completions.zig",
    "src/models_api.zig",
    "src/settings_api.zig",
    "src/request_policy.zig",
    "src/request_media.zig",
    "src/scheduler.zig",
    "src/slot_admission.zig",
    "src/main.zig",
    "src/kld.zig",
    "src/bench.zig",
};

const settings_forbidden_gpu = [_][]const u8{
    "src/mlx.zig",
    "src/trunk.zig",
    "src/model_handle.zig",
    "src/gpu_mem.zig",
    "src/kv_cache.zig",
    "src/cooler_side.zig",
    "src/cooler_warm.zig",
    "src/vision.zig",
    "src/generate.zig",
    "src/text/tokenizer.zig",
    "src/chat.zig",
    "src/arch/load.zig",
    "src/arch/cooler.zig",
    "src/arch/cooler_pipelines.zig",
    "src/arch/arch_state.zig",
    "src/arch/handle.zig",
    "src/arch/sched.zig",
    "src/arch/serve.zig",
    "src/arch/prefix.zig",
    "src/arch/media.zig",
    "src/arch/drafter.zig",
};

const tier1_files = [_][]const u8{
    "src/model_load/streaming.zig",
    "src/model_load/weights.zig",
    "src/model_load/prefix_attach.zig",
};

const tier2_allowed = [_][]const u8{
    "src/model_load/settings.zig",
    "src/model_load/weights.zig",
};

const tier3_allowed = [_][]const u8{
    "src/model_load/settings.zig",
    "src/model_load/weights.zig",
    "src/model_load/cooler_lifecycle.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by a model_load leaf module.
const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
    "model_load",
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
    if (!std.mem.startsWith(u8, report.file, "src/model_load/")) return;

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): model_load/ leaves must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, report.file, dir, target)) orelse continue;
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
) !?[]const u8 {
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

    if (inList(&forbidden_files, resolved)) {
        return "model_load/ leaf modules cannot import model_load.zig, server/HTTP, scheduler, or entrypoints";
    }
    if (std.mem.startsWith(u8, resolved, "src/")) {
        const rest = resolved["src/".len..];
        if (std.mem.indexOfScalar(u8, rest, '/')) |slash| {
            if (!inList(&shared_subdirs, rest[0..slash])) {
                return "model_load/ leaf modules cannot import concrete architecture folders";
            }
        }
    }

    if (std.mem.eql(u8, file, "src/model_load/settings.zig")) {
        if (std.mem.startsWith(u8, resolved, "src/model_load/")) {
            return "host-tier model_load/settings.zig cannot import other model_load/ modules";
        }
        if (inList(&settings_forbidden_gpu, resolved)) {
            return "host-tier model_load/settings.zig must stay MLX/GPU-free";
        }
        return null;
    }

    if (!std.mem.startsWith(u8, resolved, "src/model_load/")) return null;

    if (inList(&tier1_files, file)) {
        if (!std.mem.eql(u8, resolved, "src/model_load/settings.zig") and !std.mem.eql(u8, resolved, "src/model_load/params.zig")) {
            return "Tier-1 model_load/ leaf may only import model_load/{settings,params}.zig within model_load/";
        }
    } else if (std.mem.eql(u8, file, "src/model_load/cooler_lifecycle.zig")) {
        if (!inList(&tier2_allowed, resolved)) {
            return "model_load/cooler_lifecycle.zig may only import settings.zig or weights.zig within model_load/";
        }
    } else if (std.mem.eql(u8, file, "src/model_load/warmup.zig")) {
        if (!inList(&tier3_allowed, resolved)) {
            return "model_load/warmup.zig may only import settings.zig, weights.zig, or cooler_lifecycle.zig within model_load/";
        }
    }
    return null;
}
