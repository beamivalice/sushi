//! Rule `cache-cycle-layer`: full-AST import layering rule (`rule.collectImports`, including
//! function bodies, comptime blocks, nested containers, and tests; fails closed on non-literal
//! `@import(...)`) locking acyclicity across:
//!
//! 1. Pure host/config leaves:
//!    - `src/setting_source.zig`: pure std-only leaf (forbids all `.zig` imports).
//!    - `src/prefix_policy.zig`: pure std-only leaf (forbids all `.zig` imports).
//!    - `src/kv_quant_config.zig`: host-tier leaf (allows only `src/setting_source.zig`).
//!
//! 2. Global cycle-cut leaves:
//!    - `src/kv_quant.zig`: never imports `settings_resolve.zig`, `trunk*.zig`, `model*.zig`,
//!      `scheduler*`, `server*`, `bills*`, `prefix_cache*`, `kv_disk_*`, `tensor/*`, `arch/*`,
//!      or concrete `src/<arch>/*`.
//!    - `src/nax_gate.zig`: never imports `trunk*.zig`, `verify_*.zig`, `settings_resolve.zig`,
//!      `model*.zig`, `scheduler*`, `server*`, `bills*`, `prefix_cache*`, `kv_disk_*`, `tensor/*`,
//!      `arch/*`, or concrete `src/<arch>/*`.
//!    - `src/round_cost.zig`: never imports `mlx.zig`, `trunk*.zig`, `scheduler*`, `server*`,
//!      `prefix_cache*`, `kv_disk_*`, `tensor/*`, `arch/*`, or concrete `src/<arch>/*`.
//!    - `src/update.zig`: never imports `version.zig`, `mlx.zig`, `trunk*.zig`, `arch/*`, or
//!      concrete `src/<arch>/*`.
//!    - `src/mtp_qmv.zig`: never imports `expert_quant.zig`, `expert_store.zig`, `trunk*.zig`,
//!      `arch/*`, or concrete `src/<arch>/*`.
//!    - `src/fp8_block.zig`: never imports `trunk*.zig`, `arch/*`, or concrete `src/<arch>/*`.
//!
//! 3. Strict `kv_disk_*` DAG (`self_rank > target_rank`, no peer/upward imports, no `prefix_cache*`,
//!    `scheduler*`, `server.zig`, `model_load*`, or concrete `src/<arch>/*`):
//!    - Rank 0: `src/disk_format.zig`, `src/kv_disk_writer.zig` (MLX/trunk/arch/model-free)
//!    - Rank 1: `src/disk_placement.zig` (MLX/trunk/arch/model/`kv_disk_fs`-free),
//!              `src/kv_disk_fs.zig` (trunk/arch/model-free)
//!    - Rank 2: `src/kv_disk_types.zig` (MLX/trunk/arch/model-free)
//!    - Rank 3: `src/kv_disk_index.zig` (MLX/trunk/arch/model-free)
//!    - Rank 4: `src/kv_disk_restore.zig`, `src/kv_disk_persist.zig`
//!              (forbid `arch/prefix.zig`, `tensor/*`, `model.zig`, and each other)
//!    - Rank 5: `src/kv_disk_cache.zig`
//!
//! 4. Strict `prefix_cache_*` + `restore_dump` DAG (`self_rank > target_rank`, no peer/upward
//!    imports, ranks 0..4 forbid `scheduler*`, `server.zig`, `model_load*`, `restore_tape_emit.zig`,
//!    and concrete `src/<arch>/*`):
//!    - Rank 0: `src/prefix_policy.zig`, `src/restore_tape.zig` (MLX/trunk/arch/model-free)
//!    - Rank 1: `src/prefix_cache_types.zig` (forbids `kv_disk_cache.zig`, `restore_dump.zig`,
//!              `model.zig`),
//!              `src/restore_dump.zig` (forbids `prefix_cache*`, `kv_disk_*`, `arch/*`,
//!              `dflash.zig`, `generate.zig`, `model.zig`)
//!    - Rank 2: `src/prefix_cache_evict.zig`
//!    - Rank 3: `src/prefix_cache_index.zig`, `src/prefix_cache_commit.zig` (peers forbid each other)
//!    - Rank 4: `src/prefix_cache.zig`
//!    - Rank 5 (upper callers, never imported by ranks 0..4):
//!              `src/prefix_cache_admin.zig`, `src/restore_tape_emit.zig`

const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "cache-cycle-layer";
pub const reason = "prefix_cache*, kv_disk*, restore_dump, kv_quant, nax_gate, and global cut leaves form strict acyclic DAGs";

const Layer = struct { path: []const u8, rank: u8 };

const disk_layers = [_]Layer{
    .{ .path = "src/disk_format.zig", .rank = 0 },
    .{ .path = "src/kv_disk_writer.zig", .rank = 0 },
    .{ .path = "src/disk_placement.zig", .rank = 1 },
    .{ .path = "src/kv_disk_fs.zig", .rank = 1 },
    .{ .path = "src/kv_disk_types.zig", .rank = 2 },
    .{ .path = "src/kv_disk_index.zig", .rank = 3 },
    .{ .path = "src/kv_disk_restore.zig", .rank = 4 },
    .{ .path = "src/kv_disk_persist.zig", .rank = 4 },
    .{ .path = "src/kv_disk_cache.zig", .rank = 5 },
};

const prefix_layers = [_]Layer{
    .{ .path = "src/prefix_policy.zig", .rank = 0 },
    .{ .path = "src/restore_tape.zig", .rank = 0 },
    .{ .path = "src/prefix_cache_types.zig", .rank = 1 },
    .{ .path = "src/restore_dump.zig", .rank = 1 },
    .{ .path = "src/prefix_cache_evict.zig", .rank = 2 },
    .{ .path = "src/prefix_cache_index.zig", .rank = 3 },
    .{ .path = "src/prefix_cache_commit.zig", .rank = 3 },
    .{ .path = "src/prefix_cache.zig", .rank = 4 },
    .{ .path = "src/prefix_cache_admin.zig", .rank = 5 },
    .{ .path = "src/restore_tape_emit.zig", .rank = 5 },
};

const shared_subdirs = [_][]const u8{
    "billing",
    "kv_offload",
    "prefix",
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
    "expert_stream",
    "model_load",
};

const host_runtime_forbidden = [_][]const u8{
    "src/mlx.zig",
    "src/trunk.zig",
    "src/trunk_ops.zig",
    "src/trunk_moe.zig",
    "src/trunk_kernels.zig",
    "src/model.zig",
    "src/model_handle.zig",
    "src/model_discovery.zig",
    "src/kv_cache.zig",
    "src/gpu_mem.zig",
};

const disk_fs_forbidden = [_][]const u8{
    "src/trunk.zig",
    "src/trunk_ops.zig",
    "src/trunk_moe.zig",
    "src/trunk_kernels.zig",
    "src/model.zig",
    "src/model_handle.zig",
};

const upper_engine_forbidden = [_][]const u8{
    "src/scheduler.zig",
    "src/server.zig",
    "src/model_load.zig",
};

const leaf_kind = enum {
    none,
    std_only,
    kv_quant_config,
    kv_quant,
    nax_gate,
    round_cost,
    update,
    mtp_qmv,
    fp8_block,
};

fn leafKindOf(path: []const u8) leaf_kind {
    if (std.mem.eql(u8, path, "src/setting_source.zig") or std.mem.eql(u8, path, "src/prefix_policy.zig")) return .std_only;
    if (std.mem.eql(u8, path, "src/kv_quant_config.zig")) return .kv_quant_config;
    if (std.mem.eql(u8, path, "src/kv_quant.zig")) return .kv_quant;
    if (std.mem.eql(u8, path, "src/nax_gate.zig")) return .nax_gate;
    if (std.mem.eql(u8, path, "src/round_cost.zig")) return .round_cost;
    if (std.mem.eql(u8, path, "src/update.zig")) return .update;
    if (std.mem.eql(u8, path, "src/mtp_qmv.zig")) return .mtp_qmv;
    if (std.mem.eql(u8, path, "src/fp8_block.zig")) return .fp8_block;
    return .none;
}

fn rankIn(list: []const Layer, path: []const u8) ?u8 {
    for (list) |entry| {
        if (std.mem.eql(u8, entry.path, path)) return entry.rank;
    }
    return null;
}

fn containsPath(list: []const []const u8, path: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, path)) return true;
    }
    return false;
}

fn isConcreteArchPath(path: []const u8) bool {
    if (!std.mem.startsWith(u8, path, "src/")) return false;
    const rest = path["src/".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return false;
    const subdir = rest[0..slash];
    for (shared_subdirs) |allowed| {
        if (std.mem.eql(u8, subdir, allowed)) return false;
    }
    return true;
}

fn isUpperEngine(resolved: []const u8) bool {
    return containsPath(&upper_engine_forbidden, resolved) or
        std.mem.startsWith(u8, resolved, "src/scheduler/") or
        std.mem.startsWith(u8, resolved, "src/model_load/") or
        isConcreteArchPath(resolved);
}

fn isTrunkFile(resolved: []const u8) bool {
    return std.mem.eql(u8, resolved, "src/trunk.zig") or
        std.mem.startsWith(u8, resolved, "src/trunk_");
}

fn isModelFile(resolved: []const u8) bool {
    return std.mem.eql(u8, resolved, "src/model.zig") or
        std.mem.startsWith(u8, resolved, "src/model_");
}

fn isServerFile(resolved: []const u8) bool {
    return std.mem.eql(u8, resolved, "src/server.zig") or
        std.mem.startsWith(u8, resolved, "src/server_");
}

fn isBillsFile(resolved: []const u8) bool {
    return std.mem.eql(u8, resolved, "src/bills.zig") or
        std.mem.startsWith(u8, resolved, "src/bills_") or
        std.mem.startsWith(u8, resolved, "src/billing/");
}

fn isPrefixCacheFile(resolved: []const u8) bool {
    return std.mem.eql(u8, resolved, "src/prefix_cache.zig") or
        std.mem.startsWith(u8, resolved, "src/prefix_cache_");
}

fn isKvDiskFile(resolved: []const u8) bool {
    return std.mem.startsWith(u8, resolved, "src/kv_disk_");
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const lk = leafKindOf(report.file);
    const disk_rank = rankIn(&disk_layers, report.file);
    const prefix_rank_raw = rankIn(&prefix_layers, report.file);
    const prefix_rank: ?u8 = if (prefix_rank_raw) |r| if (r < 5) r else null else null;
    if (lk == .none and disk_rank == null and prefix_rank == null) return;

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): cache-cycle-layer modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (std.mem.eql(u8, resolved, report.file)) continue;

        if (try checkLeaf(tree, report, imp.token, key, lk, target, resolved)) continue;
        if (disk_rank) |r| {
            if (try checkDisk(tree, report, imp.token, key, r, target, resolved)) continue;
        }
        if (prefix_rank) |r| {
            _ = try checkPrefix(tree, report, imp.token, key, r, target, resolved);
        }
    }
}

fn checkLeaf(
    tree: *const Ast,
    report: rule.Report,
    tok: u32,
    key: []const u8,
    lk: leaf_kind,
    target: []const u8,
    resolved: []const u8,
) !bool {
    switch (lk) {
        .none => return false,
        .std_only => {
            if (std.mem.eql(u8, resolved, "src/shared_cell.zig")) return false;
            try report.add(tree, tok, key, "forbidden @import(\"{s}\"): {s} must remain a std-only leaf", .{ target, report.file });
            return true;
        },
        .kv_quant_config => {
            if (!std.mem.eql(u8, resolved, "src/setting_source.zig")) {
                try report.add(tree, tok, key, "forbidden @import(\"{s}\"): kv_quant_config.zig may only import setting_source.zig", .{target});
                return true;
            }
            return false;
        },
        .kv_quant => {
            if (std.mem.eql(u8, resolved, "src/settings_resolve.zig") or
                isTrunkFile(resolved) or isModelFile(resolved) or isServerFile(resolved) or
                isBillsFile(resolved) or isPrefixCacheFile(resolved) or isKvDiskFile(resolved) or
                isUpperEngine(resolved) or std.mem.startsWith(u8, resolved, "src/tensor/") or
                std.mem.startsWith(u8, resolved, "src/arch/"))
            {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): kv_quant.zig cannot import upper/arch/tensor/settings_resolve modules", .{target});
                return true;
            }
            return false;
        },
        .nax_gate => {
            if (isTrunkFile(resolved) or std.mem.startsWith(u8, resolved, "src/verify_") or
                std.mem.eql(u8, resolved, "src/settings_resolve.zig") or
                isModelFile(resolved) or isServerFile(resolved) or isBillsFile(resolved) or
                isPrefixCacheFile(resolved) or isKvDiskFile(resolved) or isUpperEngine(resolved) or
                std.mem.startsWith(u8, resolved, "src/tensor/") or
                std.mem.startsWith(u8, resolved, "src/arch/"))
            {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): nax_gate.zig cannot import trunk/verify/upper/arch/tensor modules", .{target});
                return true;
            }
            return false;
        },
        .round_cost => {
            if (std.mem.eql(u8, resolved, "src/mlx.zig") or isTrunkFile(resolved) or
                isServerFile(resolved) or isPrefixCacheFile(resolved) or isKvDiskFile(resolved) or
                isUpperEngine(resolved) or std.mem.startsWith(u8, resolved, "src/tensor/") or
                std.mem.startsWith(u8, resolved, "src/arch/"))
            {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): round_cost.zig cannot import arch/mlx/trunk/upper modules", .{target});
                return true;
            }
            return false;
        },
        .update => {
            if (std.mem.eql(u8, resolved, "src/version.zig") or std.mem.eql(u8, resolved, "src/mlx.zig") or
                isTrunkFile(resolved) or isUpperEngine(resolved) or std.mem.startsWith(u8, resolved, "src/arch/"))
            {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): update.zig cannot import version.zig/arch/mlx/trunk modules", .{target});
                return true;
            }
            return false;
        },
        .mtp_qmv => {
            if (std.mem.eql(u8, resolved, "src/expert_quant.zig") or std.mem.eql(u8, resolved, "src/expert_store.zig") or
                isTrunkFile(resolved) or isUpperEngine(resolved) or std.mem.startsWith(u8, resolved, "src/arch/"))
            {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): mtp_qmv.zig cannot import expert_quant/expert_store/trunk/arch modules", .{target});
                return true;
            }
            return false;
        },
        .fp8_block => {
            if (isTrunkFile(resolved) or isUpperEngine(resolved) or std.mem.startsWith(u8, resolved, "src/arch/")) {
                try report.add(tree, tok, key, "forbidden global-cycle @import(\"{s}\"): fp8_block.zig cannot import trunk/arch/upper modules", .{target});
                return true;
            }
            return false;
        },
    }
}

fn checkDisk(
    tree: *const Ast,
    report: rule.Report,
    tok: u32,
    key: []const u8,
    r: u8,
    target: []const u8,
    resolved: []const u8,
) !bool {
    if (isPrefixCacheFile(resolved) or isUpperEngine(resolved)) {
        try report.add(tree, tok, key, "forbidden kv-disk upward @import(\"{s}\"): kv_disk DAG cannot import prefix_cache, scheduler, server, model_load, or arch folders", .{target});
        return true;
    }
    if (rankIn(&disk_layers, resolved)) |target_rank| {
        if (target_rank >= r) {
            try report.add(tree, tok, key, "forbidden kv-disk upward/peer @import(\"{s}\"): disk rank {d} cannot import rank {d} ({s})", .{ target, r, target_rank, resolved });
            return true;
        }
    }
    if (std.mem.eql(u8, report.file, "src/disk_format.zig") or
        std.mem.eql(u8, report.file, "src/kv_disk_writer.zig") or
        std.mem.eql(u8, report.file, "src/disk_placement.zig") or
        std.mem.eql(u8, report.file, "src/kv_disk_types.zig") or
        std.mem.eql(u8, report.file, "src/kv_disk_index.zig"))
    {
        if (containsPath(&host_runtime_forbidden, resolved) or std.mem.startsWith(u8, resolved, "src/arch/") or std.mem.startsWith(u8, resolved, "src/tensor/")) {
            try report.add(tree, tok, key, "forbidden runtime @import(\"{s}\"): {s} must stay MLX/trunk/arch-free", .{ target, report.file });
            return true;
        }
        if (std.mem.eql(u8, report.file, "src/disk_placement.zig") and std.mem.eql(u8, resolved, "src/kv_disk_fs.zig")) {
            try report.add(tree, tok, key, "forbidden @import(\"{s}\"): disk_placement.zig must not import kv_disk_fs.zig", .{target});
            return true;
        }
    } else if (std.mem.eql(u8, report.file, "src/kv_disk_fs.zig")) {
        if (containsPath(&disk_fs_forbidden, resolved) or std.mem.startsWith(u8, resolved, "src/arch/")) {
            try report.add(tree, tok, key, "forbidden @import(\"{s}\"): kv_disk_fs.zig cannot import trunk/model/arch modules", .{target});
            return true;
        }
    } else if (r == 4) {
        if (std.mem.eql(u8, resolved, "src/arch/prefix.zig") or
            std.mem.eql(u8, resolved, "src/model.zig") or
            std.mem.startsWith(u8, resolved, "src/tensor/"))
        {
            try report.add(tree, tok, key, "forbidden leaf @import(\"{s}\"): {s} receives arch/model/tensor hooks from kv_disk_cache.zig", .{ target, report.file });
            return true;
        }
    }
    return false;
}

fn checkPrefix(
    tree: *const Ast,
    report: rule.Report,
    tok: u32,
    key: []const u8,
    r: u8,
    target: []const u8,
    resolved: []const u8,
) !bool {
    if (isUpperEngine(resolved)) {
        try report.add(tree, tok, key, "forbidden prefix-cache upward @import(\"{s}\"): prefix_cache DAG cannot import scheduler, server, model_load, or arch folders", .{target});
        return true;
    }
    if (rankIn(&prefix_layers, resolved)) |target_rank| {
        if (target_rank >= r) {
            try report.add(tree, tok, key, "forbidden prefix-cache upward/peer @import(\"{s}\"): prefix rank {d} cannot import rank {d} ({s})", .{ target, r, target_rank, resolved });
            return true;
        }
    }
    if (std.mem.eql(u8, report.file, "src/restore_tape.zig")) {
        if (containsPath(&host_runtime_forbidden, resolved) or std.mem.startsWith(u8, resolved, "src/arch/") or isPrefixCacheFile(resolved) or isKvDiskFile(resolved)) {
            try report.add(tree, tok, key, "forbidden runtime @import(\"{s}\"): restore_tape.zig must stay MLX/trunk/arch-free", .{target});
            return true;
        }
    } else if (std.mem.eql(u8, report.file, "src/prefix_cache_types.zig")) {
        if (std.mem.eql(u8, resolved, "src/kv_disk_cache.zig") or
            std.mem.eql(u8, resolved, "src/restore_dump.zig") or
            std.mem.eql(u8, resolved, "src/model.zig"))
        {
            try report.add(tree, tok, key, "forbidden leaf @import(\"{s}\"): prefix_cache_types.zig cannot import kv_disk_cache/restore_dump/model", .{target});
            return true;
        }
    } else if (std.mem.eql(u8, report.file, "src/restore_dump.zig")) {
        if (isPrefixCacheFile(resolved) or isKvDiskFile(resolved) or
            std.mem.startsWith(u8, resolved, "src/arch/") or
            std.mem.eql(u8, resolved, "src/dflash.zig") or
            std.mem.eql(u8, resolved, "src/generate.zig") or
            std.mem.eql(u8, resolved, "src/model.zig"))
        {
            try report.add(tree, tok, key, "forbidden leaf @import(\"{s}\"): restore_dump.zig cannot import prefix_cache/kv_disk/arch/dflash/generate/model", .{target});
            return true;
        }
    }
    return false;
}
