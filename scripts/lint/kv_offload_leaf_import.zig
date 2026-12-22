//! Rule `kv-offload-leaf-import`: the SSD KV-offload core (`src/kv_offload/**` and
//! `src/ssd_io_governor.zig`) stays strictly MLX-free, GPU-free and architecture-free so it is
//! 100% host-testable and drop-safe under `-Darchs=...`:
//! - No module under `src/kv_offload/` or `src/ssd_io_governor.zig` may `@import` `tensor.zig`,
//!   `metal.zig`, anything under `src/tensor/` or `src/arch/` (arch seams, `arch/traits.zig`,
//!   `arch/registry.zig`), runtime/server/loader callers, the `kv_disk_*` MLX-bound disk layer, or a
//!   concrete architecture folder (`src/<arch>/...`). Arch seams depend on `kv_offload`, never the
//!   reverse.
//! - `src/kv_offload/types.zig` is the DAG root (no sibling imports) and nothing under `kv_offload/`
//!   may import `kv_offload/mod.zig` (the facade sits at the top of the DAG).
//! - `src/ssd_io_governor.zig` never imports `src/kv_offload/*` (the governor sits below every I/O
//!   pool that shares it).
//! - Sibling I/O leaves that share the governor (`expert_io.zig`, `engram_store.zig`) may import
//!   `ssd_io_governor.zig` but never `src/kv_offload/*`.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "kv-offload-leaf-import";
pub const reason = "kv_offload/ and ssd_io_governor.zig stay MLX-free, GPU-free and arch-free; shared I/O leaves never import kv_offload/";

const governor_file = "src/ssd_io_governor.zig";
const mod_file = "src/kv_offload/mod.zig";

const forbidden_files = [_][]const u8{
    "src/tensor.zig",
    "src/metal.zig",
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
    "src/kv_cache.zig",
    "src/kv_disk_cache.zig",
    "src/kv_disk_persist.zig",
    "src/kv_disk_restore.zig",
    "src/kv_disk_writer.zig",
};

/// Shared I/O leaves that use the governor but sit below / beside `kv_offload/`.
const sibling_io_leaves = [_][]const u8{
    "src/expert_io.zig",
    "src/engram_store.zig",
};

/// Non-architecture shared subdirectories under `src/`. Any other `src/<subdir>/...` path is a
/// concrete architecture folder and cannot be imported by a kv_offload leaf module.
/// (`arch`, `tensor` and `expert_stream` are deliberately absent: kv_offload sits below them.)
const shared_subdirs = [_][]const u8{
    "kv_offload",
    "assets",
    "fixtures",
    "webui",
};

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const in_leaf = std.mem.startsWith(u8, report.file, "src/kv_offload/") or
        std.mem.eql(u8, report.file, governor_file);
    const in_sibling = !in_leaf and inList(&sibling_io_leaves, report.file);
    if (!in_leaf and !in_sibling) return;

    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;
    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): kv_offload leaves must use static literal imports", .{});
            continue;
        };
        const why = (try violationFor(arena, report.file, dir, target, in_sibling)) orelse continue;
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
    in_sibling: bool,
) !?[]const u8 {
    if (!in_sibling and (std.ascii.eqlIgnoreCase(target, "mlx") or std.ascii.eqlIgnoreCase(target, "tensor"))) {
        return "kv_offload leaves must stay MLX-free";
    }
    if (!std.mem.endsWith(u8, target, ".zig")) return null;
    const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });

    if (in_sibling) {
        if (std.mem.startsWith(u8, resolved, "src/kv_offload/")) {
            return "shared I/O leaves cannot import kv_offload/*; share only through ssd_io_governor.zig";
        }
        return null;
    }

    if (inList(&forbidden_files, resolved)) {
        return "kv_offload leaves cannot import tensor.zig, metal.zig, runtime/server callers or the GPU-bound kv_disk layer";
    }
    if (std.mem.startsWith(u8, resolved, "src/arch/") or std.mem.startsWith(u8, resolved, "src/tensor/")) {
        return "kv_offload leaves cannot import arch/* or tensor/* (arch seams depend on kv_offload, not the reverse)";
    }
    if (std.mem.startsWith(u8, resolved, "src/")) {
        const rest = resolved["src/".len..];
        if (std.mem.indexOfScalar(u8, rest, '/')) |slash| {
            if (!inList(&shared_subdirs, rest[0..slash])) {
                return "kv_offload leaves cannot import concrete architecture folders";
            }
        }
    }

    if (std.mem.eql(u8, file, governor_file)) {
        if (std.mem.startsWith(u8, resolved, "src/kv_offload/")) {
            return "ssd_io_governor.zig sits below every pool and cannot import kv_offload/*";
        }
        return null;
    }
    if (std.mem.eql(u8, resolved, mod_file) and !std.mem.eql(u8, file, mod_file)) {
        return "only the public facade is allowed to be imported from outside; kv_offload/mod.zig cannot be imported by its own leaves";
    }
    if (std.mem.eql(u8, file, "src/kv_offload/types.zig") and
        (std.mem.startsWith(u8, resolved, "src/kv_offload/") or std.mem.eql(u8, resolved, governor_file)))
    {
        return "kv_offload/types.zig is the DAG root and cannot import siblings";
    }
    return null;
}
