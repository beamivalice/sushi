//! Rule `cooler-no-mlx`: enforces zero MLX imports and zero MLX-only API usage inside pure Cooler
//! modules (`src/tensor/**` non-test files, `src/metal.zig`, `src/bills_ledger.zig`) with ZERO
//! allowlist entries:
//!   - Forbids `@import` of `src/mlx/*` (except `src/mlx/bridge.zig` from the 3 comptime seams
//!     `src/tensor/{core,route,matmul}.zig`), `src/metal_mlx.zig`, `src/bills_mlx.zig`,
//!     `src/mlx.zig`, and `src/mlx_pages.zig`.
//!   - Forbids MLX-only API identifiers (`gpuStream`, `mlx_default_cpu_stream_new`,
//!     `mlx_default_gpu_stream_new`, `mlx_stream_new_device`, `mlx_compile`, `mlx_closure_*`)
//!     and raw MLX C-FFI access (`mlx.raw.*`, `raw.mlx_*`, `raw._mlx_*`).
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "cooler-no-mlx";
pub const reason = "Cooler modules (src/tensor/**, src/metal.zig, src/bills_ledger.zig) must not import MLX or call MLX-only APIs";

const bridge_seam_files = [_][]const u8{
    "src/tensor/core.zig",
    "src/tensor/route.zig",
    "src/tensor/matmul.zig",
};

const forbidden_imports = [_][]const u8{
    "src/mlx.zig",
    "src/metal_mlx.zig",
    "src/bills_mlx.zig",
    "src/mlx_pages.zig",
};

const forbidden_apis = [_][]const u8{
    "gpuStream",
    "mlx_default_cpu_stream_new",
    "mlx_default_gpu_stream_new",
    "mlx_stream_new_device",
    "mlx_compile",
};

fn isCoolerFile(file: []const u8) bool {
    if (std.mem.eql(u8, file, "src/metal.zig")) return true;
    if (std.mem.eql(u8, file, "src/bills_ledger.zig")) return true;
    if (std.mem.startsWith(u8, file, "src/tensor/") and !rule.testFile(file)) return true;
    return false;
}

fn contains(list: []const []const u8, value: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

fn isForbiddenApi(ident: []const u8) bool {
    if (contains(&forbidden_apis, ident)) return true;
    if (std.mem.startsWith(u8, ident, "mlx_closure_")) return true;
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (!isCoolerFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    const imports = try rule.collectImports(arena, tree);
    const dir = std.fs.path.dirname(report.file) orelse return;

    for (imports.items) |imp| {
        const key = if (rule.ownerOf(owners.items, imp.token)) |o| o.key else "-";
        const target = imp.target orelse {
            try report.add(tree, imp.token, key, "forbidden non-literal @import(...): Cooler modules must use static literal imports", .{});
            continue;
        };
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const resolved = try std.fs.path.resolvePosix(arena, &.{ dir, target });
        if (contains(&forbidden_imports, resolved)) {
            try report.add(tree, imp.token, key, "forbidden Cooler @import(\"{s}\"): MLX modules are banned here", .{target});
            continue;
        }
        if (std.mem.startsWith(u8, resolved, "src/mlx/")) {
            if (std.mem.eql(u8, resolved, "src/mlx/bridge.zig") and contains(&bridge_seam_files, report.file)) continue;
            try report.add(tree, imp.token, key, "forbidden Cooler @import(\"{s}\"): src/mlx/* is banned here", .{target});
        }
    }

    var t: u32 = 0;
    while (t < tree.tokens.len) : (t += 1) {
        if (tree.tokenTag(t) != .identifier) continue;
        const slice = tree.tokenSlice(t);
        if (isForbiddenApi(slice)) {
            const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
            try report.add(tree, t, key, "forbidden MLX-only API `{s}` in Cooler module", .{slice});
            continue;
        }
        if (std.mem.eql(u8, slice, "raw") and t + 2 < tree.tokens.len and
            tree.tokenTag(t + 1) == .period and tree.tokenTag(t + 2) == .identifier)
        {
            const member = tree.tokenSlice(t + 2);
            const is_mlx_raw = t >= 2 and tree.tokenTag(t - 1) == .period and
                tree.tokenTag(t - 2) == .identifier and std.mem.eql(u8, tree.tokenSlice(t - 2), "mlx");
            const is_raw_mlx_sym = std.mem.startsWith(u8, member, "mlx_") or std.mem.startsWith(u8, member, "_mlx_");
            if (is_mlx_raw or is_raw_mlx_sym) {
                const key = if (rule.ownerOf(owners.items, t)) |o| o.key else "-";
                try report.add(tree, t, key, "forbidden raw MLX FFI reference `raw.{s}` in Cooler module", .{member});
            }
        }
    }
}
