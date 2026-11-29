//! Rule `cooler-side-query`: a load's Sushi Cooler inputs (`cooler.ask`, `cooler.for_test`) read or written anywhere
//! but `src/cooler_side.zig`. Its side is one decision from them and the arch's gap: two archs each deciding from
//! their own copies is how the decision came to exist twice. Tests name a side directly and are exempt. Token scan,
//! no Sema.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "cooler-side-query";
pub const reason = "a Sushi Cooler side input read outside src/cooler_side.zig decides the side a second time";

const fields = [_][]const u8{ "ask", "for_test" };

fn isTargetField(id: []const u8) bool {
    for (fields) |f| if (std.mem.eql(u8, id, f)) return true;
    return false;
}

/// True when `.ask = ...` / `.for_test = ...` sits directly inside a `CoolerPolicy{ ... }` or
/// `cooler = .{ ... }` struct literal.
fn inCoolerStructInit(tree: *const Ast, t: u32) bool {
    if (t + 1 >= tree.tokens.len or tree.tokenTag(t + 1) != .equal) return false;
    var depth: u32 = 0;
    var i: u32 = t - 1;
    while (i > 0) {
        i -= 1;
        switch (tree.tokenTag(i)) {
            .r_brace => depth += 1,
            .l_brace => {
                if (depth > 0) {
                    depth -= 1;
                    continue;
                }
                if (i >= 1 and tree.tokenTag(i - 1) == .identifier and std.mem.eql(u8, tree.tokenSlice(i - 1), "CoolerPolicy")) return true;
                if (i >= 3 and tree.tokenTag(i - 1) == .period and tree.tokenTag(i - 2) == .equal and
                    tree.tokenTag(i - 3) == .identifier and std.mem.eql(u8, tree.tokenSlice(i - 3), "cooler")) return true;
                return false;
            },
            .semicolon => if (depth == 0) return false,
            else => {},
        }
    }
    return false;
}

pub fn check(arena: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    if (std.mem.eql(u8, report.file, "src/cooler_side.zig")) return;
    if (rule.testFile(report.file)) return;
    const owners = try rule.owners(arena, tree);
    var t: u32 = 1;
    while (t < tree.tokens.len) : (t += 1) {
        if (tree.tokenTag(t) != .identifier or tree.tokenTag(t - 1) != .period) continue;
        const id = tree.tokenSlice(t);
        if (!isTargetField(id)) continue;
        const is_cooler_member = t >= 2 and tree.tokenTag(t - 2) == .identifier and std.mem.eql(u8, tree.tokenSlice(t - 2), "cooler");
        if (!is_cooler_member and !inCoolerStructInit(tree, t)) continue;
        const owner = rule.ownerOf(owners.items, t) orelse continue;
        if (rule.inTest(owners.items, t)) continue;
        try report.add(tree, t, owner.key, "cooler.{s} outside src/cooler_side.zig: ask cooler_side.sideOf, or stamp it there", .{id});
    }
}
