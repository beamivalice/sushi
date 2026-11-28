//! Rule `yield-wait-unbounded`: a `while` whose body is `std.Thread.yield()` and that counts nothing. It waits for
//! another thread to reach a point; when that thread never does, the loop spins for good, and under `zig build test`
//! the runner hangs with no test named. A test waits through `test_wait.Bounded`, which fails by name. Token scan.
const std = @import("std");
const Ast = std.zig.Ast;
const rule = @import("rule.zig");

pub const name = "yield-wait-unbounded";
pub const reason = "a loop that yields until another thread arrives never ends when it does not; wait through test_wait.Bounded";

pub fn check(_: std.mem.Allocator, tree: *const Ast, report: rule.Report) !void {
    const n: u32 = @intCast(tree.tokens.len);
    var t: u32 = 0;
    while (t + 1 < n) : (t += 1) {
        if (tree.tokenTag(t) != .keyword_while or tree.tokenTag(t + 1) != .l_paren) continue;
        // The condition's closing parenthesis.
        var depth: u32 = 0;
        var close: u32 = t + 1;
        while (close < n) : (close += 1) switch (tree.tokenTag(close)) {
            .l_paren => depth += 1,
            .r_paren => {
                depth -= 1;
                if (depth == 0) break;
            },
            else => {},
        };
        // A continue expression counts the wait.
        var body = close + 1;
        if (body < n and tree.tokenTag(body) == .colon) continue;
        if (body < n and tree.tokenTag(body) == .l_brace) body += 1;
        if (body + 4 >= n) continue;
        const words = [_][]const u8{ "std", "Thread", "yield" };
        const hit = for (words, 0..) |w, i| {
            const at = body + 2 * @as(u32, @intCast(i));
            if (tree.tokenTag(at) != .identifier or !std.mem.eql(u8, tree.tokenSlice(at), w)) break false;
            if (i + 1 < words.len and tree.tokenTag(at + 1) != .period) break false;
        } else true;
        if (hit) try report.add(tree, t, "-", "a yield loop with no bound: wait through test_wait.Bounded", .{});
    }
}
