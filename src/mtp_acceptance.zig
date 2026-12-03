const std = @import("std");
const testing = std.testing;

pub fn specAcceptProb(p_draft: f32, q_draft: f32) f32 {
    if (!std.math.isFinite(p_draft) or !std.math.isFinite(q_draft) or p_draft <= 0.0 or q_draft <= 0.0) return 0.0;
    return @min(1.0, p_draft / @max(q_draft, 1e-12));
}

/// The longest prefix of drafts a sampled round keeps: draft k stands with probability min(1, p/q), or p alone for a
/// draft with no proposal density (a one-hot: greedy or copied).
pub fn exactPrefix(p: []const f32, q: ?[]const f32, prng: *std.Random.DefaultPrng) u32 {
    var accepted: u32 = 0;
    for (p, 0..) |mass, k| {
        const accept_prob = if (q) |proposal|
            specAcceptProb(mass, proposal[k])
        else if (!std.math.isFinite(mass) or mass <= 0.0)
            0.0
        else
            @min(1.0, mass);
        if (!(prng.random().float(f32) < accept_prob)) break;
        accepted += 1;
    }
    return accepted;
}

test "exactPrefix keeps a certain draft and stops at an impossible one" {
    var prng = std.Random.DefaultPrng.init(7);
    try testing.expectEqual(@as(u32, 2), exactPrefix(&.{ 1.0, 1.0 }, null, &prng));
    try testing.expectEqual(@as(u32, 1), exactPrefix(&.{ 1.0, 0.0, 1.0 }, null, &prng));
    try testing.expectEqual(@as(u32, 2), exactPrefix(&.{ 0.3, 0.2, 0.0 }, &.{ 0.3, 0.1, 0.5 }, &prng));
}

test "specAcceptProb and exactPrefix reject NaN and non-finite probabilities" {
    const nan = std.math.nan(f32);
    try testing.expectEqual(@as(f32, 0.0), specAcceptProb(nan, 0.5));
    try testing.expectEqual(@as(f32, 0.0), specAcceptProb(0.5, nan));
    try testing.expectEqual(@as(f32, 0.0), specAcceptProb(std.math.inf(f32), 0.5));
    try testing.expectEqual(@as(f32, 0.0), specAcceptProb(0.5, 0.0));

    var prng = std.Random.DefaultPrng.init(42);
    const p = [_]f32{ nan, nan, nan };
    const q = [_]f32{ 0.5, 0.5, 0.5 };
    try testing.expectEqual(@as(u32, 0), exactPrefix(&p, &q, &prng));
    try testing.expectEqual(@as(u32, 0), exactPrefix(&p, null, &prng));
}
