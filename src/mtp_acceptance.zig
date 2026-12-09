const std = @import("std");
const spec_types = @import("spec/types.zig");
const testing = std.testing;

pub const specAcceptProb = spec_types.specAcceptProb;
pub const exactPrefix = spec_types.exactPrefix;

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
