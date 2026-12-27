//! Scheduling only. A prefix estimate never authorizes a restore or changes token IDs.
const std = @import("std");

/// Opt-in policy switch: only literal `"1"` enables it.
pub fn enabled(comptime name: [:0]const u8) bool {
    const raw = std.c.getenv(name.ptr) orelse return false;
    return raw[0] == '1' and raw[1] == 0;
}

pub fn share(base: f32, decoding: usize, prefilling: usize) f32 {
    if (base != 0.35 or prefilling == 0 or decoding < 4 or decoding > 8) return base;
    return 0.50;
}

/// Match only a long prefix already restored by a sibling. Admission and KV validation
/// still happen independently. Bound comparisons in the queue critical section.
pub fn remaining(tokens: []const u32, peer: []const u32, restored: usize) ?usize {
    if (restored < 2048 or restored >= tokens.len or restored >= peer.len or
        tokens.len - restored > 128 or peer.len - restored > 128 or restored > 65536) return null;
    if (!std.mem.eql(u32, tokens[0..restored], peer[0..restored])) return null;
    return tokens.len - restored;
}

test "suffix peer, bounds and decode share" {
    const eq = std.testing.expectEqual;
    var ids: [2200]u32 = @splat(13);
    const peer: [2200]u32 = @splat(13);
    try eq(@as(?usize, 31), remaining(&ids, &peer, 2169));
    ids[2199] = 15;
    try eq(@as(?usize, 31), remaining(&ids, &peer, 2169));
    ids[0] = 15;
    try eq(@as(?usize, null), remaining(&ids, &peer, 2169));
    try eq(@as(?usize, null), remaining(&peer, &peer, 2048));
    try eq(@as(?usize, null), remaining(&peer, &peer, 2200));
    try eq(@as(?usize, null), remaining(&peer, &peer, 0));
    try eq(@as(f32, 0.35), share(0.35, 3, 1));
    try eq(@as(f32, 0.50), share(0.35, 4, 1));
    try eq(@as(f32, 0.50), share(0.35, 8, 1));
    try eq(@as(f32, 0.35), share(0.35, 9, 1));
    try eq(@as(f32, 0.35), share(0.35, 8, 0));
    try eq(@as(f32, 0.25), share(0.25, 4, 1));
}
