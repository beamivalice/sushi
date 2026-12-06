//! The published packs, as each arch declares them in its `packs` slot (`product` and `aliases`). MLX-free: `cli.zig`,
//! the pull and list commands and the load refusals read the alias table from here.
const std = @import("std");
const registry = @import("registry.zig");

pub const Alias = struct {
    /// Short name before the ':', e.g. "qwen3.8-flash-next".
    name: []const u8,
    /// Tag after the ':'; empty = selectable only by full name:tag.
    tag: []const u8,
    repo: []const u8,
    /// Picked when the user gives the bare name with no tag.
    is_default: bool = false,
    /// Installed RAM, in GB, the README and docs/usage.md document for running the pack in memory.
    tier_gb: u32,
    /// Installed RAM, in GB, from which `sushi list` recommends the pack (the largest such pack of a
    /// family at or under the machine's RAM); 0 = never recommended.
    recommend_gb: u32 = 0,
    /// Its experts always stream from the SSD (DeepSeek): `tier_gb` is the memory it streams from, not "in memory".
    streams_experts: bool = false,
    /// The flags of the pack's recommended `sushi serve --model <pack>` in docs/usage.md.
    serve_flags: []const u8 = "",
};

/// The enabled archs in the order the arch gate lists them (`gate_rank`), which is the order `sushi list` shows packs in.
pub const gate_order = blk: {
    const tags = std.meta.tags(registry.Tag);
    var order: [tags.len]registry.Tag = undefined;
    for (tags, 0..) |t, i| order[i] = t;
    for (1..order.len) |i| {
        var j = i;
        while (j > 0 and registry.gateRank(order[j]) < registry.gateRank(order[j - 1])) : (j -= 1) {
            const a = order[j];
            order[j] = order[j - 1];
            order[j - 1] = a;
        }
    }
    break :blk order;
};

/// Every enabled arch's packs, in gate order.
pub const aliases = blk: {
    var out: []const Alias = &.{};
    for (gate_order) |t| out = out ++ @as([]const Alias, &registry.Mod(t).packs.aliases);
    const final = out[0..out.len].*;
    break :blk final;
};

/// Unique short-name families of every enabled arch's published packs, in gate order,
/// e.g. "qwen3.8-flash-next[:tag], qwen4-35b-a3b[:tag], ...".
pub const pull_short_names = blk: {
    var out: []const u8 = "";
    var seen: [aliases.len][]const u8 = undefined;
    var n: usize = 0;
    for (aliases) |a| {
        const dup = for (seen[0..n]) |s| {
            if (std.mem.eql(u8, s, a.name)) break true;
        } else false;
        if (dup) continue;
        seen[n] = a.name;
        n += 1;
        if (out.len > 0) out = out ++ ", ";
        out = out ++ a.name ++ "[:tag]";
    }
    break :blk out;
};

/// Whether a published pack of the model in `dir` is smaller than it; null when `dir`, by its folder name, is no
/// published pack (a pack of one's own may have smaller siblings this build does not list).
pub fn smallerPack(dir: []const u8) ?bool {
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/"));
    const own = for (aliases) |a| {
        if (std.ascii.eqlIgnoreCase(std.fs.path.basename(a.repo), base)) break a;
    } else return null;
    for (aliases) |a| if (std.mem.eql(u8, a.name, own.name) and bitsPerWeight(a) < bitsPerWeight(own)) return true;
    return false;
}

/// The bits per weight a pack's tag names ("2.7bpw"): its size, which its RAM tier is not once its experts stream.
fn bitsPerWeight(a: Alias) f64 {
    return std.fmt.parseFloat(f64, a.tag[0 .. std.mem.indexOf(u8, a.tag, "bpw") orelse a.tag.len]) catch std.math.inf(f64);
}

test "every published pack's tag names its bits per weight" {
    for (aliases) |a| try std.testing.expect(std.math.isFinite(bitsPerWeight(a)));
}

/// "qwen4_exp (Qwen3.8-Flash-Next), mimo_v2 (MiMo-V2.6-Flash), and ...": what a build loads, for the load refusal.
pub const served_list = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (gate_order.len == 2) " and " else if (i + 1 == gate_order.len) ", and " else ", ";
        text = text ++ sep ++ registry.Mod(t).model_types[0] ++ " (" ++ registry.Mod(t).packs.product ++ ")";
    }
    break :blk text;
};

/// "qwen4_exp, mimo_v2, glm5_next or deepseek_v41": the types a refusal names where it asks for a supported checkpoint.
pub const served_types_or = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (i + 1 == gate_order.len) " or " else ", ";
        text = text ++ sep ++ registry.Mod(t).model_types[0];
    }
    break :blk text;
};

fn dflashTargets(comptime word: []const u8) []const u8 {
    comptime {
        var n = 0;
        for (gate_order) |t| {
            if (@hasDecl(registry.Mod(t).packs, "dflash_target")) n += 1;
        }
        var text: []const u8 = "";
        var i = 0;
        for (gate_order) |t| {
            if (!@hasDecl(registry.Mod(t).packs, "dflash_target")) continue;
            text = text ++ (if (i == 0) "" else if (n == 2) " " ++ word ++ " " else if (i + 1 == n) ", " ++ word ++ " " else ", ") ++ registry.Mod(t).packs.product;
            i += 1;
        }
        return text;
    }
}

/// "Qwen3.8-Flash-Next and GLM-5.3-Flash": the products of the built archs that bind a DFlash2 drafter (`dflash_target`).
pub const dflash_targets_and = dflashTargets("and");
pub const dflash_targets_or = dflashTargets("or");

test "the alias table lists every arch's packs, in the arch gate's order, with their tiers and serve flags" {
    if (std.meta.tags(registry.Tag).len != 6) return error.SkipZigTest;
    const Row = struct { name: []const u8, tag: []const u8, repo: []const u8, is_default: bool, tier_gb: u32, recommend_gb: u32, streams: bool, flags: []const u8 };
    const qwen_flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size ";
    const rows = [_]Row{
        .{ .name = "qwen3.8-flash-next", .tag = "2bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw", .is_default = false, .tier_gb = 48, .recommend_gb = 32, .streams = false, .flags = qwen_flags ++ "131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "2.75bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams = false, .flags = qwen_flags ++ "250000 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen3.8-flash-next", .tag = "4bpw", .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .is_default = false, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 500000 --prefill-chunk-max 2048 --max-tokens 64000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "2.25bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", .is_default = false, .tier_gb = 24, .recommend_gb = 16, .streams = false, .flags = "--memory-budget-gb 10 " ++ qwen_flags ++ "32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "3bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", .is_default = false, .tier_gb = 24, .recommend_gb = 24, .streams = false, .flags = qwen_flags ++ "32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "qwen4-35b-a3b", .tag = "4bpw", .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 32, .recommend_gb = 32, .streams = false, .flags = "--mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 131072 --max-tokens 32000 --prefix-cache-disk 20GB --temp 1" },
        .{ .name = "glm-5.3-flash", .tag = "2bpw", .repo = "beamster/GLM-5.3-Flash-Sushi-2bpw", .is_default = false, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "" },
        .{ .name = "glm-5.3-flash", .tag = "2.4bpw", .repo = "beamster/GLM-5.3-Flash-Sushi-2.4bpw", .is_default = true, .tier_gb = 128, .recommend_gb = 128, .streams = false, .flags = "" },
        .{ .name = "deepseek-v4.1-flash", .tag = "1.75bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", .is_default = true, .tier_gb = 96, .recommend_gb = 96, .streams = true, .flags = "" },
        .{ .name = "deepseek-v4.1-flash", .tag = "2.7bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw", .is_default = false, .tier_gb = 64, .recommend_gb = 256, .streams = true, .flags = "" },
        .{ .name = "hy4-flash", .tag = "4bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 96, .recommend_gb = 96, .streams = false, .flags = "" },
        .{ .name = "hy4-flash", .tag = "2.25bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-2.25bpw", .is_default = false, .tier_gb = 64, .recommend_gb = 48, .streams = false, .flags = "" },
    };
    try std.testing.expectEqual(rows.len, aliases.len);
    for (rows, aliases) |want, got| {
        try std.testing.expectEqualStrings(want.name, got.name);
        try std.testing.expectEqualStrings(want.tag, got.tag);
        try std.testing.expectEqualStrings(want.repo, got.repo);
        try std.testing.expectEqual(want.is_default, got.is_default);
        try std.testing.expectEqual(want.tier_gb, got.tier_gb);
        try std.testing.expectEqual(want.recommend_gb, got.recommend_gb);
        try std.testing.expectEqual(want.streams, got.streams_experts);
        try std.testing.expectEqualStrings(want.flags, got.serve_flags);
    }
}

/// Whether `t` declares published packs (default `true` unless its `packs` slot sets `pub const published: bool = false;`).
pub fn isPublished(comptime t: registry.Tag) bool {
    const p = registry.Mod(t).packs;
    return if (@hasDecl(p, "published")) p.published else true;
}

test "every arch declares a product name and published archs declare at least one pack" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const p = registry.Mod(t).packs;
        try std.testing.expect(p.product.len > 0);
        if (isPublished(t)) {
            try std.testing.expect(p.aliases.len > 0);
        } else {
            try std.testing.expectEqual(@as(usize, 0), p.aliases.len);
        }
    }
}

test "a published pack knows whether a smaller pack of its model exists, and a pack it does not list is unknown" {
    if (comptime @hasField(registry.Tag, "qwen4")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw"));
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-2.25bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-3bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Qwen4-35B-A3B-Sushi-STQ-4bpw"));
    }
    if (comptime @hasField(registry.Tag, "dsv41")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw/"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"));
    }
    if (comptime @hasField(registry.Tag, "hy4flash")) {
        try std.testing.expectEqual(@as(?bool, false), smallerPack("/models/Hy4-Flash-Sushi-STQ-2.25bpw"));
        try std.testing.expectEqual(@as(?bool, true), smallerPack("/models/Hy4-Flash-Sushi-STQ-4bpw"));
    }
    try std.testing.expectEqual(@as(?bool, null), smallerPack("/models/My-Own-Quant"));
}
