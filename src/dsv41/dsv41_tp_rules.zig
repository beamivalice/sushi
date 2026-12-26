//! DeepSeek-V4.1 load-time TP tensor slicing rules (byte-exact with `stq-tp-split.py` and `r21e-clean`).
//!
//! Pure leaf inside `src/dsv41/` (imports only `std` and `src/tp/slice_plan.zig`) so shared
//! `src/tp/slice_plan.zig` stays 100% architecture-agnostic.
const std = @import("std");
const slice_plan = @import("../tp/slice_plan.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Rule = slice_plan.Rule;
pub const Slice = slice_plan.Slice;
pub const SlicePlan = slice_plan.SlicePlan;

fn stripDigitsDot(s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    if (i == 0 or i >= s.len or s[i] != '.') return null;
    return s[i + 1 ..];
}

fn stripOptionalGroup(s: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, s, ".g")) {
        return stripDigitsDot(s[2..]) orelse return null;
    }
    if (std.mem.startsWith(u8, s, ".")) return s[1..];
    return null;
}

/// Exact match to `stq-tp-split.py`'s `RULES` + `WHOLE_EXPERT`, plus `.pack`-order `.trellis` fallback on switch_mlp.
pub fn ruleFor(name: []const u8) !?Rule {
    if (std.mem.eql(u8, name, "head.trellis")) return .{ .axis = 1, .family = .head };
    if (std.mem.eql(u8, name, "head.svh") or std.mem.eql(u8, name, "head.weight")) return .{ .axis = 0, .family = .head };

    const layer_tail: ?[]const u8 = if (std.mem.startsWith(u8, name, "layers."))
        stripDigitsDot(name["layers.".len..])
    else if (std.mem.startsWith(u8, name, "mtp."))
        stripDigitsDot(name["mtp.".len..])
    else
        null;

    if (layer_tail) |tail| {
        if (std.mem.startsWith(u8, name, "mtp.") and std.mem.eql(u8, tail, "markov_head.head.weight"))
            return .{ .axis = 0, .family = .head };
        if (std.mem.eql(u8, tail, "attn.wq_b.trellis")) return .{ .axis = 1, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wq_b.svh")) return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.attn_sink")) return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wo_a.trellis") or std.mem.eql(u8, tail, "attn.wo_a.suh") or std.mem.eql(u8, tail, "attn.wo_a.svh"))
            return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wo_b.trellis") or std.mem.eql(u8, tail, "attn.wo_b.suh"))
            return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w1.trellis") or std.mem.eql(u8, tail, "ffn.shared_experts.w3.trellis"))
            return .{ .axis = 1, .family = .moe };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w1.svh") or std.mem.eql(u8, tail, "ffn.shared_experts.w3.svh"))
            return .{ .axis = 0, .family = .moe };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w2.trellis") or std.mem.eql(u8, tail, "ffn.shared_experts.w2.suh"))
            return .{ .axis = 0, .family = .moe };
    }

    const exp_prefix: ?[]const u8 = if (std.mem.startsWith(u8, name, "model.layers."))
        stripDigitsDot(name["model.layers.".len..])
    else if (std.mem.startsWith(u8, name, "mtp."))
        stripDigitsDot(name["mtp.".len..])
    else
        null;

    if (exp_prefix) |after_idx| {
        const marker = "mlp.switch_mlp.";
        if (std.mem.startsWith(u8, after_idx, marker)) {
            const rest = after_idx[marker.len..];
            if (std.mem.startsWith(u8, rest, "gate_proj") or std.mem.startsWith(u8, rest, "up_proj")) {
                const after_proj = if (std.mem.startsWith(u8, rest, "gate_proj")) rest["gate_proj".len..] else rest["up_proj".len..];
                const leaf = stripOptionalGroup(after_proj) orelse return error.SushiTpUnknownExpertTensor;
                if (std.mem.eql(u8, leaf, "trellis_pm")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "trellis")) return .{ .axis = 2, .family = .moe };
                if (std.mem.eql(u8, leaf, "svh")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "suh")) return null;
                return error.SushiTpUnknownExpertTensor;
            }
            if (std.mem.startsWith(u8, rest, "down_proj")) {
                const after_proj = rest["down_proj".len..];
                const leaf = stripOptionalGroup(after_proj) orelse return error.SushiTpUnknownExpertTensor;
                if (std.mem.eql(u8, leaf, "trellis_pm")) return .{ .axis = 2, .family = .moe };
                if (std.mem.eql(u8, leaf, "trellis")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "suh")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "svh")) return null;
                return error.SushiTpUnknownExpertTensor;
            }
            return error.SushiTpUnknownExpertTensor;
        }
    }

    if (std.mem.indexOf(u8, name, "switch_mlp") != null) return error.SushiTpUnknownExpertTensor;
    return null;
}

/// Resolves a DS4.1 tensor `name` against `plan` using `ruleFor`.
pub fn sliceFor(plan: SlicePlan, name: []const u8) !?Slice {
    return plan.sliceForWith(name, ruleFor);
}

/// Verifies divisibility by `grains` and 128-wide Hadamard alignment for DS4.1 STQ/trellis tensors.
pub fn validateGrain(name: []const u8, shape: []const u64, ax: u8, grains: u32) !void {
    const leaf = if (std.mem.lastIndexOfScalar(u8, name, '.')) |dot| name[dot + 1 ..] else name;
    if (std.mem.eql(u8, leaf, "attn_sink") or std.mem.indexOf(u8, name, ".wo_a.") != null) {
        return slice_plan.validateGrainDivisible(shape, ax, grains, 1, 0);
    }
    const mult: u64 = if (std.mem.eql(u8, leaf, "trellis_pm") and ax == 1)
        32
    else if (std.mem.eql(u8, leaf, "trellis") or std.mem.eql(u8, leaf, "trellis_pm"))
        16
    else
        1;
    return slice_plan.validateGrainDivisible(shape, ax, grains, mult, 128);
}

test "dsv41_tp_rules: rules, sliceFor, and validateGrain match stq-tp-split.py for TP2 and TP4" {
    const t = std.testing;
    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .attn }), try ruleFor("layers.0.attn.wq_b.trellis"));
    try t.expectEqual(@as(?Rule, .{ .axis = 0, .family = .attn }), try ruleFor("mtp.2.attn.wo_a.suh"));
    try t.expectEqual(@as(?Rule, .{ .axis = 0, .family = .head }), try ruleFor("mtp.0.markov_head.head.weight"));
    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .moe }), try ruleFor("layers.39.ffn.shared_experts.w3.trellis"));
    try t.expectEqual(@as(?Rule, .{ .axis = 0, .family = .moe }), try ruleFor("layers.39.ffn.shared_experts.w2.suh"));
    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .moe }), try ruleFor("model.layers.5.mlp.switch_mlp.gate_proj.g2.trellis_pm"));
    try t.expectEqual(@as(?Rule, .{ .axis = 2, .family = .moe }), try ruleFor("mtp.1.mlp.switch_mlp.down_proj.g0.trellis_pm"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("model.layers.5.mlp.switch_mlp.gate_proj.g2.suh"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("model.layers.5.mlp.switch_mlp.down_proj.g2.svh"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("layers.0.attn.wq_a.trellis"));
    try expectError(error.SushiTpUnknownExpertTensor, ruleFor("model.layers.0.mlp.switch_mlp.mystery.g0.weight"));

    try validateGrain("head.trellis", &.{ 320, 8080, 96 }, 1, 1010);
    try validateGrain("head.svh", &.{129280}, 0, 1010);
    try validateGrain("head.weight", &.{ 129280, 5120 }, 0, 1010);
    try validateGrain("layers.0.attn.attn_sink", &.{ 64, 1 }, 0, 8);
    try validateGrain("layers.0.attn.wo_a.trellis", &.{ 8, 32, 32, 48 }, 0, 8);

    const p4 = try SlicePlan.initWithVocab(2, 4, 8, 640, 129280);
    try t.expectEqual(@as(?Slice, .{ .axis = 1, .lo = 506, .hi = 758, .grains = 1010 }), try sliceFor(p4, "head.trellis"));
    try t.expectEqual(@as(?Slice, .{ .axis = 0, .lo = 506, .hi = 758, .grains = 1010 }), try sliceFor(p4, "head.svh"));
    try t.expectEqual(@as(?Slice, null), try sliceFor(p4, "head.suh"));
}

test "dsv41_tp_rules: R3W-13 validateGrain rejects zero and overflow" {
    try expectError(error.SushiTpGeometry, validateGrain("head.svh", &.{0}, 0, 2));
    const huge: u64 = @as(u64, 1) << 60;
    try expectError(error.SushiTpGeometry, validateGrain("model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis_pm", &.{ 1, huge, 8, 2, 32 }, 1, 1));
    try expectError(error.SushiTpGeometry, validateGrain("head.trellis", &.{ 1, huge, 32 }, 1, 1));
}
