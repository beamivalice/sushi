const slicing = @import("../tp/slice_plan.zig");

pub const ModeSlice = struct { rank: u32, size: u32 };

pub const Geometry = struct {
    heads: u32,
    groups: slicing.GrainRange,
    inter: slicing.GrainRange,
    vocab: slicing.GrainRange,
    plan: ?slicing.SlicePlan,
};

pub fn geometry(mode: ModeSlice, heads: u32, groups: u32, inter: u32, vocab: u32) !Geometry {
    if ((mode.size != 1 and mode.size != 2 and mode.size != 4) or mode.rank >= mode.size)
        return error.SushiTpGeometry;
    if (groups == 0 or heads == 0 or heads % groups != 0 or inter == 0 or vocab == 0)
        return error.SushiTpGeometry;
    const full_vocab: slicing.GrainRange = .{ .lo = 0, .hi = vocab };
    if (mode.size == 1) return .{
        .heads = heads,
        .groups = .{ .lo = 0, .hi = groups },
        .inter = .{ .lo = 0, .hi = inter },
        .vocab = full_vocab,
        .plan = null,
    };
    const plan = try slicing.SlicePlan.initFull(mode.rank, mode.size, groups, inter, vocab, true);
    const attn = try plan.attnRange();
    return .{
        .heads = (attn.hi - attn.lo) * (heads / groups),
        .groups = attn,
        .inter = channels(try plan.moeRange()),
        .vocab = if (plan.headShardActive()) channels(try plan.headRange()) else full_vocab,
        .plan = plan,
    };
}

fn channels(grains: slicing.GrainRange) slicing.GrainRange {
    return .{ .lo = grains.lo * 128, .hi = grains.hi * 128 };
}
