//! Model-agnostic, type-enforced per-rank Tensor Parallel shard descriptor (`TpShardSpec`).
//!
//! Pure `std` + `tp/contract.zig` leaf (zero runtime cost, zero model-specific tensor names).
//! Every field of `TpShardSpec` is intentionally non-defaulted so architectures must explicitly
//! declare their attention sharding, MoE/FFN sharding strategy, wire geometry, drafter/head
//! locality, and vocabulary slice instead of faking a single model's grain plan.
const std = @import("std");
const contract = @import("contract.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

pub const TpWorld = contract.TpWorld;
pub const WireGeometry = contract.WireGeometry;
pub const MoeSharding = contract.MoeSharding;
pub const Locality = contract.Locality;
pub const TpArchToken = contract.TpArchToken;

/// Half-open `[lo, hi)` shard slice within a dimension of total width `total`.
pub const ShardRange = struct {
    lo: u32,
    hi: u32,
    total: u32,

    pub fn count(self: ShardRange) u32 {
        return self.hi - self.lo;
    }

    pub fn isSharded(self: ShardRange) bool {
        return self.lo > 0 or self.hi < self.total;
    }

    pub fn isFull(self: ShardRange) bool {
        return self.lo == 0 and self.hi == self.total;
    }

    pub fn full(total: u32) ShardRange {
        return .{ .lo = 0, .hi = total, .total = total };
    }

    pub fn even(total: u32, rank: u32, size: TpWorld) error{SushiTpGeometry}!ShardRange {
        const sz = size.ranks();
        if (rank >= sz or total == 0 or total % sz != 0) return error.SushiTpGeometry;
        const per = total / sz;
        return .{
            .lo = rank * per,
            .hi = (rank + 1) * per,
            .total = total,
        };
    }

    pub fn validate(self: ShardRange) error{SushiTpGeometry}!void {
        if (self.lo >= self.hi or self.hi > self.total) return error.SushiTpGeometry;
    }
};

/// Complete, model-agnostic per-rank TP sharding specification with all non-defaulted fields.
pub const TpShardSpec = struct {
    rank: u32,
    size: TpWorld,
    wire: WireGeometry,
    attn_heads: ShardRange,
    moe_sharding: MoeSharding,
    drafter_locality: Locality,
    head_locality: Locality,
    vocab: ShardRange,

    /// Builds and validates a `TpShardSpec` directly from an architecture's sealed `TpArchToken`
    /// so runtime sharding metadata cannot drift from its comptime `TpModelSpec`.
    pub fn fromToken(
        tok: TpArchToken,
        rank: u32,
        size: TpWorld,
        wire: WireGeometry,
        attn_heads: ShardRange,
        vocab: ShardRange,
    ) error{SushiTpGeometry}!TpShardSpec {
        if (!tok.isValid()) return error.SushiTpGeometry;
        const spec: TpShardSpec = .{
            .rank = rank,
            .size = size,
            .wire = wire,
            .attn_heads = attn_heads,
            .moe_sharding = tok.moe_sharding,
            .drafter_locality = tok.drafter_locality,
            .head_locality = tok.head_locality,
            .vocab = vocab,
        };
        try spec.validate();
        return spec;
    }

    pub fn worldSize(self: TpShardSpec) u32 {
        return self.size.ranks();
    }

    pub fn isDistributed(self: TpShardSpec) bool {
        return self.size.isDistributed();
    }

    pub fn isLead(self: TpShardSpec) bool {
        return self.rank == 0;
    }

    pub fn isFollower(self: TpShardSpec) bool {
        return self.size.isDistributed() and self.rank > 0;
    }

    pub fn drafterActiveOnRank(self: TpShardSpec) bool {
        return switch (self.drafter_locality) {
            .rank0_local => self.rank == 0,
            .tp_sharded => true,
        };
    }

    pub fn headShardActive(self: TpShardSpec) bool {
        return self.head_locality == .tp_sharded and self.size.isDistributed() and self.vocab.isSharded();
    }

    /// Computes this rank's disjoint expert-ID range `[lo, hi)` when `moe_sharding == .expert_id`.
    pub fn expertRange(self: TpShardSpec, total_experts: u32) error{SushiTpGeometry}!ShardRange {
        const es = switch (self.moe_sharding) {
            .expert_id => |spec| spec,
            else => return error.SushiTpGeometry,
        };
        const r = try ShardRange.even(total_experts, self.rank, self.size);
        if (es.expert_alignment == 0 or r.count() % es.expert_alignment != 0) return error.SushiTpGeometry;
        return r;
    }

    /// Validates internal consistency across rank, world size, wire row, attention heads,
    /// MoE sharding parameters, and head locality vs vocabulary range.
    pub fn validate(self: TpShardSpec) error{SushiTpGeometry}!void {
        if (self.rank >= self.size.ranks()) return error.SushiTpGeometry;
        if (self.wire.max_row_bytes == 0 or self.wire.fused_allreduce_cols == 0) return error.SushiTpGeometry;
        try self.attn_heads.validate();
        if (self.vocab.total > 0) {
            try self.vocab.validate();
            if (self.head_locality == .rank0_local and !self.vocab.isFull()) return error.SushiTpGeometry;
        } else if (self.vocab.lo != 0 or self.vocab.hi != 0) {
            return error.SushiTpGeometry;
        }
        if (!self.size.isDistributed()) {
            if (self.attn_heads.isSharded()) return error.SushiTpGeometry;
            if (self.vocab.total > 0 and self.vocab.isSharded()) return error.SushiTpGeometry;
        }
        switch (self.moe_sharding) {
            .inter_grain => |g| if (g.grain_elements == 0) return error.SushiTpGeometry,
            .expert_id => |e| if (e.expert_alignment == 0) return error.SushiTpGeometry,
            .dense_inter => |d| if (d.grain_elements == 0) return error.SushiTpGeometry,
            .none => {},
        }
    }

    /// Validates `self` and ensures its sharding family, structural grain/alignment, and localities match `tok`.
    /// Per-checkpoint `codec` specialization within the same sharding family (e.g. `.mxfp4_ragged` vs `.stq_pair1`) is permitted.
    pub fn validateWithToken(self: TpShardSpec, tok: TpArchToken) error{SushiTpGeometry}!void {
        if (!tok.isValid()) return error.SushiTpGeometry;
        try self.validate();
        if (std.meta.activeTag(self.moe_sharding) != std.meta.activeTag(tok.moe_sharding))
            return error.SushiTpGeometry;
        switch (self.moe_sharding) {
            .inter_grain => |g| if (g.grain_elements != tok.moe_sharding.inter_grain.grain_elements) return error.SushiTpGeometry,
            .expert_id => |e| if (e.expert_alignment != tok.moe_sharding.expert_id.expert_alignment) return error.SushiTpGeometry,
            .dense_inter => |d| if (d.grain_elements != tok.moe_sharding.dense_inter.grain_elements) return error.SushiTpGeometry,
            .none => {},
        }
        if (self.drafter_locality != tok.drafter_locality or self.head_locality != tok.head_locality)
            return error.SushiTpGeometry;
    }
};

test "shard_spec: all TpShardSpec fields are non-defaulted and validate consistently" {
    inline for (@typeInfo(TpShardSpec).@"struct".field_attrs) |fa| {
        try testing.expect(fa.default_value_ptr == null);
    }

    const ExpertIdModel = struct {
        pub const arch_name: []const u8 = "expert_id_mock";
        pub const spec_capable: bool = false;
        pub const moe_sharding: MoeSharding = .{ .expert_id = .{ .expert_alignment = 1, .codec = .mxfp4_ragged } };
        pub const drafter_locality: Locality = .rank0_local;
        pub const head_locality: Locality = .rank0_local;
        pub fn wireGeometry() WireGeometry {
            return WireGeometry.bf16Row(7168);
        }
        pub fn configDigest() void {}
    };
    const tok = comptime contract.bindModel(ExpertIdModel);

    const r1 = try TpShardSpec.fromToken(
        tok,
        1,
        .tp2,
        WireGeometry.bf16Row(7168),
        try ShardRange.even(48, 1, .tp2),
        ShardRange.full(131072),
    );
    try r1.validateWithToken(tok);
    try testing.expectEqual(@as(u32, 2), r1.worldSize());
    try testing.expect(r1.isDistributed());
    try testing.expect(!r1.isLead());
    try testing.expect(r1.isFollower());
    try testing.expect(!r1.drafterActiveOnRank());
    try testing.expect(!r1.headShardActive());
    try testing.expectEqual(ShardRange{ .lo = 24, .hi = 48, .total = 48 }, r1.attn_heads);
    try testing.expectEqual(ShardRange{ .lo = 256, .hi = 512, .total = 512 }, try r1.expertRange(512));

    const r0 = try TpShardSpec.fromToken(
        tok,
        0,
        .tp2,
        WireGeometry.bf16Row(7168),
        try ShardRange.even(48, 0, .tp2),
        ShardRange.full(131072),
    );
    try testing.expect(r0.isLead());
    try testing.expect(!r0.isFollower());
    try testing.expect(r0.drafterActiveOnRank());
    try testing.expectEqual(ShardRange{ .lo = 0, .hi = 256, .total = 512 }, try r0.expertRange(512));

    // Sharded vocab is refused when head_locality == .rank0_local.
    try expectError(error.SushiTpGeometry, TpShardSpec.fromToken(
        tok,
        0,
        .tp2,
        WireGeometry.bf16Row(7168),
        try ShardRange.even(48, 0, .tp2),
        .{ .lo = 0, .hi = 65536, .total = 131072 },
    ));
    // rank >= size is refused.
    try expectError(error.SushiTpGeometry, TpShardSpec.fromToken(
        tok,
        2,
        .tp2,
        WireGeometry.bf16Row(7168),
        .{ .lo = 0, .hi = 24, .total = 48 },
        ShardRange.full(131072),
    ));
}

test "shard_spec: inter_grain + tp_sharded head/drafter spec validates and rejects expertRange" {
    const InterGrainModel = struct {
        pub const arch_name: []const u8 = "inter_grain_mock";
        pub const spec_capable: bool = false;
        pub const moe_sharding: MoeSharding = .{ .inter_grain = .{ .grain_elements = 128, .codec = .stq_trellis } };
        pub const drafter_locality: Locality = .tp_sharded;
        pub const head_locality: Locality = .tp_sharded;
        pub fn wireGeometry() WireGeometry {
            return WireGeometry.bf16Row(5120);
        }
        pub fn configDigest() void {}
    };
    const tok = comptime contract.bindModel(InterGrainModel);
    const sp = try TpShardSpec.fromToken(
        tok,
        1,
        .tp2,
        WireGeometry.bf16Row(5120),
        .{ .lo = 32, .hi = 64, .total = 64 },
        .{ .lo = 64640, .hi = 129280, .total = 129280 },
    );
    try sp.validateWithToken(tok);
    try testing.expect(sp.drafterActiveOnRank());
    try testing.expect(sp.headShardActive());
    try expectError(error.SushiTpGeometry, sp.expertRange(256));

    // Codec specialization within the same family is allowed; structural grain mismatch is refused.
    var alt_codec = sp;
    alt_codec.moe_sharding = .{ .inter_grain = .{ .grain_elements = 128, .codec = .stq_pair1 } };
    try alt_codec.validateWithToken(tok);

    var bad_grain = sp;
    bad_grain.moe_sharding = .{ .inter_grain = .{ .grain_elements = 64, .codec = .stq_trellis } };
    try expectError(error.SushiTpGeometry, bad_grain.validateWithToken(tok));

    // Single-rank `.tp1` specs cannot claim sharded heads or vocab.
    try expectError(error.SushiTpGeometry, TpShardSpec.fromToken(
        tok,
        0,
        .tp1,
        WireGeometry.bf16Row(5120),
        .{ .lo = 0, .hi = 32, .total = 64 },
        ShardRange.full(129280),
    ));
}
