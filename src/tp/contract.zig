//! Type-enforced Tensor Parallel architecture contract, lifecycle state machine,
//! session epoching, and wire-geometry validation (pure `std` leaf, zero runtime cost).
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

/// Supported TP world sizes (`1, 2, 4, 8`).
pub const TpWorld = enum(u32) {
    tp1 = 1,
    tp2 = 2,
    tp4 = 4,
    tp8 = 8,

    pub fn checkedFromSize(size: u32) error{SushiTpGeometry}!TpWorld {
        return switch (size) {
            1 => .tp1,
            2 => .tp2,
            4 => .tp4,
            8 => .tp8,
            else => error.SushiTpGeometry,
        };
    }

    pub fn ranks(self: TpWorld) u32 {
        return @backingInt(self);
    }

    pub fn isDistributed(self: TpWorld) bool {
        return self != .tp1;
    }
};

/// Quantization / weight codec family used by a TP-sharded architecture.
pub const CodecKind = enum {
    stq_trellis,
    stq_pair1,
    mxfp4_dense,
    mxfp4_ragged,
    fast6_fast8,
    bf16_fp8,
};

/// Intermediate-axis grain sharding for MoE experts (every rank holds every expert's slice).
pub const InterGrainSpec = struct {
    grain_elements: u32,
    codec: CodecKind,
};

/// Expert-ID sharding for MoE experts (each rank holds a disjoint range `[expert_lo..expert_hi)`).
pub const ExpertIdSpec = struct {
    expert_alignment: u32,
    codec: CodecKind,
};

/// Dense FFN intermediate-axis sharding for non-MoE models.
pub const DenseInterSpec = struct {
    grain_elements: u32,
    codec: CodecKind,
};

/// Explicit MoE/FFN sharding strategy declared by every TP-capable model (no catch-all default).
pub const MoeSharding = union(enum) {
    inter_grain: InterGrainSpec,
    expert_id: ExpertIdSpec,
    dense_inter: DenseInterSpec,
    none,
};

/// Execution locality of auxiliary subsystems (drafter / LM head / vision tower).
pub const Locality = enum {
    rank0_local,
    tp_sharded,
};

/// Per-token AllReduce wire payload geometry validated against JACCL Bucket-0 capacity.
pub const WireGeometry = struct {
    max_row_bytes: u32,
    fused_allreduce_cols: u32,

    pub fn bf16Row(cols: u32) WireGeometry {
        return .{
            .max_row_bytes = cols *| 2,
            .fused_allreduce_cols = cols,
        };
    }

    pub fn fitsBucket0(self: WireGeometry, bucket0_bytes: usize) bool {
        return self.max_row_bytes <= bucket0_bytes;
    }

    pub fn validateBucket0(self: WireGeometry, bucket0_bytes: usize) error{WireRowExceedsBucket0}!void {
        if (self.max_row_bytes > bucket0_bytes) return error.WireRowExceedsBucket0;
    }
};

/// Monotonic per-process TP session epoch bumped on every `bringUp()` and `takeDown()`.
/// Zero (`invalid`) represents no active session and never matches any live epoch.
pub const TpSessionEpoch = enum(u64) {
    invalid = 0,
    _,

    pub fn isValid(self: TpSessionEpoch) bool {
        return self != .invalid;
    }

    pub fn raw(self: TpSessionEpoch) u64 {
        return @backingInt(self);
    }

    pub fn fromRaw(v: u64) TpSessionEpoch {
        return @fromBackingInt(v);
    }

    pub fn next(self: TpSessionEpoch) TpSessionEpoch {
        const n = @backingInt(self) +% 1;
        return @fromBackingInt(if (n == 0) 1 else n);
    }
};

/// Epoch-qualified follower snapshot handle. Prevents stale pre-reconnect RAM cache hits
/// from ever sending a dead-session `snap_id` to followers after `#1230` reconnects.
pub const EpochedSnapId = struct {
    epoch: TpSessionEpoch = .invalid,
    id: u64 = 0,

    pub const none: EpochedSnapId = .{ .epoch = .invalid, .id = 0 };

    pub fn isValid(self: EpochedSnapId) bool {
        return self.epoch.isValid() and self.id != 0;
    }

    pub fn matches(self: EpochedSnapId, current: TpSessionEpoch) bool {
        return self.isValid() and current.isValid() and self.epoch == current;
    }

    pub fn eql(self: EpochedSnapId, other: EpochedSnapId) bool {
        return self.epoch == other.epoch and self.id == other.id;
    }
};

/// Typed handshake domain separator replacing raw `bool is_reconnect`.
/// Ensures cold-restarted followers fail fast (`SushiTpConfigMismatch`) against a
/// warm-reconnecting leader instead of deadlocking between warmup and `.reset_cache`.
pub const HandshakeMode = enum {
    cold_boot,
    warm_reconnect,
};

/// Single atomic 6-state TP transport lifecycle replacing scattered `lost_flag`,
/// `reconnecting`, and `cancel_asked` booleans.
///
/// Key invariant: `.reconnecting_reset_cache` simultaneously reports
/// `isHealthLost() == true` (keeping `/health` 503 with zero flicker) AND
/// `canLeadCollectives() == true` (allowing leader `resetCache` to send `.reset_cache`).
pub const TpLifecyclePhase = enum(u8) {
    standalone = 0,
    active = 1,
    lost = 2,
    reconnecting_transport = 3,
    reconnecting_reset_cache = 4,
    leaving = 5,

    pub fn isHealthLost(self: TpLifecyclePhase) bool {
        return switch (self) {
            .lost, .reconnecting_transport, .reconnecting_reset_cache => true,
            .standalone, .active, .leaving => false,
        };
    }

    pub fn canLeadCollectives(self: TpLifecyclePhase) bool {
        return switch (self) {
            .active, .reconnecting_reset_cache => true,
            .standalone, .lost, .reconnecting_transport, .leaving => false,
        };
    }

    pub fn isReconnecting(self: TpLifecyclePhase) bool {
        return switch (self) {
            .reconnecting_transport, .reconnecting_reset_cache => true,
            .standalone, .active, .lost, .leaving => false,
        };
    }

    pub fn needsShutdownCancel(self: TpLifecyclePhase) bool {
        return switch (self) {
            .lost, .reconnecting_transport, .reconnecting_reset_cache => true,
            .standalone, .active, .leaving => false,
        };
    }

    pub fn isLost(self: TpLifecyclePhase) bool {
        return switch (self) {
            .lost => true,
            .standalone, .active, .reconnecting_transport, .reconnecting_reset_cache, .leaving => false,
        };
    }

    pub fn isLeaving(self: TpLifecyclePhase) bool {
        return switch (self) {
            .leaving => true,
            .standalone, .active, .lost, .reconnecting_transport, .reconnecting_reset_cache => false,
        };
    }
};

/// Sealed comptime witness proving an architecture explicitly declared its full TP contract.
pub const TpArchToken = struct {
    _sealed: void = {},
    arch_name: []const u8,
    moe_sharding: MoeSharding,
    drafter_locality: Locality,
    head_locality: Locality,
};

/// Validates a model architecture's TP contract at `comptime` and returns a sealed `TpArchToken`.
/// Requires non-defaulted `moe_sharding`, `drafter_locality`, `head_locality`, `wireGeometry`,
/// and `configDigest` declarations on `Spec`.
pub fn bindModel(comptime Spec: type) TpArchToken {
    comptime {
        if (!@hasDecl(Spec, "moe_sharding"))
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): missing `pub const moe_sharding: MoeSharding`");
        if (@TypeOf(Spec.moe_sharding) != MoeSharding)
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `moe_sharding` must have type `MoeSharding`");
        switch (Spec.moe_sharding) {
            .inter_grain => |g| if (g.grain_elements == 0)
                @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `inter_grain.grain_elements` must be > 0"),
            .expert_id => |e| if (e.expert_alignment == 0)
                @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `expert_id.expert_alignment` must be > 0"),
            .dense_inter => |d| if (d.grain_elements == 0)
                @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `dense_inter.grain_elements` must be > 0"),
            .none => {},
        }

        if (!@hasDecl(Spec, "drafter_locality"))
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): missing `pub const drafter_locality: Locality`");
        if (@TypeOf(Spec.drafter_locality) != Locality)
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `drafter_locality` must have type `Locality`");

        if (!@hasDecl(Spec, "head_locality"))
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): missing `pub const head_locality: Locality`");
        if (@TypeOf(Spec.head_locality) != Locality)
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `head_locality` must have type `Locality`");

        if (!@hasDecl(Spec, "wireGeometry"))
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): missing `pub fn wireGeometry(...) WireGeometry`");
        const wg_info = @typeInfo(@TypeOf(Spec.wireGeometry));
        if (wg_info != .@"fn" or wg_info.@"fn".return_type != WireGeometry)
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `wireGeometry` must be a function returning `WireGeometry`");

        if (!@hasDecl(Spec, "configDigest"))
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): missing `pub fn configDigest(...)`");
        const cd_info = @typeInfo(@TypeOf(Spec.configDigest));
        if (cd_info != .@"fn")
            @compileError("TP contract violation (" ++ @typeName(Spec) ++ "): `configDigest` must be a function");

        const name: []const u8 = if (@hasDecl(Spec, "arch_name")) Spec.arch_name else @typeName(Spec);
        return .{
            ._sealed = {},
            .arch_name = name,
            .moe_sharding = Spec.moe_sharding,
            .drafter_locality = Spec.drafter_locality,
            .head_locality = Spec.head_locality,
        };
    }
}

test "contract: TpLifecyclePhase exhaustive predicate truth table across all 6 states" {
    const Row = struct {
        phase: TpLifecyclePhase,
        health_lost: bool,
        can_lead: bool,
        reconnecting: bool,
        needs_cancel: bool,
        is_lost: bool,
        is_leaving: bool,
    };
    const table = [_]Row{
        .{ .phase = .standalone, .health_lost = false, .can_lead = false, .reconnecting = false, .needs_cancel = false, .is_lost = false, .is_leaving = false },
        .{ .phase = .active, .health_lost = false, .can_lead = true, .reconnecting = false, .needs_cancel = false, .is_lost = false, .is_leaving = false },
        .{ .phase = .lost, .health_lost = true, .can_lead = false, .reconnecting = false, .needs_cancel = true, .is_lost = true, .is_leaving = false },
        .{ .phase = .reconnecting_transport, .health_lost = true, .can_lead = false, .reconnecting = true, .needs_cancel = true, .is_lost = false, .is_leaving = false },
        // Critical invariant: post-reconnect resetCache window holds /health at 503 AND allows collectives.
        .{ .phase = .reconnecting_reset_cache, .health_lost = true, .can_lead = true, .reconnecting = true, .needs_cancel = true, .is_lost = false, .is_leaving = false },
        .{ .phase = .leaving, .health_lost = false, .can_lead = false, .reconnecting = false, .needs_cancel = false, .is_lost = false, .is_leaving = true },
    };

    try testing.expectEqual(@as(usize, std.enums.values(TpLifecyclePhase).len), table.len);
    for (table) |r| {
        try testing.expectEqual(r.health_lost, r.phase.isHealthLost());
        try testing.expectEqual(r.can_lead, r.phase.canLeadCollectives());
        try testing.expectEqual(r.reconnecting, r.phase.isReconnecting());
        try testing.expectEqual(r.needs_cancel, r.phase.needsShutdownCancel());
        try testing.expectEqual(r.is_lost, r.phase.isLost());
        try testing.expectEqual(r.is_leaving, r.phase.isLeaving());
    }
    try testing.expect(TpLifecyclePhase.reconnecting_reset_cache.isHealthLost() and TpLifecyclePhase.reconnecting_reset_cache.canLeadCollectives());
}

test "contract: WireGeometry.validateBucket0 accepts 7.5 KiB..16 KiB rows and rejects oversized rows" {
    const bucket0: usize = 16384;
    const row_10k = WireGeometry.bf16Row(5120);
    const row_7k5 = WireGeometry.bf16Row(3840);
    const row_14k = WireGeometry.bf16Row(7168);
    const exact_max = WireGeometry.bf16Row(8192);
    const too_wide = WireGeometry.bf16Row(8193);

    try testing.expectEqual(@as(u32, 10240), row_10k.max_row_bytes);
    try testing.expectEqual(@as(u32, 7680), row_7k5.max_row_bytes);
    try testing.expectEqual(@as(u32, 14336), row_14k.max_row_bytes);

    try row_10k.validateBucket0(bucket0);
    try row_7k5.validateBucket0(bucket0);
    try row_14k.validateBucket0(bucket0);
    try exact_max.validateBucket0(bucket0);
    try expectError(error.WireRowExceedsBucket0, too_wide.validateBucket0(bucket0));
    try expectError(error.WireRowExceedsBucket0, row_14k.validateBucket0(10240));
}

test "contract: TpWorld, TpSessionEpoch, EpochedSnapId, and bindModel" {
    try testing.expectEqual(TpWorld.tp1, try TpWorld.checkedFromSize(1));
    try testing.expectEqual(TpWorld.tp2, try TpWorld.checkedFromSize(2));
    try testing.expectEqual(TpWorld.tp4, try TpWorld.checkedFromSize(4));
    try testing.expectEqual(TpWorld.tp8, try TpWorld.checkedFromSize(8));
    try testing.expect(!TpWorld.tp1.isDistributed());
    try testing.expect(TpWorld.tp2.isDistributed());
    try expectError(error.SushiTpGeometry, TpWorld.checkedFromSize(0));
    try expectError(error.SushiTpGeometry, TpWorld.checkedFromSize(3));
    try expectError(error.SushiTpGeometry, TpWorld.checkedFromSize(6));

    try testing.expect(!TpSessionEpoch.invalid.isValid());
    const e1 = TpSessionEpoch.invalid.next();
    const e2 = e1.next();
    try testing.expect(e1.isValid() and e2.isValid() and e1 != e2);
    const max_e: TpSessionEpoch = .fromRaw(std.math.maxInt(u64));
    try testing.expectEqual(@as(u64, 1), max_e.next().raw());

    try testing.expect(!EpochedSnapId.none.isValid());
    try testing.expect(!EpochedSnapId.none.matches(e1));
    const s1: EpochedSnapId = .{ .epoch = e1, .id = 7 };
    try testing.expect(s1.isValid());
    try testing.expect(s1.matches(e1));
    try testing.expect(!s1.matches(e2));
    try testing.expect(!s1.matches(.invalid));
    try testing.expect(!(EpochedSnapId{ .epoch = e1, .id = 0 }).matches(e1));
    try testing.expect(!(EpochedSnapId{ .epoch = .invalid, .id = 7 }).matches(e1));

    const FakeSpec = struct {
        pub const arch_name: []const u8 = "fake";
        pub const moe_sharding: MoeSharding = .{ .dense_inter = .{ .grain_elements = 128, .codec = .bf16_fp8 } };
        pub const drafter_locality: Locality = .rank0_local;
        pub const head_locality: Locality = .tp_sharded;
        pub fn wireGeometry() WireGeometry {
            return WireGeometry.bf16Row(4096);
        }
        pub fn configDigest() void {}
    };
    const tok = comptime bindModel(FakeSpec);
    try testing.expectEqualStrings("fake", tok.arch_name);
    try testing.expectEqual(Locality.rank0_local, tok.drafter_locality);
    try testing.expectEqual(Locality.tp_sharded, tok.head_locality);
}
