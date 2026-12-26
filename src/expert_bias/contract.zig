//! Sealed comptime contract enforcing mandatory `--expert-cache-bias auto`,
//! per-layer gap sampling, warmup suppression, prefix-cache isolation, and
//! config-parameterized `RouterScoreKind` for every streamed MoE architecture.
//!
//! Pure-std host leaf mirroring `src/tp/contract.zig` (zero runtime cost, zero mutable globals).
const std = @import("std");
const preset = @import("preset.zig");
const math = @import("math.zig");

pub const CacheBiasScale = preset.CacheBiasScale;
pub const expert_cache_bias_max = preset.expert_cache_bias_max;
pub const RouterScoreKind = math.RouterScoreKind;

/// Non-defaulted, type-enforced expert-cache-bias descriptor required from every
/// streamed MoE architecture (`Spec.descriptor`).
/// Every field is intentionally non-defaulted so omitting ANY field is a compile error.
pub const BiasSpecDescriptor = struct {
    arch: []const u8,
    supports_auto: bool,
    has_gap_sampler: bool,
    has_warmup_guard: bool,
    has_prefix_isolation: bool,
    preset_scale: CacheBiasScale,
};

/// Returns true if any field of struct `T` declares a default value.
pub fn hasDefaultField(comptime T: type) bool {
    const info = @typeInfo(T).@"struct";
    for (info.field_attrs) |fattr| {
        if (fattr.default_value_ptr != null) return true;
    }
    return false;
}

comptime {
    const info = @typeInfo(BiasSpecDescriptor).@"struct";
    for (info.field_names, info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null)
            @compileError("BiasSpecDescriptor field '" ++ fname ++ "' must not have a default value");
    }
}

/// Private opaque seal type: non-`pub` inside `src/expert_bias/contract.zig` with no default value
/// and zero per-unit global storage (`@ptrFromInt` constant tag), so NO external module can safely
/// forge an `ExpertBiasToken` without calling `contract.bindModel(...)` across both `-Dunits=false`
/// and `-Dunits=true` builds.
const Seal = opaque {};
const bound_seal: *const Seal = @ptrFromInt(0x5355_5348_495F_4253); // "SUSHI_BS"

/// Sealed comptime witness proving an architecture explicitly declared its full expert-bias contract.
pub const ExpertBiasToken = struct {
    _bias_seal: *const Seal,
    arch: []const u8,
    preset_scale: CacheBiasScale,

    pub fn isValid(self: ExpertBiasToken) bool {
        return self._bias_seal == bound_seal;
    }

    pub fn eql(self: ExpertBiasToken, other: ExpertBiasToken) bool {
        return self._bias_seal == other._bias_seal and
            std.mem.eql(u8, self.arch, other.arch) and
            std.meta.eql(self.preset_scale, other.preset_scale);
    }
};

/// Validates a model architecture's expert-bias contract at `comptime` and returns its descriptor.
/// Enforces non-empty `arch`, mandatory `supports_auto`, `has_gap_sampler`, `has_warmup_guard`,
/// `has_prefix_isolation`, strictly monotonic `preset_scale` within `(0, expert_cache_bias_max]`,
/// and `pub fn routerScoreKind(cfg) ?RouterScoreKind`.
pub fn validateSpec(comptime Spec: type) BiasSpecDescriptor {
    comptime {
        if (!@hasDecl(Spec, "descriptor"))
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): missing `pub const descriptor: BiasSpecDescriptor`");
        if (@TypeOf(Spec.descriptor) != BiasSpecDescriptor)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `descriptor` must have type `BiasSpecDescriptor`");

        const desc: BiasSpecDescriptor = Spec.descriptor;
        if (desc.arch.len == 0)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `descriptor.arch` must be non-empty");
        if (!desc.supports_auto)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `supports_auto` must be true (`auto` is mandatory for every MoE arch)");
        if (!desc.has_gap_sampler)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `has_gap_sampler` must be true");
        if (!desc.has_warmup_guard)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `has_warmup_guard` must be true");
        if (!desc.has_prefix_isolation)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `has_prefix_isolation` must be true");
        if (!desc.preset_scale.isValidMonotonic())
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `preset_scale` must satisfy 0 < verylow < low < medium < high < max <= expert_cache_bias_max");

        if (!@hasDecl(Spec, "routerScoreKind"))
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): missing `pub fn routerScoreKind(cfg) ?RouterScoreKind`");
        const rsk_info = @typeInfo(@TypeOf(Spec.routerScoreKind));
        if (rsk_info != .@"fn" or rsk_info.@"fn".param_types.len != 1 or rsk_info.@"fn".return_type != ?RouterScoreKind)
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `routerScoreKind` must have signature `(cfg) ?RouterScoreKind`");

        return desc;
    }
}

/// Validates `Spec` at `comptime` and mints a sealed `ExpertBiasToken`.
pub fn bindModel(comptime Spec: type) ExpertBiasToken {
    comptime {
        const desc = validateSpec(Spec);
        return .{
            ._bias_seal = bound_seal,
            .arch = desc.arch,
            .preset_scale = desc.preset_scale,
        };
    }
}

/// Comptime check used by `ArchVTable` registration to prove `tok` was minted by `bindModel(Spec)`.
pub fn verifyBound(comptime Spec: type, comptime tok: ExpertBiasToken) void {
    comptime {
        const expected = bindModel(Spec);
        if (!tok.isValid() or !tok.eql(expected)) {
            @compileError("ExpertBias contract violation (" ++ @typeName(Spec) ++ "): `expert_bias_token` must be minted via `expert_bias.contract.bindModel(ExpertBiasSpec)`");
        }
    }
}

test "expert_bias.contract: BiasSpecDescriptor has zero defaults and bindModel/verifyBound seal works" {
    const t = std.testing;
    try t.expect(!comptime hasDefaultField(BiasSpecDescriptor));
    const WithDefault = struct { a: u32, b: bool = false };
    try t.expect(comptime hasDefaultField(WithDefault));

    const FakeCfg = struct {
        bias_on_score: bool,
        hybrid_probe: bool = false,
    };
    const FakeSpec = struct {
        pub const descriptor: BiasSpecDescriptor = .{
            .arch = "fake_moe",
            .supports_auto = true,
            .has_gap_sampler = true,
            .has_warmup_guard = true,
            .has_prefix_isolation = true,
            .preset_scale = CacheBiasScale.unified,
        };
        pub fn routerScoreKind(cfg: *const FakeCfg) ?RouterScoreKind {
            if (cfg.hybrid_probe) return null;
            return if (cfg.bias_on_score) .positive_score_with_bias else .signed_logit_with_bias;
        }
    };

    const tok = comptime bindModel(FakeSpec);
    comptime verifyBound(FakeSpec, tok);
    try t.expect(tok.isValid());
    try t.expectEqualStrings("fake_moe", tok.arch);
    try t.expectEqual(CacheBiasScale.unified, tok.preset_scale);

    const nano: FakeCfg = .{ .bias_on_score = true };
    const flash: FakeCfg = .{ .bias_on_score = false };
    const probe: FakeCfg = .{ .bias_on_score = true, .hybrid_probe = true };
    try t.expectEqual(RouterScoreKind.positive_score_with_bias, FakeSpec.routerScoreKind(&nano).?);
    try t.expectEqual(RouterScoreKind.signed_logit_with_bias, FakeSpec.routerScoreKind(&flash).?);
    try t.expectEqual(@as(?RouterScoreKind, null), FakeSpec.routerScoreKind(&probe));
}
