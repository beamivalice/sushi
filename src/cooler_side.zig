//! Pack-format preflight for Sushi Cooler.
//! Every supported architecture runs exclusively on Sushi Cooler; an arch may declare
//! `coolerGap` to reject unsupported checkpoint formats before loading weights.
const std = @import("std");
const model = @import("model.zig");
const arch_config = @import("arch/config.zig");

/// If `config`'s arch declares `coolerGap` and this checkpoint format is unsupported on Sushi Cooler,
/// returns the user-facing refusal reason; null otherwise.
pub fn formatGap(config: *const model.ModelConfig) ?[]const u8 {
    return arch_config.coolerGap(config);
}

test "cooler side: formatGap delegates to the arch coolerGap hook" {
    const Gapped = struct {
        fn gap(config: *const model.ModelConfig) ?[]const u8 {
            return if (config.quant_bits == 4) "no 4-bit packs" else null;
        }
    };
    var c: model.ModelConfig = .{ .model_type = "unregistered" };
    try std.testing.expect(formatGap(&c) == null);
    try std.testing.expect(Gapped.gap(&c) == null);
    c.quant_bits = 4;
    try std.testing.expectEqualStrings("no 4-bit packs", Gapped.gap(&c).?);
}
