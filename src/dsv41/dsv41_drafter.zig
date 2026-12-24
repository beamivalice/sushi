//! DeepSeek-V4.1's trunk-level drafter face behind Rank 1 `arch/drafter.zig`. Generator-level
//! DSpark rounds live separately in `dsv41_dspark.zig` (`spec_rounds` in `dsv41/arch.zig`) so
//! `arch/drafter.zig` stays strictly below `generate.zig`.
const std = @import("std");
const drafter_rows = @import("../drafter_rows.zig");
const spec_kind = @import("../spec_kind.zig");
const trunk_mod = @import("../trunk.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_state = @import("dsv41_state.zig");
const Trunk = trunk_mod.Trunk;

pub const kinds = [_]spec_kind.Kind{.dspark};
pub const head_kind: spec_kind.Kind = .dspark;

/// The DSpark stages and their windows live on the model's own state, so a request that drafts with them holds the
/// model exclusively (`ownsModuleDecodeState`).
pub const Head = *Trunk;

/// The head of a load with DSpark's stages, or of a head-less lookup load (`lookup_spec.zig`): its rounds are the same
/// verify rounds with lookup drafts only, so the scheduler wires them as it wires DSpark's.
pub fn headOf(xfm: *Trunk, _: bool, _: ?*anyopaque) ?Head {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    return if (m.dspark != null or m.lookup_spec) xfm else null;
}

/// True when the drafter handle is a head-less lookup-only load (`--no-mtp` on a width-exact pack).
pub fn lookupOnly(xfm: *Trunk) bool {
    const m = dsv41_state.modelOf(xfm) orelse return false;
    return m.lookup_spec and m.dspark == null;
}

pub const diag_env: [:0]const u8 = "SUSHI_DSV41_DSPARK_ROWS";
pub const max_verify_rows: u8 = @intCast(dsv41_config.ring_slack);

var diag_cache: ?drafter_rows.Diag = null;

pub fn drafterDiag() drafter_rows.Diag {
    if (diag_cache) |d| return d;
    const d: drafter_rows.Diag = if (std.c.getenv(diag_env)) |r|
        drafter_rows.parseDiag(std.mem.span(r), max_verify_rows)
    else
        .off;
    diag_cache = d;
    return d;
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    return if (dsv41_state.modelOf(xfm)) |m| m.cfg.dspark.block else drafter_rows.default_block;
}

/// Resident DeepSeek-V4.1 STQ marginal verify cost scales down with TP world size on M5 Ultra
/// (TP1: ~2.5 ms/row; TP2: ~1.2 ms/row; TP4: ~0.65 ms/row vs 9 ms streamed prior);
/// keep `drafter_rows.Cost`'s default priors when experts stream from SSD.
pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    const model = dsv41_state.modelOf(xfm);
    const world: u32 = if (model) |m| (if (m.head_plan) |pl| pl.size else 1) else 1;
    if (world >= 4) return .{ .plain_ms = 11.5, .step_ms = 0.65, .draft_ms = 1.4 };
    if (world >= 2) return .{ .plain_ms = 16.0, .step_ms = 1.2, .draft_ms = 2.0 };
    // TP1 stock decode is ~14 ms. Only trunk visits repeat, not DSpark.
    var plain_ms: f32 = 14.5;
    if (model) |m| if (m.loop) |lp| {
        const layers: usize = m.cfg.layers;
        if (lp.depth > 1 and layers > 0) {
            plain_ms *= @as(f32, @floatFromInt(layers + lp.extraVisits())) / @as(f32, @floatFromInt(layers));
        }
    };
    return .{ .plain_ms = plain_ms, .step_ms = 2.5, .draft_ms = 3.0 };
}

pub fn testLoopCostPriors() !void {
    const model = @import("dsv41_types.zig");
    var xfm: Trunk = undefined;
    xfm.config = .{ .expert_resident = true };
    xfm.arch_state = .{};
    var m: model.Model = undefined;
    m.cfg = .{ .layers = 40 };
    m.head_plan = null;
    m.loop = null;
    dsv41_state.of(&xfm).model = &m;
    const stock = soloCostPriors(&xfm).?;
    try std.testing.expectEqual(@as(f32, 14.5), stock.plain_ms);
    var lp: model.Loop = undefined;
    var meta: @TypeOf(lp.meta) = undefined;
    meta.core_start = 10;
    meta.core_end = 22;
    lp.meta = meta;
    lp.depth = 1;
    m.loop = &lp;
    try std.testing.expectEqual(stock, soloCostPriors(&xfm).?);
    lp.depth = 3;
    lp.kv_mode = .last;
    try std.testing.expectApproxEqAbs(@as(f32, 23.2), soloCostPriors(&xfm).?.plain_ms, 0.001);
}
