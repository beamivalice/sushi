//! Hy4-Flash's trunk-level drafter face behind Rank 1 `arch/drafter.zig`. Generator-level
//! DFly2 rounds stay in `hy4_drafter.zig` (`spec_rounds` in `hy4flash/arch.zig`) so
//! `arch/drafter.zig` stays strictly below `generate.zig`.
const std = @import("std");
const drafter_rows = @import("../drafter_rows.zig");
const spec_kind = @import("../spec_kind.zig");
const trunk_mod = @import("../trunk.zig");
const Trunk = trunk_mod.Trunk;

pub const kinds = [_]spec_kind.Kind{.dfly2};
pub const head_kind: spec_kind.Kind = .dfly2;

/// DFly2 drafts over the model's own state, so a request that drafts with it holds the model exclusively.
pub const Head = *Trunk;

pub fn headOf(xfm: *Trunk, _: bool, _: ?*anyopaque) ?Head {
    return if (xfm.arch_state.hy4flash.model != null and xfm.arch_state.hy4flash.drafter != null) xfm else null;
}

pub const diag_env: [:0]const u8 = "SUSHI_HY4_DFLY2_ROWS";
pub const max_verify_rows: u8 = 16;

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
    return if (xfm.arch_state.hy4flash.model) |m| m.config.dfly.draft else drafter_rows.default_block;
}

/// Resident Hy4-Flash DFly2 marginal verify cost (hy4_sched's resident `CostPriors`): without it
/// `SoloCost` keeps `drafter_rows.Cost`'s streamed default prior (`step_ms = 9 ms`), and PR #866's
/// `SoloPolicy.isStreamedCost()` (`prior >= 5.0`) would misclassify a resident load as streamed
/// (dead `calib_tail`, `short_drafts` clamping on `accepted == 1`, `step_ms >= 1.0` floors).
/// A streamed load keeps the defaults (`null`).
pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    return drafter_rows.CostPriors{ .plain_ms = 12.4, .step_ms = 2.5, .draft_ms = 4.5 };
}
