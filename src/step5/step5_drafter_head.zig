//! Step-5 trunk-level drafter metadata (`arch/drafter.zig`, Rank 1).
//!
//! Kept strictly free of `generate.zig` and `drafter_round.zig` so `arch/drafter.zig` stays
//! cycle-free; Generator-level MTP-3 rounds live in `step5_drafter.zig` (`arch.spec_rounds`).
const std = @import("std");
const drafter_rows = @import("../drafter_rows.zig");
const spec_kind = @import("../spec_kind.zig");
const trunk_mod = @import("../trunk.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_state = @import("step5_state.zig");

const Trunk = trunk_mod.Trunk;

pub const kinds = [_]spec_kind.Kind{.mtp};
pub const head_kind: spec_kind.Kind = .mtp;
pub const uses_drafter_rounds = true;

/// Step-5 MTP-3 drafts over the model's own embedding table and per-request `MtpRequestState`.
pub const Head = *Trunk;

pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    if (!mtp_enabled) return null;
    const st = step5_state.ofConst(xfm);
    return if (st.model != null and st.drafter != null) xfm else null;
}

/// Widest verify block for MTP-3: pending token `t1` plus up to `step5_mtp.max_layers` (3) drafted tokens.
pub const max_rows: usize = 1 + step5_mtp.max_layers;

pub fn drafterDiag() drafter_rows.Diag {
    const raw = std.c.getenv("SUSHI_STEP5_MTP_ROWS") orelse return .off;
    return drafter_rows.parseDiag(std.mem.span(raw), @intCast(max_rows));
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    const st = step5_state.ofConst(xfm);
    if (st.drafter) |d| return @intCast(d.num_layers);
    if (st.model) |m| if (m.config.num_nextn_predict_layers > 0) {
        return @min(m.config.num_nextn_predict_layers, @as(u32, step5_mtp.max_layers));
    };
    return @intCast(step5_mtp.max_layers);
}

/// Resident Step-5 MTP-3 verify/draft cost priors (`step5_sched` resident `CostPriors`);
/// streamed loads return null to keep `SoloCost`'s streamed defaults.
pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    return drafter_rows.CostPriors{ .plain_ms = 14.0, .step_ms = 2.8, .draft_ms = 4.5 };
}
