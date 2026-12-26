//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a Hy4.1-Flash load: its tiny fixture
//! and the reads only this arch can make. The STQ tiny ships DFly2.1, so the speculative cells run on it.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_mod = @import("../model.zig");
const Trunk = @import("../trunk.zig").Trunk;
const contract_util = @import("../arch/contract_util.zig");
const hy4_state = @import("hy4_state.zig");

pub const fixtures = [_][:0]const u8{ "HY4_BF16_TINY", "HY4_STQ_TINY" };

pub const openTurn = @import("../test_support.zig").openTurn;

/// Every Hy4.1 load runs on Sushi Cooler: there is no MLX arm.
pub const mlx_arm = false;

/// A forward reads out its last row alone (`hy4_model.Readout.last`), however wide; a kld run asks for every row.
pub const reads_out_last_row_only = true;

/// A test load streams the experts and keeps DFly2.1 where the fixture ships it.
pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
    const ships = @import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, dir);
    try contract_util.prepareStreamed(a, config, dir, ships, 4 << 20);
}

/// The oracle's 40 prompt ids (allocated with `a`), read before any load; a pack without an oracle (the STQ tiny), 40
/// seeded ids under its vocabulary.
pub fn prompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    return contract_util.oraclePrompt(a, dir, 40, 40, 0x4d4, error.Hy4OracleIds);
}

/// The weights of a Cooler load held outside an owned region: every tensor the model reads is one the load placed.
pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const w = hy4_state.ofConst(xfm).weights orelse return error.Hy4ModelMissing;
    return contract_util.weightsMapOutsideRegions(w);
}

/// Whether the load holds DFly2.1, which a fixture that ships it drafts with.
pub fn headLoaded(xfm: *Trunk) bool {
    return hy4_state.ofConst(xfm).drafter != null;
}

/// Whether a verify row is its serial step's bytes, so a greedy round says greedy's tokens.
pub const specIsGreedy = contract_util.isTrellisK4;

/// `n` greedy tokens over `ids` in DFly2.1 rounds, every round width swept: the spec path a request takes.
pub fn specTokens(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0.0 });
}

/// `specTokens` under `sampling`.
pub fn specTokensWith(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, .sweep);
}

/// `specTokensWith`, every round verifying `depth` drafts.
pub fn specTokensAt(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, depth: u32) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, contract_util.drafterDiagForDepth(depth));
}

fn specRounds(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, diag: @import("../drafter_rows.zig").Diag) !std.ArrayList(u32) {
    if (hy4_state.ofConst(xfm).drafter == null) return error.SkipZigTest;
    return contract_util.collectSpecTokens(a, xfm, ids, n, sampling, .{ .drafter_enabled = true }, diag, @import("hy4_drafter.zig").nextDrafterRound);
}

/// What a forward reads of request state `r`, in a fixed order: 2-plane `sym_i8_gs16` (`c`, `c_scales`), BF16 `k_pe`,
/// and open group buffer (zero `c_biases` plane), plus held row-store buffers.
pub fn stateRead(a: std.mem.Allocator, m: anytype, r: anytype) !std.ArrayList(api.Arr) {
    var out: std.ArrayList(api.Arr) = .empty;
    errdefer contract_util.freeArrayList(a, &out);
    for (r.state[0..m.config.layers]) |*st| switch (st.*) {
        .empty => {},
        .sliding => |*sl| {
            try contract_util.appendOptionalFields(a, &out, sl, .{ "c", "c_scales", "k_pe" });
        },
        .sparse => |*sp| {
            try contract_util.appendOptionalFields(a, &out, sp, .{"open_buf"});
            for ([_]?@import("../row_store.zig").Store{ sp.rows, sp.pooled }) |maybe| if (maybe) |rows| {
                try contract_util.appendRowStore(a, &out, rows, m.s);
            };
        },
    };
    return out;
}
