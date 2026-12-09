//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a Hy4-Flash load: its tiny fixture
//! and the reads only this arch can make. The STQ tiny ships DFly2, so the speculative cells run on it.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const Trunk = @import("../trunk.zig").Trunk;
const contract_util = @import("../arch/contract_util.zig");

pub const fixtures = [_][:0]const u8{ "HY4_BF16_TINY", "HY4_STQ_TINY" };

pub const openTurn = @import("../test_support.zig").openTurn;

/// Every Hy4 load runs on Sushi Cooler: there is no MLX load to hold one to, so the cells that need one skip.
pub const mlx_arm = false;

/// A forward reads out its last row alone (`hy4_model.Readout.last`), however wide; a kld run asks for every row.
pub const reads_out_last_row_only = true;

/// A test load streams the experts, as the release's on a 32 GB Mac, and keeps DFly2 where the fixture ships it.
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
    const w = xfm.arch_state.hy4flash.weights orelse return error.Hy4ModelMissing;
    return contract_util.weightsMapOutsideRegions(&w);
}

/// Whether the load holds DFly2, which a fixture that ships it drafts with.
pub fn headLoaded(xfm: *Trunk) bool {
    return xfm.arch_state.hy4flash.drafter != null;
}

/// Whether a verify row is its serial step's bytes, so a greedy round says greedy's tokens.
pub const specIsGreedy = contract_util.isExl3K4;

/// `n` greedy tokens over `ids` in DFly2 rounds, every round width swept: the spec path a request takes.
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
    if (xfm.arch_state.hy4flash.drafter == null) return error.SkipZigTest;
    return contract_util.collectSpecTokens(a, xfm, ids, n, sampling, .{ .drafter_enabled = true }, diag, @import("hy4_drafter.zig").nextDrafterRound);
}

/// What a forward reads of request state `r`, in a fixed order, each array the caller's to free: every layer's ring and
/// open group whole, and its row stores' held rows (their reserve holds whatever its buffer last did).
pub fn stateRead(a: std.mem.Allocator, m: anytype, r: anytype) !std.ArrayList(mlx.mlx_array) {
    var out: std.ArrayList(mlx.mlx_array) = .empty;
    errdefer contract_util.freeArrayList(a, &out);
    for (r.state[0..m.config.layers]) |*st| {
        try contract_util.appendOptionalFields(a, &out, st, .{ "c", "c_scales", "c_biases", "k_pe", "open_buf" });
        for ([_]?@import("../row_store.zig").Store{ st.rows, st.pooled }) |maybe| if (maybe) |rows| {
            try contract_util.appendRowStore(a, &out, rows, m.s);
        };
    }
    return out;
}
