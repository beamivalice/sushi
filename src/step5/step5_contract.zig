//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a Step-5-Preview load:
//! its tiny fixture (`STEP5_BF16_TINY`), oracle prompt, region ownership audit, and request state readout.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_mod = @import("../model.zig");
const Trunk = @import("../trunk.zig").Trunk;
const contract_util = @import("../arch/contract_util.zig");
const step5_state = @import("step5_state.zig");
const step5_store = @import("step5_store.zig");

pub const fixtures = [_][:0]const u8{"STEP5_BF16_TINY"};

pub const openTurn = @import("../test_support.zig").openTurn;

/// Every Step-5 load runs on Sushi Cooler: there is no MLX arm to opt out to.
pub const mlx_arm = false;

/// A forward reads out its last row alone (`step5_model.Model.Readout.last`).
pub const reads_out_last_row_only = true;

/// A test load streams routed experts through the `bf16_split` expert stream engine and keeps MTP-3 where shipped.
pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
    const ships = @import("step5_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, dir);
    try contract_util.prepareStreamed(a, config, dir, ships, 4 << 20);
    if (config.max_position_embeddings < 73728) config.max_position_embeddings = 73728;
}

/// The oracle prompt ids (allocated with `a`), read before any load; falls back to seeded ids when no oracle exists.
pub fn prompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    return contract_util.oraclePrompt(a, dir, null, 32, 0x57e5, error.Step5OracleIds);
}

/// Counts model weights held outside an owned region: must be zero on a Cooler load.
pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const w = step5_state.ofConst(xfm).weights orelse return error.Step5ModelMissing;
    return contract_util.weightsMapOutsideRegions(w);
}

/// Whether the load holds an MTP-3 drafter head.
pub fn headLoaded(xfm: *Trunk) bool {
    return step5_state.ofConst(xfm).drafter != null;
}

pub const specIsGreedy = contract_util.isTrellisK4;

pub fn specTokens(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0.0 });
}

pub fn specTokensWith(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, .sweep);
}

pub fn specTokensAt(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, depth: u32) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, contract_util.drafterDiagForDepth(depth));
}

fn specRounds(
    a: std.mem.Allocator,
    xfm: *Trunk,
    ids: []const u32,
    n: u32,
    sampling: @import("../sampler.zig").SamplingParams,
    diag: @import("../drafter_rows.zig").Diag,
) !std.ArrayList(u32) {
    if (step5_state.ofConst(xfm).drafter == null) return error.SkipZigTest;
    return contract_util.collectSpecTokens(a, xfm, ids, n, sampling, .{ .drafter_enabled = true }, diag, @import("step5_drafter.zig").nextDrafterRound);
}

/// Deterministic snapshot of everything a Step-5 forward reads from request state `r`.
pub fn stateRead(a: std.mem.Allocator, m: anytype, r: anytype) !std.ArrayList(api.Arr) {
    var out: std.ArrayList(api.Arr) = .empty;
    errdefer contract_util.freeArrayList(a, &out);
    for (r.state[0..m.config.num_hidden_layers]) |*st| {
        switch (st.*) {
            .sliding => |*sl| try contract_util.appendOptionalFields(a, &out, sl, .{ "k_bf16", "v_bf16", "k_q", "v_q", "k_s", "k_b", "v_s", "v_b" }),
            .dsa => |*d| {
                for ([_]?@import("../row_store.zig").Store{ d.kv_bf16, d.k_qstore, d.v_qstore }) |maybe| if (maybe) |rows| {
                    try contract_util.appendRowStore(a, &out, rows, m.s);
                };
                if (d.summary_init and d.summary.used > 0) {
                    const view = try d.summary.held(0, m.s);
                    defer api.free(view);
                    try contract_util.appendContiguous(a, &out, view, m.s);
                }
                if (d.pending_len > 0) {
                    for ([_]?api.Arr{ d.pending_k_buf, d.pending_z_buf }) |maybe| if (maybe) |x| {
                        const view = try step5_store.headRows(x, d.pending_len, m.s);
                        defer api.free(view);
                        try contract_util.appendContiguous(a, &out, view, m.s);
                    };
                }
            },
        }
    }
    return out;
}
