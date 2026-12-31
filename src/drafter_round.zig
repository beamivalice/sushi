//! The drafter rounds, shared by every arch whose drafter drafts a block (e.g. DeepSeek's DSpark): a
//! block drafted from the pending token, a verify chunk `[t1, drafts]` read through the trunk, the longest prefix of
//! drafts the trunk agrees with kept, and the model cut back to the kept rows. The arch supplies the model's side as
//! hooks (`Rounds(A)`):
//! - `Draft` (`ids` with the pending token first, `conf` a draft, `deinit`), `draft(xfm, ctx, t1)`,
//!   `verify(xfm, ctx, ids)` (the rows' logits), `finish(xfm, ctx, accepted)` (keep the first `accepted + 1` rows);
//! - `verdictStream(xfm, s)`, `sampledDraws(sampling, logits, rows, s)`, `vocab(xfm)`, `stageBlock(xfm)`,
//!   `copyArm(xfm)` (null: no copy rounds), `copy_narrow`, `max_verify_rows`, `diag_env`, `row_grammar`.
//! - optional: `draftMeasured(xfm, ctx, t1, limit, meter)`, a draft cut to the policy's `limit` drafts and marked on the
//!   round's meter; `drafterWindow(xfm)`, the drafter's sliding attention window (opt-in `?usize`, defaults to `null` —
//!   blind-zone PLD disabled).
const std = @import("std");
const drafter_rows = @import("drafter_rows.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const generate_mod = @import("generate.zig");
const spec_commit = @import("spec_commit.zig");
const spec_commit_core = @import("spec/commit.zig");
const spec_types = @import("spec_types.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const mlx = @import("tensor.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const lookup_spec = @import("lookup_spec.zig");
const mtp_plan = @import("mtp_plan.zig");
const random = @import("tensor/random.zig");
const sampler = @import("sampler.zig");
const sampler_draw = @import("sampler_draw.zig");
const Trunk = @import("trunk.zig").Trunk;
const Constraint = decode_constraints.Constraint;
const DrafterStepResult = Generator.DrafterStepResult;
const Generator = generate_mod.Generator;
const verifyArgmax = spec_types.verifyArgmax;
const arch_cooler = @import("arch/handle.zig");
const seen_penalty = @import("seen_penalty.zig");
const expectError = @import("test_expect.zig").expectError;
pub const RoundMeter = @import("round_meter.zig").RoundMeter;

/// What a copy round may verify: the widest verify whose rows are the serial step's, and the stage block.
pub const CopyArm = struct { exact_rows: usize, block: usize };

/// Wide verify row ceiling for BurstEdit on resident single-node GPU loads (matches NAX_ROWS_MAX).
pub const burst_wide_rows_max: usize = 64;

/// What a BurstEdit round may verify: wide verify cap, exact cap, stage block, and whether routed
/// experts are resident (bypassing SSD-streamed `copy_narrow` throttling).
pub const BurstArm = struct {
    max_rows: usize,
    exact_rows: usize,
    block: usize,
    resident: bool,
};

/// True when `sampling` must stay on a strictly width-exact verify width (`T=0` greedy, seeded,
/// or greedy-equivalent `top_k == 1` / `top_p <= 1e-4` / `min_p >= 1.0`).
pub fn burstStrictExact(sampling: sampler.SamplingParams) bool {
    return sampler.isGreedyTemperature(sampling.temperature) or
        sampling.seed != null or
        spec_commit_core.isGreedyEquivalent(sampling);
}

/// Standard arch-neutral BurstEdit arm policy:
/// - Unseeded genuinely stochastic requests on resident single-node GPU loads (`resident`) may verify
///   up to `min(wide_max_rows, burst_wide_rows_max)` (e.g. 64 rows on NAX);
/// - Deterministic (`T=0`, seeded, greedy-equivalent) requests ALWAYS stay strictly at `exact_rows`
///   when `width_exact` holds, and return `null` when `!width_exact` (e.g. Hy4.1-Flash);
/// - Streamed / TP / non-resident loads (`!resident`) stay capped at `exact_rows` with zero extra memory.
pub fn resolveBurstArm(
    sampling: sampler.SamplingParams,
    width_exact: bool,
    resident: bool,
    exact_rows: usize,
    wide_max_rows: usize,
    block: usize,
) ?BurstArm {
    const strict_exact = burstStrictExact(sampling);
    if (strict_exact and !width_exact) return null;
    const wide_cap = @min(wide_max_rows, burst_wide_rows_max);
    const max_rows = if (strict_exact or !resident) exact_rows else @max(exact_rows, wide_cap);
    if (max_rows <= 1) return null;
    return .{
        .max_rows = max_rows,
        .exact_rows = exact_rows,
        .block = block,
        .resident = resident,
    };
}

/// Default sliding attention window for block drafters that opt into blind-zone PLD via `drafterWindow`.
pub const default_drafter_window: usize = 4096;

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn Rounds(comptime A: type) type {
    return struct {
        /// The rows of `ids` a round of `wanted` publishes: no more than the tokens still allowed, nothing past an
        /// end-of-turn draft (where the reply's restore point stands), and nothing at or past the 3rd consecutive
        /// pad token `0` (matching serial `generate.tokenStops`).
        pub fn roundRows(self: *const Generator, ids: []const u32, wanted: usize) usize {
            const lim = @min(ids.len, @min(wanted, self.max_tokens -| self.completion_tokens));
            const through_eos = mtp_plan.rowsThroughAny(ids[0..lim], self.eos_token_ids);
            if (through_eos <= 1) return through_eos;
            const pad_cut = spec_commit_core.stopPrefixWithPad(ids[1..through_eos], @intCast(through_eos - 1), &.{}, self.consecutive_pad);
            return 1 + @as(usize, pad_cut.accepted);
        }

        /// Rows a drafter round may verify so it emits at most `room` tokens and the bound fires at the
        /// token serial decode fires at. A round always verifies its t1 row.
        pub fn drafterRowsForRoom(rows: usize, room: ?u32) usize {
            const r = room orelse return rows;
            return @max(1, @min(rows, r));
        }

        /// The width every drafter round verifies at where a row's bytes move with the width: the one most rounds chose
        /// on the shipped pack, the median of its adaptive widths (2 to 3 rows at ~70% per-draft acceptance), where the
        /// round-cost model also puts the best tokens per ms.
        const drafter_fixed_rows: u32 = 3;

        /// The fixed width a request's drafter rounds verify at, or null for the adaptive policy. Where a row's bytes
        /// move with the verify width, a request whose text repeats must not take its width from measured ms, or its
        /// text would follow the timings: a greedy one on a layout that is not width-exact (`layout_exact`, the arch's
        /// `widthExact`: the route keeps greedy rows exact on an STQ layout), and a seeded or greedy-equivalent
        /// (`top_k == 1`, `top_p <= 1e-4`, `min_p >= 1.0`) sampled one where its draws are not (`exact_rows`: on the
        /// engine and that layout). An unseeded genuinely stochastic request repeats nothing and keeps the policy.
        pub fn drafterFixedRows(sampling: sampler.SamplingParams, range: drafter_rows.Range, exact_rows: bool, layout_exact: bool) ?usize {
            const exact = if (sampler.isGreedyTemperature(sampling.temperature))
                layout_exact
            else if (sampling.seed != null or spec_commit_core.isGreedyEquivalent(sampling))
                exact_rows
            else
                true;
            if (exact) return null;
            return std.math.clamp(drafter_fixed_rows, range.min_rows, range.max_rows);
        }

        pub const max_drafts = drafter_rows.max_drafts;

        /// The widest verify the arch's `verify` accepts.
        pub const max_verify_rows: u8 = A.max_verify_rows;

        /// `SUSHI_DSV41_DSPARK_ROWS` (diagnostic): `sweep` cycles the verify width over `drafter_sweep_rows`, a number
        /// forces it (rows past the block repeat its last draft, so only their cost means anything), `log` keeps the
        /// policy; each round logs a `[drafter-round]` line.
        pub const DrafterDiag = drafter_rows.Diag;

        // Odd length: the forwards alternate between a fast and a slow state, and an even cycle would pair one with each width.
        const drafter_sweep_rows = [_]u8{ 1, 2, 3, 4, 5, 6, 8 };

        var drafter_diag_cache: ?DrafterDiag = null;

        pub fn parseDrafterDiag(v: []const u8) DrafterDiag {
            return drafter_rows.parseDiag(v, max_verify_rows);
        }

        pub fn drafterDiag() DrafterDiag {
            if (drafter_diag_cache) |d| return d;
            const d: DrafterDiag = if (std.c.getenv(A.diag_env)) |r| parseDrafterDiag(std.mem.span(r)) else .off;
            drafter_diag_cache = d;
            return d;
        }

        /// Drafts one stage block holds, from the loaded model (the arch's own default where its drafter is not loaded).
        pub fn stageBlock(xfm: *Trunk) u32 {
            return A.stageBlock(xfm);
        }

        /// Drafts of the widest pass that still queues its routed chains: a copy round past them pays a wait a layer.
        const copy_narrow: usize = A.copy_narrow;

        /// Planned narrow verify row cap while an outer execution is suspended (`null` outside suspension or when
        /// the arch declares no planned narrow verify cap).
        fn suspendedNarrowCap(xfm: *Trunk) ?usize {
            if (!mlx.engine.isSuspended()) return null;
            if (comptime @hasDecl(A, "narrowVerifyMax")) return A.narrowVerifyMax(xfm);
            return null;
        }

        const blind_agree_min_suffix: u32 = 4;
        const blind_agree_max_drafts: usize = 9;
        const blind_replace_min_suffix: u32 = 5;
        const blind_replace_max_drafts: usize = 8;
        const blind_uncertain_thresh: f32 = 0.65;
        const blind_bridge_min_suffix: u32 = 4;
        const blind_bridge_max_extra: usize = 6;
        const blind_bridge_max_rows: usize = 12;

        fn drafterWindow(xfm: *Trunk) ?usize {
            if (comptime @hasDecl(A, "drafterWindow")) return A.drafterWindow(xfm);
            return null;
        }

        const has_burst_arm: bool = @hasDecl(A, "burstArm") and (!@hasDecl(A, "has_burst_arm") or A.has_burst_arm);

        fn burstArmFor(xfm: *Trunk, sampling: sampler.SamplingParams) ?BurstArm {
            if (comptime has_burst_arm) return A.burstArm(xfm, sampling);
            return null;
        }

        fn copyVerifyCap(self: *const Generator, arm: CopyArm, buf_len: usize, think_room: ?u32) usize {
            const limit_rows: usize = if (burstArmFor(self.xfm, self.sampling)) |ba| ba.max_rows else @min(@as(usize, max_verify_rows), arm.exact_rows);
            var cap: usize = @min(
                buf_len,
                limit_rows,
                self.drafter_copy_rows orelse limit_rows,
                self.max_tokens -| self.completion_tokens,
            );
            if (suspendedNarrowCap(self.xfm)) |vmax| cap = @min(cap, vmax);
            if (think_room) |r| cap = @min(cap, @max(@as(usize, 1), r));
            return cap;
        }

        const BlindAssist = struct {
            rows: usize,
            /// Leading drafts still authored by the neural drafter (for calibration hygiene).
            neural_drafts: usize,
            assisted: bool = false,
            /// True when uncertain neural `d1` was replaced by PLD under `drafter_copy_backoff`.
            replaced: bool = false,
        };

        /// Blind-zone (`age > drafterWindow`) PLD assist after a neural `draftPass`: when the drafter
        /// cannot attend past its sliding window, a suffix match in the blind zone extends an agreeing
        /// `d1` chain or replaces an uncertain `d1` under `drafter_copy_backoff`.
        fn blindZoneAssist(
            self: *Generator,
            allocator: std.mem.Allocator,
            ids: []u32,
            conf: []const f32,
            stage_rows: usize,
            block_len: usize,
            think_room: ?u32,
            backoff_skipped: bool,
        ) !BlindAssist {
            const unchanged: BlindAssist = .{ .rows = stage_rows, .neural_drafts = block_len -| 1 };
            if (!self.drafter_copy or self.opts.lookup_disabled or self.spec_disabled_runtime or @import("mtp_depth_bounds.zig").shared().active.explicit()) return unchanged;
            if (block_len < 2 or conf.len == 0 or ids.len < 3) return unchanged;
            const arm = A.copyArm(self.xfm) orelse return unchanged;
            const window = drafterWindow(self.xfm) orelse return unchanged;
            if (self.mtp_lookup.idx == null and self.prompt_ids_owned.len + self.generated_ids.items.len <= window) return unchanged;
            const cap = copyVerifyCap(self, arm, ids.len, think_room);
            const max_drafts_cap: usize = @min(cap -| 1, blind_agree_max_drafts);
            if (max_drafts_cap < 2) return unchanged;
            const idx = try self.ensureLookupIndex(allocator);
            if (idx.toks.items.len <= window) return unchanged;
            const match = idx.matchBest(ids[0], @intCast(max_drafts_cap)) orelse return unchanged;
            if (match.age <= window or match.suffix < blind_agree_min_suffix or match.draft.len < 2) return unchanged;

            const d1_agrees = stage_rows >= 2 and match.draft[0] == ids[1];
            if (d1_agrees) {
                const n: usize = @min(match.draft.len, blind_agree_max_drafts, cap -| 1);
                if (n <= stage_rows - 1) return unchanged;
                const neural_limit = @min(stage_rows - 1, block_len - 1);
                var agreed: usize = 1;
                while (agreed < neural_limit and ids[1 + agreed] == match.draft[agreed]) : (agreed += 1) {}
                @memcpy(ids[1 .. 1 + n], match.draft[0..n]);
                idx.lock(match);
                return .{ .rows = 1 + n, .neural_drafts = agreed, .assisted = true };
            }

            if (!backoff_skipped and sigmoid(conf[0]) < blind_uncertain_thresh and match.suffix >= blind_replace_min_suffix) {
                const n: usize = @min(match.draft.len, blind_replace_max_drafts, cap -| 1);
                if (n >= 2 and self.drafter_copy_backoff.take()) {
                    @memcpy(ids[1 .. 1 + n], match.draft[0..n]);
                    idx.lock(match);
                    return .{ .rows = 1 + n, .neural_drafts = 0, .assisted = true, .replaced = true };
                }
            }
            return unchanged;
        }

        /// Does the arch draft with no head, from lookups alone (`Hooks.lookupOnly`)? Then a round is a lookup round
        /// (`lookupDrafts`) or a plain one, and no stage draft is ever asked of the arch.
        fn lookupMode(xfm: *Trunk) bool {
            if (comptime @hasDecl(A, "lookupOnly")) return A.lookupOnly(xfm);
            return false;
        }

        /// The head-less lookup arm (`lookup_spec`): the request's own context, and past outputs where it has no match, as
        /// the drafts of one round, as many as the cost model says pay for their rows. `rows <= widest exact verify`, so a
        /// draft row is the serial step's bytes. Returns the pick (`k = 0`: a plain round).
        fn lookupDrafts(self: *Generator, allocator: std.mem.Allocator, t1: u32, drafts: []u32, think_room: ?u32) !lookup_spec.Pick {
            const none: lookup_spec.Pick = .{};
            const arm = A.copyArm(self.xfm) orelse return none;
            const prm = lookup_spec.params();
            var rows: usize = @min(@as(usize, prm.width_cap), @min(@as(usize, max_verify_rows), arm.exact_rows));
            if (self.drafter_copy_rows) |r| rows = @min(rows, r);
            if (suspendedNarrowCap(self.xfm)) |vmax| rows = @min(rows, vmax);
            if (think_room) |r| rows = @min(rows, @max(@as(usize, 1), r));
            const rem_cap: usize = if (self.max_tokens > 0) @as(usize, self.max_tokens -| self.completion_tokens) -| 1 else drafts.len;
            const cap = @min(@min(drafts.len, rem_cap), @min(rows -| 1, @as(usize, prm.max_draft)));
            if (cap == 0 or self.prompt_ids_owned.len + self.generated_ids.items.len < mtp_lookup.NGRAM - 1) return none;
            const idx = try self.ensureLookupIndex(allocator);
            if (idx.matchBest(t1, @intCast(cap))) |match| {
                const second_agrees = idx.copyAvailable(t1, match, 0);
                const pick_local = lookup_spec.chooseLocal(match, second_agrees);
                if (pick_local.k > 0) {
                    @memcpy(drafts[0..pick_local.k], match.draft[0..pick_local.k]);
                    idx.lock(match);
                    return pick_local;
                }
            }
            // No request-local 4-gram draft pays: try cross-request 4-gram, then HSA-Spec v2 3-gram/2-gram consensus.
            const hist: lookup_spec.History = .{ .prompt = self.prompt_ids_owned, .generated = self.generated_ids.items, .t1 = t1 };
            var from_past: [max_drafts]u32 = undefined;
            if (lookup_spec.globalMatch(hist, from_past[0..cap])) |gm| {
                const c = lookup_spec.choose(.global, gm.suffix, from_past[0..gm.len]);
                if (c.k > 0) {
                    @memcpy(drafts[0..c.k], from_past[0..c.k]);
                    return .{ .k = c.k, .src = .global, .m0 = gm.suffix, .surv = c.surv };
                }
            }
            return lookup_spec.hsaFallbackDraft(hist, drafts, cap);
        }

        /// Test hook exposing `drafterBurstDrafts` for unit tests verifying BurstArm integration.
        pub const drafterBurstDraftsForTest = drafterBurstDrafts;

        /// BurstEdit arm: dual-order prompt/history/prediction cursor + AIMD burst sizing.
        /// Returns `{ .drafts, .cap }` when BurstEdit is active, or `null` when inactive (falling back to stock `drafterCopyDrafts`).
        fn drafterBurstDrafts(self: *Generator, allocator: std.mem.Allocator, t1: u32, drafts: []u32, think_room: ?u32) !?struct { drafts: usize, cap: usize } {
            if (comptime !has_burst_arm) return null;
            const ba = burstArmFor(self.xfm, self.sampling) orelse return null;
            const remaining = self.max_tokens -| self.completion_tokens;
            var rows: usize = self.drafter_copy_rows orelse ba.max_rows;
            rows = @min(rows, ba.max_rows);
            if (suspendedNarrowCap(self.xfm)) |vmax| rows = @min(rows, vmax);
            if (think_room) |r| rows = @min(rows, @max(@as(usize, 1), r));
            const cap = @min(drafts.len, remaining -| 1, rows -| 1);
            const copy_floor: usize = @min(ba.block, drafter_rows.default_block);
            if (cap == 0) return .{ .drafts = 0, .cap = 0 };
            const idx = try self.ensureLookupIndex(allocator);
            const bm = idx.matchBurst(t1, @intCast(cap), copy_floor) orelse return .{ .drafts = 0, .cap = cap };
            const n = self.drafter_burst.propose(bm, cap, copy_floor, ba.resident, copy_narrow);
            if (n == 0) return .{ .drafts = 0, .cap = cap };
            @memcpy(drafts[0..n], bm.match.draft[0..n]);
            idx.lockBurst(bm);
            return .{ .drafts = n, .cap = cap };
        }

        /// The copy arm: the context's continuation after `t1` into `drafts`, as many as a copy round verifies, or 0 for a stage
        /// round. Adaptive rounds only; a forced or seeded width keeps its rows.
        fn drafterCopyDrafts(self: *Generator, allocator: std.mem.Allocator, t1: u32, drafts: []u32) !usize {
            const arm = A.copyArm(self.xfm) orelse return 0;
            const remaining = self.max_tokens - self.completion_tokens;
            // A copy round is as wide as a verify whose rows are the serial step's; adaptive rounds stay inside the block.
            var rows = self.drafter_copy_rows orelse @min(max_verify_rows, arm.exact_rows);
            if (suspendedNarrowCap(self.xfm)) |vmax| rows = @min(rows, vmax);
            const cap = @min(drafts.len, remaining -| 1, rows -| 1);
            const copy_floor: usize = @min(arm.block, drafter_rows.default_block);
            if (cap <= copy_floor) return 0;
            const idx = try self.ensureLookupIndex(allocator);
            const match = idx.matchBest(t1, @intCast(cap)) orelse return 0;
            const available = idx.copyAvailable(t1, match, copy_floor);
            const width_cap = if (mtp_lookup.wideCopyOk(match)) cap else @min(cap, copy_narrow);
            const n = @min(available, self.drafter_copy_backoff.width(width_cap, copy_narrow));
            if (n == 0 or !self.drafter_copy_backoff.take()) return 0;
            @memcpy(drafts[0..n], match.draft[0..n]);
            idx.lock(match);
            return n;
        }

        /// A full stage block (or a wider block whose chosen `rows >= default_block + 1`) whose kept rows the context
        /// already holds whole is extended by the context's continuation, as many rows again at most, inside the widest
        /// serial-exact verify. Past the drafter's sliding window (`age > drafterWindow`), a shorter neural prefix
        /// (`rows >= 2`) also bridges into a blind-zone continuation (up to 6 extra rows, total <= `min(12, cap)`).
        /// Adaptive stage rounds of an arch with copy rounds only.
        fn extendStage(self: *Generator, allocator: std.mem.Allocator, ids: []u32, rows: usize, block_len: usize) !usize {
            return extendStageWithRoom(self, allocator, ids, rows, block_len, null);
        }

        fn extendStageWithRoom(self: *Generator, allocator: std.mem.Allocator, ids: []u32, rows: usize, block_len: usize, think_room: ?u32) !usize {
            if (!self.drafter_copy or self.opts.lookup_disabled or self.spec_disabled_runtime or @import("mtp_depth_bounds.zig").shared().active.explicit()) return rows;
            const arm = A.copyArm(self.xfm) orelse return rows;
            const window = drafterWindow(self.xfm);
            const full_block_ok = (rows == block_len or rows >= drafter_rows.default_block + 1) and rows > mtp_lookup.NGRAM;
            const blind_possible = if (window) |w|
                rows >= 2 and (self.mtp_lookup.idx != null or self.prompt_ids_owned.len + self.generated_ids.items.len > w)
            else
                false;
            if (!full_block_ok and !blind_possible) return rows;
            const cap = copyVerifyCap(self, arm, ids.len, think_room);
            const full_extra: usize = if (full_block_ok) @min(cap -| rows, rows - 1) else 0;
            const blind_cap: usize = @min(blind_bridge_max_rows, cap);
            const blind_extra_max: usize = if (blind_possible) @min(blind_cap -| rows, blind_bridge_max_extra) else 0;
            if (full_extra == 0 and blind_extra_max < 2) return rows;
            const idx = try self.ensureLookupIndex(allocator);
            const blind_extra: usize = if (window) |w| (if (blind_extra_max >= 2 and idx.toks.items.len > w) blind_extra_max else 0) else 0;
            const query_extra: usize = @max(full_extra, blind_extra);
            if (query_extra == 0) return rows;
            const match = idx.matchTail(ids[0..rows], @intCast(query_extra)) orelse return rows;
            if (full_extra > 0 and match.suffix >= rows - 1) {
                const n: usize = @min(match.draft.len, full_extra);
                if (n > 0) {
                    @memcpy(ids[rows..][0..n], match.draft[0..n]);
                    return rows + n;
                }
            }
            if (window) |w| if (blind_extra >= 2 and match.age > w and match.suffix >= blind_bridge_min_suffix) {
                const n: usize = @min(match.draft.len, blind_extra);
                if (n >= 2) {
                    @memcpy(ids[rows..][0..n], match.draft[0..n]);
                    return rows + n;
                }
            };
            return rows;
        }

        /// A block drafter drafts argmax tokens, a point mass the verify rows accept exactly at any temperature.
        /// Penalties shift the rows as in an MTP round, and a thinking bound fires between rounds (`thinkBoundTick`),
        /// after which the request decodes serially.
        pub const drafterEligible = drafter_rows.eligible;

        /// Whether non-exact layouts (`fixed_rows != null`) may still gate speculation off via the cost gate
        /// (running plain 1-row steps when fixed-width rounds lose to plain).
        const gate_non_exact: bool = if (@hasDecl(A, "gate_non_exact")) A.gate_non_exact else false;

        fn plainAfter(self: *const Generator, fixed_rows: ?usize, steps: u32) bool {
            if (self.spec_disabled_runtime and self.spec_disable_reason == .max_ctx) return true;
            const gated = fixed_rows == null or gate_non_exact;
            return switch (self.drafter_diag) {
                .off, .log => gated and self.drafter_policy.nextIsPlainAfter(steps),
                .rows => |n| n == 1,
                .sweep => false,
            };
        }

        fn observePipelinedPlainTiming(self: *Generator, verify_ns: u64) void {
            const epoch_moved = self.epoch_moved;
            self.epoch_moved = false;
            if (epoch_moved) return;
            if (self.drafter_diag == .off or self.drafter_diag == .log) {
                const ms: f32 = @floatCast(@as(f64, @floatFromInt(verify_ns)) / 1e6);
                self.drafter_copy_backoff.observeStage(1, ms);
                self.drafter_policy.observePipelinedPlain(ms);
            }
        }

        fn drafterPlainPipelineRun(
            self: *Generator,
            allocator: std.mem.Allocator,
            timer: *io_util.Stopwatch,
            ctx_before: usize,
            drain_only: bool,
            keep_after_next: bool,
        ) !?DrafterStepResult {
            const xfm = self.xfm;
            const tok: u32 = if (drain_only) switch (try self.drainPipelineForSpec(allocator)) {
                .stopped => {
                    self.dropPending();
                    return null;
                },
                .drained => |t| t,
                .already_clean => unreachable,
            } else blk: {
                const was_keep = A.setPlainKeepHidden(xfm, keep_after_next);
                defer _ = A.setPlainKeepHidden(xfm, was_keep);
                break :blk (try self.next(allocator)) orelse return null;
            };
            const verify_ns = timer.read();
            const tokens = try allocator.dupe(u32, &.{tok});
            errdefer allocator.free(tokens);
            self.drafter_pending = false;
            const st = &self.drafter_stats;
            st.rounds += 1;
            st.plain += 1;
            st.rows_hist[1] += 1;
            st.verify_ns += verify_ns;
            if (verifyRowsEnabled(self)) self.verify_rows_hist.record(1, verify_ns);
            observePipelinedPlainTiming(self, verify_ns);
            if (drafterDiag() != .off) log.info("  [drafter-round] ctx={d} rows=1 accepted=0 draft_ms=0.0 verify_ms={d:.1} gate={s} conf={{}}\n", .{
                ctx_before,
                @as(f64, @floatFromInt(verify_ns)) / 1e6,
                @tagName(self.drafter_policy.gate.mode),
            });
            if (self.completion_tokens >= self.max_tokens) {
                self.done = true;
                self.finish_reason = "length";
            }
            return .{ .tokens = tokens, .accepted_tokens = 0 };
        }

        fn drafterPlainPipelineTick(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
            const xfm = self.xfm;
            const s = xfm.outStream();
            var timer = io_util.Stopwatch.init(self.timer.io);
            if (!self.spec_disabled_runtime and spec_commit.maxCtxExceeded(self.opts.max_mtp_ctx, self.mtpKvLen())) {
                log.info("  drafter=off (ctx {d} > --max-mtp-ctx {d})\n", .{ self.mtpKvLen(), self.opts.max_mtp_ctx });
                self.spec_disabled_runtime = true;
                self.spec_disable_reason = .max_ctx;
            }
            const think_room: ?u32 = if (self.sampling.think_bound) |tb| room: {
                tb.observe(self.generated_ids.items);
                break :room tb.room();
            } else null;
            const layout_exact = if (comptime @hasDecl(A, "widthExact")) A.widthExact(xfm) else false;
            const fixed_rows = drafterFixedRows(self.sampling, self.drafter_policy.range, mlx.engine.isStream(s) and layout_exact, layout_exact);
            const gated = fixed_rows == null or gate_non_exact;
            const policy_plain = if (self.spec_disabled_runtime and self.spec_disable_reason == .max_ctx)
                true
            else switch (self.drafter_diag) {
                .off, .log => gated and self.drafter_policy.next() == .plain,
                .rows => |n| n == 1,
                .sweep => false,
            };
            const ctx_before = self.ctx.cache.step;
            const can_continue = policy_plain and !self.samplesSync() and self.sampling.call_force == null and
                self.drafter_round_ends_at == null and
                (think_room == null or think_room.? > 1) and
                self.step + 1 < self.max_tokens and
                plainAfter(self, fixed_rows, 1);
            const keep_after_next = !plainAfter(self, fixed_rows, 2) or self.step + 2 >= self.max_tokens or (think_room != null and think_room.? <= 2);
            return drafterPlainPipelineRun(self, allocator, &timer, ctx_before, !can_continue, keep_after_next);
        }

        fn verifyRowsEnabled(self: *Generator) bool {
            const stage_env: ?[:0]const u8 = if (comptime @hasDecl(A, "meter_env")) A.meter_env else null;
            return self.verify_rows_hist.stageEnvEnabled(stage_env);
        }

        pub fn meterConfig() RoundMeter.Config {
            return .{
                .stage_env = if (comptime @hasDecl(A, "meter_env")) A.meter_env else null,
                .stage_tag = if (comptime @hasDecl(A, "meter_tag")) A.meter_tag else RoundMeter.default_stage_tag,
            };
        }

        /// One drafter round (greedy): the stages draft a block from the pending token, a verify chunk `[t1, drafts]`
        /// reads it through the trunk, and the longest prefix of drafts the trunk's own argmax agrees with stays, with
        /// the trunk's token after it pending. The model cuts its state back to the kept rows.
        pub fn nextDrafterRound(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
            if (drafterDiag() == .off) return measuredRound(self, allocator, null);
            var meter = RoundMeter.initWith(self.timer.io, meterConfig());
            return measuredRound(self, allocator, &meter);
        }

        /// `nextDrafterRound` with each phase of the round marked on `meter`.
        pub fn measuredRound(self: *Generator, allocator: std.mem.Allocator, meter: ?*RoundMeter) !?DrafterStepResult {
            if (self.done) return null;
            if (!self.drafter_on) return error.SpecDecodeUnsupported;
            if (self.completion_tokens >= self.max_tokens) {
                self.dropPending();
                self.done = true;
                self.finish_reason = "length";
                return null;
            }
            const constraint = self.sampling.constraint;
            if (constraint) |c| {
                switch (try drafterConstrainedEntry(self, allocator, c)) {
                    .proceed => {},
                    .stop => return null,
                    .served => |r| return r,
                }
            } else if (comptime @hasDecl(A, "setPlainKeepHidden")) {
                if (self.pending != null) return try drafterPlainPipelineTick(self, allocator);
                if (try self.checkStop()) return null;
            } else if (try self.checkStop()) return null;
            const xfm = self.xfm;
            const s = xfm.outStream();
            const t1 = self.next_token_id;
            const diag = self.drafter_diag;
            var timer = io_util.Stopwatch.init(self.timer.io);

            const policy = &self.drafter_policy;
            // `--max-mtp-ctx` against prompt + generated, as `mtpRoundBegin` checks it; context only grows, so it is sticky.
            if (!self.spec_disabled_runtime and spec_commit.maxCtxExceeded(self.opts.max_mtp_ctx, self.mtpKvLen())) {
                log.info("  drafter=off (ctx {d} > --max-mtp-ctx {d})\n", .{ self.mtpKvLen(), self.opts.max_mtp_ctx });
                self.spec_disabled_runtime = true;
                self.spec_disable_reason = .max_ctx;
            }
            const think_room: ?u32 = if (self.sampling.think_bound) |tb| room: {
                tb.observe(self.generated_ids.items);
                break :room tb.room();
            } else null;
            const layout_exact = if (comptime @hasDecl(A, "widthExact")) A.widthExact(xfm) else false;
            const fixed_rows = drafterFixedRows(self.sampling, policy.range, mlx.engine.isStream(s) and layout_exact, layout_exact);
            const adaptive = (diag == .off or diag == .log) and fixed_rows == null;
            var ids_buf: [max_drafts + 1]u32 = undefined;
            const copy_backoff_owed_before = self.drafter_copy_backoff.owed;
            // A head-less arch drafts from lookups alone: a pick of the lookup model, or a plain round, never a stage block.
            const lookup_mode = lookupMode(xfm);
            var lookup_pick: lookup_spec.Pick = .{};
            if (lookup_mode) {
                self.lookup_spec_used = true;
                if (self.drafter_copy and !self.opts.lookup_disabled and adaptive and !self.spec_disabled_runtime and (think_room orelse 2) > 1)
                    lookup_pick = try lookupDrafts(self, allocator, t1, ids_buf[1..], think_room);
            }
            var burst_cap: usize = 0;
            var burst_round: bool = false;
            const copied: usize = if (lookup_mode)
                lookup_pick.k
            else if (self.drafter_copy and !self.opts.lookup_disabled and adaptive and !self.spec_disabled_runtime and (think_room orelse 2) > 1) blk_cp: {
                if (try drafterBurstDrafts(self, allocator, t1, ids_buf[1..], think_room)) |br| {
                    burst_cap = br.cap;
                    burst_round = br.drafts > 0;
                    break :blk_cp br.drafts;
                }
                break :blk_cp try drafterCopyDrafts(self, allocator, t1, ids_buf[1..]);
            } else 0;
            const copy_backoff_skipped = copied == 0 and self.drafter_copy_backoff.owed < copy_backoff_owed_before;
            const rem_budget: ?u32 = if (self.max_tokens > 0) self.max_tokens -| self.completion_tokens else null;
            const gated = fixed_rows == null or gate_non_exact;
            const policy_rows: ?usize = if (copied > 0) copied + 1 else if (lookup_mode or (self.spec_disabled_runtime and self.spec_disable_reason == .max_ctx)) 1 else switch (diag) {
                .off, .log => if (policy.range.max_rows <= 1 or (rem_budget != null and rem_budget.? <= 1))
                    1
                else if (gated and policy.next() == .plain)
                    1
                else
                    fixed_rows,
                .rows => |n| n,
                .sweep => @min(drafter_sweep_rows[self.drafter_stats.rounds % drafter_sweep_rows.len], max_verify_rows),
            };
            const wants_draft = copied == 0 and !lookup_mode and (policy_rows == null or policy_rows.? > 1) and (think_room == null or think_room.? > 1);
            const need_handover = wants_draft and if (comptime @hasDecl(A, "hasHandover")) !A.hasHandover(xfm, &self.ctx) else false;
            const forced: ?usize = if (need_handover or (think_room != null and think_room.? <= 1)) 1 else policy_rows;
            const has_stochastic_draft = comptime @hasDecl(A, "draftMeasuredSampled") and @hasField(A.Draft, "logits");
            const stochastic_on: bool = if (has_stochastic_draft)
                spec_commit.stochasticSpecEligible(self.sampling) and
                    (if (comptime @hasDecl(A, "stochasticDraftEnabled")) A.stochasticDraftEnabled() else true)
            else
                false;
            const stochastic_base_root: u64 = if (stochastic_on)
                (self.sampling.draw_root orelse try generate_mod.drawRoot(self.timer.io, self.sampling.seed))
            else
                0;
            const stochastic_round_root: u64 = stochastic_base_root ^ ((@as(u64, self.drafter_stats.rounds) +% 1) *% 0x94D0_49BB_1331_11EB);
            const stochastic_draw_base: u64 = self.sampling.draw;
            ids_buf[0] = t1;
            var conf_buf: [max_drafts]f32 = @splat(0);
            var block: ?A.Draft = null;
            defer if (block) |*b| b.deinit();
            var block_len: usize = 1 + copied;
            if (meter) |m| m.mark(.entry);
            if (copied == 0 and (forced == null or forced.? > 1)) {
                // An arch that drafts to a limit honors `--mtp-max-depth`, remaining token budget, forced fixed-row
                // widths (`forced - 1`), and the policy's shorter block after misses.
                block = if (comptime @hasDecl(A, "draftMeasured")) blk: {
                    const stage_block = A.stageBlock(xfm);
                    var lim = policy.draftCap(diag, forced, stage_block, rem_budget);
                    if (diag == .off or diag == .log) if (forced) |f| {
                        const f_drafts: u32 = @intCast(f -| 1);
                        if (f_drafts < stage_block) lim = if (lim) |l| @min(l, f_drafts) else f_drafts;
                    };
                    if (lim) |l| std.debug.assert(l > 0);
                    if (comptime has_stochastic_draft) {
                        if (stochastic_on) {
                            break :blk try A.draftMeasuredSampled(xfm, &self.ctx, t1, lim, self.sampling, stochastic_round_root, stochastic_draw_base, meter);
                        }
                    }
                    break :blk try A.draftMeasured(xfm, &self.ctx, t1, lim, meter);
                } else try A.draft(xfm, &self.ctx, t1);
                block_len = block.?.ids.len;
                @memcpy(ids_buf[0..block_len], block.?.ids);
                @memcpy(conf_buf[0 .. block_len - 1], block.?.conf);
                if (meter) |m| m.mark(.draft_read);
            }
            const draft_ns = timer.read();
            timer.reset();
            if (forced) |f| if (f > block_len) for (block_len..f) |i| {
                ids_buf[i] = ids_buf[block_len - 1];
            };
            // The budget pre-commit invariant: t1 and the kept drafts together fit the tokens still allowed,
            // and adaptive selection never exceeds the initialized entries in `ids_buf[0..block_len]`.
            const surv_cutoff: f32 = if (comptime @hasDecl(A, "survCutoff")) A.survCutoff() else 0.0;
            const stage_rows: usize = if (forced) |f| f else @min(policy.rowsWithCutoff(conf_buf[0 .. block_len - 1], surv_cutoff), block_len);
            var wanted: usize = stage_rows;
            var stage_conf_len: usize = block_len - 1;
            var blind_replaced: bool = false;
            // Under stochastic rejection sampling, `ids_buf[1..block_len]` must stay paired 1:1 with `block.logits_gpu`.
            if (forced == null and !stochastic_on) {
                const assist = try blindZoneAssist(self, allocator, &ids_buf, conf_buf[0 .. block_len - 1], stage_rows, block_len, think_room, copy_backoff_skipped);
                if (assist.assisted) {
                    wanted = assist.rows;
                    stage_conf_len = assist.neural_drafts;
                    blind_replaced = assist.replaced;
                } else {
                    wanted = try extendStageWithRoom(self, allocator, &ids_buf, stage_rows, block_len, think_room);
                    if (wanted > stage_rows) stage_conf_len = @min(block_len - 1, stage_rows - 1);
                }
            }
            const turn = ids_buf[0..roundRows(self, &ids_buf, wanted)];
            var rows: usize = drafterRowsForRoom(mtp_plan.rowsThroughId(turn, self.drafter_round_ends_at), think_room);
            if (suspendedNarrowCap(xfm)) |vmax| rows = @min(rows, @max(@as(usize, 1), vmax));
            const vocab: usize = A.vocab(xfm);
            var rows_masked = false;
            if (constraint) |c| {
                var mask_timer = io_util.Stopwatch.init(self.timer.io);
                try self.drafter_masks.resize(allocator, rows * vocab);
                const planned = try A.row_grammar.plan(rowView(self, c), t1, ids_buf[1..rows], self.drafter_masks.items, vocab);
                rows = planned.rows;
                rows_masked = planned.masked;
                self.drafter_stats.mask_ns += mask_timer.read();
            }
            if (meter) |m| m.mark(.plan);
            const ctx_before = self.ctx.cache.step;
            const next_plain = !need_handover and rows == 1 and block == null and copied == 0 and plainAfter(self, fixed_rows, 1);
            if (comptime @hasDecl(A, "setPlainKeepHidden")) {
                if (next_plain and constraint == null and !self.samplesSync() and self.sampling.call_force == null and
                    self.drafter_round_ends_at == null and (think_room == null or think_room.? > 1) and
                    self.step + 1 < self.max_tokens)
                {
                    const keep_after_next = !plainAfter(self, fixed_rows, 2) or self.step + 2 >= self.max_tokens or (think_room != null and think_room.? <= 2);
                    return drafterPlainPipelineRun(self, allocator, &timer, ctx_before, false, keep_after_next);
                }
            }
            const prev_argmax = self.ctx.argmax_only;
            self.ctx.argmax_only = prev_argmax and !rows_masked and !self.ctx.want_logprobs and
                self.top_logprobs == null and sampler.argmaxOnlyRequest(self.sampling) and
                sampler.isGreedyTemperature(self.sampling.temperature) and
                (self.sampling.suppress_mask == null or self.ctx.allow_suppress) and
                generate_mod.sameMaskHandle(self.sampling.suppress_mask, self.xfm.suppress_mask);
            defer self.ctx.argmax_only = prev_argmax;
            const lookup_verify_active = lookup_mode and rows > 1 and !rows_masked;
            if (comptime @hasDecl(A, "beginLookupVerify")) {
                if (lookup_verify_active) A.beginLookupVerify(xfm, rows, lookup_pick.surv[0..rows]);
            }
            var exact_rows: usize = rows;
            var verify_mask_active = false;
            if (comptime @hasDecl(A, "verifyMaskTau") and @hasDecl(A, "beginVerifyMask") and @hasDecl(A, "endVerifyMask")) {
                if (!lookup_mode and rows > 1 and rows <= max_verify_rows and !rows_masked and block != null and stage_conf_len > 0) {
                    const mask_tau = A.verifyMaskTau();
                    if (mask_tau > 0.0) {
                        var cal_p: [max_drafts]f32 = undefined;
                        const n_p = policy.calibratedProbs(conf_buf[0..@min(stage_conf_len, rows - 1)], &cal_p);
                        const kept = drafter_rows.survivalDraftCount(cal_p[0..n_p], mask_tau);
                        if (kept < n_p) {
                            const mask_exact: usize = @max(@as(usize, 1), @min(rows, 1 + kept));
                            if (mask_exact < rows) {
                                exact_rows = mask_exact;
                                verify_mask_active = true;
                                A.beginVerifyMask(xfm, mask_exact);
                            }
                        }
                    }
                }
            }
            const logits = blk_lg: {
                const row_bias = arch_cooler.cacheBiasCtrl(xfm);
                if (row_bias) |b| {
                    // A cut draft's confidence speaks for the last row, unless a grammar decides that one. A copied draft has
                    // the rate at which the request's last copies held.
                    const n_conf = if (block == null) 0 else @min(stage_conf_len, if (rows_masked) rows - 1 else rows);
                    var p: [max_drafts]f32 = @splat(policy.copy_accept.probability(false));
                    _ = policy.calibratedProbs(conf_buf[0..n_conf], &p);
                    b.armRows(rows, p[0..@max(n_conf, rows - 1)]);
                }
                defer if (row_bias) |b| b.disarmRows();
                defer if (comptime @hasDecl(A, "endVerifyMask")) {
                    if (verify_mask_active) A.endVerifyMask(xfm);
                };
                errdefer if (comptime @hasDecl(A, "endLookupVerify")) {
                    if (lookup_verify_active) _ = A.endLookupVerify(xfm, rows);
                };
                const out_lg = if (comptime @hasDecl(A, "verifyPlain"))
                    if (next_plain) try A.verifyPlain(xfm, &self.ctx, ids_buf[0]) else try A.verify(xfm, &self.ctx, ids_buf[0..rows])
                else
                    try A.verify(xfm, &self.ctx, ids_buf[0..rows]);
                if (comptime @hasDecl(A, "endLookupVerify")) {
                    if (lookup_verify_active) exact_rows = A.endLookupVerify(xfm, rows);
                }
                break :blk_lg out_lg;
            };
            defer _ = mlx.mlx_array_free(logits);
            if (meter) |m| m.mark(.verify);
            // An arch whose open verify holds state until `finish` gives it up if the round fails before then.
            var finished = false;
            errdefer if (!finished) if (comptime @hasDecl(A, "abort")) A.abort(xfm, &self.ctx);
            const verdict = if (comptime has_stochastic_draft) blk_v: {
                const draft_gpu: mlx.mlx_array = if (comptime @hasField(A.Draft, "logits_gpu"))
                    (if (block) |b| b.logits_gpu else mlx.mlx_array_new())
                else
                    mlx.mlx_array_new();
                const has_draft_q = block != null and (draft_gpu.ctx != null or block.?.logits.len > 0);
                if (stochastic_on and !rows_masked and has_draft_q and mlx.mlx_array_dtype(logits) == .float32) {
                    break :blk_v try sampleRejectionVerdict(self, allocator, logits, ids_buf[0..exact_rows], block.?.logits, draft_gpu, vocab, stochastic_round_root, stochastic_draw_base);
                }
                break :blk_v try sampleVerdictBounded(self, logits, ids_buf[0..rows], exact_rows, if (rows_masked) self.drafter_masks.items[0 .. rows * vocab] else null);
            } else try sampleVerdictBounded(self, logits, ids_buf[0..rows], exact_rows, if (rows_masked) self.drafter_masks.items[0 .. rows * vocab] else null);
            const accepted = verdict.accepted;
            const pending = verdict.pending;
            if (meter) |m| m.mark(.verdict);
            try A.finish(xfm, &self.ctx, accepted);
            finished = true;
            const verify_ns = timer.read();
            if (meter) |m| m.mark(.finish);

            const n_commit: usize = 1 + accepted;
            const tokens = try allocator.dupe(u32, ids_buf[0..n_commit]);
            errdefer allocator.free(tokens);
            if (constraint) |c| for (tokens, self.generated_ids.items.len..) |t, index| try drafterObserve(self, c, index, t);
            try self.generated_ids.appendSlice(allocator, tokens);
            if (self.end_point_armed) self.trunk_stands_at = self.ctx.cache.step;
            self.consecutive_pad = spec_commit_core.advanceConsecutivePad(self.consecutive_pad, tokens[1..]);
            self.advanceStep(@intCast(n_commit));
            self.next_token_id = pending;
            self.drafter_pending = constraint != null;
            const st = &self.drafter_stats;
            st.rounds += 1;
            st.plain += @intFromBool(rows == 1);
            st.rows_hist[rows] += 1;
            st.drafted += rows - 1;
            st.accepted += accepted;
            const copy_round = rows > 1 and (copied > 0 or blind_replaced);
            st.copy_rounds += @intFromBool(copy_round);
            st.copy_drafted += if (copy_round) rows - 1 else 0;
            st.copy_accepted += if (copy_round) accepted else 0;
            st.draft_ns += draft_ns;
            st.verify_ns += verify_ns;
            if (verifyRowsEnabled(self)) self.verify_rows_hist.record(rows, verify_ns);
            const epoch_moved = self.epoch_moved;
            self.epoch_moved = false;
            if (diag == .off or diag == .log) {
                const ms = struct {
                    fn of(ns: u64) f32 {
                        return @floatCast(@as(f64, @floatFromInt(ns)) / 1e6);
                    }
                }.of;
                const draft_ms: f32 = if (comptime @import("build_options").test_seams)
                    if (self.drafter_timing) |c| (if (block != null) c.draft_ms else 0) else ms(draft_ns)
                else
                    ms(draft_ns);
                const verify_ms: f32 = if (comptime @import("build_options").test_seams)
                    if (self.drafter_timing) |c| c.verifyMs(@intCast(rows)) else ms(verify_ns)
                else
                    ms(verify_ns);
                if (lookup_mode and self.spec_cost_solo and !epoch_moved) lookup_spec.observeRoundEx(lookup_pick, rows, exact_rows, accepted, draft_ms + verify_ms);
                if (epoch_moved) {
                    if (!copy_round and block != null) {
                        policy.observeGroupedRound(conf_buf[0..stage_conf_len], @intCast(exact_rows), accepted);
                    }
                } else if (copy_round) {
                    policy.copy_accept.observe(rows - 1, accepted);
                    // The stage policy learns from stage blocks only: a wide copy verify would move its fitted row price.
                    if (burst_round) {
                        self.drafter_burst.observe(rows - 1, accepted, @max(burst_cap, rows - 1));
                    } else {
                        self.drafter_copy_backoff.observeCopy(rows - 1, accepted, draft_ms + verify_ms, copy_narrow);
                    }
                } else {
                    const pld_extended = rows > 1 + stage_conf_len;
                    if (!pld_extended) self.drafter_copy_backoff.observeStage(n_commit, draft_ms + verify_ms);
                    if (block == null) policy.observePlain(verify_ms) else policy.observeRoundBounded(conf_buf[0..stage_conf_len], @intCast(rows), @intCast(exact_rows), accepted, draft_ms, verify_ms);
                }
            }
            if (meter) |m| {
                m.mark(.publish);
                if (drafterDiag() != .off) m.report(ctx_before, rows, accepted, if (copy_round) "copy" else if (block != null) "stage" else "plain");
            }
            if (drafterDiag() != .off) log.info("  [drafter-round] ctx={d} rows={d} accepted={d} draft_ms={d:.1} verify_ms={d:.1} gate={s} conf={any}\n", .{
                ctx_before,
                rows,
                accepted,
                @as(f64, @floatFromInt(draft_ns)) / 1e6,
                @as(f64, @floatFromInt(verify_ns)) / 1e6,
                @tagName(policy.gate.mode),
                conf_buf[0..stage_conf_len],
            });
            if (self.completion_tokens >= self.max_tokens) {
                self.done = true;
                self.finish_reason = "length";
            }
            return .{ .tokens = tokens, .accepted_tokens = accepted };
        }

        pub fn settleDrafted(self: *Generator, allocator: std.mem.Allocator, ids: []const u32, logits: mlx.mlx_array, conf: []const f32, draft_ns: u64, verify_ns: u64) !DrafterStepResult {
            const verdict = try sampleVerdict(self, logits, ids, null);
            try A.finish(self.xfm, &self.ctx, verdict.accepted);
            return commitVerdict(self, allocator, ids, conf, verdict, draft_ns, verify_ns);
        }

        /// Options for committing a grouped speculative verdict (`commitGroupedVerdict`).
        pub const GroupCommitOpts = struct {
            /// True when all verified drafts came from `mtp_lookup` context copy (no stage drafter forward).
            is_copy: bool = false,
            /// Total concurrent slots in the grouped tick (`>= 1`), used to amortize batch wall ms for `CopyBackoff`.
            group_slots: usize = 1,
        };

        /// Commits an already-evaluated `verdict` (after `A.finish` or a joined finish cut back the KV state) into `self`'s
        /// generator state, stats and adaptive policy, returning the tokens to publish.
        pub fn commitVerdict(self: *Generator, allocator: std.mem.Allocator, ids: []const u32, conf: []const f32, verdict: Verdict, draft_ns: u64, verify_ns: u64) !DrafterStepResult {
            return commitGroupedVerdict(self, allocator, ids, conf, verdict, draft_ns, verify_ns, .{});
        }

        /// Commits a grouped speculative verdict, keeping copy-round telemetry (`copy_rounds`, `copy_drafted`,
        /// `copy_accepted`) and `CopyBackoff` cleanly separated from stage-drafter confidence calibration.
        pub fn commitGroupedVerdict(
            self: *Generator,
            allocator: std.mem.Allocator,
            ids: []const u32,
            conf: []const f32,
            verdict: Verdict,
            draft_ns: u64,
            verify_ns: u64,
            opts: GroupCommitOpts,
        ) !DrafterStepResult {
            const diag = self.drafter_diag;
            const rows = ids.len;
            const t1 = ids[0];
            const accepted = verdict.accepted;
            const n_commit: usize = 1 + accepted;
            const tokens = try allocator.dupe(u32, ids[0..n_commit]);
            errdefer allocator.free(tokens);
            try self.generated_ids.appendSlice(allocator, tokens);
            if (self.end_point_armed) self.trunk_stands_at = self.ctx.cache.step;
            self.consecutive_pad = spec_commit_core.advanceConsecutivePad(self.consecutive_pad, tokens[1..]);
            self.advanceStep(@intCast(n_commit));
            self.next_token_id = verdict.pending;
            self.drafter_pending = false;
            const st = &self.drafter_stats;
            st.rounds += 1;
            st.plain += @intFromBool(rows == 1);
            st.rows_hist[rows] += 1;
            st.drafted += rows - 1;
            st.accepted += accepted;
            if (opts.is_copy) {
                st.copy_rounds += 1;
                st.copy_drafted += rows - 1;
                st.copy_accepted += accepted;
            }
            st.draft_ns += draft_ns;
            st.verify_ns += verify_ns;
            if (verifyRowsEnabled(self)) self.verify_rows_hist.record(rows, verify_ns);
            const epoch_moved = self.epoch_moved;
            self.epoch_moved = false;
            if (diag == .off or diag == .log) {
                const ms = struct {
                    fn of(ns: u64) f32 {
                        return @floatCast(@as(f64, @floatFromInt(ns)) / 1e6);
                    }
                }.of;
                const slot_share: f32 = @floatFromInt(@max(opts.group_slots, 1));
                const slot_ms: f32 = (ms(draft_ns) + ms(verify_ns)) / slot_share;
                if (opts.is_copy) {
                    if (!epoch_moved and rows > 1) {
                        if (burstArmFor(self.xfm, self.sampling)) |ba| {
                            self.drafter_burst.observe(rows - 1, accepted, ba.max_rows -| 1);
                        } else {
                            self.drafter_copy_backoff.observeCopy(rows - 1, accepted, slot_ms, copy_narrow);
                        }
                    }
                } else {
                    const copy_extended = conf.len > 0 and rows > 1 + conf.len;
                    if (!epoch_moved and !copy_extended) {
                        self.drafter_copy_backoff.observeStage(n_commit, slot_ms);
                    }
                    self.drafter_policy.observeGroupedRound(conf, @intCast(rows), accepted);
                }
            }
            if (diag != .off) log.info("  [drafter-round] grouped{s} rows={d} accepted={d} draft_ms={d:.1} verify_ms={d:.1} t1={d} conf={any}\n", .{
                if (opts.is_copy) " copy" else "",
                rows,
                accepted,
                @as(f64, @floatFromInt(draft_ns)) / 1e6,
                @as(f64, @floatFromInt(verify_ns)) / 1e6,
                t1,
                conf,
            });
            if (self.completion_tokens >= self.max_tokens) {
                self.done = true;
                self.finish_reason = "length";
            }
            return .{ .tokens = tokens, .accepted_tokens = accepted };
        }

        pub const ConstrainedEntry = union(enum) { proceed, stop, served: DrafterStepResult };
        pub const Pending = Generator.DrafterPending;

        pub fn rowView(self: *const Generator, c: *Constraint) A.row_grammar.View {
            return .{ .grammar = c.grammar, .token_bytes = c.token_bytes, .proto = c.proto, .pstate = &c.pstate, .eos_ids = self.eos_token_ids };
        }

        pub fn drafterNoteSerial(self: *Generator, why: []const u8) void {
            if (self.drafter_serial_logged) return;
            self.drafter_serial_logged = true;
            log.info("  [spec] drafter: this request decodes serially while {s}\n", .{why});
        }

        /// The start of a constrained round: serial ticks where the constraint cannot be verified in rows, else the
        /// pending token (sampled here from the serial state's logits on the first round) judged as serial decode would.
        pub fn drafterConstrainedEntry(self: *Generator, allocator: std.mem.Allocator, c: *Constraint) !ConstrainedEntry {
            if (self.checkBudgetStop()) return .stop;
            const phase = c.pstate.phase;
            const vocab: usize = A.vocab(self.xfm);
            const why: ?[]const u8 = if (c.pstate.recovering)
                "a forced boundary drains"
            else if (phase != .reasoning and phase != .json_body)
                "the reasoning protocol is at a channel header"
            else if (c.token_bytes_len > vocab)
                "the token table is wider than the vocabulary"
            else
                null;
            if (why) |w| {
                drafterNoteSerial(self, w);
                self.drafter_stats.serial += 1;
                const token = (try self.next(allocator)) orelse return .stop;
                return .{ .served = .{ .tokens = try allocator.dupe(u32, &.{token}), .accepted_tokens = 0 } };
            }
            if (self.pending != null) try drafterSamplePending(self, c);
            return switch (try drafterJudgePending(self, allocator, c)) {
                .commit => .proceed,
                .stop => .stop,
                .forced => |t| .{ .served = .{ .tokens = try allocator.dupe(u32, &.{t}), .accepted_tokens = 0 } },
            };
        }

        /// The serial state's pending logits become a pending token, sampled under the mask of the committed state.
        pub fn drafterSamplePending(self: *Generator, c: *Constraint) !void {
            const logits = try self.takeLogits();
            defer _ = mlx.mlx_array_free(logits);
            const kind = try A.row_grammar.maskFor(rowView(self, c), c.mask_buf);
            const lazy = try self.sampleMasked(logits, if (kind == .masked) c.mask_buf else null);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            var val: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
            self.next_token_id = @intCast(val);
            self.drafter_pending = true;
        }

        pub fn drafterJudgePending(self: *Generator, allocator: std.mem.Allocator, c: *Constraint) !Pending {
            return self.drafterJudgePending(allocator, c);
        }

        pub fn drafterObserve(self: *Generator, c: *Constraint, index: usize, token: u32) !void {
            return self.drafterObserve(c, index, token);
        }

        pub fn drafterEmitPending(self: *Generator, allocator: std.mem.Allocator) !?u32 {
            return self.drafterEmitPending(allocator);
        }

        pub const Verdict = struct { accepted: u32, pending: u32 };

        pub const Streams = struct { ops: mlx.mlx_stream, greedy: mlx.mlx_stream, draws: mlx.mlx_stream };

        /// What a verify block's verdict reads: its rows' logits `[1, rows, vocab]` and ids (`[t1, drafts...]`), the
        /// request's sampling, the penalties as the generator decided them for the rows, and each row's grammar mask
        /// (`rows * vocab` bools), when given.
        pub const VerdictIn = struct {
            logits: mlx.mlx_array,
            ids: []const u32,
            exact_rows: usize = 0,
            sampling: sampler.SamplingParams,
            /// The committed ids the penalties count, when they apply.
            committed: ?[]const u32 = null,
            /// The request's running counts of `committed` (`seen_penalty.Counter`); a tally made anew when null.
            counter: ?*seen_penalty.Counter = null,
            masks: ?[]const bool = null,
            /// Where the shifts run, the argmax's stream and the draws' (`A.verdictStream` of the trunk's output stream
            /// and of its own).
            streams: Streams,

            pub fn mix(in: VerdictIn) sampler.Mix {
                var m: sampler.Mix = .{ .entry = .verdict, .rows = @intCast(in.ids.len), .suppress = in.sampling.suppress_mask != null, .greedy = sampler.isGreedyTemperature(in.sampling.temperature), .grammar = in.masks != null };
                if (in.committed != null) m.penalties(sampler.penaltiesOf(in.sampling));
                return m;
            }
        };

        /// The verdict on `ids` read from `logits`: on a load that plans its samples, one execution of the root its mix
        /// names (D24). A sampled verdict advances the request's draws past the rows it drew.
        pub fn sampleVerdict(self: *Generator, logits: mlx.mlx_array, ids: []const u32, masks: ?[]const bool) !Verdict {
            return sampleVerdictBounded(self, logits, ids, ids.len, masks);
        }

        pub fn sampleVerdictBounded(self: *Generator, logits: mlx.mlx_array, ids: []const u32, exact_rows: usize, masks: ?[]const bool) !Verdict {
            const xfm = self.xfm;
            const streams: Streams = .{ .ops = xfm.outStream(), .greedy = A.verdictStream(xfm, xfm.outStream()), .draws = A.verdictStream(xfm, xfm.s) };
            const in: VerdictIn = .{ .logits = logits, .ids = ids, .exact_rows = @min(ids.len, @max(@as(usize, 1), exact_rows)), .sampling = self.sampling, .committed = if (sampler.penaltyActive(self.sampling)) self.generated_ids.items else null, .counter = &self.seen_counter, .masks = masks, .streams = streams };
            if (mlx.mlx_array_dtype(logits) == .uint32 and mlx.mlx_array_ndim(logits) == 1) {
                return verdictOf(in);
            }
            const run = try arch_cooler.beginSample(self.xfm, in.mix());
            const v = verdictOf(in) catch |e| {
                run.fail();
                return e;
            };
            try run.end();
            if (!sampler.isGreedyTemperature(self.sampling.temperature)) self.sampling.draw +%= v.accepted + 1;
            return v;
        }

        /// Exact Leviathan et al. (2023) stochastic rejection sampling: runs the one-kernel GPU path
        /// (`sampler_draw.rejectionVerdict`) when draft logits remain on GPU (reading only `[rows, 2]` u32 back
        /// to host), falling back to the CPU reference (`spec_commit.rejectionSampleVerdict`) otherwise.
        pub fn sampleRejectionVerdict(
            self: *Generator,
            allocator: std.mem.Allocator,
            logits: mlx.mlx_array,
            ids: []const u32,
            draft_logits: []const f32,
            draft_logits_gpu: mlx.mlx_array,
            vocab: usize,
            draw_root: u64,
            base_draw: u64,
        ) !Verdict {
            const rows = ids.len;
            const draws_stream = A.verdictStream(self.xfm, self.xfm.s);
            const v_dtype = mlx.mlx_array_dtype(logits);
            if (draft_logits_gpu.ctx != null and
                mlx.streamIsGpu(draws_stream) and
                sampler_draw.fits(rows, v_dtype) and
                mlx.mlx_array_dtype(draft_logits_gpu) == v_dtype)
            {
                const mix: sampler.Mix = .{
                    .entry = .verdict,
                    .rows = @intCast(rows),
                    .suppress = self.sampling.suppress_mask != null,
                    .greedy = false,
                    .grammar = false,
                };
                const run = try arch_cooler.beginSample(self.xfm, mix);
                const v = sampleRejectionGpu(self, logits, ids, draft_logits_gpu, draw_root, base_draw, draws_stream) catch |e| {
                    run.fail();
                    return e;
                };
                try run.end();
                self.sampling.draw +%= v.accepted + 1;
                return v;
            }
            const host = mlx.engine.enter(self.xfm.outStream());
            defer host.end();
            try mlx.check(mlx.mlx_array_eval(logits));
            const verify_host = try mlx.hostResult(f32, logits, null);
            if (verify_host.len < rows * vocab) return error.SpecDecodeUnsupported;
            const suppress_host: ?[]const bool = if (self.sampling.suppress_mask) |sm| blk: {
                const p = mlx.mlx_array_data_bool(sm) orelse blk2: {
                    try mlx.check(mlx.mlx_array_eval(sm));
                    break :blk2 mlx.mlx_array_data_bool(sm);
                };
                break :blk if (p) |ptr| ptr[0..@min(mlx.mlx_array_size(sm), vocab)] else null;
            } else null;
            const rv = try spec_commit.rejectionSampleVerdict(
                allocator,
                verify_host[0 .. rows * vocab],
                draft_logits,
                ids[1..rows],
                vocab,
                self.sampling,
                suppress_host,
                draw_root,
                base_draw,
            );
            self.sampling.draw +%= rv.accepted + 1;
            return .{ .accepted = rv.accepted, .pending = rv.pending };
        }

        fn sampleRejectionGpu(
            self: *const Generator,
            logits: mlx.mlx_array,
            ids: []const u32,
            draft_logits_gpu: mlx.mlx_array,
            draw_root: u64,
            base_draw: u64,
            s: mlx.mlx_stream,
        ) !Verdict {
            const rows = ids.len;
            if (rows == 0 or rows > sampler_draw.max_rows) return error.SpecDecodeUnsupported;
            const host = mlx.engine.enter(s);
            defer host.end();
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            const src_logits = blk_slice: {
                const sh = mlx.getShape(logits);
                if (sh.len == 3 and sh[0] == 1 and sh[1] > @as(c_int, @intCast(rows))) {
                    const start = [_]c_int{ 0, 0, 0 };
                    const stop = [_]c_int{ 1, @intCast(rows), sh[2] };
                    const strides = [_]c_int{ 1, 1, 1 };
                    try mlx.check(mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s));
                    break :blk_slice sliced;
                }
                break :blk_slice logits;
            };
            var masked = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(masked);
            const cur = if (self.sampling.suppress_mask) |sm| blk: {
                try sampler.applySuppressMask(&masked, src_logits, sm, s);
                break :blk masked;
            } else src_logits;
            const rows2d = try spec_types.verifyRows2d(cur, @intCast(rows - 1), s);
            defer _ = mlx.mlx_array_free(rows2d);
            var draft_ids: [sampler_draw.max_rows]u32 = @splat(0);
            for (0..rows - 1) |r| draft_ids[r] = ids[r + 1];
            var keys: [sampler_draw.max_rows][6]u32 = undefined;
            for (0..rows) |r| {
                const ak = random.drawKey(draw_root ^ spec_commit.ACCEPT_DRAW_SALT, base_draw +% r);
                const rk = random.drawKey(draw_root ^ spec_commit.RESIDUAL_DRAW_SALT, base_draw +% r);
                const bk = random.drawKey(draw_root ^ spec_commit.BONUS_DRAW_SALT, base_draw +% r);
                keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
            }
            const d_shape = mlx.getShape(draft_logits_gpu);
            const d_rows: usize = if (d_shape.len == 2 and d_shape[0] > 0) @intCast(d_shape[0]) else 0;
            const draft_q_rows: u32 = @intCast(@min(rows - 1, d_rows));
            const out_arr = try sampler_draw.rejectionVerdict(
                rows2d,
                draft_logits_gpu,
                draft_ids[0..rows],
                draft_q_rows,
                self.sampling.temperature,
                self.sampling.top_p,
                self.sampling.top_k,
                self.sampling.min_p,
                keys[0..rows],
                s,
            );
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            if (res.len < rows * 2) return error.SpecDecodeUnsupported;
            for (0..rows - 1) |r| {
                if (res[r * 2] == 0) {
                    return .{ .accepted = @intCast(r), .pending = res[r * 2 + 1] };
                }
            }
            return .{ .accepted = @intCast(rows - 1), .pending = res[(rows - 1) * 2 + 1] };
        }

        /// Unevaluated GPU verdict built by `verdictBegin`, so a grouped tick can evaluate every slot's verdict in one
        /// `mlx_eval` call before reading them with `verdictRead`.
        pub const LazyVerdict = struct {
            rows: usize = 0,
            vocab: u32 = 0,
            greedy: bool = true,
            held: [3]mlx.mlx_array = @splat(mlx.mlx_array_new()),
            n_held: usize = 0,
            /// Borrowed from `in.logits` when the verify head already produced `[L]` uint32 picks (not freed in `deinit`).
            pre_picked: mlx.mlx_array = mlx.mlx_array_new(),
            verified: ?@import("spec_types.zig").CommittedArgmax = null,
            draws: mlx.mlx_array = mlx.mlx_array_new(),

            pub fn lazy(self: *const LazyVerdict) mlx.mlx_array {
                if (self.pre_picked.ctx != null) return self.pre_picked;
                return if (self.greedy) self.verified.?.lazy() else self.draws;
            }

            pub fn deinit(self: *LazyVerdict) void {
                if (self.verified) |*v| v.deinit();
                if (self.draws.ctx != null) _ = mlx.mlx_array_free(self.draws);
                for (self.held[0..self.n_held]) |h| _ = mlx.mlx_array_free(h);
                self.* = .{};
            }

            pub fn read(self: *const LazyVerdict, drafts: []const u32) !Verdict {
                var accepted: u32 = 0;
                if (self.pre_picked.ctx != null) {
                    const best = try mlx.hostResult(u32, self.pre_picked, null);
                    if (self.rows == 0 or best.len < self.rows or drafts.len + 1 > self.rows) return error.SpecDecodeUnsupported;
                    while (accepted < drafts.len and accepted + 1 < self.rows and best[accepted] == drafts[accepted]) accepted += 1;
                    return .{ .accepted = accepted, .pending = best[accepted] };
                }
                if (self.greedy) {
                    const best = try self.verified.?.result(self.rows, self.vocab);
                    while (accepted < drafts.len and accepted + 1 < self.rows and @as(u32, @intCast(best[accepted])) == drafts[accepted]) accepted += 1;
                    return .{ .accepted = accepted, .pending = @intCast(best[accepted]) };
                }
                const drawn = try mlx.hostResult(i32, self.draws, self.vocab);
                while (accepted < drafts.len and @as(u32, @intCast(drawn[accepted])) == drafts[accepted]) accepted += 1;
                return .{ .accepted = accepted, .pending = @intCast(drawn[accepted]) };
            }
        };

        /// Encodes a verify block's verdict on the GPU without waiting on it; call `mlx_eval` (or batch several
        /// `LazyVerdict.lazy()` handles into one `mlx_eval`), then `LazyVerdict.read(ids[1..])`.
        pub fn verdictBegin(in: VerdictIn) !LazyVerdict {
            const s = in.streams.ops;
            const rows = in.ids.len;
            if (mlx.mlx_array_dtype(in.logits) == .uint32 and mlx.mlx_array_ndim(in.logits) == 1) {
                if (in.committed != null or in.masks != null or !sampler.isGreedyTemperature(in.sampling.temperature) or
                    !sampler.argmaxOnlyRequest(in.sampling) or rows == 0 or mlx.mlx_array_size(in.logits) < rows)
                    return error.SpecDecodeUnsupported;
                return .{
                    .rows = rows,
                    .vocab = 0,
                    .greedy = true,
                    .pre_picked = in.logits,
                };
            }
            var lv: LazyVerdict = .{
                .rows = rows,
                .vocab = @intCast(mlx.getShape(in.logits)[2]),
                .greedy = sampler.isGreedyTemperature(in.sampling.temperature),
            };
            errdefer lv.deinit();
            var cur = in.logits;
            if (in.committed) |committed| {
                var row_ids: [max_drafts + 1]i32 = undefined;
                if (rows > row_ids.len) return error.SpecDecodeUnsupported;
                for (in.ids, row_ids[0..rows]) |id, *o| o.* = @intCast(id);
                const row_ids_arr = try mlx.newData(&row_ids, &[_]c_int{ 1, @intCast(rows) }, .int32);
                defer _ = mlx.mlx_array_free(row_ids_arr);
                const shape = mlx.getShape(cur);
                const vocab: usize = @intCast(shape[shape.len - 1]);
                const counts = if (in.counter) |c| try c.array(committed, vocab) else try seen_penalty.buildCounts(std.heap.page_allocator, committed, vocab);
                defer _ = mlx.mlx_array_free(counts);
                lv.held[lv.n_held] = mlx.mlx_array_new();
                lv.n_held += 1;
                try seen_penalty.shiftRows(&lv.held[lv.n_held - 1], cur, row_ids_arr, counts, sampler.penaltiesOf(in.sampling), s);
                cur = lv.held[lv.n_held - 1];
            }
            if (in.masks) |masks| {
                const vocab: usize = @intCast(mlx.getShape(cur)[2]);
                lv.held[lv.n_held] = mlx.mlx_array_new();
                lv.n_held += 1;
                try sampler.applyRowMasks(&lv.held[lv.n_held - 1], cur, masks, rows, vocab, s);
                cur = lv.held[lv.n_held - 1];
            }
            if (lv.greedy) {
                lv.verified = try verifyArgmax(cur, in.sampling.suppress_mask, in.streams.greedy);
            } else {
                lv.draws = try A.sampledDraws(in.sampling, cur, rows, in.streams.draws);
            }
            return lv;
        }

        pub fn verdictInFor(self: *Generator, logits: mlx.mlx_array, ids: []const u32, masks: ?[]const bool) VerdictIn {
            const xfm = self.xfm;
            return .{
                .logits = logits,
                .ids = ids,
                .sampling = self.sampling,
                .committed = if (sampler.penaltyActive(self.sampling)) self.generated_ids.items else null,
                .counter = &self.seen_counter,
                .masks = masks,
                .streams = .{ .ops = xfm.outStream(), .greedy = A.verdictStream(xfm, xfm.outStream()), .draws = A.verdictStream(xfm, xfm.s) },
            };
        }

        /// The longest prefix of `in.ids`' drafts the rows agree with, and the token after it: the rows shifted for
        /// the penalties as the serial ticks would sample them, masked row by row, then each row's
        /// argmax (greedy) or its own draw. Row j draws with the key of the generated position it predicts, so the tokens
        /// are the same whatever the round mix; a point-mass draft survives a draw of the row's density with probability
        /// p(draft): the exact rule.
        pub fn verdictOf(in: VerdictIn) !Verdict {
            var lv = try verdictBegin(in);
            defer lv.deinit();
            try mlx.check(mlx.mlx_array_eval(lv.lazy()));
            const eff_exact = if (in.exact_rows >= 1 and in.exact_rows <= in.ids.len) in.exact_rows else in.ids.len;
            return lv.read(in.ids[1..eff_exact]);
        }

        pub const DrafterResume = drafter_rows.Resume;

        /// A forced commit left the shim-seeded state; drain it to the drafter round's entry (the closer published, its
        /// successor sampled and not in the cache). The stage windows already hold the forced rows, since every
        /// forward commits its main rows. The thought is closed, so its restore-point cut is disarmed.
        pub fn drafterResumeAfterForced(self: *Generator, allocator: std.mem.Allocator) !DrafterResume {
            if (!self.drafter_on or self.spec_disabled_runtime or self.sampling.constraint != null) return .refused;
            switch (try self.drainPipelineForSpec(allocator)) {
                .drained => |closer| {
                    self.drafter_round_ends_at = null;
                    log.info("  [drafter] resumed after the forced thought close at {d} generated tokens\n", .{self.generated_ids.items.len});
                    return .{ .resumed = closer };
                },
                .stopped => return .stopped,
                .already_clean => return .refused,
            }
        }
    };
}

const testing = std.testing;

fn stubGenerator() Generator {
    return .{
        .xfm = undefined,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 128,
        .sampling = .{},
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = undefined,
        .opts = .{},
    };
}

test "epoch-move suppression: drafter_round skips timing updates on epoch_moved across measuredRound, pipelined plain, and commitVerdict" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const StubAdapter = struct {
        pub const max_verify_rows: usize = 4;
        pub const copy_narrow: usize = 4;
        pub const diag_env = "SUSHI_TEST_DRAFTER_DIAG";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *Draft) void {}
        };
        const stub_ids = [_]u32{ 5, 6, 7 };
        const stub_conf = [_]f32{ 2.0, 2.0 };
        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return .{ .ids = &stub_ids, .conf = &stub_conf };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            const rows: usize = ids.len;
            const n_vocab: usize = 16;
            var data: [4 * 16]f32 = @splat(0);
            for (0..rows) |r| {
                const target: usize = if (r + 1 < rows) ids[r + 1] else 8;
                data[r * n_vocab + target] = 10.0;
            }
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(n_vocab) };
            const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) usize {
            return 2;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);

    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 64;

    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.drafter_on = true;
    gen.drafter_diag = .off;
    gen.drafter_copy = false;
    gen.drafter_pending = false;
    gen.drafter_round_ends_at = null;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = .{};
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.drafter_timing = .{ .draft_ms = 2.0, .plain_ms = 10.0, .step_ms = 3.0 };
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.opts = .{};
    gen.sampling = .{ .temperature = 0.0 };
    gen.eos_token_ids = &.{};
    gen.prompt_ids_owned = &.{};
    gen.drafter_masks = .empty;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.next_token_id = 5;
    gen.pending = null;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;

    // 1. Clean baseline drafted round in epoch 1 updates gate, cost, and copy backoff.
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u32, 1), gen.drafter_policy.gate.window);
    const gate_ms_after_clean = gen.drafter_policy.gate.ms;
    const cost_plain_after_clean = gen.drafter_policy.cost.plain_ms;
    const cost_draft_after_clean = gen.drafter_policy.cost.draft_ms;
    const stage_ms_after_clean = gen.drafter_copy_backoff.stage_ms_per_token;
    try testing.expect(stage_ms_after_clean != 10.0);

    // 2. Inflated 500 ms round immediately after an epoch move must NOT poison gate, cost, or copy backoff.
    var expected_cost = gen.drafter_policy.cost;
    expected_cost.tick();
    gen.enterEpoch(2);
    gen.drafter_timing = .{ .draft_ms = 500.0, .plain_ms = 500.0, .step_ms = 100.0 };
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u32, 1), gen.drafter_policy.gate.window);
    try testing.expectEqual(gate_ms_after_clean, gen.drafter_policy.gate.ms);
    try testing.expectEqual(cost_plain_after_clean, gen.drafter_policy.cost.plain_ms);
    try testing.expectEqual(expected_cost.step_ms, gen.drafter_policy.cost.step_ms);
    try testing.expectEqual(cost_draft_after_clean, gen.drafter_policy.cost.draft_ms);
    try testing.expectEqual(stage_ms_after_clean, gen.drafter_copy_backoff.stage_ms_per_token);
    try testing.expect(!gen.epoch_moved);

    // 3. Pipelined plain step after an epoch move must NOT poison policy or copy backoff.
    gen.enterEpoch(3);
    R.observePipelinedPlainTiming(&gen, 500 * std.time.ns_per_ms);
    try testing.expectEqual(cost_plain_after_clean, gen.drafter_policy.cost.plain_ms);
    try testing.expectEqual(stage_ms_after_clean, gen.drafter_copy_backoff.stage_ms_per_token);
    try testing.expect(!gen.epoch_moved);

    // 4. Grouped commitVerdict after an epoch move must NOT poison copy backoff.
    gen.enterEpoch(4);
    const res = try R.commitVerdict(&gen, testing.allocator, &.{ 5, 6, 7 }, &.{ 2.0, 2.0 }, .{ .accepted = 2, .pending = 8 }, 0, 500 * std.time.ns_per_ms);
    testing.allocator.free(res.tokens);
    try testing.expectEqual(stage_ms_after_clean, gen.drafter_copy_backoff.stage_ms_per_token);
    try testing.expect(!gen.epoch_moved);

    // 5. Next clean round in epoch 4 resumes observing normally.
    gen.enterEpoch(4);
    gen.drafter_timing = .{ .draft_ms = 2.0, .plain_ms = 10.0, .step_ms = 3.0 };
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u32, 2), gen.drafter_policy.gate.window);
}

test "drafter_round: clamps copy and extendStage verify width to narrowVerifyMax while suspended" {
    const core = @import("tensor/core.zig");
    try mlx.requireGpu();

    const State = struct {
        var narrow_cap: usize = 5;
    };
    const StubAdapter = struct {
        pub const max_verify_rows: u8 = 16;
        pub const copy_narrow: usize = 8;
        pub const diag_env = "SUSHI_TEST_DRAFTER_DIAG";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *Draft) void {}
        };
        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 32;
        }
        pub fn stageBlock(_: *const Trunk) usize {
            return 4;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = 16, .block = 4 };
        }
        pub fn narrowVerifyMax(_: *Trunk) ?usize {
            return State.narrow_cap;
        }
        pub fn drafterWindow(_: *const Trunk) usize {
            return default_drafter_window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.tok = &empty_tok;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.opts = .{};
    gen.spec_disabled_runtime = false;
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    // Repeating sequence with >= COPY_SUFFIX (16) matching prefix so both `drafterCopyDrafts` (>4 drafts)
    // and `extendStage` (>5 rows, since `extendStage` requires `rows > NGRAM = 4`) widen when unsuspended.
    var prompt = [_]u32{
        1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    };
    gen.prompt_ids_owned = &prompt;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 });
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    // Unsuspended: copy drafts and extendStage both widen beyond narrowVerifyMax (5).
    var drafts: [16]u32 = undefined;
    const copied_unsusp = try R.drafterCopyDrafts(&gen, testing.allocator, 17, &drafts);
    try testing.expect(copied_unsusp > 5);
    var stage_ids: [16]u32 = @splat(0);
    stage_ids[0..5].* = .{ 17, 18, 19, 20, 21 };
    const ext_unsusp = try R.extendStage(&gen, testing.allocator, &stage_ids, 5, 5);
    try testing.expect(ext_unsusp > 6);

    // Suspended: BOTH drafterCopyDrafts AND extendStage clamp to narrowVerifyMax!
    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};
    try core.beginWide();
    var w_open = true;
    errdefer if (w_open) core.abortWide();
    {
        const saved = try core.suspendExecution();
        defer core.resumeExecution(saved);

        // Case A: narrowVerifyMax == block + 1 (5) -> copy disabled (0), extendStage stays 5.
        State.narrow_cap = 5;
        const copied_susp5 = try R.drafterCopyDrafts(&gen, testing.allocator, 17, &drafts);
        try testing.expectEqual(@as(usize, 0), copied_susp5);
        stage_ids[0..5].* = .{ 17, 18, 19, 20, 21 };
        const ext_susp5 = try R.extendStage(&gen, testing.allocator, &stage_ids, 5, 5);
        try testing.expectEqual(@as(usize, 5), ext_susp5);

        // Case B: narrowVerifyMax == 6 -> copy capped to 5 drafts (1+5=6 rows), extendStage capped to 6 rows.
        State.narrow_cap = 6;
        const copied_susp6 = try R.drafterCopyDrafts(&gen, testing.allocator, 17, &drafts);
        try testing.expectEqual(@as(usize, 5), copied_susp6);
        stage_ids[0..5].* = .{ 17, 18, 19, 20, 21 };
        const ext_susp6 = try R.extendStage(&gen, testing.allocator, &stage_ids, 5, 5);
        try testing.expectEqual(@as(usize, 6), ext_susp6);
    }
    w_open = false;
    try core.endWide();
}

test "drafter_round: block=15 keeps prompt-copy drafts active above default_block floor and extends ladder-capped blocks" {
    const StubAdapter = struct {
        pub const Draft = struct {
            ids: []u32,
            conf: []f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_B15_COPY";
        pub const copy_narrow: usize = 8;

        pub fn draft(_: *Trunk, _: *Trunk.ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn verify(_: *Trunk, _: *Trunk.ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *Trunk.ForwardCtx, _: usize) !void {}
        pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
            return s;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 32;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 15;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = 16, .block = 15 };
        }
        pub fn drafterWindow(_: *const Trunk) usize {
            return default_drafter_window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.tok = &empty_tok;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.opts = .{};
    gen.spec_disabled_runtime = false;
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    var prompt = [_]u32{
        1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    };
    gen.prompt_ids_owned = &prompt;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 });
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    // Even with arm.block == 15 and exact_rows == 16 (cap == 15), copy_floor == 5 allows 6..15 copy drafts.
    var drafts: [16]u32 = undefined;
    const copied = try R.drafterCopyDrafts(&gen, testing.allocator, 17, &drafts);
    try testing.expect(copied > drafter_rows.default_block);
    try testing.expectEqual(@as(u32, 18), drafts[0]);

    // A ladder-capped block (e.g. 5 drafts -> block_len == 6, or 8 drafts -> block_len == 9) extends from context.
    var stage6: [16]u32 = @splat(0);
    stage6[0..6].* = .{ 17, 18, 19, 20, 21, 22 };
    const ext6 = try R.extendStage(&gen, testing.allocator, &stage6, 6, 6);
    try testing.expect(ext6 > 6);
    try testing.expectEqual(@as(u32, 23), stage6[6]);

    // A pruned verify width below both block_len and default_block + 1 does not extend.
    const no_ext = try R.extendStage(&gen, testing.allocator, &stage6, 5, 6);
    try testing.expectEqual(@as(usize, 5), no_ext);

    // A wider ladder block (block_len == 9) whose verify policy picked rows == 6 (>= default_block + 1)
    // still extends from context past rows == 6 (unlocking rows == 11 on verbatim suffixes).
    var stage9_pruned: [16]u32 = @splat(0);
    stage9_pruned[0..9].* = .{ 17, 18, 19, 20, 21, 22, 99, 99, 99 };
    const ext9_from6 = try R.extendStage(&gen, testing.allocator, &stage9_pruned, 6, 9);
    try testing.expect(ext9_from6 > 6);
    try testing.expectEqual(@as(u32, 23), stage9_pruned[6]);

    var stage9: [16]u32 = @splat(0);
    stage9[0..9].* = .{ 17, 18, 19, 20, 21, 22, 23, 24, 25 };
    const ext9 = try R.extendStage(&gen, testing.allocator, &stage9, 9, 9);
    try testing.expect(ext9 > 9);
    try testing.expectEqual(@as(u32, 26), stage9[9]);
}

test "drafter_round: extendStage on pruned wide block isolates calib and clamps draft ladder" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const WidePrunedAdapter = struct {
        pub const Draft = struct {
            ids: []u32,
            conf: []f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_B15_EXT_ISOLATE";
        pub const copy_narrow: usize = 10;

        var ids_storage = [_]u32{ 17, 18, 19, 20, 21, 22, 2, 2, 2 };
        var conf_storage = [_]f32{ 6.0, 6.0, 6.0, 6.0, 6.0, -6.0, -6.0, -6.0 };
        var last_verify_rows: usize = 0;

        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return .{ .ids = &ids_storage, .conf = &conf_storage };
        }
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            return .{ .ids = &ids_storage, .conf = &conf_storage };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            last_verify_rows = ids.len;
            const V: usize = 32;
            var logits_buf: [16 * V]f32 = @splat(-10.0);
            for (0..ids.len) |r| {
                const target: u32 = if (r + 1 < ids.len) ids[r + 1] else 28;
                logits_buf[r * V + target] = 10.0;
            }
            const shape = [_]c_int{ 1, @intCast(ids.len), @intCast(V) };
            const raw = mlx.mlx_array_new_data(&logits_buf, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, stream: mlx.mlx_stream) mlx.mlx_stream {
            return stream;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 32;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 15;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = 16, .block = 15 };
        }
        pub fn drafterWindow(_: *const Trunk) usize {
            return default_drafter_window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(WidePrunedAdapter);

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);
    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;

    var prompt = [_]u32{ 1, 2, 3, 4, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 };
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.tok = &empty_tok;
    gen.sampling = .{ .temperature = 0.0 };
    gen.opts = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.eos_token_ids = &.{};
    gen.prompt_ids_owned = &prompt;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 29, 30, 31, 31 });
    gen.step = 0;
    gen.completion_tokens = 0;
    gen.max_tokens = 64;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.next_token_id = 17;
    gen.pending = null;
    gen.work_epoch = 1;
    gen.drafter_on = true;
    gen.drafter_pending = false;
    gen.drafter_diag = .off;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.drafter_round_ends_at = null;
    gen.drafter_masks = .empty;
    defer gen.drafter_masks.deinit(testing.allocator);
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_timing = .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 };
    gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 15, .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 });
    gen.drafter_policy.draft_rung = 2; // rung 2 -> draftLimit() == 8 (block_len == 9)
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    const seen0_before = gen.drafter_policy.calib.seen[0];
    const hit0_before = gen.drafter_policy.calib.hit[0];
    const hit_hi_before = gen.drafter_policy.calib.hit[10];
    const stage_ms_before = gen.drafter_copy_backoff.stage_ms_per_token;

    const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
    defer testing.allocator.free(res.tokens);

    // DSpark drafted 9 rows (8 drafts), policy pruned to stage_rows=6 (conf[5..8] == -6.0),
    // extendStage extended verbatim suffix to 11 rows, and verify accepted all 10 drafts.
    try testing.expectEqual(@as(usize, 11), WidePrunedAdapter.last_verify_rows);
    try testing.expectEqual(@as(usize, 10), res.accepted_tokens);
    // Pruned low-confidence bin (bin 0 for sigmoid(-6.0)) must remain completely untouched,
    // while the verified high-confidence DSpark drafts updated their bin.
    try testing.expectEqual(seen0_before, gen.drafter_policy.calib.seen[0]);
    try testing.expectEqual(hit0_before, gen.drafter_policy.calib.hit[0]);
    try testing.expect(gen.drafter_policy.calib.hit[10] != hit_hi_before);
    // Ladder must NOT advance 8 -> 12 from context-copied drafts (stage_accepted clamped to 5 < 7).
    try testing.expectEqual(@as(u8, 2), gen.drafter_policy.draft_rung);
    // PLD-extended rounds must not contaminate CopyBackoff.stage_ms_per_token.
    try testing.expectEqual(stage_ms_before, gen.drafter_copy_backoff.stage_ms_per_token);
}

test "drafter_round: measuredRound clamps draftMeasured pre-draft to --mtp-max-depth while leaving .rows/.sweep unclamped" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const State = struct {
        var calls: u64 = 0;
        var last_limit: ?u32 = null;
    };
    const StubAdapter = struct {
        pub const max_verify_rows: u8 = 8;
        pub const copy_narrow: usize = 5;
        pub const diag_env = "SUSHI_TEST_DRAFTER_DIAG";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *Draft) void {}
        };
        const full_ids = [_]u32{ 5, 6, 7, 8, 9, 10 };
        const full_conf = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0 };
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, limit: ?u32, _: ?*RoundMeter) !Draft {
            State.calls += 1;
            State.last_limit = limit;
            const n_d: usize = @min(limit orelse 5, 5);
            return .{ .ids = full_ids[0 .. n_d + 1], .conf = full_conf[0..n_d] };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            const rows: usize = ids.len;
            const n_vocab: usize = 16;
            var data: [8 * 16]f32 = @splat(0);
            for (0..rows) |r| {
                const target: usize = if (r + 1 < rows) ids[r + 1] else 11;
                data[r * n_vocab + target] = 10.0;
            }
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(n_vocab) };
            const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 5;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);
    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;

    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.drafter_on = true;
    gen.drafter_diag = .off;
    gen.drafter_copy = false;
    gen.drafter_pending = false;
    gen.drafter_round_ends_at = null;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = drafter_rows.Policy.init(.{ .max = 2 }, 5);
    gen.drafter_copy_backoff = .{};
    gen.drafter_timing = .{ .draft_ms = 2.0, .plain_ms = 10.0, .step_ms = 3.0 };
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.opts = .{};
    gen.sampling = .{ .temperature = 0.0 };
    gen.eos_token_ids = &.{};
    gen.prompt_ids_owned = &.{};
    gen.drafter_masks = .empty;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.next_token_id = 5;
    gen.pending = null;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;

    State.calls = 0;
    State.last_limit = null;

    // 1. --mtp-max-depth 2 clamps draftMeasured pre-draft to limit = 2.
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u64, 1), State.calls);
    try testing.expectEqual(@as(?u32, 2), State.last_limit);

    // 2. .rows diagnostic leaves draftMeasured unclamped (limit = null) even when policy.range.max_rows is 3.
    gen.drafter_diag = .{ .rows = 6 };
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u64, 2), State.calls);
    try testing.expectEqual(@as(?u32, null), State.last_limit);

    // 3. range.max_rows == 1 skips draftMeasured cleanly instead of passing limit = 0.
    gen.drafter_diag = .off;
    gen.drafter_policy.range.max_rows = 1;
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
    try testing.expectEqual(@as(u64, 2), State.calls);

    // 4. Remaining token budget clamps draftMeasured pre-draft (`rem = 2` -> `limit = 1`) and skips drafting at `rem = 1`.
    gen.drafter_policy = drafter_rows.Policy.init(.{}, 5);
    gen.max_tokens = gen.completion_tokens + 2;
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| {
        defer testing.allocator.free(r.tokens);
        try testing.expectEqual(@as(usize, 2), r.tokens.len);
    } else return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 3), State.calls);
    try testing.expectEqual(@as(?u32, 1), State.last_limit);
    try testing.expect(gen.done);

    gen.done = false;
    gen.max_tokens = gen.completion_tokens + 1;
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| {
        defer testing.allocator.free(r.tokens);
        try testing.expectEqual(@as(usize, 1), r.tokens.len);
    } else return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 3), State.calls);
    try testing.expect(gen.done);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "RoundMeter: neutral default env and tag, plus per-arch env alias and tag forwarding" {
    const alias_env: [:0]const u8 = "SUSHI_TEST_STAGE_TIMES_ALIAS";
    const DefaultHooks = struct {
        pub const max_verify_rows: u8 = 8;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_DIAG";
        pub const copy_narrow: usize = 4;
        pub const row_grammar = struct {
            pub const View = void;
        };
    };
    const CustomHooks = struct {
        pub const max_verify_rows: u8 = 8;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_DIAG";
        pub const copy_narrow: usize = 4;
        pub const meter_env: [:0]const u8 = alias_env;
        pub const meter_tag: []const u8 = "[custom-stage]";
        pub const row_grammar = struct {
            pub const View = void;
        };
    };

    const def_cfg = Rounds(DefaultHooks).meterConfig();
    try testing.expectEqual(@as(?[:0]const u8, null), def_cfg.stage_env);
    try testing.expectEqualStrings(RoundMeter.default_stage_tag, def_cfg.stage_tag);
    try testing.expectEqualStrings("SUSHI_SPEC_STAGE_TIMES", RoundMeter.default_stage_env);
    try testing.expectEqualStrings("[spec-stage]", RoundMeter.default_stage_tag);

    const cust_cfg = Rounds(CustomHooks).meterConfig();
    try testing.expectEqualStrings(alias_env, cust_cfg.stage_env.?);
    try testing.expectEqualStrings("[custom-stage]", cust_cfg.stage_tag);

    _ = unsetenv(RoundMeter.default_stage_env.ptr);
    _ = unsetenv(alias_env.ptr);
    defer _ = unsetenv(RoundMeter.default_stage_env.ptr);
    defer _ = unsetenv(alias_env.ptr);

    const m0 = RoundMeter.initWith(testing.io, cust_cfg);
    try testing.expect(!m0.fence_draft);
    try testing.expectEqualStrings("[custom-stage]", m0.stage_tag);

    // Alias env turns fencing on for custom config without enabling default config.
    _ = setenv(alias_env.ptr, "1", 1);
    try testing.expect(RoundMeter.initWith(testing.io, cust_cfg).fence_draft);
    try testing.expect(!RoundMeter.initWith(testing.io, def_cfg).fence_draft);
    _ = unsetenv(alias_env.ptr);

    // Neutral default env turns fencing on for both default and custom configs.
    _ = setenv(RoundMeter.default_stage_env.ptr, "1", 1);
    try testing.expect(RoundMeter.init(testing.io).fence_draft);
    try testing.expect(RoundMeter.initWith(testing.io, cust_cfg).fence_draft);
}

test "drafter_round: non-exact fixed rows clamp draftMeasured to forced - 1 and honor opt-in gate_non_exact cost gate" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const makeAdapter = struct {
        fn build(comptime gate_non_exact_on: bool) type {
            return struct {
                pub const max_verify_rows: u8 = 4;
                pub const copy_narrow: usize = 3;
                pub const diag_env = "SUSHI_TEST_DRAFTER_DIAG";
                pub const row_grammar = @import("text_chat.zig").row_grammar;
                pub const gate_non_exact: bool = gate_non_exact_on;
                pub var draft_calls: u64 = 0;
                pub var last_limit: ?u32 = null;
                pub var verify_plain_calls: u64 = 0;
                pub var verify_rows_seen: [5]u64 = @splat(0);

                pub const Draft = struct {
                    ids: []const u32,
                    conf: []const f32,
                    pub fn deinit(_: *Draft) void {}
                };
                const full_ids = [_]u32{ 5, 6, 7, 8 };
                const full_conf = [_]f32{ -2.0, -2.0, -2.0 };

                pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, limit: ?u32, _: ?*RoundMeter) !Draft {
                    draft_calls += 1;
                    last_limit = limit;
                    const n_d: usize = @min(limit orelse 3, 3);
                    return .{ .ids = full_ids[0 .. n_d + 1], .conf = full_conf[0..n_d] };
                }
                pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
                    verify_rows_seen[ids.len] += 1;
                    return makeRejectLogits(xfm, ids.len);
                }
                pub fn verifyPlain(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !mlx.mlx_array {
                    verify_plain_calls += 1;
                    verify_rows_seen[1] += 1;
                    return makeRejectLogits(xfm, 1);
                }
                fn makeRejectLogits(xfm: *Trunk, rows: usize) !mlx.mlx_array {
                    const n_vocab: usize = 16;
                    var data: [4 * 16]f32 = @splat(0);
                    // Always predict token 9 (never matching drafts 6, 7, 8 -> 0 accepted).
                    for (0..rows) |r| data[r * n_vocab + 9] = 10.0;
                    const shape = [_]c_int{ 1, @intCast(rows), @intCast(n_vocab) };
                    const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
                    defer _ = mlx.mlx_array_free(raw);
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
                    return out;
                }
                pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
                pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
                    return st;
                }
                pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
                    return error.SpecDecodeUnsupported;
                }
                pub fn vocab(_: *const Trunk) usize {
                    return 16;
                }
                pub fn stageBlock(_: *const Trunk) u32 {
                    return 3;
                }
                pub fn copyArm(_: *const Trunk) ?CopyArm {
                    return null;
                }
                pub fn widthExact(_: *const Trunk) bool {
                    return false;
                }
            };
        }
    }.build;

    const initGen = struct {
        fn run(xfm: *Trunk, cache: *@import("trunk.zig").KVCache, moe_off: *usize) Generator {
            var gen = stubGenerator();
            gen.xfm = xfm;
            gen.ctx = .{ .cache = cache, .moe_seq_offset = moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
            gen.timer = io_util.Stopwatch.init(testing.io);
            gen.done = false;
            gen.drafter_on = true;
            gen.drafter_diag = .off;
            gen.drafter_copy = false;
            gen.drafter_pending = false;
            gen.drafter_round_ends_at = null;
            gen.drafter_stats = .{};
            gen.verify_rows_hist = .{};
            gen.drafter_policy = drafter_rows.Policy.init(.{}, 3);
            gen.drafter_policy.cost = .{ .plain_ms = 5.0, .step_ms = 40.0, .draft_ms = 5.0, .prior = 40.0 };
            gen.drafter_copy_backoff = .{};
            gen.drafter_timing = gen.drafter_policy.cost;
            gen.spec_disabled_runtime = false;
            gen.spec_disable_reason = .none;
            gen.opts = .{};
            gen.sampling = .{ .temperature = 0.0 };
            gen.eos_token_ids = &.{};
            gen.prompt_ids_owned = &.{};
            gen.drafter_masks = .empty;
            gen.generated_ids = .empty;
            gen.completion_tokens = 0;
            gen.max_tokens = 300;
            gen.step = 0;
            gen.last_cache_clear_step = 0;
            gen.consecutive_pad = 0;
            gen.timeout_ns = 0;
            gen.stall = .{};
            gen.finish_reason = "length";
            gen.stop_token = null;
            gen.next_token_id = 5;
            gen.pending = null;
            gen.work_epoch = 1;
            gen.epoch_moved = false;
            gen.mtp_regime_clock = .{};
            gen.mtp_serial_clock = .{};
            gen.mtp_serial_warm = 0;
            gen.spec_round_prev_width = null;
            gen.spec_round_prev_width2 = null;
            return gen;
        }
    }.run;

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);
    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;

    // 1. Default (`gate_non_exact = false`): clamps draftMeasured to forced - 1 = 2 (no wasted 3rd head)
    //    and keeps fixed 3-row rounds without gating off.
    {
        const A = makeAdapter(false);
        const R = Rounds(A);
        A.draft_calls = 0;
        A.last_limit = null;
        A.verify_plain_calls = 0;
        A.verify_rows_seen = @splat(0);

        var gen = initGen(&xfm, &cache, &moe_off);
        defer gen.generated_ids.deinit(testing.allocator);
        for (0..16) |_| {
            if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
            try testing.expectEqual(@as(?u32, 2), A.last_limit);
        }
        try testing.expectEqual(@as(u64, 16), A.draft_calls);
        try testing.expectEqual(@as(u64, 16), A.verify_rows_seen[3]);
        try testing.expectEqual(@as(u64, 0), gen.drafter_stats.plain);
        try testing.expectEqual(@as(u64, 0), A.verify_plain_calls);
    }

    // 2. Opt-in (`gate_non_exact = true`): clamps draftMeasured to forced - 1 = 2 while
    //    speculating AND gates speculation off to plain 1-row rounds (`verifyPlain`) when losing to plain.
    {
        const A = makeAdapter(true);
        const R = Rounds(A);
        A.draft_calls = 0;
        A.last_limit = null;
        A.verify_plain_calls = 0;
        A.verify_rows_seen = @splat(0);

        var gen = initGen(&xfm, &cache, &moe_off);
        defer gen.generated_ids.deinit(testing.allocator);
        var steps: usize = 0;
        while (gen.drafter_policy.gate.mode != .plain and steps < 240) : (steps += 1) {
            if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
        }
        try testing.expectEqual(@TypeOf(gen.drafter_policy.gate.mode).plain, gen.drafter_policy.gate.mode);
        const drafts_at_plain = A.draft_calls;
        const verify_plain_at_plain = A.verify_plain_calls;
        for (0..16) |_| {
            if (try R.measuredRound(&gen, testing.allocator, null)) |r| testing.allocator.free(r.tokens);
        }
        try testing.expectEqual(@as(?u32, 2), A.last_limit);
        try testing.expect(A.draft_calls > 0 and A.draft_calls < steps);
        try testing.expectEqual(drafts_at_plain, A.draft_calls);
        try testing.expect(A.verify_rows_seen[3] > 0);
        try testing.expect(gen.drafter_stats.plain > 0);
        try testing.expect(A.verify_plain_calls > verify_plain_at_plain);
        try testing.expectEqual(@TypeOf(gen.drafter_policy.gate.mode).plain, gen.drafter_policy.gate.mode);
    }
}

test "drafter_round: commitGroupedVerdict accounts copy_rounds/drafted/accepted, amortizes CopyBackoff, and isolates stage calib" {
    const StubA = struct {
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *@This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const copy_narrow: usize = 7;
        pub const diag_env = "SUSHI_TEST_DRAFTER_ROWS";
        pub fn copyArm(_: *Trunk) ?CopyArm {
            return null;
        }
        pub fn stageBlock(_: *Trunk) u32 {
            return 5;
        }
        pub fn vocab(_: *Trunk) usize {
            return 32;
        }
    };
    const R = Rounds(StubA);

    var gen = stubGenerator();
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.step = 0;
    gen.completion_tokens = 0;
    gen.max_tokens = 64;
    gen.done = false;
    gen.finish_reason = "";
    gen.next_token_id = 10;
    gen.drafter_pending = false;
    gen.drafter_diag = .off;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{ .stage_enabled = true };
    gen.drafter_copy_backoff = .{};
    gen.drafter_policy = .{};
    gen.epoch_moved = false;

    const calib_seen_0 = gen.drafter_policy.calib.seen;
    const calib_hit_0 = gen.drafter_policy.calib.hit;

    // 1. Pure copy grouped round (4 rows = 3 drafts, 3 accepted, 8-slot batch, draft_ns = 0):
    //    increments copy_rounds/copy_drafted/copy_accepted, updates CopyBackoff.observeCopy (whole=1),
    //    and leaves drafter_policy.calib and low_stages untouched.
    const copy_res = try R.commitGroupedVerdict(
        &gen,
        testing.allocator,
        &.{ 10, 11, 12, 13 },
        &.{},
        .{ .accepted = 3, .pending = 14 },
        0,
        48_000_000,
        .{ .is_copy = true, .group_slots = 8 },
    );
    defer testing.allocator.free(copy_res.tokens);
    try testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13 }, copy_res.tokens);
    try testing.expectEqual(@as(u32, 14), gen.next_token_id);
    try testing.expectEqual(@as(u64, 1), gen.drafter_stats.rounds);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.drafted);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.accepted);
    try testing.expectEqual(@as(u64, 1), gen.drafter_stats.copy_rounds);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.copy_drafted);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.copy_accepted);
    try testing.expectEqual(@as(u32, 1), gen.drafter_stats.rows_hist[4]);
    try testing.expectEqual(@as(u64, 0), gen.drafter_stats.draft_ns);
    try testing.expectEqual(@as(u8, 1), gen.drafter_copy_backoff.whole);
    try testing.expectEqual(calib_seen_0, gen.drafter_policy.calib.seen);
    try testing.expectEqual(calib_hit_0, gen.drafter_policy.calib.hit);
    try testing.expectEqual(@as(u2, 0), gen.drafter_policy.low_stages);

    // 2. Copy-extended stage round (6 rows = 3 DSpark drafts + 2 copy-extended drafts, 4 accepted):
    //    does NOT increment copy_rounds, calibrates drafter_policy ONLY on the 3 DSpark drafts (3/3 accepted),
    //    and leaves CopyBackoff.stage_ms_per_token untouched.
    var ref_policy: drafter_rows.Policy = .{};
    ref_policy.observeGroupedRound(&.{ 2.0, 2.0, 2.0 }, 4, 3);
    const stage_ms_before_ext = gen.drafter_copy_backoff.stage_ms_per_token;
    const ext_res = try R.commitGroupedVerdict(
        &gen,
        testing.allocator,
        &.{ 14, 15, 16, 17, 18, 19 },
        &.{ 2.0, 2.0, 2.0 },
        .{ .accepted = 4, .pending = 20 },
        4_500_000,
        56_000_000,
        .{ .is_copy = false, .group_slots = 8 },
    );
    defer testing.allocator.free(ext_res.tokens);
    try testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18 }, ext_res.tokens);
    try testing.expectEqual(@as(u64, 2), gen.drafter_stats.rounds);
    try testing.expectEqual(@as(u64, 8), gen.drafter_stats.drafted);
    try testing.expectEqual(@as(u64, 7), gen.drafter_stats.accepted);
    try testing.expectEqual(@as(u64, 1), gen.drafter_stats.copy_rounds);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.copy_drafted);
    try testing.expectEqual(@as(u64, 3), gen.drafter_stats.copy_accepted);
    try testing.expectEqual(ref_policy.calib.seen, gen.drafter_policy.calib.seen);
    try testing.expectEqual(ref_policy.calib.hit, gen.drafter_policy.calib.hit);
    try testing.expectEqual(stage_ms_before_ext, gen.drafter_copy_backoff.stage_ms_per_token);

    // 3. Two grouped copy-extended rounds at rung 2 (B=8) with 2 DSpark drafts and 10 verified rows (9 accepted)
    //    must NOT demote draft_ladder 8 -> 5 and must leave stage_ms_per_token untouched.
    gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 15, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 2.1 });
    gen.drafter_policy.draft_rung = 2;
    for (0..2) |_| {
        const g_res = try R.commitGroupedVerdict(
            &gen,
            testing.allocator,
            &.{ 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 },
            &.{ 2.0, 2.0 },
            .{ .accepted = 9, .pending = 30 },
            2_500_000,
            36_000_000,
            .{ .is_copy = false, .group_slots = 4 },
        );
        defer testing.allocator.free(g_res.tokens);
    }
    try testing.expectEqual(@as(u8, 2), gen.drafter_policy.draft_rung);
    try testing.expectEqual(stage_ms_before_ext, gen.drafter_copy_backoff.stage_ms_per_token);

    // 4. Non-extended grouped stage round (4 rows, 3 DSpark drafts) MUST update CopyBackoff.stage_ms_per_token.
    const plain_stage_res = try R.commitGroupedVerdict(
        &gen,
        testing.allocator,
        &.{ 30, 31, 32, 33 },
        &.{ 2.0, 2.0, 2.0 },
        .{ .accepted = 3, .pending = 34 },
        2_000_000,
        22_000_000,
        .{ .is_copy = false, .group_slots = 4 },
    );
    defer testing.allocator.free(plain_stage_res.tokens);
    const grouped = gen.verify_rows_hist.bucketStats(4).?;
    try testing.expectEqual(2, grouped.count);
    try testing.expectEqual(35.0, grouped.mean_ms);
    try testing.expectEqual(56.0, gen.verify_rows_hist.bucketStats(6).?.mean_ms);
    try testing.expect(gen.verify_rows_hist.bucketStats(8) == null);
    try testing.expect(gen.drafter_copy_backoff.stage_ms_per_token != stage_ms_before_ext);
}

test "drafter_round: pre_picked verdictBegin/sampleVerdict/LazyVerdict.read validation and measuredRound argmax_only gates" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const State = struct {
        var last_verify_argmax: bool = false;
        var return_pre_picked: bool = false;
        var mask_rows: bool = false;
    };
    const StubGrammar = struct {
        const rg = @import("text_chat.zig").row_grammar;
        pub const View = rg.View;
        pub const Plan = struct { rows: usize, masked: bool };
        pub fn maskFor(_: anytype, _: []bool) !rg.Mask {
            return .open;
        }
        pub fn plan(_: anytype, _: u32, drafts: []const u32, masks: []bool, _: usize) !Plan {
            if (State.mask_rows) @memset(masks, true);
            return .{ .rows = drafts.len + 1, .masked = State.mask_rows };
        }
    };
    const StubAdapter = struct {
        pub const max_verify_rows: u8 = 8;
        pub const copy_narrow: usize = 5;
        pub const diag_env = "SUSHI_TEST_DRAFTER_DIAG";
        pub const row_grammar = StubGrammar;
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *Draft) void {}
        };
        const full_ids = [_]u32{ 5, 6, 7, 8 };
        const full_conf = [_]f32{ 2.0, 2.0, 2.0 };
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, limit: ?u32, _: ?*RoundMeter) !Draft {
            const n_d: usize = @min(limit orelse 3, 3);
            return .{ .ids = full_ids[0 .. n_d + 1], .conf = full_conf[0..n_d] };
        }
        pub fn verify(xfm: *Trunk, ctx: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            State.last_verify_argmax = ctx.argmax_only;
            const rows: usize = ids.len;
            if (State.return_pre_picked and ctx.argmax_only) {
                var picks: [8]u32 = @splat(0);
                for (0..rows) |r| picks[r] = if (r + 1 < rows) ids[r + 1] else 11;
                const sh = [_]c_int{@intCast(rows)};
                const raw = mlx.mlx_array_new_data(&picks, &sh, 1, .uint32);
                defer _ = mlx.mlx_array_free(raw);
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_astype(&out, raw, .uint32, xfm.s));
                return out;
            }
            const n_vocab: usize = 16;
            var data: [8 * 16]f32 = @splat(0);
            for (0..rows) |r| {
                const target: usize = if (r + 1 < rows) ids[r + 1] else 11;
                data[r * n_vocab + target] = 10.0;
            }
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(n_vocab) };
            const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, st: mlx.mlx_stream) !mlx.mlx_array {
            // Greedy argmax stand-in so non-greedy measuredRound test cases can complete cleanly.
            var idx = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(idx);
            try mlx.check(mlx.mlx_argmax_axis(&idx, logits, 2, false, st));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            const sh = [_]c_int{@intCast(rows)};
            try mlx.check(mlx.mlx_reshape(&out, idx, &sh, 1, st));
            _ = mlx.mlx_array_free(idx);
            var out_i32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out_i32);
            try mlx.check(mlx.mlx_astype(&out_i32, out, .int32, st));
            _ = mlx.mlx_array_free(out);
            return out_i32;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 3;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    // 1. Direct pre_picked verdictBegin / LazyVerdict.read / sampleVerdict acceptance and rejections.
    const picks_data = [_]u32{ 6, 7, 11 };
    const picks_sh = [_]c_int{3};
    const picks_arr = mlx.mlx_array_new_data(&picks_data, &picks_sh, 1, .uint32);
    defer _ = mlx.mlx_array_free(picks_arr);
    const streams: R.Streams = .{ .ops = s, .greedy = s, .draws = s };

    // 1a. Valid acceptance (partial and full prefix match).
    {
        var lv = try R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0 }, .streams = streams });
        defer lv.deinit();
        try testing.expectEqual(picks_arr.ctx, lv.lazy().ctx);
        const v_full = try lv.read(&.{ 6, 7 });
        try testing.expectEqual(@as(u32, 2), v_full.accepted);
        try testing.expectEqual(@as(u32, 11), v_full.pending);
        const v_part = try lv.read(&.{ 6, 9 });
        try testing.expectEqual(@as(u32, 1), v_part.accepted);
        try testing.expectEqual(@as(u32, 7), v_part.pending);
        const v_zero = try lv.read(&.{ 9, 7 });
        try testing.expectEqual(@as(u32, 0), v_zero.accepted);
        try testing.expectEqual(@as(u32, 6), v_zero.pending);
        // LazyVerdict.read bounds checks: prefix-bounded shorter drafts slice is valid (`exact_rows < rows`),
        // while an over-long drafts slice (`drafts.len + 1 > rows`) is rejected without panic.
        const v_bounded = try lv.read(&.{6});
        try testing.expectEqual(@as(u32, 1), v_bounded.accepted);
        try testing.expectEqual(@as(u32, 7), v_bounded.pending);
        try expectError(error.SpecDecodeUnsupported, lv.read(&.{ 6, 7, 8 }));
    }
    // 1b. LazyVerdict.read direct rows == 0 and short best checks.
    {
        const zero_lv: R.LazyVerdict = .{ .rows = 0, .greedy = true, .pre_picked = picks_arr };
        try expectError(error.SpecDecodeUnsupported, zero_lv.read(&.{}));
        const over_lv: R.LazyVerdict = .{ .rows = 4, .greedy = true, .pre_picked = picks_arr };
        try expectError(error.SpecDecodeUnsupported, over_lv.read(&.{ 6, 7, 8 }));
    }
    // 1c. verdictBegin rejections for pre_picked: committed, masks, non-greedy, penalty, call_force, constraint, rows==0, short logits.
    {
        const committed = [_]u32{1};
        const masks: [48]bool = @splat(true);
        var cf: decode_constraints.CallForce = undefined;
        var con: Constraint = undefined;
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0 }, .committed = &committed, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0, .repeat_penalty = 1.1 }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0 }, .masks = &masks, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.7 }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.8, .top_k = 1 }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0, .call_force = &cf }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0.0, .constraint = &con }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{}, .sampling = .{ .temperature = 0.0 }, .streams = streams }));
        try expectError(error.SpecDecodeUnsupported, R.verdictBegin(.{ .logits = picks_arr, .ids = &.{ 5, 6, 7, 8 }, .sampling = .{ .temperature = 0.0 }, .streams = streams }));
    }

    // 2. measuredRound argmax_only gates + sampleVerdict pre_picked integration.
    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);
    const mask_a_data: [16]bool = @splat(false);
    const mask_sh = [_]c_int{16};
    const mask_a = mlx.mlx_array_new_data(&mask_a_data, &mask_sh, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_a);
    const mask_b = mlx.mlx_array_new_data(&mask_a_data, &mask_sh, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_b);

    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;

    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .argmax_only = true, .allow_suppress = true };
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.drafter_on = true;
    gen.drafter_diag = .off;
    gen.drafter_copy = false;
    gen.drafter_pending = false;
    gen.drafter_round_ends_at = null;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = drafter_rows.Policy.init(.{ .max = 3 }, 3);
    gen.drafter_copy_backoff = .{};
    gen.drafter_timing = .{ .draft_ms = 2.0, .plain_ms = 10.0, .step_ms = 3.0 };
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.opts = .{};
    gen.sampling = .{ .temperature = 0.0 };
    gen.top_logprobs = null;
    gen.eos_token_ids = &.{};
    gen.prompt_ids_owned = &.{};
    gen.drafter_masks = .empty;
    defer gen.drafter_masks.deinit(testing.allocator);
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    // `sampleVerdict` under the active penalty (case 2e) tallies into this counter.
    gen.seen_counter = .{};
    defer gen.seen_counter.deinit();
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.next_token_id = 5;
    gen.pending = null;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;

    // 2a. sampleVerdict accepts valid pre_picked and rejects invalid pre_picked.
    {
        const v = try R.sampleVerdict(&gen, picks_arr, &.{ 5, 6, 7 }, null);
        try testing.expectEqual(@as(u32, 2), v.accepted);
        try testing.expectEqual(@as(u32, 11), v.pending);
        gen.sampling.temperature = 0.5;
        try expectError(error.SpecDecodeUnsupported, R.sampleVerdict(&gen, picks_arr, &.{ 5, 6, 7 }, null));
        gen.sampling.temperature = 0.0;
    }

    // 2b. All gates satisfied (matching suppress_mask + allow_suppress=true): argmax_only stays true and pre_picked verdict commits.
    xfm.suppress_mask = mask_a;
    gen.sampling.suppress_mask = mask_a;
    State.return_pre_picked = true;
    State.mask_rows = false;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(State.last_verify_argmax);
        try testing.expect(gen.ctx.argmax_only);
        try testing.expectEqual(@as(u32, 11), gen.next_token_id);
    }

    // 2c. allow_suppress == false with active matching suppress_mask must disable argmax_only.
    State.return_pre_picked = false;
    gen.ctx.allow_suppress = false;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
        try testing.expect(gen.ctx.argmax_only);
    }
    gen.ctx.allow_suppress = true;

    // 2d. Mismatched suppress_mask handles must disable argmax_only.
    gen.sampling.suppress_mask = mask_b;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.sampling.suppress_mask = mask_a;

    // 2e. Active penalty must disable argmax_only.
    gen.sampling.repeat_penalty = 1.1;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.sampling.repeat_penalty = 1.0;

    // 2f. Non-greedy temperature must disable argmax_only.
    gen.sampling.temperature = 0.7;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.sampling.temperature = 0.0;

    // 2g. want_logprobs and top_logprobs must each disable argmax_only.
    gen.ctx.want_logprobs = true;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.ctx.want_logprobs = false;

    gen.top_logprobs = 5;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.top_logprobs = null;

    // 2h. call_force must disable argmax_only.
    var cf_dummy: decode_constraints.CallForce = undefined;
    gen.sampling.call_force = &cf_dummy;
    {
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.sampling.call_force = null;

    // 2i. Grammar constraint (both rows_masked == false and rows_masked == true) must disable argmax_only.
    const rp_mod = @import("text_chat.zig").reasoning_protocol;
    const tm_mod = @import("text_chat.zig").token_mask;
    const jg_mod = @import("text_chat.zig").json_grammar;
    var dummy_gram_storage: u64 = 0;
    var dummy_tb = try tm_mod.TokenBytes.init(testing.allocator, &.{}, null);
    defer dummy_tb.deinit();
    var dummy_mask_buf: [16]bool = @splat(true);
    const dummy_proto: rp_mod.Protocol = .{};
    var con_dummy: Constraint = .{
        .grammar = @as(*jg_mod.Grammar, @ptrCast(&dummy_gram_storage)),
        .token_bytes = dummy_tb.ptr,
        .mask_buf = &dummy_mask_buf,
        .proto = &dummy_proto,
        .pstate = .{ .phase = .reasoning },
        .row_masks = true,
    };
    gen.sampling.constraint = &con_dummy;
    for ([_]bool{ false, true }) |masked| {
        State.mask_rows = masked;
        gen.drafter_pending = false;
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expect(!State.last_verify_argmax);
    }
    gen.sampling.constraint = null;
    gen.drafter_pending = false;
}

test "drafter_round: blind-zone assist extends agreeing d1 and replaces uncertain d1 under backoff" {
    const State = struct {
        var exact_rows: usize = 16;
        var window: usize = default_drafter_window;
    };
    const StubAdapter = struct {
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_BLIND_ASSIST";
        pub const copy_narrow: usize = 8;

        pub fn draft(_: *Trunk, _: *Trunk.ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn verify(_: *Trunk, _: *Trunk.ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *Trunk.ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 64;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 5;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = State.exact_rows, .block = 5 };
        }
        pub fn drafterWindow(_: *Trunk) usize {
            return State.window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(testing.allocator);
    // Blind-zone site at index 0..17: 5-token prefix {10..14} + 12 continuation tokens {21..32} (p = 5).
    try prompt.appendSlice(testing.allocator, &.{ 10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 });
    for (0..4100) |i| try prompt.append(testing.allocator, @intCast(1000 + i));
    // In-window site near the tail: {40..44} + {51..58} (age <= 4096).
    try prompt.appendSlice(testing.allocator, &.{ 40, 41, 42, 43, 44, 51, 52, 53, 54, 55, 56, 57, 58 });

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.tok = &empty_tok;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.opts = .{};
    gen.spec_disabled_runtime = false;
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.prompt_ids_owned = prompt.items;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11, 12, 13 });
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    State.exact_rows = 16;
    State.window = default_drafter_window;

    // 1. Agreeing d1 in blind zone extends ids[1..] up to min(match.draft.len, 9, cap - 1).
    var ids: [17]u32 = @splat(0);
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const hi_conf = [_]f32{ 2.0, -3.0, -3.0, -3.0, -3.0 };
    const agree2 = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
    try testing.expect(agree2.assisted);
    try testing.expect(!agree2.replaced);
    try testing.expectEqual(@as(usize, 10), agree2.rows);
    try testing.expectEqual(@as(usize, 1), agree2.neural_drafts);
    try testing.expectEqualSlices(u32, &.{ 14, 21, 22, 23, 24, 25, 26, 27, 28, 29 }, ids[0..agree2.rows]);

    // 2. stage_rows == 3: neural_drafts counts only leading agreeing neural drafts (1 when d2 disagrees, 2 when d2 agrees).
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const agree3_div = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 3, 6, null, false);
    try testing.expect(agree3_div.assisted);
    try testing.expectEqual(@as(usize, 10), agree3_div.rows);
    try testing.expectEqual(@as(usize, 1), agree3_div.neural_drafts);

    ids[0..6].* = .{ 14, 21, 22, 99, 99, 99 };
    const agree3_same = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 3, 6, null, false);
    try testing.expect(agree3_same.assisted);
    try testing.expectEqual(@as(usize, 10), agree3_same.rows);
    try testing.expectEqual(@as(usize, 2), agree3_same.neural_drafts);

    // 3. Uncertain d1 (sigmoid(0.0) = 0.5 < 0.65) with suffix >= 5 replaces ids[1..] up to 8 drafts (9 rows).
    ids[0..6].* = .{ 14, 99, 99, 99, 99, 99 };
    const lo_conf = [_]f32{ 0.0, -3.0, -3.0, -3.0, -3.0 };
    const repl = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false);
    try testing.expect(repl.assisted);
    try testing.expect(repl.replaced);
    try testing.expectEqual(@as(usize, 9), repl.rows);
    try testing.expectEqual(@as(usize, 0), repl.neural_drafts);
    try testing.expectEqualSlices(u32, &.{ 14, 21, 22, 23, 24, 25, 26, 27, 28 }, ids[0..repl.rows]);

    // 4. Confident d1 disagreeing is NOT replaced.
    ids[0..6].* = .{ 14, 99, 99, 99, 99, 99 };
    const conf_disagree = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
    try testing.expect(!conf_disagree.assisted);
    try testing.expectEqual(@as(usize, 2), conf_disagree.rows);

    // 5. Backoff gating suppresses uncertain d1 replacement when backoff_skipped or owed > 0.
    ids[0..6].* = .{ 14, 99, 99, 99, 99, 99 };
    const skipped = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, true);
    try testing.expect(!skipped.assisted);

    gen.drafter_copy_backoff.owed = 1;
    const owed_skip = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false);
    try testing.expect(!owed_skip.assisted);
    try testing.expectEqual(@as(u32, 0), gen.drafter_copy_backoff.owed);
    const owed_clear = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false);
    try testing.expect(owed_clear.assisted and owed_clear.replaced);

    // 6. Suffix == 4 allows agreeing d1, but does NOT fire uncertain d1 replacement (requires suffix >= 5).
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 9990, 11, 12, 13 });
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const suf4_agree = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
    try testing.expect(suf4_agree.assisted and !suf4_agree.replaced);
    try testing.expectEqual(@as(usize, 10), suf4_agree.rows);

    ids[0..6].* = .{ 14, 99, 99, 99, 99, 99 };
    const suf4_uncertain = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false);
    try testing.expect(!suf4_uncertain.assisted);

    // 7. In-window match (age <= 4096) does NOT trigger either blind-zone assist arm.
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 9991, 40, 41, 42, 43 });
    ids[0..6].* = .{ 44, 51, 99, 99, 99, 99 };
    try testing.expect(!(try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false)).assisted);
    ids[0..6].* = .{ 44, 99, 99, 99, 99, 99 };
    try testing.expect(!(try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false)).assisted);

    // 8. Caps respected: exact_rows, rem_tokens, think_room, and drafter_copy = false.
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 9992, 10, 11, 12, 13 });
    State.exact_rows = 6;
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const cap_exact = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
    try testing.expectEqual(@as(usize, 6), cap_exact.rows);
    State.exact_rows = 16;

    gen.max_tokens = 5;
    gen.completion_tokens = 0;
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const cap_rem = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
    try testing.expectEqual(@as(usize, 5), cap_rem.rows);
    gen.max_tokens = 128;

    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    const cap_room = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, 4, false);
    try testing.expectEqual(@as(usize, 4), cap_room.rows);

    gen.drafter_copy = false;
    ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
    try testing.expect(!(try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false)).assisted);
}

test "drafter_round: blind-zone bridge extends rows=2 and rows=3 only past drafterWindow and respects caps" {
    const State = struct {
        var exact_rows: usize = 16;
        var window: ?usize = default_drafter_window;
    };
    const StubAdapter = struct {
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_BLIND_BRIDGE";
        pub const copy_narrow: usize = 8;

        pub fn draft(_: *Trunk, _: *Trunk.ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn verify(_: *Trunk, _: *Trunk.ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *Trunk.ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 64;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 5;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = State.exact_rows, .block = 5 };
        }
        pub fn drafterWindow(_: *const Trunk) ?usize {
            return State.window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(testing.allocator);
    // Blind-zone 4-gram {10, 11, 12, 13} followed by 11 continuation tokens {21..31} (p = 4).
    try prompt.appendSlice(testing.allocator, &.{ 10, 11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 });
    for (0..4100) |i| try prompt.append(testing.allocator, @intCast(1000 + i));
    // In-window 4-gram {40, 41, 42, 43} followed by {51..57} (age <= 4096).
    try prompt.appendSlice(testing.allocator, &.{ 40, 41, 42, 43, 51, 52, 53, 54, 55, 56, 57 });

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.tok = &empty_tok;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.opts = .{};
    gen.spec_disabled_runtime = false;
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.prompt_ids_owned = prompt.items;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{10});
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    State.exact_rows = 16;

    // 1. Blind-zone bridge fires on rows == 3 (cur_k = 3, suffix >= 4, age > 4096), capped at +6 extra rows.
    var ids: [17]u32 = @splat(0);
    ids[0..3].* = .{ 11, 12, 13 };
    const ext3 = try R.extendStage(&gen, testing.allocator, &ids, 3, 6);
    try testing.expectEqual(@as(usize, 9), ext3);
    try testing.expectEqualSlices(u32, &.{ 11, 12, 13, 21, 22, 23, 24, 25, 26 }, ids[0..ext3]);

    // Two committed tokens complete the four-token query for a two-row proposal.
    try gen.generated_ids.appendSlice(testing.allocator, &.{11});
    ids[0..2].* = .{ 12, 13 };
    const ext2 = try R.extendStage(&gen, testing.allocator, &ids, 2, 6);
    try testing.expectEqualSlices(u32, &.{ 12, 13, 21, 22, 23, 24, 25, 26 }, ids[0..ext2]);

    // 2. Blind-zone bridge caps total rows at min(12, cap) even when cap == 16 (rows == 8 -> +4 -> 12).
    ids[0..8].* = .{ 99, 98, 97, 96, 10, 11, 12, 13 };
    const ext8 = try R.extendStage(&gen, testing.allocator, &ids, 8, 9);
    try testing.expectEqual(@as(usize, 12), ext8);
    try testing.expectEqualSlices(u32, &.{ 21, 22, 23, 24 }, ids[8..ext8]);

    // 3. In-window match (age <= 4096) does NOT spuriously fire on rows == 3.
    try gen.generated_ids.appendSlice(testing.allocator, &.{40});
    ids[0..3].* = .{ 41, 42, 43 };
    try testing.expectEqual(@as(usize, 3), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));

    // 4. Bounds respected: exact_rows, rem_tokens, think_room, and drafter_copy = false.
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 9990, 10 });
    State.exact_rows = 8;
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 8), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    State.exact_rows = 16;

    gen.max_tokens = 5;
    gen.completion_tokens = 0;
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 5), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    // Only 1 extra token room (4 - 3 = 1 < 2): blind-zone bridge requires at least 2 draft tokens.
    gen.max_tokens = 4;
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 3), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    gen.max_tokens = 128;

    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 5), try R.extendStageWithRoom(&gen, testing.allocator, &ids, 3, 6, 5));

    gen.drafter_copy = false;
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 3), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    gen.drafter_copy = true;

    // 5. Opt-out: drafterWindow returning null (or omitted by arch) skips both blindZoneAssist and blind-zone bridging.
    State.window = null;
    defer State.window = default_drafter_window;
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 3), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    ids[0..6].* = .{ 13, 21, 99, 99, 99, 99 };
    const hi_conf = [_]f32{ 2.0, -3.0, -3.0, -3.0, -3.0 };
    try testing.expect(!(try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false)).assisted);

    const NoWindowAdapter = struct {
        pub const Draft = StubAdapter.Draft;
        pub const row_grammar = StubAdapter.row_grammar;
        pub const max_verify_rows = StubAdapter.max_verify_rows;
        pub const diag_env = StubAdapter.diag_env;
        pub const copy_narrow = StubAdapter.copy_narrow;
        pub const draft = StubAdapter.draft;
        pub const verify = StubAdapter.verify;
        pub const finish = StubAdapter.finish;
        pub const verdictStream = StubAdapter.verdictStream;
        pub const sampledDraws = StubAdapter.sampledDraws;
        pub const vocab = StubAdapter.vocab;
        pub const stageBlock = StubAdapter.stageBlock;
        pub const copyArm = StubAdapter.copyArm;
        pub const widthExact = StubAdapter.widthExact;
    };
    const RNoWin = Rounds(NoWindowAdapter);
    ids[0..3].* = .{ 11, 12, 13 };
    try testing.expectEqual(@as(usize, 3), try RNoWin.extendStage(&gen, testing.allocator, &ids, 3, 6));
    ids[0..6].* = .{ 13, 21, 99, 99, 99, 99 };
    try testing.expect(!(try RNoWin.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false)).assisted);
}

test "drafter_round: measuredRound blind-zone assist isolates calibration and updates copy backoff" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const BlindRoundAdapter = struct {
        pub const Draft = struct {
            ids: []u32,
            conf: []f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const max_verify_rows: u8 = 16;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_BLIND_ROUND";
        pub const copy_narrow: usize = 8;

        var ids_storage = [_]u32{ 14, 15, 29, 29, 29, 29 };
        var conf_storage = [_]f32{ 6.0, -6.0, -6.0, -6.0, -6.0 };
        var accept_all: bool = true;
        var last_verify_rows: usize = 0;
        var deltas: [max_verify_rows]f32 = @splat(0);

        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return .{ .ids = &ids_storage, .conf = &conf_storage };
        }
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, limit: ?u32, _: ?*RoundMeter) !Draft {
            const n_d: usize = @min(limit orelse 5, 5);
            return .{ .ids = ids_storage[0 .. n_d + 1], .conf = conf_storage[0..n_d] };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            last_verify_rows = ids.len;
            if (xfm.expert_stream) |engine| engine.bias_ctrl.rowDeltas(engine.cache_bias, deltas[0..ids.len]);
            const V: usize = 32;
            var logits_buf: [16 * V]f32 = @splat(-10.0);
            for (0..ids.len) |r| {
                const target: u32 = if (accept_all and r + 1 < ids.len) ids[r + 1] else 30;
                logits_buf[r * V + target] = 10.0;
            }
            const shape = [_]c_int{ 1, @intCast(ids.len), @intCast(V) };
            const raw = mlx.mlx_array_new_data(&logits_buf, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, stream: mlx.mlx_stream) mlx.mlx_stream {
            return stream;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 32;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 15;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = 16, .block = 15 };
        }
        pub fn drafterWindow(_: *const Trunk) usize {
            return default_drafter_window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(BlindRoundAdapter);

    // Prompt with blind-zone site {10..14} -> {15..25} followed by 4100 filler tokens in {0..3}.
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(testing.allocator);
    try prompt.appendSlice(testing.allocator, &.{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 });
    for (0..4100) |i| try prompt.append(testing.allocator, @intCast(i % 4));

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);
    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;

    const initGen = struct {
        fn build(
            xfm_p: *Trunk,
            cache_p: *@import("trunk.zig").KVCache,
            moe_p: *usize,
            tok_p: *@import("text_chat.zig").tokenizer.Tokenizer,
            prompt_ids: []u32,
        ) !Generator {
            var gen = stubGenerator();
            gen.xfm = xfm_p;
            gen.ctx = .{ .cache = cache_p, .moe_seq_offset = moe_p, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
            gen.tok = tok_p;
            gen.sampling = .{ .temperature = 0.0 };
            gen.top_logprobs = null;
            gen.opts = .{};
            gen.timer = io_util.Stopwatch.init(testing.io);
            gen.eos_token_ids = &.{};
            gen.prompt_ids_owned = prompt_ids;
            gen.generated_ids = .empty;
            try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11, 12, 13 });
            gen.step = 0;
            gen.completion_tokens = 0;
            gen.max_tokens = 64;
            gen.last_cache_clear_step = 0;
            gen.consecutive_pad = 0;
            gen.timeout_ns = 0;
            gen.stall = .{};
            gen.done = false;
            gen.finish_reason = "length";
            gen.stop_token = null;
            gen.next_token_id = 14;
            gen.pending = null;
            gen.work_epoch = 1;
            gen.drafter_on = true;
            gen.drafter_pending = false;
            gen.drafter_diag = .off;
            gen.drafter_copy = true;
            gen.drafter_copy_rows = null;
            gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
            gen.drafter_round_ends_at = null;
            gen.drafter_masks = .empty;
            gen.drafter_stats = .{};
            gen.verify_rows_hist = .{};
            gen.drafter_timing = .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 };
            gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 15, .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 });
            gen.spec_disabled_runtime = false;
            gen.spec_disable_reason = .none;
            gen.epoch_moved = false;
            gen.mtp_regime_clock = .{};
            gen.mtp_serial_clock = .{};
            gen.mtp_serial_warm = 0;
            gen.spec_round_prev_width = null;
            gen.spec_round_prev_width2 = null;
            gen.mtp_lookup = .{};
            return gen;
        }
    }.build;

    // 1. Agreeing d1 extends verify to 10 rows (1 + 9), calibrates only d1 (bin 10), leaves pruned bin 0 untouched.
    //    Under a cache bias the first copied row goes by how the last copies held, not by the pruned draft's confidence.
    {
        BlindRoundAdapter.ids_storage = .{ 14, 15, 29, 29, 29, 29 };
        BlindRoundAdapter.conf_storage = .{ 6.0, -6.0, -6.0, -6.0, -6.0 };
        BlindRoundAdapter.accept_all = true;
        BlindRoundAdapter.last_verify_rows = 0;
        var engine = @import("test_support.zig").testBiasedEngine(0.4);
        xfm.expert_stream = &engine;
        defer xfm.expert_stream = null;
        var gen = try initGen(&xfm, &cache, &moe_off, &empty_tok, prompt.items);
        defer gen.generated_ids.deinit(testing.allocator);
        defer gen.drafter_masks.deinit(testing.allocator);
        defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

        gen.drafter_policy.copy_accept = .{ .hits = 4, .trials = 8 };
        const seen0_before = gen.drafter_policy.calib.seen[0];
        const hit0_before = gen.drafter_policy.calib.hit[0];
        const hit10_before = gen.drafter_policy.calib.hit[10];
        const stage_ms_before = gen.drafter_copy_backoff.stage_ms_per_token;
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);

        try testing.expectEqual(@as(usize, 10), BlindRoundAdapter.last_verify_rows);
        const by_copies = @import("expert_bias/math.zig").rowShift(0.5, 1.0);
        try testing.expectApproxEqAbs(0.4 + by_copies, BlindRoundAdapter.deltas[1], 0.01);
        try testing.expectEqual(@as(u32, 9), res.accepted_tokens);
        try testing.expectEqual(seen0_before, gen.drafter_policy.calib.seen[0]);
        try testing.expectEqual(hit0_before, gen.drafter_policy.calib.hit[0]);
        try testing.expect(gen.drafter_policy.calib.hit[10] != hit10_before);
        try testing.expectEqual(@as(u8, 1), gen.drafter_policy.draft_rung);
        try testing.expectEqual(@as(u64, 0), gen.drafter_stats.copy_rounds);
        try testing.expectEqual(stage_ms_before, gen.drafter_copy_backoff.stage_ms_per_token);
    }

    // 1b. Epoch-moved blind-zone assist at rung 2 (B=8, 2 agreed neural drafts, 10 verified rows, 9 accepted)
    //     passes real rows/accepted into observeGroupedRound: calibrates d1/d2 and does not demote rung 2 -> 1.
    {
        BlindRoundAdapter.ids_storage = .{ 14, 15, 16, 29, 29, 29 };
        BlindRoundAdapter.conf_storage = .{ 6.0, 6.0, -6.0, -6.0, -6.0 };
        BlindRoundAdapter.accept_all = true;
        BlindRoundAdapter.last_verify_rows = 0;
        var gen = try initGen(&xfm, &cache, &moe_off, &empty_tok, prompt.items);
        defer gen.generated_ids.deinit(testing.allocator);
        defer gen.drafter_masks.deinit(testing.allocator);
        defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();
        gen.drafter_policy.draft_rung = 2;

        const hit10_before = gen.drafter_policy.calib.hit[10];
        const stage_ms_before = gen.drafter_copy_backoff.stage_ms_per_token;
        for (0..2) |k| {
            gen.generated_ids.clearRetainingCapacity();
            try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11, 12, 13 });
            gen.next_token_id = 14;
            gen.enterEpoch(@intCast(k + 2));
            const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
            defer testing.allocator.free(res.tokens);
            try testing.expectEqual(@as(usize, 10), BlindRoundAdapter.last_verify_rows);
            try testing.expectEqual(@as(u32, 9), res.accepted_tokens);
        }
        try testing.expectEqual(@as(u8, 2), gen.drafter_policy.draft_rung);
        try testing.expect(gen.drafter_policy.calib.hit[10] != hit10_before);
        try testing.expectEqual(stage_ms_before, gen.drafter_copy_backoff.stage_ms_per_token);
    }

    // 2. Uncertain d1 replace verifies 9 rows (1 + 8), leaves calib untouched, tracks copy stats, and backs off on miss.
    {
        BlindRoundAdapter.ids_storage = .{ 14, 29, 29, 29, 29, 29 };
        BlindRoundAdapter.conf_storage = .{ 0.0, -6.0, -6.0, -6.0, -6.0 };
        BlindRoundAdapter.accept_all = false;
        BlindRoundAdapter.last_verify_rows = 0;
        var gen = try initGen(&xfm, &cache, &moe_off, &empty_tok, prompt.items);
        defer gen.generated_ids.deinit(testing.allocator);
        defer gen.drafter_masks.deinit(testing.allocator);
        defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

        const calib_seen_before = gen.drafter_policy.calib.seen;
        const calib_hit_before = gen.drafter_policy.calib.hit;
        const held_before = gen.drafter_policy.copy_accept.probability(false);
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);

        try testing.expectEqual(@as(usize, 9), BlindRoundAdapter.last_verify_rows);
        try testing.expectEqual(@as(u32, 0), res.accepted_tokens);
        try testing.expect(gen.drafter_policy.copy_accept.probability(false) < held_before);
        try testing.expectEqual(calib_seen_before, gen.drafter_policy.calib.seen);
        try testing.expectEqual(calib_hit_before, gen.drafter_policy.calib.hit);
        try testing.expectEqual(@as(u64, 1), gen.drafter_stats.copy_rounds);
        try testing.expectEqual(@as(u64, 8), gen.drafter_stats.copy_drafted);
        try testing.expectEqual(@as(u64, 0), gen.drafter_stats.copy_accepted);
        try testing.expect(gen.drafter_copy_backoff.owed > 0);
    }

    // 3. Forced diagnostic width (.rows = 3) bypasses blind-zone assist.
    {
        BlindRoundAdapter.ids_storage = .{ 14, 15, 29, 29, 29, 29 };
        BlindRoundAdapter.conf_storage = .{ 6.0, -6.0, -6.0, -6.0, -6.0 };
        BlindRoundAdapter.accept_all = true;
        BlindRoundAdapter.last_verify_rows = 0;
        var gen = try initGen(&xfm, &cache, &moe_off, &empty_tok, prompt.items);
        defer gen.generated_ids.deinit(testing.allocator);
        defer gen.drafter_masks.deinit(testing.allocator);
        defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();
        gen.drafter_diag = .{ .rows = 3 };

        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expectEqual(@as(usize, 3), BlindRoundAdapter.last_verify_rows);
    }

    // 4. Copy round clamped to rows == 1 by round_ends_at counts as plain and leaves CopyBackoff untouched.
    {
        var copy_prompt: [42]u32 = undefined;
        for (0..32) |i| copy_prompt[i] = @intCast(i);
        for (0..10) |i| copy_prompt[32 + i] = @intCast(1 + i);
        BlindRoundAdapter.accept_all = false;
        BlindRoundAdapter.last_verify_rows = 0;
        var gen = try initGen(&xfm, &cache, &moe_off, &empty_tok, &copy_prompt);
        defer gen.generated_ids.deinit(testing.allocator);
        defer gen.drafter_masks.deinit(testing.allocator);
        defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();
        gen.generated_ids.clearRetainingCapacity();
        try gen.generated_ids.appendSlice(testing.allocator, copy_prompt[0..31]);
        gen.next_token_id = 31;
        gen.drafter_round_ends_at = 31;
        gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0, .kept = 4.0, .whole = 0 };

        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expectEqual(@as(usize, 1), BlindRoundAdapter.last_verify_rows);
        try testing.expectEqual(@as(u64, 1), gen.drafter_stats.plain);
        try testing.expectEqual(@as(u64, 0), gen.drafter_stats.copy_rounds);
        try testing.expectEqual(@as(u32, 0), gen.drafter_copy_backoff.whole);
        try testing.expectEqual(@as(f32, 4.0), gen.drafter_copy_backoff.kept);
        try testing.expectEqual(@as(u32, 0), gen.drafter_copy_backoff.owed);
    }
}

test "drafter_round: blind-zone assist and bridge clamp to narrowVerifyMax while suspended" {
    const core = @import("tensor/core.zig");
    try mlx.requireGpu();

    const State = struct {
        var narrow_cap: usize = 5;
    };
    const StubAdapter = struct {
        pub const max_verify_rows: u8 = 16;
        pub const copy_narrow: usize = 8;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_BLIND_SUSP";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *const @This()) void {}
        };
        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 64;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 5;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return .{ .exact_rows = 16, .block = 5 };
        }
        pub fn narrowVerifyMax(_: *Trunk) ?usize {
            return State.narrow_cap;
        }
        pub fn drafterWindow(_: *const Trunk) usize {
            return default_drafter_window;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StubAdapter);

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(testing.allocator);
    try prompt.appendSlice(testing.allocator, &.{ 10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 });
    for (0..4100) |i| try prompt.append(testing.allocator, @intCast(1000 + i));

    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();
    var xfm = @import("test_support.zig").testTrunk("");
    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.tok = &empty_tok;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_copy_backoff = .{ .stage_ms_per_token = 10.0 };
    gen.opts = .{};
    gen.spec_disabled_runtime = false;
    gen.completion_tokens = 0;
    gen.max_tokens = 128;
    gen.prompt_ids_owned = prompt.items;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11, 12, 13 });
    gen.mtp_lookup = .{};
    defer if (gen.mtp_lookup.idx) |*idx| idx.deinit();

    const hi_conf = [_]f32{ 2.0, -3.0, -3.0, -3.0, -3.0 };
    const lo_conf = [_]f32{ 0.0, -3.0, -3.0, -3.0, -3.0 };
    var ids: [17]u32 = @splat(0);

    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};
    try core.beginWide();
    var w_open = true;
    errdefer if (w_open) core.abortWide();
    {
        const saved = try core.suspendExecution();
        defer core.resumeExecution(saved);

        State.narrow_cap = 5;
        ids[0..6].* = .{ 14, 21, 99, 99, 99, 99 };
        const a5 = try R.blindZoneAssist(&gen, testing.allocator, &ids, &hi_conf, 2, 6, null, false);
        try testing.expect(a5.assisted);
        try testing.expectEqual(@as(usize, 5), a5.rows);

        ids[0..3].* = .{ 12, 13, 14 };
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 9990, 11 });
        try testing.expectEqual(@as(usize, 5), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));

        State.narrow_cap = 4;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 9991, 10, 11, 12, 13 });
        ids[0..6].* = .{ 14, 99, 99, 99, 99, 99 };
        const r4 = try R.blindZoneAssist(&gen, testing.allocator, &ids, &lo_conf, 2, 6, null, false);
        try testing.expect(r4.assisted and r4.replaced);
        try testing.expectEqual(@as(usize, 4), r4.rows);

        try gen.generated_ids.appendSlice(testing.allocator, &.{ 9992, 11 });
        ids[0..3].* = .{ 12, 13, 14 };
        try testing.expectEqual(@as(usize, 3), try R.extendStage(&gen, testing.allocator, &ids, 3, 6));
    }
    w_open = false;
    try core.endWide();
}

test "drafter_round: measuredRound stochastic rejection accepts 100% when Q == P and leaves greedy untouched" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const State = struct {
        var sampled_calls: usize = 0;
        var greedy_calls: usize = 0;
        var draft_row = [_]f32{ 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 };
        var target_row = [_]f32{ 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 };
        var bonus_row = [_]f32{ -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 10.0 };
    };
    State.sampled_calls = 0;
    State.greedy_calls = 0;

    const StochAdapter = struct {
        pub const max_verify_rows: u8 = 4;
        pub const copy_narrow: usize = 4;
        pub const diag_env = "SUSHI_TEST_DRAFTER_STOCH";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            gpa: std.mem.Allocator,
            ids: []u32,
            logits: []f32,
            conf: []f32,
            pub fn deinit(self: *Draft) void {
                self.gpa.free(self.ids);
                self.gpa.free(self.logits);
                self.gpa.free(self.conf);
            }
        };
        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, t1: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            State.greedy_calls += 1;
            const ids = try testing.allocator.dupe(u32, &.{ t1, 0, 0 });
            errdefer testing.allocator.free(ids);
            const conf = try testing.allocator.dupe(f32, &.{ 5.0, 5.0 });
            return .{ .gpa = testing.allocator, .ids = ids, .logits = &.{}, .conf = conf };
        }
        pub fn draftMeasuredSampled(
            _: *Trunk,
            _: *@import("trunk.zig").ForwardCtx,
            t1: u32,
            limit: ?u32,
            sampling: sampler.SamplingParams,
            draw_root: u64,
            draw_base: u64,
            _: ?*RoundMeter,
        ) !Draft {
            State.sampled_calls += 1;
            const b: usize = @min(@as(usize, 2), limit orelse 2);
            const V = State.draft_row.len;
            const ids = try testing.allocator.alloc(u32, 1 + b);
            errdefer testing.allocator.free(ids);
            const lg = try testing.allocator.alloc(f32, b * V);
            errdefer testing.allocator.free(lg);
            const conf = try testing.allocator.alloc(f32, b);
            errdefer testing.allocator.free(conf);
            ids[0] = t1;
            for (0..b) |k| {
                @memcpy(lg[k * V .. (k + 1) * V], &State.draft_row);
                ids[1 + k] = try spec_commit.sampleFromLogits(testing.allocator, &State.draft_row, null, sampling, draw_root, draw_base +% k);
                conf[k] = 5.0;
            }
            return .{ .gpa = testing.allocator, .ids = ids, .logits = lg, .conf = conf };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            const rows: usize = ids.len;
            const V = State.target_row.len;
            var data: [4 * 8]f32 = @splat(0);
            for (0..rows) |r| {
                const src = if (r + 1 < rows) &State.target_row else &State.bonus_row;
                @memcpy(data[r * V .. (r + 1) * V], src);
            }
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(V) };
            const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return State.target_row.len;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 2;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
        pub fn widthExact(_: *const Trunk) bool {
            return true;
        }
    };
    const R = Rounds(StochAdapter);

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);

    var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 64;

    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.drafter_on = true;
    gen.drafter_diag = .{ .rows = 3 };
    gen.drafter_copy = false;
    gen.drafter_pending = false;
    gen.drafter_round_ends_at = null;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = .{};
    gen.drafter_copy_backoff = .{};
    gen.drafter_timing = null;
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.opts = .{};
    gen.top_logprobs = null;
    gen.eos_token_ids = &.{};
    gen.prompt_ids_owned = &.{};
    gen.drafter_masks = .empty;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.completion_tokens = 0;
    gen.max_tokens = 256;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.next_token_id = 1;
    gen.pending = null;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp_regime_clock = .{};
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;

    // 1. Greedy (T == 0): never invokes stochastic drafting; stays on draftMeasured.
    gen.sampling = .{ .temperature = 0.0 };
    if (try R.measuredRound(&gen, testing.allocator, null)) |r| {
        defer testing.allocator.free(r.tokens);
        try testing.expectEqual(@as(u32, 2), r.accepted_tokens);
        try testing.expectEqual(@as(u32, 7), gen.next_token_id);
    }
    try testing.expectEqual(@as(usize, 1), State.greedy_calls);
    try testing.expectEqual(@as(usize, 0), State.sampled_calls);
    try testing.expectEqual(@as(u64, 0), gen.sampling.draw);

    // 2. Unseeded stochastic (T = 1.0, top_p = 0.95) with Q == P: 100% acceptance across 10 rounds,
    //    draw counter advances by accepted + 1 = 3 each round, bonus token 7 emitted every time.
    gen.sampling = .{ .temperature = 1.0, .top_p = 0.95, .draw_root = 0xCAFE_BABE, .draw = 10 };
    for (0..10) |round_i| {
        const res = (try R.measuredRound(&gen, testing.allocator, null)) orelse return error.TestUnexpectedResult;
        defer testing.allocator.free(res.tokens);
        try testing.expectEqual(@as(u32, 2), res.accepted_tokens);
        try testing.expectEqual(@as(usize, 3), res.tokens.len);
        try testing.expectEqual(@as(u32, 7), gen.next_token_id);
        try testing.expectEqual(@as(u64, 10 + (round_i + 1) * 3), gen.sampling.draw);
    }
    try testing.expectEqual(@as(usize, 10), State.sampled_calls);
    try testing.expectEqual(@as(usize, 1), State.greedy_calls);
}

test "drafter_round: resident drafter-round arches provide non-streamed SoloPolicy priors while streamed loads keep defaults" {
    const drafter_arch = @import("arch/drafter.zig");
    const arch_vtable = @import("arch/vtable.zig");
    const logit = struct {
        fn f(p: f32) f32 {
            return @log(p / (1.0 - p));
        }
    }.f;

    const conf = [_]f32{ logit(0.75), logit(0.55), logit(0.55), logit(0.55), logit(0.55) };
    for (arch_vtable.all()) |vt| {
        const uses_rounds = if (vt.drafter.head_kind) |hk| hk.blockDrafter() or vt.drafter.uses_drafter_rounds else false;
        if (uses_rounds) {
            var xfm: Trunk = undefined;
            xfm.arch = vt.tag;
            xfm.arch_state = .{};

            xfm.config = .{ .expert_resident = true };
            const priors = drafter_arch.soloCostPriors(&xfm) orelse return error.MissingResidentSoloPriors;
            try testing.expect(!priors.streamed);

            var res = drafter_rows.Policy.initWithPriors(.{}, 5, priors);
            res.observePlain(priors.plain_ms);
            const res_tail_before = res.calib_tail.seen;
            for (0..3) |_| res.observeRound(&conf, 4, 1, 1.5, priors.plain_ms + 1.5);
            try testing.expectEqual(@as(?u32, null), res.draftLimit());
            try testing.expect(!std.mem.eql(f32, &res_tail_before, &res.calib_tail.seen));

            // Non-NAX resident models with high step_ms (>= 5 ms, e.g. Flash 7.5 ms) must stay on resident gating.
            var slow_res = drafter_rows.Policy.initWithPriors(.{}, 5, .{ .plain_ms = 42.0, .step_ms = 7.5, .draft_ms = 4.5, .streamed = false });
            slow_res.observePlain(42.0);
            const slow_tail_before = slow_res.calib_tail.seen;
            for (0..3) |_| slow_res.observeRound(&conf, 4, 1, 4.5, 42.0 + 7.5);
            try testing.expect(!std.mem.eql(f32, &slow_tail_before, &slow_res.calib_tail.seen));
            for (0..3) |_| slow_res.observeRound(&conf, 4, 0, 4.5, 42.0 + 7.5);
            try testing.expectEqual(@as(?u32, null), slow_res.draftLimit());

            xfm.config = .{ .expert_resident = false };
            try testing.expectEqual(@as(?drafter_rows.CostPriors, null), drafter_arch.soloCostPriors(&xfm));

            var streamed = drafter_rows.Policy.initWithPriors(.{}, 5, null);
            const str_tail_before = streamed.calib_tail.seen;
            for (0..3) |_| streamed.observeRound(&conf, 4, 1, 6.0, 55.0);
            try testing.expectEqualSlices(f32, &str_tail_before, &streamed.calib_tail.seen);
            for (0..3) |_| streamed.observeRound(&conf, 4, 0, 6.0, 55.0);
            try testing.expect(streamed.draftLimit() != null);
        }
    }
}

test "drafter planner: resident loop priors scale with visits" {
    const arch_vtable = @import("arch/vtable.zig");
    for (arch_vtable.all()) |vt| {
        if (vt.drafter.test_loop_cost_priors) |f| try f().unwrap();
    }
}

test "splithunt repro: drafter_round roundRows bypasses serial 3-pad stop" {
    // Anchored to `proof/spec-commit/SpecCommitRollback.lean:third_pad_bypassed`.
    // #1107 fixed `mtp_round.zig` but missed `drafter_round.zig` (DSpark).
    const DummyAdapter = struct {
        pub const Draft = struct {
            ids: []const u32 = &.{},
            conf: []const f32 = &.{},
            pub fn deinit(_: *@This()) void {}
        };
        pub const copy_narrow: usize = 8;
        pub const row_grammar = struct {
            pub const View = struct {};
            pub fn maskFor(_: View, _: []bool) !enum { open, masked } {
                return .open;
            }
            pub fn plan(_: View, _: u32, _: []const u32, _: []bool, _: usize) !struct { rows: usize, masked: bool } {
                return .{ .rows = 1, .masked = false };
            }
        };
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            return .{};
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
            return s;
        }
        pub fn greedyIds(_: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 4;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
    };
    const R = Rounds(DummyAdapter);
    const eos = [_]u32{2};

    var gen = stubGenerator();
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.eos_token_ids = &eos;
    gen.completion_tokens = 0;
    gen.max_tokens = 10;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.next_token_id = 7;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.drafter_diag = .off;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = .{};
    gen.drafter_copy_backoff = .{};
    gen.drafter_pending = false;
    gen.epoch_moved = false;
    gen.end_point_armed = false;

    try testing.expect(!(try gen.checkStop()));
    try testing.expectEqual(@as(u32, 0), gen.consecutive_pad);

    // `roundRows` must cut before the 3rd consecutive pad (at most 3 rows: [7, 0, 0]), matching serial `tokenStops`.
    const ids = [_]u32{ 7, 0, 0, 0, 9 };
    try testing.expectEqual(@as(usize, 3), R.roundRows(&gen, &ids, ids.len));
}

test "splithunt repro: drafter_round commitVerdict misses consecutive_pad reset" {
    // Anchored to `proof/spec-commit/SpecCommitRollback.lean:missing_reset`.
    // Initial pads=1, anchor=0 (pads->2), accepted draft=[7], pending=0: draft 7 must reset `consecutive_pad` to 0
    // so the next `checkStop()` on pending `0` passes instead of prematurely stopping.
    const DummyAdapter = struct {
        pub const Draft = struct {
            ids: []const u32 = &.{},
            conf: []const f32 = &.{},
            pub fn deinit(_: *@This()) void {}
        };
        pub const copy_narrow: usize = 8;
        pub const row_grammar = struct {
            pub const View = struct {};
            pub fn maskFor(_: View, _: []bool) !enum { open, masked } {
                return .open;
            }
            pub fn plan(_: View, _: u32, _: []const u32, _: []bool, _: usize) !struct { rows: usize, masked: bool } {
                return .{ .rows = 1, .masked = false };
            }
        };
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            return .{};
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
            return s;
        }
        pub fn greedyIds(_: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 4;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
    };
    const R = Rounds(DummyAdapter);
    const eos = [_]u32{2};

    var gen = stubGenerator();
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.eos_token_ids = &eos;
    gen.completion_tokens = 0;
    gen.max_tokens = 10;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 1;
    gen.next_token_id = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.drafter_diag = .off;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = .{};
    gen.drafter_copy_backoff = .{};
    gen.drafter_pending = false;
    gen.epoch_moved = false;
    gen.end_point_armed = false;

    try testing.expect(!(try gen.checkStop()));
    try testing.expectEqual(@as(u32, 2), gen.consecutive_pad);

    const ids = [_]u32{ 0, 7 };
    const conf = [_]f32{0.9};
    const res = try R.commitVerdict(&gen, testing.allocator, &ids, &conf, .{ .accepted = 1, .pending = 0 }, 0, 0);
    defer testing.allocator.free(res.tokens);
    try testing.expectEqualSlices(u32, &.{ 0, 7 }, res.tokens);
    try testing.expectEqual(@as(u32, 0), gen.consecutive_pad);
    try testing.expect(!(try gen.checkStop()));
    try testing.expect(!gen.done);
}

test "drafter_round: roundRows carried-pad cut, EOS cut, and commitGroupedVerdict pad carry" {
    const DummyAdapter = struct {
        pub const Draft = struct {
            ids: []const u32 = &.{},
            conf: []const f32 = &.{},
            pub fn deinit(_: *@This()) void {}
        };
        pub const copy_narrow: usize = 8;
        pub const row_grammar = struct {
            pub const View = struct {};
            pub fn maskFor(_: View, _: []bool) !enum { open, masked } {
                return .open;
            }
            pub fn plan(_: View, _: u32, _: []const u32, _: []bool, _: usize) !struct { rows: usize, masked: bool } {
                return .{ .rows = 1, .masked = false };
            }
        };
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            return .{};
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
            return s;
        }
        pub fn greedyIds(_: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 16;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 4;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
    };
    const R = Rounds(DummyAdapter);
    const eos = [_]u32{2};

    var gen = stubGenerator();
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.eos_token_ids = &eos;
    gen.completion_tokens = 0;
    gen.max_tokens = 10;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.next_token_id = 7;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.drafter_diag = .off;
    gen.drafter_stats = .{};
    gen.verify_rows_hist = .{};
    gen.drafter_policy = .{};
    gen.drafter_copy_backoff = .{};
    gen.drafter_pending = false;
    gen.epoch_moved = false;
    gen.end_point_armed = false;

    // EOS row is preserved as the final row of the round (matching `rowsThroughAny`).
    try testing.expectEqual(@as(usize, 3), R.roundRows(&gen, &.{ 7, 8, 2, 9 }, 4));

    // Carried streak consecutive_pad=2 cuts immediately before draft 0 at index 1.
    gen.consecutive_pad = 2;
    try testing.expectEqual(@as(usize, 1), R.roundRows(&gen, &.{ 0, 0, 9 }, 3));
    // Non-pad draft resets the streak inside roundRows, then cuts before the 3rd pad after it.
    try testing.expectEqual(@as(usize, 4), R.roundRows(&gen, &.{ 0, 7, 0, 0, 0, 9 }, 6));

    // Committing [7, 0, 0] with pending 0 leaves consecutive_pad=2 so next checkStop stops on the 3rd pad.
    gen.consecutive_pad = 0;
    const res = try R.commitGroupedVerdict(&gen, testing.allocator, &.{ 7, 0, 0 }, &.{ 0.9, 0.9 }, .{ .accepted = 2, .pending = 0 }, 0, 0, .{});
    defer testing.allocator.free(res.tokens);
    try testing.expectEqual(@as(u32, 2), gen.consecutive_pad);
    try testing.expect(try gen.checkStop());
    try testing.expect(gen.done);
}

test "splithunt3: sampleRejectionVerdict GPU path with bfloat16/float16 logits and suppress_mask must not fail with SamplerDrawUnsupported" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    const DummyAdapter = struct {
        pub const Draft = struct {
            ids: []const u32 = &.{},
            conf: []const f32 = &.{},
            pub fn deinit(_: *@This()) void {}
        };
        pub const copy_narrow: usize = 4;
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32, _: ?u32, _: ?*RoundMeter) !Draft {
            return .{};
        }
        pub fn verify(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: []const u32) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn finish(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !void {}
        pub fn verdictStream(_: *const Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(_: sampler.SamplingParams, _: mlx.mlx_array, _: usize, _: mlx.mlx_stream) !mlx.mlx_array {
            return error.SpecDecodeUnsupported;
        }
        pub fn vocab(_: *const Trunk) usize {
            return 8;
        }
        pub fn stageBlock(_: *const Trunk) u32 {
            return 2;
        }
        pub fn copyArm(_: *const Trunk) ?CopyArm {
            return null;
        }
    };
    const R = Rounds(DummyAdapter);

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.s = s;
    _ = @import("arch/handle.zig").fixtureHandle(&xfm);

    const mask = try sampler.buildSuppressMask(&.{0}, 0, 8, s);
    defer _ = mlx.mlx_array_free(mask);

    var gen = stubGenerator();
    gen.xfm = &xfm;
    gen.sampling = .{
        .temperature = 0.8,
        .top_p = 0.95,
        .top_k = 4,
        .min_p = 0.0,
        .suppress_mask = mask,
        .draw_root = 0x1234,
        .draw = 0,
    };

    const row = [_]f32{ 50.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0 };
    var v_data: [3 * 8]f32 = undefined;
    var d_data: [2 * 8]f32 = undefined;
    for (0..3) |r| @memcpy(v_data[r * 8 ..][0..8], &row);
    for (0..2) |r| {
        @memcpy(d_data[r * 8 ..][0..8], &row);
        d_data[r * 8 + 0] = -std.math.inf(f32);
    }

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const v_f32 = mlx.mlx_array_new_data(&v_data, &[_]c_int{ 1, 3, 8 }, 3, .float32);
        defer _ = mlx.mlx_array_free(v_f32);
        var v_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_dt);
        try mlx.check(mlx.mlx_astype(&v_dt, v_f32, dt, s));

        const d_f32 = mlx.mlx_array_new_data(&d_data, &[_]c_int{ 2, 8 }, 2, .float32);
        defer _ = mlx.mlx_array_free(d_f32);
        var d_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_dt);
        try mlx.check(mlx.mlx_astype(&d_dt, d_f32, dt, s));

        const ids = [_]u32{ 1, 1, 1 };
        const verdict = try R.sampleRejectionVerdict(&gen, testing.allocator, v_dt, &ids, &.{}, d_dt, 8, 0x1234, 0);
        try testing.expect(verdict.pending != 0);
    }
}

test "drafter_round: survCutoff and verifyMaskTau preserve bit-exact greedy parity and bounded stochastic rejection" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const Harness = struct {
        var surv_tau: f32 = 0.0;
        var mask_tau: f32 = 0.0;
        var last_verify_rows: usize = 0;
        var last_mask_exact: usize = 0;
        var active_mask_exact: usize = 0;
        var begin_mask_calls: usize = 0;
        var end_mask_calls: usize = 0;
        // Deterministic target sequence: 10 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7
        // Drafts from t1=0: [0, 1, 2, 3, 4, 5] with confidence logits:
        //   d0 (tok 1): +3.0 (~0.95), d1 (tok 2): +3.0 (~0.95),
        //   d2 (tok 3): -3.0 (~0.047 -> cum surv ~0.043 < 0.12), d3: -3.0, d4: -3.0
        var corrupt_masked_tail: bool = false;
        var target_seq = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 0 };
        var pos: usize = 0;
        var engine: ?*@import("expert_stream_types.zig").Engine = null;
        var first_deltas: ?[3]f32 = null;

        fn reset() void {
            surv_tau = 0.0;
            mask_tau = 0.0;
            last_verify_rows = 0;
            last_mask_exact = 0;
            active_mask_exact = 0;
            begin_mask_calls = 0;
            end_mask_calls = 0;
            corrupt_masked_tail = false;
            pos = 0;
            first_deltas = null;
        }
    };

    const MaskAdapter = struct {
        pub const max_verify_rows: u8 = 6;
        pub const copy_narrow: usize = 6;
        pub const diag_env = "SUSHI_TEST_DRAFTER_MASK";
        pub const row_grammar = @import("text_chat.zig").row_grammar;
        pub const Draft = struct {
            gpa: std.mem.Allocator,
            ids: []u32,
            logits: []f32,
            conf: []f32,
            pub fn deinit(self: *Draft) void {
                self.gpa.free(self.ids);
                self.gpa.free(self.logits);
                self.gpa.free(self.conf);
            }
        };
        pub fn survCutoff() f32 {
            return Harness.surv_tau;
        }
        pub fn verifyMaskTau() f32 {
            return Harness.mask_tau;
        }
        pub fn beginVerifyMask(_: *Trunk, exact_rows: usize) void {
            Harness.begin_mask_calls += 1;
            Harness.active_mask_exact = exact_rows;
            Harness.last_mask_exact = exact_rows;
        }
        pub fn endVerifyMask(_: *Trunk) void {
            Harness.end_mask_calls += 1;
            Harness.active_mask_exact = 0;
        }
        pub fn draft(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, _: u32) !Draft {
            return error.SpecDecodeUnsupported;
        }
        pub fn draftMeasured(_: *Trunk, _: *@import("trunk.zig").ForwardCtx, t1: u32, limit: ?u32, _: ?*RoundMeter) !Draft {
            const b: usize = @min(@as(usize, 5), limit orelse 5);
            const ids = try testing.allocator.alloc(u32, 1 + b);
            errdefer testing.allocator.free(ids);
            const conf = try testing.allocator.alloc(f32, b);
            errdefer testing.allocator.free(conf);
            ids[0] = t1;
            for (0..b) |k| {
                ids[1 + k] = Harness.target_seq[(Harness.pos + k) % Harness.target_seq.len];
                conf[k] = if (k < 2) 3.0 else -3.0;
            }
            return .{ .gpa = testing.allocator, .ids = ids, .logits = &.{}, .conf = conf };
        }
        pub fn draftMeasuredSampled(
            _: *Trunk,
            _: *@import("trunk.zig").ForwardCtx,
            t1: u32,
            limit: ?u32,
            sampling: sampler.SamplingParams,
            draw_root: u64,
            draw_base: u64,
            _: ?*RoundMeter,
        ) !Draft {
            const b: usize = @min(@as(usize, 5), limit orelse 5);
            const V: usize = 8;
            const ids = try testing.allocator.alloc(u32, 1 + b);
            errdefer testing.allocator.free(ids);
            const lg = try testing.allocator.alloc(f32, b * V);
            errdefer testing.allocator.free(lg);
            const conf = try testing.allocator.alloc(f32, b);
            errdefer testing.allocator.free(conf);
            ids[0] = t1;
            const row_lg = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            for (0..b) |k| {
                @memcpy(lg[k * V .. (k + 1) * V], &row_lg);
                ids[1 + k] = try spec_commit.sampleFromLogits(testing.allocator, &row_lg, null, sampling, draw_root, draw_base +% k);
                conf[k] = if (k < 2) 3.0 else -3.0;
            }
            return .{ .gpa = testing.allocator, .ids = ids, .logits = lg, .conf = conf };
        }
        pub fn verify(xfm: *Trunk, _: *@import("trunk.zig").ForwardCtx, ids: []const u32) !mlx.mlx_array {
            Harness.last_verify_rows = ids.len;
            const rows: usize = ids.len;
            if (xfm.expert_stream) |engine| if (rows == 3 and Harness.first_deltas == null) {
                Harness.first_deltas = @as([3]f32, @splat(0));
                engine.bias_ctrl.rowDeltas(engine.cache_bias, &Harness.first_deltas.?);
            };
            const V: usize = 8;
            var data: [6 * 8]f32 = @splat(-10.0);
            for (0..rows) |r| {
                const is_masked = Harness.active_mask_exact > 0 and r >= Harness.active_mask_exact;
                if (is_masked and Harness.corrupt_masked_tail) {
                    // Intentionally put huge logit on the draft token (or bogus token 7) to prove masked rows can NEVER be accepted!
                    const bogus: usize = if (r + 1 < rows) ids[r + 1] else 7;
                    data[r * V + bogus] = 20.0;
                } else {
                    const tok = Harness.target_seq[(Harness.pos + r) % Harness.target_seq.len];
                    data[r * V + tok] = 10.0;
                }
            }
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(V) };
            const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .float32, xfm.s));
            return out;
        }
        pub fn finish(_: *Trunk, ctx: *@import("trunk.zig").ForwardCtx, accepted: usize) !void {
            Harness.pos += accepted + 1;
            ctx.cache.step += accepted + 1;
        }
        pub fn verdictStream(_: *Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, st: mlx.mlx_stream) !mlx.mlx_array {
            _ = sampling;
            _ = logits;
            var draws: [6]i32 = @splat(0);
            const raw = mlx.mlx_array_new_data(&draws, &[_]c_int{@intCast(rows)}, 1, .int32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, .int32, st));
            return out;
        }
        pub fn vocab(_: *Trunk) usize {
            return 8;
        }
        pub fn stageBlock(_: *Trunk) u32 {
            return 5;
        }
        pub fn copyArm(_: *Trunk) ?CopyArm {
            return null;
        }
        pub fn widthExact(_: *Trunk) bool {
            return true;
        }
    };

    const R = Rounds(MaskAdapter);

    // Helper to run 5 generated tokens of greedy decode under a given (surv_tau, mask_tau, diag) config.
    const runGreedy = struct {
        fn go(st: mlx.mlx_stream, s_tau: f32, m_tau: f32, diag: drafter_rows.Diag, corrupt_tail: bool) !struct {
            emitted: [8]u32,
            len: usize,
            first_verify_rows: usize,
            first_mask_exact: usize,
            begin_calls: usize,
            end_calls: usize,
        } {
            Harness.reset();
            Harness.surv_tau = s_tau;
            Harness.mask_tau = m_tau;
            Harness.corrupt_masked_tail = corrupt_tail;

            var xfm = @import("test_support.zig").testTrunk("");
            xfm.s = st;
            xfm.expert_stream = Harness.engine;
            _ = @import("arch/handle.zig").fixtureHandle(&xfm);
            var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
            defer cache.deinit();
            var moe_off: usize = 64;
            var gen = Generator.initForTest(&xfm, .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null }, &.{}, testing.io);
            defer gen.deinit(testing.allocator);
            gen.drafter_on = true;
            gen.drafter_copy = false;
            gen.drafter_diag = diag;
            gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 0.5, .draft_ms = 2.0, .streamed = false });
            gen.sampling = .{ .temperature = 0.0, .seed = null };
            gen.max_tokens = 6;
            gen.next_token_id = 0;

            var emitted: [8]u32 = @splat(0);
            var len: usize = 0;
            var first_vr: usize = 0;
            var first_me: usize = 0;
            var round: usize = 0;
            while (!gen.done and round < 6) : (round += 1) {
                const res = (try R.measuredRound(&gen, testing.allocator, null)) orelse break;
                defer testing.allocator.free(res.tokens);
                if (round == 0) {
                    first_vr = Harness.last_verify_rows;
                    first_me = Harness.last_mask_exact;
                }
                for (res.tokens) |tok| {
                    if (len < emitted.len) {
                        emitted[len] = tok;
                        len += 1;
                    }
                }
            }
            return .{
                .emitted = emitted,
                .len = len,
                .first_verify_rows = first_vr,
                .first_mask_exact = first_me,
                .begin_calls = Harness.begin_mask_calls,
                .end_calls = Harness.end_mask_calls,
            };
        }
    }.go;

    // 1. Baseline greedy (no cutoff, no mask, forced 6 rows).
    const base = try runGreedy(s, 0.0, 0.0, .{ .rows = 6 }, false);
    try testing.expectEqual(@as(usize, 6), base.first_verify_rows);
    try testing.expectEqual(@as(usize, 0), base.begin_calls);

    // 2. Option 1 (survCutoff = 0.12): dynamically truncates verify to 3 rows (t1 + 2 high-conf drafts) BEFORE verify
    //    and produces bit-exact greedy token parity with baseline!
    const opt1 = try runGreedy(s, 0.12, 0.0, .off, false);
    try testing.expectEqual(@as(usize, 3), opt1.first_verify_rows);
    try testing.expectEqual(@as(usize, 0), opt1.begin_calls);
    try testing.expectEqualSlices(u32, base.emitted[0..base.len], opt1.emitted[0..opt1.len]);

    //    Under a cache bias those rows carry their drafts' confidence, the last one the cut draft's, for that verify only.
    {
        var engine = @import("test_support.zig").testBiasedEngine(0.4);
        Harness.engine = &engine;
        defer Harness.engine = null;
        _ = try runGreedy(s, 0.12, 0.0, .off, false);
        const d = Harness.first_deltas.?;
        try testing.expect(d[0] > 0.4 and d[1] > d[0] and d[2] < 0.4);
        try testing.expectEqual(@as(usize, 0), engine.bias_ctrl.rows_armed);
    }

    // 3. Option 2 (verifyMaskTau = 0.12 on fixed 6-row verify with CORRUPTED masked tail logits):
    //    arms mask at exact_rows=3, disarms cleanly (begin==end), NEVER accepts corrupted tail rows,
    //    and preserves bit-exact greedy token parity with baseline!
    const opt2 = try runGreedy(s, 0.0, 0.12, .{ .rows = 6 }, true);
    try testing.expectEqual(@as(usize, 6), opt2.first_verify_rows);
    try testing.expectEqual(@as(usize, 3), opt2.first_mask_exact);
    try testing.expect(opt2.begin_calls > 0 and opt2.begin_calls == opt2.end_calls);
    try testing.expectEqualSlices(u32, base.emitted[0..base.len], opt2.emitted[0..opt2.len]);

    // 4. Stochastic rejection sampling (T=1.0) under Option 2 with corrupted tail logits:
    //    bounds accepted <= exact_rows - 1 = 2 and never samples from corrupted masked rows!
    {
        Harness.reset();
        Harness.mask_tau = 0.12;
        Harness.corrupt_masked_tail = true;
        var xfm = @import("test_support.zig").testTrunk("");
        xfm.s = s;
        _ = @import("arch/handle.zig").fixtureHandle(&xfm);
        var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
        defer cache.deinit();
        var moe_off: usize = 64;
        var gen = Generator.initForTest(&xfm, .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null }, &.{}, testing.io);
        defer gen.deinit(testing.allocator);
        gen.drafter_on = true;
        gen.drafter_copy = false;
        gen.drafter_diag = .{ .rows = 6 };
        gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 0.5, .draft_ms = 2.0, .streamed = false });
        gen.sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .seed = 42, .draw_root = 0xCAFE };
        gen.max_tokens = 16;
        gen.next_token_id = 0;

        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expectEqual(@as(usize, 6), Harness.last_verify_rows);
        try testing.expectEqual(@as(usize, 3), Harness.last_mask_exact);
        try testing.expectEqual(Harness.begin_mask_calls, Harness.end_mask_calls);
        // Must NEVER accept beyond exact_rows - 1 = 2, even with corrupted tail logits!
        try testing.expect(res.accepted_tokens <= 2);
        // Pending bonus/residual token must come from valid unmasked target rows (1, 2, or 3), never bogus token 7!
        try testing.expect(gen.next_token_id != 7);
    }

    // 5. All-masked edge case (`exact_rows == 1`, mask_tau = 0.99 > first draft survival):
    //    greedy preserves baseline parity; stochastic rejection accepts 0 drafts, advances draw by 1, and never picks 7.
    {
        const opt2_one = try runGreedy(s, 0.0, 0.99, .{ .rows = 6 }, true);
        try testing.expectEqual(@as(usize, 6), opt2_one.first_verify_rows);
        try testing.expectEqual(@as(usize, 1), opt2_one.first_mask_exact);
        try testing.expect(opt2_one.begin_calls > 0 and opt2_one.begin_calls == opt2_one.end_calls);
        try testing.expectEqualSlices(u32, base.emitted[0..base.len], opt2_one.emitted[0..opt2_one.len]);

        Harness.reset();
        Harness.mask_tau = 0.99;
        Harness.corrupt_masked_tail = true;
        var xfm = @import("test_support.zig").testTrunk("");
        xfm.s = s;
        _ = @import("arch/handle.zig").fixtureHandle(&xfm);
        var cache = try @import("trunk.zig").KVCache.init(testing.allocator, 0);
        defer cache.deinit();
        var moe_off: usize = 64;
        var gen = Generator.initForTest(&xfm, .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null }, &.{}, testing.io);
        defer gen.deinit(testing.allocator);
        gen.drafter_on = true;
        gen.drafter_copy = false;
        gen.drafter_diag = .{ .rows = 6 };
        gen.drafter_policy = drafter_rows.Policy.initWithPriors(.{}, 5, .{ .plain_ms = 16.0, .step_ms = 0.5, .draft_ms = 2.0, .streamed = false });
        gen.sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .seed = 42, .draw_root = 0xCAFE };
        gen.max_tokens = 16;
        gen.next_token_id = 0;

        const draw_before = gen.sampling.draw;
        const res = (try R.measuredRound(&gen, testing.allocator, null)).?;
        defer testing.allocator.free(res.tokens);
        try testing.expectEqual(@as(usize, 6), Harness.last_verify_rows);
        try testing.expectEqual(@as(usize, 1), Harness.last_mask_exact);
        try testing.expectEqual(Harness.begin_mask_calls, Harness.end_mask_calls);
        try testing.expectEqual(@as(usize, 0), res.accepted_tokens);
        try testing.expectEqual(draw_before + 1, gen.sampling.draw);
        try testing.expect(gen.next_token_id != 7);
    }
}

test "drafter_round: drafterFixedRows locks greedy-equivalent filters (top_p<=1e-4, top_k=1, min_p>=1.0) and seeded requests on non-width-exact layouts" {
    const t = std.testing;
    const Stub = struct {
        pub const max_verify_rows: u8 = 8;
        pub const copy_narrow: usize = 7;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_DRAFTER_ROWS";
    };
    const R = Rounds(Stub);
    const range: drafter_rows.Range = .{ .min_rows = 2, .max_rows = 8 };

    // On a non-width-exact layout (exact_rows=false, layout_exact=false), greedy, seeded, AND
    // unseeded greedy-equivalent filters (top_p=1e-6, top_p=0.0, top_k=1, min_p=1.0) lock to fixed width 3.
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 0.0 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .seed = 42 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 1e-6 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 0.0 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 1e-4 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .top_k = 1 }, range, false, false));
    try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(.{ .temperature = 1.0, .min_p = 1.0 }, range, false, false));

    // Unseeded genuinely stochastic requests keep adaptive widths (`null`) even on non-width-exact layouts.
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0.0 }, range, false, false));
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 1e-3 }, range, false, false));

    // On a width-exact Cooler layout (exact_rows=true, layout_exact=true), all remain adaptive (`null`).
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 0.0 }, range, true, true));
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 1.0, .top_p = 1e-6 }, range, true, true));
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 1.0, .top_k = 1 }, range, true, true));
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(.{ .temperature = 1.0, .min_p = 1.0 }, range, true, true));
}

test "drafter_round: resolveBurstArm enforces strict exactness on T=0/seeded/greedy-equivalent and unlocks wide verify on resident sampled" {
    const t = std.testing;
    const sampled: sampler.SamplingParams = .{ .temperature = 0.8 };
    const greedy: sampler.SamplingParams = .{ .temperature = 0.0 };
    const seeded: sampler.SamplingParams = .{ .temperature = 0.8, .seed = 99 };
    const topk1: sampler.SamplingParams = .{ .temperature = 0.8, .top_k = 1 };
    const topp0: sampler.SamplingParams = .{ .temperature = 0.8, .top_p = 1e-5 };
    const minp1: sampler.SamplingParams = .{ .temperature = 0.8, .min_p = 1.0 };

    // Width-exact arch (DSv4.1): resident sampled widens to 64; T=0/seeded/greedy-equivalent & streamed cap at exact_rows (16).
    const ds_res_s = resolveBurstArm(sampled, true, true, 16, 64, 5).?;
    try t.expectEqual(@as(usize, 64), ds_res_s.max_rows);
    try t.expectEqual(@as(usize, 16), ds_res_s.exact_rows);
    try t.expect(ds_res_s.resident);
    for ([_]sampler.SamplingParams{ greedy, seeded, topk1, topp0, minp1 }) |det| {
        const arm = resolveBurstArm(det, true, true, 16, 64, 5).?;
        try t.expectEqual(@as(usize, 16), arm.max_rows);
    }
    const ds_stream = resolveBurstArm(sampled, true, false, 16, 64, 5).?;
    try t.expect(!ds_stream.resident);
    try t.expectEqual(@as(usize, 16), ds_stream.max_rows);

    // Non-width-exact arch (Hy4.1): resident sampled widens to 64; T=0/seeded/greedy-equivalent MUST return null.
    const hy_res_s = resolveBurstArm(sampled, false, true, 8, 64, 7).?;
    try t.expectEqual(@as(usize, 64), hy_res_s.max_rows);
    try t.expectEqual(@as(usize, 8), hy_res_s.exact_rows);
    try t.expect(hy_res_s.resident);
    for ([_]sampler.SamplingParams{ greedy, seeded, topk1, topp0, minp1 }) |det| {
        try t.expectEqual(@as(?BurstArm, null), resolveBurstArm(det, false, true, 8, 64, 7));
    }
    const hy_stream = resolveBurstArm(sampled, false, false, 8, 64, 7).?;
    try t.expect(!hy_stream.resident);
    try t.expectEqual(@as(usize, 8), hy_stream.max_rows);

    // Wide ceiling clamps strictly to burst_wide_rows_max (64).
    try t.expectEqual(burst_wide_rows_max, resolveBurstArm(sampled, false, true, 8, 128, 7).?.max_rows);
}

test "drafter_round: burstArm engages on unseeded sampled requests even when widthExact is false and copyArm is null" {
    const t = std.testing;
    const StubNonExact = struct {
        pub const max_verify_rows: u8 = 8;
        pub const copy_narrow: usize = 7;
        pub const diag_env: [:0]const u8 = "SUSHI_TEST_NONEXACT_BURST_ROWS";
        pub const Draft = struct {
            ids: []const u32,
            conf: []const f32,
            pub fn deinit(_: *@This()) void {}
        };
        pub const row_grammar = @import("text_chat.zig").row_grammar;

        pub fn widthExact(_: *Trunk) bool {
            return false;
        }
        pub fn copyArm(_: *Trunk) ?CopyArm {
            return null;
        }
        pub fn burstArm(_: *Trunk, sampling: sampler.SamplingParams) ?BurstArm {
            return resolveBurstArm(sampling, false, true, 8, 64, 7);
        }
        pub fn stageBlock(_: *Trunk) u32 {
            return 7;
        }
        pub fn vocab(_: *Trunk) usize {
            return 256;
        }
    };
    const R = Rounds(StubNonExact);

    // Verify adaptive / fixed_rows + burstArm contract directly (pure CPU, no Metal needed).
    const range: drafter_rows.Range = .{ .min_rows = 1, .max_rows = 8 };
    const sampled: sampler.SamplingParams = .{ .temperature = 0.8 };
    const greedy: sampler.SamplingParams = .{ .temperature = 0.0 };
    const seeded: sampler.SamplingParams = .{ .temperature = 0.8, .seed = 42 };
    const topk1: sampler.SamplingParams = .{ .temperature = 0.8, .top_k = 1 };

    var xfm = @import("test_support.zig").testTrunk("");
    try t.expect(!StubNonExact.widthExact(&xfm));
    try t.expectEqual(@as(?CopyArm, null), StubNonExact.copyArm(&xfm));

    // Unseeded sampled: adaptive (`fixed_rows == null`) AND `burstArm` engages up to 64 rows.
    try t.expectEqual(@as(?usize, null), R.drafterFixedRows(sampled, range, false, false));
    const sampled_arm = StubNonExact.burstArm(&xfm, sampled).?;
    try t.expectEqual(@as(usize, 64), sampled_arm.max_rows);
    try t.expect(sampled_arm.resident);

    // Build a generator with a repeating prompt so drafterBurstDrafts proposes wide drafts on sampled.
    var empty_tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(t.allocator);
    defer empty_tok.deinit();
    var cache = try @import("trunk.zig").KVCache.init(t.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;
    var gen = Generator.initForTest(&xfm, .{ .cache = &cache, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null }, &.{}, t.io);
    defer gen.deinit(t.allocator);
    gen.tok = &empty_tok;
    gen.drafter_on = true;
    gen.drafter_copy = true;
    gen.max_tokens = 128;
    // Prompt containing a 40-token sequence followed by its 8-token prefix so matchBurst locks and proposes > 8 drafts.
    var prompt: [48]u32 = undefined;
    for (0..40) |i| prompt[i] = @intCast(10 + i);
    for (0..8) |i| prompt[40 + i] = @intCast(10 + i);
    gen.prompt_ids_owned = &prompt;
    var drafts_buf: [63]u32 = undefined;

    gen.sampling = sampled;
    const br = (try R.drafterBurstDraftsForTest(&gen, t.allocator, 18, &drafts_buf, null)).?;
    try t.expect(br.drafts > 8);
    try t.expectEqual(@as(usize, 63), br.cap);

    // Greedy T=0, seeded, and greedy-equivalent: locked to fixed_rows (3) AND burstArm returns null.
    for ([_]sampler.SamplingParams{ greedy, seeded, topk1 }) |det| {
        try t.expectEqual(@as(?usize, 3), R.drafterFixedRows(det, range, false, false));
        try t.expectEqual(@as(?BurstArm, null), StubNonExact.burstArm(&xfm, det));
        gen.sampling = det;
        try t.expectEqual(@as(?usize, null), if (try R.drafterBurstDraftsForTest(&gen, t.allocator, 18, &drafts_buf, null)) |x| x.drafts else null);
    }
}
