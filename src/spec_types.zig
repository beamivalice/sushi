//! Types the speculative-decoding files share, so the generator, the round, the policy and the drafters need not
//! form mutual import cycles (`generate.zig` / `mtp_policy.zig` / `mtp_round.zig` / `arch/drafter.zig`).
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const mlx = @import("tensor.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const mtp_types = @import("mtp_types.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_kind = @import("spec_kind.zig");
const spec_core = @import("spec/types.zig");

/// A head's last healthy acceptance surface; it dies with the head, so a seed never crosses models.
pub const EvSeed = struct { accept: [depth_bounds.default_max_depth]f32, m_lo: u32 };

/// Optional local-window cap on an MTP head's committed history (e.g. RAM-only MTP under SSD KV offload):
/// `prompt_prime` prompt tail rows kept during prefill, `max_tokens` ceiling before resetting the head window.
pub const LocalHistoryWindow = struct {
    prompt_prime: usize = 0,
    max_tokens: usize,
};

pub const SpecParadigm = spec_kind.SpecParadigm;
pub const SpecDisableReason = spec_kind.SpecDisableReason;
pub const SpecRoundOpts = spec_kind.SpecRoundOpts;
pub const RoundOpts = spec_kind.SpecRoundOpts;
pub const Kind = spec_kind.Kind;
pub const MtpCostSurface = spec_kind.MtpCostSurface;
pub const ResumeOutcome = spec_kind.ResumeOutcome;

/// What a decode step leaves for the next one. `logits` are for the position after the last token in the cache;
/// `token`, when set, is that last token, sampled lazily and forwarded but not yet emitted. A step takes the whole
/// value and stores a new one only once its forward succeeded, so a failed step leaves one owner of every handle.
pub const Pending = struct {
    logits: mlx.mlx_array,
    token: ?mlx.mlx_array = null,

    pub fn deinit(self: Pending) void {
        _ = mlx.mlx_array_free(self.logits);
        if (self.token) |t| _ = mlx.mlx_array_free(t);
    }
};

/// A scalar in the array's own dtype, so a masked bf16 block is not widened to
/// f32 by its own `-inf`.
fn scalarLike(v: f32, like: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = try mlx.newFloat(v);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, mlx.mlx_array_dtype(like), s));
    return out;
}

/// A greedy spec-verify argmax whose entries are COMMITTED as next tokens.
/// `verifyArgmax` is its only constructor and every commit site takes this type,
/// so a raw `mlx_argmax_axis` cannot reach a commit without the reserved-id mask.
pub const CommittedArgmax = struct {
    arr: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *CommittedArgmax) void {
        if (self.arr.ctx != null) _ = mlx.mlx_array_free(self.arr);
        self.arr = .{ .ctx = null };
    }

    pub fn present(self: CommittedArgmax) bool {
        return self.arr.ctx != null;
    }

    /// The lazy handle, for an eval vector or a forced eval - never for a commit.
    pub fn lazy(self: CommittedArgmax) mlx.mlx_array {
        return self.arr;
    }

    /// The realized ids, `vocab` wide, as a readback that steers no shape (`mlx.hostResult`); the caller must have
    /// evaluated `lazy()` first.
    pub fn result(self: CommittedArgmax, len: usize, vocab: u32) ![]const i32 {
        return (try mlx.hostResult(i32, self.arr, vocab))[0..len];
    }

    /// The realized ids; the caller must have evaluated `lazy()` first.
    pub fn ids(self: CommittedArgmax, len: usize) ![]const i32 {
        const data = mlx.mlx_array_data_int32(self.arr) orelse return error.TensorArrayDataNull;
        return data[0..len];
    }
};

/// The greedy spec-verify argmax, over the reserved-id mask when the model has
/// one. The sampled verify filters through `applySuppressMask` and the rerank
/// draft select takes the mask, so without this the greedy verify was the one
/// path that could commit a flagged special or a padding row past the defined
/// vocabulary — ids the serial sampler can never draw.
pub fn verifyArgmax(logits: mlx.mlx_array, mask: ?mlx.mlx_array, s: mlx.mlx_stream) !CommittedArgmax {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    var not_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(not_nan);
    try mlx.check(mlx.mlx_equal(&not_nan, logits, logits, s));
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try mlx.check(mlx.mlx_where(&clean, not_nan, logits, neg_inf, s));
    if (mask) |m| {
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        try mlx.check(mlx.mlx_where(&masked, m, neg_inf, clean, s));
        try mlx.check(mlx.mlx_argmax_axis(&out, masked, 2, false, s));
    } else {
        try mlx.check(mlx.mlx_argmax_axis(&out, clean, 2, false, s));
    }
    return .{ .arr = out };
}

/// The `[1+m, V]` rows a round reads from its verify block: a batched group
/// right-pads every row to its widest draft, so the block may be longer.
pub fn verifyRows2d(probs_all: mlx.mlx_array, m: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(probs_all);
    const rows: c_int = @intCast(1 + m);
    if (shape.len != 3 or shape[0] != 1 or shape[1] < rows) return error.MtpVerifyBlockShape;
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, probs_all, &.{ 0, 0, 0 }, 3, &.{ 1, rows, shape[2] }, 3, &.{ 1, 1, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, &.{ rows, shape[2] }, 2, s));
    return out;
}

pub const isEosId = spec_core.isEosId;
pub const readEnvBool = spec_core.readEnvBool;
pub const headPositionDrift = spec_core.headPositionDrift;

pub const SharedState = struct {
    /// Adaptive (EV) controller gate — DEFAULT ON. SUSHI_MTP_ADAPTIVE=0
    /// reverts to the fixed-depth windowed controller for same-boot A/Bs.
    mtp_adaptive_cache: ?bool = null,
};
pub const state_cell = shared_cell.SharedOwned(.scheduler, SharedState, "spec_types_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn mtpAdaptiveEnabled() bool {
    const s = shared();
    if (s.mtp_adaptive_cache) |v| return v;
    var on = true;
    if (std.c.getenv("SUSHI_MTP_ADAPTIVE")) |p| {
        const val = std.mem.span(p);
        if (val.len > 0 and val[0] == '0') on = false;
    }
    s.mtp_adaptive_cache = on;
    return on;
}

/// `--mtp-min-depth n --mtp-max-depth n`: every round drafts exactly n, the
/// EV/windowed controllers never demote or disable — the per-index
/// acceptance meter (`acc_idx=` on the trace line) and the byte bar's mode.
pub fn mtpPinnedDepth() ?u32 {
    return depth_bounds.shared().active.pinned();
}

pub const MTP_DEPTH_WINDOW: u32 = 16; // rounds in the moving window

/// Optimistic prior for unobserved indices. Deliberately ABOVE the
/// measured average per-draft rate (~77%): a deep index is only ever
/// observed when extension fires, and on this cost surface the
/// break-even conditional acceptance for a ramp position is ~0.78 — a
/// realistic prior would sit razor-under it and extension would never
/// get its first trial (measured live: ext_rounds=0 on a pure-echo
/// workload). The tau gate (only near-perfect-confidence rounds extend)
/// plus demote-fast EMAs bound the cost of an optimistic trial to a few
/// rounds.
pub const MTP_EV_PRIOR: f32 = 0.85;

/// Consecutive rounds that must vote serial.
pub const MTP_ADAPTIVE_CONFIRM: u32 = spec_cost_gate.BUCKET_CONFIRM_ROUNDS;

/// Rounds in the realized price window. Full-window-only: a restore's warmup rounds must not vote.
pub const MTP_PRICE_WINDOW: u32 = spec_cost_gate.PRICE_WINDOW_LEN;

pub const MtpEvCosts = spec_kind.MtpEvCosts;
pub const MTP_EV_DEFAULT_COSTS = spec_kind.MTP_EV_DEFAULT_COSTS;

pub const MtpRoundPlan = spec_core.MtpRoundPlan;

/// Per-phase wall-time accumulator behind SUSHI_MTP_TRACE=1. Pure
/// bookkeeping; `nextMtp` stamps phases with a Stopwatch and emits one
/// summary line every LOG_EVERY rounds. Zero cost when the env is absent
/// (every stamp is guarded on the cached env check).
pub const MtpTrace = struct {
    pub const LOG_EVERY: u32 = 32;
    pub const Phase = enum(u4) { draft, sync, ext, verify, corr, eval, hist, commit, predraft, gap };
    pub const N_PHASES = @typeInfo(Phase).@"enum".field_names.len;
    // Sub-laps attribute time inside a phase and are not a partition of it: a group's build lap is
    // stamped into every row while each row's `verify` carries only its own share.
    pub const Sub = enum(u3) { build, ple, ple_sync, dispatch, wait, chain };
    pub const N_SUBS = @typeInfo(Sub).@"enum".field_names.len;

    rounds: u32 = 0,
    ns: [N_PHASES]u64 = @splat(0),
    sub_ns: [N_SUBS]u64 = @splat(0),
    drafted: u64 = 0,
    accepted: u64 = 0,
    extended: u32 = 0,
    /// Per draft index: rounds that drafted index i / accepted it.
    drafted_idx: [mtp_types.MAX_DEPTH]u32 = @splat(0),
    accepted_idx: [mtp_types.MAX_DEPTH]u32 = @splat(0),

    pub fn add(self: *MtpTrace, phase: Phase, dur_ns: u64) void {
        self.ns[@backingInt(phase)] += dur_ns;
    }

    pub fn addSub(self: *MtpTrace, sub: Sub, dur_ns: u64) void {
        self.sub_ns[@backingInt(sub)] += dur_ns;
    }

    /// Close one round; true when a summary line is due (caller logs,
    /// then calls reset()).
    pub fn endRound(self: *MtpTrace, drafted_n: u32, accepted_n: u32, was_extended: bool) bool {
        self.rounds += 1;
        self.drafted += drafted_n;
        self.accepted += accepted_n;
        if (was_extended) self.extended += 1;
        var i: usize = 0;
        while (i < drafted_n and i < mtp_types.MAX_DEPTH) : (i += 1) {
            self.drafted_idx[i] += 1;
            if (i < accepted_n) self.accepted_idx[i] += 1;
        }
        return self.rounds >= LOG_EVERY;
    }

    /// `a0/a1/...` acceptance per drafted index (only indices ever drafted).
    pub fn accIdxStr(self: *const MtpTrace, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        var i: usize = 0;
        while (i < mtp_types.MAX_DEPTH and self.drafted_idx[i] > 0) : (i += 1) {
            w.print("{s}{d:.2}", .{ if (i == 0) "" else "/", @as(f64, @floatFromInt(self.accepted_idx[i])) / @as(f64, @floatFromInt(self.drafted_idx[i])) }) catch break;
        }
        return w.buffered();
    }

    pub fn avgMs(self: *const MtpTrace, phase: Phase) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.ns[@backingInt(phase)])) /
            (@as(f64, @floatFromInt(self.rounds)) * 1e6);
    }

    pub fn subAvgMs(self: *const MtpTrace, sub: Sub) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.sub_ns[@backingInt(sub)])) /
            (@as(f64, @floatFromInt(self.rounds)) * 1e6);
    }

    pub fn totalAvgMs(self: *const MtpTrace) f64 {
        if (self.rounds == 0) return 0.0;
        var total: u64 = 0;
        for (self.ns) |v| total += v;
        return @as(f64, @floatFromInt(total)) / (@as(f64, @floatFromInt(self.rounds)) * 1e6);
    }

    // Profilers parse the phase summary as one run from `rounds=` to `acc_idx=`; new fields go behind it.
    pub const LINE_FMT = "  [mtp-trace] rounds={d} avg_ms draft={d:.2} sync={d:.2} ext={d:.2} verify={d:.2} corr={d:.2} eval={d:.2} hist={d:.2} commit={d:.2} predraft={d:.2} gap={d:.2} total={d:.2} | m_avg={d:.2} acc_avg={d:.2} ext_rate={d:.2} acc_idx={s} | sub_ms build={d:.2} ple={d:.2} ple_sync={d:.2} dispatch={d:.2} wait={d:.2} chain={d:.2}\n";

    pub fn reset(self: *MtpTrace) void {
        self.* = .{};
    }
};

/// Per-verify-width (`rows = 1..8`) latency bucket accumulator (`verify ms by rows: ...`).
/// Populated only when stage logging (`SUSHI_SPEC_STAGE_TIMES`, `SUSHI_MTP_STAGE_TIMES`,
/// `SUSHI_DSV41_DSPARK_STAGE_TIMES`, `SUSHI_MISTRAL5_MTP_STAGE_TIMES`) or `SUSHI_TIMELINE_TRACE`
/// is enabled. Keeps exact `count`/`sum_ns`/`min_ns`/`max_ns` plus a fixed ring buffer for p50.
pub const VerifyRowsHist = struct {
    pub const MAX_ROWS: usize = 8;
    pub const MAX_SAMPLES: usize = 32;

    pub const Bucket = struct {
        count: u64 = 0,
        sum_ns: u64 = 0,
        min_ns: u64 = 0,
        max_ns: u64 = 0,
        samples_ns: [MAX_SAMPLES]u64 = undefined,
        sample_head: u8 = 0,
        sample_len: u8 = 0,
    };

    pub const Stats = struct {
        rows: usize,
        count: u64,
        mean_ms: f64,
        p50_ms: f64,
        min_ms: f64,
        max_ms: f64,
    };

    populated: u8 = 0,
    buckets: [MAX_ROWS]Bucket = undefined,
    stage_enabled: ?bool = null,

    fn bit(rows: usize) u8 {
        return @as(u8, 1) << @intCast(rows - 1);
    }

    pub fn record(self: *VerifyRowsHist, rows: usize, dur_ns: u64) void {
        if (rows == 0 or rows > MAX_ROWS) return;
        const b = &self.buckets[rows - 1];
        if (self.populated & bit(rows) == 0) {
            self.populated |= bit(rows);
            b.* = .{ .min_ns = dur_ns };
        }
        b.min_ns = @min(b.min_ns, dur_ns);
        if (dur_ns > b.max_ns) b.max_ns = dur_ns;
        b.count +|= 1;
        b.sum_ns +|= dur_ns;
        b.samples_ns[b.sample_head] = dur_ns;
        b.sample_head = @intCast((@as(usize, b.sample_head) + 1) % MAX_SAMPLES);
        if (b.sample_len < MAX_SAMPLES) b.sample_len += 1;
    }

    pub fn bucketStats(self: *const VerifyRowsHist, rows: usize) ?Stats {
        if (rows == 0 or rows > MAX_ROWS) return null;
        if (self.populated & bit(rows) == 0) return null;
        const b = &self.buckets[rows - 1];
        var sorted: [MAX_SAMPLES]u64 = undefined;
        const n: usize = b.sample_len;
        @memcpy(sorted[0..n], b.samples_ns[0..n]);
        std.mem.sort(u64, sorted[0..n], {}, std.sort.asc(u64));
        const lo: f64 = @floatFromInt(sorted[(n - 1) / 2]);
        const hi: f64 = @floatFromInt(sorted[n / 2]);
        return .{
            .rows = rows,
            .count = b.count,
            .mean_ms = (@as(f64, @floatFromInt(b.sum_ns)) / @as(f64, @floatFromInt(b.count))) / 1e6,
            .p50_ms = (lo + hi) / 2e6,
            .min_ms = @as(f64, @floatFromInt(b.min_ns)) / 1e6,
            .max_ms = @as(f64, @floatFromInt(b.max_ns)) / 1e6,
        };
    }

    pub fn hasAny(self: *const VerifyRowsHist) bool {
        return self.populated != 0;
    }

    /// Formats `verify ms by rows: 1=12.34(10,p50=12.10) 4=15.67(40,p50=15.40)`.
    pub fn formatLine(self: *const VerifyRowsHist, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        w.writeAll("verify ms by rows:") catch return w.buffered();
        for (1..MAX_ROWS + 1) |r| {
            const st = self.bucketStats(r) orelse continue;
            w.print(" {d}={d:.2}({d},p50={d:.2})", .{ r, st.mean_ms, st.count, st.p50_ms }) catch break;
        }
        return w.buffered();
    }

    pub fn reset(self: *VerifyRowsHist) void {
        self.* = .{};
    }

    pub fn stageEnvEnabled(self: *VerifyRowsHist, stage_env: ?[:0]const u8) bool {
        if (self.stage_enabled) |on| return on;
        const io_util = @import("io_util.zig");
        const on = @import("timeline_trace.zig").enabled() or io_util.diagEnvOn("SUSHI_SPEC_STAGE_TIMES") or
            (if (stage_env) |env| io_util.diagEnvOn(env) else false);
        self.stage_enabled = on;
        return on;
    }
};

/// Measured ms-per-emitted-token of the two round SHAPES the EV plan can
/// take: a two-chunk plan (extension considered, sync paid whether or not
/// it fires) against a single-chunk plan at m_lo. Throughput is tokens
/// over round cost, and both halves are observable per round — no cost
/// surface, no units. The hand-fitted marginals can only say whether the
/// extension's VERIFY pays; they cannot see that on an M4 base the whole
/// two-chunk round runs 17.4 ms/token against 14.4 single (cap 5+ lost
/// 17% to cap 4 on echo) while on an M4 Max the same shape is a wash.
pub const MtpRegime = struct {
    two_ms: f32 = 0,
    two_tok: f32 = 0,
    two_m: u32 = 0,
    two_n: u32 = 0,
    one_ms: f32 = 0,
    one_tok: f32 = 0,
    one_m: u32 = 0,
    one_n: u32 = 0,
    /// Shape of the previous round: a round whose shape differs from its
    /// predecessor is a TRANSITION and is not observed. The minority shape
    /// was only ever measured on transition rounds and read 5-7% slow
    /// (M4 Max 27B @16k interleaved 13.65 vs 12.9 ms/tok; homogeneous arms
    /// 13.0 vs 13.2) — the verify width change is a one-off cost.
    last_two: ?bool = null,
    /// Trial schedule: the minority shape runs for rounds [trial_start,
    /// trial_end) and the next block starts at next_trial. Explicit, not
    /// `idx % period` — the period moves with the EMAs, and a block's own
    /// observation moved it by one per round so `idx % period` stayed
    /// inside the block: M4 base v4 ran 14 of 72 rounds as trials
    /// against 7 on v3 and lost 2-4%.
    sched_verdict: ?bool = null,
    trial_end: u32 = 0,
    next_trial: u32 = 0,
    /// Diagnostics for `[spec-stats]`: the round the first verdict formed
    /// at, and trial blocks started — splits ext_rounds into pre-verdict
    /// (seeding) and scheduled exploration.
    verdict_round: u32 = 0,
    trials: u32 = 0,
    /// Idempotency: `mtpRegimeForce` mutates the schedule, and
    /// `mtpRoundPlan` has two call sites (pre-draft at the previous
    /// round's tail, or the round's own entry). Asking twice for the
    /// same round answers the same and advances nothing.
    last_idx: ?u32 = null,
    last_force: ?bool = null,
};

pub const MtpPriceWindow = spec_cost_gate.PriceWindow;
pub const MtpAdaptiveVote = spec_cost_gate.BucketVote;
pub const MtpAdaptiveArm = spec_cost_gate.BucketArm;
pub const MtpAdaptiveAction = spec_cost_gate.BucketAction;
pub const MtpAdaptive = spec_cost_gate.BucketConfirmGate;

/// Deferred committed-history append: the round's (tokens, true verify
/// hiddens) pair, folded into the NEXT round's first draft step as one
/// multi-row head forward instead of a separate appendHistory forward.
/// Always built from TRUE trunk hiddens, so the history never accumulates drift.
pub const MtpHistStash = struct {
    /// `[n]` int32 committed token ids: `[t1, drafts[0..accepted]]`.
    ids: mlx.mlx_array,
    /// `[1, n, H]` trunk hiddens paired 1:1 with `ids` (a lazy concat of
    /// last_hidden + a verify-capture slice — the handle pins the ~90 KB
    /// parent until consumed, deliberately NOT a deep copy).
    hidden: mlx.mlx_array,
    n: usize,
    /// Head-cache position of ids[0]'s entry (the producing round's
    /// mtp_off0). The consume-time truncate drops the producing round's
    /// stale draft tail past it.
    off0: usize,
    /// `ids` on the host (the MiMo head records committed tokens).
    host_ids: [mtp_types.MAX_DEPTH + 1]u32 = undefined,

    pub fn deinit(self: *MtpHistStash) void {
        _ = mlx.mlx_array_free(self.ids);
        _ = mlx.mlx_array_free(self.hidden);
    }
};

/// Per-row input passed through `arch/drafter.zig` for a batched autoregressive MTP head step
/// (`forwardBatchedStep`), avoiding `anytype` and keeping Rank 1 free of `Generator`.
pub const MtpBatchRowView = struct {
    h_prev: mlx.mlx_array,
    prev_tok: mlx.mlx_array,
    hist_stash: *?MtpHistStash,
};

/// Round origin of the MTP head cache: with a pending stash the cache
/// still holds the PREVIOUS round's draft tail (its step is stale), so
/// the committed length is the stash origin plus the entries the stash
/// itself will append; without one, the cache is fully committed.
pub fn mtpRoundOff0(stash: ?MtpHistStash, cache_step: usize) usize {
    if (stash) |st| return st.off0 + st.n;
    return cache_step;
}

/// One round's lazily-built MTP draft chain — the Phase 0/1 state that
/// cross-round pre-drafting (`mtpMaybePreDraft`) moves into the PREVIOUS
/// round's tail. Owns every handle it holds; `deinit` frees whatever was
/// built so far, so it is safe on partial builds and on a pre-draft left
/// unconsumed at request end.
pub const MtpPreDraft = struct {
    plan: MtpRoundPlan,
    /// Head-cache position of this round's first draft entry.
    off0: usize,
    t1: u32,
    /// `[1]` int32 t1 — the verify input needs it again in Phase 3.
    t1_arr: mlx.mlx_array,
    /// Host draft ids, filled at the Phase 4b sync. len = plan.m_hi.
    drafts: []u32,
    /// Lazy `[1]` int32 draft ids; [0..n_drafted) valid.
    draft_arrs: [mtp_types.MAX_DEPTH]mlx.mlx_array,
    n_drafted: u32,
    /// Rows the head's first step reads (the stash plus t1); 0 for a lookup chain.
    head_input_rows: u32 = 1,
    /// Log-confidence graphs of the first `len` drafts: chunk A's in a two-chunk plan, all of them under a cache bias.
    conf_arrs: ?[]mlx.mlx_array,
    n_conf: u32,
    /// Log-confidences already synced at the chunk-A boundary (`0..n_conf_host`), reused by `armRowBias`.
    conf_host: [mtp_types.MAX_DEPTH]f32 = undefined,
    n_conf_host: u32 = 0,
    /// Proposal densities q, present when depth 0 samples and the round does not draw by position; an argmax
    /// depth's row is its one-hot. len m_hi; [0..n_qp) valid.
    q_probs: ?[]mlx.mlx_array,
    n_qp: u32,
    /// Depth 0 draws from the draft sampler.
    sampled: bool = false,
    /// Chain hidden after the last built step (owned) — a chunk-B
    /// extension resumes from it; freed once the chain is complete.
    h_chain: ?mlx.mlx_array,
    /// Tokens actually drafted this round; starts at m_lo, grows to
    /// m_hi iff the confidence gate clears at the chunk boundary.
    m: u32,
    /// Drafts are a context continuation (`mtpLookupChain`): nothing to
    /// build, and no MTP statistics are fed.
    lookup: bool = false,

    /// Whether the next draft, `draft`, has its confidence kept: never one past a draft without.
    pub fn keepsConf(self: *const MtpPreDraft, draft: u32) bool {
        return if (self.conf_arrs) |slots| draft == self.n_conf and draft < slots.len else false;
    }

    /// Frees all GPU array handles held by this draft chain (idempotent), leaving host slices and
    /// metadata (`n_drafted`, `n_conf`, `n_qp`, `plan`, `m`, `lookup`) intact for post-round stats,
    /// `observeGroupRound`, and `deinit`. Called before cross-round pre-drafting so dead round
    /// tensors (`q_probs`, `draft_arrs`, `conf_arrs`, `t1_arr`, `h_chain`) do not pin fixed-ring
    /// slots while the next round's chain is built.
    pub fn releaseArrays(self: *MtpPreDraft) void {
        if (self.t1_arr.ctx != null) {
            _ = mlx.mlx_array_free(self.t1_arr);
            self.t1_arr = .{ .ctx = null };
        }
        for (self.draft_arrs[0..self.n_drafted]) |*arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
            arr.* = .{ .ctx = null };
        }
        if (self.conf_arrs) |slots| {
            for (slots[0..self.n_conf]) |*arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
                arr.* = .{ .ctx = null };
            }
        }
        if (self.q_probs) |slots| {
            for (slots[0..self.n_qp]) |*arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
                arr.* = .{ .ctx = null };
            }
        }
        if (self.h_chain) |h| {
            _ = mlx.mlx_array_free(h);
            self.h_chain = null;
        }
    }

    pub fn deinit(self: *MtpPreDraft, allocator: std.mem.Allocator) void {
        self.releaseArrays();
        self.n_drafted = 0;
        if (self.conf_arrs) |slots| {
            allocator.free(slots);
            self.conf_arrs = null;
            self.n_conf = 0;
        }
        if (self.q_probs) |slots| {
            allocator.free(slots);
            self.q_probs = null;
            self.n_qp = 0;
        }
        if (self.drafts.len != 0) {
            allocator.free(self.drafts);
            self.drafts = &.{};
        }
    }
};

pub const MtpSerialExit = enum { none, drain, capture };

const testing = std.testing;

test "MtpTrace: per-phase accumulation, round averaging, log cadence, reset" {
    var t = MtpTrace{};
    // 2 rounds: draft 2ms+4ms, eval 10ms+30ms.
    t.add(.draft, 2_000_000);
    t.add(.eval, 10_000_000);
    try testing.expect(!t.endRound(3, 2, false));
    t.add(.draft, 4_000_000);
    t.add(.eval, 30_000_000);
    try testing.expect(!t.endRound(7, 6, true));
    try testing.expectApproxEqAbs(@as(f64, 3.0), t.avgMs(.draft), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.avgMs(.eval), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.avgMs(.sync), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 23.0), t.totalAvgMs(), 1e-9);
    try testing.expectEqual(@as(u64, 10), t.drafted);
    try testing.expectEqual(@as(u64, 8), t.accepted);
    try testing.expectEqual(@as(u32, 1), t.extended);
    // Log line falls due exactly at LOG_EVERY rounds.
    var i: u32 = 2;
    while (i < MtpTrace.LOG_EVERY - 1) : (i += 1) {
        try testing.expect(!t.endRound(1, 1, false));
    }
    try testing.expect(t.endRound(1, 1, false));
    t.reset();
    try testing.expectEqual(@as(u32, 0), t.rounds);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.avgMs(.draft), 1e-9);
}

test "the [mtp-trace] phase summary stays contiguous for its log consumers" {
    const line = try std.fmt.allocPrint(testing.allocator, MtpTrace.LINE_FMT, .{
        @as(u32, 32), 0.45, 0.0, 0.0,         4.09, 56.86, 0.0,  0.0,   0.03, 0.0,  0.07, 61.57,
        2.0,          1.4,  0.0, "0.91/0.80", 4.09, 7.13,  6.40, 52.28, 0.94, 0.44,
    });
    defer testing.allocator.free(line);
    try testing.expect(std.mem.indexOf(u8, line, "total=61.57 | m_avg=") != null);
    const acc_at = std.mem.indexOf(u8, line, "acc_idx=").?;
    const sub_at = std.mem.indexOf(u8, line, "| sub_ms ").?;
    try testing.expect(acc_at < sub_at);
}

test "MtpTrace sub-laps attribute inside a phase without changing the round total" {
    var t = MtpTrace{};
    t.add(.verify, 20_000_000);
    t.addSub(.build, 15_000_000);
    t.addSub(.ple, 3_000_000);
    t.addSub(.ple_sync, 2_000_000);
    t.add(.corr, 6_000_000);
    t.addSub(.dispatch, 2_000_000);
    t.add(.eval, 60_000_000);
    t.addSub(.wait, 58_000_000);
    t.add(.gap, 12_000_000);
    t.addSub(.chain, 2_000_000);
    try testing.expect(!t.endRound(2, 2, false));
    try testing.expectApproxEqAbs(@as(f64, 98.0), t.totalAvgMs(), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.avgMs(.verify), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.subAvgMs(.build) + t.subAvgMs(.ple) + t.subAvgMs(.ple_sync), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 58.0), t.subAvgMs(.wait), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 2.0), t.subAvgMs(.chain), 1e-9);
    t.reset();
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.subAvgMs(.build), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.totalAvgMs(), 1e-9);
}

test "MtpTrace per-index acceptance: index i counts only rounds that drafted it" {
    var t: MtpTrace = .{};
    _ = t.endRound(3, 3, false); // all three accepted
    _ = t.endRound(3, 1, false); // a0 accepted, a1 rejected, a2 never judged
    _ = t.endRound(1, 0, false); // depth-1 round: only index 0 drafted
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("0.67/0.50/0.50", t.accIdxStr(&buf));
    t.reset();
    try testing.expectEqualStrings("", t.accIdxStr(&buf));
}

test "VerifyRowsHist: buckets rows 1..8, computes mean/p50/min/max, ignores OOB, and formats summary" {
    var h: VerifyRowsHist = .{};
    try testing.expect(!h.hasAny());
    h.record(0, 1_000_000);
    h.record(VerifyRowsHist.MAX_ROWS + 1, 1_000_000);
    try testing.expect(!h.hasAny());

    // Rows=1: 10, 20, 30 ms => mean=20, p50=20, min=10, max=30
    h.record(1, 30_000_000);
    h.record(1, 10_000_000);
    h.record(1, 20_000_000);
    // Rows=4: 12, 16 ms => mean=14, p50=14, min=12, max=16
    h.record(4, 12_000_000);
    h.record(4, 16_000_000);
    try testing.expect(h.hasAny());

    const s1 = h.bucketStats(1).?;
    try testing.expectEqual(@as(u64, 3), s1.count);
    try testing.expectApproxEqAbs(@as(f64, 20.0), s1.mean_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 20.0), s1.p50_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 10.0), s1.min_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 30.0), s1.max_ms, 1e-4);

    const s4 = h.bucketStats(4).?;
    try testing.expectEqual(@as(u64, 2), s4.count);
    try testing.expectApproxEqAbs(@as(f64, 14.0), s4.mean_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 14.0), s4.p50_ms, 1e-4);
    try testing.expect(h.bucketStats(2) == null);
    try testing.expect(h.bucketStats(0) == null);
    try testing.expect(h.bucketStats(9) == null);

    var buf: [256]u8 = undefined;
    const line = h.formatLine(&buf);
    try testing.expectEqualStrings("verify ms by rows: 1=20.00(3,p50=20.00) 4=14.00(2,p50=14.00)", line);

    // Ring buffer wraps cleanly while keeping exact total count/sum/min/max.
    for (0..VerifyRowsHist.MAX_SAMPLES + 5) |_| {
        h.record(8, 5_000_000);
    }
    const s8 = h.bucketStats(8).?;
    try testing.expectEqual(@as(u64, VerifyRowsHist.MAX_SAMPLES + 5), s8.count);
    try testing.expectApproxEqAbs(@as(f64, 5.0), s8.mean_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f64, 5.0), s8.p50_ms, 1e-4);

    h.reset();
    try testing.expect(!h.hasAny());
}

test "VerifyRowsHist: retains the newest 32 precise samples across wraps" {
    var h: VerifyRowsHist = .{};
    for (1..9) |rows| {
        for (0..67) |i| h.record(rows, 100_000_000 * rows + i);
        const stats = h.bucketStats(rows).?;
        const base: f64 = @floatFromInt(100 * rows);
        try testing.expectApproxEqAbs(base + 0.0000505, stats.p50_ms, 1e-10);
        try testing.expectApproxEqAbs(base + 0.000033, stats.mean_ms, 1e-10);
    }
    h.reset();
    h.record(1, 17);
    try testing.expectEqual(1, h.bucketStats(1).?.count);
    try testing.expect(h.bucketStats(8) == null);
}
