//! Types the speculative-decoding files share, so the generator, the round, the policy and the drafters need not
//! form mutual import cycles (`generate.zig` / `mtp_policy.zig` / `mtp_round.zig` / `arch/drafter.zig`).
const std = @import("std");
const mlx = @import("mlx.zig");
const mtp_mod = @import("mtp.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");

/// A head's last healthy acceptance surface; it dies with the head, so a seed never crosses models.
pub const EvSeed = struct { accept: [mtp_mod.MAX_DEPTH]f32, m_lo: u32 };

/// Launch settings the rounds read. A generator copies them when it starts, so a round never reads a process global.
pub const RoundOpts = struct {
    /// `--no-mtp-lookup`: no prompt-lookup drafts in MTP rounds or GLM DFlash2 chains.
    lookup_disabled: bool = false,
    /// `--max-mtp-ctx N`: MTP stays off past N context tokens (0 = unlimited).
    max_mtp_ctx: u32 = 0,
};

/// How an arch drafts, each its own drafter: `mtp` (Qwen's and MiMo's heads), `dspark` (DeepSeek's DSpark) and `dfly2`
/// (Hy4-Flash's DFly2) run from a `Drafter` head; `dflash2` (GLM's DFlash2) from the generator's block drafter state.
/// DSpark and DFly2 are unrelated drafters that share only the generic block rounds (`blockDrafter`).
pub const Kind = enum {
    mtp,
    dspark,
    dfly2,
    dflash2,

    /// Drafts a block from the pending token and verifies it in the shared drafter rounds.
    pub fn blockDrafter(k: Kind) bool {
        return k == .dspark or k == .dfly2;
    }

    /// The drafter's name in a log line.
    pub fn label(k: Kind) []const u8 {
        return switch (k) {
            .mtp => "the MTP head",
            .dspark => "DSpark",
            .dfly2 => "DFly2",
            .dflash2 => "DFlash2",
        };
    }
};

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
        const data = mlx.mlx_array_data_int32(self.arr) orelse return error.MlxArrayDataNull;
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
    if (mask) |m| {
        const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
        defer _ = mlx.mlx_array_free(neg_inf);
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        try mlx.check(mlx.mlx_where(&masked, m, neg_inf, logits, s));
        try mlx.check(mlx.mlx_argmax_axis(&out, masked, 2, false, s));
    } else {
        try mlx.check(mlx.mlx_argmax_axis(&out, logits, 2, false, s));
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

pub fn isEosId(id: u32, eos: []const u32) bool {
    for (eos) |e| if (id == e) return true;
    return false;
}

/// Truthy if the env var is exactly "1". Anything else (unset, "0", "true",
/// "yes") is false — keep matching surface tight to avoid surprises.
pub fn readEnvBool(name: [:0]const u8) bool {
    const raw = std.c.getenv(name.ptr);
    if (raw == null) return false;
    const slice = std.mem.sliceTo(raw.?, 0);
    return std.mem.eql(u8, slice, "1");
}

/// How far a head's position has drifted from where the next round would read it.
pub fn headPositionDrift(pos_base: i64, seq_offset: usize, next_pos_offset: i64) i64 {
    if (seq_offset == 0) return 0;
    return next_pos_offset - (pos_base + @as(i64, @intCast(seq_offset)));
}

/// Adaptive (EV) controller gate — DEFAULT ON. SUSHI_MTP_ADAPTIVE=0
/// reverts to the fixed-depth windowed controller for same-boot A/Bs.
pub var mtp_adaptive_cache: ?bool = null;

pub fn mtpAdaptiveEnabled() bool {
    if (mtp_adaptive_cache) |v| return v;
    var on = true;
    if (std.c.getenv("SUSHI_MTP_ADAPTIVE")) |p| {
        const val = std.mem.span(p);
        if (val.len > 0 and val[0] == '0') on = false;
    }
    mtp_adaptive_cache = on;
    return on;
}

/// `--mtp-min-depth n --mtp-max-depth n`: every round drafts exactly n, the
/// EV/windowed controllers never demote or disable — the per-index
/// acceptance meter (`acc_idx=` on the trace line) and the byte bar's mode.
pub fn mtpPinnedDepth() ?u32 {
    return depth_bounds.active.pinned();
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
pub const MTP_ADAPTIVE_CONFIRM: u32 = 3;

/// Rounds in the realized price window. Full-window-only: a restore's warmup rounds must not vote.
pub const MTP_PRICE_WINDOW: u32 = 16;

/// Round-cost model in units of the fixed round cost (verify-forward
/// floor + round eval/read + commit ≈ 1.0 ≈ 32 ms on the 27B since the
/// deferred history append). Ratios are machine-stable where absolute ms
/// are not. Refit via SUSHI_MTP_TRACE on a 27B GDN trunk (M4 Max,
/// 2026-07-13, saturated fixed depths, same-session sweep AFTER the
/// deferred-append round shape landed): T(1)=42.0, T(3)=62.6,
/// T(6)=111.6, T(7)=114.9 ms — the surface is PIECEWISE: ~10.3 ms
/// marginal per position in the flat verify region (seq <= 4), ~16.3
/// ms/pos for positions 4-6, and position 7 nearly free (+3.3 ms —
/// verify seq 8 rides the same row tile as 5-7), averaged into
/// per_pos_hi. ATTRIBUTION (a GDN-vs-qmm microbench): the ladder is ~90% qmm
/// ROW-COUNT cost — the
/// GDN recurrence kernel is nearly flat over verify widths (0.13→0.26 ms
/// per dispatch, T 2→64) and contributes <1 ms/round; the earlier
/// "GDN sequential width ramp" reading was a mis-attribution.
/// The old linear ~1.5 ms/pos model came from a depth-6 run whose
/// windowed controller was silently demoting underneath — never fit
/// costs from a run whose realized m_avg you didn't check.
pub const MtpEvCosts = struct {
    draft: f32, // one sequential MTP-head step (fwd + draft lm_head)
    per_pos_lo: f32, // marginal verify+capture per position, flat region
    per_pos_hi: f32, // ... beyond flat_max (qmm row-tile ramp)
    flat_max: u32, // last draft index in the flat verify region
    sync: f32, // the chunk-A confidence read-back
    /// First draft depth whose verify forward lands on the M5 NAX tile.
    /// Zero disables the third region. Depth k verifies k+1 rows, so the
    /// default NAX M=8 takeover starts at draft position 7.
    nax_from: u32 = 0,
    per_pos_nax: f32 = 0.0,
    /// Serial-floor cost in ms at kv ~= 0 (the probe's width-1 rung).
    /// Zero — every hand-typed table — makes the kv term below a no-op,
    /// so the tables keep behaving exactly as they did.
    floor_ms: f32 = 0,
    /// Context length the marginals above were FITTED AT. The kv term
    /// scales relative to THIS, not to zero: refit #4 was measured at 8K,
    /// so its 0.20 already contains 8K of KV read and re-scaling it from
    /// a kv~=0 floor would discount it twice. Zero = unknown, which
    /// disables the kv term for that surface rather than guessing.
    kv_ref_tokens: u32 = 0,
    /// Learned per-KV-token round cost B (ms/token), the term that makes
    /// wide speculation approach FREE at long context.
    ///
    /// A verify forward of width k reads the weights once and the KV
    /// once, both SHARED across all k query rows; only arithmetic scales
    /// with k. So T(k, L) ~= W + B*L + C(k) and T(k,L)/T(1,L) -> 1 as L
    /// grows: the optimal width RISES with context, and every constant
    /// this controller ever shipped was fitted at ONE context length.
    /// Learned online rather than probed — a boot probe measures at
    /// kv ~= 0, where B is invisible, and probing it would mean
    /// allocating a 32k KV cache purely to time it.
    kv_ms_per_token: f32 = 0,
};

/// 2026-08-15 refit #4, AFTER the hd-256 causal sdpa split
/// (`splitCausalSdpa` — dense verify q 6..9 now rides the vector path,
/// invalidating the ramp the old hi partially priced): same-session
/// saturated ECHO sweep, Jundot oQ4e 27B @8K cold reps
/// (prefix cache off), M4 Max, SUSHI_MTP_ADAPTIVE=0 forced
/// depths, saturated (m_avg==N) trace windows only — T(1)=44.6,
/// T(2)=51.0, T(3)=59.2, T(4)=68.2, T(6)=95.4, T(8)=142.3 ms → floor
/// ≈ 38.2 ms. Composite marginals in floor units: k<=4 ≈ 0.20 (6.4-9.0
/// ms/pos — flat_max moves 3 → 4, the old hi over-priced k4 at 0.34 and
/// under-drafted it on moderate content), k5-6 ≈ 0.36 (13.6 ms/pos),
/// k7-8 ≈ 0.62 (23.5 ms/pos — the plain-SIMD verify-qmm register cliff
/// at M 8/9, expressed through the generic third region; only reachable
/// when --mtp-max-depth forces past the generic cap of 6). The G17 NAX
/// tables below predate the sdpa split — refit them on an M5 when one
/// is available. draft/verify split not separately identifiable; only
/// the sums enter the controller.
/// (Refit #3, 2026-07-22, post round-pipelining, for the record:
/// T(1)=45.4, T(2)=53.3 → .10/.10/.24@3/.01 on a ~37.9 ms floor.
/// Refit #2, 2026-07-13, post-verify-qmm: T(1)=44.6, T(3)=54.4,
/// T(6)=89.9 → .06/.06/.24/.02 on a ~40 ms floor.)
pub const MTP_EV_DEFAULT_COSTS: MtpEvCosts = .{ .draft = 0.10, .per_pos_lo = 0.10, .per_pos_hi = 0.26, .flat_max = 4, .sync = 0.01, .nax_from = 7, .per_pos_nax = 0.52 };

/// One round's draft plan. `m_hi > m_lo` means "pay the chunk-A sync and
/// extend to m_hi when the chain log-confidence clears tau_ln".
pub const MtpRoundPlan = struct {
    m_lo: u32,
    m_hi: u32,
    tau_ln: f32,
    /// A width-trial round (single-chunk at m_lo+1, measuring the round
    /// cost table): skipped by the regime gate, which compares shapes
    /// at ONE base depth.
    width_trial: bool = false,
};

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
    drafted_idx: [mtp_mod.MAX_DEPTH]u32 = @splat(0),
    accepted_idx: [mtp_mod.MAX_DEPTH]u32 = @splat(0),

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
        while (i < drafted_n and i < mtp_mod.MAX_DEPTH) : (i += 1) {
            self.drafted_idx[i] += 1;
            if (i < accepted_n) self.accepted_idx[i] += 1;
        }
        return self.rounds >= LOG_EVERY;
    }

    /// `a0/a1/...` acceptance per drafted index (only indices ever drafted).
    pub fn accIdxStr(self: *const MtpTrace, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        var i: usize = 0;
        while (i < mtp_mod.MAX_DEPTH and self.drafted_idx[i] > 0) : (i += 1) {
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

/// This request's realized ms per emitted token over a trailing window of speculative
/// rounds. Width trials are skipped, extension rounds kept. A new request starts empty.
pub const MtpPriceWindow = struct {
    ms: [MTP_PRICE_WINDOW]f32 = @splat(0),
    tok: [MTP_PRICE_WINDOW]f32 = @splat(0),
    idx: u32 = 0,
    filled: u32 = 0,

    pub fn reset(self: *MtpPriceWindow) void {
        self.idx = 0;
        self.filled = 0;
    }

    pub fn observe(self: *MtpPriceWindow, round_ms: f32, emitted: f32, width_trial: bool) void {
        if (width_trial) return;
        if (!std.math.isFinite(round_ms) or !(round_ms > 0)) return;
        if (!std.math.isFinite(emitted) or !(emitted > 0)) return;
        const i = self.idx % MTP_PRICE_WINDOW;
        self.ms[i] = round_ms;
        self.tok[i] = emitted;
        self.idx +%= 1;
        if (self.filled < MTP_PRICE_WINDOW) self.filled += 1;
    }

    /// Realized ms per emitted token, or null until the window is full. Summed, not averaged per round.
    pub fn msPerTok(self: *const MtpPriceWindow) ?f32 {
        if (self.filled < MTP_PRICE_WINDOW) return null;
        var ms: f32 = 0;
        var tok: f32 = 0;
        for (self.ms, self.tok) |m, t| {
            ms += m;
            tok += t;
        }
        if (!(ms > 0) or !(tok > 0)) return null;
        const v = ms / tok;
        return if (std.math.isFinite(v)) v else null;
    }
};

pub const MtpAdaptiveVote = enum { undecided, mtp, serial };

pub const MtpAdaptiveArm = enum { undecided, mtp, serial };

pub const MtpAdaptiveAction = enum { none, to_serial, to_mtp };

/// The standing choice and the streak behind it. Pure.
pub const MtpAdaptive = struct {
    arm: MtpAdaptiveArm = .undecided,
    confirm: u32 = 0,
    bucket: ?usize = null,
    /// A re-entry was refused because the head's position bookkeeping is out of sync; latched.
    reentry_declined: bool = false,
    /// The switch left MTP on a module-owned head, so the arm is sticky: no re-entry, probe
    /// or round for the rest of the request. That is what buys the head's release.
    sticky_serial: bool = false,
    /// Round index of the last `round()`: `mtpRoundPlan` has two call sites per round.
    last_round: ?u32 = null,
    switches: u32 = 0,
    /// The request's own KV bucket at its first serial tick. The crossing watches it: the
    /// read bucket resolves a never-measured bucket back onto the one the switch read.
    serial_own: ?usize = null,

    pub fn round(self: *MtpAdaptive, round_idx: u32, bucket: usize, vote: MtpAdaptiveVote, need: u32) MtpAdaptiveAction {
        if (self.sticky_serial) return .none;
        if (self.last_round) |r| {
            if (r == round_idx) return .none;
        }
        self.last_round = round_idx;
        // A crossing invalidates the streak.
        if (self.bucket == null or self.bucket.? != bucket) {
            self.bucket = bucket;
            self.confirm = 0;
        }
        switch (vote) {
            .undecided => {
                self.confirm = 0;
                return .none;
            },
            .mtp => {
                self.confirm = 0;
                self.arm = .mtp;
                return .none;
            },
            .serial => {
                self.confirm += 1;
                if (self.confirm < @max(@as(u32, 1), need)) return .none;
                self.confirm = 0;
                self.arm = .serial;
                self.serial_own = null;
                self.switches += 1;
                return .to_serial;
            },
        }
    }

    /// Latch a refused re-entry: back to the serial arm, never ask again for this request.
    pub fn declineReentry(self: *MtpAdaptive) void {
        self.arm = .serial;
        self.reentry_declined = true;
    }

    /// Make the serial arm permanent for this request (a `to_serial` on a module-owned head).
    pub fn stickSerial(self: *MtpAdaptive) void {
        self.arm = .serial;
        self.sticky_serial = true;
    }

    /// `serialTick` plus a crossing of the request's own bucket (`own`).
    pub fn serialTickAt(self: *MtpAdaptive, bucket: usize, own: usize) MtpAdaptiveAction {
        if (self.arm == .serial and !self.sticky_serial and !self.reentry_declined) {
            const at = self.serial_own orelse own;
            self.serial_own = at;
            if (own != at) return self.reopen(bucket);
        }
        return self.serialTick(bucket);
    }

    pub fn serialTick(self: *MtpAdaptive, bucket: usize) MtpAdaptiveAction {
        // Sticky outranks both re-entry triggers, the bucket crossing included.
        if (self.sticky_serial) return .none;
        if (self.reentry_declined) return .none;
        if (self.arm != .serial) return .none;
        if (self.bucket) |b| {
            if (b == bucket) return .none; // only a bucket crossing re-opens the decision
        }
        return self.reopen(bucket);
    }

    fn reopen(self: *MtpAdaptive, bucket: usize) MtpAdaptiveAction {
        self.bucket = bucket;
        self.confirm = 0;
        self.serial_own = null;
        self.arm = .undecided;
        self.switches += 1;
        return .to_mtp;
    }
};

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
    host_ids: [mtp_mod.MAX_DEPTH + 1]u32 = undefined,

    pub fn deinit(self: *MtpHistStash) void {
        _ = mlx.mlx_array_free(self.ids);
        _ = mlx.mlx_array_free(self.hidden);
    }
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
    draft_arrs: [mtp_mod.MAX_DEPTH]mlx.mlx_array,
    n_drafted: u32,
    /// Rows the head's first step reads (the stash plus t1); 0 for a lookup chain.
    head_input_rows: u32 = 1,
    /// Chunk-A log-confidence graphs (two-chunk plans only). len m_lo.
    conf_arrs: ?[]mlx.mlx_array,
    n_conf: u32,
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

    pub fn deinit(self: *MtpPreDraft, allocator: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.t1_arr);
        for (self.draft_arrs[0..self.n_drafted]) |arr| _ = mlx.mlx_array_free(arr);
        if (self.conf_arrs) |slots| {
            for (slots[0..self.n_conf]) |arr| _ = mlx.mlx_array_free(arr);
            allocator.free(slots);
        }
        if (self.q_probs) |slots| {
            for (slots[0..self.n_qp]) |arr| _ = mlx.mlx_array_free(arr);
            allocator.free(slots);
        }
        if (self.h_chain) |h| _ = mlx.mlx_array_free(h);
        allocator.free(self.drafts);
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

test "MtpPriceWindow: reads nothing until FULL, skips width trials, prices per TOKEN" {
    const N = MTP_PRICE_WINDOW;
    var w = MtpPriceWindow{};
    try testing.expect(w.msPerTok() == null);

    var i: u32 = 0;
    while (i < N - 1) : (i += 1) {
        w.observe(20.0, 2.0, false);
        try testing.expect(w.msPerTok() == null); // still not full
    }
    w.observe(20.0, 2.0, false);
    try testing.expectApproxEqAbs(@as(f32, 10.0), w.msPerTok().?, 1e-4);

    var t = MtpPriceWindow{};
    i = 0;
    while (i < N * 2) : (i += 1) t.observe(999.0, 1.0, true);
    try testing.expect(t.msPerTok() == null);
    try testing.expectEqual(@as(u32, 0), t.filled);

    var d = MtpPriceWindow{};
    d.observe(std.math.nan(f32), 2.0, false);
    d.observe(20.0, 0.0, false);
    d.observe(-1.0, 2.0, false);
    try testing.expectEqual(@as(u32, 0), d.filled);

    // Summed over the window: 8 rounds at 1 tok/30 ms + 8 at 4 tok/60 ms = 18.0 ms/tok, not 22.5.
    var m = MtpPriceWindow{};
    i = 0;
    while (i < N / 2) : (i += 1) m.observe(30.0, 1.0, false);
    while (i < N) : (i += 1) m.observe(60.0, 4.0, false);
    try testing.expectApproxEqAbs(@as(f32, 18.0), m.msPerTok().?, 1e-4);

    i = 0;
    while (i < N) : (i += 1) m.observe(10.0, 2.0, false);
    try testing.expectApproxEqAbs(@as(f32, 5.0), m.msPerTok().?, 1e-4);
    m.reset();
    try testing.expect(m.msPerTok() == null);
}

test "MtpAdaptive: the switch needs CONFIRM consecutive rounds, counted once per round" {
    const need = MTP_ADAPTIVE_CONFIRM;
    var a = MtpAdaptive{};
    var r: u32 = 0;
    while (r < need - 1) : (r += 1) {
        try testing.expectEqual(MtpAdaptiveAction.none, a.round(r, 3, .serial, need));
    }
    try testing.expectEqual(MtpAdaptiveAction.to_serial, a.round(need - 1, 3, .serial, need));
    try testing.expectEqual(MtpAdaptiveArm.serial, a.arm);
    try testing.expectEqual(@as(u32, 1), a.switches);

    // `mtpRoundPlan` has two call sites per round: the second call at the same index must not advance the streak.
    var b = MtpAdaptive{};
    var i: u32 = 0;
    while (i < need - 1) : (i += 1) {
        try testing.expectEqual(MtpAdaptiveAction.none, b.round(i, 3, .serial, need));
        try testing.expectEqual(MtpAdaptiveAction.none, b.round(i, 3, .serial, need));
    }
    try testing.expectEqual(MtpAdaptiveArm.undecided, b.arm);
    try testing.expectEqual(MtpAdaptiveAction.to_serial, b.round(need - 1, 3, .serial, need));

    var c = MtpAdaptive{};
    _ = c.round(0, 3, .serial, need);
    _ = c.round(1, 3, .serial, need);
    try testing.expectEqual(MtpAdaptiveAction.none, c.round(2, 3, .mtp, need));
    try testing.expectEqual(MtpAdaptiveArm.mtp, c.arm);
    try testing.expectEqual(MtpAdaptiveAction.none, c.round(3, 3, .serial, need));
    try testing.expectEqual(MtpAdaptiveAction.none, c.round(4, 3, .serial, need));
    try testing.expectEqual(MtpAdaptiveAction.to_serial, c.round(5, 3, .serial, need));

    var d = MtpAdaptive{};
    _ = d.round(0, 3, .serial, need);
    _ = d.round(1, 3, .serial, need);
    try testing.expectEqual(MtpAdaptiveAction.none, d.round(2, 3, .undecided, need));
    try testing.expectEqual(MtpAdaptiveAction.none, d.round(3, 3, .serial, need));
    try testing.expectEqual(MtpAdaptiveArm.undecided, d.arm);

    var e = MtpAdaptive{};
    _ = e.round(0, 3, .serial, need);
    _ = e.round(1, 3, .serial, need);
    try testing.expectEqual(MtpAdaptiveAction.none, e.round(2, 4, .serial, need));
    try testing.expectEqual(@as(u32, 1), e.confirm);

    var f = MtpAdaptive{};
    try testing.expectEqual(MtpAdaptiveAction.to_serial, f.round(0, 3, .serial, 0));
}

test "MtpAdaptive: only a bucket crossing re-opens the serial decision" {
    var off = MtpAdaptive{};
    _ = off.round(0, 3, .serial, 1);
    var i: u32 = 0;
    while (i < 1024) : (i += 1) {
        try testing.expectEqual(MtpAdaptiveAction.none, off.serialTick(3));
    }
    try testing.expectEqual(MtpAdaptiveArm.serial, off.arm);
    try testing.expectEqual(MtpAdaptiveAction.to_mtp, off.serialTick(4));
}
