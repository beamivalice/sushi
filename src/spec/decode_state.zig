//! Unified decode-state sub-structs, tagged `SpecState` runtime view, and decode/spec telemetry
//! extracted from `src/generate.zig` so `Slot` and `Generator` share one clean state machine.
const std = @import("std");
const dflash_mod = @import("../dflash.zig");
const dflash_policy = @import("../dflash_policy.zig");
const drafter = @import("../arch/drafter.zig");
const drafter_rows = @import("../drafter_rows.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const mtp_lookup = @import("../mtp_lookup.zig");
const spec_cost_gate = @import("../spec_cost_gate.zig");
const spec_kind = @import("types.zig");
const spec_types = @import("../spec_types.zig");
const trunk = @import("../trunk.zig");

/// The assistant window as prefill left it, committed with the prefix.
pub const SpecWindow = struct {
    snapshot: trunk.KVCacheSnapshot,
    base_pos: usize,
};

/// Native DFlash2 per-request speculation state (draft rate, lookup counters, prefill snapshot,
/// round phase timings, cost gate, and plain-tick accounting).
pub const NativeDflashState = struct {
    enabled: bool = false,
    draft_rate: f32 = 0.8,
    lookup: struct { rounds: u64 = 0, landed: u64 = 0 } = .{},
    prefill_window: ?SpecWindow = null,
    round: struct { drafted: u64 = 0, draft_ns: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
    gate: spec_cost_gate.Gate = .{},
    plain: struct { ticks: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
};

pub const DflashTrace = struct {
    pub const LOG_EVERY: u32 = 16;
    pub const Phase = enum(u4) { assist, head, verify, accept, append, gap };
    pub const N_PHASES = @typeInfo(Phase).@"enum".field_names.len;

    rounds: u32 = 0,
    ns: [N_PHASES]u64 = @splat(0),
    accepted: u64 = 0,

    pub fn add(self: *DflashTrace, phase: Phase, dur_ns: u64) void {
        self.ns[@backingInt(phase)] += dur_ns;
    }

    pub fn endRound(self: *DflashTrace, accepted_n: u32) bool {
        self.rounds += 1;
        self.accepted += accepted_n;
        return self.rounds >= LOG_EVERY;
    }

    pub fn avgMs(self: *const DflashTrace, phase: Phase) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.ns[@backingInt(phase)])) /
            (@as(f64, @floatFromInt(self.rounds)) * 1e6);
    }

    pub fn totalAvgMs(self: *const DflashTrace) f64 {
        if (self.rounds == 0) return 0.0;
        var total: u64 = 0;
        for (self.ns) |v| total += v;
        return @as(f64, @floatFromInt(total)) / (@as(f64, @floatFromInt(self.rounds)) * 1e6);
    }

    pub fn reset(self: *DflashTrace) void {
        self.* = .{};
    }
};

/// External DFlash block-drafter acceptance, calibration, cost-gate window, and per-phase trace state.
pub const DflashState = struct {
    wall_ms: f64 = 0,
    gate_window: dflash_policy.DflashGateWindow = .{},
    drafts_verified: u64 = 0,
    calib: dflash_policy.Calibration = .{},
    round_width: u32 = 0,
    attempted: u64 = 0,
    accepted_tokens: u64 = 0,
    trace: DflashTrace = .{},
    gap_watch: ?io_util.Stopwatch = null,
};

/// Prompt-lookup drafting counters, suffix index, and smoothed yield EMAs for MTP rounds.
pub const MtpLookupState = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    idx: ?mtp_lookup.Index = null,
    gen: usize = 0,
    ema: f32 = @floatFromInt(mtp_lookup.MAX_DRAFT),
    round_ema: f32 = 0,
    round_drafted_ema: f32 = 0,
    after_lookup: bool = false,
    streak: bool = false,
};

/// Adaptive MTP depth moving window and promotion-cooldown state.
pub const MtpDepthWindow = struct {
    drafted: [spec_types.MTP_DEPTH_WINDOW]u8 = @splat(0),
    accepted: [spec_types.MTP_DEPTH_WINDOW]u8 = @splat(0),
    idx: u32 = 0,
    rounds_since_switch: u32 = 0,
    promote_cooldown: u32 = 0,
};

/// Two-chunk MTP extension counter and dry-spell cooldown gate.
pub const MtpExtGate = struct {
    rounds: u64 = 0,
    dry_streak: u32 = 0,
    cooldown: u32 = 0,
};

pub const DrafterStats = struct {
    rounds: u64 = 0,
    plain: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    rows_hist: [drafter_rows.max_drafts + 2]u32 = @splat(0),
    mask_ns: u64 = 0,
    serial: u64 = 0,
    copy_rounds: u64 = 0,
    copy_drafted: u64 = 0,
    copy_accepted: u64 = 0,
    group_plain: u64 = 0,
    group_plain_ns: u64 = 0,
    group_plain_cap: u64 = 0,
    group_plain_gain: u64 = 0,
    group_plain_inelig: u64 = 0,
    group_plain_gate: u64 = 0,
    group_refused_drafts: u64 = 0,
    group_refused_exp_tok: f64 = 0,
};

pub const DrafterSpecMetrics = struct {
    total_plain: u64,
    total_tokens: u64,
    total_ns: u64,
    per_round: f64,
    per_draft_pct: f64,
    draft_ms: f64,
    verify_ms: f64,
    round_ms: f64,
    tok_s: f64,
    mask_ms: f64,
};

/// Honest block-drafter summary metrics: folds grouped plain slot-ticks into `total_plain`,
/// `total_tokens`, and `total_ns` without double-counting solo `plain` rounds, and guards `rounds == 0`.
pub fn drafterSpecMetrics(st: DrafterStats) DrafterSpecMetrics {
    const total_plain = st.plain + st.group_plain;
    const total_tokens = st.rounds + st.accepted + st.group_plain;
    const total_ns = st.draft_ns + st.verify_ns + st.group_plain_ns;
    const rounds: f64 = @floatFromInt(st.rounds);
    return .{
        .total_plain = total_plain,
        .total_tokens = total_tokens,
        .total_ns = total_ns,
        .per_round = if (st.rounds > 0) @as(f64, @floatFromInt(st.accepted)) / rounds else 0.0,
        .per_draft_pct = if (st.drafted > 0) 100.0 * @as(f64, @floatFromInt(st.accepted)) / @as(f64, @floatFromInt(st.drafted)) else 0.0,
        .draft_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.draft_ns)) / rounds / 1e6 else 0.0,
        .verify_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.verify_ns)) / rounds / 1e6 else 0.0,
        .round_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.draft_ns + st.verify_ns)) / rounds / 1e6 else 0.0,
        .tok_s = if (total_ns > 0) @as(f64, @floatFromInt(total_tokens)) * 1e9 / @as(f64, @floatFromInt(total_ns)) else 0.0,
        .mask_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.mask_ns)) / rounds / 1e6 else 0.0,
    };
}

/// Tagged runtime speculation state owned by a decoding `Slot` / `DecodeState`.
/// Replaces ad-hoc field inspection across `Slot`, `group_sched`, and `decode_tick`.
pub const SpecState = union(enum) {
    none: void,
    mtp: MtpRef,
    drafter: DrafterRef,
    dflash: DflashRef,

    pub const MtpRef = struct {
        head: drafter.Drafter,
        cache: ?*drafter.Drafter.Cache,
        disabled: bool,
    };

    pub const DrafterRef = struct {
        policy: *drafter_rows.Policy,
        stats: *DrafterStats,
        diag: drafter_rows.Diag,
        disabled: bool,
    };

    pub const DflashRef = struct {
        model: *dflash_mod.DflashModel,
        state: *DflashState,
        native: *NativeDflashState,
        disabled: bool,
    };

    pub fn paradigm(self: SpecState) spec_kind.SpecParadigm {
        return switch (self) {
            .none => .none,
            .mtp => .autoregressive_mtp,
            .drafter => .parallel_block,
            .dflash => .legacy_dflash,
        };
    }

    pub fn isDisabled(self: SpecState) bool {
        return switch (self) {
            .none => true,
            .mtp => |m| m.disabled,
            .drafter => |d| d.disabled,
            .dflash => |df| df.disabled,
        };
    }
};

// ── Decode tick profiler & throughput telemetry ──

pub fn tickUbenchN(raw: ?[*:0]const u8) u32 {
    const v = raw orelse return 0;
    if (v[0] == '0') return 0;
    return std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch 0;
}

var tick_ubench_left: ?u32 = null;

pub fn tickUbenchArmed() bool {
    if (tick_ubench_left == null) {
        tick_ubench_left = tickUbenchN(std.c.getenv("SUSHI_DECODE_TICK_UBENCH"));
    }
    return tick_ubench_left.? > 0;
}

fn tickUbenchConsume() void {
    if (tick_ubench_left) |*n| {
        if (n.* > 0) n.* -= 1;
    }
}

pub const TickKind = enum(u2) { fwd, sample, resolve, eval };

pub const TickProf = struct {
    on: bool,
    wall: io_util.Stopwatch,
    ns: [4]u64 = @splat(0),

    pub fn begin() TickProf {
        if (!tickUbenchArmed()) return .{ .on = false, .wall = undefined };
        return .{ .on = true, .wall = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io()) };
    }

    pub fn mark(self: *const TickProf) u64 {
        if (!self.on) return 0;
        return self.wall.read();
    }

    pub fn add(self: *TickProf, kind: TickKind, t0: u64) void {
        if (!self.on) return;
        self.ns[@backingInt(kind)] += self.wall.read() - t0;
    }

    pub fn finish(self: *TickProf) void {
        if (!self.on) return;
        const wall = self.wall.read();
        const fwd = self.ns[@backingInt(TickKind.fwd)];
        const sample = self.ns[@backingInt(TickKind.sample)];
        const resolve = self.ns[@backingInt(TickKind.resolve)];
        const eval = self.ns[@backingInt(TickKind.eval)];
        const accounted = fwd + sample + resolve + eval;
        const rest = if (wall > accounted) wall - accounted else 0;
        const ms = struct {
            fn f(n: u64) f64 {
                return @as(f64, @floatFromInt(n)) / 1e6;
            }
        }.f;
        log.info("[tick-ubench] wall={d:.3} ms fwd={d:.3} sample={d:.3} resolve={d:.3} eval={d:.3} rest={d:.3}\n", .{
            ms(wall),
            ms(fwd),
            ms(sample),
            ms(resolve),
            ms(eval),
            ms(rest),
        });
        tickUbenchConsume();
    }
};

/// Throughput in tokens/sec. Returns 0 when no time elapsed so unmeasured paths
/// report 0 rather than inf / NaN.
pub fn tokensPerSec(tokens: u64, elapsed_ns: u64) f64 {
    if (elapsed_ns == 0) return 0.0;
    const tok_f: f64 = @floatFromInt(tokens);
    const ns_f: f64 = @floatFromInt(elapsed_ns);
    return tok_f * @as(f64, @floatFromInt(std.time.ns_per_s)) / ns_f;
}

/// True prefill compute throughput: divides by the tokens actually pushed through
/// the model (prompt minus the prefix served from KV cache).
pub fn prefillTokensPerSec(prompt_tokens: u32, cached_tokens: u32, prefill_ns: u64) f64 {
    const uncached: u32 = if (prompt_tokens > cached_tokens) prompt_tokens - cached_tokens else 0;
    return tokensPerSec(uncached, prefill_ns);
}

/// The engine's GPU time since the last request's line, as Metal timed its command buffers (`took`: busy and
/// idle-between-passes ns): every row's work in that window, so one request's own only when it ran alone. Null when
/// the window ran none.
pub fn gpuShareLine(buf: []u8, took: [2]u64) ?[]const u8 {
    if (took[0] + took[1] == 0) return null;
    return std.fmt.bufPrint(buf, "GPU busy {d} ms, idle between passes {d} ms ({d}% busy) since the last request's line", .{ took[0] / std.time.ns_per_ms, took[1] / std.time.ns_per_ms, took[0] * 100 / (took[0] + took[1]) }) catch null;
}

pub fn logEngineStats(req: u64) void {
    if (mlx.engine.enabled) {
        const e = mlx.engine.stats();
        var gpu_buf: [128]u8 = undefined;
        if (gpuShareLine(&gpu_buf, mlx.engine.gpuTimeTaken())) |line| log.info("  [engine] {s} req={d}\n", .{ line, req });
        log.debug("  [engine] since load: {d} dispatches, {d} command buffers, {d} waits, {d} imports, {d} kernel keys built, {d} lends ({d} of a weight the engine wraps), {d} ops on MLX, {d} calls refused; slice updates {d} in place, {d} copied; pool {d} MB, {d} free, {d} asked by tensors in use, {d} buffers released for the budget; {d} kernels compiled after the load; GPU busy {d} ms, idle between passes {d} ms; pauses under 20 us / 100 us / 1 ms / longer: {d} ({d} ms) / {d} ({d} ms) / {d} ({d} ms) / {d} ({d} ms); before other / forward / draft / verify / round end: {d} / {d} / {d} / {d} / {d} ms; {d} MLX calls\n", .{ e.dispatches, e.submits, e.waits, e.imports, mlx.engine.kernelKeyBuilds(), e.lends, e.mapped_lends, mlx.engine.mlx_ops, mlx.engine.refusals, e.updates_in_place, e.updates_copied, e.pool_bytes >> 20, e.pool_free >> 20, e.pool_asked >> 20, e.pool_evictions, mlx.engine.latePipelines(), e.gpu_busy_ns / std.time.ns_per_ms, e.gpu_gap_ns / std.time.ns_per_ms, e.gpu_gap_count[0], e.gpu_gap_sum[0] / std.time.ns_per_ms, e.gpu_gap_count[1], e.gpu_gap_sum[1] / std.time.ns_per_ms, e.gpu_gap_count[2], e.gpu_gap_sum[2] / std.time.ns_per_ms, e.gpu_gap_count[3], e.gpu_gap_sum[3] / std.time.ns_per_ms, e.gpu_gap_phase[0] / std.time.ns_per_ms, e.gpu_gap_phase[1] / std.time.ns_per_ms, e.gpu_gap_phase[2] / std.time.ns_per_ms, e.gpu_gap_phase[3] / std.time.ns_per_ms, e.gpu_gap_phase[4] / std.time.ns_per_ms, mlx.engine.mlxCalls() });
        mlx.engine.logKernelProfile(1);
        mlx.engine.logPoolPeakTrace();
    }
    logMlxCalls();
}

pub fn logMlxCalls() void {
    if (!mlx.callNamesTraced()) return;
    var names: std.ArrayList(mlx.NameCount) = .empty;
    defer names.deinit(std.heap.c_allocator);
    mlx.callsByName(&names, std.heap.c_allocator) catch return;
    log.debug("  [mlx-calls] {d} since the process began\n", .{mlx.calls.load(.monotonic)});
    for (names.items) |n| log.debug("  [mlx-calls] {s} {d}\n", .{ n.name, n.count });
}
