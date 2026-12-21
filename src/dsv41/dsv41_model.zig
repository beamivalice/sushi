//! DeepSeek-V4.1-Flash (`deepseek_v41`) model coordinator: `Model` state, weight load orchestration,
//! per-request / seat lifecycle, single-request forward pass (`extend`, `extendSpan`, `extendVision`,
//! `extendAhead`, `extendState`, `block`), CED replay, and DSpark main-stream commit / calibration.
//!
//! Tier-2 coordinator of the `src/dsv41/` model split: delegates weights/load/HC helpers to
//! `dsv41_weights.zig` (Tier 0), MLA attention/compression/indexer to `dsv41_mla.zig` (Tier 1), and
//! MoE/router/Engram/pipeline/settle to `dsv41_moe.zig` (Tier 1). Higher orchestrators live in
//! `dsv41_forward.zig`, `dsv41_snapshot.zig`, and `dsv41_warm.zig` (Tier 3) with zero facade re-exports.
const std = @import("std");
const mlx = @import("../mlx.zig");
const arm_trial = @import("../arm_trial.zig");
const arch_seats = @import("../arch/prefix_controller.zig");
const log = @import("../log.zig");
const timeline = @import("../timeline_trace.zig");
const builtin = @import("builtin");
const cfg_mod = @import("dsv41_config.zig");
pub const cfg_mod_max_engram = cfg_mod.max_engram;
const mlx_pages = @import("../mlx_pages.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const owned_mod = @import("../owned_weights.zig");
const model_weights = @import("../model_weights.zig");
const exl3 = @import("sushi_exl3");
const expert_usage = @import("../expert_usage.zig");
const transient_peak = @import("../transient_peak.zig");
const store_mod = @import("dsv41_store.zig");
const dsv41_offload = @import("dsv41_offload.zig");
pub const loop_mod = @import("dsv41_loop.zig");
pub const lora_mod = @import("dsv41_lora.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const fixed_ring = plan_api.fixed_ring;
const tp = @import("../tp.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Config = cfg_mod.Config;

const Ring = store_mod.Ring;
const LState = store_mod.LState;
const State = store_mod.State;

const SPAN = w_mod.SPAN;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const Lin = w_mod.Lin;
const Embed = w_mod.Embed;
const BankSet = w_mod.BankSet;
const Experts = w_mod.Experts;
const Layer = w_mod.Layer;
const EngramLayer = w_mod.EngramLayer;
const DsparkW = w_mod.DsparkW;
const Rope = w_mod.Rope;
const Opts = w_mod.Opts;
const Want = w_mod.Want;
const Trace = w_mod.Trace;
const Profile = w_mod.Profile;
const Inflight = w_mod.Inflight;
const BuiltBytes = w_mod.BuiltBytes;
const InitBatch = w_mod.InitBatch;
const Shared = w_mod.Shared;
const Unresolved = w_mod.Unresolved;
const Expand = w_mod.Expand;
const HcPrev = w_mod.HcPrev;

const RideSplit = mla.RideSplit;
const AttnSeg = mla.AttnSeg;
const DsKeys = mla.DsKeys;

/// The inputs a calibration capture reads off a forward, by the linears that consume them.
pub const TapKind = enum {
    /// attn_norm output: wq_a, wkv, the compressor projections and the indexer's weights projection.
    attn_in,
    /// q_norm output: wq_b and the indexer's wq_b.
    q_lora,
    /// The pooled, normed latent the indexer's key projection reads (index-key owners only).
    index_latent,
    /// The attention output after its fp8 round trip, `[L, o_groups, group_in]`: wo_a, one input per group.
    wo_a_in,
    /// The grouped projection's output `[L, o_groups * o_lora]`: wo_b.
    wo_b_in,
    /// ffn_norm output: the routed experts' gate and up, and the shared expert's.
    ffn_in,
    /// The shared expert's SwiGLU: its down projection.
    shared_act,
    /// The Engram rows `[L, cols * head_dim]`: the Engram wkv.
    engram_in,
    /// The final norm output, every row: the head.
    head_in,
    /// The mean of the hc copies entering a DSpark target layer `[L, dim]`: what the draft stages' main projection reads.
    dspark_in,
};

/// Reads a forward without changing it. Handles are valid for the call only; a sink that keeps one copies it.
pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: A) anyerror!void,
    /// The router's picks `idx` (`[L, k]` int32 expert ids) and the weights `wts` (`[L, k]` f32) the layer applies.
    routes: *const fn (ctx: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void,
    /// The routed experts' down-projection inputs `act` (`[n, inter]`, route weight applied) with the expert id of each row (`[n, 1]` int32).
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: A, ids: A) anyerror!void,
};

fn tapKindFromId(id: w_mod.TapId) TapKind {
    return switch (id) {
        .attn_in => .attn_in,
        .q_lora => .q_lora,
        .index_latent => .index_latent,
        .wo_a_in => .wo_a_in,
        .wo_b_in => .wo_b_in,
        .ffn_in => .ffn_in,
        .shared_act => .shared_act,
        .engram_in => .engram_in,
        .head_in => .head_in,
        .dspark_in => .dspark_in,
    };
}

fn tapInputBridge(raw: *anyopaque, layer: usize, id: w_mod.TapId, x: A) anyerror!void {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.input(t.ctx, layer, tapKindFromId(id), x);
}

fn tapRoutesBridge(raw: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.routes(t.ctx, layer, idx, wts);
}

fn tapExpertActBridge(raw: *anyopaque, layer: usize, act: A, ids: A) anyerror!void {
    const t: *const Tap = @ptrCast(@alignCast(raw));
    return t.expert_act(t.ctx, layer, act, ids);
}

/// The profile when it times this chunk (wide chunks only: decode keeps its schedule).
fn prof(m: *const Model, rows: usize) ?*Profile {
    return w_mod.profFor(m.profile, rows);
}

/// Whether the fused Metal kernels run on `sc` for `m`.
pub fn fusedOn(sc: *const Scope, m: *const Model) bool {
    return m.fused and mlx.streamIsGpu(sc.s);
}

fn tapInput(m: *const Model, layer: usize, kind: TapKind, x: A) !void {
    if (m.tap) |t| try t.input(t.ctx, layer, kind, x);
}

pub const Loop = struct {
    meta: loop_mod.Meta,
    depth: usize,
    entries: []w_mod.EntryW,
    core: []w_mod.LayerLora,
    coda: []w_mod.LayerLora,
    core_folded: []?w_mod.FoldedSlot = &.{},
    coda_folded: []?w_mod.FoldedSlot = &.{},
    folded_active: bool = false,
    folded_digest: u64 = 0,
    folded_rate_n: u32 = 0,
    folded_dspark_active: bool = false,
    folded_dspark_has_markov: bool = false,
    folded_dspark_has_extras: bool = false,
    folded_dspark_block_size: u32 = 0,
    folded_dspark_digest: u64 = 0,
    folded_dspark_rate_n: u32 = 0,
    digest: u64,
    resident_bytes: u64 = 0,
    cd_omega: f32 = 0,
    cd_ref: loop_mod.CdRef = .prev,
    /// Single-request forwards apply LoopCD-Hidden iff `cd_on` is true (stamped from request thinking state).
    cd_on: bool = true,
    /// Token-level adaptive early-exit threshold (`(0.0, 1.0)` active; `0` = disabled; `1` from CLI/settings/env resolves to `0`).
    early_exit_cos: f32 = 0,
    /// Fixed Cooler owner for previous pass hidden state when `use_fixed` is true and early exit is active.
    early_exit_prev_x: ?A = null,
    /// Telemetry counters for eligible decode steps and early-exited steps.
    early_exit_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    early_exit_eligible_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Internal opt-in sliding/capped KV window for extra loop passes (`q >= 1`); 0 = full context (default).
    ring_window: u32 = 0,
    /// Conditional Cooler owners for saving `q = 0`'s post-core `Selection` across `q >= 1` when
    /// `needsCodaSelection` holds (`0` bytes on stock and real DSv4.1 where `core_end` is an index source).
    coda_sel_topk: [store_mod.max_joined_slots]?A = @splat(null),
    coda_sel_cand_i32: [store_mod.max_joined_slots]?A = @splat(null),
    coda_sel_cand_bool: [store_mod.max_joined_slots]?A = @splat(null),

    pub const EarlyExitSummary = struct {
        exited: u64,
        eligible: u64,
        rate_pct: f64,
    };

    pub fn earlyExitActive(self: *const Loop) bool {
        return !tp.on() and self.depth >= 3 and std.math.isFinite(self.early_exit_cos) and self.early_exit_cos > 0.0;
    }

    pub fn earlyExitSummary(self: *const Loop) EarlyExitSummary {
        const exited = self.early_exit_steps.load(.monotonic);
        const eligible = self.early_exit_eligible_steps.load(.monotonic);
        const rate = if (eligible > 0) (@as(f64, @floatFromInt(exited)) * 100.0) / @as(f64, @floatFromInt(eligible)) else 0.0;
        return .{ .exited = exited, .eligible = eligible, .rate_pct = rate };
    }

    pub fn resetEarlyExitStats(self: *Loop) void {
        self.early_exit_steps.store(0, .monotonic);
        self.early_exit_eligible_steps.store(0, .monotonic);
    }

    pub fn needsCodaSelection(self: *const Loop, c: *const Config) bool {
        return self.depth > 1 and self.ring_window > c.window and self.meta.core_end < c.layers and !c.isIndexSource(self.meta.core_end);
    }

    pub fn cdPass(self: *const Loop) ?usize {
        return if (self.cd_on) loop_mod.cdRefPass(self.cd_omega, self.cd_ref, self.depth) else null;
    }

    pub fn cdArmed(self: *const Loop) bool {
        return loop_mod.cdRefPass(self.cd_omega, self.cd_ref, self.depth) != null;
    }

    pub fn extraLayers(self: *const Loop) usize {
        return loop_mod.extraLayers(self.meta, self.depth);
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: Config,
    on_engine: bool,
    lookup_ablation: ?@import("../ablation.zig").Active = null,
    profile_registry: ?*const @import("../ablation.zig").Registry = null,
    adaptive_tp: bool = false,
    adaptive_modes: ?struct { ctx: *anyopaque, full_inter: u32, full_markov_head: A = none, release: *const fn (*Model) void } = null,
    act: mlx.mlx_dtype,
    qat_on: bool,
    embed: Embed,
    /// f32 `[vocab, dim]`, or a trellis bank.
    head: Lin,
    norm: A,
    layers: []Layer,
    experts: Experts = .{ .resident = &.{} },
    engrams: []EngramLayer = &.{},
    hash: ?engram.Hash = null,
    token_map: []u32 = &.{},
    rope_plain: Rope,
    rope_yarn: Rope,
    dspark: ?DsparkW = null,
    /// Set while the backbone layers load (`Opts.drop`).
    drop: ?*const expert_usage.Drop = null,
    /// Arrays made at load (casts, views, stacks); freed in `deinit`.
    owned: std.ArrayList(A) = .empty,
    /// Bytes this load built in owned regions rather than read from the shards: widened f32 tensors, shared stacks,
    /// the DSpark ragged storage.
    built: BuiltBytes = .{},
    /// The decode state while no request holds it: between requests it is the last one's, parked for the next turn's
    /// rollback (`dsv41_prefix.Live`). A request takes it at its first forward (`bind`).
    dec_state: ?State = null,
    /// The slot request whose state the model runs; null runs `dec_state`.
    bound: ?*Request = null,
    /// The request whose prefill runs over released decoder pools (`dsv41_borrow.Lease`): they stay released until its
    /// own decode-width forward or its end.
    lessee: ?*const Request = null,
    /// Tests: the error the next `pipeDrain` returns, its ring left as it was.
    drain_fault: if (builtin.is_test) ?anyerror else void = if (builtin.is_test) null else {},
    /// Tests: named intermediates of a chunk.
    trace: ?*Trace = null,
    /// A calibration capture's view of the linears' inputs.
    tap: ?Tap = null,
    /// The fused Metal kernels of `dsv41_kernels.zig` serve where they apply; off, the op chains they replace
    /// run (the tests' reference arm). The kernels need the GPU stream either way.
    fused: bool = true,
    /// Wide spans take the f16 core (`kernels.attnWide`): faster, and f16 scores change the output, so it is off
    /// until a KLD run clears it.
    attn_f16: bool = false,
    /// The fused attention kernel's products run on the matrix units where the GPU has them (`kernels.attnNaxFits`) and
    /// the load's trial passed (`setAttnNax`); off, the SIMD kernel serves (the tests' oracle arm).
    attn_nax: bool = true,
    /// The decode indexer's packed scans run on the matrix units (`kernels.indexScoresPackedNax`) where the GPU has them and
    /// the load's trial gave the scalar kernel's bits (`setIndexNax`); off, the scalar kernel serves. Same bytes either way.
    index_nax: bool = true,
    /// A wide block's hyper-connection mixes run on the matrix units (`kernels.hcMixNax`) where the stream fits and the
    /// load's trial passed (`setHcMixNax`); off, the ALU kernel serves, whose mixes are the decode stage's bytes.
    hc_mix_nax: bool = true,
    /// Keys from which a one-row packed scan takes the matrix units; the load lowers it to make that pipeline.
    index_nax_keys: usize = 16384,
    /// A wide span's attention kernel stores the heads as `wo_a` takes them; off, the op chain does (the tests' oracle).
    attn_epilogue: bool = true,
    /// A wide chunk's shared expert rides the routed prefill launches where the trellis chain takes it there; off, it runs
    /// as a chain of its own (the tests' oracle).
    shared_fold: bool = true,
    /// TEMPORARY A/B: a decode-width pass reads its Engram rows ahead (`prefetchEngram`).
    decode_engram_ahead: bool = true,
    /// A DSpark round's trunk linears give a row the same bytes at every verify width, a one-row round included, so greedy
    /// text does not depend on the round mix (`SUSHI_DSV41_DSPARK_EXACT=0` takes the faster arms, which sum by width).
    dspark_exact: bool = true,
    /// Head-less lookup speculation (`lookup_spec.zig`, default on for width-exact `--no-mtp` loads): verify rounds from
    /// lookups, no DSpark stages. Backbone window rings carry `ring_slack` (`hasVerifySlack`) so verify rolls back,
    /// while `st.ds` and `verify_mh` stay unallocated (`dspark == null`).
    lookup_spec: bool = false,
    /// The load joins requests as rows of one decode forward (`extendRows`), so a one-row step takes the exact arm.
    serves_rows: bool = false,
    /// Cache-aware joined row ceiling (0 = full hardware `maxJoinedRows`); set on streamed loads with partial expert caches.
    joined_rows_cap: usize = 0,
    /// With joined rows, the model's own state is lent (`lendOwn`): a forward that carries no slot request (a warm, a
    /// test, a tool's run) runs it, as every forward does at one row.
    own_lent: bool = false,
    /// The conversations a load that joins rows keeps live between their turns, fixed at load (`setSeats`); none at one
    /// row, where `dec_state` is the one.
    seats: []Seat = &.{},
    /// SSD KV-offload runtime; attached by serving, destroyed after all states free their slots.
    kv_offload: ?*dsv41_offload.Runtime = null,
    /// Entry ID whose `.kvp` sidecar was restored inline during the most recent disk lookup
    /// (verified and consumed by `dsv41_prefix.restoreKvOffloadSidecar` after `restore_end` unbinds).
    last_kvp_restored_entry: u64 = 0,
    /// Counts each take and park of a seat (`Seat.used`).
    seat_clock: u64 = 0,
    /// The launch mode of the trellis linears of the pass in flight (`arm` sets it).
    rows: exl3.project_rows.Mode = .{},
    /// Set on off-ledger forwards (`static_ledger == null`) where `dsv41_borrow.beforeForward` may
    /// lend a decoder pool on one rank under local headroom pressure, so all ranks stay on whole chunks.
    borrowable_pools: bool = false,
    /// Optional override for `rowsOf(.rows).lm_head_nax` (null = `!self.dspark_exact`).
    /// Callers may opt unseeded non-greedy joined ticks into `lm_head_nax = true` via `pushRowsLmHeadNax`
    /// without breaking seeded/greedy bit-identity.
    rows_lm_head_nax: ?bool = null,
    /// The next chunk's Engram rows, read while this one runs; the next pass takes them when its row ids are the same.
    engram_ahead: ?*engram.Prefetch = null,
    /// Table-0 Engram warmup started during solo `draftPass` to populate `engrams[0].table.cache` before Layer 1.
    /// Kept separate from `engram_ahead` so `prefetchEngram` never cancels or blocks on it before Layer 0 submits.
    draft_engram_warm: ?*engram.Prefetch = null,
    /// Persistent worker pool for Engram prefetch and multi-part shard preads.
    engram_pool: ?*engram.ReadPool = null,
    engram_ahead_used: u64 = 0,
    /// Prefill chunks that left state only (`extendState`).
    state_only_used: u64 = 0,
    /// A one-row decode hands its logits back unevaluated when the caller asks (`ForwardCtx.lazy_logits`); off, the
    /// head is waited on as every other pass's is (the tests' oracle).
    lazy_head: bool = true,
    /// The next pass's caller evaluates a value computed from its logits at once, so `finishPass` need not wait for them
    /// (a one-row decode, a DSpark verify).
    defer_head: bool = false,
    /// Passes whose logits `finishPass` handed back unevaluated.
    heads_deferred: u64 = 0,
    /// A decode forward queues layer 0 behind the computation of its token before the host reads it (`extendLazy`);
    /// off, the token is read first (the tests' oracle).
    lazy_start: bool = true,
    /// `ownBegin`s open on this model, and whether the engine's scope was open before the first of them.
    own_depth: u32 = 0,
    own_side: mlx.engine.Makers = .{ .was = false },
    /// Decode forwards that queued layer 0 ahead of their token.
    lazy_starts: u64 = 0,
    /// Host time the forwards waited on Engram rows, and the decode forwards since the last report.
    engram_wait_ns: u64 = 0,
    engram_forwards: u64 = 0,
    /// Keys per pass of the streamed index top-k; a test lowers it to stream a tiny context.
    index_stream_tile: usize = mla.INDEX_STREAM_TILE,
    /// Tests: false keeps the compressed and index rows in the activation dtype, the packed form's reference.
    pack_kv: bool = true,
    route_stats: ?*RouteStats = null,
    /// Tests: each layer completes on the GPU before the next is built, the decode schedule's reference.
    sync_layers: bool = false,
    /// Prefill layers allowed in flight: a layer is submitted, not waited on, and the host waits only for the oldest of
    /// more than `pipe_depth`. 0 waits on every layer (the tests' reference).
    pipe_depth: usize = cfg_mod.prefill_pipe_depth,
    pipe: Inflight = .{},
    /// TEMPORARY A/B: a decode-width STQ layer queues its routed chain from the stream's cache map before the host
    /// reads its picks (`Experts.Spec`); off, it waits for them.
    route_spec: bool = true,
    /// A decode block's attention launches its first row apart from the rest (`DecodeArgs.apart`): set by the warm.
    attn_apart: bool = false,
    /// Layers ahead whose picks a layer's router input predicts for the expert prefetch (`Experts.Hook.prefetch`), for a
    /// forward of 2 or more rows (a one-row step pays more for the prediction than it saves); 0 turns it off. Each row
    /// asks for its `prefetch_m` best uncached of its `prefetch_n` ranked.
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    /// Layers a pass may rebuild, plus a third of the layers built so far, before it stops queueing: a cold pool misses
    /// on most layers, and each miss costs the successor's work twice.
    route_spec_rebuilds: u32 = 3,
    /// Cross-forward speculative routing regime persisted across decode ticks (streamed loads only; zero GPU memory).
    spec_history: moe_mod.SpecHistory = .{},
    /// CED: the decoder's first layer (`Config.cedSplit`); null where the layout has none (and in tests, the full
    /// forward a CED prefill's encoder state is checked against).
    ced_split: ?usize = null,
    /// Diagnostic (`SUSHI_DSV41_PREFILL_PROFILE`): a wide chunk evaluates after every stage and logs where its time went.
    profile: ?*Profile = null,
    /// Fixed Cooler blocks for logits, input ids, and the empty-slot placeholder (zero pool asks in forwards/captures).
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    logits_rows: c_int = cfg_mod.ring_slack,
    ids_fixed: ?A = null,
    placeholder: ?A = null,
    pass_fixed: ?*store_mod.PassFixed = null,
    plans: ?*@import("dsv41_plan.zig").Plans = null,
    recorded: ?*@import("dsv41_plan.zig").Plans = null,
    /// Transient batching/indexing state alive only during `init` (null once `init` returns).
    init_batch: ?*InitBatch = null,
    /// Tensor-parallel head sharding and greedy argmax/logprobs state.
    skip_head: bool = false,
    vocab_lo: u32 = 0,
    vocab_hi: u32 = 0,
    head_plan: ?tp.SlicePlan = null,
    greedy_head: bool = false,
    use_suppress: bool = false,
    want_logprobs: bool = false,
    suppress_slice: ?A = null,
    suppress_src: ?*anyopaque = null,
    /// Cached full `[vocab, rank]` Markov head for static TP (`adaptive_modes == null`), gathered once
    /// from sharded `ds.markov_head` via `allGatherVocabNative` (preserving BF16 dtype). Followers latch
    /// `full_markov_head_cached` without retaining the full tensor so subsequent drafts stay in lockstep.
    full_markov_head: ?A = null,
    full_markov_head_src: ?*anyopaque = null,
    full_markov_head_cached: bool = false,
    prefill_int8: bool = false,
    /// `--loop`: attached Cooler-native looped reasoning weights and schedule; null when off (stock path).
    loop: ?*Loop = null,
    /// `--loop`: current core pass index `q` while `runLayers` / `runLayersRows` runs the core (0 outside core).
    /// Read by calibration taps (`dsv41_loop_fold`) to filter adapted visits (`q >= 1` or `coda`).
    loop_pass: usize = 0,
    /// Test hook: records every logical visit index executed by `passLayer`.
    visits_built: if (builtin.is_test) ?*std.ArrayList(usize) else void = if (builtin.is_test) null else {},

    /// Does this load's state carry verify rollback slack (`ring_slack` rows on backbone rings and `verify_pend_*`)?
    /// True for both DSpark stages and head-less lookup speculation. Stage rings (`st.ds`), `verify_mh`, and
    /// `PassFixed.targets` are gated on `m.dspark != null` alone.
    pub fn hasVerifySlack(self: *const Model) bool {
        return self.dspark != null or self.lookup_spec;
    }

    /// Are the stages themselves loaded and drafting? What reads a stage's weights or window asks this, not `hasVerifySlack`.
    pub fn drafting(self: *const Model, st: *const State) bool {
        return self.dspark != null and st.ds.len > 0;
    }

    pub fn vocabSharded(self: *const Model) bool {
        return self.head_plan != null and self.head_plan.?.headShardActive();
    }

    pub fn localVocab(self: *const Model) usize {
        return @intCast(self.vocab_hi - self.vocab_lo);
    }

    /// What a forward is for: it alone picks the arm the trellis linears launch on (`rowsOf`).
    pub const Forward = enum {
        /// A prefill chunk, or any forward whose rows no later forward has to repeat bit for bit.
        prefill,
        /// One row of decode.
        step,
        /// A single request's verify chunk. Joined verification uses `.rows`.
        verify,
        /// Requests joined as rows of one decode forward (`extendRows`).
        rows,
    };

    /// A step beside a drafter and a verify row are one token by two roads, so both take the arm whose rows have
    /// their one-row bytes at every width a verify accepts (`Mode.wide`: on a machine with matrix units the rows past
    /// `PROJECT_ROWS_MAX` stay on that arm). With no drafter there are no rounds, and a step keeps the one-row arm
    /// that costs less, unless the load joins requests as rows: a joined row is its request's step by two roads too.
    /// The mode moves the trellis linears only: on a layout that is not `widthExact` the rows still differ by width.
    pub fn rowsOf(self: *const Model, kind: Forward) exl3.project_rows.Mode {
        return switch (kind) {
            .prefill => .{},
            .step => .{ .exact = (self.hasVerifySlack() and self.dspark_exact) or self.serves_rows, .lm_head_nax_all = self.hasVerifySlack() },
            .verify => .{ .exact = self.dspark_exact, .wide = true, .lm_head_nax_all = self.hasVerifySlack() },
            .rows => .{
                .exact = true,
                .wide = true,
                .lm_head_nax = self.rows_lm_head_nax orelse !self.dspark_exact,
                .lm_head_nax_all = self.hasVerifySlack(),
                .i8_row32 = !w_mod.exact_matmul,
            },
        };
    }

    /// The most rows one joined forward takes on this GPU: `JOINED_NARROW_ROWS` (192) on NAX (`1..16` BF16 NAX,
    /// `17..64` `projectRowsI8`, `65..192` dense GEMM + sorted NAX MoE) and `16` on SIMD. Reads no runtime cap field
    /// so uninitialized-model unit tests remain valid.
    pub fn maxJoinedRows(self: *const Model) usize {
        const mode = self.rowsOf(.rows);
        if (mode.i8_row32 and exl3.kernels.gemmNaxOn()) return w_mod.JOINED_NARROW_ROWS;
        return @intCast(exl3.project_rows.rowsMax(mode));
    }

    /// The live joined-row ceiling for this load: `maxJoinedRows()` on resident loads, or `joined_rows_cap` on streamed
    /// loads with partial expert caches.
    pub fn servedJoinedRows(self: *const Model) usize {
        const hw = self.maxJoinedRows();
        return if (self.joined_rows_cap > 0) @min(hw, self.joined_rows_cap) else hw;
    }

    /// The widest verify the trellis arm keeps exact: 16 on a machine with matrix units, 8 without, where the trunk
    /// linears leave the multi-row arm past `PROJECT_ROWS_MAX` for the sorted GEMM and its other sum order. Its rows
    /// are their one-row step's bits on a `widthExact` layout only.
    pub fn exactVerifyRows(self: *const Model) usize {
        return @intCast(@min(exl3.project_rows.rowsMax(self.rowsOf(.verify)), exl3.project_rows.exactRowsMax()));
    }

    /// The model's forwards are `kind`'s from here to `Armed.end`, which puts back what it found. The one writer of
    /// `rows` and `defer_head`.
    pub fn arm(self: *Model, kind: Forward) Armed {
        const was: Armed = .{ .m = self, .rows = self.rows, .defer_head = self.defer_head, .prefill_int8 = self.prefill_int8 };
        self.rows = self.rowsOf(kind);
        self.defer_head = false;
        self.prefill_int8 = (kind == .prefill);
        return was;
    }

    pub const Armed = struct {
        m: *Model,
        rows: exl3.project_rows.Mode,
        defer_head: bool,
        prefill_int8: bool,

        /// The caller takes its verdict from a value built on the logits, whose evaluation waits for the head.
        pub fn lazyHead(self: Armed, on: bool) void {
            self.m.defer_head = on and self.m.lazy_head;
        }

        pub fn end(self: Armed) void {
            self.m.rows = self.rows;
            self.m.defer_head = self.defer_head;
            self.m.prefill_int8 = self.prefill_int8;
        }
    };

    pub const RowsLmHeadNax = arch_seats.ScopedOptBool;

    /// Scoped override of `rowsOf(.rows).lm_head_nax` until `end()`.
    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        return arch_seats.ScopedOptBool.push(&self.rows_lm_head_nax, v);
    }

    /// A scope over this model's allocator and stream, launching trellis linears in the mode of the pass in flight.
    pub fn scope(self: *const Model) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    /// Type-erased tap bridge for leaf modules (`dsv41_weights`, `dsv41_mla`, `dsv41_moe`).
    pub fn tapSink(self: *const Model) ?w_mod.TapSink {
        const ptr = &(self.tap orelse return null);
        return .{
            .ctx = @ptrCast(@constCast(ptr)),
            .input = tapInputBridge,
            .routes = tapRoutesBridge,
            .expert_act = tapExpertActBridge,
        };
    }

    pub fn loadCtx(self: *Model) w_mod.LoadCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .on_engine = self.on_engine,
            .act = self.act,
            .drop = self.drop,
            .owned = &self.owned,
            .built = &self.built,
            .init_batch = self.init_batch,
            .layers = &self.layers,
            .engrams = &self.engrams,
            .hash = &self.hash,
            .token_map = &self.token_map,
            .engram_pool = &self.engram_pool,
            .dspark = &self.dspark,
        };
    }

    pub fn sharedLayer(self: *const Model, li: usize, expand: ?Expand) w_mod.SharedLayer {
        return .{
            .ly = &self.layers[li],
            .li = li,
            .act = self.act,
            .fused = self.fused,
            .swiglu_limit = self.cfg.swiglu_limit,
            .tap = self.tapSink(),
            .expand = expand,
        };
    }

    pub fn attnCtx(self: *const Model) mla.AttnCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .layers = self.layers,
            .rope_plain = &self.rope_plain,
            .rope_yarn = &self.rope_yarn,
            .act = self.act,
            .qat_on = self.qat_on,
            .fused = self.fused,
            .on_engine = self.on_engine,
            .attn_f16 = self.attn_f16,
            .attn_nax = self.attn_nax,
            .index_nax = self.index_nax,
            .index_nax_keys = self.index_nax_keys,
            .index_stream_tile = self.index_stream_tile,
            .attn_epilogue = self.attn_epilogue,
            .attn_apart = self.attn_apart,
            .rows = self.rows,
            .prefill_int8 = self.prefill_int8,
            .max_joined_rows = self.maxJoinedRows(),
            .pass_fixed = self.pass_fixed,
            .trace = self.trace,
            .tap = self.tapSink(),
            .profile = self.profile,
            .kv_offload = self.kv_offload,
            .sp_index = spIndexRows(),
        };
    }

    pub fn moeCtx(self: *const Model) moe_mod.MoeCtx {
        return .{
            .gpa = self.gpa,
            .s = self.s,
            .cfg = &self.cfg,
            .layers = self.layers,
            .experts = &self.experts,
            .dspark = if (self.dspark) |*ds| ds else null,
            .act = self.act,
            .fused = self.fused,
            .shared_fold = self.shared_fold,
            .sync_layers = self.sync_layers,
            .route_spec = self.route_spec,
            .route_spec_rebuilds = self.route_spec_rebuilds,
            .prefetch_lead_rows = self.prefetch_lead_rows,
            .prefetch_n = self.prefetch_n,
            .prefetch_m = self.prefetch_m,
            .pipe_depth = self.pipe_depth,
            .rows = self.rows,
            .prefill_int8 = self.prefill_int8,
            .engram_shard = engramShard(),
            .trace = self.trace,
            .tap = self.tapSink(),
            .profile = self.profile,
            .loop_meta = if (self.loop) |lp| lp.meta else null,
            .loop_depth = if (self.loop) |lp| lp.depth else 1,
        };
    }

    pub fn pipeCtx(self: *Model) moe_mod.PipeCtx {
        return .{
            .s = self.s,
            .pipe = &self.pipe,
            .pipe_depth = self.pipe_depth,
            .drain_fault = if (builtin.is_test) &self.drain_fault else {},
        };
    }

    /// An STQ layer's structural key at `(li, p0, L)` for `plan.frame` and plan position pruning.
    pub const LayerKey = struct {
        layer: usize,
        rows: usize,
        exact_rows: bool,
        wide_rows: bool,
        first: bool,
        win_full: bool,
        win_edge: bool,
        win_wrap: bool,
        pooled: bool,
        open: bool,
        tail_open: bool,
        closes: usize,
        arm: enum { none, dense, straddle, selected },
        cand_active: bool,
        cand_pad: bool,
        index_nax: bool,
        topk_split: bool,
        packed_scan: bool,
        attn_split: bool,
        attn_straddle: bool,
        has_img: bool,
        has_tail: bool,
        has_verify: bool,
        has_dspark: bool,
        attn_apart: bool,
        route_spec: bool,
        lora_active: bool,
        folded_active: bool,
    };

    pub fn extraRingWindow(self: *const Model) usize {
        const rw: u32 = if (self.loop) |lp| lp.ring_window else 0;
        return loop_mod.extraRingWindow(self.cfg.window, rw);
    }

    pub fn layerKey(self: *const Model, li: usize, p0: usize, L: usize, has_img: bool, has_tail: bool, has_verify: bool, has_dspark: bool) LayerKey {
        const c = &self.cfg;
        const r = self.layers[li].ratio;
        const w: usize = c.window;
        const ring_cap = w + cfg_mod.ring_slack;
        const nb = if (r > 0) (p0 + L) / r else 0;
        const has_idx = self.layers[li].idx != null;
        const cs = c.cand_source;
        const cand_active = cs >= 0 and blk: {
            const csu: usize = @intCast(cs);
            const r_cs = self.layers[csu].ratio;
            const nb_cs = if (r_cs > 0) (p0 + L) / r_cs else 0;
            break :blk (nb_cs + c.cand_block_size - 1) / @max(c.cand_block_size, 1) > c.cand_blocks;
        };
        const kk = @min(c.index_topk, nb);
        const gather_layer = cand_active and cs >= 0 and li > @as(usize, @intCast(cs));
        const topk_cols = if (gather_layer) c.cand_blocks * c.cand_block_size else nb;
        const idx_keys = if (gather_layer) @min(nb, topk_cols) else nb;
        const idx_big = if (gather_layer) (L >= 3 or idx_keys >= self.index_nax_keys) else (L >= 5 or nb >= self.index_nax_keys);
        const attn_split_fn = if (self.attn_nax or kernels.attnSmatOn()) kernels.attnNaxSplits else kernels.attnSplits;
        const s0 = attn_split_fn(w + (if (r > 0) @min(c.index_topk, (p0 + 1) / r) else 0));
        const s_last = attn_split_fn(w + (if (r > 0) @min(c.index_topk, (p0 + L) / r) else 0));
        return .{
            .layer = li,
            .rows = L,
            .exact_rows = self.rows.exact,
            .wide_rows = self.rows.wide,
            .first = p0 == 0,
            .win_full = p0 + L > w,
            .win_edge = p0 < w and p0 + L > w,
            .win_wrap = (p0 % ring_cap) + L > ring_cap,
            .pooled = r > 0 and p0 >= r,
            .open = r > 0 and (p0 % r) != 0,
            .tail_open = r > 1 and ((p0 + L) % r) != 0,
            .closes = if (r > 0) (p0 + L) / r - p0 / r else 0,
            .arm = if (r == 0 or nb == 0) .none else if (nb <= c.index_topk) .dense else if (p0 / r < c.index_topk) .straddle else .selected,
            .cand_active = cand_active,
            .cand_pad = cs >= 0 and li == @as(usize, @intCast(cs)) and cand_active and c.cand_block_size > 1 and (nb % c.cand_block_size) != 0,
            .index_nax = has_idx and nb > 0 and self.index_nax and self.qat_on and idx_big,
            .topk_split = has_idx and nb > 0 and kernels.topkSplits(@intCast(L), @intCast(topk_cols), @intCast(kk)) > 1,
            .packed_scan = has_idx and nb > 0 and self.layers[li].comp == null and nb <= self.index_stream_tile,
            .attn_split = s0 > 1,
            .attn_straddle = s0 != s_last or (self.attn_apart and r > 0 and nb > 0 and L > 1),
            .has_img = has_img,
            .has_tail = has_tail,
            .has_verify = has_verify,
            .has_dspark = has_dspark,
            .attn_apart = self.attn_apart,
            .route_spec = self.route_spec,
            .lora_active = self.layers[li].lora != null,
            .folded_active = self.layers[li].folded_active,
        };
    }

    pub fn deinit(self: *Model) void {
        moe_mod.drainQuietly(self.pipeCtx(), null);
        projection.dropSide(@intFromBool(self.onEngine()));
        if (self.adaptive_modes) |modes| modes.release(self);
        if (self.route_stats) |stats| {
            if (stats.visits != 0) stats.report();
            self.gpa.free(stats.counts);
            self.gpa.destroy(stats);
        }
        if (self.profile) |pf| self.gpa.destroy(pf);
        if (self.dec_state) |*st| st.deinit();
        if (self.bound) |r| {
            if (r.state) |*st| st.deinit();
            r.state = null;
            r.model = null;
        }
        for (self.seats) |*seat| {
            if (seat.req.state) |*st| st.deinit();
            // A request that outlives the model frees the state it holds itself, and parks on nothing.
            if (seat.holder) |r| {
                // The runtime abandons its open slots on destruction. The holder must not free one later.
                if (r.state) |*st| {
                    st.offload_slot = null;
                    st.offload_rt = null;
                }
                r.seat = null;
                r.model = null;
            }
        }
        self.gpa.free(self.seats);
        self.seats = &.{};
        if (self.kv_offload) |rt| {
            rt.destroy();
            self.kv_offload = null;
        }
        self.dropAhead();
        if (self.engram_pool) |pool| pool.destroy();
        for (self.engrams) |*e| w_mod.closeEngram(e);
        self.gpa.free(self.engrams);
        self.gpa.free(self.token_map);
        switch (self.experts) {
            .resident => |r| self.gpa.free(r),
            .hook => {},
        }
        if (self.dspark) |ds| {
            self.gpa.free(ds.banks);
            for (ds.stq) |*rb| rb.deinit();
            self.gpa.free(ds.stq);
        }
        self.freeLogitsBlocks();
        if (self.suppress_slice) |a| _ = mlx.mlx_array_free(a);
        self.suppress_slice = null;
        self.suppress_src = null;
        self.freeFullMarkovHead();
        if (self.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        if (self.placeholder) |a| _ = mlx.mlx_array_free(a);
        self.freePassFixed();
        if (self.recorded) |p| {
            p.deinit();
            self.gpa.destroy(p);
            self.recorded = null;
        }
        if (self.plans) |p| {
            p.deinit();
            self.gpa.destroy(p);
            self.plans = null;
        }
        self.freeLoop();
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    pub fn activePassFixed(self: *const Model) ?*store_mod.PassFixed {
        if (plan_api.session.mode == .wide) return null;
        return self.pass_fixed;
    }

    pub fn makeLogitsBlocks(self: *Model) !void {
        self.freeLogitsBlocks();
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&self.pick_fixed, &.{self.logits_rows}, .uint32, stateStream(self));
        self.logits_turn = 0;
        self.pick_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        fixed_ring.freeSlice(&self.pick_fixed);
    }

    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&r.pick_fixed, &.{self.logits_rows}, .uint32, stateStream(self));
    }

    pub fn freeFullMarkovHead(self: *Model) void {
        if (self.full_markov_head) |a| {
            _ = mlx.mlx_array_free(a);
            self.full_markov_head = null;
        }
        self.full_markov_head_src = null;
        self.full_markov_head_cached = false;
    }

    pub fn prepareSuppressSlice(self: *Model, suppress_mask: A) !bool {
        if (!self.vocabSharded() or suppress_mask.ctx == null) return false;
        if (mlx.mlx_array_size(suppress_mask) < self.vocab_hi) return false;
        if (self.suppress_src != suppress_mask.ctx or self.suppress_slice == null) {
            const mask_bools = mlx.mlx_array_data_bool(suppress_mask) orelse blk: {
                if (mlx.engine.isOurs(suppress_mask)) {
                    const h = mlx.engine.enter(stateStream(self));
                    defer h.end();
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                } else {
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                }
                break :blk mlx.mlx_array_data_bool(suppress_mask) orelse return false;
            };
            const mask_bytes: [*]const u8 = @ptrCast(mask_bools);
            const n = self.localVocab();
            if (self.suppress_slice) |old| {
                _ = mlx.mlx_array_free(old);
                self.suppress_slice = null;
            }
            const owned = mlx.engine.widePhase();
            defer owned.end();
            const arr = (try mlx_pages.ringBuffer(&.{@intCast(n)}, .uint8, stateStream(self))).array;
            errdefer _ = mlx.mlx_array_free(arr);
            const dst = try mlx.engine.hostWritable(arr);
            @memcpy(dst[0..n], mask_bytes[self.vocab_lo..self.vocab_hi]);
            self.suppress_slice = arr;
            self.suppress_src = suppress_mask.ctx;
        }
        return self.suppress_slice != null;
    }

    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    pub fn makeIdsBlock(self: *Model) !void {
        if (self.ids_fixed == null) {
            const owned = mlx.engine.widePhase();
            defer owned.end();
            try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, stateStream(self));
        }
    }

    /// Active joined-slot count for `PassFixed` / loop coda-selection owners: bounded by live seats
    /// (`config.max_concurrent` when installed) and the served/hardware joined ceiling so lower-concurrency
    /// loads do not allocate 64 full `urows` slots (~576 MiB) needlessly.
    pub fn passFixedSlots(self: *const Model) usize {
        if (!self.serves_rows) return 1;
        const cap = @max(@as(usize, 1), @min(self.servedJoinedRows(), store_mod.joinedSlotsCap()));
        if (self.seats.len > 0) return @max(@as(usize, 1), @min(self.seats.len, cap));
        return cap;
    }

    pub fn makePassFixed(self: *Model, reach: usize) !void {
        self.freePassFixed();
        const has_spec = self.cfg.expert_dec != null and switch (self.experts) {
            .hook => |hk| hk.spec != null,
            .resident => false,
        };
        const engram_cols = if (self.hash) |*hs| hs.cols() else 0;
        const n_slots = self.passFixedSlots();
        const pf = try self.gpa.create(store_mod.PassFixed);
        errdefer self.gpa.destroy(pf);
        var scratch_cfg = self.cfg;
        if (self.adaptive_modes) |modes| scratch_cfg.moe_inter = modes.full_inter;
        pf.* = try store_mod.PassFixed.initWithSlots(&scratch_cfg, self.act, self.dspark != null, has_spec, self.hash != null, engram_cols, n_slots, reach, stateStream(self));
        errdefer pf.deinit();
        if (self.loop) |lp| {
            const need_coda = lp.needsCodaSelection(&self.cfg);
            const active_slots = pf.slot_cap;
            if (lp.earlyExitActive() or need_coda) {
                const wide = mlx.engine.widePhase();
                defer wide.end();
                const s = stateStream(self);
                errdefer {
                    fixed_ring.freeOne(&lp.early_exit_prev_x);
                    fixed_ring.freeSlice(&lp.coda_sel_topk);
                    fixed_ring.freeSlice(&lp.coda_sel_cand_i32);
                    fixed_ring.freeSlice(&lp.coda_sel_cand_bool);
                }
                if (lp.earlyExitActive()) try fixed_ring.ensureCap(&lp.early_exit_prev_x, pf.x_cap, self.act, s);
                if (need_coda) {
                    if (pf.topk_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_topk[0..active_slots], pf.topk_cap, .int32, s);
                    if (pf.cand_i32_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_cand_i32[0..active_slots], pf.cand_i32_cap, .int32, s);
                    if (pf.cand_bool_cap > 0) try fixed_ring.ensureSlice(lp.coda_sel_cand_bool[0..active_slots], pf.cand_bool_cap, .bool_, s);
                    if (active_slots < store_mod.max_joined_slots) {
                        fixed_ring.freeSlice(lp.coda_sel_topk[active_slots..]);
                        fixed_ring.freeSlice(lp.coda_sel_cand_i32[active_slots..]);
                        fixed_ring.freeSlice(lp.coda_sel_cand_bool[active_slots..]);
                    }
                }
            }
        }
        self.pass_fixed = pf;
    }

    pub fn freePassFixed(self: *Model) void {
        if (self.pass_fixed) |pf| {
            pf.deinit();
            self.gpa.destroy(pf);
            self.pass_fixed = null;
        }
    }

    pub fn freeLoop(self: *Model) void {
        const lp = self.loop orelse return;
        if (lp.early_exit_cos > 0.0) {
            const st = lp.earlyExitSummary();
            if (st.eligible > 0) {
                log.info("[dsv41] loop early-exit summary: {d}/{d} steps ({d:.1}%, cos>={d:.4})\n", .{
                    st.exited, st.eligible, st.rate_pct, lp.early_exit_cos,
                });
            }
        }
        fixed_ring.freeOne(&lp.early_exit_prev_x);
        fixed_ring.freeSlice(&lp.coda_sel_topk);
        fixed_ring.freeSlice(&lp.coda_sel_cand_i32);
        fixed_ring.freeSlice(&lp.coda_sel_cand_bool);
        restoreLoopStock(self, lp);
        self.gpa.free(lp.entries);
        self.gpa.free(lp.core);
        self.gpa.free(lp.coda);
        if (lp.core_folded.len > 0) self.gpa.free(lp.core_folded);
        if (lp.coda_folded.len > 0) self.gpa.free(lp.coda_folded);
        self.gpa.destroy(lp);
        self.loop = null;
        self.loop_pass = 0;
    }

    pub fn idsInput(self: *Model, ids: []const i32) !A {
        if (ids.len > ids_rows) return error.Dsv41IdsPastBlock;
        const dst = self.ids_fixed orelse return error.Dsv41IdsBlockMissing;
        return fixed_ring.idsInputU32(dst, ids, stateStream(self));
    }

    pub fn ensurePlaceholder(self: *Model) !A {
        if (self.placeholder) |p| return p;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const made = (try mlx_pages.ringBuffer(&.{1}, .uint8, stateStream(self))).array;
        self.placeholder = made;
        return made;
    }

    pub fn dropDraftEngramWarm(self: *Model) void {
        if (self.draft_engram_warm) |pf| pf.finish();
        self.draft_engram_warm = null;
    }

    pub fn dropAhead(self: *Model) void {
        if (self.engram_ahead) |pf| pf.finish();
        self.engram_ahead = null;
        self.dropDraftEngramWarm();
    }

    /// Whether this model's forwards (decode, DSpark rounds and prefill chunks of every width) run on the engine of our
    /// own (`src/tensor`), not on MLX: the side its load decided (`cooler_side`), for its whole life.
    pub fn onEngine(self: *const Model) bool {
        return self.on_engine;
    }

    /// Whether the loaded pack's linears and experts have one arm at every width: no linear runs an MLX quantized
    /// product (an mxfp8 trunk linear, an mxfp4 expert bank), whose plan follows the row count.
    pub fn widthExactLinears(self: *const Model) bool {
        if (self.cfg.expert_dec == null) return false;
        const mlxQuant = struct {
            fn of(l: Lin) bool {
                return l.stq == null and l.s.ctx != null;
            }
        }.of;
        if (mlxQuant(self.head)) return false;
        for (self.layers) |ly| {
            for ([_]Lin{ ly.wq_a, ly.wq_b, ly.wkv, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2] }) |l| if (mlxQuant(l)) return false;
            if (ly.comp) |cw| if (mlxQuant(cw.wkv) or (cw.wgate != null and mlxQuant(cw.wgate.?))) return false;
            if (ly.idx) |iw| if (mlxQuant(iw.wq_b) or mlxQuant(iw.weights_proj) or (iw.wk != null and mlxQuant(iw.wk.?))) return false;
        }
        for (self.engrams) |e| if (mlxQuant(e.wkv)) return false;
        if (self.dspark) |ds| if (mlxQuant(ds.main_proj)) return false;
        return true;
    }

    /// Whether a verify row is bit-exact with its one-row step at every width: trellis linears and experts, no active
    /// loop early-exit gate (whose batch-wide convergence couples rows), and no `--expert-pick-tolerance`. Lossy
    /// `--expert-cache-bias` is intentionally allowed to keep adaptive verify widths and copy rounds because
    /// cache-biased routing is already cache-state-dependent across runs.
    pub fn widthExact(self: *const Model) bool {
        if (!self.widthExactLinears()) return false;
        if (self.loop) |lp| if (lp.earlyExitActive()) return false;
        switch (self.experts) {
            .resident => {},
            .hook => |hk| {
                const streamed = if (hk.all_resident) |ar| !ar(hk.ctx) else true;
                if (streamed and @import("../expert_plan.zig").pick_tolerance > 0) return false;
            },
        }
        return true;
    }

    pub fn isKvSource(self: *const Model, l: usize) bool {
        return self.cfg.isKvSource(l);
    }
    pub fn isIndexSource(self: *const Model, l: usize) bool {
        return self.cfg.isIndexSource(l);
    }
    pub fn ratio(self: *const Model, l: usize) usize {
        return if (l < self.cfg.layers) self.cfg.ratios[l] else 0;
    }
    pub fn ropeFor(self: *const Model, li: usize) *const Rope {
        return if (self.ratio(li) > 0) &self.rope_yarn else &self.rope_plain;
    }
    /// A token's Engram id. The image id takes no part in an n-gram wherever it stands, with a row behind it or as a
    /// plain token: a restored prefix rebuilds this history from the ids alone.
    pub fn compressedId(self: *const Model, t: u32) u32 {
        if (self.cfg.image_token_id != 0 and t == self.cfg.image_token_id) return engram.Hash.DEAD;
        return if (t < self.token_map.len) self.token_map[t] else 0;
    }
};

/// Builds the model from `weights` (the resident tensors, `source.loadResident`); `dir_path` holds the
/// Engram tables. The weight map is emptied of every tensor the model takes.
pub fn init(gpa: std.mem.Allocator, cfg: Config, weights: *model_weights.Weights, dir_path: []const u8, s: S, opts: Opts) !*Model {
    if (opts.adaptive_tp and (!opts.on_engine or opts.tp_plan != null)) return error.Dsv41AdaptiveRequiresResidentStq;
    const m = try gpa.create(Model);
    m.* = .{
        .gpa = gpa,
        .s = s,
        .cfg = cfg,
        .on_engine = opts.on_engine,
        .lookup_spec = opts.lookup_spec and !opts.dspark,
        .adaptive_tp = opts.adaptive_tp,
        .act = opts.act,
        .qat_on = opts.qat,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .drop = opts.drop,
    };
    errdefer m.deinit();
    const guard_raw = if (std.c.getenv("SUSHI_DSV41_NON_BOS_GUARD")) |p| std.mem.sliceTo(p, 0) else null;
    const guard_on = cfg_mod.guardEnabledWith(guard_raw);
    if (cfg.non_bos_mask.has_any and !guard_on) {
        m.cfg.non_bos_mask = .{ .explicit = cfg.non_bos_mask.explicit };
    }
    if (optInSwitchOn("SUSHI_DSV41_ROUTE_STATS")) {
        const counts = try gpa.alloc(u32, cfg.experts);
        errdefer gpa.free(counts);
        m.route_stats = try gpa.create(RouteStats);
        m.route_stats.?.* = .{ .counts = counts };
    }
    var batch: InitBatch = .{};
    m.init_batch = &batch;
    defer {
        m.init_batch = null;
        batch.deinit(gpa);
    }
    const c = &m.cfg;
    if (opts.tp_plan) |pl| {
        if (pl.headShardActive()) {
            const hr = try pl.headRange();
            m.vocab_lo = hr.lo * 128;
            m.vocab_hi = hr.hi * 128;
            m.head_plan = pl;
        } else {
            m.vocab_lo = 0;
            m.vocab_hi = c.vocab;
        }
        m.route_spec = false;
    } else {
        m.vocab_lo = 0;
        m.vocab_hi = c.vocab;
    }
    var lc = m.loadCtx();
    lc.engram_policy = opts.engram_policy;
    m.embed = try w_mod.loadEmbed(&lc, weights);
    m.head = if (try w_mod.loadStq(&lc, weights, "head")) |q|
        .{ .w = none, .stq = q }
    else blk: {
        try w_mod.expectRank(try w_mod.getW(weights, "head.weight"), 2);
        break :blk .{ .w = try w_mod.loadDense(&lc, weights, "head.weight", .float32) };
    };
    m.norm = try w_mod.loadDense(&lc, weights, "norm.weight", m.act);
    const expected_head = if (m.vocabSharded()) m.localVocab() else c.vocab;
    if (m.embed.vocab() != c.vocab or m.head.outDim() != expected_head) {
        log.err("deepseek_v41: embed/head have {d} / {d} rows, expected {d} / {d}\n", .{ m.embed.vocab(), m.head.outDim(), c.vocab, expected_head });
        return error.Dsv41WeightLayout;
    }
    var freqs: [256]f32 = undefined;
    const half = c.rope_dim / 2;
    if (c.rope_dim % 2 != 0 or half == 0 or half > freqs.len) return error.UnsupportedDsv41Config;
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, 0, c.rope_theta, 1, c.beta_fast, c.beta_slow);
    m.rope_plain.freqs = try lc.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, c.yarn_orig, c.compress_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow);
    m.rope_yarn.freqs = try lc.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));

    // Overlap Engram RAM-resident e8m0 scale `pread`s on a background thread while the main thread
    // builds all layers, expert banks, and DSpark; joined cleanly in `initEngramWithPreload` or
    // cancelled/cleaned up on any error teardown.
    const engram_preload: ?*w_mod.EngramPreload = if (c.engram.n > 0)
        try w_mod.EngramPreload.start(gpa, c.engram, dir_path, lc.engramPolicy())
    else
        null;
    defer if (engram_preload) |ep| ep.deinit();

    m.layers = try gpa.alloc(Layer, c.layers);
    @memset(m.layers, std.mem.zeroes(Layer));
    var auto_1214_fingerprint = false;
    var auto_1214_experts: usize = 0;
    var auto_1214_layers: usize = 0;
    for (0..c.layers) |li| {
        m.layers[li] = try w_mod.loadLayer(&lc, weights, "layers", li, li);
        // When `config.json` did not explicitly declare `non_bos_expert_mask`, probe layer 0's
        // already-loaded `hc_attn_fn` head SHA-256 (0 extra I/O) and match each of the 22 BOS-spine
        // `gate.weight` rows by their permutation-invariant BF16 row hash on layers 15..37.
        if (li == 0 and guard_on and !c.non_bos_mask.explicit and !c.non_bos_mask.has_any and
            c.layers == 40 and c.experts == 384 and (c.bos_token_id orelse c.vocab) < c.vocab)
        {
            const head_f32 = try sc_mod.hostF32(m.layers[0].hc_attn.fn_w);
            if (cfg_mod.NonBosMask.matches1214Head(std.mem.sliceAsBytes(head_f32))) {
                auto_1214_fingerprint = true;
            }
        }
        if (auto_1214_fingerprint and cfg_mod.NonBosMask.has1214Targets(li)) {
            const gw = m.layers[li].gate_w;
            if (mlx.mlx_array_dtype(gw) == .bfloat16 and mlx.mlx_array_ndim(gw) == 2 and
                dim(gw, 0) == c.experts and dim(gw, 1) * @sizeOf(u16) >= cfg_mod.NonBosMask.dsv41_1214_gate_row_head_bytes)
            {
                try mlx.check(mlx.mlx_array_eval(gw));
                if (mlx.mlx_array_data_bfloat16(gw)) |ptr| {
                    const row_bytes = dim(gw, 1) * @sizeOf(u16);
                    const raw_bytes = std.mem.sliceAsBytes(ptr[0 .. dim(gw, 0) * dim(gw, 1)]);
                    const matched = m.cfg.non_bos_mask.resolve1214Layer(li, raw_bytes, c.experts, row_bytes);
                    if (matched != 0) {
                        try w_mod.applyNonBosLayer(&lc, &m.layers[li], m.cfg.non_bos_mask.layerSlice(li));
                        auto_1214_experts += matched;
                        auto_1214_layers += 1;
                    }
                }
            }
        }
    }
    if (auto_1214_experts != 0) {
        log.info("deepseek_v41: enabled {d}-expert non-BOS guard across {d} layers (1214 fingerprint)\n", .{ auto_1214_experts, auto_1214_layers });
    }
    m.drop = null;
    lc.drop = null;
    if (opts.experts) {
        const banks = try gpa.alloc(BankSet, c.layers);
        m.experts = .{ .resident = banks };
        for (banks, 0..) |*bs, li| {
            bs.gate = try w_mod.loadBank(&lc, weights, "layers", li, "w1", c.experts, c.moe_inter, c.dim);
            bs.up = try w_mod.loadBank(&lc, weights, "layers", li, "w3", c.experts, c.moe_inter, c.dim);
            bs.down = try w_mod.loadBank(&lc, weights, "layers", li, "w2", c.experts, c.dim, c.moe_inter);
        }
    }
    if (opts.dspark) try w_mod.initDspark(&lc, weights);
    if (c.engram.n > 0) try w_mod.initEngramWithPreload(&lc, weights, dir_path, engram_preload);
    try batch.flush();
    if (mlx.streamIsGpu(s)) try kernels.probeHc(gpa, s, c.hc_mult, c.dim, c.hc_iters);
    if (mlx.streamIsGpu(s)) try kernels.probeTopk(s);
    setWideArms(m);
    m.ced_split = c.cedSplit();
    if (opts.on_engine) _ = try m.ensurePlaceholder();
    return m;
}

/// Where the load's weight arrays live: sushi's owned regions or MLX's allocator. Evaluates them.
pub fn memoryAudit(m: *const Model) !owned_mod.Audit {
    return w_mod.memoryAudit(m.gpa, m.owned.items, if (m.dspark) |*ds| ds else null);
}

pub fn logMemory(m: *const Model) void {
    w_mod.logMemory(m.gpa, m.owned.items, if (m.dspark) |*ds| ds else null, m.built);
}

/// Where a request's state is made, copied and viewed: the engine's stream on a load whose forwards run there.
pub fn stateStream(m: *const Model) S {
    return if (m.onEngine()) mlx.engine.stream() else m.s;
}

/// The last id a made state took (inference thread).
var state_ids: u64 = 0;

pub fn newState(m: *const Model) !State {
    const c = &m.cfg;
    var st: State = .{ .gpa = m.gpa, .id = 0, .layers = &.{}, .ds = &.{}, .offload_rt = m.kv_offload };
    errdefer st.deinit();
    // With DSpark or head-less lookup speculation on, the rings hold the rows of a verify chunk beyond the window,
    // so a rejected row never overwrites a row a later query still reads.
    const slack: usize = if (m.hasVerifySlack()) cfg_mod.ring_slack else 0;
    st.verify_slack = m.hasVerifySlack();
    // The rings are made where the forwards write them: a ring of MLX's would be copied or written in place by the
    // engine's first step, by whether MLX had finished making it.
    const s = stateStream(m);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    st.layers = blk: {
        const layers = try m.gpa.alloc(LState, c.layers);
        var made: usize = 0;
        errdefer {
            for (layers[0..made]) |*l| l.deinit();
            m.gpa.free(layers);
        }
        for (layers, 0..) |*l, li| {
            l.* = .{ .win = try Ring.init(c.window + slack, c.head_dim, m.act, s) };
            made += 1;
            // With the round trips on, the rows are FP4 values and are kept in that format.
            const packed_kv = m.qat_on and m.pack_kv;
            if (m.isKvSource(li)) l.comp = .{ .width = c.head_dim, .dtype = m.act, .pack = if (packed_kv) .{ .mode = .fp4_e4m3, .group = 16 } else null };
            if (c.isOwner(li)) l.idx_k = .{ .width = c.index_head_dim, .dtype = m.act, .pack = if (packed_kv) .{ .mode = .fp4_ue8m0, .group = 32 } else null };
        }
        break :blk layers;
    };
    st.ds = blk: {
        if (m.dspark == null) break :blk &.{};
        const ds = try m.gpa.alloc(Ring, c.n_mtp);
        var rings: usize = 0;
        errdefer {
            for (ds[0..rings]) |*r| r.deinit();
            m.gpa.free(ds);
        }
        for (ds) |*r| {
            r.* = try Ring.init(c.window, c.head_dim, m.act, s);
            rings += 1;
        }
        break :blk ds;
    };
    state_ids += 1;
    st.id = state_ids;
    if (m.loop) |lp| {
        const extra = lp.extraLayers();
        if (extra > 0) try st.initExtraRings(extra, m.extraRingWindow() + slack, c.head_dim, m.act, s);
    }
    return st;
}

// ── transformer block ────────────────────────────────────────────────────

pub const Pair = struct { x: A, pre: A };

pub const PendEx = struct {
    y: A,
    post: A,
    comb: A,

    pub fn deinit(self: PendEx) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.post.ctx != null) _ = mlx.mlx_array_free(self.post);
        if (self.comb.ctx != null) _ = mlx.mlx_array_free(self.comb);
    }
};

pub const BlockOut = struct { x: A, pre: A, pend_ex: ?PendEx = null };

/// `segs`, when any, are the requests whose rows the layer joins: the attention runs per request, the rest over all rows.
pub fn block(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg) !Pair {
    return blockInto(sc, m, st, li, x, cpre, p0, sh, span, ds, segs, null);
}

pub fn blockInto(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg, dst_x: ?A) !Pair {
    const out = try blockWith(sc, m, st, li, x, null, cpre, p0, sh, span, ds, segs, false, dst_x);
    return .{ .x = out.x, .pre = out.pre };
}

const projection = @import("dsv41_projection.zig");

pub fn blockWith(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, in_ex: ?HcPrev, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg, defer_expand: bool, dst_x: ?A) !BlockOut {
    const c = &m.cfg;
    const active = st.ablation;
    const project = active != null or projection.any();
    const ly = &m.layers[li];
    var pa = try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, x, in_ex, cpre, &ly.hc_attn, ly.attn_norm);
    const x_attn = pa.x1;
    const h = pa.h;
    if (prof(m, dim(x_attn, 0))) |p| {
        const s = pa.mix.sp orelse qat_mod.Split{ .pre = pa.mix.z, .post = pa.mix.z, .comb = pa.mix.z };
        try p.mark(.hc_attn, &.{ h, s.pre, s.post, s.comb });
    }
    try tapInput(m, li, .attn_in, h);
    if (w_mod.width_probe) |t| try t.put("attn_in_{d}", .{li}, h);
    if (m.trace) |t| {
        const sa = try pa.mix.split(sc, c);
        try t.put("hc_pre_{d}", .{li}, sa.pre);
        try t.put("hc_post_{d}", .{li}, sa.post);
        try t.put("hc_comb_{d}", .{li}, sa.comb);
        try t.put("attn_in_{d}", .{li}, h);
    }
    // The attention's and the FFN's intermediates live in scopes of their own, so evaluating the layer can free them.
    // `expanded`: the attention's last finish wrote the stream the FFN stage reads, and `a` is that stream.
    var expanded = false;
    const a = blk: {
        var asc = sc.child();
        defer asc.deinit();
        const actx = m.attnCtx();
        // The attention's rotation splits this stage's mixes beside itself, so the FFN stage reads the split.
        // When `project` is active, disallow folding hcExpand into wo_b so `o_sum` stays `[L, dim]` for residual projection.
        var rode: ?qat_mod.Split = null;
        const ride: ?RideSplit = if (pa.mix.sp == null) .{ .z = pa.mix.z, .out = &rode, .x = x_attn, .expanded = &expanded, .allow_expand = !project } else null;
        const o = if (ds) |d|
            try mla.dsparkAttention(&asc, actx, li, h, d, p0, ride)
        else if (segs.len > 0)
            try mla.attentionRows(&asc, actx, li, h, segs, ride)
        else
            try mla.attention(&asc, actx, st, li, h, p0, sh, span, ride);
        const o_sum = try tp.sum(&asc, o);
        if (rode) |r| pa.mix.sp = .{ .pre = try sc.keep(asc.out(r.pre)), .post = try sc.keep(asc.out(r.post)), .comb = try sc.keep(asc.out(r.comb)) };
        break :blk try sc.keep(asc.out(if (project) try projection.write(&asc, o_sum, active) else o_sum));
    };
    if (m.trace) |t| try t.put("attn_{d}", .{li}, a);
    if (w_mod.width_probe) |t| try t.put("attn_{d}", .{li}, a);
    const rows = dim(x_attn, 0);
    const K = ly.top_k;
    const mctx = m.moeCtx();
    const seg_max_rows: usize = 8;
    const tp1_stream_seg = !tp.on() and c.expert_dec != null and @import("../expert_plan.zig").pick_tolerance == 0 and (expanded or kernels.hcExpandProbed());
    const seg_ok = (tp.on() or tp1_stream_seg) and fusedOn(sc, m) and sh.img.ctx == null and !moe_mod.needsRowBias(ly, sh.bos.kind) and rows <= seg_max_rows and
        c.dim >= 512 and c.dim % 512 == 0 and
        m.trace == null and m.tap == null and w_mod.width_probe == null and prof(m, rows) == null and
        pa.mix.sp != null and (li >= c.layers or moe_mod.residentLayer(mctx, li) or tp1_stream_seg) and
        kernels.segFfnInServes(sc.s, rows, c.dim, dim(ly.gate_w, 0), K, c.hc_mult, dim(ly.hc_ffn.fn_w, 0), x_attn, ly.ffn_norm, ly.gate_w);
    const ffn_in: moe_mod.SegFfnIn = if (seg_ok)
        try moe_mod.segFfnIn(sc, mctx, li, x_attn, a, expanded, pa.mix.sp.?, sh.bos, sh.spec_on)
    else blk: {
        const pf = if (expanded)
            try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, a, null, pa.mix.sp.?.pre, &ly.hc_ffn, ly.ffn_norm)
        else
            try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, x_attn, .{ .y = a, .prev = pa.mix }, none, &ly.hc_ffn, ly.ffn_norm);
        var mix = pf.mix;
        const x1_p = pf.x1;
        const h2_p = pf.h;
        if (prof(m, rows)) |p| {
            const s = try mix.splitOnce(sc, c);
            try p.mark(.hc_ffn, &.{ h2_p, x1_p, s.pre, s.post, s.comb });
        }
        try tapInput(m, li, .ffn_in, h2_p);
        if (m.trace) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (w_mod.width_probe) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (!project and sh.img.ctx == null) if (try moe_mod.ffnDecode(sc, mctx, li, h2_p, x1_p, sh.bos, &mix)) |x2| return .{ .x = sc.out(x2), .pre = sc.out(mix.sp.?.pre) };
        const r_p = try moe_mod.router(sc, mctx, li, h2_p, sh.img, sh.bos, &mix, sh.spec_on);
        const sf_p = try mix.splitOnce(sc, c);
        break :blk .{ .x1 = x1_p, .h2 = h2_p, .r = r_p, .sf = sf_p };
    };
    const x1 = ffn_in.x1;
    const h2 = ffn_in.h2;
    const r = ffn_in.r;
    if (builtin.is_test) {
        if (route_picks_for_test) |picks| try store_mod.shareInto(&picks[li], r.idx);
    }
    if (m.route_stats) |stats| {
        if (li < c.layers and rows >= 4 and rows <= 32 and plan_api.session.mode != .dry)
            try stats.record(rows, r.idx);
    }
    const sf = ffn_in.sf;
    const folded = !project and moe_mod.foldsExpand(mctx, sh, li, x1);
    moe_mod.expands_folded += @intFromBool(folded);
    const y = blk: {
        var fsc = sc.child();
        defer fsc.deinit();
        const expand: ?Expand = if (folded) .{ .x = x1, .post = sf.post, .comb = sf.comb } else null;
        const y_raw = try moe_mod.moe(&fsc, mctx, li, h2, sh, r, &.{ sf.pre, sf.post, sf.comb }, expand);
        const sum = try tp.sum(&fsc, y_raw);
        break :blk try sc.keep(fsc.out(sum));
    };
    if (sh.spec) |*u| {
        u.x1 = sc.out(x1);
        u.post = sc.out(sf.post);
        u.comb = sc.out(sf.comb);
        u.pre = sc.out(sf.pre);
    }
    if (m.trace) |t| try t.put("ffn_{d}", .{li}, y);
    if (w_mod.width_probe) |t| try t.put("ffn_{d}", .{li}, y);
    if (project) {
        var sub = sc.child();
        defer sub.deinit();
        const yp = try projection.write(&sub, y, active);
        if (try w_mod.hcExpandIntoFixed(&sub, m.fused, dst_x, x1, yp, sf.post, sf.comb)) |fx| {
            return .{ .x = fx, .pre = sc.out(sf.pre) };
        }
        return .{ .x = sub.out(try w_mod.hcExpand(&sub, m.fused, x1, yp, sf.post, sf.comb)), .pre = sc.out(sf.pre) };
    }
    if (defer_expand and !folded) {
        return .{
            .x = sc.out(x1),
            .pre = sc.out(sf.pre),
            .pend_ex = .{ .y = sc.out(y), .post = sc.out(sf.post), .comb = sc.out(sf.comb) },
        };
    }
    if (!folded) {
        if (try w_mod.hcExpandIntoFixed(sc, m.fused, dst_x, x1, y, sf.post, sf.comb)) |fx| {
            return .{ .x = fx, .pre = sc.out(sf.pre) };
        }
    }
    return .{ .x = sc.out(if (folded) y else try w_mod.hcExpand(sc, m.fused, x1, y, sf.post, sf.comb)), .pre = sc.out(sf.pre) };
}

// ── request / seat lifecycle ─────────────────────────────────────────────

/// A slot's DeepSeek request: the decode state while the request runs. At one row one state is resident: the request
/// takes the model's parked one at its first forward and parks it again at its end, so the next turn rolls back onto it.
/// With joined rows it runs a seat's conversation (`takeSeat`) and parks the state on that seat at its end.
pub const Request = struct {
    session_tag: [32]u8 = @splat(0),
    ablation: ?@import("../ablation.zig").Active = null,
    state: ?State = null,
    /// The model the request is bound to while it holds the state.
    model: ?*Model = null,
    /// The seat whose conversation it runs (`Model.seats`); null at one row, and for a request no seat was free for.
    seat: ?u8 = null,
    /// With joined rows and no seat, the position its restore took from a stored entry: the rows below it are that
    /// entry's, so the SSD tier links them (a seat's record and a one-row load's keep it, `dsv41_prefix.Live.base`).
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    tp_led: bool = false,
    /// Per-request thinking mode used by `--loopcd-omega` (stamped from `Slot.enable_thinking`).
    thinking: bool = true,

    pub fn init(_: std.mem.Allocator, _: usize) !Request {
        return .{};
    }

    fn dropRemote(self: *Request) void {
        if (!self.tp_led) return;
        self.tp_led = false;
        if (!tp.canLeadLive()) return;
        const rid: u64 = @intFromPtr(self);
        if (rid != 0) tp.lead(.drop_req, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32) }, &.{}) catch {};
    }

    pub fn freeLogits(self: *Request) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        self.logits_turn = 0;
        fixed_ring.freeSlice(&self.pick_fixed);
        self.pick_turn = 0;
    }

    /// Parks the state on the model it came from; a request never bound frees its own.
    pub fn deinit(self: *Request) void {
        self.dropRemote();
        self.trimReserve();
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) self.parkSeat(m);
        self.park();
        if (self.state) |*st| st.deinit();
        self.state = null;
        self.freeLogits();
    }

    /// Drops this request's decode state cleanly (draining any in-flight pipelined layers first).
    pub fn dropState(self: *Request) void {
        if (self.model) |m| moe_mod.drainQuietly(m.pipeCtx(), null);
        if (self.state) |*st| st.deinit();
        self.state = null;
    }

    /// The request ended: its state is the model's again, on its seat with joined rows. A joined request that holds no
    /// seat keeps no record, so its state goes with it.
    pub fn reset(self: *Request) void {
        self.endLease();
        self.trimReserve();
        if (self.model) |m| if (m.serves_rows) self.parkSeat(m);
        self.pending_turn = .{};
        self.thinking = true;
        self.park();
        self.freeLogits();
        self.dropRemote();
    }

    /// Gives the state back to the seat it was taken from, for the conversation's next turn.
    fn parkSeat(self: *Request, m: *Model) void {
        const seat = &m.seats[self.seat orelse return];
        std.debug.assert(seat.holder == self);
        self.endLease();
        // A failed wait still empties the ring, so nothing in flight reads the state where it moves from.
        moe_mod.drainQuietly(m.pipeCtx(), "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.seat = null;
        self.model = null;
        self.pending_turn = .{};
        seat.holder = null;
        // An empty state (`st.n == 0`) parks nothing; a verify left open is its request's.
        if (self.state) |*st| {
            if (st.n == 0) {
                st.deinit();
                self.state = null;
            } else {
                st.dropVerify();
            }
        }
        seat.req.state = self.state;
        self.state = null;
        if (seat.req.state != null) {
            m.seat_clock += 1;
            seat.used = m.seat_clock;
        } else {
            seat.turn = .{};
        }
    }

    pub fn residentBytes(self: *const Request) u64 {
        const st = &(self.state orelse return 0);
        if (st.points != null or (self.model != null and self.model.?.onEngine())) return store_mod.heldBytes(st);
        return store_mod.stateBytes(st);
    }

    pub fn position(self: *const Request) usize {
        return if (self.state) |st| st.n else 0;
    }

    /// A request that ends gives its lease back: the next decode-width forward reads the pools back.
    fn endLease(self: *const Request) void {
        const m = self.model orelse return;
        if (m.lessee == self) m.lessee = null;
    }

    /// The rows the request's stores were made for past those it used go back as it ends (`bindRequest`), whether it ran
    /// to its last row or stopped early: what parks on the model or stays for the slot is the rows it used and a
    /// sixteenth over, as a restore leaves them (`Rows.reserve`).
    fn trimReserve(self: *Request) void {
        const m = self.model orelse return;
        const st = &(self.state orelse return);
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        moe_mod.drainQuietly(m.pipeCtx(), "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const owned = mlx.engine.widePhase();
        defer owned.end();
        st.reach = 0;
        for (st.layers) |*ls| {
            if (ls.idx_k) |*rows| {
                rows.goal = 0;
                rows.trim(stateStream(m)) catch |e| log.warn("[dsv41] a row store was not trimmed as its request ended: {s}\n", .{@errorName(e)});
            }
            // With SSD KV offload the compressed store lives in the offload runtime, not in
            // `ls.comp` (its buffer is `.none`); only the index-key store is trimmed here.
            if (st.offload_rt == null) if (ls.comp) |*rows| {
                rows.goal = 0;
                rows.trim(stateStream(m)) catch |e| log.warn("[dsv41] a row store was not trimmed as its request ended: {s}\n", .{@errorName(e)});
            };
        }
    }

    pub fn park(self: *Request) void {
        self.endLease();
        const m = self.model orelse return;
        // A failed wait still empties the ring, so nothing in flight reads the state where it moves from.
        moe_mod.drainQuietly(m.pipeCtx(), "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.model = null;
        var st = self.state orelse return;
        self.state = null;
        // A joined request reaches here with no seat (`parkSeat` took a seated one's state): nothing keeps its record.
        if (m.serves_rows) return st.deinit();
        // The bound request held the one resident state, so the model parked none (`bind`).
        if (m.dec_state != null) @panic("dsv41: two decode states resident at one row");
        // One that never ran parks nothing.
        if (st.n == 0) return st.deinit();
        st.dropVerify();
        m.dec_state = st;
    }
};

/// A conversation a load that joins rows keeps live between its turns: the state its last request left, which the
/// next turn's request takes over (`takeSeat`). The cache keeps each seat's record (`dsv41_prefix.Lives`).
pub const Seat = arch_seats.Seat(Request);

/// Fixes the load's seats: `n` conversations stay live between their turns (a load that joins rows: its
/// `max_concurrent`). Seats fixed before are refitted in place when none is held or parks live state.
pub fn setSeats(m: *Model, n: usize) !void {
    for (m.seats) |*seat| if (seat.holder != null or seat.req.state != null) return error.Dsv41SeatsInUse;
    const want = @min(n, arch_seats.max);
    if (m.seats.len == want and want > 0) return;
    const seats = try m.gpa.alloc(Seat, want);
    if (m.seats.len > 0) m.gpa.free(m.seats);
    for (seats, 0..) |*seat, i| seat.* = .{ .req = .{ .seat = @intCast(i) } };
    m.seats = seats;
}

/// `r` runs seat `i`'s conversation from here: it takes the state the seat parks and gives it back at its end
/// (`Request.reset`).
pub fn takeSeat(m: *Model, r: *Request, i: usize) void {
    const seat = &m.seats[i];
    std.debug.assert(seat.holder == null and r.state == null and r.seat == null);
    m.seat_clock += 1;
    seat.used = m.seat_clock;
    seat.holder = r;
    r.seat = @intCast(i);
    r.model = m;
    r.rows_base = 0;
    r.pending_turn = .{};
    r.state = seat.req.state;
    seat.req.state = null;
    if (r.state) |*st| {
        st.reach = 0;
        if (tp.on() and st.n > 0) st.tp_sync_needed = true;
    }
}

/// Frees the state seat `i` parks; a held seat's state is its request's, and stays.
pub fn dropSeat(m: *Model, i: usize) void {
    const seat = &m.seats[i];
    if (seat.holder != null) return;
    moe_mod.drainQuietly(m.pipeCtx(), "[dsv41] a pipelined layer failed as a parked state was released: {s}\n");
    if (seat.req.state) |*st| st.deinit();
    seat.req.state = null;
    seat.turn = .{};
}

/// Runs `r`'s state from here on: `r` takes the model's parked state. One state is resident at one row, so a request
/// holds one only while bound; one that holds another is refused, never dropped beside the parked one. A load that
/// joins rows keeps a state per request, parked on a seat between its turns: `r` runs its own (its seat's, or made at
/// its first forward), and only until the forward ends (`unbindRows`).
pub fn bind(m: *Model, r: *Request) !void {
    if (m.bound == r) return;
    // Layers in flight read the state where it is: a failed wait moves nothing.
    try moe_mod.pipeDrain(m.pipeCtx());
    if (m.serves_rows) {
        r.model = m;
        m.bound = r;
        return;
    }
    if (r.state != null) return error.Dsv41TwoStatesResident;
    if (m.bound) |other| other.park();
    r.state = m.dec_state;
    m.dec_state = null;
    r.model = m;
    m.bound = r;
}

/// A forward of a load that joins rows ran its request's state for its span only: off the forward, a hook lends the
/// state it means. `was` is what was bound before the forward bound its own.
pub fn unbindRows(m: *Model, was: ?*Request) void {
    if (!m.serves_rows) return;
    m.bound = was;
    m.own_lent = false;
}

/// The model runs `r`'s state until `end`, without taking or parking any: a joined forward's request, a hook's
/// slot, or a test's.
pub fn lend(m: *Model, r: *Request) Lent {
    return Lent.lend(&m.bound, &m.own_lent, &m.serves_rows, r);
}

/// The model runs its own state until `end`: with joined rows, what a forward that carries no slot request runs.
pub fn lendOwn(m: *Model) Lent {
    return Lent.lendOwn(&m.bound, &m.own_lent, &m.serves_rows);
}

/// A forward's scope over the request its context carries (`bind`); with none, the state lent around it, else the model's
/// own. With joined rows it ends with the forward (`Lent.endForward`); at one row the bound request stays bound.
pub fn enterForward(m: *Model, r: ?*Request) !Lent {
    if (m.loop != null) if (r) |req| if (req.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    const was = Lent.capture(&m.bound, &m.own_lent, &m.serves_rows);
    if (r) |req| try bind(m, req) else if (m.serves_rows and m.bound == null) m.own_lent = true;
    return was;
}

/// `lend` of a load that joins rows, for the request a forward context or a slot carries; null at one row, where the
/// bound request is the one running, or with no request.
pub fn lendFor(m: *Model, r: ?*Request) ?Lent {
    if (!m.serves_rows) return null;
    return lend(m, r orelse return null);
}

pub const Lent = arch_seats.Lent(Request);

/// A load that joins rows reads a state only where one is lent, so a hook that lends none reads no other request's.
pub fn checkLent(m: *const Model) !void {
    if (!arch_seats.isLent(m.serves_rows, m.bound != null, m.own_lent)) return error.Dsv41StateNotLent;
}

/// Where the state the model runs is kept: the bound request's, else the model's own.
pub fn liveSlot(m: *Model) !*?State {
    try checkLent(m);
    return if (m.bound) |r| &r.state else &m.dec_state;
}

/// Sizes the running/parked state for a request reaching `reach` tokens (pre-allocating row stores and fixed owners
/// between requests so forwards make zero state allocations).
pub fn reserveFor(m: *Model, reach: usize) !void {
    const st = try ensureState(m);
    try store_mod.reserveStateWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), m.onEngine(), reach, stateStream(m));
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
}

/// Ensures a state exists and reserves it to `reach` tokens before a lookup.
pub fn reserveNew(m: *Model, reach: usize) !void {
    _ = try ensureState(m);
    try reserveFor(m, reach);
}

/// Ensures persistent fixed owners exist and rows fit `st.n + n` for an unbound forward outside `beginWide`.
pub fn prepareUnboundForward(m: *Model, n: usize) !void {
    const st = try ensureState(m);
    const s = stateStream(m);
    if (m.onEngine()) try store_mod.ensureFixedOwnersWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), s);
    for (st.layers, 0..) |*ls, li| {
        const r = m.layers[li].ratio;
        if (r == 0) continue;
        const add = (st.n + n) / r - st.n / r;
        if (add == 0) continue;
        // With SSD KV offload the compressed store lives in the offload runtime, not in
        // `ls.comp` (its buffer is `.none`); only grow the index-key store.
        if (st.offload_rt == null) if (ls.comp) |*rows| {
            if (rows.used + add > rows.cap) {
                store_mod.store_grows += 1;
                const cap = rows.pagedCap(cfg_mod.grownRows(rows.cap, rows.used, add, rows.goal), s);
                try rows.growTo(cap, s, true);
            }
        };
        if (ls.idx_k) |*rows| {
            if (rows.used + add > rows.cap) {
                store_mod.store_grows += 1;
                const cap = rows.pagedCap(cfg_mod.grownRows(rows.cap, rows.used, add, rows.goal), s);
                try rows.growTo(cap, s, true);
            }
        }
    }
}

/// Binds the request that ends at token `end` to the state the model runs: every row store is made the rows it holds at
/// that last row (and a verify block past it) before the first forward, so no append grows one. `fresh`: the request
/// starts at position 0, so the state it runs is made new here and its first forward keeps it. Between forwards, with no
/// cap, as a restore makes its slack (`restoreState`).
pub fn bindRequest(m: *Model, end: usize, fresh: bool) !void {
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    if (fresh) resetState(m);
    const st = try ensureState(m);
    st.bound_fresh = fresh;
    if (m.onEngine()) {
        try store_mod.reserveStateWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), true, end, stateStream(m));
        if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
        return;
    }
    for (st.layers, 0..) |*ls, li| {
        const goal: usize = @intCast(m.cfg.storeRows(li, end));
        // With SSD KV offload `ls.comp`'s buffer is `.none` (rows live in the runtime); binding
        // it would allocate a buffer the offload path never uses.
        if (st.offload_rt == null) if (ls.comp) |*rows| try rows.bind(goal, stateStream(m));
        if (ls.idx_k) |*rows| try rows.bind(goal, stateStream(m));
    }
}

/// Whether the state the model runs was made for the request whose first forward this is (`bindRequest`); the forward
/// takes it, so a second one at position 0 resets as it always did.
pub fn takeBoundState(m: *Model) bool {
    const at = liveSlot(m) catch return false;
    const st = &(at.* orelse return false);
    defer st.bound_fresh = false;
    return st.bound_fresh and st.n == 0;
}

/// The rows each layer's compressed-row store holds now, by layer (`kv_cache.Room.rows`); 0 where a layer has none.
pub fn rowCaps(st: *const State, into: *[cfg_mod.max_layers]u32) void {
    for (st.layers, 0..) |*ls, li| into[li] = if (ls.comp) |r| @intCast(r.cap) else 0;
}

/// The state the model runs; null when it holds none.
pub fn currentState(m: *const Model) !?*const State {
    try checkLent(m);
    const at: *const ?State = if (m.bound) |r| &r.state else &m.dec_state;
    return if (at.*) |*st| st else null;
}

/// Whether the state stands where the forwards of the request over `cache` left it.
pub fn ownedBy(m: *const Model, cache: *const anyopaque) !bool {
    const st = (try currentState(m)) orelse return false;
    return st.owner == @intFromPtr(cache);
}

pub fn ensureState(m: *Model) !*State {
    const at = try liveSlot(m);
    if (at.* == null) at.* = try newState(m);
    if (m.bound) |r| {
        if (m.loop != null and r.ablation != null) return error.Dsv41AblationUnsupportedLoop;
        at.*.?.ablation = r.ablation;
    }
    if (m.loop != null and at.*.?.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    return &at.*.?;
}

pub fn resetState(m: *Model) void {
    // Reached only through a bound forward or a hook that checked its lend.
    const at = liveSlot(m) catch @panic("dsv41: a state reset with no state lent (Dsv41StateNotLent)");
    // Layers in flight read the state about to be freed.
    moe_mod.drainQuietly(m.pipeCtx(), null);
    m.dropAhead();
    if (at.*) |*st| st.deinit();
    at.* = null;
    if (m.bound) |r| {
        r.rows_base = 0;
    } else if (moe_mod.streamsExperts(&m.experts)) {
        m.spec_history.reset();
    }
}

/// From here `m`'s ops go to the engine of our own, and an MLX stream among them is refused by name. Returns the
/// stream `ownEnd` puts back.
pub fn ownBegin(m: *Model) S {
    const was = m.s;
    m.s = mlx.engine.stream();
    if (m.own_depth == 0) m.own_side = mlx.engine.makers(true);
    m.own_depth += 1;
    return was;
}

/// The outermost `ownEnd` gives the engine's scope back as the first `ownBegin` found it.
pub fn ownEnd(m: *Model, was: S) void {
    m.own_depth -= 1;
    if (m.own_depth == 0) m.own_side.end();
    m.s = was;
}

fn setWideArms(m: *Model) void {
    var arms = cfg_mod.WideArms.of(m.fused, kernels.hcExpandProbed());
    arms.grouped_heads = m.fused and m.act == .bfloat16 and m.attn_epilogue;
    if (m.cfg.wide_arms) |prev| {
        arms.loop_extra_layers = prev.loop_extra_layers;
        arms.loop_resident_bytes = prev.loop_resident_bytes;
    }
    m.cfg.wide_arms = arms;
}

/// Sets the kernels off (the diagnostic `SUSHI_DSV41_COMPOSED`, the KLD A/B's teacher arm) or on, and says which.
pub fn setFused(m: *Model, composed: bool) void {
    m.fused = !composed;
    setWideArms(m);
    log.info("[dsv41] fused kernels {s}{s}, hc expand kernel {s}\n", .{ if (m.fused) "on" else "off", if (composed) " (diag)" else "", if (m.fused and kernels.hcExpandProbed()) "on" else "off" });
}

/// Keeps the matrix-unit attention arm only if its trial against the SIMD kernel at this model's head shape is within
/// `bar` of the peak; a declined arm leaves the SIMD kernel serving.
pub fn setAttnNax(m: *Model, bar: f64) !void {
    if (!m.attn_nax or !kernels.attnNaxFits(m.cfg.heads, m.cfg.head_dim)) {
        m.attn_nax = false;
        return;
    }
    m.attn_nax = try arm_trial.run(m.s, kernels.attnNaxTrial, .{ m.gpa, m.s, m.cfg.heads, m.cfg.head_dim, m.cfg.rope_dim, m.cfg.o_groups, bar });
    if (m.attn_nax) log.info("[dsv41] attention kernel on the matrix units\n", .{}) else log.warn("[dsv41] attention kernel: the matrix-unit trial differs from the SIMD kernel (bar={e:.2}), SIMD serves\n", .{bar});
}

/// Keeps the matrix-unit hyper-connection mix only if its trial against the ALU kernel at this model's stream shape is
/// within `bar` of the peak; a declined arm leaves the ALU kernel serving.
pub fn setHcMixNax(m: *Model, bar: f64) !void {
    const c = &m.cfg;
    if (!m.hc_mix_nax or !kernels.hcMixNaxFits(c.hc_mult, c.dim, (2 + c.hc_mult) * c.hc_mult)) {
        m.hc_mix_nax = false;
        return;
    }
    m.hc_mix_nax = try arm_trial.run(m.s, kernels.hcMixNaxTrial, .{ m.gpa, m.s, c.hc_mult, c.dim, bar });
    if (m.hc_mix_nax) log.info("[dsv41] hyper-connection mix on the matrix units\n", .{}) else log.debug("[dsv41] hyper-connection mix: the matrix-unit trial differs from the ALU kernel, the ALU kernel serves\n", .{});
}

/// Keeps the matrix-unit index scan only if its trial gave the scalar kernel's bits on this GPU; a declined arm leaves the
/// scalar kernel serving.
pub fn setIndexNax(m: *Model) !void {
    if (!m.index_nax or !kernels.indexNaxFits(.fp4_ue8m0, 32, m.cfg.index_heads, m.cfg.index_head_dim)) {
        m.index_nax = false;
        return;
    }
    m.index_nax = try arm_trial.run(m.s, kernels.indexNaxTrials, .{ m.gpa, m.s });
    if (m.index_nax) log.info("[dsv41] index scan on the matrix units\n", .{}) else log.info("[dsv41] index scan: the matrix-unit trial differs from the scalar kernel, the scalar kernel serves\n", .{});
}

pub fn setDsparkExact(m: *Model, on: bool) void {
    m.dspark_exact = on;
    if (m.hasVerifySlack() and !on) log.info("[dsv41] verify rounds sum by width (SUSHI_DSV41_DSPARK_EXACT=0): greedy text may differ with the round mix\n", .{});
}

// ── single-request pass & forward ────────────────────────────────────────

/// One in-flight speculative streamed layer in `Pass.spec_ring`.
pub const SpecEntry = struct {
    u: Unresolved,
    /// `Undo` of this entry's layer `u.li` (taken before `u.li` ran, only when an earlier entry existed in the ring).
    undo: ?w_mod.Undo = null,
    /// True when `undo` owns `State.spec_undo` (fixed slot 0).
    uses_fixed_undo: bool = false,
    /// Logical visit index (`p.sh.visit`) when `u.li` ran (restored on replay).
    visit: usize = 0,
    /// True once `u.idx` has been committed in a GPU command buffer.
    idx_submitted: bool = true,

    pub fn dropUndo(self: *SpecEntry) void {
        if (self.undo) |*un| un.deinit();
        self.undo = null;
    }

    pub fn deinit(self: *SpecEntry) void {
        self.u.deinit();
        self.dropUndo();
    }
};

pub const SpecRing = moe_mod.SpecRing(SpecEntry);

/// One chunk of a request in flight: the residual streams between layers, the Engram rows and what layers hand
/// down, over the state `st` the chunk extends. `extendSpan` runs every layer in turn; a layer-major capture
/// holds one `Pass` per window and runs layer `li` of each before any runs `li + 1`.
pub const Pass = struct {
    st: *State,
    ids: []const u32,
    p0: usize,
    span: usize,
    rows: []u32,
    x: A,
    cpre: A,
    sh: Shared,
    /// DSpark: the mean of the hyper-connection copies entering each target layer, `[L, dim]` apiece.
    targets: [cfg_mod.max_targets]A = @splat(none),
    /// CED: the rows the decoder runs over, set by `planCed` (null: every layer runs every row).
    tail: ?usize = null,
    /// The chunk's Engram rows read on a thread while the layers before each Engram layer run.
    engram_pf: ?*engram.Prefetch = null,
    engram_inputs: [cfg_mod.max_engram]?engram.Table.Input = @splat(null),
    /// Tokens whose Engram rows this rank reads and applies (its shard of each microbatch); 0: the chunk's whole rows.
    engram_local_tokens: usize = 0,
    /// The prompt tokens after this chunk, whose Engram rows are read while the chunk runs (`aheadEngram`).
    ahead: []const u32 = &.{},
    ahead_started: bool = false,
    /// Optional row count reported to `reportChunk` when the pass replays only a CED tail (`dsv41_macro.run`).
    report_rows: usize = 0,
    /// `[L]` bool, the rows inside an image span (none for text): they route by the image bias and take no Engram write.
    img: A = none,
    /// In-flight speculative streamed layers (`1..4` deep on Cooler without `PassFixed`, else `1`).
    spec_ring: SpecRing = .{},
    /// Each Engram layer's rows, read once per pass: a rebuilt layer reuses them.
    engram_rows: [cfg_mod.max_engram]A = @splat(none),
    /// Rolling-window speculative routing gate for streamed layers in this pass.
    spec_gate: moe_mod.SpecGate = .{},
    x_turn: u1 = 0,
    cpre_turn: u1 = 0,
    unres_turn: u1 = 0,
    targets_fixed: bool = true,
    pend_ex: ?PendEx = null,
    /// Current core pass index inside `runLayers` (`0` outside the core or when loop is off).
    loop_q: usize = 0,

    pub fn deinit(self: *Pass, gpa: std.mem.Allocator) void {
        if (self.pend_ex) |ex| ex.deinit();
        self.spec_ring.deinit();
        for (self.engram_rows) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.engram_inputs) |input| if (input) |rows| rows.deinit(gpa);
        if (self.engram_pf) |pf| pf.finish();
        if (self.img.ctx != null) _ = mlx.mlx_array_free(self.img);
        gpa.free(self.rows);
        if (self.x.ctx != null) _ = mlx.mlx_array_free(self.x);
        if (self.cpre.ctx != null) _ = mlx.mlx_array_free(self.cpre);
        for (self.targets) |t| if (t.ctx != null) {
            _ = mlx.mlx_array_free(t);
        };
        self.sh.deinit(gpa);
    }
};

/// The soft tokens of a request's images, `[1, N, dim]` or `[N, dim]` in prompt order (the tower's whole spans,
/// delimiters included), and how many earlier chunks consumed: the chunk's `image_token_id` positions take the
/// next rows.
pub const VisionRows = struct { rows: A, offset: usize };

/// The residual streams before layer 0 (the embedding in every hyper-connection copy) and the first pre-mix weights.
pub fn startStreams(sc: *Scope, m: *const Model, emb: A, L: usize, active: ?@import("../ablation.zig").Active) !struct { A, A } {
    const c = &m.cfg;
    const token_rows = if (active) |a| try projection.project(sc, emb, a) else emb;
    const x = sc.out(try sc.contiguous(try sc.broadcast(try sc.expand(token_rows, 1), &.{ ci(L), ci(c.hc_mult), ci(c.dim) })));
    errdefer _ = mlx.mlx_array_free(x);
    const first = try sc.op2(mlx.mlx_equal, try sc.arange(0, c.hc_mult), try sc.i(0));
    return .{ x, sc.out(try sc.broadcast(try sc.astype(first, .float32), &.{ ci(L), ci(c.hc_mult) })) };
}

/// Embeds `ids` as the chunk of `st` that starts at position `p0` (extending its Engram history) and returns the
/// pass before layer 0. `ids` must outlive the pass.
pub fn beginPass(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize) !Pass {
    return beginPassWith(m, st, ids, p0, span, null);
}

/// How many of `ids` sit in an image span.
pub fn imageRows(m: *const Model, ids: []const u32) usize {
    return if (m.cfg.image_token_id == 0) 0 else std.mem.count(u32, ids, &.{m.cfg.image_token_id});
}

/// Whether `ids` splices `vision`'s rows. An image id with no row behind it is a plain token, as the release's forward
/// has no image mask without image spans: one a text prompt holds, or one the model emitted (a request's rows are all
/// consumed by then).
pub fn splicesRows(m: *const Model, ids: []const u32, vision: ?VisionRows) bool {
    const vr = vision orelse return false;
    return vr.offset * m.cfg.dim < mlx.mlx_array_size(vr.rows) and imageRows(m, ids) > 0;
}

/// The image positions of `ids` (`id_arr`, its `[L]` int32 ids) take `vision`'s next rows in `emb`. Returns their
/// `[L]` bool mask, a handle the caller frees. Only for `ids` that `splicesRows`.
pub fn spliceImage(sc: *Scope, m: *const Model, ids: []const u32, id_arr: A, vr: VisionRows, emb: *A) !A {
    const c = &m.cfg;
    const L = ids.len;
    for (m.layers[0..c.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) return error.Dsv41VisionBiasMissing;
    const take = try sc.a.alloc(i32, L);
    defer sc.a.free(take);
    var k = vr.offset;
    for (ids, take) |t, *o| {
        o.* = if (t == c.image_token_id) ci(k) else 0;
        k += @intFromBool(t == c.image_token_id);
    }
    if (k * c.dim > mlx.mlx_array_size(vr.rows)) return error.Dsv41VisionRowsShort;
    const is_img = try sc.op2(mlx.mlx_equal, id_arr, try sc.i(@intCast(c.image_token_id)));
    const img = sc.out(is_img);
    errdefer _ = mlx.mlx_array_free(img);
    const picked = try sc.astype(try sc.take(try sc.reshape(vr.rows, &.{ -1, ci(c.dim) }), try sc.ints(take, &.{ci(L)}), 0), m.act);
    emb.* = try sc.where(try sc.expand(is_img, -1), picked, emb.*);
    return img;
}

/// `beginPass` with the images of the request: the span positions of `ids` take `vision`'s rows.
pub fn beginPassWith(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize, vision: ?VisionRows) !Pass {
    return beginSegment(m, st, ids, p0, span, vision, false);
}

pub fn beginSegment(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize, vision: ?VisionRows, joined: bool) !Pass {
    try flushMain(m, st);
    const gpa = m.gpa;
    const L = ids.len;

    const hist0 = st.hist.items.len;
    errdefer st.hist.shrinkRetainingCapacity(hist0);
    var rows: []u32 = &.{};
    errdefer gpa.free(rows);
    if (m.hash) |*hs| {
        const comp = try gpa.alloc(u32, L);
        defer gpa.free(comp);
        for (ids, comp) |t, *o| o.* = m.compressedId(t);
        rows = try gpa.alloc(u32, L * hs.n_layers * hs.cols());
        hs.rows(st.hist.items, comp, rows);
        try st.hist.appendSlice(gpa, comp);
    }

    var sc = m.scope();
    defer sc.deinit();
    const host = try sc.a.alloc(i32, L);
    defer sc.a.free(host);
    for (host, ids) |*o, t| o.* = @intCast(t);
    const id_arr = try sc.ints(host, &.{ci(L)});
    var emb = try m.embed.rows(&sc, id_arr, m.act); // [L, dim]
    var img: A = none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    if (splicesRows(m, ids, vision)) img = try spliceImage(&sc, m, ids, id_arr, vision.?, &emb);
    if (m.loop != null and st.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    const x, const cpre = try startStreams(&sc, m, emb, L, st.ablation);
    errdefer _ = mlx.mlx_array_free(x);
    errdefer _ = mlx.mlx_array_free(cpre);
    // A decode-width pass builds layer 0 on these lazily: the embedding is a few microseconds of GPU work.
    if (L > exl3.kernels.DECODE_ROWS_MAX) {
        const made: []const A = if (img.ctx != null) &.{ x, cpre, img } else &.{ x, cpre };
        try if (moe_mod.pipeOn(m.moeCtx(), L)) w_mod.submitAll(made) else evalAll(made);
    }
    var sh = try Shared.init(gpa, (L + span - 1) / span);
    errdefer sh.deinit(gpa);
    if (!joined) try sh.setBos(gpa, m.s, &m.cfg, ids);
    return .{
        .st = st,
        .ids = ids,
        .p0 = p0,
        .span = span,
        .rows = rows,
        .x = x,
        .cpre = cpre,
        .sh = sh,
        .img = img,
        .spec_gate = if (moe_mod.streamsExperts(&m.experts)) m.spec_history.seed() else .{},
    };
}

/// Whether layer `li` of the pass is statically eligible to queue its routed chain from the stream's cache map.
fn specEligible(m: *const Model, p: *const Pass, li: usize) bool {
    if (p.st.ablation != null or !m.route_spec or m.sync_layers or p.ids.len > cfg_mod.route_spec_rows) return false;
    if (m.trace != null or m.profile != null or p.tail != null or p.img.ctx != null) return false;
    const hk = switch (m.experts) {
        .resident => return false,
        .hook => |hk| hk,
    };
    const sp = hk.spec orelse return false;
    return sp.can(hk.ctx, li);
}

pub fn adoptInitialPassFixed(m: *const Model, p: *Pass) !void {
    const pf = m.activePassFixed() orelse return;
    if (p.ids.len > NARROW_ROWS) return;
    const fx = try store_mod.storeFixed(&pf.x[0], p.x, pf.x_cap, stateStream(m));
    errdefer _ = mlx.mlx_array_free(fx);
    const fc = try store_mod.storeFixed(&pf.cpre[0], p.cpre, pf.cpre_cap, stateStream(m));
    w_mod.freeHandle(&p.x);
    w_mod.freeHandle(&p.cpre);
    p.x = fx;
    p.cpre = fc;
    p.x_turn = 0;
    p.cpre_turn = 0;
}

/// Whether layer `li` overwrites `sh.topk` or `sh.cand`, requiring any older speculative entries beyond `li - 1`
/// to be settled first so rollback never replays a pre-index layer after `sh.topk`/`sh.cand` changed.
pub fn writesSelection(m: *const Model, li: usize) bool {
    return m.isIndexSource(li) or (m.cfg.cand_source >= 0 and li == @as(usize, @intCast(m.cfg.cand_source)));
}

/// Maximum in-flight speculative depth allowed for `m`: `4` on Cooler when `PassFixed` is inactive (all D97
/// planned loads and `.dry` probes), else `1` (legacy `PassFixed` 2-slot unres ring or MLX fallback).
pub fn maxSpecDepth(m: *const Model) usize {
    if (m.activePassFixed() != null or !mlx.engine.isStream(m.s)) return 1;
    return moe_mod.SpecGate.max_spec_depth;
}

/// Ensures the oldest entry in `ring` has its router picks (`idx`) committed to a GPU CB before waiting on it
/// or queuing a resident/head pass behind it, so `waitWritten` takes `waitForKeepWarm` instead of draining.
pub fn ensureFrontSubmitted(m: *const Model, ring: anytype) !void {
    const f = ring.frontConst() orelse return;
    if (!f.idx_submitted) {
        if (mlx.engine.isStream(m.s)) try mlx.engine.submit();
        ring.markAllSubmitted();
    }
}

/// Checks all unresolved speculative layers on `p` (if any), rolling back and replaying on miss until the ring is empty.
pub fn settleLast(m: *Model, p: *Pass) !bool {
    if (p.spec_ring.isEmpty()) return false;
    w_mod.settle_site = .settle_last;
    defer w_mod.settle_site = .settle;
    var any_missed = false;
    while (!p.spec_ring.isEmpty()) {
        if (try settleOldest(m, p, false)) any_missed = true;
    }
    return any_missed;
}

/// Drains `p.spec_ring` down to at most `keep` entries (preserving overlap when `keep == 1`).
fn drainSpecRingTo(m: *Model, p: *Pass, keep: usize) !void {
    while (p.spec_ring.len > keep) {
        _ = try settleOldest(m, p, keep > 0);
    }
}

/// Settles the oldest entry in `p.spec_ring` (FIFO). On hit, promotes the next entry to front and drops its `Undo`.
/// On miss, restores every newer entry's `Undo` in reverse LIFO order, adopts exact output, and replays those layers.
fn settleOldest(m: *Model, p: *Pass, spec_last_replay: bool) !bool {
    if (p.spec_ring.isEmpty()) return false;
    try ensureFrontSubmitted(m, &p.spec_ring);
    var oldest = p.spec_ring.popFront().?;
    var oldest_alive = true;
    defer if (oldest_alive) oldest.deinit();
    const trailing = bindTrailingCoda(m, oldest.u.li);
    defer trailing.end();
    const latest_visit: usize = if (p.spec_ring.backConst()) |b| b.visit else oldest.visit;
    var exact = try moe_mod.settleRecordAt(m.moeCtx(), &oldest.u, latest_visit) orelse {
        p.spec_gate.noteHit();
        p.spec_ring.dropFrontUndo();
        return false;
    };
    errdefer if (exact.ctx != null) {
        _ = mlx.mlx_array_free(exact);
    };

    var replay_lis: [SpecRing.cap]usize = undefined;
    var replay_visits: [SpecRing.cap]usize = undefined;
    var n_replay: usize = 0;
    for (0..p.spec_ring.len) |i| {
        const e = p.spec_ring.atConst(i);
        replay_lis[n_replay] = e.u.li;
        replay_visits[n_replay] = e.visit;
        n_replay += 1;
    }
    // Restore Undos in strict reverse LIFO order (newest to oldest) and free discarded speculative entries.
    while (p.spec_ring.popBack()) |entry| {
        var e = entry;
        defer e.deinit();
        if (e.undo) |*un| try un.restore();
    }
    if (n_replay > 0) p.sh.clearUnpackedAll();

    if (n_replay == 0) {
        if (m.activePassFixed()) |pf| if (p.ids.len <= NARROW_ROWS) {
            const ex_take = exact;
            exact = none;
            defer _ = mlx.mlx_array_free(ex_take);
            const nxt = p.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], ex_take, pf.x_cap, stateStream(m));
            w_mod.freeHandle(&p.x);
            p.x = fx;
            p.x_turn = nxt;
            oldest.deinit();
            oldest_alive = false;
            p.spec_gate.noteMiss(m.route_spec_rebuilds);
            return true;
        };
        _ = mlx.mlx_array_free(p.x);
        p.x = exact;
        exact = none;
        oldest.deinit();
        oldest_alive = false;
        p.spec_gate.noteMiss(m.route_spec_rebuilds);
        return true;
    }

    _ = mlx.mlx_array_free(p.x);
    _ = mlx.mlx_array_free(p.cpre);
    if (m.activePassFixed() != null and p.ids.len <= NARROW_ROWS) {
        p.x = none;
        p.cpre = none;
        const ex_take = exact;
        exact = none;
        try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, ex_take, w_mod.handle(oldest.u.pre), stateStream(m));
    } else {
        p.x = exact;
        exact = none;
        p.cpre = w_mod.handle(oldest.u.pre);
    }
    // Release prior unresolved views before replaying so both `pf.unres` slots stay sole.
    oldest.deinit();
    oldest_alive = false;
    p.spec_gate.noteMiss(m.route_spec_rebuilds);
    try w_mod.submit(p.x);

    for (0..n_replay) |j| {
        const rli = replay_lis[j];
        const is_last = (j + 1 == n_replay);
        const on = is_last and spec_last_replay and specEligible(m, p, rli) and p.spec_gate.canSpec(m.route_spec_rebuilds);
        p.sh.spec_on = on;
        p.sh.spec_ride_cb = false;
        p.sh.visit = replay_visits[j];
        const built = try buildLayer(m, p, rli);
        if (built.unres) |u| {
            p.spec_ring.push(.{
                .u = u,
                .undo = null,
                .uses_fixed_undo = false,
                .visit = p.sh.visit,
                .idx_submitted = built.committed,
            });
            if (built.committed) p.spec_ring.markAllSubmitted();
        }
    }
    return true;
}

// ── Cooler-native looped reasoning (`--loop`) ───────────────────────────

fn ownHostF32(m: *Model, data: []const f32, shape: []const c_int, resident_bytes: *u64) !A {
    const a = try mlx.newData(data.ptr, shape, .float32);
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_array_eval(a));
    try m.owned.append(m.gpa, a);
    resident_bytes.* += @as(u64, data.len) * @sizeOf(f32);
    return a;
}

fn ownLoraPair(m: *Model, s: S, opt: ?lora_mod.Pair, scale: f32, round: loop_mod.Round, resident_bytes: *u64) !?w_mod.LoraPair {
    const p = opt orelse return null;
    if (p.b.zero) return null;
    const ash: [3]c_int = if (p.a.groups > 1) .{ ci(p.a.groups), ci(p.a.rows), ci(p.a.cols) } else .{ ci(p.a.rows), ci(p.a.cols), 0 };
    const bsh: [3]c_int = if (p.b.groups > 1) .{ ci(p.b.groups), ci(p.b.rows), ci(p.b.cols) } else .{ ci(p.b.rows), ci(p.b.cols), 0 };
    const a_ndim: usize = if (p.a.groups > 1) 3 else 2;
    const b_ndim: usize = if (p.b.groups > 1) 3 else 2;
    const a_raw = try mlx.newData(p.a.data.ptr, ash[0..a_ndim], .float32);
    defer _ = mlx.mlx_array_free(a_raw);
    const a_t = try loop_ops.prepareLoraAT(s, a_raw);
    errdefer _ = mlx.mlx_array_free(a_t);
    try mlx.check(mlx.mlx_array_eval(a_t));
    try m.owned.append(m.gpa, a_t);
    resident_bytes.* += @as(u64, p.a.data.len) * @sizeOf(f32);
    const b = try ownHostF32(m, p.b.data, bsh[0..b_ndim], resident_bytes);
    return .{
        .a_t = a_t,
        .b = b,
        .scale = scale,
        .round = w_mod.toOpsRound(round),
        .zero = false,
    };
}

fn stackDownPairs(m: *Model, s: S, p0: ?w_mod.LoraPair, p1: ?w_mod.LoraPair, resident_bytes: *u64) !?w_mod.StackedDown {
    const a0 = (p0 orelse return null).a_t;
    const a1 = (p1 orelse return null).a_t;
    const r0 = dim(a0, 0);
    const r1 = dim(a1, 0);
    const k0 = dim(a0, 1);
    if (k0 != dim(a1, 1)) return error.LoraShape;
    const pair_arr = [2]A{ a0, a1 };
    const vec = mlx.mlx_vector_array_new_data(&pair_arr, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(stacked));
    try m.owned.append(m.gpa, stacked);
    resident_bytes.* += @as(u64, (r0 + r1) * k0) * @sizeOf(f32);
    return .{ .a_t = stacked, .r0 = r0, .r1 = r1 };
}

fn bindLoopAdapter(m: *Model, s: S, ad: *const lora_mod.Adapter, first: usize, out: []w_mod.LayerLora, round: loop_mod.Round, upload: bool, resident_bytes: *u64) !void {
    if (ad.hasRouted()) return error.LoraRoutedUnsupported;
    for (ad.layers) |al| {
        if (al.index < first or al.index - first >= out.len) return error.LoopAdapterLayers;
        const ly = &m.layers[al.index];
        if (al.q.b.cols != ly.wq_a.outDim() or al.o.b.cols != ly.wo_b.outDim()) return error.LoraShape;
        if (al.wide.q_b) |p| if (p.b.cols != ly.wq_b.outDim()) return error.LoraShape;
        if (al.wide.kv) |p| if (p.b.cols != ly.wkv.outDim()) return error.LoraShape;
        if (al.wide.o_a) |p| if (p.a.groups != m.cfg.o_groups or p.b.groups != m.cfg.o_groups or p.b.cols != m.cfg.o_lora) return error.LoraShape;
        for (al.wide.sh, ly.shared) |op, l| if (op) |p| if (p.b.cols != l.outDim()) return error.LoraShape;
    }
    if (!upload) return;
    for (ad.layers) |al| {
        const sc = ad.scale;
        const q = try ownLoraPair(m, s, al.q, sc, round, resident_bytes);
        const o = try ownLoraPair(m, s, al.o, sc, round, resident_bytes);
        const qb = try ownLoraPair(m, s, al.wide.q_b, sc, round, resident_bytes);
        const kv = try ownLoraPair(m, s, al.wide.kv, sc, round, resident_bytes);
        const oa = try ownLoraPair(m, s, al.wide.o_a, sc, round, resident_bytes);
        const sh0 = try ownLoraPair(m, s, al.wide.sh[0], sc, round, resident_bytes);
        const sh1 = try ownLoraPair(m, s, al.wide.sh[1], sc, round, resident_bytes);
        const sh2 = try ownLoraPair(m, s, al.wide.sh[2], sc, round, resident_bytes);
        out[al.index - first] = .{
            .q = q,
            .o = o,
            .qb = qb,
            .kv = kv,
            .oa = oa,
            .sh = .{ sh0, sh1, sh2 },
            .attn_in_stack = try stackDownPairs(m, s, q, kv, resident_bytes),
            .ffn_in_stack = try stackDownPairs(m, s, sh0, sh1, resident_bytes),
        };
        const ly = &m.layers[al.index];
        if (out[al.index - first].shared() and ly.shared_gu == null) {
            ly.shared_gu = try w_mod.fuseSharedNonDestructive(m.gpa, &m.owned, &m.built, s, &.{ &ly.shared[0], &ly.shared[1] }, resident_bytes);
        }
    }
}

fn stqBytes(q: w_mod.Stq) u64 {
    var n: u64 = 0;
    for ([3]A{ q.p.trellis, q.p.suh, q.p.svh }) |a| {
        if (a.ctx != null) n += @intCast(mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a));
    }
    return n;
}

fn loadFoldedStqLin(lc: *w_mod.LoadCtx, w: *model_weights.Weights, li: usize, comptime tail: []const u8, dec: exl3.format.Decode, grouped: bool, c: *const Config, bytes_out: *u64) !Lin {
    var buf: w_mod.NameBuf = undefined;
    const base = try w_mod.key(&buf, "model.layers.{d}." ++ tail, .{li});
    var q = (try w_mod.loadStq(lc, w, base)) orelse return error.MissingWeight;
    q.dec = dec;
    if (grouped) {
        try w_mod.expectRank(q.p.trellis, 4);
        if (dim(q.p.trellis, 0) != c.o_groups or q.outDim() != c.o_lora) return error.Dsv41WeightLayout;
    }
    bytes_out.* += stqBytes(q);
    return .{ .w = none, .stq = q };
}

fn loadFoldedLayers(
    m: *Model,
    io: std.Io,
    loop_dir: []const u8,
    ex: *const loop_mod.Loaded,
    core_folded: []?w_mod.FoldedSlot,
    coda_folded: []?w_mod.FoldedSlot,
    resident_bytes: *u64,
) !bool {
    var ldir = try std.Io.Dir.cwd().openDir(io, loop_dir, .{});
    defer ldir.close(io);
    const abs_path = try ldir.realPathFileAlloc(io, loop_mod.folded_filename, m.gpa);
    defer m.gpa.free(abs_path);

    var folded_w = try model_weights.loadWeightsSingleFile(m.gpa, abs_path);
    defer folded_w.deinit();

    const owned_start = m.owned.items.len;
    errdefer {
        while (m.owned.items.len > owned_start) {
            _ = mlx.mlx_array_free(m.owned.pop().?);
        }
        @memset(core_folded, null);
        @memset(coda_folded, null);
    }

    const s = stateStream(m);
    const host_eng = mlx.engine.enter(s);
    defer host_eng.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var batch: InitBatch = .{};
    defer batch.deinit(m.gpa);
    var lc = m.loadCtx();
    lc.s = s;
    lc.init_batch = &batch;

    const folded_dec = exl3.format.Decode{
        .codebook = .spec1,
        .window = .w15,
        .table = exl3.codebook_tables.indexOf("spec1-w15"),
    };
    const c = &m.cfg;
    const mt = ex.meta;
    var added_bytes: u64 = 0;

    const Role = struct {
        ad: ?lora_mod.Adapter,
        first: usize,
        out: []?w_mod.FoldedSlot,
    };
    for ([2]Role{
        .{ .ad = ex.core, .first = mt.core_start, .out = core_folded },
        .{ .ad = ex.coda, .first = mt.core_end, .out = coda_folded },
    }) |role| {
        const ad = role.ad orelse continue;
        for (ad.layers) |al| {
            const li: usize = al.index;
            if (li < role.first or li - role.first >= role.out.len) return error.LoopAdapterLayers;
            const ly = &m.layers[li];
            var folded: w_mod.TrunkSlice = .{
                .wq_a = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wq_a", folded_dec, false, c, &added_bytes),
                .wq_b = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wq_b", folded_dec, false, c, &added_bytes),
                .wkv = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wkv", folded_dec, false, c, &added_bytes),
                .wo_a = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wo_a", folded_dec, true, c, &added_bytes),
                .wo_b = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wo_b", folded_dec, false, c, &added_bytes),
                .shared = .{
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w1", folded_dec, false, c, &added_bytes),
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w3", folded_dec, false, c, &added_bytes),
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w2", folded_dec, false, c, &added_bytes),
                },
            };
            if (ly.comp == null) {
                folded.in_shared = try w_mod.fuseShared(&lc, &.{ &folded.wq_a, &folded.wkv });
            } else if (ly.comp.?.wgate == null) {
                folded.in_shared = try w_mod.fuseSharedNonDestructive(m.gpa, &m.owned, &m.built, s, &.{ &folded.wq_a, &folded.wkv, &ly.comp.?.wkv }, &added_bytes);
            }
            const sb: exl3.Bank = .{
                .gate = folded.shared[0].stq.?.p,
                .up = folded.shared[1].stq.?.p,
                .down = folded.shared[2].stq.?.p,
            };
            folded.shared_lane = exl3.rate_groups.SharedLane.of(sb);
            role.out[li - role.first] = .{
                .stock = w_mod.TrunkSlice.capture(ly),
                .folded = folded,
            };
        }
    }
    try batch.flush();
    resident_bytes.* += added_bytes;
    return true;
}

fn disownLin(lc: *w_mod.LoadCtx, lin: Lin) void {
    if (lin.stq) |q| {
        lc.disown(q.p.trellis);
        lc.disown(q.p.suh);
        lc.disown(q.p.svh);
    } else {
        lc.disown(lin.w);
        lc.disown(lin.s);
    }
}

fn disownShared(lc: *w_mod.LoadCtx, sh: exl3.linear.Shared) void {
    lc.disown(sh.p.trellis);
    lc.disown(sh.p.suh);
    lc.disown(sh.p.svh);
}

fn loadFoldedDsparkStqLin(
    lc: *w_mod.LoadCtx,
    w: *model_weights.Weights,
    base: []const u8,
    dec: exl3.format.Decode,
    grouped: bool,
    want_in: usize,
    want_out: usize,
    c: *const Config,
    bytes_out: *u64,
) !Lin {
    var q = (try w_mod.loadStq(lc, w, base)) orelse return error.MissingWeight;
    q.dec = dec;
    try w_mod.expectRank(q.p.trellis, 4);
    const tsh = mlx.getShape(q.p.trellis);
    if (grouped) {
        if (tsh[0] != @as(c_int, @intCast(c.o_groups)) or @as(usize, @intCast(tsh[1])) * 16 != want_in or q.outDim() != want_out)
            return error.Dsv41WeightLayout;
    } else {
        if (tsh[0] != 1 or @as(usize, @intCast(tsh[1])) * 16 != want_in or q.outDim() != want_out)
            return error.Dsv41WeightLayout;
    }
    bytes_out.* += stqBytes(q);
    return .{ .w = none, .stq = q };
}

/// Loads verified `<loop_dir>/folded_dspark.safetensors` into `m.owned`, rebuilds each stage's fused
/// `in_shared` and `shared_lane`, and atomically swaps into `m.dspark.?` and `m.layers[c.layers..]`
/// while disowning and freeing every replaced stock DSpark array (0 leaks, 0 double-frees).
fn loadFoldedDspark(
    m: *Model,
    io: std.Io,
    loop_dir: []const u8,
    dmeta: loop_mod.FoldedDsparkMeta,
) !u64 {
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const n_mtp: usize = c.n_mtp;
    comptime std.debug.assert(loop_mod.folded_dspark_max_block == cfg_mod.ring_slack - 1);
    if (n_mtp == 0 or dmeta.n_mtp != c.n_mtp or m.layers.len < c.layers + n_mtp or dmeta.block_size > loop_mod.folded_dspark_max_block)
        return error.Dsv41WeightLayout;

    var ldir = try std.Io.Dir.cwd().openDir(io, loop_dir, .{});
    defer ldir.close(io);
    const abs_path = try ldir.realPathFileAlloc(io, loop_mod.folded_dspark_filename, m.gpa);
    defer m.gpa.free(abs_path);

    var folded_w = try model_weights.loadWeightsSingleFile(m.gpa, abs_path);
    defer folded_w.deinit();

    const new_stages = try m.gpa.alloc(w_mod.TrunkSlice, n_mtp);
    defer m.gpa.free(new_stages);

    const owned_start = m.owned.items.len;
    const built_before = m.built;
    errdefer {
        while (m.owned.items.len > owned_start) {
            _ = mlx.mlx_array_free(m.owned.pop().?);
        }
        m.built = built_before;
    }

    const s = stateStream(m);
    const host_eng = mlx.engine.enter(s);
    defer host_eng.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var batch: InitBatch = .{};
    defer batch.deinit(m.gpa);
    var lc = m.loadCtx();
    lc.s = s;
    lc.init_batch = &batch;

    const folded_dec = exl3.format.Decode{
        .codebook = .spec1,
        .window = .w15,
        .table = exl3.codebook_tables.indexOf("spec1-w15"),
    };
    const geom = lora_mod.Geometry.of(c);
    const main_in = @as(usize, c.dspark.n_targets) * geom.dim;
    var loaded_bytes: u64 = 0;

    // 1. Load folded mtp.0.main_proj
    const new_main_proj = try loadFoldedDsparkStqLin(&lc, &folded_w, "mtp.0.main_proj", folded_dec, false, main_in, geom.dim, c, &loaded_bytes);

    // 2. Load all n_mtp stages' 8 dense STQ linears + rebuild in_shared & shared_lane
    var kb: w_mod.NameBuf = undefined;
    for (0..n_mtp) |si| {
        var folded: w_mod.TrunkSlice = .{
            .wq_a = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wq_a"), folded_dec, false, geom.dim, geom.q_lora, c, &loaded_bytes),
            .wq_b = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wq_b"), folded_dec, false, geom.q_lora, geom.q_out, c, &loaded_bytes),
            .wkv = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wkv"), folded_dec, false, geom.dim, geom.kv_out, c, &loaded_bytes),
            .wo_a = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wo_a"), folded_dec, true, geom.gin, geom.o_lora, c, &loaded_bytes),
            .wo_b = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wo_b"), folded_dec, false, geom.o_in, geom.dim, c, &loaded_bytes),
            .shared = .{
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w1"), folded_dec, false, geom.dim, geom.inter, c, &loaded_bytes),
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w3"), folded_dec, false, geom.dim, geom.inter, c, &loaded_bytes),
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w2"), folded_dec, false, geom.inter, geom.dim, c, &loaded_bytes),
            },
        };
        folded.in_shared = try w_mod.fuseShared(&lc, &.{ &folded.wq_a, &folded.wkv });
        const sb: exl3.Bank = .{
            .gate = folded.shared[0].stq.?.p,
            .up = folded.shared[1].stq.?.p,
            .down = folded.shared[2].stq.?.p,
        };
        folded.shared_lane = exl3.rate_groups.SharedLane.of(sb);
        new_stages[si] = folded;
    }

    // 3. Load optional merged Markov head [vocab, rank] in activation dtype
    var new_markov_embed: ?A = null;
    var new_markov_head: ?A = null;
    if (dmeta.has_markov) {
        const last = n_mtp - 1;
        const me = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "markov_head.embed.weight"), m.act);
        const mh = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "markov_head.head.weight"), m.act);
        try w_mod.expectRank(me, 2);
        try w_mod.expectRank(mh, 2);
        if (dim(me, 0) != c.vocab or dim(me, 1) != c.dspark.rank or dim(mh, 0) != c.vocab or dim(mh, 1) != c.dspark.rank)
            return error.Dsv41WeightLayout;
        loaded_bytes += @intCast(mlx.mlx_array_size(me) * mlx.mlx_array_itemsize(me));
        loaded_bytes += @intCast(mlx.mlx_array_size(mh) * mlx.mlx_array_itemsize(mh));
        new_markov_embed = me;
        new_markov_head = mh;
    }

    // 3b. Load optional v2 DSpark extras (3 global + 13 per stage) with exact 1:1 owned-array parity.
    const StageExtras = struct {
        attn_norm: A,
        ffn_norm: A,
        q_norm: A,
        kv_norm: A,
        sink: A,
        gate_w: A,
        gate_bias: A,
        hc_attn: w_mod.Hc,
        hc_ffn: w_mod.Hc,
    };
    var new_conf: ?A = null;
    var new_main_norm: ?A = null;
    var new_norm: ?A = null;
    var new_stage_extras: []StageExtras = &.{};
    defer if (new_stage_extras.len > 0) m.gpa.free(new_stage_extras);
    if (dmeta.has_extras) {
        const last = n_mtp - 1;
        const conf = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "confidence_head.proj.weight"), .float32);
        const main_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", 0, "main_norm.weight"), m.act);
        const final_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "norm.weight"), m.act);
        try w_mod.expectRank(conf, 2);
        try w_mod.expectRank(main_norm, 1);
        try w_mod.expectRank(final_norm, 1);
        if (dim(conf, 0) != 1 or dim(conf, 1) != c.dim + c.dspark.rank or
            dim(main_norm, 0) != c.dim or dim(final_norm, 0) != c.dim)
            return error.Dsv41WeightLayout;
        for ([_]A{ conf, main_norm, final_norm }) |arr|
            loaded_bytes += @intCast(mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr));
        new_conf = conf;
        new_main_norm = main_norm;
        new_norm = final_norm;

        new_stage_extras = try m.gpa.alloc(StageExtras, n_mtp);
        const hc_mix = (2 + c.hc_mult) * c.hc_mult;
        const hc_in = c.hc_mult * c.dim;
        for (0..n_mtp) |si| {
            const attn_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn_norm.weight"), m.act);
            const ffn_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn_norm.weight"), m.act);
            const q_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.q_norm.weight"), m.act);
            const kv_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.kv_norm.weight"), m.act);
            const sink = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.attn_sink"), .float32);
            const gate_w = try w_mod.loadStored(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.gate.weight"));
            if (mlx.mlx_array_dtype(gate_w) != .bfloat16) return error.Dsv41WeightLayout;
            const gate_bias = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.gate.bias"), .float32);
            const hc_attn = try w_mod.loadHc(&lc, &folded_w, "mtp", si, "attn");
            const hc_ffn = try w_mod.loadHc(&lc, &folded_w, "mtp", si, "ffn");

            try w_mod.expectRank(attn_norm, 1);
            try w_mod.expectRank(ffn_norm, 1);
            try w_mod.expectRank(q_norm, 1);
            try w_mod.expectRank(kv_norm, 1);
            try w_mod.expectRank(sink, 3);
            try w_mod.expectRank(gate_w, 2);
            try w_mod.expectRank(gate_bias, 2);
            if (dim(attn_norm, 0) != c.dim or dim(ffn_norm, 0) != c.dim or
                dim(q_norm, 0) != c.q_lora or dim(kv_norm, 0) != c.head_dim or
                dim(sink, 0) != 1 or dim(sink, 1) != c.heads or dim(sink, 2) != 1 or
                dim(gate_w, 0) != c.dspark.experts or dim(gate_w, 1) != c.dim or
                dim(gate_bias, 0) != 1 or dim(gate_bias, 1) != c.dspark.experts or
                dim(hc_attn.fn_w, 0) != hc_mix or dim(hc_attn.fn_w, 1) != hc_in or
                dim(hc_attn.scale, 0) != 3 or dim(hc_attn.base, 0) != hc_mix or
                dim(hc_ffn.fn_w, 0) != hc_mix or dim(hc_ffn.fn_w, 1) != hc_in or
                dim(hc_ffn.scale, 0) != 3 or dim(hc_ffn.base, 0) != hc_mix)
                return error.Dsv41WeightLayout;

            for ([_]A{
                attn_norm,   ffn_norm,     q_norm,       kv_norm,       sink,
                gate_w,      gate_bias,    hc_attn.fn_w, hc_attn.scale, hc_attn.base,
                hc_ffn.fn_w, hc_ffn.scale, hc_ffn.base,
            }) |arr| loaded_bytes += @intCast(mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr));

            new_stage_extras[si] = .{
                .attn_norm = attn_norm,
                .ffn_norm = ffn_norm,
                .q_norm = q_norm,
                .kv_norm = kv_norm,
                .sink = sink,
                .gate_w = gate_w,
                .gate_bias = gate_bias,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
            };
        }
    }

    // Flush all staged reshapes/casts before committing; everything past this line is infallible.
    try batch.flush();
    lc.init_batch = null;

    // 4. Transactional swap + clean disown of replaced stock DSpark arrays.
    const old_main_proj = ds.main_proj;
    ds.main_proj = new_main_proj;
    disownLin(&lc, old_main_proj);

    if (dmeta.has_markov) {
        m.freeFullMarkovHead();
        const old_me = ds.markov_embed;
        const old_mh = ds.markov_head;
        ds.markov_embed = new_markov_embed.?;
        ds.markov_head = new_markov_head.?;
        lc.disown(old_me);
        lc.disown(old_mh);
    }

    if (dmeta.has_extras) {
        const old_conf = ds.conf;
        const old_main_norm = ds.main_norm;
        const old_norm = ds.norm;
        ds.conf = new_conf.?;
        ds.main_norm = new_main_norm.?;
        ds.norm = new_norm.?;
        lc.disown(old_conf);
        lc.disown(old_main_norm);
        lc.disown(old_norm);

        for (0..n_mtp) |si| {
            const ly = &m.layers[c.layers + si];
            const ex = new_stage_extras[si];
            const old_attn_norm = ly.attn_norm;
            const old_ffn_norm = ly.ffn_norm;
            const old_q_norm = ly.q_norm;
            const old_kv_norm = ly.kv_norm;
            const old_sink = ly.sink;
            const old_gate_w = ly.gate_w;
            const old_gate_bias = ly.gate_bias;
            const old_hc_attn = ly.hc_attn;
            const old_hc_ffn = ly.hc_ffn;

            ly.attn_norm = ex.attn_norm;
            ly.ffn_norm = ex.ffn_norm;
            ly.q_norm = ex.q_norm;
            ly.kv_norm = ex.kv_norm;
            ly.sink = ex.sink;
            ly.gate_w = ex.gate_w;
            ly.gate_bias = ex.gate_bias;
            ly.hc_attn = ex.hc_attn;
            ly.hc_ffn = ex.hc_ffn;

            lc.disown(old_attn_norm);
            lc.disown(old_ffn_norm);
            lc.disown(old_q_norm);
            lc.disown(old_kv_norm);
            lc.disown(old_sink);
            lc.disown(old_gate_w);
            lc.disown(old_gate_bias);
            lc.disown(old_hc_attn.fn_w);
            lc.disown(old_hc_attn.scale);
            lc.disown(old_hc_attn.base);
            lc.disown(old_hc_ffn.fn_w);
            lc.disown(old_hc_ffn.scale);
            lc.disown(old_hc_ffn.base);
        }
    }

    for (0..n_mtp) |si| {
        const ly = &m.layers[c.layers + si];
        const old_slice = w_mod.TrunkSlice.capture(ly);
        const old_shared_gu = ly.shared_gu;
        new_stages[si].applyTo(ly);
        ly.shared_gu = null;

        disownLin(&lc, old_slice.wq_a);
        disownLin(&lc, old_slice.wq_b);
        disownLin(&lc, old_slice.wkv);
        disownLin(&lc, old_slice.wo_a);
        disownLin(&lc, old_slice.wo_b);
        disownLin(&lc, old_slice.shared[0]);
        disownLin(&lc, old_slice.shared[1]);
        disownLin(&lc, old_slice.shared[2]);
        if (old_slice.in_shared) |sh| disownShared(&lc, sh);
        if (old_shared_gu) |sh| disownShared(&lc, sh);
    }

    if (dmeta.block_size > 0) {
        m.cfg.dspark.block = dmeta.block_size;
    }

    return loaded_bytes;
}

/// Attaches a validated loop export `ex` at pass depth `depth` once at load time before any state is created.
/// Uploads pre-baked `tanh(gs)` (f32, `gs_is_tanh = true`), pre-baked `tanh(gm)` when `delta_rms_match` is set,
/// pre-transposed `a_t` (`loop_ops.prepareLoraAT`), and pre-stacked shared-input LoRA down-projections
/// (`wq_a`+`wkv` and `shexp_w1`+`shexp_w3`).
pub fn attachLoop(m: *Model, ex: *const loop_mod.Loaded, depth: usize) !void {
    return attachLoopWithFolded(m, ex, depth, null, null, .{});
}

/// `attachLoop` with optional `<loop_dir>/folded_trunk.safetensors` verification & loading against `pack_dir`.
/// Falls back cleanly to live LoRA when `SUSHI_LOOP_LIVE=1`, when `folded_trunk.safetensors` is absent, or on
/// any header/hash/shape mismatch (never crashes).
pub fn attachLoopWithFolded(
    m: *Model,
    ex: *const loop_mod.Loaded,
    depth: usize,
    loop_dir: ?[]const u8,
    pack_dir: ?[]const u8,
    spec: loop_mod.LoopSpec,
) !void {
    const mt = ex.meta;
    const c = &m.cfg;
    if (m.loop != null or m.dec_state != null or m.bound != null) return error.LoopAttachLate;
    if (depth < 1 or depth > loop_mod.max_depth or (mt.control and depth > 1)) return error.LoopDepth;
    if (mt.core_end > c.layers or mt.dim != c.dim or mt.hc != c.hc_mult or ex.entries.len + 1 != mt.passes) return error.LoopGeometry;
    for (mt.core_start..mt.core_end) |li| if (m.layers[li].comp != null or c.isKvSource(li) or c.ratios[li] != 1) return error.LoopCoreNotConsumer;
    if (m.ced_split) |sp| if (mt.core_start <= sp) return error.LoopCoreNotConsumer;
    if (ex.core) |*a| if (a.hasRouted()) return error.LoraRoutedUnsupported;
    if (ex.coda) |*a| if (a.hasRouted()) return error.LoraRoutedUnsupported;

    const adapters_active = depth > 1 or mt.control;
    const lp = try m.gpa.create(Loop);
    errdefer m.gpa.destroy(lp);
    const entries = try m.gpa.alloc(w_mod.EntryW, if (adapters_active) ex.entries.len else 0);
    errdefer m.gpa.free(entries);
    const core = try m.gpa.alloc(w_mod.LayerLora, mt.coreLen());
    errdefer m.gpa.free(core);
    const coda = try m.gpa.alloc(w_mod.LayerLora, c.layers - mt.core_end);
    errdefer m.gpa.free(coda);
    const core_folded = try m.gpa.alloc(?w_mod.FoldedSlot, mt.coreLen());
    errdefer m.gpa.free(core_folded);
    const coda_folded = try m.gpa.alloc(?w_mod.FoldedSlot, c.layers - mt.core_end);
    errdefer m.gpa.free(coda_folded);
    @memset(core, .{});
    @memset(coda, .{});
    @memset(core_folded, null);
    @memset(coda_folded, null);

    const s = stateStream(m);
    var resident_bytes: u64 = 0;
    var folded_active = false;
    var folded_digest: u64 = 0;
    var folded_rate_n: u32 = 0;
    var folded_dspark_active = false;
    var folded_dspark_has_markov = false;
    var folded_dspark_has_extras = false;
    var folded_dspark_block_size: u32 = 0;
    var folded_dspark_digest: u64 = 0;
    var folded_dspark_rate_n: u32 = 0;

    // Try verified calibrated LDLQ folded trunk before entering the Cooler upload scope (loadWeightsSingleFile
    // maps directly into sushi-owned GPU weight regions).
    if (adapters_active and c.trunk_dec != null and !tp.on()) {
        if (loop_dir) |ldir| {
            const pdir = pack_dir orelse "";
            const io = std.Io.Threaded.global_single_threaded.io();
            switch (loop_mod.inspectFoldedTrunk(m.gpa, io, ldir, pdir, ex, lora_mod.Geometry.of(c))) {
                .absent => {},
                .skipped_live_env => {
                    log.info("[dsv41] loop: SUSHI_LOOP_LIVE=1 set, bypassing folded_trunk.safetensors (live LoRA)\n", .{});
                },
                .mismatch => |why| {
                    log.warn("[dsv41] loop: {s}; falling back to live LoRA\n", .{why});
                },
                .verified => |fmeta| {
                    if (loadFoldedLayers(m, io, ldir, ex, core_folded, coda_folded, &resident_bytes)) |_| {
                        folded_active = true;
                        folded_digest = fmeta.digest();
                        folded_rate_n = fmeta.rate_n;
                        log.info("[dsv41] loop: calibrated LDLQ folded_trunk.safetensors active (spec1-w15 rate_n={d}, {d} core + {d} coda layers, {d:.1} MB)\n", .{
                            fmeta.rate_n,
                            if (ex.core) |co| co.layers.len else 0,
                            fmeta.coda_layers,
                            @as(f64, @floatFromInt(resident_bytes)) / (1024.0 * 1024.0),
                        });
                    } else |err| {
                        log.warn("[dsv41] loop: failed loading folded_trunk.safetensors ({s}); falling back to live LoRA\n", .{@errorName(err)});
                        @memset(core_folded, null);
                        @memset(coda_folded, null);
                    }
                },
            }
        }
    }

    {
        const host = mlx.engine.enter(s);
        defer host.end();
        const wide = mlx.engine.widePhase();
        defer wide.end();

        if (adapters_active) {
            const D: c_int = ci(mt.dim);
            const gs_tmp = try m.gpa.alloc(f32, @as(usize, mt.hc) * mt.dim);
            defer m.gpa.free(gs_tmp);
            for (ex.entries, entries) |e, *w| {
                for (e.gs, gs_tmp) |v, *o| o.* = std.math.tanh(v);
                const gs_tanh = try ownHostF32(m, gs_tmp, &.{ ci(mt.hc), D }, &resident_bytes);
                const gm_src = if (mt.delta_rms_match) blk: {
                    for (e.gm, gs_tmp) |v, *o| o.* = std.math.tanh(v);
                    break :blk gs_tmp;
                } else e.gm;
                const gm = try ownHostF32(m, gm_src, &.{ ci(mt.hc), D }, &resident_bytes);
                const a_raw = try mlx.newData(e.a.ptr, &.{ 2 * D, ci(mt.entry_rank) }, .float32);
                defer _ = mlx.mlx_array_free(a_raw);
                const a_t = try loop_ops.prepareLoraAT(s, a_raw);
                errdefer _ = mlx.mlx_array_free(a_t);
                try mlx.check(mlx.mlx_array_eval(a_t));
                try m.owned.append(m.gpa, a_t);
                resident_bytes += @as(u64, e.a.len) * @sizeOf(f32);
                const b = try ownHostF32(m, e.b, &.{ ci(mt.entry_rank), D }, &resident_bytes);
                w.* = .{
                    .bufs = .{
                        .gs = gs_tanh,
                        .gm = gm,
                        .a_t = a_t,
                        .b = b,
                        .s_hat_mode = .rms_match,
                        .gs_is_tanh = true,
                        .delta_rms_match = mt.delta_rms_match,
                        .eps = 1e-6,
                    },
                    .zero = e.zero,
                };
            }
        }
        errdefer for (m.layers) |*ly| {
            ly.shared_gu = null;
        };
        // Skip live LoRA uploads and `shared_gu` construction when folded_trunk covers all adapted layers.
        const upload_live = adapters_active and !folded_active;
        if (ex.core) |*a| try bindLoopAdapter(m, s, a, mt.core_start, core, mt.round, upload_live, &resident_bytes);
        if (ex.coda) |*a| try bindLoopAdapter(m, s, a, mt.core_end, coda, mt.round, upload_live, &resident_bytes);
    }

    // Try verified calibrated LDLQ folded DSpark (ONLY when --loop T > 1 and DSpark is resident).
    // Placed strictly after all fallible entry/LoRA uploads and outside `mlx.engine.enter` so nothing
    // past this swap can fail and leave stock DSpark overwritten. Stock T = 1 (--loop off) never
    // calls attachLoopWithFolded and never touches folded_dspark.safetensors.
    if (depth > 1 and m.dspark != null and c.trunk_dec != null and !tp.on()) {
        if (loop_dir) |ldir| {
            const pdir = pack_dir orelse "";
            const io = std.Io.Threaded.global_single_threaded.io();
            switch (loop_mod.verifyFoldedDspark(m.gpa, io, ldir, pdir, loop_mod.DsparkGeometry.of(c))) {
                .absent => {},
                .skipped_env => {
                    log.info("[dsv41] loop: SUSHI_LOOP_LIVE/SUSHI_LOOP_DSPARK_OFF set, bypassing folded_dspark.safetensors (stock DSpark)\n", .{});
                },
                .mismatch => |why| {
                    log.warn("[dsv41] loop: {s}; keeping stock DSpark\n", .{why});
                },
                .verified => |dmeta| {
                    if (loadFoldedDspark(m, io, ldir, dmeta)) |loaded_bytes| {
                        folded_dspark_active = true;
                        folded_dspark_has_markov = dmeta.has_markov;
                        folded_dspark_has_extras = dmeta.has_extras;
                        folded_dspark_block_size = dmeta.block_size;
                        folded_dspark_digest = dmeta.digest();
                        folded_dspark_rate_n = dmeta.rate_n;
                        log.info("[dsv41] loop: calibrated LDLQ folded_dspark.safetensors active (spec1-w15 rate_n={d}, {d} stage(s), block={d}, markov={s}, extras={s}, {d:.1} MB)\n", .{
                            dmeta.rate_n,
                            dmeta.n_mtp,
                            m.cfg.dspark.block,
                            if (dmeta.has_markov) "merged" else "stock",
                            if (dmeta.has_extras) "v2" else "none",
                            @as(f64, @floatFromInt(loaded_bytes)) / (1024.0 * 1024.0),
                        });
                    } else |err| {
                        log.warn("[dsv41] loop: failed loading folded_dspark.safetensors ({s}); keeping stock DSpark\n", .{@errorName(err)});
                    }
                },
            }
        }
    }

    const early_exit_res = loop_mod.resolveEarlyExitCosDetailed(spec, loop_mod.rawEarlyExitCosEnv());
    const early_exit_cos: f32 = switch (early_exit_res.source) {
        .none => 0,
        .cli, .env, .setting => blk: {
            const thr = early_exit_res.cos;
            if (thr <= 0.0) break :blk 0;
            const label: []const u8 = switch (early_exit_res.source) {
                .cli => "--loop-exit-cos",
                .env => loop_mod.early_exit_cos_env,
                .setting => "loop_exit_cos",
                else => unreachable,
            };
            if (tp.on()) {
                log.info("[dsv41] loop: {s}={d:.4} ignored under tensor parallel (tp={d})\n", .{
                    label, thr, tp.size,
                });
                break :blk 0;
            }
            if (depth >= 3) {
                log.info("[dsv41] loop: early exit active ({s}={d:.4}, depth={d}, max_rows={d})\n", .{
                    label, thr, depth, loop_mod.early_exit_max_rows,
                });
                break :blk thr;
            }
            log.info("[dsv41] loop: {s}={d:.4} ignored at depth={d} (requires depth >= 3)\n", .{
                label, thr, depth,
            });
            break :blk 0;
        },
        .env_invalid => blk: {
            log.warn("[dsv41] loop: invalid {s} (expected float in (0.0, 1.0), or 0/1 for off); early exit disabled\n", .{
                loop_mod.early_exit_cos_env,
            });
            break :blk 0;
        },
    };

    lp.* = .{
        .meta = mt,
        .depth = depth,
        .entries = entries,
        .core = core,
        .coda = coda,
        .core_folded = core_folded,
        .coda_folded = coda_folded,
        .folded_active = folded_active,
        .folded_digest = folded_digest,
        .folded_rate_n = folded_rate_n,
        .folded_dspark_active = folded_dspark_active,
        .folded_dspark_has_markov = folded_dspark_has_markov,
        .folded_dspark_has_extras = folded_dspark_has_extras,
        .folded_dspark_block_size = folded_dspark_block_size,
        .folded_dspark_digest = folded_dspark_digest,
        .folded_dspark_rate_n = folded_dspark_rate_n,
        .digest = ex.digestWithFoldedAll(
            depth,
            if (folded_active) folded_digest else null,
            if (folded_dspark_active) folded_dspark_digest else null,
        ),
        .resident_bytes = resident_bytes,
        .early_exit_cos = early_exit_cos,
        .ring_window = loop_mod.ringWindow(),
    };
    if (lp.ring_window > 0) {
        log.info("[dsv41] loop: SUSHI_LOOP_RING_WINDOW={d} active for extra passes q >= 1 (swa={d}, q=0 full context)\n", .{
            lp.ring_window,
            loop_mod.extraRingWindow(c.window, lp.ring_window),
        });
    }
    c.setLoopStats(@intCast(lp.extraLayers()), resident_bytes);
    m.loop = lp;
}

/// Reconfigures an already-attached loop adapter in place (`depth`, `cd_omega`, `cd_ref`, `early_exit_cos`)
/// for zero-reload offline KLD sweeps. Requires all decode state to have been reset (`m.dec_state == null`
/// and `m.plans == null`) so extra-pass rings and stock/folded layer bindings match the new arm cleanly.
pub fn setLoopParams(m: *Model, depth: usize, cd_omega: f32, cd_ref: loop_mod.CdRef, exit_cos: f32) !void {
    const default_exit = @import("../loop_spec.zig").default_exit_cos;
    const lp = m.loop orelse {
        if (depth == 1 and cd_omega == 0 and exit_cos >= default_exit) return;
        return error.LoopMissing;
    };
    if (m.plans != null) return error.LoopSweepUnsupported;
    if (depth < 1 or depth > loop_mod.max_depth or (lp.meta.control and depth > 1)) return error.LoopDepth;
    if (m.dec_state != null) return error.LoopAttachLate;
    restoreLoopStock(m, lp);
    lp.depth = depth;
    lp.cd_omega = if (depth > 1) cd_omega else 0;
    lp.cd_ref = cd_ref;
    lp.early_exit_cos = if (depth >= 3 and !tp.on() and std.math.isFinite(exit_cos) and exit_cos > 0.0 and exit_cos < default_exit)
        exit_cos
    else
        0;
    lp.resetEarlyExitStats();
    m.cfg.setLoopStats(@intCast(lp.extraLayers()), lp.resident_bytes);
}

/// Restores all stock trunk slices and clears active LoRAs on every backbone layer.
pub fn restoreLoopStock(m: *Model, lp: *const Loop) void {
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    for (lp.core_folded, 0..) |opt, j| if (opt) |*sl| {
        sl.stock.applyTo(&m.layers[cs + j]);
        m.layers[cs + j].folded_active = false;
    };
    for (lp.coda_folded, 0..) |opt, j| if (opt) |*sl| {
        sl.stock.applyTo(&m.layers[ce + j]);
        m.layers[ce + j].folded_active = false;
    };
    for (0..m.cfg.layers) |li| {
        m.layers[li].lora = null;
        m.layers[li].folded_active = false;
    }
}

/// Binds core pass `q` (`q == 0` stock unless `control`; `q >= 1` folded trunk when available else live LoRA).
pub fn bindCorePass(m: *Model, lp: *const Loop, q: usize) void {
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    const adapted = q > 0 or lp.meta.control;
    for (cs..ce) |li| {
        const j = li - cs;
        if (adapted) {
            if (j < lp.core_folded.len) if (lp.core_folded[j]) |*sl| {
                sl.folded.applyTo(&m.layers[li]);
                m.layers[li].folded_active = true;
                m.layers[li].lora = null;
                continue;
            };
            m.layers[li].lora = &lp.core[j];
        } else {
            if (j < lp.core_folded.len) if (lp.core_folded[j]) |*sl| {
                sl.stock.applyTo(&m.layers[li]);
            };
            m.layers[li].folded_active = false;
            m.layers[li].lora = null;
        }
    }
}

/// Binds coda layers (`ce..layers`): folded trunk when available else live LoRA when `depth > 1 or control`.
pub fn bindCodaPass(m: *Model, lp: *const Loop) void {
    const ce: usize = lp.meta.core_end;
    const adapted = lp.depth > 1 or lp.meta.control;
    for (ce..m.cfg.layers) |li| {
        const j = li - ce;
        if (adapted) {
            if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                sl.folded.applyTo(&m.layers[li]);
                m.layers[li].folded_active = true;
                m.layers[li].lora = null;
                continue;
            };
            m.layers[li].lora = &lp.coda[j];
        } else {
            if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                sl.stock.applyTo(&m.layers[li]);
            };
            m.layers[li].folded_active = false;
            m.layers[li].lora = null;
        }
    }
}

pub const TrailingCodaGuard = struct {
    m: *Model,
    li: usize,
    bound_lora: bool = false,
    bound_folded: bool = false,

    pub fn end(self: TrailingCodaGuard) void {
        if (self.bound_lora) self.m.layers[self.li].lora = null;
        if (self.bound_folded) {
            if (self.m.loop) |lp| {
                const j = self.li - lp.meta.core_end;
                if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                    sl.stock.applyTo(&self.m.layers[self.li]);
                };
            }
            self.m.layers[self.li].folded_active = false;
        }
    }
};

/// Temporarily restores coda weights (folded trunk or live LoRA) on `li` when settling a trailing coda layer
/// after `runLayers`/`runLayersRows` has returned and restored stock weights.
pub fn bindTrailingCoda(m: *Model, li: usize) TrailingCodaGuard {
    const lp = m.loop orelse return .{ .m = m, .li = li };
    if (li < lp.meta.core_end or !(lp.depth > 1 or lp.meta.control)) return .{ .m = m, .li = li };
    const j = li - lp.meta.core_end;
    if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
        if (m.layers[li].folded_active) return .{ .m = m, .li = li };
        sl.folded.applyTo(&m.layers[li]);
        m.layers[li].folded_active = true;
        m.layers[li].lora = null;
        return .{ .m = m, .li = li, .bound_folded = true };
    };
    if (m.layers[li].lora != null) return .{ .m = m, .li = li };
    m.layers[li].lora = &lp.coda[j];
    return .{ .m = m, .li = li, .bound_lora = true };
}

/// Swaps the core layers' window rings with pass `q`'s `extra_rings` slots (`q >= 1`); pair with `defer` swap-back.
pub fn swapPassRings(st: *State, lp: *const Loop, q: usize) void {
    const cs: usize = lp.meta.core_start;
    const core_len: usize = lp.meta.coreLen();
    const base_extra = (q - 1) * core_len;
    for (0..core_len) |j| st.swapPassRing(cs + j, base_extra + j);
}

/// Copies the `n` newly written KV rows at positions `[p0, p0 + n)` from active core pass `exited_q`
/// (currently swapped into `st.layers[core_start..core_end]`) into every skipped pass `q2 > exited_q`
/// (`st.extra_rings[(q2 - 1) * core_len .. q2 * core_len]`), keeping all pass rings 100% position-aligned.
/// On MLX fallback (`!mlx.engine.isStream(s)`), submits updated skipped-pass rings via `w_mod.submitAll`
/// so lazy `slice_update` chains do not accumulate or break buffer donation across consecutive early exits.
pub fn syncSkippedPassRings(st: *State, lp: *const Loop, exited_q: usize, p0: usize, n: usize, s: S) !void {
    if (n == 0 or exited_q + 1 >= lp.depth) return;
    const cs: usize = lp.meta.core_start;
    const core_len: usize = lp.meta.coreLen();
    const flush_mlx = !mlx.engine.isStream(s);
    var pending: [64]A = undefined;
    var n_pending: usize = 0;
    var q2: usize = exited_q + 1;
    while (q2 < lp.depth) : (q2 += 1) {
        const base_extra = (q2 - 1) * core_len;
        for (0..core_len) |j| {
            const dst = &st.extra_rings[base_extra + j].win;
            try dst.copyRowsFrom(&st.layers[cs + j].win, p0, n, s);
            if (flush_mlx) {
                pending[n_pending] = dst.buf.array;
                n_pending += 1;
                if (n_pending == pending.len) {
                    try w_mod.submitAll(pending[0..n_pending]);
                    n_pending = 0;
                }
            }
        }
    }
    if (n_pending > 0) try w_mod.submitAll(pending[0..n_pending]);
}

/// Stores `x` into `lp.early_exit_prev_x` (fixed Cooler owner, lazily allocated in `widePhase` if null)
/// and returns a zero-copy view reshaped to `x`'s exact shape.
pub fn storeEarlyExitPrev(lp: *Loop, x: A, x_cap: c_int, s: S) !A {
    if (lp.early_exit_prev_x == null and mlx.engine.isStream(s)) {
        const wide = mlx.engine.widePhase();
        defer wide.end();
        return store_mod.storeFixed(&lp.early_exit_prev_x, x, x_cap, s);
    }
    return store_mod.storeFixed(&lp.early_exit_prev_x, x, x_cap, s);
}

/// Returns true iff every row `r in 0..L` of `cur` and `prev` (`[L, hc, dim]`) has finite f32 cosine
/// similarity `>= threshold`. Zero-norm or non-finite rows return `false`. Under D97 `.dry` probes,
/// evaluates the GPU reduction so arena sizing accounts for it, then defers branching to `plan_api.choose`.
pub fn convergedRows(cur: A, prev: A, threshold: f32, s: S) !bool {
    if (!std.math.isFinite(threshold) or threshold <= 0.0) return false;
    const L = dim(cur, 0);
    if (L == 0 or L > loop_mod.early_exit_max_rows) return false;
    const total = mlx.mlx_array_size(cur);
    if (total == 0 or mlx.mlx_array_size(prev) != total) return false;
    const W = total / L;

    var cur_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur_2d);
    var prev_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_2d);
    const sh2 = [2]c_int{ ci(L), ci(W) };
    try mlx.check(mlx.mlx_reshape(&cur_2d, cur, &sh2, 2, s));
    try mlx.check(mlx.mlx_reshape(&prev_2d, prev, &sh2, 2, s));

    var u_cast = none;
    defer w_mod.freeHandle(&u_cast);
    var v_cast = none;
    defer w_mod.freeHandle(&v_cast);
    const uf: A = if (mlx.mlx_array_dtype(cur_2d) == .float32) cur_2d else blk: {
        u_cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&u_cast, cur_2d, .float32, s));
        break :blk u_cast;
    };
    const vf: A = if (mlx.mlx_array_dtype(prev_2d) == .float32) prev_2d else blk: {
        v_cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&v_cast, prev_2d, .float32, s));
        break :blk v_cast;
    };

    var dot_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dot_s);
    {
        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, uf, vf, s));
        try mlx.check(mlx.mlx_sum_axis(&dot_s, prod, 1, false, s));
    }

    var nu_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nu_s);
    {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, uf, uf, s));
        try mlx.check(mlx.mlx_sum_axis(&nu_s, sq, 1, false, s));
    }

    var nv_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nv_s);
    {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, vf, vf, s));
        try mlx.check(mlx.mlx_sum_axis(&nv_s, sq, 1, false, s));
    }

    try evalAll(&.{ dot_s, nu_s, nv_s });
    if (plan_api.session.mode == .dry) return plan_api.choose(@src(), bool, false);

    const dots = (mlx.mlx_array_data_float32(dot_s) orelse return error.HostRead)[0..L];
    const nus = (mlx.mlx_array_data_float32(nu_s) orelse return error.HostRead)[0..L];
    const nvs = (mlx.mlx_array_data_float32(nv_s) orelse return error.HostRead)[0..L];
    const thr: f64 = @floatCast(threshold);
    for (0..L) |r| {
        const d = dots[r];
        const nu = nus[r];
        const nv = nvs[r];
        if (!std.math.isFinite(d) or !std.math.isFinite(nu) or !std.math.isFinite(nv)) return false;
        if (nu <= 0.0 or nv <= 0.0) return false;
        const denom = @sqrt(@as(f64, nu) * @as(f64, nv));
        if (!std.math.isFinite(denom) or denom <= 0.0) return false;
        const cos = @as(f64, d) / denom;
        if (!std.math.isFinite(cos) or cos < thr) return false;
    }
    return true;
}

/// Records one eligible decode step for early-exit telemetry and logs periodic summaries.
/// Skipped during D97 plan recording so dry/real probe passes do not skew live counters.
pub fn recordEarlyExitStep(lp: *Loop, exited: bool) void {
    if (plan_api.recording()) return;
    const elig = lp.early_exit_eligible_steps.fetchAdd(1, .monotonic) + 1;
    const ex = if (exited) lp.early_exit_steps.fetchAdd(1, .monotonic) + 1 else lp.early_exit_steps.load(.monotonic);
    if (elig % 256 == 0) {
        const rate = (@as(f64, @floatFromInt(ex)) * 100.0) / @as(f64, @floatFromInt(elig));
        log.info("[dsv41] loop early-exit: {d}/{d} steps ({d:.1}%, cos>={d:.4})\n", .{ ex, elig, rate, lp.early_exit_cos });
    }
}

/// Logical visit index of physical layer `li` in core pass `q` (`li` when loop is off or `depth <= 1`).
pub fn visitOf(m: *const Model, q: usize, li: usize) usize {
    const lp = m.loop orelse return li;
    return loop_mod.visitOf(lp.meta, lp.depth, q, li);
}

/// The selection the index sources hand down (`Shared.topk` / `Shared.cand`), saved at the core anchor
/// so every core pass re-reads the exact anchor selection (and clears unpacked KV caches on restore).
/// Uses inline `[1]A`/`[1]u8` storage for the narrow `spans <= 1` hot path (zero host heap allocations)
/// and swaps `PassFixed` backing slots in `take` so both `take` and `put` perform zero GPU copies even
/// when core layers include `index_sources` that overwrite `sh.topk[0]`.
pub const Selection = struct {
    pub const Target = enum { anchor, coda };

    topk_inline: [1]A = .{none},
    cand_inline: [1]A = .{none},
    ratio_inline: [1]u8 = .{0},
    topk_heap: []A = &.{},
    cand_heap: []A = &.{},
    ratio_heap: []u8 = &.{},
    len: usize = 0,
    heap: bool = false,

    fn topkSlice(self: *const Selection) []const A {
        return if (!self.heap) self.topk_inline[0..self.len] else self.topk_heap;
    }

    fn candSlice(self: *const Selection) []const A {
        return if (!self.heap) self.cand_inline[0..self.len] else self.cand_heap;
    }

    fn ratioSlice(self: *const Selection) []const u8 {
        return if (!self.heap) self.ratio_inline[0..self.len] else self.ratio_heap;
    }

    pub fn take(m: *const Model, sh: *const Shared) !Selection {
        return takeFor(m, sh, .anchor);
    }

    pub fn takeFor(m: *const Model, sh: *const Shared, target: Target) !Selection {
        if (sh.topk.len <= 1 and sh.cand.len == sh.topk.len and sh.topk_ratio.len == sh.topk.len) {
            var sel: Selection = .{ .len = sh.topk.len, .heap = false };
            if (sh.topk.len == 0) return sel;
            errdefer sel.deinit(m.gpa);
            sel.ratio_inline[0] = sh.topk_ratio[0];
            if (m.activePassFixed()) |pf| if (sh.slot < store_mod.max_joined_slots) {
                const s = stateStream(m);
                const slot = sh.slot;
                const pin_topk: ?*?A = switch (target) {
                    .anchor => &pf.sel_topk[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_topk[slot] else null,
                };
                const pin_ci32: ?*?A = switch (target) {
                    .anchor => &pf.sel_cand_i32[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_cand_i32[slot] else null,
                };
                const pin_cbool: ?*?A = switch (target) {
                    .anchor => &pf.sel_cand_bool[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_cand_bool[slot] else null,
                };
                if (sh.topk[0].ctx != null) {
                    const fits_topk = pin_topk != null and pin_topk.?.* != null and pf.topk_cap >= 0 and
                        dim(sh.topk[0], 0) <= store_mod.slot_row_cap and
                        mlx.mlx_array_size(sh.topk[0]) <= @as(usize, @intCast(pf.topk_cap));
                    sel.topk_inline[0] = if (fits_topk)
                        try store_mod.pinFixedSlot(&pf.topk[slot], pin_topk.?, sh.topk[0], pf.topk_cap, s)
                    else
                        w_mod.handle(sh.topk[0]);
                }
                if (sh.cand[0].ctx != null) {
                    const cdt = mlx.mlx_array_dtype(sh.cand[0]);
                    const cand_rows_ok = dim(sh.cand[0], 0) <= store_mod.slot_row_cap;
                    const cand_sz = mlx.mlx_array_size(sh.cand[0]);
                    if (cdt == .int32 and cand_rows_ok and pin_ci32 != null and pin_ci32.?.* != null and pf.cand_i32_cap >= 0 and cand_sz <= @as(usize, @intCast(pf.cand_i32_cap))) {
                        sel.cand_inline[0] = try store_mod.pinFixedSlot(&pf.cand_i32[slot], pin_ci32.?, sh.cand[0], pf.cand_i32_cap, s);
                    } else if (cdt == .bool_ and cand_rows_ok and pin_cbool != null and pin_cbool.?.* != null and pf.cand_bool_cap >= 0 and cand_sz <= @as(usize, @intCast(pf.cand_bool_cap))) {
                        sel.cand_inline[0] = try store_mod.pinFixedSlot(&pf.cand_bool[slot], pin_cbool.?, sh.cand[0], pf.cand_bool_cap, s);
                    } else {
                        sel.cand_inline[0] = w_mod.handle(sh.cand[0]);
                    }
                }
                return sel;
            };
            sel.topk_inline[0] = w_mod.handle(sh.topk[0]);
            sel.cand_inline[0] = w_mod.handle(sh.cand[0]);
            return sel;
        }
        const gpa = m.gpa;
        const t = try gpa.alloc(A, sh.topk.len);
        errdefer gpa.free(t);
        const r = try gpa.dupe(u8, sh.topk_ratio);
        errdefer gpa.free(r);
        const cd = try gpa.alloc(A, sh.cand.len);
        errdefer gpa.free(cd);
        for (sh.topk, t) |x, *o| o.* = w_mod.handle(x);
        for (sh.cand, cd) |x, *o| o.* = w_mod.handle(x);
        return .{ .topk_heap = t, .ratio_heap = r, .cand_heap = cd, .len = sh.topk.len, .heap = true };
    }

    pub fn put(self: *const Selection, m: *const Model, sh: *Shared) !void {
        _ = m;
        // On the narrow `PassFixed` path, `takeFor` already pinned the selection into `pf.sel_*` / `lp.coda_sel_*`
        // (swapping a fresh sole owner into `pf.topk[slot]`/`pf.cand_*[slot]`). Re-aliasing `sh` to the immutable
        // pinned view frees any prior pass's view of `pf.topk[slot]` (leaving it sole for core `index_source` writes)
        // with zero GPU copies.
        for (sh.topk, self.topkSlice()) |*x, a| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = w_mod.handle(a);
        }
        for (sh.cand, self.candSlice()) |*x, a| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = w_mod.handle(a);
        }
        @memcpy(sh.topk_ratio, self.ratioSlice());
        sh.clearUnpackedAll();
        sh.clearTopkWindowed();
    }

    pub fn deinit(self: *Selection, gpa: std.mem.Allocator) void {
        if (!self.heap) {
            if (self.len == 1) {
                w_mod.freeHandle(&self.topk_inline[0]);
                w_mod.freeHandle(&self.cand_inline[0]);
            }
            self.len = 0;
            return;
        }
        for (self.topk_heap) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.cand_heap) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(self.topk_heap);
        gpa.free(self.ratio_heap);
        gpa.free(self.cand_heap);
        self.topk_heap = &.{};
        self.ratio_heap = &.{};
        self.cand_heap = &.{};
        self.len = 0;
        self.heap = false;
    }
};

/// Minimum chunk row count for 2-microbatch TP GPU||RDMA encoder overlap.
pub const tp_microbatch_min_rows: usize = 2048;

/// Test seams for synthetic small-config GPU parity testing without real RDMA or L=2048.
pub var force_tp_microbatch_for_test: bool = false;
pub var tp_microbatch_min_rows_for_test: ?usize = null;
/// Simulates row-sharded index picks and Engram across this many ranks in one process (`mla.SpRows.sim`).
pub var tp_sp_sim_for_test: ?usize = null;

/// Pure parser for `SUSHI_DSV41_TP_MICROBATCH` (default ON; `0`/`off`/`false` disables).
pub fn tpMicrobatchEnabledWith(env_raw: ?[]const u8) bool {
    const raw = env_raw orelse return true;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return true;
}

/// `SUSHI_DSV41_TP_MICROBATCH` kill switch (default ON when `tp.on() and L >= 2048`).
pub fn tpMicrobatchEnabled() bool {
    return killSwitchOn("SUSHI_DSV41_TP_MICROBATCH");
}

/// `SUSHI_DSV41_TP_SP_INDEXER` opt-in switch for row-sharded index-source picks (default OFF; `1`/`on`/`true` enables).
pub fn tpSpIndexerEnabled() bool {
    return optInSwitchOn("SUSHI_DSV41_TP_SP_INDEXER");
}

fn killSwitchOn(comptime name: [:0]const u8) bool {
    const Cache = struct {
        const key = name;
        var cached: std.atomic.Value(u8) = .init(0);
    };
    const v = Cache.cached.load(.monotonic);
    if (v != 0) return v == 2;
    const raw = if (std.c.getenv(Cache.key)) |p| std.mem.sliceTo(p, 0) else null;
    const on = tpMicrobatchEnabledWith(raw);
    Cache.cached.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn optInSwitchOn(comptime name: [:0]const u8) bool {
    const Cache = struct {
        const key = name;
        var cached: std.atomic.Value(u8) = .init(0);
    };
    const v = Cache.cached.load(.monotonic);
    if (v != 0) return v == 2;
    const on = blk: {
        const raw = if (std.c.getenv(Cache.key)) |p| std.mem.sliceTo(p, 0) else break :blk false;
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) break :blk false;
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    };
    Cache.cached.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn lcmUsize(a: usize, b: usize) usize {
    if (a == 0 or b == 0) return @max(a, b);
    return (a / std.math.gcd(a, b)) *| b;
}

/// Computes the microbatch split point `half` for 2-microbatch GPU||RDMA encoder prefill (`A = [0..half)`,
/// `B = [half..L)`), or null when the pass is ineligible.
/// Guarantees `half` is aligned to `16` and every encoder compression ratio (and to `span` when `L >= 2 * span`),
/// and that both halves stay strictly above `NARROW_ROWS` (`16`).
pub fn microbatchSplit(m: *const Model, L: usize, span: usize, end_layer: usize) ?usize {
    if (!tpMicrobatchEnabled()) return null;
    const forced = if (comptime builtin.is_test) force_tp_microbatch_for_test else false;
    if (!tp.on() and !forced) return null;
    const min_rows: usize = if (comptime builtin.is_test) (tp_microbatch_min_rows_for_test orelse tp_microbatch_min_rows) else tp_microbatch_min_rows;
    if (L < min_rows) return null;
    if (m.loop != null or m.tap != null or m.trace != null or w_mod.width_probe != null or prof(m, L) != null) return null;
    if (m.borrowable_pools or moe_mod.streamsExperts(&m.experts)) return null;
    const split = m.ced_split orelse return null;
    if (end_layer == 0 or end_layer != split or split > m.cfg.layers) return null;
    if (split < m.cfg.layers and !m.isIndexSource(split)) return null;

    var align_step: usize = 16;
    for (0..end_layer) |li| {
        const r = m.ratio(li);
        if (r > 1) align_step = lcmUsize(align_step, r);
    }
    if (engramShard()) |sp| align_step = lcmUsize(align_step, sp.size);
    if (spIndexRows()) |sp| align_step = lcmUsize(align_step, sp.size);
    const span_step = if (span > 0) lcmUsize(align_step, span) else align_step;
    const step = if (L >= 2 * span_step) span_step else align_step;
    const half = ((L / 2) / step) * step;
    if (half <= NARROW_ROWS or L - half <= NARROW_ROWS) return null;
    return half;
}

fn microEligible(p: *const Pass) bool {
    return projection.spans.len == 0 and p.img.ctx == null and p.st.verify == null and p.spec_ring.isEmpty() and p.pend_ex == null;
}

/// Returns the aligned microbatch split point `half` if `p` can execute layers `0..end_layer` with
/// 2-microbatch GPU||RDMA overlap, else null.
pub fn canRunEncoderMicrobatch(m: *const Model, p: *const Pass, end_layer: usize) ?usize {
    if (!microEligible(p)) return null;
    return microbatchSplit(m, p.ids.len, p.span, end_layer);
}

pub fn takeEngram(m: *Model, p: *Pass, pf: *engram.Prefetch, ei: usize, n: usize) !A {
    if (p.engram_inputs[ei]) |rows| {
        p.engram_inputs[ei] = null;
        defer rows.deinit(m.gpa);
        return rows.dequant(&m.engrams[ei].table, n, m.act, m.s);
    }
    if (pf.shard_exchange != null) {
        if (mlx.engine.isStream(m.s)) {
            const rows = try pf.exchangeInput(p.p0, ei, 0);
            defer rows.deinit(m.gpa);
            return rows.dequant(&m.engrams[ei].table, n, m.act, m.s);
        }
        const raw = try pf.exchangeSharded(p.p0, ei, 0);
        defer raw.deinit(m.gpa);
        return m.engrams[ei].table.dequantAs(raw, n, m.act, m.s);
    }
    // Hand off the open GPU pass only when `pf.take` would actually block on Engram SSD reads, so already-ready
    // prefetches (including full-resident models with warm/finished Engram prefetches) never split a GPU CB.
    if (mlx.engine.isStream(m.s) and !pf.isReady(p.p0, ei, 0)) try mlx.engine.submit();
    const raw = try pf.take(p.p0, ei, 0);
    defer raw.deinit(m.gpa);
    return m.engrams[ei].table.dequantAs(raw, n, m.act, m.s);
}

fn loadMicrobatchEngram(m: *Model, p: *Pass, ei: usize) !A {
    const gpa = m.gpa;
    const L = p.ids.len;
    const hs = &m.hash.?;
    const nc = hs.cols();
    const e = &m.engrams[ei];
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    defer {
        const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
        m.engram_wait_ns += dt;
        timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(m.cfg.engram.layers[ei]));
    }
    if (p.engram_rows[ei].ctx == null) {
        const rt = w_mod.readStart();
        defer w_mod.readDone(.engram, rt);
        const raw_eng = if (plan_api.session.mode == .dry)
            try e.table.dequantDryAs(gpa, engramRows(p, L, nc), m.act, m.s)
        else if (p.engram_pf) |pf|
            try takeEngram(m, p, pf, ei, engramRows(p, L, nc))
        else blk: {
            const mine = try gpa.alloc(u32, L * nc);
            defer gpa.free(mine);
            for (0..L) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
            if (try e.table.tryReadCached(gpa, mine)) |raw| {
                defer raw.deinit(gpa);
                break :blk try e.table.dequantAs(raw, mine.len, m.act, m.s);
            }
            break :blk try e.table.gatherAs(gpa, mine, m.act, m.s);
        };
        p.engram_rows[ei] = raw_eng;
    }
    if (ei + 1 == m.engrams.len and plan_api.session.mode != .dry) aheadEngram(m, p) catch {};
    return p.engram_rows[ei];
}

/// The row shards for row-sharded index-source picks (`SUSHI_DSV41_TP_SP_INDEXER`).
fn spIndexRows() ?mla.SpRows {
    if (comptime builtin.is_test) if (tp_sp_sim_for_test) |n| return .{ .rank = 0, .size = n, .sim = true };
    if (!tp.on() or !tpSpIndexerEnabled()) return null;
    const size = tp.effSize();
    return if (size > 1) .{ .rank = tp.rank, .size = size } else null;
}

fn engramShard() ?moe_mod.EngramShard {
    if (comptime builtin.is_test) if (tp_sp_sim_for_test) |n| return .{ .rank = 0, .size = n, .sim = true };
    if (!tp.on()) return null;
    const size = tp.effSize();
    return if (size > 1) .{ .rank = tp.rank, .size = size } else null;
}

/// The `[lo, hi)` token ranges of an `L`-row wide chunk whose Engram rows this rank needs: with `wkv` row-sharded, a rank
/// applies only its own `L / size` rows of each microbatch (or of the whole chunk), so it reads only those and nothing
/// is exchanged. Null when any apply of the chunk takes whole rows. It repeats the decisions of
/// `canRunEncoderMicrobatch` and `moe_mod.engramShardFits`: one that differs makes the apply refuse the local rows.
fn engramLocalSlices(m: *const Model, p: *const Pass, L: usize, span: usize, out: *[2][2]usize) ?[]const [2]usize {
    if (m.tap != null or m.loop != null or L <= NARROW_ROWS) return null;
    const sp = engramShard() orelse return null;
    if (sp.sim) return null;
    const ctx = m.moeCtx();
    const half = if (microEligible(p)) (if (m.ced_split) |split| microbatchSplit(m, L, span, split) else null) else null;
    const parts: [2][2]usize = if (half) |h| .{ .{ 0, h }, .{ h, L } } else .{ .{ 0, L }, .{ L, L } };
    var n: usize = 0;
    for (parts) |part| {
        if (part[0] == part[1]) continue;
        const shard = moe_mod.engramShardFits(ctx, part[1] - part[0]) orelse return null;
        const rows = (part[1] - part[0]) / shard.size;
        out[n] = .{ part[0] + shard.rank * rows, part[0] + (shard.rank + 1) * rows };
        n += 1;
    }
    return out[0..n];
}

/// The rows `takeEngram` hands a pass: its local tokens' or the whole chunk's.
fn engramRows(p: *const Pass, L: usize, nc: usize) usize {
    return (if (p.engram_local_tokens != 0) p.engram_local_tokens else L) * nc;
}

fn sliceTokens(slices: []const [2]usize) usize {
    var n: usize = 0;
    for (slices) |sl| n += sl[1] - sl[0];
    return n;
}

fn replaceHandle(dst: *A, v: A) void {
    w_mod.freeHandle(dst);
    dst.* = v;
}

/// An in-flight all-sum collective of a microbatch and the scope that holds its input until it lands.
const Flight = struct {
    sc: Scope,
    h: tp.AsyncSum = .{},
    live: bool = false,
    open: bool = true,

    /// Starts an async all-sum on `x`, taking ownership of handle `x`.
    fn start(m: *const Model, x: A) !Flight {
        var f: Flight = .{ .sc = m.scope() };
        errdefer f.sc.deinit();
        const held = try f.sc.keep(x);
        f.h = try tp.sumBegin(&f.sc, held);
        f.live = true;
        return f;
    }

    /// The landed rows, moved into `dst`; the input's scope closes.
    fn land(self: *Flight, dst: *Scope) !A {
        const raw = try tp.sumAwait(&self.sc, &self.h);
        self.live = false;
        const kept = try dst.keep(self.sc.out(raw));
        self.sc.deinit();
        self.open = false;
        return kept;
    }

    fn deinit(self: *Flight) void {
        if (self.live) self.h.deinit();
        self.live = false;
        if (self.open) self.sc.deinit();
        self.open = false;
    }
};

/// One microbatch of an encoder pass, rows `[off, off + len)` of the chunk.
const Micro = struct {
    off: usize,
    len: usize,
    sh: Shared,
    x: A = none,
    cpre: A = none,
    /// The stream and split mixes the stage in progress leaves the next one.
    x1: A = none,
    pre: A = none,
    post: A = none,
    comb: A = none,

    fn init(m: *const Model, p: *const Pass, off: usize, len: usize) !Micro {
        var mb: Micro = .{ .off = off, .len = len, .sh = try Shared.init(m.gpa, (len + p.span - 1) / p.span) };
        errdefer mb.deinit(m.gpa);
        try mb.sh.setBos(m.gpa, m.s, &m.cfg, p.ids[off..][0..len]);
        mb.sh.floor = p.sh.floor;
        var sc = m.scope();
        defer sc.deinit();
        mb.x = sc.out(try sc.contiguous(try sc.slice(p.x, 0, off, off + len)));
        mb.cpre = sc.out(try sc.contiguous(try sc.slice(p.cpre, 0, off, off + len)));
        return mb;
    }

    fn deinit(self: *Micro, gpa: std.mem.Allocator) void {
        for ([_]*A{ &self.x, &self.cpre, &self.x1, &self.pre, &self.post, &self.comb }) |h| w_mod.freeHandle(h);
        self.sh.deinit(gpa);
    }

    /// Lands the routed experts' collective and expands the stream with it; the FFN stage's pre becomes `cpre`.
    fn expand(self: *Micro, m: *const Model, f: *Flight, active: ?@import("../ablation.zig").Active) !void {
        var esc = m.scope();
        defer esc.deinit();
        const y_raw = try f.land(&esc);
        const y = if (active) |act| try projection.project(&esc, y_raw, act) else y_raw;
        replaceHandle(&self.x, esc.out(try w_mod.hcExpand(&esc, m.fused, self.x1, y, self.post, self.comb)));
        replaceHandle(&self.cpre, self.pre);
        self.pre = none;
        for ([_]*A{ &self.x1, &self.post, &self.comb }) |h| w_mod.freeHandle(h);
    }
};

const MicroEngram = struct { ei: usize, table: A, nc: usize };

/// Layer `li`'s attention for `mb`, returning its in-flight all-sum collective.
fn microAttn(m: *Model, p: *Pass, mb: *Micro, li: usize, eng: ?MicroEngram, tgt: ?*A, actx: mla.AttnCtx, ectx: moe_mod.MoeCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var asc = m.scope();
    defer asc.deinit();
    var x = mb.x;
    if (eng) |e| {
        x = try moe_mod.engramWrite(&asc, ectx, &m.engrams[e.ei], x, try asc.slice(e.table, 0, mb.off * e.nc, (mb.off + mb.len) * e.nc), none);
    }
    if (tgt) |t| replaceHandle(t, asc.out(try asc.astype(try asc.mean(try asc.astype(x, .float32), 1, false), m.act)));
    var pa = try w_mod.hcPre(&asc, c, m.fused, m.hc_mix_nax, x, null, mb.cpre, &ly.hc_attn, ly.attn_norm);
    const sa = try pa.mix.splitOnce(&asc, c);
    if (eng != null) replaceHandle(&mb.x, asc.out(x));
    replaceHandle(&mb.x1, asc.out(pa.x1));
    replaceHandle(&mb.pre, asc.out(sa.pre));
    replaceHandle(&mb.post, asc.out(sa.post));
    replaceHandle(&mb.comb, asc.out(sa.comb));
    const o = try mla.attention(&asc, actx, p.st, li, pa.h, p.p0 + mb.off, &mb.sh, p.span, null);
    return Flight.start(m, asc.out(o));
}

/// Lands the previous layer's deferred MoE collective `pend`, fuses `hcExpand + hcPre` for layer `li`'s attention
/// in one `w_mod.hcPre` pass (zero intermediate `[L, 4, 5120]` DRAM round-trip), and runs attention, returning its
/// in-flight collective. Only called on layers with no Engram and no DSpark target.
fn microAttnWithPend(m: *Model, p: *Pass, mb: *Micro, li: usize, pend: *?Flight, active: ?@import("../ablation.zig").Active, actx: mla.AttnCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var asc = m.scope();
    defer asc.deinit();
    var f = pend.*.?;
    pend.* = null;
    defer f.deinit();
    const y_raw = try f.land(&asc);
    const y = if (active) |act| try projection.project(&asc, y_raw, act) else y_raw;
    const prev: HcPrev = .{ .y = y, .prev = .{ .sp = .{ .pre = mb.pre, .post = mb.post, .comb = mb.comb } } };
    var pa = try w_mod.hcPre(&asc, c, m.fused, m.hc_mix_nax, mb.x1, prev, none, &ly.hc_attn, ly.attn_norm);
    const sa = try pa.mix.splitOnce(&asc, c);
    replaceHandle(&mb.x1, asc.out(pa.x1));
    replaceHandle(&mb.pre, asc.out(sa.pre));
    replaceHandle(&mb.post, asc.out(sa.post));
    replaceHandle(&mb.comb, asc.out(sa.comb));
    w_mod.freeHandle(&mb.x);
    w_mod.freeHandle(&mb.cpre);
    const o = try mla.attention(&asc, actx, p.st, li, pa.h, p.p0 + mb.off, &mb.sh, p.span, null);
    return Flight.start(m, asc.out(o));
}

/// Lands `mb`'s attention collective, runs the FFN stage's hcPre, router, and routed experts, and starts the MoE collective.
fn microFfn(m: *const Model, mb: *Micro, li: usize, f: *Flight, active: ?@import("../ablation.zig").Active, mctx: moe_mod.MoeCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var fsc = m.scope();
    defer fsc.deinit();
    const a_raw = try f.land(&fsc);
    const a = if (active) |act| try projection.project(&fsc, a_raw, act) else a_raw;
    const prev: HcPrev = .{ .y = a, .prev = .{ .sp = .{ .pre = mb.pre, .post = mb.post, .comb = mb.comb } } };
    var pf = try w_mod.hcPre(&fsc, c, m.fused, m.hc_mix_nax, mb.x1, prev, none, &ly.hc_ffn, ly.ffn_norm);
    const routes = try moe_mod.router(&fsc, mctx, li, pf.h, none, mb.sh.bos, &pf.mix, false);
    const sf = try pf.mix.splitOnce(&fsc, c);
    replaceHandle(&mb.x1, fsc.out(pf.x1));
    replaceHandle(&mb.pre, fsc.out(sf.pre));
    replaceHandle(&mb.post, fsc.out(sf.post));
    replaceHandle(&mb.comb, fsc.out(sf.comb));
    const y = try moe_mod.moe(&fsc, mctx, li, pf.h, &mb.sh, routes, &.{ mb.pre, mb.post, mb.comb }, null);
    return Flight.start(m, fsc.out(y));
}

const EngramFlight = struct {
    sc: Scope,
    h: tp.AsyncSum = .{},
    live: bool = false,
    open: bool = true,

    fn start(m: *const Model, ectx: moe_mod.MoeCtx, e: *const w_mod.EngramLayer, x: A, rows: A, sp: moe_mod.EngramShard) !EngramFlight {
        var f: EngramFlight = .{ .sc = m.scope() };
        errdefer f.sc.deinit();
        const packed_local = try moe_mod.engramPackLocal(&f.sc, ectx, e, x, rows, sp);
        f.h = if (sp.sim)
            .{ .result = packed_local, .active = true, .passthrough = true }
        else
            try tp.allGatherBegin(&f.sc, packed_local);
        f.live = true;
        return f;
    }

    fn land(self: *EngramFlight, ectx: moe_mod.MoeCtx, dst: *A) !void {
        const packed_all = try tp.allGatherAwait(&self.sc, &self.h);
        self.live = false;
        const updated = try moe_mod.engramApplyPacked(&self.sc, ectx, dst.*, packed_all);
        replaceHandle(dst, self.sc.out(updated));
        self.sc.deinit();
        self.open = false;
    }

    fn deinit(self: *EngramFlight) void {
        if (self.live) self.h.deinit();
        self.live = false;
        if (self.open) self.sc.deinit();
        self.open = false;
    }
};

fn startMicroEngram(m: *const Model, mb: *const Micro, eng: MicroEngram, ectx: moe_mod.MoeCtx, sp: moe_mod.EngramShard) !EngramFlight {
    var rsc = m.scope();
    defer rsc.deinit();
    const per = if (sp.rows_local) sp.size else 1;
    const r0 = mb.off / per;
    const rows = try rsc.slice(eng.table, 0, r0 * eng.nc, (r0 + mb.len / per) * eng.nc);
    return EngramFlight.start(m, ectx, &m.engrams[eng.ei], mb.x, rows, sp);
}

/// 2-microbatch pipelined encoder prefill (`0..end_layer`): splits `L` rows into `A = [0..half)` and
/// `B = [half..L)` so causal Attention(A) writes KV rows `p0..p0+half`, starts its collective, and immediately runs
/// causal Attention(B) (reading A's committed KV rows) while A's crosses TB5 RDMA; likewise overlaps the
/// Attention(B) / MoE(A) / MoE(B) collectives with the other microbatch's GPU work, carrying MoE(B)'s collective
/// across the layer boundary into `li + 1`.
pub fn runEncoderMicrobatch(m: *Model, p: *Pass, end_layer: usize, half: usize) !void {
    const gpa = m.gpa;
    const c = &m.cfg;
    const L = p.ids.len;
    const actx = m.attnCtx();
    const mctx = m.moeCtx();
    var ectx = mctx;
    const active = p.st.ablation;
    ectx.ablation = active;
    if (p.engram_local_tokens != 0) {
        if (ectx.engram_shard) |*sp| sp.rows_local = true else return error.TpLost;
    }
    const on_engine = mlx.engine.isStream(m.s);

    var mb_a = try Micro.init(m, p, 0, half);
    defer mb_a.deinit(gpa);
    var mb_b = try Micro.init(m, p, half, L - half);
    defer mb_b.deinit(gpa);

    var pend_a: ?Flight = null;
    defer if (pend_a) |*f| f.deinit();
    var pend_b: ?Flight = null;
    defer if (pend_b) |*f| f.deinit();
    const defer_expand = on_engine and !m.sync_layers;

    for (0..end_layer) |li| {
        mb_a.sh.visit = li;
        mb_b.sh.visit = li;
        if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(gpa, li);
        const eng: ?MicroEngram = if (c.engram.layerAt(li)) |ei| .{ .ei = ei, .table = try loadMicrobatchEngram(m, p, ei), .nc = m.hash.?.cols() } else null;
        const dspark_slot: ?usize = if (m.drafting(p.st)) blk: {
            for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| if (tl == li) break :blk t;
            break :blk null;
        } else null;
        var tgt_a = none;
        defer w_mod.freeHandle(&tgt_a);
        var tgt_b = none;
        defer w_mod.freeHandle(&tgt_b);

        const sp_eng_a = if (eng != null) moe_mod.engramShardFits(ectx, mb_a.len) else null;
        const sp_eng_b = if (eng != null) moe_mod.engramShardFits(ectx, mb_b.len) else null;
        const fuse_a = defer_expand and pend_a != null and eng == null and dspark_slot == null;
        const fuse_b = defer_expand and pend_b != null and eng == null and dspark_slot == null;

        // Materialize A before Engram or DSpark needs `mb_a.x`.
        if (!fuse_a) try landPend(m, &mb_a, &pend_a, active);

        // Overlap sharded Engram allGather(A) behind landPend(B) + B's e.wkv/pack, and allGather(B) behind A's attention.
        var eng_a: ?EngramFlight = if (sp_eng_a) |sp| try startMicroEngram(m, &mb_a, eng.?, ectx, sp) else null;
        defer if (eng_a) |*f| f.deinit();

        if (eng_a != null or sp_eng_b != null) try landPend(m, &mb_b, &pend_b, active);
        var eng_b: ?EngramFlight = if (sp_eng_b) |sp| try startMicroEngram(m, &mb_b, eng.?, ectx, sp) else null;
        defer if (eng_b) |*f| f.deinit();
        if (eng_a) |*f| try f.land(ectx, &mb_a.x);

        var fa = if (fuse_a)
            try microAttnWithPend(m, p, &mb_a, li, &pend_a, active, actx)
        else
            try microAttn(m, p, &mb_a, li, if (eng_a == null) eng else null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
        defer fa.deinit();

        if (!fuse_b) {
            if (eng_a == null and eng_b == null) try landPend(m, &mb_b, &pend_b, active);
            if (eng_b) |*f| try f.land(ectx, &mb_b.x);
        }
        var fb = if (fuse_b)
            try microAttnWithPend(m, p, &mb_b, li, &pend_b, active, actx)
        else
            try microAttn(m, p, &mb_b, li, if (eng_b == null) eng else null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
        defer fb.deinit();

        if (dspark_slot) |t| {
            var jsc = m.scope();
            defer jsc.deinit();
            replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
        }

        // MoE(A) overlaps Attention(B)'s collective; MoE(B) overlaps MoE(A)'s.
        // With `defer_expand`, both carry into `li + 1` so `microAttnWithPend` fuses `hcExpand + hcPre`.
        pend_a = try microFfn(m, &mb_a, li, &fa, active, mctx);
        pend_b = try microFfn(m, &mb_b, li, &fb, active, mctx);

        // On lazy MLX or sync-layers diagnostics, materialize both microbatches per layer so the lazy graph stays bounded.
        if (!defer_expand) {
            try landPend(m, &mb_a, &pend_a, active);
            try landPend(m, &mb_b, &pend_b, active);
            var ev: std.ArrayList(A) = .empty;
            defer ev.deinit(gpa);
            try ev.appendSlice(gpa, &.{ mb_a.x, mb_a.cpre, mb_b.x, mb_b.cpre });
            if (dspark_slot) |t| try ev.append(gpa, p.targets[t]);
            try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
            try evalAll(ev.items);
        }
    }

    // Land the final layer's MoE collectives and rejoin A + B into `p.x` and `p.cpre`.
    try landPend(m, &mb_a, &pend_a, active);
    try landPend(m, &mb_b, &pend_b, active);
    {
        var join_sc = m.scope();
        defer join_sc.deinit();
        const x_j = try join_sc.concat(&.{ mb_a.x, mb_b.x }, 0);
        const c_j = try join_sc.concat(&.{ mb_a.cpre, mb_b.cpre }, 0);
        const nx = join_sc.out(x_j);
        const npre = join_sc.out(c_j);
        _ = mlx.mlx_array_free(p.x);
        _ = mlx.mlx_array_free(p.cpre);
        p.x = nx;
        p.cpre = npre;
    }
    if (!on_engine or m.sync_layers) try evalAll(&.{ p.x, p.cpre });
}

fn landPend(m: *const Model, mb: *Micro, pend: *?Flight, active: ?@import("../ablation.zig").Active) !void {
    const f = if (pend.*) |*f| f else return;
    defer {
        f.deinit();
        pend.* = null;
    }
    try mb.expand(m, f, active);
}

/// Runs backbone layers `[from, to)` for single-request `p`, inserting the Cooler-native loop core
/// (`entryApply`, `swapPassRings`, core/coda LoRAs, and `loopCdHidden`) when `m.loop != null`.
pub fn runLayers(m: *Model, p: *Pass, from: usize, to: usize) !void {
    const lp_active = if (m.loop) |lp| (if (lp.depth > 1 or lp.meta.control) lp else null) else null;
    const lp = lp_active orelse {
        var start = from;
        if (from == 0) {
            if (m.ced_split) |split| if (split <= to) {
                if (canRunEncoderMicrobatch(m, p, split)) |half| {
                    try runEncoderMicrobatch(m, p, split, half);
                    start = split;
                }
            };
        }
        for (start..to) |li| try passLayer(m, p, li);
        try drainSpecRingTo(m, p, 1);
        return;
    };
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    std.debug.assert(from <= cs and to == m.cfg.layers);
    defer {
        restoreLoopStock(m, lp);
        p.loop_q = 0;
        m.loop_pass = 0;
    }

    restoreLoopStock(m, lp);
    p.loop_q = 0;
    m.loop_pass = 0;
    for (from..cs) |li| try passLayer(m, p, li);

    var anchor_x = none;
    var anchor_pre = none;
    var cd_ref = none;
    var prev_pass_x = none;
    defer {
        w_mod.freeHandle(&anchor_x);
        w_mod.freeHandle(&anchor_pre);
        w_mod.freeHandle(&cd_ref);
        w_mod.freeHandle(&prev_pass_x);
    }
    var sel: ?Selection = null;
    defer if (sel) |*sl| sl.deinit(m.gpa);
    // When `0 < ring_window <= cfg.window`, `compressedPicks` returns empty on `q >= 1` without
    // reading/mutating `sh.topk`/`sh.cand`, so skip `sel` take/put and keep `q = 0`'s post-core selection intact.
    const skip_pass_sel = lp.ring_window > 0 and lp.ring_window <= m.cfg.window;
    const save_coda_sel = lp.needsCodaSelection(&m.cfg) and ce < to;
    var coda_sel: ?Selection = null;
    defer if (coda_sel) |*sl| sl.deinit(m.gpa);

    const use_fixed = m.activePassFixed() != null and p.ids.len <= NARROW_ROWS;
    const pf_opt: ?*store_mod.PassFixed = if (use_fixed) m.pass_fixed else null;
    const s_state = stateStream(m);
    const cd_at = lp.cdPass();
    const early_exit_eligible = lp.earlyExitActive() and !tp.on() and p.ids.len >= 1 and p.ids.len <= loop_mod.early_exit_max_rows;
    var early_exited = false;
    for (0..lp.depth) |q| {
        var pin_anchor: ?AnchorPin = null;
        if (q == 0 and lp.depth > 1) {
            // Drain older prelude entries down to at most 1 (layer `cs - 1`), leaving `sh.topk`/`sh.cand` exact
            // without a hard queue-empty drain before resident core layer `cs`.
            try drainSpecRingTo(m, p, 1);
            if (!p.spec_ring.isEmpty() and !moe_mod.residentLayer(m.moeCtx(), cs)) {
                _ = try settleLast(m, p);
            }
            if (pf_opt) |pf| {
                anchor_x = try store_mod.pinFixedSlot(&pf.x[p.x_turn], &pf.anchor_x, p.x, pf.x_cap, s_state);
                anchor_pre = try store_mod.pinFixedSlot(&pf.cpre[p.cpre_turn], &pf.anchor_pre, p.cpre, pf.cpre_cap, s_state);
            } else {
                anchor_x = w_mod.handle(p.x);
                anchor_pre = w_mod.handle(p.cpre);
            }
            if (!skip_pass_sel) sel = try Selection.takeFor(m, &p.sh, .anchor);
            if (!p.spec_ring.isEmpty()) pin_anchor = .{ .x = &anchor_x, .pf = pf_opt, .s_state = s_state };
        } else if (q > 0) {
            const e = lp.entries[lp.meta.entryOf(q) - 1];
            try w_mod.applyEntryStream(pf_opt, &p.x_turn, &p.x, anchor_x, e, m.s, s_state);
            // `anchor_pre` is immutable across core passes (`pf.anchor_pre` on `use_fixed`); re-aliasing avoids
            // copying `cpre` on every pass while leaving both `pf.cpre[0..1]` sole for layer `cs`.
            w_mod.freeHandle(&p.cpre);
            p.cpre = w_mod.handle(anchor_pre);
            if (sel) |*sl| try sl.put(m, &p.sh);
        }
        p.loop_q = q;
        m.loop_pass = q;
        bindCorePass(m, lp, q);
        if (q > 0) {
            swapPassRings(p.st, lp, q);
            p.sh.loop_window = lp.ring_window;
            p.sh.clearTopkWindowed();
        }
        defer if (q > 0) {
            swapPassRings(p.st, lp, q);
            p.sh.loop_window = 0;
            p.sh.clearTopkWindowed();
        };
        for (cs..ce) |li| try passLayerWithAnchor(m, p, li, if (li == cs) pin_anchor else null);
        // Settle core's last layer before `entryApply` / `cd_ref` capture / `loopCdHidden`; skip on the final pass
        // transitioning directly into coda with no LoopCD so coda layer `ce` overlaps route speculation cleanly.
        if (q + 1 < lp.depth or cd_at != null or cd_ref.ctx != null or ce >= to) {
            _ = try settleLast(m, p);
        } else {
            try drainSpecRingTo(m, p, 1);
        }
        if (q == 0 and save_coda_sel) coda_sel = try Selection.takeFor(m, &p.sh, .coda);
        if (early_exit_eligible and q >= 1 and q + 1 < lp.depth and prev_pass_x.ctx != null) {
            if (try convergedRows(p.x, prev_pass_x, lp.early_exit_cos, m.s)) {
                try syncSkippedPassRings(p.st, lp, q, p.p0, p.ids.len, s_state);
                if (cd_at != null and lp.cd_ref == .prev) {
                    w_mod.freeHandle(&cd_ref);
                    if (use_fixed) {
                        cd_ref = try store_mod.storeFixed(&m.pass_fixed.?.cd_ref, prev_pass_x, m.pass_fixed.?.x_cap, s_state);
                        w_mod.freeHandle(&prev_pass_x);
                    } else {
                        cd_ref = prev_pass_x;
                        prev_pass_x = none;
                    }
                }
                early_exited = true;
                break;
            }
        }
        if (cd_at) |at| if (at == q) {
            w_mod.freeHandle(&cd_ref);
            cd_ref = if (pf_opt) |pf|
                try store_mod.pinFixedSlot(&pf.x[p.x_turn], &pf.cd_ref, p.x, pf.x_cap, s_state)
            else
                w_mod.handle(p.x);
        };
        if (early_exit_eligible) {
            w_mod.freeHandle(&prev_pass_x);
            if (q + 2 < lp.depth) {
                prev_pass_x = if (use_fixed)
                    try storeEarlyExitPrev(lp, p.x, m.pass_fixed.?.x_cap, s_state)
                else
                    w_mod.handle(p.x);
            }
        }
    }
    if (early_exit_eligible) recordEarlyExitStep(lp, early_exited);

    if (coda_sel) |*sl| {
        try sl.put(m, &p.sh);
        sl.deinit(m.gpa);
        coda_sel = null;
    }

    if (cd_ref.ctx != null) {
        try w_mod.applyLoopCdStream(pf_opt, &p.x_turn, &p.x, cd_ref, lp.cd_omega, 0xFFFF_FFFF, m.s, s_state);
    }

    // Release loop anchor/CD/selection/early-exit pins before coda so all fixed loop slots return to sole immediately.
    w_mod.freeHandle(&anchor_x);
    w_mod.freeHandle(&anchor_pre);
    w_mod.freeHandle(&cd_ref);
    w_mod.freeHandle(&prev_pass_x);
    if (sel) |*sl| {
        sl.deinit(m.gpa);
        sel = null;
    }

    p.loop_q = 0;
    m.loop_pass = 0;
    bindCodaPass(m, lp);
    for (ce..to) |li| try passLayer(m, p, li);
    // Drain older coda entries while coda weights are still bound, leaving at most the final layer for head overlap.
    try drainSpecRingTo(m, p, 1);
}

const AnchorPin = struct {
    x: *A,
    pf: ?*store_mod.PassFixed,
    s_state: S,

    fn release(self: AnchorPin) void {
        w_mod.freeHandle(self.x);
    }

    fn repin(self: AnchorPin, live_x: A, x_turn: u1) !void {
        if (self.pf) |pf| {
            self.x.* = try store_mod.pinFixedSlot(&pf.x[x_turn], &pf.anchor_x, live_x, pf.x_cap, self.s_state);
        } else {
            self.x.* = w_mod.handle(live_x);
        }
    }
};

pub fn activeLoopCoreEnd(m: *const Model) usize {
    return if (m.loop) |lp| (if (lp.depth > 1 or lp.meta.control) lp.meta.core_end else 0) else 0;
}

pub fn canNextSpecSolo(m: *const Model, p: *const Pass, li: usize) bool {
    const nxt = li + 1;
    if (nxt >= m.cfg.layers) return false;
    if (m.loop) |lp| {
        if (lp.depth > 1 or lp.meta.control) {
            if (nxt == lp.meta.core_start or nxt == lp.meta.core_end) return false;
        }
    }
    if (writesSelection(m, nxt)) return false;
    if (moe_mod.residentLayer(m.moeCtx(), nxt)) return false;
    return specEligible(m, p, nxt);
}

/// Layer `li` over the pass's rows, evaluated, with the new state arrays. At decode widths the layer's routed chain is
/// queued from the stream's cache map and settled asynchronously up to `SpecGate.targetDepth()` layers later, so the
/// host never drains the GPU between layers; a miss rolls back all newer layers in reverse LIFO order and replays exact.
pub fn passLayer(m: *Model, p: *Pass, li: usize) !void {
    return passLayerWithAnchor(m, p, li, null);
}

fn passLayerWithAnchor(m: *Model, p: *Pass, li: usize, anchor_pin: ?AnchorPin) !void {
    const mctx = m.moeCtx();
    const eligible = specEligible(m, p, li);
    const is_resident = moe_mod.residentLayer(mctx, li);
    var on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);

    if (writesSelection(m, li) and p.spec_ring.len > 1) {
        try drainSpecRingTo(m, p, 1);
        on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);
    }

    // Resident layer following unresolved streamed layer(s): queue resident `li` speculatively behind `li - 1`
    // without draining the GPU queue, then settle `li - 1` (rebuilding `li` and re-pinning `anchor_x` on miss).
    if (!on and is_resident and !p.spec_ring.isEmpty()) {
        if (p.spec_ring.len > 1) try drainSpecRingTo(m, p, 1);
        p.spec_gate.noteResident();
        if (p.spec_ring.isEmpty()) {
            p.sh.spec_on = false;
            p.sh.spec_ride_cb = false;
            p.sh.visit = visitOf(m, p.loop_q, li);
            if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
            _ = try buildLayer(m, p, li);
            return;
        }
        try ensureFrontSubmitted(m, &p.spec_ring);
        const use_fixed_undo = p.spec_ring.acquireFixedUndo();
        var undo_slot_held = use_fixed_undo;
        defer if (undo_slot_held) p.spec_ring.releaseFixedUndo(true);
        var undo = try w_mod.Undo.takeAt(&m.cfg, p.st, li, p.ids.len, m.s, use_fixed_undo);
        defer undo.deinit();
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        p.sh.visit = visitOf(m, p.loop_q, li);
        if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
        _ = try buildLayer(m, p, li);

        var prior = p.spec_ring.popFront().?;
        var prior_alive = true;
        defer if (prior_alive) prior.deinit();
        const trailing = bindTrailingCoda(m, prior.u.li);
        defer trailing.end();
        var exact = try moe_mod.settleRecordAt(m.moeCtx(), &prior.u, p.sh.visit) orelse {
            p.spec_gate.noteHit();
            return;
        };
        errdefer if (exact.ctx != null) {
            _ = mlx.mlx_array_free(exact);
        };
        try undo.restore();
        undo.deinit();
        if (undo_slot_held) {
            p.spec_ring.releaseFixedUndo(true);
            undo_slot_held = false;
        }
        p.sh.clearUnpackedAll();
        if (anchor_pin) |ap| ap.release();
        _ = mlx.mlx_array_free(p.x);
        _ = mlx.mlx_array_free(p.cpre);
        if (m.activePassFixed() != null and p.ids.len <= NARROW_ROWS) {
            p.x = none;
            p.cpre = none;
            const ex_take = exact;
            exact = none;
            try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, ex_take, w_mod.handle(prior.u.pre), stateStream(m));
        } else {
            p.x = exact;
            exact = none;
            p.cpre = w_mod.handle(prior.u.pre);
        }
        if (anchor_pin) |ap| try ap.repin(p.x, p.x_turn);
        prior.deinit();
        prior_alive = false;
        p.spec_gate.noteMiss(m.route_spec_rebuilds);
        try w_mod.submit(p.x);
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        _ = try buildLayer(m, p, li);
        return;
    }

    if (!on) {
        if (!p.spec_ring.isEmpty()) _ = try settleLast(m, p);
        if (eligible) {
            p.spec_gate.noteSkipped();
        } else if (is_resident) {
            p.spec_gate.noteResident();
        }
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        p.sh.visit = visitOf(m, p.loop_q, li);
        if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
        _ = try buildLayer(m, p, li);
        return;
    }

    const max_depth = maxSpecDepth(m);
    var depth = @min(p.spec_gate.targetDepth(), max_depth);
    while (p.spec_ring.len >= SpecRing.cap or (depth > 1 and p.spec_ring.len >= depth)) {
        _ = try settleOldest(m, p, true);
        on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);
        if (!on) {
            if (!p.spec_ring.isEmpty()) _ = try settleLast(m, p);
            p.spec_gate.noteSkipped();
            p.sh.spec_on = false;
            p.sh.spec_ride_cb = false;
            p.sh.visit = visitOf(m, p.loop_q, li);
            if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
            _ = try buildLayer(m, p, li);
            return;
        }
        depth = @min(p.spec_gate.targetDepth(), max_depth);
    }

    const cb_stride = p.spec_gate.cbStride(max_depth);
    const ride_cb = moe_mod.shouldRideSpecCB(mlx.engine.isStream(m.s), cb_stride, p.spec_ring.cb_batch_pos, canNextSpecSolo(m, p, li));

    var undo: ?w_mod.Undo = null;
    var use_fixed_undo = false;
    var undo_slot_held = false;
    defer if (undo) |*un| un.deinit();
    defer if (undo_slot_held) p.spec_ring.releaseFixedUndo(true);
    if (!p.spec_ring.isEmpty()) {
        use_fixed_undo = p.spec_ring.acquireFixedUndo();
        undo_slot_held = use_fixed_undo;
        undo = try w_mod.Undo.takeAt(&m.cfg, p.st, li, p.ids.len, m.s, use_fixed_undo);
    }

    p.sh.spec_on = true;
    p.sh.spec_ride_cb = ride_cb;
    p.sh.visit = visitOf(m, p.loop_q, li);
    if (comptime builtin.is_test) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
    const built = try buildLayer(m, p, li);
    p.sh.spec_ride_cb = false;

    if (built.unres) |u| {
        p.spec_ring.push(.{
            .u = u,
            .undo = undo,
            .uses_fixed_undo = use_fixed_undo,
            .visit = p.sh.visit,
            .idx_submitted = built.committed,
        });
        undo = null;
        undo_slot_held = false;
        if (built.committed) {
            p.spec_ring.markAllSubmitted();
        } else {
            p.spec_ring.cb_batch_pos += 1;
        }
    }

    while (p.spec_ring.len > depth) {
        _ = try settleOldest(m, p, true);
    }
}

// Retain the actual picks until the head completes without changing dispatch through a tap.
pub const RoutePicks = [cfg_mod.max_layers]A;
pub var route_picks_for_test: ?*RoutePicks = null;

pub var layer_inputs_for_test: ?*[cfg_mod.max_layers]usize = null;

/// What a request's own rows take before layer `li`'s block: its Engram write and the DSpark targets its state keeps.
pub fn layerInput(m: *Model, p: *Pass, li: usize, sc: *Scope, ev: *std.ArrayList(A), wait: bool) !void {
    if (@import("builtin").is_test) {
        if (layer_inputs_for_test) |counts| counts[li] += 1;
    }
    const gpa = m.gpa;
    const L = p.ids.len;
    if (m.cfg.engram.layerAt(li)) |ei| {
        const hs = &m.hash.?;
        const nc = hs.cols();
        const e = &m.engrams[ei];
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        defer {
            const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
            m.engram_wait_ns += dt;
            timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(li));
        }
        if (p.engram_rows[ei].ctx == null) {
            const rt = w_mod.readStart();
            defer w_mod.readDone(.engram, rt);
            const raw_eng = if (plan_api.session.mode == .dry)
                try e.table.dequantDryAs(gpa, engramRows(p, L, nc), m.act, m.s)
            else if (p.engram_pf) |pf|
                try takeEngram(m, p, pf, ei, engramRows(p, L, nc))
            else blk: {
                const mine = try gpa.alloc(u32, L * nc);
                defer gpa.free(mine);
                for (0..L) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
                if (try e.table.tryReadCached(gpa, mine)) |raw| {
                    defer raw.deinit(gpa);
                    break :blk try e.table.dequantAs(raw, mine.len, m.act, m.s);
                }
                // Hand off the open GPU pass before reading Engram table rows from SSD so GPU work overlaps disk I/O.
                if (mlx.engine.isStream(m.s)) try mlx.engine.submit();
                break :blk try e.table.gatherAs(gpa, mine, m.act, m.s); // [L * cols, head_dim]
            };
            if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and pf.engram_rows[ei] != null) {
                defer _ = mlx.mlx_array_free(raw_eng);
                p.engram_rows[ei] = try store_mod.storeFixed(&pf.engram_rows[ei], raw_eng, pf.engram_cap, m.s);
            } else {
                p.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
            } else {
                p.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
            }
        }
        const table_rows = p.engram_rows[ei];
        var ectx = m.moeCtx();
        ectx.ablation = p.st.ablation;
        if (p.engram_local_tokens != 0) {
            if (ectx.engram_shard) |*sp| sp.rows_local = true else return error.TpLost;
        }
        const nx = try moe_mod.engramWrite(sc, ectx, e, p.x, table_rows, p.img);
        if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and p.targets_fixed) {
            const nxt = p.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], nx, pf.x_cap, sc.s);
            w_mod.freeHandle(&p.x);
            p.x = fx;
            p.x_turn = nxt;
        } else {
            _ = mlx.mlx_array_free(p.x);
            p.x = sc.out(nx);
        } else {
            _ = mlx.mlx_array_free(p.x);
            p.x = sc.out(nx);
        }
        if (prof(m, L)) |pf| try pf.mark(.engram, &.{p.x});
    }
    if (m.tap != null and m.cfg.isDsparkTarget(li)) {
        const mean = try sc.mean(p.x, 1, false);
        try tapInput(m, li, .dspark_in, try sc.astype(mean, m.act));
    }
    if (m.cfg.engram.layerAt(li)) |ei| if (ei + 1 == m.engrams.len and plan_api.session.mode != .dry) aheadEngram(m, p) catch {};
    const c = &m.cfg;
    if (m.drafting(p.st)) for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| if (tl == li) {
        if (p.targets[t].ctx != null) {
            _ = mlx.mlx_array_free(p.targets[t]);
            p.targets[t] = none;
        }
        const tgt = try sc.astype(try sc.mean(try sc.astype(p.x, .float32), 1, false), m.act);
        if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and p.targets_fixed and pf.targets[t] != null) {
            p.targets[t] = try store_mod.storeFixed(&pf.targets[t], tgt, pf.target_cap, sc.s);
        } else {
            p.targets[t] = sc.out(tgt);
            try if (wait) mlx.check(mlx.mlx_array_eval(p.targets[t])) else ev.append(gpa, p.targets[t]);
        } else {
            p.targets[t] = sc.out(tgt);
            try if (wait) mlx.check(mlx.mlx_array_eval(p.targets[t])) else ev.append(gpa, p.targets[t]);
        }
    };
}

const BuildOut = struct {
    unres: ?Unresolved = null,
    committed: bool = true,
};

/// Physical indices repeat in the loop. Keep the Engram kickoff and first short burst,
/// then let Cooler split longer runs at its own dispatch and freed-byte limits.
pub fn residentRidesCB(layers: usize, li: usize, rows: usize) bool {
    if (li == 0 or li == 3 or li + 1 >= layers) return false;
    return if (rows <= NARROW_ROWS) (li & 15) != 15 else (li & 3) != 3;
}

const RouteStats = struct {
    counts: []u32,
    visits: u64 = 0,
    total_rows: u64 = 0,
    total_slots: u64 = 0,
    unique_experts: u64 = 0,
    hits: [4]u64 = @splat(0),

    fn add(self: *RouteStats, rows: usize, ids: []const u32) void {
        const counts = self.counts;
        @memset(counts, 0);
        for (ids) |id| {
            if (id >= counts.len) return;
            counts[id] += 1;
        }
        self.visits += 1;
        self.total_rows += rows;
        self.total_slots += ids.len;
        for (counts) |n| {
            if (n == 0) continue;
            self.unique_experts += 1;
            self.hits[@min(n, 4) - 1] += 1;
        }
    }

    fn record(self: *RouteStats, rows: usize, idx: A) !void {
        // The fallback router returns i32. A GPU cast here would be absent from the dry plan.
        try mlx.check(mlx.mlx_array_eval(idx));
        const ids: []const u32 = if (mlx.mlx_array_dtype(idx) == .int32)
            @ptrCast(try mlx.hostResult(i32, idx, null))
        else
            try mlx.hostResult(u32, idx, null);
        self.add(rows, ids);
        if (self.visits == 640) {
            self.report();
            self.* = .{ .counts = self.counts };
        }
    }

    fn report(self: *const RouteStats) void {
        log.info("[dsv41-route-stats] visits={d} total_rows={d} total_slots={d} unique_experts={d} hits_eq_1={d} hits_eq_2={d} hits_eq_3={d} hits_ge_4={d}\n", .{
            self.visits, self.total_rows, self.total_slots, self.unique_experts, self.hits[0], self.hits[1], self.hits[2], self.hits[3],
        });
    }
};

fn buildLayer(m: *Model, p: *Pass, li: usize) !BuildOut {
    const gpa = m.gpa;
    if (p.tail) |t| if (li == m.ced_split.?) {
        try cedReplay(m, p, li, t);
        p.tail = null;
    };
    const L = p.ids.len;
    if (prof(m, L)) |pf| {
        pf.restart();
        pf.decoder = if (m.ced_split) |split| li >= split else false;
    }
    // At decode widths a layer is submitted, not waited on: the next layer's router picks are the one host read.
    const mctx = m.moeCtx();
    const piped = moe_mod.pipeOn(mctx, L);
    const wait = (m.sync_layers or L > exl3.kernels.DECODE_ROWS_MAX) and !piped;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    var new_unres: ?Unresolved = null;
    errdefer if (new_unres) |*u| u.deinit();
    {
        var sc = m.scope();
        defer sc.deinit();
        try layerInput(m, p, li, &sc, &ev, wait);
        p.sh.img = p.img;
        if (w_mod.width_probe) |t| try t.put("x_in_{d}", .{li}, p.x);
        const in_ex: ?HcPrev = if (p.pend_ex) |ex| .{ .y = ex.y, .prev = .{ .sp = .{ .pre = p.cpre, .post = ex.post, .comb = ex.comb } } } else null;
        const can_defer = tp.on() and m.loop == null and li + 1 < m.cfg.layers and !p.sh.spec_on and L >= 2 and L <= NARROW_ROWS and m.activePassFixed() == null and
            mlx.engine.isStream(m.s) and !piped and !wait and m.trace == null and m.tap == null and w_mod.width_probe == null and
            prof(m, L) == null and p.img.ctx == null and m.cfg.engram.layerAt(li + 1) == null and
            !(m.drafting(p.st) and m.cfg.isDsparkTarget(li + 1)) and !(m.ced_split != null and p.tail != null and li + 1 == m.ced_split.?) and
            m.fused and dim(m.layers[li + 1].hc_attn.fn_w, 0) == (2 + m.cfg.hc_mult) * m.cfg.hc_mult and dim(p.x, 2) % 32 == 0 and
            kernels.hcStageFastFits(p.x, .{ .fn_w = m.layers[li + 1].hc_attn.fn_w, .scale = m.layers[li + 1].hc_attn.scale, .base = m.layers[li + 1].hc_attn.base });
        const dst_x: ?A = if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS) pf.x[p.x_turn ^ 1] else null else null;
        const out = try blockWith(&sc, m, p.st, li, p.x, in_ex, p.cpre, p.p0, &p.sh, p.span, null, &.{}, can_defer, dst_x);
        if (p.pend_ex) |ex| {
            ex.deinit();
            p.pend_ex = null;
        }
        new_unres = p.sh.spec;
        p.sh.spec = null;
        if (m.activePassFixed() != null and L <= NARROW_ROWS) {
            try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, out.x, out.pre, sc.s);
            if (new_unres) |*u| try w_mod.adoptFixedUnresolved(m.pass_fixed, &p.unres_turn, u, sc.s);
        } else {
            _ = mlx.mlx_array_free(p.x);
            _ = mlx.mlx_array_free(p.cpre);
            p.x = out.x;
            p.cpre = out.pre;
            p.pend_ex = out.pend_ex;
        }
    }
    if (new_unres) |u| try ev.append(gpa, u.idx);
    try ev.append(gpa, p.x);
    try ev.append(gpa, p.cpre);
    if (p.pend_ex) |ex| {
        try ev.append(gpa, ex.y);
        try ev.append(gpa, ex.post);
        try ev.append(gpa, ex.comb);
    }
    try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try w_mod.appendVerifyArrays(gpa, &ev, p.st, li);
    if (m.trace) |t| try t.put("stream_{d}", .{li}, p.x);
    if (prof(m, L)) |pf| {
        try pf.mark(.expand, ev.items);
        return .{ .unres = new_unres, .committed = true };
    }
    if (piped) {
        try moe_mod.pipeSubmit(m.pipeCtx(), ev.items, p.x);
        return .{ .unres = new_unres, .committed = true };
    }
    if (wait) {
        try evalAll(ev.items);
        return .{ .unres = new_unres, .committed = true };
    }
    // Streamed runs retain their core boundaries. TP already submits at both reductions.
    const on_engine = mlx.engine.isStream(m.s);
    const streamed = moe_mod.streamsExperts(&m.experts) and !tp.on();
    const core_end = activeLoopCoreEnd(m);
    if (li > 0 and (tp.on() or if (streamed) moe_mod.residentRidesCB(m.cfg.layers, core_end, li) else residentRidesCB(m.cfg.layers, li, L)) and on_engine and moe_mod.residentLayer(mctx, li) and new_unres == null) {
        return .{ .unres = null, .committed = false };
    }
    // On Cooler, skip the redundant trailing `asyncEval` when either:
    // - `queueOpaque` already submitted `idx + pred` (`early_submitted`), so MoE(li) coalesces directly into
    //   Undo(li+1) + Attn(li+1) + Router(li+1), OR
    // - this speculative layer rides an open multi-layer CB (`spec_ride_cb`).
    if (on_engine) if (new_unres) |u| {
        if (u.early_submitted or p.sh.spec_ride_cb) {
            try w_mod.settleEngineArrays(ev.items);
            return .{ .unres = new_unres, .committed = u.early_submitted };
        }
    };
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try w_mod.asyncEval(vec);
    return .{ .unres = new_unres, .committed = true };
}

/// The pass's logits (f32; `[1, vocab]` for the last position or `[L, vocab]` for every one; the caller frees);
/// the state now covers the chunk.
pub fn finishPass(m: *Model, p: *Pass, want: Want) !A {
    return finishPassHead(m, p, want, try preparePassHead(m, p, want));
}

fn preparePassHead(m: *Model, p: *Pass, want: Want) !A {
    const L = p.ids.len;
    if (p.spec_ring.len > 1) try drainSpecRingTo(m, p, 1);
    // The head is queued before the host checks the last layer, so the GPU goes from that layer to the logits; a miss
    // there builds the head again from the exact stream.
    const queued = !p.spec_ring.isEmpty() and prof(m, L) == null;
    if (queued) try ensureFrontSubmitted(m, &p.spec_ring);
    var res = none;
    res = if (queued) try queuedHead(m, p, want) else none;
    errdefer if (res.ctx != null) {
        _ = mlx.mlx_array_free(res);
    };
    if (try settleLast(m, p) and queued) {
        _ = mlx.mlx_array_free(res);
        res = none;
    }
    if (plan_api.session.mode != .dry and moe_mod.streamsExperts(&m.experts)) {
        m.spec_history.record(&p.spec_gate);
    }
    try advancePass(m, p);
    return res;
}

pub fn advancePass(m: *Model, p: *Pass) !void {
    const c = &m.cfg;
    const L = p.ids.len;
    reportChunk(m, if (p.report_rows != 0) p.report_rows else L);
    p.st.n = p.p0 + L;
    if (m.drafting(p.st)) {
        var msc = m.scope();
        defer msc.deinit();
        const main_rows = try msc.concat(p.targets[0..c.dspark.n_targets], -1); // [L, targets * dim]
        if (p.st.verify) |*v| {
            // Read only by `finishVerify`'s lazy commit, from targets the layers already evaluated.
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = none;
            if (m.onEngine()) {
                try store_mod.writeFixed(&p.st.verify_mh, main_rows, &.{ ci(cfg_mod.ring_slack), ci(c.dspark.n_targets * c.dim) }, msc.s);
                v.mh = try store_mod.headRows(p.st.verify_mh.?, L, msc.s);
            } else {
                v.mh = msc.out(main_rows);
            }
        } else try commitMain(&msc, m, p.st, main_rows, p.p0, if (L > exl3.kernels.DECODE_ROWS_MAX) .wait else .lazy);
    }
}

fn finishPassHead(m: *Model, p: *Pass, want: Want, queued: A) !A {
    const c = &m.cfg;
    const L = p.ids.len;
    var res = queued;
    errdefer if (res.ctx != null) {
        _ = mlx.mlx_array_free(res);
    };
    if (m.tap) |t| {
        var tsc = m.scope();
        defer tsc.deinit();
        try t.input(t.ctx, c.layers, .head_in, try tsc.rms(try w_mod.hcCollapse(&tsc, p.x, p.cpre), m.norm, c.eps));
    }
    if (res.ctx == null) res = try headLogits(m, p, want);
    if (w_mod.width_probe) |t| try t.put("logits", .{}, res);
    if (prof(m, L)) |pf| {
        pf.restart();
        try pf.mark(.head, &.{res});
        pf.report(L, p.p0);
    }
    // The caller's own evaluation of a value built on the logits waits for the head, so the host does not wake between them.
    if (m.defer_head and m.tap == null and prof(m, L) == null) {
        try w_mod.submit(res);
        m.heads_deferred += 1;
        w_mod.reportReads(L);
        return res;
    }
    try waitHead(m, res, L);
    return res;
}

pub fn waitHead(m: *Model, logits: A, rows: usize) !void {
    const t0 = w_mod.readStart();
    defer w_mod.readDone(.head, t0);
    try mlx.check(mlx.mlx_array_eval(logits));
    try moe_mod.pipeDrain(m.pipeCtx());
    w_mod.reportReads(rows);
}

pub var dry_greedy_heads_for_test: usize = 0;
/// Set by `dsv41_plan.recordSweepAt`: `headLogits` runs after all 40 layers on `want == .last` (1 row),
/// independent of chunk start `p0`. `wideNeed`'s `p0_hi` probe covers both greedy and non-greedy branches.
pub threadlocal var dry_skip_greedy_choose: bool = false;

fn headLogits(m: *Model, p: *const Pass, want: Want) !A {
    const L = p.ids.len;
    var sc = m.scope();
    defer sc.deinit();
    const xs = if (want == .last) try sc.slice(p.x, 0, L - 1, L) else p.x;
    const ps = if (want == .last) try sc.slice(p.cpre, 0, L - 1, L) else p.cpre;
    const local = try projectHead(&sc, m, xs, ps);
    const rows: usize = if (want == .last) 1 else L;
    const greedy = m.greedy_head and !m.want_logprobs;
    if (m.vocabSharded() and (want == .last or L == 1 or (m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows)))) and
        (if (m.adaptive_tp) (!(dry_skip_greedy_choose and plan_api.session.mode == .dry) and plan_api.choose(@src(), bool, greedy)) else greedy and plan_api.session.mode != .dry))
    {
        if (@import("builtin").is_test and plan_api.session.mode == .dry) dry_greedy_heads_for_test += 1;
        const mask_opt: ?A = if (m.use_suppress) m.suppress_slice else null;
        const packed_local = try kernels.localMaxIdxMasked(&sc, local, m.vocab_lo, mask_opt);
        const gathered = try tp.allGather(&sc, packed_local);
        const pick = sc.out(try kernels.globalPickU32Rows(&sc, gathered, rows));
        if (m.pick_fixed[0] != null and m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows))) {
            defer _ = mlx.mlx_array_free(pick);
            const blocks: *[2]?A = if (m.bound) |r| &r.pick_fixed else &m.pick_fixed;
            const turn_ptr: *u1 = if (m.bound) |r| &r.pick_turn else &m.pick_turn;
            const turn = try store_mod.pickSolePair(blocks, turn_ptr, sc.s);
            const out_blk = &blocks[turn];
            try store_mod.writeFixed(out_blk, pick, &.{m.logits_rows}, sc.s);
            var view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{0}, 1, &[_]c_int{ci(rows)}, 1, &[_]c_int{1}, 1, sc.s));
            return view;
        }
        return pick;
    }
    const raw = sc.out(if (m.vocabSharded()) try mla.allGatherVocab(&sc, local, m.head_plan.?) else local);
    if (m.logits_fixed[0] != null and m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows))) {
        defer _ = mlx.mlx_array_free(raw);
        const blocks: *[2]?A = if (m.bound) |r| &r.logits_fixed else &m.logits_fixed;
        const turn_ptr: *u1 = if (m.bound) |r| &r.logits_turn else &m.logits_turn;
        const turn = try store_mod.pickSolePair(blocks, turn_ptr, sc.s);
        const out_blk = &blocks[turn];
        try store_mod.writeFixed(out_blk, raw, &.{ m.logits_rows, @intCast(m.cfg.vocab) }, sc.s);
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(rows), @intCast(m.cfg.vocab) }, 2, &[_]c_int{ 1, 1 }, 2, sc.s));
        return view;
    }
    return raw;
}

pub fn projectHead(sc: *Scope, m: *Model, xs: A, ps: A) !A {
    const hn = try sc.rms(try w_mod.hcCollapse(sc, xs, ps), m.norm, m.cfg.eps);
    return m.head.apply(sc, try sc.astype(hn, .float32));
}

/// `headLogits`, submitted.
fn queuedHead(m: *Model, p: *const Pass, want: Want) !A {
    const res = try headLogits(m, p, want);
    errdefer _ = mlx.mlx_array_free(res);
    try w_mod.submit(res);
    return res;
}

/// Advances the request by `ids` and returns the logits (f32; `[1, vocab]` for the last position or
/// `[L, vocab]` for every one; the caller frees). `span` narrows the attention spans (tests).
pub fn extendSpan(m: *Model, ids: []const u32, want: Want, span: usize) !A {
    return extendVision(m, ids, want, span, null);
}

/// `extendSpan` over a chunk that may hold image spans, whose rows `vision` carries.
pub fn extendVision(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows) !A {
    return extendAhead(m, ids, want, span, vision, &.{});
}

/// `extendVision` of a prefill chunk whose request goes on with the tokens `ahead`: their Engram rows are read while
/// this chunk runs, and the next pass starts with them when it is that chunk. Any other pass reads its own.
pub fn extendAhead(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows, ahead: []const u32) !A {
    errdefer m.dropAhead();
    defer m.dropDraftEngramWarm();
    const st = try ensureState(m);
    transient_peak.begin();
    defer transient_peak.end(if (st.verify != null) .verify else if (ids.len > NARROW_ROWS) .prefill_chunk else .decode, ids.len, null);
    var pass = try beginPassWith(m, st, ids, st.n, span, vision);
    defer pass.deinit(m.gpa);
    try adoptInitialPassFixed(m, &pass);
    pass.ahead = ahead;
    planCed(m, &pass, want);
    try prefetchEngram(m, &pass);
    try runLayers(m, &pass, 0, m.cfg.layers);
    const logits = try finishPass(m, &pass, want);
    return logits;
}

/// A wide chunk's TP overlap line (`SUSHI_TP_OVERLAP_STATS`), and at debug level the Engram wait of each wide chunk
/// and the mean of every 64 decode forwards.
pub fn reportChunk(m: *Model, L: usize) void {
    if (L > NARROW_ROWS) tp.logOverlapStats(L);
    if (m.engrams.len == 0 or !log.isDebug()) return;
    const wide = L > NARROW_ROWS;
    if (!wide) {
        m.engram_forwards += 1;
        if (m.engram_forwards < 64) return;
    }
    const per = @as(f64, @floatFromInt(m.engram_wait_ns)) / 1e6 / @as(f64, @floatFromInt(if (wide) 1 else m.engram_forwards));
    log.debug("[dsv41] engram wait_ms={d:.3} per {s} ({d} rows)\n", .{ per, if (wide) "chunk" else "decode forward, mean of 64", L });
    m.engram_wait_ns = 0;
    m.engram_forwards = 0;
}

/// A chunk's Engram rows start reading now, one grid of one span per table, so each table's reads hide behind the
/// layers before it (a decode token's: layer 0 for layer 1, layers 0-13 for layer 14).
pub fn prefetchEngram(m: *Model, p: *Pass) !void {
    var slice_buf: [2][2]usize = undefined;
    const slices = engramLocalSlices(m, p, p.ids.len, p.span, &slice_buf);
    p.engram_local_tokens = if (slices) |sl| sliceTokens(sl) else 0;
    if (plan_api.session.mode == .dry) return;
    const carried = m.engram_ahead;
    m.engram_ahead = null;
    var adopted = false;
    defer if (carried) |pf| if (!adopted) pf.finish();
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or (!m.decode_engram_ahead and p.ids.len <= NARROW_ROWS)) return;
    const sharded_ex = if (slices != null) null else engram.tpShardExchange(p.ids.len);
    const want_rows = if (slices) |sl| try engram.Prefetch.sliceIds(m.gpa, p.rows, hs.n_layers * hs.cols(), sl) else p.rows;
    defer if (slices != null) m.gpa.free(want_rows);
    const read_tokens = if (slices != null) p.engram_local_tokens else p.ids.len;
    if (carried) |pf| if (pf.matches(p.p0, want_rows) and pf.span >= read_tokens and ((pf.shard_exchange != null) == (sharded_ex != null))) {
        adopted = true;
        p.engram_pf = pf;
        m.engram_ahead_used += 1;
        log.debug("[dsv41] engram rows of the chunk at {d} were read ahead ({d} rows)\n", .{ p.p0, p.ids.len });
    };
    if (p.engram_pf == null) {
        if (p.ids.len <= NARROW_ROWS) {
            const nc = hs.cols();
            var all_cached = true;
            var stack_mine: [NARROW_ROWS * engram.MAX_COLS]u32 = undefined;
            for (m.engrams, 0..) |*e, ei| {
                const cache = e.table.cache orelse {
                    all_cached = false;
                    break;
                };
                const mine = stack_mine[0 .. p.ids.len * nc];
                for (0..p.ids.len) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
                if (!cache.hasAll(mine)) {
                    all_cached = false;
                    break;
                }
            }
            if (all_cached) {
                aheadEngram(m, p) catch {};
                return;
            }
        }
        var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
        for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
        p.engram_pf = if (sharded_ex) |ex|
            try engram.Prefetch.startSharded(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = p.p0, .len = p.ids.len, .ids = p.rows }}, hs.cols(), p.ids.len, ex)
        else
            try engram.Prefetch.startWithPool(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = p.p0, .len = read_tokens, .ids = want_rows }}, hs.cols(), read_tokens);
    }
    if (p.engram_pf) |pf| {
        if (pf.shard_exchange != null) {
            if (mlx.engine.isStream(m.s)) {
                for (m.engrams, 0..) |_, ei| p.engram_inputs[ei] = try pf.exchangeInput(p.p0, ei, 0);
            } else try pf.exchangeChunk(p.p0);
        }
        if (pf.finished()) aheadEngram(m, p) catch {};
    }
}

/// Prefetches `t1`'s Table-0 Engram rows on `m.engram_pool` while the GPU runs `draftPass`,
/// hiding Layer 1's `t1` SSD reads behind the draft pass without blocking on Table 1.
/// Stored in `m.draft_engram_warm` (separate from `m.engram_ahead`) so `prefetchEngram` does not
/// cancel or wait on it before Layer 0 submits; joined/freed after verify or on next draft/reset/deinit.
pub fn warmDraftEngram(m: *Model, st: *const State, t1: u32) void {
    m.dropDraftEngramWarm();
    if (plan_api.session.mode == .dry) return;
    const pool = m.engram_pool orelse return;
    if (m.engrams.len == 0 or !m.decode_engram_ahead or m.tap != null or m.profile != null) return;
    const hs = &(m.hash orelse return);
    const e0 = &m.engrams[0];
    const cache = e0.table.cache orelse return;
    if (e0.wkv.stq == null) return;
    const nc = hs.cols();
    const n_layers = hs.n_layers;
    if (n_layers == 0 or n_layers != m.engrams.len or nc == 0 or nc > engram.MAX_COLS) return;
    const n_total = n_layers * nc;
    var all_rows: [cfg_mod.max_engram * engram.MAX_COLS]u32 = undefined;
    if (n_total > all_rows.len) return;
    const comp = [1]u32{m.compressedId(t1)};
    hs.rows(st.hist.items, &comp, all_rows[0..n_total]);
    const mine0 = all_rows[0..nc];
    if (cache.hasAll(mine0)) return;
    const tables = [_]*const engram.Table{&e0.table};
    m.draft_engram_warm = engram.Prefetch.startWithPool(pool, m.gpa, &tables, &.{.{ .at = st.n, .len = 1, .ids = mine0 }}, nc, 1) catch null;
}

/// Starts reading the rows of `p.ahead` (a chunk of the request after this one) once this pass's own are in RAM, so they
/// arrive while its layers run and the SSD is not shared. Host memory: one chunk's rows, 264 B for each of the
/// 24 row ids of 2 tables a token. A failure leaves the next pass to read its own.
fn aheadEngram(m: *Model, p: *Pass) !void {
    if (plan_api.session.mode == .dry) return;
    if (p.ahead_started or p.ahead.len == 0) return;
    p.ahead_started = true;
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0) return;
    const gpa = m.gpa;
    const comp = try gpa.alloc(u32, p.ahead.len);
    defer gpa.free(comp);
    for (p.ahead, comp) |t, *o| o.* = m.compressedId(t);
    const rows = try gpa.alloc(u32, comp.len * hs.n_layers * hs.cols());
    defer gpa.free(rows);
    hs.rows(p.st.hist.items, comp, rows);
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    m.dropAhead();
    var slice_buf: [2][2]usize = undefined;
    if (engramLocalSlices(m, p, comp.len, p.span, &slice_buf)) |sl| {
        const mine = try engram.Prefetch.sliceIds(gpa, rows, hs.n_layers * hs.cols(), sl);
        defer gpa.free(mine);
        const tokens = sliceTokens(sl);
        m.engram_ahead = try engram.Prefetch.startWithPool(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = tokens, .ids = mine }}, hs.cols(), tokens);
        return;
    }
    m.engram_ahead = if (engram.tpShardExchange(comp.len)) |ex|
        try engram.Prefetch.startSharded(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = comp.len, .ids = rows }}, hs.cols(), comp.len, ex)
    else
        try engram.Prefetch.startWithPool(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = comp.len, .ids = rows }}, hs.cols(), comp.len);
}

/// Whether the pass's chunk runs the CED decoder over its last rows only: it does when it is wider than the window and
/// `finishPass` will take the last row's logits.
pub fn planCed(m: *const Model, p: *Pass, want: Want) void {
    p.tail = cedTail(m, p.st, p.ids.len, want);
}

/// The rows of an `L`-row chunk the CED decoder runs over: its last `window` when the chunk is wider and wants the
/// last row's logits (a verify block, all rows' logits and a calibration capture run every layer over every row).
pub fn cedTail(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    return if (m.tap != null) null else cedRows(m, st, L, want);
}

pub fn cedRows(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    if (m.ced_split == null or want != .last or st.verify != null) return null;
    const w: usize = m.cfg.window;
    return if (L > w) w else null;
}

/// The CED decoder's first layer `li` over every row of the pass: only its compressor, whose ratio-1 rows (and index
/// keys) every later layer reads.
pub fn cedCompress(sc: *Scope, m: *Model, p: *Pass, li: usize) !void {
    const ly = &m.layers[li];
    const pa = try w_mod.hcPre(sc, &m.cfg, m.fused, m.hc_mix_nax, p.x, null, p.cpre, &ly.hc_attn, ly.attn_norm);
    try mla.compress(sc, m.attnCtx(), p.st, li, pa.h, p.p0, none, &p.sh, null);
}

/// CED: the decoder's first layer `li` compresses every row of the pass (the ratio-1 rows every later layer reads),
/// then the pass keeps its last `t` rows. The decoder writes no window rows before them, and none of its queries
/// reaches one: the replay's band starts at its first row.
fn cedReplay(m: *Model, p: *Pass, li: usize, t: usize) !void {
    const gpa = m.gpa;
    const L = p.ids.len;
    var x = none;
    errdefer if (x.ctx != null) {
        _ = mlx.mlx_array_free(x);
    };
    var pre = none;
    errdefer if (pre.ctx != null) {
        _ = mlx.mlx_array_free(pre);
    };
    var img = none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    {
        var sc = m.scope();
        defer sc.deinit();
        try cedCompress(&sc, m, p, li);
        x = sc.out(try sc.slice(p.x, 0, L - t, L));
        pre = sc.out(try sc.slice(p.cpre, 0, L - t, L));
        if (p.img.ctx != null) img = sc.out(try sc.slice(p.img, 0, L - t, L));
    }
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try ev.appendSlice(gpa, &.{ x, pre });
    if (img.ctx != null) try ev.append(gpa, img);
    try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try evalAll(ev.items);
    var sh = try Shared.init(gpa, (t + p.span - 1) / p.span);
    errdefer sh.deinit(gpa);
    try sh.setBos(gpa, m.s, &m.cfg, p.ids[L - t ..]);
    sh.floor = p.p0 + L - t;
    p.sh.deinit(gpa);
    p.sh = sh;
    _ = mlx.mlx_array_free(p.x);
    _ = mlx.mlx_array_free(p.cpre);
    p.x = x;
    p.cpre = pre;
    if (p.img.ctx != null) _ = mlx.mlx_array_free(p.img);
    p.img = img;
    p.ids = p.ids[L - t ..];
    p.p0 += L - t;
    log.debug("[dsv41] CED prefill: {d} rows encoder-only, replay {d} rows\n", .{ L - t, t });
}

pub fn extend(m: *Model, ids: []const u32, want: Want) !A {
    return extendSpan(m, ids, want, SPAN);
}

// ── DSpark main-stream commit & calibration ──────────────────────────────

/// How `commitMain` leaves the stage rings: evaluated before it returns, or as a graph the next pass submits (a draft
/// or a capture reading a ring evaluates it on its own).
pub const Commit = enum { wait, lazy };

/// The stages' window rows for the committed positions [p0, p0 + n): the target layers' main stream
/// `main_norm(main_proj(rows))`, `rows` `[n, targets * dim]`, through each stage's own key path.
pub fn commitMain(sc: *Scope, m: *Model, st: *State, rows: A, p0: usize, how: Commit) !void {
    const ds = &m.dspark.?;
    const c = &m.cfg;
    const total = dim(rows, 0);
    // Stage rings have capacity `c.window`: keep only the trailing `c.window` rows when `total > c.window`, avoiding
    // both redundant projection work and concurrent write-write races into aliased ring slots.
    const drop = if (total > c.window) total - c.window else 0;
    const tail = if (drop > 0) try sc.slice(rows, 0, drop, total) else rows;
    const n = total - drop;
    const base_p0 = p0 + drop;
    const main_x = try sc.rms(try ds.main_proj.apply(sc, tail), ds.main_norm, c.eps);
    if (m.trace) |t| try t.put("ds_mainx", .{}, main_x);
    const pos = try w_mod.posArray(sc, base_p0, n, 1);
    const fus = fusedOn(sc, m) and kernels.kvRowFits(c.head_dim);
    const actx = m.attnCtx();
    for (st.ds, 0..) |*ring, si| {
        const ly = &m.layers[c.layers + si];
        const kv_proj = try ly.wkv.apply(sc, main_x);
        if (st.verify) |*v| if (base_p0 + n > ring.cap) {
            v.ds_dirty = true;
        };
        if (fus and ring.dt == mlx.mlx_array_dtype(kv_proj) and ring.width == c.head_dim and
            try kernels.kvRowRingInPlace(sc, kv_proj, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap))
        {
            continue;
        }
        try ring.write(try mla.windowRow(sc, actx, ly, kv_proj, m.rope_plain.freqs, pos), base_p0, sc.s);
    }
    st.main_lazy = how == .lazy and !mlx.engine.isStream(sc.s);
    if (how == .lazy) return;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(sc.a);
    for (st.ds) |r| try ev.append(sc.a, r.buf.array);
    const t0 = w_mod.readStart();
    defer w_mod.readDone(.state, t0);
    try evalAll(ev.items);
}

/// Submits the commit a step left lazy, so the GPU runs it while the host builds the next pass.
pub fn flushMain(m: *const Model, st: *State) !void {
    if (!st.main_lazy) return;
    st.main_lazy = false;
    if (mlx.engine.isStream(m.s)) return;
    var bufs: [cfg_mod.max_targets]A = undefined;
    if (st.ds.len > bufs.len) return error.Dsv41NoDspark;
    for (st.ds, bufs[0..st.ds.len]) |r, *b| b.* = r.buf.array;
    const vec = mlx.mlx_vector_array_new_data(&bufs, st.ds.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try w_mod.asyncEval(vec);
}

/// The DSpark stages over one window's stored main rows `main_rows` `[T, targets * dim]`, for the converter's
/// calibration: each anchor p (1 <= p < T) drafts the block `[ids[p], noise...]` at positions p.. over the stage
/// windows of main rows [p - window, p), as `draft` does after a prefill of p tokens; all anchors run as one batch.
/// Only `m.tap` sees the pass: the stages' inputs and routes as layers `cfg.layers + si`, and the main projection's
/// input as layer `cfg.layers`, kind `.dspark_in`.
pub fn dsparkCalibrate(m: *Model, ids: []const u32, main_rows: A, anchors: []const usize) !void {
    const gpa = m.gpa;
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const T = dim(main_rows, 0);
    if (ids.len != T) return error.Dsv41CalibShape;
    const B = c.dspark.block;
    const rows = anchors.len * B;
    const width = T + rows;
    var sc = m.scope();
    defer sc.deinit();
    const block_ids = try gpa.alloc(i32, rows);
    defer gpa.free(block_ids);
    const block_pos = try gpa.alloc(i32, rows);
    defer gpa.free(block_pos);
    const sees = try gpa.alloc(i32, rows * width);
    defer gpa.free(sees);
    @memset(sees, 0);
    for (anchors, 0..) |p, a| {
        if (p == 0 or p >= T) return error.Dsv41CalibShape;
        for (0..B) |k| {
            const r = a * B + k;
            block_ids[r] = @intCast(if (k == 0) ids[p] else c.dspark.noise_id);
            block_pos[r] = @intCast(p + k);
            const lo = p -| c.window;
            @memset(sees[r * width + lo ..][0 .. p - lo], 1);
            @memset(sees[r * width + T + a * B ..][0..B], 1);
        }
    }
    try tapInput(m, c.layers, .dspark_in, main_rows);
    const main_x = try sc.rms(try ds.main_proj.apply(&sc, main_rows), ds.main_norm, c.eps);
    const all_pos = try w_mod.posArray(&sc, 0, T, 1);
    const band = try sc.ge(try sc.ints(sees, &.{ ci(rows), ci(width) }), try sc.i(1));
    const pos = try sc.ints(block_pos, &.{ci(rows)});
    const emb = try m.embed.rows(&sc, try sc.ints(block_ids, &.{ci(rows)}), m.act);
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(rows), ci(c.hc_mult), ci(c.dim) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, c.hc_mult), try sc.i(0)), .float32), &.{ ci(rows), ci(c.hc_mult) });
    var st = try newState(m);
    defer st.deinit();
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);
    const actx = m.attnCtx();
    for (0..c.n_mtp) |si| {
        const ly = &m.layers[c.layers + si];
        const keys = try mla.windowRow(&sc, actx, ly, try ly.wkv.apply(&sc, main_x), m.rope_plain.freqs, all_pos);
        const out = try block(&sc, m, &st, c.layers + si, x, pre, 0, &dummy, SPAN, .{ .keys = keys, .band = band, .pos = pos }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
        try evalAll(&.{ x, pre });
    }
}

// Compile-time unit checks keep these pure scheduling and counting contracts next to
// the model without requiring a Metal device or a model fixture.
comptime {
    for (1..68) |layers| {
        if (residentRidesCB(layers, layers - 1, 1) or residentRidesCB(layers, layers - 1, NARROW_ROWS + 1))
            @compileError("final resident layer must submit");
    }
    for (0..64) |visit| {
        const li = if (visit < 36) visit else if (visit < 60) 24 + (visit - 36) % 12 else visit - 24;
        const flush = switch (visit) {
            0, 3, 15, 31, 43, 55, 63 => true,
            else => false,
        };
        if (residentRidesCB(40, li, NARROW_ROWS) == flush or residentRidesCB(40, li, 1) == flush)
            @compileError("unexpected resident loop flush boundary");
        if (residentRidesCB(40, li, NARROW_ROWS + 1) != (li != 0 and li % 4 != 3))
            @compileError("unexpected wide resident flush boundary");
    }
}

comptime {
    @setEvalBranchQuota(4000);
    var counts: [384]u32 = undefined;
    var stats: RouteStats = .{ .counts = &counts };
    stats.add(5, &.{ 383, 1, 383, 1, 383, 2, 383, 2, 1, 0 });
    stats.add(4, &.{ 383, 1, 2, 0 });
    if (stats.visits != 2 or stats.total_rows != 9 or stats.total_slots != 14 or
        stats.unique_experts != 8 or !std.mem.eql(u64, &stats.hits, &.{ 5, 1, 1, 1 }))
        @compileError("unexpected per-visit routed expert multiplicities");
}

comptime {
    var counts: [385]u32 = undefined;
    var wide: RouteStats = .{ .counts = &counts };
    wide.add(4, &.{ 384, 0, 384, 0 });
    wide.add(4, &.{ 1, 385, 1, 1 });
    if (wide.visits != 1 or wide.total_slots != 4 or wide.unique_experts != 2 or wide.hits[1] != 2)
        @compileError("count valid experts above 383 and reject invalid visits atomically");
}
