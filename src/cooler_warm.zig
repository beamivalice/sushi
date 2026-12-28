//! The served warm of a load on Sushi Cooler: requests through the Generator as a served one runs them, at every prompt
//! width a kernel takes as a template value, past them and at the widest chunk, greedy and sampled, with the load's
//! drafter and without, across the indexer's budget, as joined rows and with an image. A request after the seal then
//! makes no pipeline it could have made here. A manifest that holds the marker of a warm of the load's shape skips the
//! requests. Names no arch: what a request reaches is the arch's, the sweep is the
//! engine's.
const std = @import("std");
const generate = @import("generate.zig");
const mtp_policy = @import("mtp_policy.zig");
const mtp_round = @import("mtp_round.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const prefill_job = @import("prefill_job.zig");
const spec_types = @import("spec_types.zig");
const mlx = @import("tensor.zig");
const log = @import("log.zig");
const sampler = @import("sampler.zig");
const Tokenizer = @import("text_chat.zig").tokenizer.Tokenizer;
const trunk_mod = @import("trunk.zig");
const Trunk = trunk_mod.Trunk;
const split = @import("unit_split.zig");
const billing_call = @import("billing/engine_call.zig");
const arch_state = @import("arch/handle.zig");
const manifest = @import("pipeline_manifest.zig");
const expert_stream = @import("expert_stream_types.zig");

/// Every chunk width to twice a verify block's rows: kernels take a narrow width as a template value, and a prompt
/// runs one row fewer than its length before its last token.
const narrow_max = @import("sampler_draw.zig").max_rows * 2 + 1;
/// Widths past every templated one: one off the GEMM tiles, one on them.
const wide = [_]usize{ 100, 128 };

/// Each filter a sampled request may set takes its own kernels: none, top-k, top-p, both.
const sampled = [_]sampler.SamplingParams{
    .{ .temperature = 0.7, .seed = 1 },
    .{ .temperature = 0.7, .top_k = 40, .seed = 1 },
    .{ .temperature = 0.7, .top_p = 0.9, .seed = 1 },
    .{ .temperature = 0.7, .top_p = 0.9, .top_k = 40, .seed = 1 },
};

/// Each penalty a request may set takes its own kernels on the tokens said so far: a repeat penalty, presence and
/// frequency, greedy and sampled.
const penalized = [_]sampler.SamplingParams{
    .{ .temperature = 0, .repeat_penalty = 1.3 },
    .{ .temperature = 0, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
    .{ .temperature = 0.7, .top_p = 0.9, .top_k = 40, .seed = 1, .repeat_penalty = 1.3, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
};

/// The interleave width of a load whose chunk is `chunk` (`bills.fixInterleaveChunk`), from the arch's fact: the
/// trunk's copy of the config is not the one the load's chunk was fixed on.
fn besideChunk(c: *const @import("model.zig").ModelConfig, chunk: u32) u32 {
    return @import("sched_policy.zig").interleaveChunkAt(@import("arch/config.zig").interleaveChunk(c), true, chunk);
}

const test_seam_cells = @import("test_seam_cells.zig");

/// The interleave-width chunk the last served warm ran, in a test process.
pub inline fn besideRowsForTestPtr() *u32 {
    return &test_seam_cells.state().cooler_warm_beside_rows;
}
/// Served warms that ran their requests, in a test process.
pub inline fn runsForTestPtr() *u32 {
    return &test_seam_cells.state().cooler_warm_runs;
}
/// Arch warms (DeepSeek's `warmAllAt`) that ran, in a test process.
pub inline fn archWarmRunsForTestPtr() *u32 {
    return &test_seam_cells.state().cooler_warm_arch_runs;
}
/// The manifest's name for a served warm that ran whole.
const marker_function = "served warm";

/// True when `warmServed` needs to warm multi-request joined decode/speculative paths.
pub fn warmJoinedNeeded(c: *const @import("model.zig").ModelConfig) bool {
    return c.max_concurrent > 1;
}

/// True when `warmServed` needs to run the vision `imageRequest` warm stage.
pub fn warmImageNeeded(c: *const @import("model.zig").ModelConfig) bool {
    const tp_slice = @import("tp/slice_plan.zig");
    const tp_rs: tp_slice.RankSize = tp_slice.resolveRankSize(c.tp.rank, c.tp.size, c.tp.ibv_devices) catch .{ .rank = 0, .size = 1 };
    if (tp_rs.size > 1 and @import("arch/config.zig").fact(c, "tp_vision_unsupported")) return false;
    return c.visionEnabled() and c.image_token_id != 0 and c.image_token_id < c.vocab_size and c.mrope_section[0] != 0;
}

/// True when `warmServed` needs to run the vision `spliceAhead` warm stage.
pub fn warmSpliceNeeded(c: *const @import("model.zig").ModelConfig) bool {
    const tp_slice = @import("tp/slice_plan.zig");
    const tp_rs: tp_slice.RankSize = tp_slice.resolveRankSize(c.tp.rank, c.tp.size, c.tp.ibv_devices) catch .{ .rank = 0, .size = 1 };
    if (tp_rs.size > 1 and @import("arch/config.zig").fact(c, "tp_vision_unsupported")) return false;
    return c.visionEnabled() and c.image_token_id != 0;
}

/// The checkpoint stride `warmServed`'s longest request and `warmMarker` use: the load's resolved launch stride,
/// 0 when both RAM and disk prefix-cache tiers are off so `warmServed` never captures unbilled SSM checkpoints.
pub fn warmCheckpointStride(c: *const @import("model.zig").ModelConfig) u32 {
    if (comptime split.call_model_load_billing_extern) return billing_call.billingLaunchCheckpointStride(c);
    return @import("module_root").model_load_billing_backend.billing_policy.launchCheckpointStride(c);
}

pub const MtpMarkerOpts = struct {
    lookup_off: bool,
    context_ceiling: u32,
    min_depth: u32,
    max_depth: u32,
    lookup_max_depth: u32,
};

pub const WarmMarkerKey = struct {
    scope: [16]u8,
    rung: u32,
    chunk: u32,
    interleave_chunk: u32,
    longest: usize,
    kv_scheme: @FieldType(trunk_mod.KVQuantConfig, "scheme"),
    kv_bits: u8,
    kv_group: u32,
    drafter_kind: ?spec_types.Kind,
    verify_drafts: u32,
    mtp_opts: ?MtpMarkerOpts,
    bill: u64,
    checkpoint_stride: u32,
    indexer_budget: u32,
    vocab: u32,
    image: bool,
    splice: bool,
    joined_warm: bool,
    streaming: bool,
    resident: bool,
    suppress_mask: bool,
};

pub fn warmMarkerHash(key: WarmMarkerKey) [16]u8 {
    var d: manifest.Digest = .{};
    d.addStruct(key);
    return d.hex();
}

/// What the served warm's requests are made of, as the key of its manifest marker: the manifest's scope (the pack, and
/// what selects its kernels), the widths, the KV scheme, the drafter and the MTP settings its rounds read (lookup, the
/// context ceiling, the depth bounds), the bill of its widest request (which reads the whole config), whether a logit
/// suppression mask is active, and what the pool and the checkpoints hold around it. A load that differs in any of them
/// makes or measures what these requests would not, so it warms in full.
pub fn warmMarker(scope: [16]u8, c: *const @import("model.zig").ModelConfig, drafter: ?generate.MtpHeadRef, chunk: u32, top: u32, longest: usize, kv: trunk_mod.KVQuantConfig, has_suppress: bool) [16]u8 {
    const mtp_opts: ?MtpMarkerOpts = if (drafter != null) blk: {
        const depth = @import("mtp_depth_bounds.zig").shared().active;
        break :blk .{
            .lookup_off = generate.shared().mtp_lookup_disabled,
            .context_ceiling = generate.shared().max_mtp_ctx,
            .min_depth = depth.min,
            .max_depth = depth.max,
            .lookup_max_depth = depth.lookup_max,
        };
    } else null;
    const warm_bill = if (comptime split.call_model_load_billing_extern)
        billing_call.billingWarmRequestBill(c, if (kv.scheme == .off) 16 else kv.bits, chunk, drafter != null)
    else
        @import("module_root").model_load_billing_backend.billing_warm.warmRequestBill(c, if (kv.scheme == .off) 16 else kv.bits, chunk, drafter != null);
    return warmMarkerHash(.{
        .scope = scope,
        .rung = top,
        .chunk = chunk,
        .interleave_chunk = besideChunk(c, chunk),
        .longest = longest,
        .kv_scheme = kv.scheme,
        .kv_bits = kv.bits,
        .kv_group = kv.group_size,
        .drafter_kind = if (drafter) |h| h.kind() else null,
        .verify_drafts = mtp_policy.mtpVerifyDraftsMax(c),
        .mtp_opts = mtp_opts,
        .bill = warm_bill,
        .checkpoint_stride = warmCheckpointStride(c),
        .indexer_budget = c.indexer_budget,
        .vocab = c.vocab_size,
        .image = warmImageNeeded(c),
        .splice = warmSpliceNeeded(c),
        .joined_warm = warmJoinedNeeded(c),
        .streaming = c.expert_streaming,
        .resident = c.expert_resident,
        .suppress_mask = has_suppress,
    });
}

/// Test seam: the bill the warm's widest request is held to, in place of its own.
pub inline fn billForTestPtr() *?u64 {
    return &test_seam_cells.state().cooler_warm_bill;
}

/// What the warm's widest request asked of the pool at its peak, what the pool held then (its free buffers too) and its
/// bill, as the last served warm measured them.
pub const Longest = test_seam_cells.LongestReading;
pub inline fn longestForTestPtr() *?Longest {
    return &test_seam_cells.state().cooler_warm_longest;
}

fn mbUp(bytes: u64) u64 {
    return (bytes +| ((1 << 20) - 1)) >> 20;
}

fn underDeclaredLimit(buf: []u8, declared_bytes: u64, unplanned: u64, margin: u64, gpu_floor: u64) []const u8 {
    const declared = declared_bytes >> 20;
    const mb = mbUp(unplanned);
    if (unplanned <= margin)
        return std.fmt.bufPrint(buf, "iogpu.wired_limit_mb={d} less the {d} MB --wired-margin-gib keeps unplanned", .{ declared, mb }) catch "the declared limit";
    if (gpu_floor == 0)
        return std.fmt.bufPrint(buf, "iogpu.wired_limit_mb={d} less the {d} MB slack", .{ declared, mb }) catch "the declared limit";
    return std.fmt.bufPrint(buf, "iogpu.wired_limit_mb={d} less the {d} MB the GPU memory other processes hold, plus 512 MB, keeps unplanned", .{ declared, mb }) catch "the declared limit";
}

const StageStat = struct {
    name: []const u8,
    ms: u64,
    pipes: u64,
    fwds: u64,
    ssd_bytes: u64,
};

const StageTracker = struct {
    lap: @import("io_util.zig").Stopwatch,
    eng: ?*const expert_stream.Engine = null,
    prev_ms: u64 = 0,
    prev_pipes: u64 = 0,
    prev_fwds: u64 = 0,
    prev_ssd_bytes: u64 = 0,
    stages: [16]StageStat = undefined,
    len: usize = 0,

    fn init(io: std.Io, eng: ?*const expert_stream.Engine) StageTracker {
        return .{
            .lap = @import("io_util.zig").Stopwatch.init(io),
            .eng = eng,
            .prev_pipes = mlx.engine.pipelinesMade().count,
            .prev_fwds = if (eng) |e| e.forward_count else 0,
            .prev_ssd_bytes = if (eng) |e| e.fillStats().bytes_read else 0,
        };
    }

    fn record(self: *StageTracker, name: []const u8) void {
        const now_ms = self.lap.read() / std.time.ns_per_ms;
        const now_pipes = mlx.engine.pipelinesMade().count;
        const now_fwds = if (self.eng) |e| e.forward_count else 0;
        const now_ssd_bytes = if (self.eng) |e| e.fillStats().bytes_read else 0;
        self.recordSample(name, now_ms, now_pipes, now_fwds, now_ssd_bytes);
    }

    fn recordSample(self: *StageTracker, name: []const u8, now_ms: u64, now_pipes: u64, now_fwds: u64, now_ssd_bytes: u64) void {
        const st: StageStat = .{
            .name = name,
            .ms = now_ms -| self.prev_ms,
            .pipes = now_pipes -| self.prev_pipes,
            .fwds = now_fwds -| self.prev_fwds,
            .ssd_bytes = now_ssd_bytes -| self.prev_ssd_bytes,
        };
        self.prev_ms = now_ms;
        self.prev_pipes = now_pipes;
        self.prev_fwds = now_fwds;
        self.prev_ssd_bytes = now_ssd_bytes;
        if (self.len < self.stages.len and (st.ms > 0 or st.pipes > 0 or st.fwds > 0 or st.ssd_bytes > 0)) {
            self.stages[self.len] = st;
            self.len += 1;
        }
    }

    fn format(self: *const StageTracker, buf: []u8) []const u8 {
        var pos: usize = 0;
        for (self.stages[0..self.len], 0..) |st, i| {
            const sep: []const u8 = if (i == 0) "" else " ";
            const part = if (st.ssd_bytes > 0) blk: {
                const gb = @as(f64, @floatFromInt(st.ssd_bytes)) / (1024.0 * 1024.0 * 1024.0);
                break :blk std.fmt.bufPrint(buf[pos..], "{s}{s}={d}ms({d}p,{d}f,{d:.2}GB)", .{ sep, st.name, st.ms, st.pipes, st.fwds, gb }) catch break;
            } else if (st.fwds > 0)
                std.fmt.bufPrint(buf[pos..], "{s}{s}={d}ms({d}p,{d}f)", .{ sep, st.name, st.ms, st.pipes, st.fwds }) catch break
            else
                std.fmt.bufPrint(buf[pos..], "{s}{s}={d}ms({d}p)", .{ sep, st.name, st.ms, st.pipes }) catch break;
            pos += part.len;
        }
        return buf[0..pos];
    }
};

/// `drafter`: the load's drafter, if it drafts; a block drafter (DSpark) drafts in its own rounds, as the scheduler arms it. The warm
/// ends by recording its marker; a load whose manifest holds that marker skips the requests, and still refuses by name a
/// load no chunk fits.
pub fn warmServed(io: std.Io, a: std.mem.Allocator, xfm: *Trunk, drafter: ?generate.MtpHeadRef) !void {
    arch_state.servedWarmBegin(&xfm.arch_state);
    defer arch_state.servedWarmEnd(&xfm.arch_state);
    var lap = @import("io_util.zig").Stopwatch.init(io);
    const made_before = mlx.engine.pipelinesMade().count;
    // The widest forward a request makes, a short prompt's whole chunk, and past a sparse-attention indexer's budget
    // (it selects blocks only there), off the tiles: paths a module takes from a row count on run only at such widths.
    const c = &xfm.config;
    // A request's chunk is sized by the live headroom: the warm's widest is what fits beside the load now.
    const plan: billing_call.WarmPlan = if (comptime split.call_model_load_billing_extern)
        billing_call.billingWarmPlan(c)
    else blk: {
        const mlb = @import("module_root").model_load_billing_backend;
        const top_l = mlb.billing_ledger_plan.widestServedRung(c);
        const kv_l = mlb.billing_policy.configuredKvQuantFor(c);
        const bits_l: u64 = if (kv_l.scheme == .off) 16 else kv_l.bits;
        const pick_l = mlb.billing_warm.resolveWarmChunk(c, bits_l, top_l);
        const ceil_l = mlb.billing_machine.ceilingNow();
        const floor_l = mlb.billing_policy.PREFILL_CHUNK_LADDER[mlb.billing_policy.PREFILL_CHUNK_LADDER.len - 1];
        break :blk .{
            .top = top_l,
            .kv = kv_l,
            .chunk = pick_l.chunk,
            .headroom = pick_l.headroom,
            .floor_peak = pick_l.floor_peak,
            .floor_chunk = floor_l,
            .ceiling_declared = ceil_l.declared,
            .ceiling_unplanned = ceil_l.unplanned,
            .ceiling_margin = ceil_l.margin,
            .ceiling_gpu_floor = ceil_l.gpu_floor,
            .ceiling_limit = ceil_l.limit(),
            .longest = if (pick_l.chunk != 0) @intCast(mlb.billing_policy.warmLongestPrompt(c, pick_l.chunk)) else 0,
            .warm_reply_tokens = mlb.billing_policy.WARM_REPLY_TOKENS,
        };
    };
    const top = plan.top;
    const kv = plan.kv;
    const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    // A static-bill load warms the one chunk its ledger fixed (D4): its arena and its request at its context fit there.
    const fixed = c.static_prefill_chunk;
    const headroom = plan.headroom;
    const chunk: u32 = plan.chunk;
    if (chunk == 0) {
        var under_buf: [160]u8 = undefined;
        const under = if (plan.ceiling_declared) |decl|
            underDeclaredLimit(&under_buf, decl, plan.ceiling_unplanned, plan.ceiling_margin, plan.ceiling_gpu_floor)
        else
            "the GPU working set";
        log.warn("[warm] no prefill chunk fits beside the load: the narrowest ({d} rows) needs {d} MB, the headroom is {d} MB (under {s}); a lower --memory-budget-gb or --weight-budget-gb leaves room\n", .{
            plan.floor_chunk, plan.floor_peak >> 20, headroom >> 20, under,
        });
        return error.WarmChunkDoesNotFit;
    }
    if (fixed != 0)
        log.info("[warm] the chunk is the {d} rows the load fixed on its ledger\n", .{chunk})
    else
        log.info("[warm] the widest chunk is {d} rows of {d}: headroom {d} MB\n", .{ chunk, top, headroom >> 20 });
    const longest: usize = plan.longest;
    const drafts = if (drafter) |d| d.kind().label() else "no drafter";
    // A manifest that holds the marker of a warm that ran whole under this shape has every pipeline these requests
    // make, already made from it: they are skipped, the fit above still holds. A load with no manifest has no marker.
    const marker: ?[16]u8 = if (@import("arch/cooler_pipelines.zig").settledScope()) |scope| warmMarker(scope, c, drafter, chunk, top, longest, kv, xfm.suppress_mask != null) else null;
    if (marker) |m| if (mlx.engine.pipeline_registry.takeMarker(&m)) {
        log.info("[warm] served requests skipped: the manifest holds a complete served warm of {d}-row chunks to {d} tokens with {s}, and made every pipeline it makes\n", .{ chunk, longest, drafts });
        return;
    };
    if (comptime @import("build_options").test_seams) {
        besideRowsForTestPtr().* = 0;
        runsForTestPtr().* += 1;
    }
    const ids = try a.alloc(u32, @max(wide[wide.len - 1], longest));
    defer a.free(ids);
    // A repeated span: a model continues it, so its drafts are accepted and the round shapes acceptance unlocks (prompt
    // lookup, a two-chunk round) run in the long request.
    for (ids, 0..) |*t, i| t.* = @intCast((1000 + 7 * (i % 61)) % c.vocab_size);
    const dspark = if (drafter) |d| d.usesDrafterRounds() else false;
    const spec: Spec = .{ .drafter = if (dspark) null else drafter, .drafter_on = dspark, .chunk = chunk };
    // Clamp streamed expert routes on the host to already-cached slots across every warm stage except the
    // billed `longest` request below, eliminating throwaway SSD expert fills while preserving exact GPU graphs.
    const expert_eng = xfm.expert_stream;
    const prev_warm_clamp = if (expert_eng) |eng| eng.warm_cache_only else false;
    if (expert_eng) |eng| eng.setWarmCacheOnly(true);
    defer if (expert_eng) |eng| eng.setWarmCacheOnly(prev_warm_clamp);
    var stages = StageTracker.init(io, expert_eng);
    const beside = besideChunk(c, chunk);
    const dry_covered = try archWarmDryPipelines(xfm, chunk, beside);
    if (dry_covered) stages.record("dry");
    if (!dry_covered) {
        for (1..narrow_max + 1) |n| try request(io, a, xfm, ids[0..n], spec, .{ .temperature = 0 }, 2, 0);
        stages.record("narrow");
        for (wide) |n| try request(io, a, xfm, ids[0..n], spec, .{ .temperature = 0 }, 2, 0);
        stages.record("wide");
        // A chunk beside a decoding request runs the width the load fixes for it: one chunk of exactly those rows.
        if (beside != 0 and beside < chunk) {
            try request(io, a, xfm, ids[0 .. beside + 1], .{ .drafter = spec.drafter, .drafter_on = spec.drafter_on, .chunk = beside }, .{ .temperature = 0 }, 2, 0);
            if (comptime @import("build_options").test_seams) besideRowsForTestPtr().* = beside;
            stages.record("beside");
        }
    } else if (comptime @import("build_options").test_seams) {
        if (beside != 0 and beside < chunk) besideRowsForTestPtr().* = beside;
    }
    // Split where a served prompt is, at its prefix-cache restore point: its tail and the drafter's history take the
    // pieces' shapes.
    {
        // Keep real SSD fills and routing active for the billed `longest` request so `WarmOverBill` measures
        // the true peak working set and any spill/split/fill paths run for real.
        if (expert_eng) |eng| eng.setWarmCacheOnly(false);
        defer if (expert_eng) |eng| eng.setWarmCacheOnly(true);
        // The long request's rounds take every plan in turn: the planner opens a shape from the costs it measures, which
        // a warm cannot count on reaching.
        var plans: [64]spec_types.MtpRoundPlan = undefined;
        if (spec.drafter != null) mtp_policy.shared().warm_plans = mtp_policy.everyPlan(&plans, mtp_policy.mtpVerifyDraftsMax(c));
        defer mtp_policy.shared().warm_plans = &.{};
        // The widest chunk's request, measured against its bill: a pack whose forwards ask more than the bill says, or
        // that the pool refuses, is refused here by name, not deep in a kernel on a served request. What the pool keeps
        // free up to its cap is not a bill's. The bill lends no decoder pool: the warm's chunk fits the headroom
        // (`warmChunkAdmitted` lends none either), so it releases none and takes its whole cap from the pool.
        const billed = if (comptime split.call_model_load_billing_extern)
            billing_call.billingWarmRequestBill(c, bits, chunk, spec.drafter != null or spec.drafter_on)
        else
            @import("module_root").model_load_billing_backend.billing_warm.warmRequestBill(c, bits, chunk, spec.drafter != null or spec.drafter_on);
        const bill = if (comptime @import("build_options").test_seams) billForTestPtr().* orelse billed else billed;
        mlx.engine.close();
        const in_use0 = mlx.engine.poolTotal() - mlx.engine.poolFree();
        const held0 = mlx.engine.poolTotal();
        const refusals0 = mlx.engine.poolRefusals();
        mlx.engine.resetPoolPeak(.process);
        // When `dry_covered` already discovered every decode/verify/draft pipeline and no head-based `mtp_policy.warm_plans`
        // sweep needs 96 reply tokens, keep the full `longest`-token billed prefill (preserving `WarmOverBill` peak
        // working-set measurement and checkpoints) with 8 reply tokens instead of `WARM_REPLY_TOKENS` (96).
        const longest_reply: u32 = if (dry_covered and spec.drafter == null) 8 else plan.warm_reply_tokens;
        const ran = request(io, a, xfm, ids[0..longest], spec, .{ .temperature = 0 }, longest_reply, warmCheckpointStride(c));
        mlx.engine.close();
        const asked = mlx.engine.poolPeak(.process) -| in_use0;
        const held = mlx.engine.poolHeldPeak(.process) -| held0;
        const refused = mlx.engine.poolRefusals() != refusals0;
        log.debug("[warm] a {d}-token request at {d}-row chunks: {d} MB in use at its peak, {d} MB held, bill {d} MB\n", .{ longest, chunk, asked >> 20, held >> 20, bill >> 20 });
        if (comptime @import("build_options").test_seams) longestForTestPtr().* = .{ .asked = asked, .held = held, .bill = bill };
        if (refused or asked > bill) {
            log.err("[warm] a {d}-token request at {d}-row chunks {s}: {d} MB in use at its peak ({d} MB held) against its {d} MB bill; the bill misses a term of this pack\n", .{ longest, chunk, if (refused) "was refused by the pool" else "asked more than its bill", asked >> 20, held >> 20, bill >> 20 });
            return error.WarmOverBill;
        }
        try ran;
    }
    stages.record("longest");
    if (!dry_covered) {
        // Reuse the cache state left by the `longest` request above instead of resetting and re-prefilling `longest` tokens a second time.
        try narrowAfterOn(xfm, ids[0..longest]);
        stages.record("narrow_after");
    }
    try archWarmPackedGather(xfm);
    stages.record("packed_gather");
    // Keep one sampled request per drafter arm for model-side readout differences, plus direct synthetic
    // sampler/penalty/grammar/verdict warming across every filter and penalty combination.
    try warmSamplerPipelines(a, xfm, spec);
    try request(io, a, xfm, ids[0..9], spec, sampled[3], 8, 0);
    if (spec.drafter != null or spec.drafter_on) {
        try request(io, a, xfm, ids[0..9], .{}, sampled[3], 4, 0);
    }
    try request(io, a, xfm, ids[0..9], .{}, .{ .temperature = 0 }, 4, 0);
    stages.record("sampled");
    var added = @import("io_util.zig").Stopwatch.init(io);
    // A context that crosses the indexer's budget: attention stays dense to there, and over 1024 keys and more it takes
    // two passes, which no other warm request reaches. Prompt lookup is off for it: a model that continues the repeated
    // span drafts by lookup alone, and the head's own chains past the budget then never run.
    if (!dry_covered and c.indexer_budget > narrow_max) {
        const lookup_was = generate.shared().mtp_lookup_disabled;
        generate.shared().mtp_lookup_disabled = true;
        defer generate.shared().mtp_lookup_disabled = lookup_was;
        try request(io, a, xfm, ids[0 .. c.indexer_budget - 8], spec, .{ .temperature = 0 }, 48, 0);
        stages.record("indexer");
    }
    if (!dry_covered and warmJoinedNeeded(c)) {
        if (spec.drafter) |d| {
            for ([_]sampler.SamplingParams{ .{ .temperature = 0 }, sampled[3] }) |sp| {
                for (2..4) |rows| {
                    const prompts = [_][]const u32{ ids[0..9], ids[0..40], ids[0..23] };
                    try joinedRounds(io, a, xfm, d, prompts[0..rows], sp, 12);
                }
            }
            stages.record("joined_rounds");
        }
        try joinedRows(io, a, xfm, ids);
        stages.record("joined_rows");
    }
    if (!dry_covered and warmImageNeeded(c)) try imageRequest(io, a, xfm, spec.drafter, .{ .temperature = 0 }, 40, 16, 16);
    const added_ms = added.read() / std.time.ns_per_ms;
    if (warmSpliceNeeded(c)) try spliceAhead(xfm);
    stages.record("image");
    try mlx.engine.makeCopiesAhead();
    stages.record("copies");
    try xfm.resetCache();
    if (marker) |m| mlx.engine.pipeline_registry.recordMarker(marker_function, &m);
    var stage_buf: [1024]u8 = undefined;
    const stage_line = stages.format(&stage_buf);
    if (stage_line.len > 0) log.info("[warm] stages: {s}\n", .{stage_line});
    log.info("[warm] served requests to {d} tokens with {s}: {d} pipelines in {d} ms ({d} ms across the budget, joined and with an image)\n", .{ longest, drafts, mlx.engine.pipelinesMade().count - made_before, lap.read() / std.time.ns_per_ms, added_ms });
}

/// An image request's prefill splices the tower's rows in at its placeholders, a path no text request takes: one small
/// splice before the seal makes its kernels, which depend on the dtypes and not on the rows.
pub fn spliceAhead(xfm: *Trunk) !void {
    const c = &xfm.config;
    const s = xfm.s;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var tids = [_]i32{ 1, 2, 0, 0, 0, 0, 3, 4 };
    for (tids[2..6]) |*t| t.* = @intCast(c.image_token_id);
    const tid = try mlx.newData(&tids, &[_]c_int{ 1, tids.len }, .int32);
    defer _ = mlx.mlx_array_free(tid);
    const hidden: c_int = @intCast(c.hidden_size);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ 1, 4, hidden }, 3, .bfloat16, s));
    // Made last: the splice takes it on every path, so no fallible call may come between.
    var h = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&h, &[_]c_int{ 1, tids.len, hidden }, 3, .bfloat16, s));
    const spliced = try Trunk.spliceVisionRows(h, tid, rows, c.image_token_id, c.video_token_id, 0, s);
    defer _ = mlx.mlx_array_free(spliced);
    try mlx.check(mlx.mlx_array_eval(spliced));
}

/// An image request of `len` tokens, `rows` of them the tower's: its prefill and every verify row after it splice the
/// rows in and rotate by M-RoPE positions, paths no text request takes. The kernels follow the dtypes and the row
/// counts, not the positions, so a table of text positions serves.
pub fn imageRequest(io: std.Io, a: std.mem.Allocator, xfm: *Trunk, drafter: ?generate.MtpHeadRef, sampling: sampler.SamplingParams, len: usize, rows: usize, n: u32) !void {
    const c = &xfm.config;
    const ids = try a.alloc(u32, len);
    defer a.free(ids);
    for (ids, 0..) |*t, i| t.* = if (i >= 1 and i <= rows) @intCast(c.image_token_id) else @intCast((1000 + 7 * (i % 61)) % c.vocab_size);
    const pos = try a.alloc(i32, 3 * len);
    defer a.free(pos);
    for (pos, 0..) |*p, i| p.* = @intCast(i % len);
    var ve = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ve);
    {
        const wide_phase = mlx.engine.widePhase();
        defer wide_phase.end();
        const scope = mlx.engine.enter(xfm.s);
        defer scope.end();
        try mlx.check(mlx.mlx_zeros(&ve, &[_]c_int{ 1, @intCast(rows), @intCast(c.hidden_size) }, 3, .bfloat16, xfm.s));
        try mlx.check(mlx.mlx_array_eval(ve));
    }
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    ctx.vision_embeddings = ve;
    arch_state.setMrope(&xfm.config, &ctx.arch_ctx, pos, len, 0);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, ids, n, sampling, &.{}, .{
        .ctx = ctx,
        .mtp = drafter,
        .mtp_enabled = drafter != null,
        .model_has_mtp = drafter != null,
        .skip_lazy_preforward = drafter == null,
    });
    defer gen.deinit(a);
    try drain(a, &gen);
}

/// Concurrent requests whose drafter rounds join, as the scheduler's planner tick runs them
/// (`mtp_tick.runBatchedMtpHeadTick`): one draft chain over every row's head, one grouped verify.
pub fn joinedRounds(io: std.Io, a: std.mem.Allocator, xfm: *Trunk, drafter: generate.MtpHeadRef, prompts: []const []const u32, sampling: sampler.SamplingParams, n: u32) !void {
    const max = 8;
    if (prompts.len > max) return error.WarmJoinedRowsTooMany;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slots: [max]*Trunk.SpecWarmSlot = undefined;
    var gens: [max]generate.Generator = undefined;
    var ptrs: [max]*generate.Generator = undefined;
    var made: usize = 0;
    var started: usize = 0;
    defer for (slots[0..made]) |sl| {
        arch_state.releaseGroup(xfm, &sl.ctx) catch {};
        sl.deinit(xfm.allocator);
    };
    defer for (gens[0..started]) |*g| g.deinit(a);
    for (prompts, 0..) |p, i| {
        slots[i] = try Trunk.SpecWarmSlot.init(xfm, xfm.cache.config, p.len + n);
        made += 1;
        gens[i] = try prefill_job.initWithOptions(io, a, xfm, &tok, p, n, sampling, &.{}, .{ .ctx = slots[i].ctx, .mtp = drafter, .mtp_enabled = true, .model_has_mtp = true });
        ptrs[i] = &gens[i];
        started += 1;
    }
    while (true) {
        var live: usize = 0;
        for (ptrs[0..started]) |g| live += @intFromBool(!g.done);
        if (live == 0) return;
        try joinedRound(a, ptrs[0..started]);
    }
}

/// Concurrent requests decoded as rows of one forward at every row count the load joins, with and without the hidden
/// rows a drafter's plain tick keeps, each tick's rows sampled greedy and sampled (`scheduler.runBatchedDecodeTick`).
/// An arch whose rows need a request's own state from the scheduler warms them itself.
fn vtCoolerRows(config: *const @import("model.zig").ModelConfig) usize {
    const vt = @import("arch/vtable.zig").ofModelType(config.model_type) orelse return 1;
    const f = vt.sched.cooler_rows orelse return 1;
    return f(config).rows;
}

fn vtHasRowsForward(xfm: *const Trunk) bool {
    const vt = @import("arch/vtable.zig").ofModelType(xfm.config.model_type) orelse return false;
    return vt.sched.has_rows_forward;
}

pub noinline fn joinedRows(io: std.Io, a: std.mem.Allocator, xfm: *Trunk, ids: []const u32) !void {
    const vt = @import("arch/vtable.zig").ofModelType(xfm.config.model_type) orelse return;
    const most = @min(vtCoolerRows(&xfm.config), trunk_mod.MAX_BATCH_ROWS);
    if (most < 2 or !vt.sched.has_rows_forward) return;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slots: [trunk_mod.MAX_BATCH_ROWS]*Trunk.SpecWarmSlot = undefined;
    const gens = try a.alloc(generate.Generator, most);
    defer a.free(gens);
    var made: usize = 0;
    var started: usize = 0;
    defer for (slots[0..made]) |sl| {
        arch_state.releaseGroup(xfm, &sl.ctx) catch {};
        sl.deinit(xfm.allocator);
    };
    defer for (gens[0..started]) |*g| g.deinit(a);
    for (0..most) |i| {
        slots[i] = try Trunk.SpecWarmSlot.init(xfm, xfm.cache.config, 9 + i + 64);
        made += 1;
        gens[i] = try prefill_job.initWithOptions(io, a, xfm, &tok, ids[0 .. 9 + i], 64, .{ .temperature = 0 }, &.{}, .{ .ctx = slots[i].ctx, .skip_lazy_preforward = true });
        started += 1;
    }
    var toks: [trunk_mod.MAX_BATCH_ROWS]u32 = undefined;
    var ctxs: [trunk_mod.MAX_BATCH_ROWS]*trunk_mod.ForwardCtx = undefined;
    var offsets: [trunk_mod.MAX_BATCH_ROWS]u32 = undefined;
    var drawn: [trunk_mod.MAX_BATCH_ROWS]i32 = undefined;
    var params: [trunk_mod.MAX_BATCH_ROWS]sampler.SamplingParams = undefined;
    for (2..most + 1) |n| for ([_]bool{ false, true }) |capture| {
        for (gens[0..n], 0..) |*g, i| {
            toks[i] = g.next_token_id;
            ctxs[i] = &g.ctx;
            offsets[i] = @intCast(g.ctx.moe_seq_offset.*);
        }
        const batch_arm_fn = vt.sched.batch_arm orelse return error.WarmRowsNotReady;
        const rows_fwd_fn = vt.sched.rows_forward orelse return error.NoBatchedKernel;
        const arm = batch_arm_fn(xfm.toOpaque(), ctxs[0..n]) orelse return error.WarmRowsNotReady;
        var hidden: ?[]mlx.mlx_array = null;
        defer if (hidden) |rows| {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            xfm.allocator.free(rows);
        };
        const out = try rows_fwd_fn(xfm.toOpaque(), toks[0..n], ctxs[0..n], offsets[0..n], arm, if (capture) &hidden else null).unwrap();
        defer {
            for (out) |o| _ = mlx.mlx_array_free(o);
            xfm.allocator.free(out);
        }
        if (arm.advances_offset) for (ctxs[0..n]) |ctx| {
            ctx.moe_seq_offset.* += 1;
        };
        // Seeded rows draw one by one; unseeded rows under one sampler draw as one (`sampleRowsLazy`).
        for ([_]sampler.SamplingParams{ .{ .temperature = 0 }, sampled[3], .{ .temperature = 0.7, .top_p = 0.9, .top_k = 40 } }) |sp| {
            for (gens[0..n], 0..) |*g, i| {
                params[i] = sp;
                params[i].suppress_mask = g.sampling.suppress_mask;
                params[i].draw_root = i + 1;
            }
            try sampler.sampleRows(drawn[0..n], out, params[0..n], xfm.s);
        }
    };
}

fn joinedRound(a: std.mem.Allocator, gens: []const *generate.Generator) !void {
    var opens: [8]mtp_round.MtpRoundOpen = undefined;
    var chains: [8]spec_types.MtpPreDraft = undefined;
    var open_gens: [8]*generate.Generator = undefined;
    var states: [8]mtp_round.MtpRoundState = undefined;
    var n: usize = 0;
    // A chain is this round's until `mtpRoundContinue` takes it into its state.
    var handed: usize = 0;
    var stated: usize = 0;
    defer for (chains[handed..n]) |*ch| ch.deinit(a);
    defer for (states[0..stated]) |*st| st.deinit(a);
    defer for (gens) |g| {
        g.mtp_batch_head = false;
    };
    for (gens) |g| {
        if (g.done) continue;
        g.mtp_group_cap = 0;
        g.mtp_batch_head = true;
        switch (try mtp_round.mtpRoundBegin(g, a)) {
            .done => |r| if (r) |got| a.free(got.tokens),
            .verify => |begun| {
                var st = begun;
                defer st.deinit(a);
                try mtp_round.mtpRoundVerify(g, &st);
                if (try mtp_round.mtpRoundFinish(g, a, &st)) |got| a.free(got.tokens);
            },
            .open => |o| {
                opens[n] = o;
                chains[n] = o.chain;
                open_gens[n] = g;
                n += 1;
            },
        }
    }
    if (n == 0) return;
    var depth: u32 = 1;
    for (chains[0..n]) |ch| depth = @max(depth, ch.m);
    try mtp_round.mtpChainBuildBatched(open_gens[0..n], chains[0..n], 0, depth);
    try mtp_round.mtpChainDispatchBatched(chains[0..n]);
    var ptrs: [8]*mtp_round.MtpRoundState = undefined;
    for (0..n) |i| {
        opens[i].chain = chains[i];
        handed = i + 1;
        states[i] = try mtp_round.mtpRoundContinue(open_gens[i], a, opens[i]);
        ptrs[i] = &states[i];
        stated = i + 1;
    }
    try mtp_round.mtpGroupVerify(open_gens[0..n], ptrs[0..n]);
    try mtp_round.mtpGroupAccept(open_gens[0..n], ptrs[0..n]);
    for (open_gens[0..n], ptrs[0..n]) |g, st| if (try mtp_round.mtpRoundFinish(g, a, st)) |got| a.free(got.tokens);
}

fn drain(a: std.mem.Allocator, gen: *generate.Generator) !void {
    const p = gen.specParadigm();
    if (p != .none) {
        while (try spec_dispatch.soloStep(p, gen, a)) |r| a.free(r.tokens);
    } else {
        while (try gen.next(a)) |_| {}
    }
}

/// Appends every narrow chunk width `1..narrow_max` onto `xfm`'s live cache state (already past `longest` tokens).
fn narrowAfterOn(xfm: *Trunk, ids: []const u32) !void {
    var ctx = xfm.defaultCtx();
    var row: [narrow_max]i32 = undefined;
    for (&row, 0..) |*t, i| t.* = @intCast(ids[i % ids.len]);
    for (1..narrow_max + 1) |n| {
        const shape = [2]c_int{ 1, @intCast(n) };
        const in = try generate.idsArray(xfm, &row, &shape);
        defer _ = mlx.mlx_array_free(in);
        const logits = try xfm.forwardWith(&ctx, in);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
    }
}

/// Dry-discovers Metal pipelines for architectures providing `warmDryPipelines`; returns false otherwise.
fn archWarmDryPipelines(xfm: *Trunk, chunk: u32, beside: u32) !bool {
    const f = @import("arch/vtable.zig").get(xfm.arch).runtime.warm_dry_pipelines orelse return false;
    return f(xfm.toOpaque(), chunk, beside).unwrap();
}

/// Output logit dtypes emitted by `xfm`'s architecture forward path, preserving sample-arena sizing contracts.
fn warmLogitsDtypes(xfm: *const Trunk) []const mlx.mlx_dtype {
    return @import("arch/handle.zig").warmLogitsDtypes(xfm.arch);
}

fn warmSlice3d(src: mlx.mlx_array, start_row: c_int, stop_row: c_int, vocab: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const start = [_]c_int{ 0, start_row, 0 };
    const stop = [_]c_int{ 1, stop_row, vocab };
    const strides = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, src, &start, 3, &stop, 3, &strides, 3, s));
    return out;
}

fn warmSampleStepOnce(a: std.mem.Allocator, xfm: *Trunk, s: mlx.mlx_stream, logits: mlx.mlx_array, sp: sampler.SamplingParams, seen: []const u32, grammar: ?[]const bool) !void {
    const arch_cooler = @import("arch/handle.zig");
    const st: sampler.Step = .{ .logits = logits, .sampling = sp, .generated = seen, .grammar = grammar };
    const run = try arch_cooler.beginSample(xfm, st.mix());
    const lazy = sampler.sampleStep(a, st, s) catch |e| {
        run.fail();
        return e;
    };
    const kept = try run.token(lazy);
    defer _ = mlx.mlx_array_free(kept);
    try mlx.check(mlx.mlx_array_eval(kept));
}

fn warmSampleSyncOnce(xfm: *Trunk, s: mlx.mlx_stream, logits: mlx.mlx_array, sp: sampler.SamplingParams, seen: []const u32) !void {
    const arch_cooler = @import("arch/handle.zig");
    const run = try arch_cooler.beginSample(xfm, sampler.syncMix(sp, seen));
    _ = sampler.sampleToken(logits, sp, seen, s) catch |e| {
        run.fail();
        return e;
    };
    try run.end();
}

fn warmSampleSeq2(a: std.mem.Allocator, s: mlx.mlx_stream, logits2: mlx.mlx_array, sp: sampler.SamplingParams, seen: []const u32) !void {
    const wp = mlx.engine.widePhase();
    defer wp.end();
    const host = mlx.engine.enter(s);
    defer host.end();
    const lazy = try sampler.sampleStep(a, .{ .logits = logits2, .sampling = sp, .generated = seen }, s);
    defer _ = mlx.mlx_array_free(lazy);
    try mlx.check(mlx.mlx_array_eval(lazy));
    _ = try sampler.sampleToken(logits2, sp, seen, s);
}

fn warmVerdictOnce(s: mlx.mlx_stream, xfm: *Trunk, logits_r: mlx.mlx_array, row_ids: mlx.mlx_array, committed: ?mlx.mlx_array, row_masks: ?[]const bool, sp: sampler.SamplingParams, rows: usize, vocab: usize) !void {
    const seen_penalty = @import("seen_penalty.zig");
    const arch_cooler = @import("arch/handle.zig");
    var mix: sampler.Mix = .{
        .entry = .verdict,
        .rows = @intCast(rows),
        .suppress = sp.suppress_mask != null,
        .greedy = sampler.isGreedyTemperature(sp.temperature),
        .grammar = row_masks != null,
    };
    if (committed != null and sampler.penaltyActive(sp)) mix.penalties(sampler.penaltiesOf(sp));
    const run = try arch_cooler.beginSample(xfm, mix);
    var succeeded = false;
    errdefer if (!succeeded) run.fail();
    {
        var held: [2]mlx.mlx_array = @splat(mlx.mlx_array_new());
        var n_held: usize = 0;
        defer for (held[0..n_held]) |h| {
            _ = mlx.mlx_array_free(h);
        };
        var cur = logits_r;
        if (committed) |comm| if (sampler.penaltyActive(sp)) {
            held[n_held] = mlx.mlx_array_new();
            n_held += 1;
            try seen_penalty.shiftRows(&held[n_held - 1], cur, row_ids, comm, sampler.penaltiesOf(sp), s);
            cur = held[n_held - 1];
        };
        if (row_masks) |rm| {
            held[n_held] = mlx.mlx_array_new();
            n_held += 1;
            try sampler.applyRowMasks(&held[n_held - 1], cur, rm, rows, vocab, s);
            cur = held[n_held - 1];
        }
        if (mix.greedy) {
            var argm = try spec_types.verifyArgmax(cur, sp.suppress_mask, s);
            defer argm.deinit();
            try mlx.check(mlx.mlx_array_eval(argm.lazy()));
        } else if (mlx.engine.isStream(s)) {
            const draws = try sampler.verifyDraws(cur, @intCast(rows - 1), sp, s);
            defer _ = mlx.mlx_array_free(draws);
            try mlx.check(mlx.mlx_array_eval(draws));
        } else {
            const probs = try sampler.probsAllPositions(cur, sp, s);
            defer _ = mlx.mlx_array_free(probs);
            try mlx.check(mlx.mlx_array_eval(probs));
        }
    }
    succeeded = true;
    try run.end();
}

fn warmGlueShiftOnce(xfm: *Trunk, s: mlx.mlx_stream, logits_r: mlx.mlx_array, row_ids: mlx.mlx_array, committed: mlx.mlx_array, rows: usize, sp: sampler.SamplingParams) !void {
    const seen_penalty = @import("seen_penalty.zig");
    const arch_cooler = @import("arch/handle.zig");
    const glue = try arch_cooler.beginGlue(xfm);
    errdefer glue.abort();
    var shifted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shifted);
    try seen_penalty.shiftRows(&shifted, logits_r, row_ids, committed, sampler.penaltiesOf(sp), s);
    try glue.keep(&shifted);
    var argm: spec_types.CommittedArgmax = .{};
    defer argm.deinit();
    var draws: mlx.mlx_array = .{ .ctx = null };
    defer if (draws.ctx != null) {
        _ = mlx.mlx_array_free(draws);
    };
    var probs: mlx.mlx_array = .{ .ctx = null };
    defer if (probs.ctx != null) {
        _ = mlx.mlx_array_free(probs);
    };
    if (sampler.isGreedyTemperature(sp.temperature)) {
        argm = try spec_types.verifyArgmax(shifted, sp.suppress_mask, s);
        if (argm.present()) try glue.keep(&argm.arr);
        try glue.end();
        try mlx.check(mlx.mlx_array_eval(argm.lazy()));
    } else if (mlx.engine.isStream(s)) {
        draws = try sampler.verifyDraws(shifted, @intCast(rows - 1), sp, s);
        try glue.keep(&draws);
        try glue.end();
        try mlx.check(mlx.mlx_array_eval(draws));
    } else {
        probs = try sampler.probsAllPositions(shifted, sp, s);
        try glue.keep(&probs);
        try glue.end();
        try mlx.check(mlx.mlx_array_eval(probs));
    }
}

fn warmGlueVerdict(xfm: *Trunk, s: mlx.mlx_stream, logits_r: mlx.mlx_array, row_ids: mlx.mlx_array, row_ids_i64: ?mlx.mlx_array, committed: mlx.mlx_array, rows: usize, filter_list: []const sampler.SamplingParams, pen_list: []const sampler.SamplingParams) !void {
    const arch_cooler = @import("arch/handle.zig");
    {
        const glue = try arch_cooler.beginGlue(xfm);
        errdefer glue.abort();
        var argm = try spec_types.verifyArgmax(logits_r, xfm.suppress_mask, s);
        defer argm.deinit();
        if (argm.present()) try glue.keep(&argm.arr);
        try glue.end();
        try mlx.check(mlx.mlx_array_eval(argm.lazy()));
    }
    if (mlx.engine.isStream(s)) {
        const glue = try arch_cooler.beginGlue(xfm);
        errdefer glue.abort();
        var sp = sampled[3];
        sp.suppress_mask = xfm.suppress_mask;
        sp.draw_root = 1;
        var draws = try sampler.verifyDraws(logits_r, @intCast(rows - 1), sp, s);
        defer _ = mlx.mlx_array_free(draws);
        try glue.keep(&draws);
        try glue.end();
        try mlx.check(mlx.mlx_array_eval(draws));
    }
    for (filter_list) |sp| {
        {
            const glue = try arch_cooler.beginGlue(xfm);
            errdefer glue.abort();
            var probs = try sampler.probsAllPositions(logits_r, sp, s);
            defer _ = mlx.mlx_array_free(probs);
            try glue.keep(&probs);
            try glue.end();
            try mlx.check(mlx.mlx_array_eval(probs));
        }
        {
            const glue = try arch_cooler.beginGlue(xfm);
            errdefer glue.abort();
            var last_p = try sampler.probsAtLastPos(logits_r, sp, s);
            defer _ = mlx.mlx_array_free(last_p);
            try glue.keep(&last_p);
            try glue.end();
            try mlx.check(mlx.mlx_array_eval(last_p));
        }
    }
    for (pen_list) |sp| {
        try warmGlueShiftOnce(xfm, s, logits_r, row_ids, committed, rows, sp);
        // Concatenating i32 target token with u32 sampled/argmax draft tokens yields i64 `verify_input`.
        if (row_ids_i64) |ids64| {
            try warmGlueShiftOnce(xfm, s, logits_r, ids64, committed, rows, sp);
        }
    }
}

/// Directly exercises every sampler, filter, penalty, grammar mask, and verify-verdict kernel over synthetic
/// logits in the architecture's native output dtype(s) instead of running full multi-step text requests.
pub fn warmSamplerPipelines(a: std.mem.Allocator, xfm: *Trunk, spec: Spec) !void {
    const seen_penalty = @import("seen_penalty.zig");
    const sampler_draw = @import("sampler_draw.zig");
    const s = xfm.outStream();
    const vocab = xfm.config.vocab_size;
    if (vocab == 0) return;
    const vocab_c: c_int = @intCast(vocab);

    const has_draft = spec.drafter != null or spec.drafter_on;
    const raw_max = mtp_policy.mtpVerifyDraftsMax(&xfm.config) + 1;
    const max_v_rows: usize = if (has_draft) @max(@as(usize, 2), @min(@max(raw_max, if (spec.drafter_on) @as(usize, 8) else 2), sampler_draw.max_rows)) else 2;

    var seen_ids: [4]u32 = .{ 1, 2, 2, 7 };
    for (&seen_ids, 0..) |*id, i| id.* = @intCast((i + 1) % vocab);

    const grammar = try a.alloc(bool, vocab);
    defer a.free(grammar);
    @memset(grammar, true);
    grammar[0] = false;

    const row_masks: ?[]bool = if (spec.drafter_on) blk: {
        const rm = try a.alloc(bool, max_v_rows * vocab);
        @memset(rm, true);
        rm[0] = false;
        break :blk rm;
    } else null;
    defer if (row_masks) |rm| a.free(rm);

    const sp_templates = [_]sampler.SamplingParams{
        .{ .temperature = 0 },
        sampled[0],
        sampled[1],
        sampled[2],
        sampled[3],
        .{ .temperature = 0.7, .min_p = 0.05 },
        .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05 },
        .{ .temperature = 1.0, .top_k = 40, .top_p = 0.9 },
        penalized[0],
        penalized[1],
        penalized[2],
    };
    var sp_list: [sp_templates.len]sampler.SamplingParams = undefined;
    for (sp_templates, &sp_list) |src, *dst| {
        dst.* = src;
        dst.suppress_mask = xfm.suppress_mask;
        dst.draw_root = 1;
    }

    for (warmLogitsDtypes(xfm)) |dt| {
        var logits_block = mlx.mlx_array_new();
        defer if (logits_block.ctx != null) {
            _ = mlx.mlx_array_free(logits_block);
        };
        var logits_1 = mlx.mlx_array_new();
        defer if (logits_1.ctx != null) {
            _ = mlx.mlx_array_free(logits_1);
        };
        var logits_2 = mlx.mlx_array_new();
        defer if (logits_2.ctx != null) {
            _ = mlx.mlx_array_free(logits_2);
        };
        var committed = mlx.mlx_array_new();
        defer if (committed.ctx != null) {
            _ = mlx.mlx_array_free(committed);
        };
        {
            const wp = mlx.engine.widePhase();
            defer wp.end();
            const host = mlx.engine.enter(s);
            defer host.end();
            try mlx.check(mlx.mlx_zeros(&logits_block, &[_]c_int{ 1, @intCast(max_v_rows), vocab_c }, 3, dt, s));
            try mlx.check(mlx.mlx_array_eval(logits_block));
            logits_1 = try warmSlice3d(logits_block, 0, 1, vocab_c, s);
            logits_2 = try warmSlice3d(logits_block, 0, 2, vocab_c, s);
            committed = try seen_penalty.buildCounts(a, &seen_ids, vocab);
        }

        for (sp_list) |sp| {
            try warmSampleStepOnce(a, xfm, s, logits_1, sp, &seen_ids, null);
            try warmSampleSyncOnce(xfm, s, logits_1, sp, &seen_ids);
        }
        // Grammar mask on greedy, filtered sampled, repeat-only, and full-penalized steps.
        for ([_]sampler.SamplingParams{ sp_list[0], sp_list[4], sp_list[8], sp_list[10] }) |sp| {
            try warmSampleStepOnce(a, xfm, s, logits_1, sp, &seen_ids, grammar);
        }
        // Multi-row seq_len > 1 slice branches in sampleStep / sampleToken.
        for ([_]sampler.SamplingParams{ sp_list[0], sp_list[4], sp_list[8], sp_list[9], sp_list[10] }) |sp| {
            try warmSampleSeq2(a, s, logits_2, sp, &seen_ids);
        }

        if (vtHasRowsForward(xfm)) {
            const wp = mlx.engine.widePhase();
            defer wp.end();
            const host = mlx.engine.enter(s);
            defer host.end();
            const most = @min(vtCoolerRows(&xfm.config), trunk_mod.MAX_BATCH_ROWS);
            const conc_lim = @min(@as(usize, xfm.config.max_concurrent), trunk_mod.MAX_BATCH_ROWS);
            const row_lim: usize = if (warmJoinedNeeded(&xfm.config)) @max(@max(most, conc_lim), 2) else 2;
            var row_logits: [trunk_mod.MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            @memset(row_logits[0..row_lim], logits_1);
            var drawn: [trunk_mod.MAX_BATCH_ROWS]i32 = undefined;
            var row_sp: [trunk_mod.MAX_BATCH_ROWS]sampler.SamplingParams = undefined;
            const joined_sps = [_]sampler.SamplingParams{
                .{ .temperature = 0 },
                sampled[3],
                .{ .temperature = 0.7, .top_p = 0.9, .top_k = 40 },
            };
            for (2..row_lim + 1) |n| {
                for (joined_sps) |base_sp| {
                    for (row_sp[0..n], 0..) |*dst, i| {
                        dst.* = base_sp;
                        dst.suppress_mask = xfm.suppress_mask;
                        dst.draw_root = i + 1;
                    }
                    try sampler.sampleRows(drawn[0..n], row_logits[0..n], row_sp[0..n], s);
                }
                if (n == 2 or n == @min(row_lim, sampler_draw.max_rows)) {
                    for ([_]?u64{ 1, null }) |seed| {
                        for (row_sp[0..n], 0..) |*dst, i| {
                            dst.* = .{ .temperature = 0.7, .min_p = 0.05, .seed = seed, .suppress_mask = xfm.suppress_mask, .draw_root = i + 1 };
                        }
                        try sampler.sampleRows(drawn[0..n], row_logits[0..n], row_sp[0..n], s);
                    }
                }
            }
        }

        if (!has_draft) continue;
        // Exercise `probsAtLastPos` (`seq_len == 1`), `logitsStepProposal`, `argmaxStepProposal`, and
        // 1-row plain-rider `verifyDraws(..., 0, ...)` across `mtpDraftSamplingFor` and `min_p`/`temp=1.0`.
        {
            const arch_cooler = @import("arch/handle.zig");
            const draft_temp = mtp_policy.mtpDraftTempFor(&xfm.config);
            const draft_pen = mtp_policy.mtpDraftSamplingFor(sp_list[10], false, draft_temp);
            const draft_minp = mtp_policy.mtpDraftSamplingFor(sp_list[6], false, draft_temp);
            for ([_]sampler.SamplingParams{ draft_pen, draft_minp, sp_list[7] }) |dsp| {
                const glue = try arch_cooler.beginGlue(xfm);
                errdefer glue.abort();
                if (!spec.drafter_on) {
                    var prop = try sampler.logitsStepProposal(logits_1, dsp, s);
                    defer {
                        _ = mlx.mlx_array_free(prop.id);
                        _ = mlx.mlx_array_free(prop.q);
                    }
                    try glue.keep(&prop.id);
                    try glue.keep(&prop.q);
                    try glue.end();
                    try mlx.check(mlx.mlx_array_eval(prop.id));
                    try mlx.check(mlx.mlx_array_eval(prop.q));
                } else {
                    var probs = try sampler.probsAtLastPos(logits_1, dsp, s);
                    defer _ = mlx.mlx_array_free(probs);
                    try glue.keep(&probs);
                    try glue.end();
                    try mlx.check(mlx.mlx_array_eval(probs));
                }
            }
            if (!spec.drafter_on) {
                if (mlx.engine.isStream(s)) {
                    const glue = try arch_cooler.beginGlue(xfm);
                    errdefer glue.abort();
                    var rider_sp = sampled[3];
                    rider_sp.suppress_mask = xfm.suppress_mask;
                    rider_sp.draw_root = 1;
                    var draws1 = try sampler.verifyDraws(logits_1, 0, rider_sp, s);
                    defer _ = mlx.mlx_array_free(draws1);
                    try glue.keep(&draws1);
                    try glue.end();
                    try mlx.check(mlx.mlx_array_eval(draws1));
                }
                {
                    const glue = try arch_cooler.beginGlue(xfm);
                    errdefer glue.abort();
                    var amax_in = mlx.mlx_array_new();
                    var amax_owned = true;
                    errdefer if (amax_owned) {
                        _ = mlx.mlx_array_free(amax_in);
                    };
                    try mlx.check(mlx.mlx_zeros(&amax_in, &[_]c_int{ 1, 1 }, 2, .uint32, s));
                    amax_owned = false; // `argmaxStepProposal` consumes `amax_in`.
                    var prop = try sampler.argmaxStepProposal(amax_in, vocab_c, s);
                    defer {
                        _ = mlx.mlx_array_free(prop.id);
                        _ = mlx.mlx_array_free(prop.q);
                    }
                    try glue.keep(&prop.id);
                    try glue.keep(&prop.q);
                    try glue.end();
                    try mlx.check(mlx.mlx_array_eval(prop.id));
                    try mlx.check(mlx.mlx_array_eval(prop.q));
                }
            }
        }

        const min_v_rows: usize = if (spec.drafter_on) 1 else 2;
        for (min_v_rows..max_v_rows + 1) |rows| {
            var logits_r = mlx.mlx_array_new();
            defer if (logits_r.ctx != null) {
                _ = mlx.mlx_array_free(logits_r);
            };
            var row_ids = mlx.mlx_array_new();
            defer if (row_ids.ctx != null) {
                _ = mlx.mlx_array_free(row_ids);
            };
            var row_ids_i64 = mlx.mlx_array_new();
            defer if (row_ids_i64.ctx != null) {
                _ = mlx.mlx_array_free(row_ids_i64);
            };
            var row_ids_buf: [sampler_draw.max_rows]i32 = undefined;
            var row_ids_i64_buf: [sampler_draw.max_rows]i64 = undefined;
            for (row_ids_buf[0..rows], row_ids_i64_buf[0..rows], 0..) |*dst, *dst64, idx| {
                dst.* = @intCast((idx + 1) % vocab);
                dst64.* = dst.*;
            }
            {
                const wp = mlx.engine.widePhase();
                defer wp.end();
                const host = mlx.engine.enter(s);
                defer host.end();
                logits_r = try warmSlice3d(logits_block, 0, @intCast(rows), vocab_c, s);
                row_ids = try mlx.newData(&row_ids_buf, &[_]c_int{ 1, @intCast(rows) }, .int32);
                if (!spec.drafter_on) {
                    row_ids_i64 = try mlx.newData(&row_ids_i64_buf, &[_]c_int{ 1, @intCast(rows) }, .int64);
                }
            }

            if (spec.drafter_on) {
                try warmVerdictOnce(s, xfm, logits_r, row_ids, null, null, sp_list[0], rows, vocab);
                const is_edge = rows == 1 or rows == 2 or rows == max_v_rows;
                const filter_slice = if (!mlx.engine.isStream(s) and is_edge) sp_list[1..8] else sp_list[4..5];
                for (filter_slice) |flt_sp| {
                    try warmVerdictOnce(s, xfm, logits_r, row_ids, null, null, flt_sp, rows, vocab);
                }
                for (sp_list[8..11]) |pen_sp| {
                    try warmVerdictOnce(s, xfm, logits_r, row_ids, committed, null, pen_sp, rows, vocab);
                }
                if (is_edge) {
                    const rm = row_masks.?[0 .. rows * vocab];
                    try warmVerdictOnce(s, xfm, logits_r, row_ids, null, rm, sp_list[0], rows, vocab);
                    try warmVerdictOnce(s, xfm, logits_r, row_ids, committed, rm, sp_list[10], rows, vocab);
                }
            } else {
                const is_edge = rows == 2 or rows == max_v_rows;
                const filter_slice = if (is_edge) sp_list[1..8] else sp_list[4..5];
                const pen_slice = if (is_edge) sp_list[8..11] else sp_list[10..11];
                try warmGlueVerdict(
                    xfm,
                    s,
                    logits_r,
                    row_ids,
                    if (row_ids_i64.ctx != null) row_ids_i64 else null,
                    committed,
                    rows,
                    filter_slice,
                    pen_slice,
                );
            }
        }
    }
}

/// What a prompt restored from the prefix cache past a sparse indexer's budget reads that no cold chunk does (the
/// cached keys in their stored form), made over the keys `narrowAfterOn` left in the cache, by the arch that has it.
fn archWarmPackedGather(xfm: *Trunk) !void {
    if (@import("arch/vtable.zig").get(xfm.arch).runtime.warm_packed_gather) |f| try f(xfm.toOpaque()).unwrap();
}

const Spec = struct {
    drafter: ?generate.MtpHeadRef = null,
    drafter_on: bool = false,
    /// The prefill chunk the warm's widest fits (`warmChunkAdmitted`).
    chunk: usize = 0,
};

/// One request of `n` tokens, its rounds taken as the scheduler takes them; `stride` its prompt's checkpoint stride.
fn request(io: std.Io, a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, spec: Spec, sampling: sampler.SamplingParams, n: u32, stride: u32) !void {
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, ids, n, sampling, &.{}, .{
        .mtp = spec.drafter,
        .mtp_enabled = spec.drafter != null,
        .model_has_mtp = spec.drafter != null,
        .drafter_enabled = spec.drafter_on,
        .skip_lazy_preforward = spec.drafter == null and !spec.drafter_on,
        .ssm_checkpoint_stride = stride,
        .pinned_prefill_chunk = spec.chunk,
        .grouped_prefill = false,
        // The load's acceptance rule and tail, as the scheduler hands every request: each is its own graph.
    });
    defer gen.deinit(a);
    try drain(a, &gen);
}

test "the [warm] line names a declared limit's unplanned bytes once" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    var buf: [160]u8 = undefined;
    const slack = underDeclaredLimit(&buf, 300 * mib, 512 * mib, 0, 0);
    try t.expectEqualStrings("iogpu.wired_limit_mb=300 less the 512 MB slack", slack);
    const floor = underDeclaredLimit(&buf, 2_048 * mib, 2_112 * mib, 1 << 30, 1_600 * mib);
    try t.expectEqualStrings("iogpu.wired_limit_mb=2048 less the 2112 MB the GPU memory other processes hold, plus 512 MB, keeps unplanned", floor);
    const margin = underDeclaredLimit(&buf, 120_000 * mib, 8 << 30, 8 << 30, 0);
    try t.expectEqualStrings("iogpu.wired_limit_mb=120000 less the 8192 MB --wired-margin-gib keeps unplanned", margin);
}

test "the [warm] line never names less unplanned than a declared limit keeps" {
    const mib: u64 = 1 << 20;
    var buf: [160]u8 = undefined;
    const over = underDeclaredLimit(&buf, 512 * mib, 512 * mib + 1, 0, 0);
    try std.testing.expectEqualStrings("iogpu.wired_limit_mb=512 less the 513 MB slack", over);
}

test "cooler warm: stage tracker computes per-stage deltas and formats concise summary" {
    const gib: u64 = 1024 * 1024 * 1024;
    var tr: StageTracker = .{
        .lap = @import("io_util.zig").Stopwatch.init(std.testing.io),
        .prev_ms = 0,
        .prev_pipes = 10,
        .prev_fwds = 2,
        .prev_ssd_bytes = gib,
    };
    tr.recordSample("narrow", 400, 55, 19, gib);
    tr.recordSample("empty", 400, 55, 19, gib);
    tr.recordSample("longest", 2400, 70, 25, gib + 5 * gib / 2);
    tr.recordSample("packed_gather", 2450, 72, 25, gib + 5 * gib / 2);
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "narrow=400ms(45p,17f) longest=2000ms(15p,6f,2.50GB) packed_gather=50ms(2p)",
        tr.format(&buf),
    );
}

test "cooler warm: arch_cooler.warmLogitsDtypes returns exact model logit dtypes per architecture" {
    const t = std.testing;
    const registry = @import("arch/meta.zig");
    const arch_cooler = @import("arch/handle.zig");
    const cases = [_]struct { model_type: []const u8, dtypes: []const mlx.mlx_dtype }{
        .{ .model_type = "deepseek_v41", .dtypes = &.{.float32} },
        .{ .model_type = "qwen4_exp", .dtypes = &.{.bfloat16} },
    };
    for (cases) |c| {
        if (registry.ofModelType(c.model_type)) |tag| {
            try t.expectEqualSlices(mlx.mlx_dtype, c.dtypes, arch_cooler.warmLogitsDtypes(tag));
            var xfm = @import("test_support.zig").testTrunk(c.model_type);
            xfm.arch = tag;
            try t.expectEqualSlices(mlx.mlx_dtype, c.dtypes, warmLogitsDtypes(&xfm));
        }
    }
}

test "cooler warm: archWarmDryPipelines returns false on trunks without dry warm hook" {
    const t = std.testing;
    const registry = @import("arch/meta.zig");
    for ([_][]const u8{ "qwen4_exp", "deepseek_v41", "mistral5" }) |model_type| {
        if (registry.ofModelType(model_type)) |tag| {
            var xfm = @import("test_support.zig").testTrunk(model_type);
            xfm.arch = tag;
            try t.expectEqual(false, try archWarmDryPipelines(&xfm, 512, 0));
        }
    }
}

test "cooler warm: warmSamplerPipelines and warmGlueVerdict exercise greedy, filtered, penalized, grammar, and 9-row verdict paths cleanly on CPU, MLX GPU, and engine streams" {
    const t = std.testing;
    const registry = @import("arch/meta.zig");
    const sampler_draw = @import("sampler_draw.zig");
    const seen_penalty = @import("seen_penalty.zig");
    const tag = registry.ofModelType("deepseek_v41") orelse return;
    const q_tag = registry.ofModelType("qwen4_exp") orelse return;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    var mask_host: [64]bool = @splat(false);
    mask_host[0] = true;
    const mask_arr = try mlx.newData(&mask_host, &.{64}, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);

    var xfm = @import("test_support.zig").testTrunk("deepseek_v41");
    xfm.arch = tag;
    xfm.allocator = t.allocator;
    xfm.config.vocab_size = 64;
    xfm.s = cpu;
    xfm.suppress_mask = mask_arr;
    try warmSamplerPipelines(t.allocator, &xfm, .{ .drafter_on = true, .chunk = 64 });
    try warmSamplerPipelines(t.allocator, &xfm, .{ .drafter_on = false, .chunk = 64 });

    var xfm9 = @import("test_support.zig").testTrunk("qwen4_exp");
    xfm9.arch = q_tag;
    xfm9.allocator = t.allocator;
    xfm9.config.vocab_size = 64;
    xfm9.s = cpu;
    xfm9.suppress_mask = mask_arr;
    try t.expectEqual(@as(u32, 8), mtp_policy.mtpVerifyDraftsMax(&xfm9.config));
    const draft9: ?generate.MtpHeadRef = if (comptime generate.MtpHeadRef.has("qwen4")) generate.MtpHeadRef.ofName("qwen4", &xfm9) else null;
    if (draft9 != null) try warmSamplerPipelines(t.allocator, &xfm9, .{ .drafter = draft9, .drafter_on = false, .chunk = 64 });

    try mlx.requireGpu();
    var flt = [_]sampler.SamplingParams{ sampled[0], sampled[3], .{ .temperature = 0.7, .min_p = 0.05 } };
    for (&flt) |*sp| {
        sp.suppress_mask = mask_arr;
        sp.draw_root = 1;
    }
    var pens = penalized;
    for (&pens) |*sp| {
        sp.suppress_mask = mask_arr;
        sp.draw_root = 1;
    }

    // Non-engine MLX GPU stream.
    const gpu = mlx.gpuStream();
    xfm.s = gpu;
    xfm9.s = gpu;
    try warmSamplerPipelines(t.allocator, &xfm, .{ .drafter_on = true, .chunk = 64 });
    if (draft9 != null) try warmSamplerPipelines(t.allocator, &xfm9, .{ .drafter = draft9, .drafter_on = false, .chunk = 64 });
    {
        var logits_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_r);
        try mlx.check(mlx.mlx_zeros(&logits_r, &[_]c_int{ 1, 9, 64 }, 3, .bfloat16, gpu));
        try mlx.check(mlx.mlx_array_eval(logits_r));
        const row_ids_buf = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const row_ids = try mlx.newData(&row_ids_buf, &[_]c_int{ 1, 9 }, .int32);
        defer _ = mlx.mlx_array_free(row_ids);
        const row_ids_i64_buf = [_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const row_ids_i64 = try mlx.newData(&row_ids_i64_buf, &[_]c_int{ 1, 9 }, .int64);
        defer _ = mlx.mlx_array_free(row_ids_i64);
        const committed = try seen_penalty.buildCounts(t.allocator, &.{ 1, 2, 2 }, 64);
        defer _ = mlx.mlx_array_free(committed);
        try warmGlueVerdict(&xfm, gpu, logits_r, row_ids, row_ids_i64, committed, 9, &flt, &pens);
    }

    // Engine GPU stream (e.g., dsv41 / qwen4) after settling `sampler_draw`.
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    defer sampler_draw.ladderForTest(std.math.maxInt(usize));
    const eng = mlx.engine.stream();
    try sampler_draw.settle(64, .float32, eng);
    try sampler_draw.settle(64, .bfloat16, eng);
    xfm.s = eng;
    xfm9.s = eng;
    {
        const wp = mlx.engine.widePhase();
        defer wp.end();
        const host = mlx.engine.enter(eng);
        defer host.end();
        const mask_eng = try mlx.newData(&mask_host, &.{64}, .bool_);
        defer _ = mlx.mlx_array_free(mask_eng);
        xfm.suppress_mask = mask_eng;
        xfm9.suppress_mask = mask_eng;
        for (&flt) |*sp| sp.suppress_mask = mask_eng;
        for (&pens) |*sp| sp.suppress_mask = mask_eng;
        try warmSamplerPipelines(t.allocator, &xfm, .{ .drafter_on = true, .chunk = 64 });
        if (draft9 != null) try warmSamplerPipelines(t.allocator, &xfm9, .{ .drafter = draft9, .drafter_on = false, .chunk = 64 });
        var logits_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_r);
        try mlx.check(mlx.mlx_zeros(&logits_r, &[_]c_int{ 1, 9, 64 }, 3, .float32, eng));
        try mlx.check(mlx.mlx_array_eval(logits_r));
        const row_ids_buf = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const row_ids = try mlx.newData(&row_ids_buf, &[_]c_int{ 1, 9 }, .int32);
        defer _ = mlx.mlx_array_free(row_ids);
        const row_ids_i64_buf = [_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const row_ids_i64 = try mlx.newData(&row_ids_i64_buf, &[_]c_int{ 1, 9 }, .int64);
        defer _ = mlx.mlx_array_free(row_ids_i64);
        const committed = try seen_penalty.buildCounts(t.allocator, &.{ 1, 2, 2 }, 64);
        defer _ = mlx.mlx_array_free(committed);
        try warmGlueVerdict(&xfm, eng, logits_r, row_ids, row_ids_i64, committed, 9, &flt, &pens);
    }
}

test "cooler warm: warmMarker ignores expert cache/SSD budgets and gates joined/image stages on max_concurrent/keeps_tower" {
    const t = std.testing;
    const kv = trunk_mod.KVQuantConfig.dense;
    const scope: [16]u8 = @splat('7');

    var base: @import("model.zig").ModelConfig = .{
        .model_type = "qwen4_exp",
        .vocab_size = 152064,
        .max_concurrent = 1,
        .keeps_tower = false,
        .image_token_id = 151655,
        .mrope_section = .{ 16, 24, 24 },
        .expert_streaming = true,
        .expert_cache_bytes = 4 << 30,
        .expert_ssd_budget_bytes = 10 << 30,
    };
    try t.expect(!warmJoinedNeeded(&base));
    try t.expect(!warmImageNeeded(&base));
    try t.expect(!warmSpliceNeeded(&base));

    const m0 = warmMarker(scope, &base, null, 2048, 2048, 2048, kv, false);

    // Changing expert cache / SSD budget must NOT invalidate `warmMarker`.
    var diff_budget = base;
    diff_budget.expert_cache_bytes = 12 << 30;
    diff_budget.expert_ssd_budget_bytes = 32 << 30;
    try t.expectEqualSlices(u8, &m0, &warmMarker(scope, &diff_budget, null, 2048, 2048, 2048, kv, false));

    // Enabling a suppression mask (`--ban-script` / reserved specials) compiles extra where-mask PSOs
    // and must distinguish `warmMarker` so a prior unmasked warm never skips `warmServed`.
    try t.expect(!std.mem.eql(u8, &m0, &warmMarker(scope, &base, null, 2048, 2048, 2048, kv, true)));

    // Enabling concurrency (>1) enables joined warm stages and distinguishes the marker.
    var conc = base;
    conc.max_concurrent = 4;
    try t.expect(warmJoinedNeeded(&conc));
    try t.expect(!std.mem.eql(u8, &m0, &warmMarker(scope, &conc, null, 2048, 2048, 2048, kv, false)));

    // Enabling vision tower (`keeps_tower = true`) enables image/splice stages and distinguishes the marker.
    var vis = base;
    vis.keeps_tower = true;
    try t.expect(warmImageNeeded(&vis));
    try t.expect(warmSpliceNeeded(&vis));
    try t.expect(!std.mem.eql(u8, &m0, &warmMarker(scope, &vis, null, 2048, 2048, 2048, kv, false)));
}

test "cooler warm: warmCheckpointStride and warmMarker follow launchCheckpointStride when prefix caches are off" {
    const t = std.testing;
    const server_state = @import("runtime_state.zig");
    const saved_stride = server_state.shared().ssm_checkpoint_stride;
    defer server_state.shared().ssm_checkpoint_stride = saved_stride;
    server_state.shared().ssm_checkpoint_stride = 8192;

    const kv = trunk_mod.KVQuantConfig.dense;
    const scope: [16]u8 = @splat('9');

    var base: @import("model.zig").ModelConfig = .{
        .model_type = "qwen4_moe",
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .gdn_state_f32 = true,
        .prefix_cache = .{
            .stamped = true,
            .plan = .{
                .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
                .ram = .{ .enabled = false, .bytes = 0, .source = .flag },
            },
        },
    };

    // Both tiers off: warm must pass stride 0 even when raw `server_state.ssm_checkpoint_stride > 0`.
    try t.expectEqual(@as(u32, 0), warmCheckpointStride(&base));
    const m_off = warmMarker(scope, &base, null, 4096, 4096, 4097, kv, false);

    // Changing raw `ssm_checkpoint_stride` while both tiers are off must not move the stride or marker.
    server_state.shared().ssm_checkpoint_stride = 4096;
    try t.expectEqual(@as(u32, 0), warmCheckpointStride(&base));
    try t.expectEqualSlices(u8, &m_off, &warmMarker(scope, &base, null, 4096, 4096, 4097, kv, false));
    server_state.shared().ssm_checkpoint_stride = 8192;

    // Disk declined with RAM off also resolves to stride 0.
    var declined = base;
    declined.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    declined.prefix_cache.disk_declined = true;
    try t.expectEqual(@as(u32, 0), warmCheckpointStride(&declined));

    // Enabling RAM or disk tier restores the launch checkpoint stride and distinguishes `warmMarker`.
    var ram_on = base;
    ram_on.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 2 << 30, .source = .flag };
    try t.expectEqual(@as(u32, 8192), warmCheckpointStride(&ram_on));
    try t.expect(!std.mem.eql(u8, &m_off, &warmMarker(scope, &ram_on, null, 4096, 4096, 4097, kv, false)));

    var disk_on = base;
    disk_on.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    try t.expectEqual(@as(u32, 8192), warmCheckpointStride(&disk_on));
    try t.expect(!std.mem.eql(u8, &m_off, &warmMarker(scope, &disk_on, null, 4096, 4096, 4097, kv, false)));
}

test "cooler warm: every WarmMarkerKey field and MtpMarkerOpts subfield changes warmMarkerHash" {
    const t = std.testing;
    const base: WarmMarkerKey = .{
        .scope = @splat('a'),
        .rung = 4096,
        .chunk = 2048,
        .interleave_chunk = 512,
        .longest = 4097,
        .kv_scheme = .sym_i8,
        .kv_bits = 8,
        .kv_group = 16,
        .drafter_kind = .dspark,
        .verify_drafts = 4,
        .mtp_opts = .{
            .lookup_off = false,
            .context_ceiling = 32768,
            .min_depth = 1,
            .max_depth = 4,
            .lookup_max_depth = 0,
        },
        .bill = 1 << 30,
        .checkpoint_stride = 8192,
        .indexer_budget = 2048,
        .vocab = 152064,
        .image = false,
        .splice = false,
        .joined_warm = true,
        .streaming = true,
        .resident = false,
        .suppress_mask = false,
    };
    const h0 = warmMarkerHash(base);
    try t.expectEqualSlices(u8, &h0, &warmMarkerHash(base));

    inline for (@typeInfo(WarmMarkerKey).@"struct".field_names) |name| {
        var mut = base;
        const F = @FieldType(WarmMarkerKey, name);
        if (comptime F == [16]u8) {
            mut.scope[0] ^= 1;
        } else if (comptime F == bool) {
            @field(mut, name) = !@field(mut, name);
        } else if (comptime F == @FieldType(trunk_mod.KVQuantConfig, "scheme")) {
            mut.kv_scheme = .affine;
        } else if (comptime F == ?spec_types.Kind) {
            mut.drafter_kind = null;
        } else if (comptime F == ?MtpMarkerOpts) {
            mut.mtp_opts = null;
        } else {
            @field(mut, name) += 1;
        }
        try t.expect(!std.mem.eql(u8, &h0, &warmMarkerHash(mut)));
    }

    // Mutate every subfield of `MtpMarkerOpts` as well.
    inline for (@typeInfo(MtpMarkerOpts).@"struct".field_names) |sub| {
        var mut = base;
        const SF = @FieldType(MtpMarkerOpts, sub);
        if (comptime SF == bool) {
            @field(mut.mtp_opts.?, sub) = !@field(mut.mtp_opts.?, sub);
        } else {
            @field(mut.mtp_opts.?, sub) += 1;
        }
        try t.expect(!std.mem.eql(u8, &h0, &warmMarkerHash(mut)));
    }

    // `warmMarker` reads `depth_bounds.active.lookup_max` when a drafter is present so a manifest
    // warmed under `--mtp-max-depth 2` is not reused under `--mtp-max-depth 2 --mtp-lookup-max-depth 7`.
    if (comptime @import("arch/drafter.zig").Drafter.has("qwen4")) {
        const depth_bounds = @import("mtp_depth_bounds.zig");
        const saved = depth_bounds.shared().active;
        defer depth_bounds.shared().active = saved;
        const cfg: @import("model.zig").ModelConfig = .{
            .model_type = "qwen4_moe",
            .vocab_size = 248320,
            .num_hidden_layers = 40,
            .full_attention_interval = 4,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 32,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .gdn_state_f32 = true,
            .prefix_cache = .{ .stamped = true },
        };
        const kv: trunk_mod.KVQuantConfig = .dense;
        const drafter = generate.MtpHeadRef.ofName("qwen4", undefined);
        depth_bounds.shared().active = .{ .max = 2, .lookup_max = 0 };
        const m_narrow = warmMarker(base.scope, &cfg, drafter, 512, 512, 513, kv, false);
        const m_nodrafter_a = warmMarker(base.scope, &cfg, null, 512, 512, 513, kv, false);
        depth_bounds.shared().active = .{ .max = 2, .lookup_max = 7 };
        const m_wide = warmMarker(base.scope, &cfg, drafter, 512, 512, 513, kv, false);
        const m_nodrafter_b = warmMarker(base.scope, &cfg, null, 512, 512, 513, kv, false);
        try t.expect(!std.mem.eql(u8, &m_narrow, &m_wide));
        try t.expectEqualSlices(u8, &m_nodrafter_a, &m_nodrafter_b);
    }
}

test "cooler_warm: warmImageNeeded and warmSpliceNeeded resolve TP2 via ibv_devices when tp.size is null" {
    const t = std.testing;
    var cfg: @import("model.zig").ModelConfig = .{
        .model_type = "hy_v4_flash",
        .vocab_size = 128000,
        .has_vision = true,
        .keeps_tower = true,
        .image_token_id = 100,
        .mrope_section = .{ 16, 24, 24 },
    };
    try t.expect(warmImageNeeded(&cfg));
    try t.expect(warmSpliceNeeded(&cfg));

    cfg.tp = .{ .rank = null, .size = null, .ibv_devices = "[[null,\"rdma_en2\"],[\"rdma_en2\",null]]" };
    try t.expect(!warmImageNeeded(&cfg));
    try t.expect(!warmSpliceNeeded(&cfg));
}
