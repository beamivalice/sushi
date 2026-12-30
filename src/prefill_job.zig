//! Resumable chunked prompt prefill (`PrefillJob`) and whole-prefill convenience runners (`init`,
//! `initWithOptions`, `initPricingWidth`, `generate`). Sits above `generate.zig` and `mtp_policy.zig`
//! so prefill execution stays acyclic and `generate.zig` stays focused on `Generator` decode state.
const std = @import("std");
const mlx = @import("tensor.zig");
const gpu_mem = @import("gpu_mem.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const model_mod = @import("model.zig");
const log = @import("log.zig");
const metal = @import("metal.zig");
const timeline = @import("timeline_trace.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const io_util = @import("io_util.zig");
const mtp_mod = @import("mtp.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const arch_state = @import("arch/handle.zig");
const drafter_rows = @import("drafter_rows.zig");
const prefix_arch = @import("arch/prefix.zig");
const arch_config = @import("arch/config.zig");
const arch_cooler = @import("arch/handle.zig");
const sampler = @import("sampler.zig");
const prefill_plan = @import("prefill_plan.zig");
const macro_math = @import("macro_prefill_math.zig");
const mtp_plan = @import("mtp_plan.zig");
const mtp_policy = @import("mtp_policy.zig");
const drafter = @import("arch/drafter.zig");
const spec_kind = @import("spec_kind.zig");
const spec_types = @import("spec_types.zig");
const arch_vtable = @import("arch/vtable.zig");
const generate_mod = @import("generate.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("test_expect.zig").expectError;

const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const ForwardCtx = model_handle.ForwardCtx;
const SSMCheckpoint = trunk.SSMCheckpoint;
const KVCache = trunk.KVCache;
const Generator = generate_mod.Generator;
const MtpCacheRef = generate_mod.MtpCacheRef;
const TokenLogprob = generate_mod.TokenLogprob;
const GenerationResult = generate_mod.GenerationResult;
const testing = std.testing;

/// Waits for the pass that wrote `a` on the engine, leaving later passes queued; MLX evaluates its graph.
fn waitWritten(a: mlx.mlx_array) !void {
    if (mlx.engine.isOurs(a)) return mlx.engine.waitWritten(a);
    try mlx.check(mlx.mlx_array_eval(a));
}

/// What the caches give the next chunk, read where the width is asked at `kv_len` rows in (`bills.chunkGrowthBytes`
/// prices the growth from it): the KV buffers' rows, the QSA history's and the arch's own row stores' (`Room.rows`).
fn chunkRoom(xfm: *Trunk, ctx: *const ForwardCtx, config: *const model_mod.ModelConfig, kv_len: usize) !trunk.Room {
    var room = ctx.cache.roomAt(kv_len);
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    room.state_free = prefix_arch.aux.qsaPooledCapacity(ctx.ssm_entries) -| (kv_len + ratio - 1) / ratio;
    try prefix_arch.rowCaps(xfm, ctx, &room.rows);
    return room;
}

/// Effective chunk width for a single prefill step: shrinks to `cap` (`interleave_chunk`, e.g. 2048) while
/// another stream is actively decoding (`cap > 0`), and widens back to `cur_chunk` (`8192`) immediately at
/// the next chunk boundary once no decoder is active (`cap == 0`).
pub fn stepChunkWidth(cur_chunk: usize, cap: usize) usize {
    return if (cap > 0) @min(cur_chunk, cap) else cur_chunk;
}

/// Guaranteed lower bound on the next prefill chunk's row count (`ctx.ahead_min_rows`) for CED
/// architectures (`tailUnread`): bounded by both any per-chunk adaptive-width floor and any
/// interleave cap floor (`InitOptions.interleave_cap_floor`).
pub fn aheadMinRows(
    skip_unread_tails: bool,
    end: usize,
    loop_end: usize,
    ahead_end: usize,
    width_floor: usize,
    interleave_cap_floor: usize,
) usize {
    if (!skip_unread_tails or end >= loop_end) return 0;
    const eff_floor = if (interleave_cap_floor > 0) @min(width_floor, interleave_cap_floor) else width_floor;
    return @min(ahead_end - end, eff_floor);
}

/// Minimum eligible prompts for both scheduler recruitment and joint forwarding.
pub const PACKED_GROUP_MIN_ROWS: usize = 2;
/// The most packed rows that forward in one joint batch: bounded by `prefill_rows.GROUP_MAX_ROWS` (8) so Cooler's
/// pre-allocated `decode_logits_fixed` (`>= 16`) and `hidden_fixed` (`>= 16`) rings never exhaust under concurrent decode.
pub const PACKED_GROUP_MAX_ROWS: usize = @min(trunk.MAX_BATCH_ROWS, @import("prefill_rows.zig").GROUP_MAX_ROWS);
/// The most uncached tokens a prompt brings to a packed group: its whole prefill must be one joint chunk span plus
/// its snapshot-backoff tail, so the group is a short text-only prompt by construction.
pub const PACKED_GROUP_MAX_TAIL: usize = 2048;

pub fn canPackRows(n: usize) bool {
    return n >= PACKED_GROUP_MIN_ROWS;
}

/// One prompt in a packed prefill group: what it asked for (`chunk`/`tail` token spans, `cp_pos` the snapshot taken
/// between the joint forwards) and, after the joint forwards, its `PrefilledRow` of span logits/hiddens.
pub const PackedRow = struct {
    job: ?*PrefillJob = null,
    chunk: []const i32 = &.{},
    tail: []const i32 = &.{},
    cp_pos: ?usize = null,
    prefilled: model_handle.PrefilledRow = .{},
    checkpoint: ?SSMCheckpoint = null,

    pub fn canShareCheckpoint(row: *const PackedRow, write_through: bool) bool {
        // The suffix runs before the job can stage the point. Its ring writes must not mutate that point.
        return write_through and row.tail.len == 0;
    }

    /// The checkpoint taken between the joint forwards, if it is the one asked for.
    pub fn takeCheckpoint(row: *PackedRow, pos: usize) ?SSMCheckpoint {
        const cp = row.checkpoint orelse return null;
        if (cp.pos != pos) return null;
        row.checkpoint = null;
        return cp;
    }

    pub fn deinit(row: *PackedRow, allocator: std.mem.Allocator) void {
        row.prefilled.deinit();
        if (row.checkpoint) |*cp| cp.deinit(allocator);
        row.checkpoint = null;
        row.job = null;
    }
};

/// The group of short prompts the scheduler prefills together now (inference thread only). Each member's `PrefillJob`
/// arrives at its chunk loop (`PackedGroup.arrive`); the last arrival runs the joint forwards and every member then
/// reads its spans/checkpoint in place of forwarding. A request that arrives meanwhile joins from the queue (the
/// scheduler's recruit chain), up to `PACKED_GROUP_MAX_ROWS` and `max_tokens`.
pub const PackedGroup = struct {
    /// Monotonic generation stamped on open so a dying `PrefillJob` never touches a recycled group's slot.
    gen: u64 = 0,
    /// Allocator that owns checkpoints held in `rows` (never dereferences `row.job` after a member finishes).
    allocator: ?std.mem.Allocator = null,
    /// The members, in arrival order; each one's `job.ctx.prefilled` points at its row's spans.
    rows: [PACKED_GROUP_MAX_ROWS]PackedRow = @splat(.{}),
    n: usize = 0,
    /// Total chunk and tail tokens currently enrolled in this group (bounded by `max_tokens` when non-zero).
    chunk_tokens: usize = 0,
    tail_tokens: usize = 0,
    /// Maximum tokens allowed in a single joint forward (Cooler wide arena / `ids_cap`); 0 = uncapped (unit tests).
    max_tokens: usize = 0,
    /// The joint forwards ran (or the flush declined below `PACKED_GROUP_MIN_ROWS`): no further arrival joins.
    done: bool = false,
    /// The joint forwards failed; every member's arriving/peeking unit re-raises it cleanly.
    failed: ?anyerror = null,

    pub fn member(group: *const PackedGroup, job: *const PrefillJob) bool {
        for (group.rows[0..group.n]) |*row| if (row.job == job) return true;
        return false;
    }

    /// Resets the group storage for a new burst while advancing `gen` monotonically.
    pub fn resetForOpen(group: *PackedGroup, max_tokens: usize) void {
        const next_gen = group.gen +% 1;
        group.deinit();
        group.gen = if (next_gen == 0) 1 else next_gen;
        group.max_tokens = max_tokens;
    }

    /// A prefill whose chunk loop is one chunk (`chunk`, possibly empty) and its tail: the remaining members prefill
    /// now (the scheduler recruits them), then the joint forwards run (unless this arrival ended up alone), and this
    /// row's spans arm `job.ctx.prefilled`. `recruit` is the scheduler's chain hook (null = no more members).
    pub fn arrive(
        group: *PackedGroup,
        job: *PrefillJob,
        chunk: []const i32,
        tail: []const i32,
        cp_pos: ?usize,
        recruit: ?*const fn (ctx: *anyopaque) void,
        recruit_ctx: *anyopaque,
    ) !void {
        if (group.done or group.n >= PACKED_GROUP_MAX_ROWS) return;
        if (group.max_tokens > 0 and (chunk.len > group.max_tokens or tail.len > group.max_tokens or
            (group.n > 0 and (group.chunk_tokens + chunk.len > group.max_tokens or group.tail_tokens + tail.len > group.max_tokens))))
        {
            return;
        }
        if (group.allocator == null) group.allocator = job.allocator;
        const row = &group.rows[group.n];
        row.* = .{ .job = job, .chunk = chunk, .tail = tail, .cp_pos = cp_pos };
        group.n += 1;
        group.chunk_tokens += chunk.len;
        group.tail_tokens += tail.len;
        if (recruit) |r| r(recruit_ctx);
        if (!group.done) group.flush();
        if (group.failed) |e| return e;
        if (row.prefilled.n_spans > 0) job.ctx.prefilled = &row.prefilled;
    }

    /// Runs the joint forwards when at least `PACKED_GROUP_MIN_ROWS` prompts arrived; a lone arrival
    /// keeps the solo path — its spans stay empty and its own forwards run as usual.
    pub fn flush(group: *PackedGroup) void {
        group.done = true;
        if (!canPackRows(group.n)) return;
        group.joint() catch |e| {
            group.failed = e;
            if (group.allocator) |a| for (group.rows[0..group.n]) |*row| row.deinit(a);
        };
    }

    fn joint(group: *PackedGroup) !void {
        const xfm = group.rows[0].job.?.xfm;
        try group.forwardSpans(xfm, true);
        // The snapshot a chunk loop takes at its end, before the tails move the state on: evaluate all SSM + QSA
        // state arrays, then capture checkpoints.
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (group.rows[0..group.n]) |*row| if (row.cp_pos != null) if (row.job.?.ctx.ssm_entries) |es| {
            for (es) |*e| {
                if (e.initialized) @import("ssm_cache.zig").appendEvalArrays(vec, e);
            }
        };
        if (mlx.mlx_vector_array_size(vec) > 0) try mlx.check(mlx.mlx_eval(vec));
        for (group.rows[0..group.n]) |*row| if (row.cp_pos) |pos| {
            const j = row.job.?;
            row.checkpoint = try generate_mod.capturePrefillCheckpoint(j.allocator, xfm, &j.ctx, j.arch_request, pos, row.canShareCheckpoint(j.options.write_through_hook != null));
        };
        try group.forwardSpans(xfm, false);
    }

    /// One joint forward over every row's chunk (or tail) span.
    fn forwardSpans(group: *PackedGroup, xfm: *Trunk, is_chunk: bool) !void {
        var spans: [PACKED_GROUP_MAX_ROWS][]const i32 = undefined;
        var ctxs: [PACKED_GROUP_MAX_ROWS]*ForwardCtx = undefined;
        var rows: [PACKED_GROUP_MAX_ROWS]*model_handle.PrefilledRow = undefined;
        var m: usize = 0;
        var total: usize = 0;
        for (group.rows[0..group.n]) |*row| {
            const ids = if (is_chunk) row.chunk else row.tail;
            if (ids.len == 0) continue;
            spans[m] = ids;
            ctxs[m] = &row.job.?.ctx;
            rows[m] = &row.prefilled;
            m += 1;
            total += ids.len;
        }
        if (m == 0) return;
        const alloc = group.rows[0].job.?.allocator;
        const flat = try alloc.alloc(i32, total);
        defer alloc.free(flat);
        var pos: usize = 0;
        for (spans[0..m]) |ids| {
            @memcpy(flat[pos .. pos + ids.len], ids);
            pos += ids.len;
        }
        const flat_shape = [_]c_int{ 1, @intCast(total) };
        const flat_arr = try generate_mod.idsArray(xfm, flat.ptr, &flat_shape);
        defer _ = mlx.mlx_array_free(flat_arr);
        var tokens: [PACKED_GROUP_MAX_ROWS]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (tokens[0..made]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var cur: c_int = 0;
        for (spans[0..m], 0..) |ids, i| {
            const len: c_int = @intCast(ids.len);
            tokens[i] = mlx.mlx_array_new();
            made += 1;
            try mlx.check(mlx.mlx_slice(&tokens[i], flat_arr, &.{ 0, cur }, 2, &.{ 1, cur + len }, 2, &.{ 1, 1 }, 2, xfm.s));
            cur += len;
        }
        // Chunk spans are never sampled: skip lm_head so they save a projection and zero decode_logits_fixed slots.
        if (is_chunk) for (ctxs[0..m]) |c| {
            c.skip_lm_head = true;
        };
        defer if (is_chunk) for (ctxs[0..m]) |c| {
            c.skip_lm_head = false;
        };
        const vt = arch_vtable.ofModelType(xfm.config.model_type) orelse return error.PackedPrefillUnsupported;
        const f = vt.sched.forward_prefill_rows orelse return error.PackedPrefillUnsupported;
        try f(xfm.toOpaque(), tokens[0..m], ctxs[0..m], rows[0..m]).unwrap();
    }

    pub fn deinit(group: *PackedGroup) void {
        const saved_gen = group.gen;
        if (group.allocator) |a| {
            for (group.rows[0..group.n]) |*row| row.deinit(a);
        } else {
            for (group.rows[0..group.n]) |*row| {
                row.prefilled.deinit();
                row.job = null;
            }
        }
        group.* = .{ .gen = saved_gen };
    }
};

pub const VisionChunking = struct {
    vision_chunked: bool,
    default_chunk: usize,
    adapt_chunked: bool,
};

/// Resolves vision chunking and initial chunk width for `PrefillJob.init`.
/// Static-bill Cooler loads (`static_prefill_chunk != 0`) pin their arena and `idsArray` buffer at
/// `static_prefill_chunk` (matching `bills_ledger.requestPrefillPick`), so `SUSHI_VISION_CHUNKED=0`
/// cannot widen `default_chunk` to `loop_end` or disable `vision_rows_consumed` splice tracking.
pub fn resolveVisionChunking(
    has_vision: bool,
    vision_chunked_enabled: bool,
    static_prefill_chunk: u32,
    prefill_chunk: usize,
    loop_end: usize,
) VisionChunking {
    const unchunked_vision = has_vision and !vision_chunked_enabled and static_prefill_chunk == 0;
    return .{
        .vision_chunked = has_vision and !unchunked_vision,
        .default_chunk = if (unchunked_vision) loop_end else prefill_chunk,
        .adapt_chunked = !unchunked_vision,
    };
}

/// A prompt's prefill as a resumable cursor: `init` reserves and plans, each `step` forwards one chunk of the prefix,
/// and `finish` forwards the final span and hands the state to the Generator. `deinit` is idempotent and frees what
/// the job still holds: everything before `finish` returned a Generator, its scratch after.
///
/// Borrowed lifetimes: the caller must keep `xfm`, `tok`, `prompt_ids`, `eos_token_ids`, `options.mtp`,
/// the pointees of `options.ctx` (cache/SSM/vision handles), the pointees of `sampling`
/// (`constraint`, `call_force`, `think_bound`), and any `options` hook/progress/cancel pointers alive from `init`
/// through `finish` (and keep `xfm` alive through `deinit` on an aborted job, since `mtp_cache.deinit()` releases
/// its head state from `xfm`).
pub const PrefillJob = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    eos_token_ids: []const u32,
    round_opts: spec_types.RoundOpts,
    sampling: sampler.SamplingParams,
    options: Generator.InitOptions,
    ctx: ForwardCtx,
    ids_i32: []i32,
    /// The Generator's from `finish` on.
    prompt_owned: ?[]u32,
    prediction_owned: []u32 = &.{},

    prefill_chunk: usize,
    has_vision: bool,
    vision_chunked: bool,
    arch_request: ?arch_state.RequestRef,
    want_ssm_cp: bool,
    ssm_cp_stride: usize,
    cp_grid: usize,
    ssm_cp_offset: usize,
    cp_thin: trunk.ThinPolicy,
    mtp_active: bool,
    adapt_chunked: bool,
    width_is_adaptive: bool,
    cap_adapt: u32,
    /// The chunk loop covers `prompt_ids[0..loop_end]`; the final span starts at `final_start`.
    loop_end: usize,
    final_start: usize,

    /// Prompt tokens the chunks so far have forwarded.
    pos: usize = 0,
    phase: enum { stepping, prefix_done, finished, failed } = .stepping,
    cur_chunk: usize,
    adapt_state: mtp_plan.AdaptiveWidthState,
    /// The next chunk's width is up for `repriceWidth`: after a wide start and at every boundary.
    reprice_due: bool,
    /// A wider width `repriceWidth` was given, until `confirmWiden`.
    pending_widen: u32 = 0,
    vision_rows_consumed: usize,
    ssm_checkpoints: std.ArrayList(SSMCheckpoint) = std.ArrayList(SSMCheckpoint).empty,
    ssm_cp_peak: u32 = 0,
    readers: ?Readers = null,
    shared_prefix: bool = false,
    mtp_cache: ?MtpCacheRef,
    mtp_position_base: usize,
    mtp_start_pos: usize,
    mtp_history_started: bool,

    /// This prompt's row in the packed group it joined, if any (its spans/checkpoint are read in place of forwarding).
    packed_row: ?*PackedRow = null,
    /// Generation of the `PackedGroup` that owns `packed_row` (guards `deinit` against recycled group slots).
    packed_row_gen: u64 = 0,

    trace_enabled: bool,
    chunk_peak: bool,
    prefill_sw: io_util.Stopwatch,
    chunked_ns: u64 = 0,
    eval_ns: u64 = 0,
    n_chunks: usize = 0,

    pub const Step = enum { more, done };

    pub const Readers = struct {
        scheduler: *anyopaque,
        slot: *anyopaque,
        waiting: *const fn (*anyopaque, *anyopaque, usize) bool,
    };

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        tok: *const Tokenizer,
        prompt_ids: []const u32,
        max_tokens: u32,
        sampling_in: sampler.SamplingParams,
        eos_token_ids: []const u32,
        options_in: Generator.InitOptions,
    ) !PrefillJob {
        // Ownership of restored spec caches transfers at entry; free any handle left unadopted on error or when
        // its mode is disabled.
        var mtp_given = options_in.mtp_cache_restored;
        defer if (mtp_given) |*r| r.cache.deinit();
        // The logits forward starts at the prompt's last token; there is none to index.
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        // The embedding gather reads past its table for an id outside the vocabulary; the server refuses one at parse.
        for (prompt_ids) |id| if (id >= xfm.config.vocab_size) return error.PromptTokenOutOfVocab;
        const round_opts: spec_types.RoundOpts = .{ .lookup_disabled = generate_mod.shared().mtp_lookup_disabled, .max_mtp_ctx = generate_mod.shared().max_mtp_ctx };
        // Reserved-token suppression rides the sampling params from HERE —
        // the one chokepoint every init site funnels through — so every
        // sampling path (serial, MTP/drafter corrections, draft heads,
        // stochastic-verify filters, batched decode via `gen.sampling`)
        // inherits the model's mask without per-site wiring.
        var sampling = sampling_in;
        sampling.suppress_mask = xfm.suppress_mask;
        if (mlx.engine.isStream(xfm.outStream())) sampling.draw_root = try generate_mod.drawRoot(io, sampling.seed);
        var options = options_in;
        options.mtp_cache_restored = null;
        if (options.top_logprobs != null) {
            options.drafter_enabled = false;
            options.mtp_enabled = false;
            options.skip_lazy_preforward = true;
        }
        if (arch_state.runsOwnModel(&xfm.arch_state)) {
            options.mtp_enabled = false;
        }
        const s = xfm.s;
        // Per-slot ForwardCtx (Phase 2). Stored by value on the Generator;
        // callers either supply one (scheduler) or fall through to
        // `xfm.defaultCtx()` for the legacy single-slot path. We pass
        // `&ctx` to every forward call below; the cache/moe/ssm fields
        // mutate in-place through their pointers.
        var ctx: ForwardCtx = options.ctx orelse xfm.defaultCtx();

        // lm_head gate: the certified prune and MiMo's coarse shortlist serve
        // the ARGMAX, not the tail distribution, so they engage only when this
        // request consumes nothing else (`argmaxOnlyRequest`). Logprobs needs full logits.
        ctx.want_logprobs = options.top_logprobs != null;
        ctx.argmax_only = if (ctx.want_logprobs) false else sampler.argmaxOnlyRequest(sampling) and generate_mod.sameMaskHandle(sampling.suppress_mask, xfm.suppress_mask);

        const ids_i32 = try allocator.alloc(i32, prompt_ids.len);
        errdefer allocator.free(ids_i32);
        for (prompt_ids, 0..) |id, i| {
            ids_i32[i] = @intCast(id);
        }

        // Clone the lookup prompt for the lifetime of the Generator. The MTP
        // lookup index needs `prompt + generated`, and the caller-owned
        // slice can be freed after init. When `options.lookup_prompt`
        // is set (server cache-reuse path), it carries the full original prompt
        // so the match coverage isn't gutted when only a trailing tail was
        // forwarded into the KV cache. Defaults to `prompt_ids` otherwise.
        // Allocated up front so init's errdefer paths don't have to track
        // partial state.
        const owned_src = Generator.pickLookupPromptSource(prompt_ids, options.lookup_prompt);
        const prompt_owned = try allocator.dupe(u32, owned_src);
        errdefer allocator.free(prompt_owned);
        const prediction_owned: []u32 = if (options.prediction_ids.len > 0) try allocator.dupe(u32, options.prediction_ids) else &.{};
        errdefer if (prediction_owned.len > 0) allocator.free(prediction_owned);

        // Split prefill: process first N-1 tokens (cache-only, skip lm_head eval),
        // then the last token (produces logits for sampling). This mirrors mlx-lm's
        // generate_step which avoids the expensive lm_head projection over the full
        // sequence length. For vocab_size=262144, skipping lm_head on N-1 tokens
        // avoids a [N-1, hidden] @ [hidden, 262144] matmul.
        //
        // Chunked prefill: large prompts are processed in PREFILL_CHUNK-sized pieces
        // to bound peak activation memory. Each chunk fills KV cache entries for its
        // positions, gets eval'd, and intermediates are freed before the next chunk.
        // Without chunking, a MoE's stacked layers can spike to
        // ~20 GB of activations alone on a 50k-token prompt, causing Metal OOM.
        // Vision requests skip chunking since image token positions must be visible
        // in a single forward pass for spliceVisionEmbeddings to work correctly.
        //
        // Safety cap: on unfused head dims (>128)
        // the composed SDPA materializes [heads, chunk, total_kv] scores per
        // layer, so the chunk shrinks with the prompt's FINAL KV length to keep
        // that one tensor bounded (boundedPrefillChunk). Warm-path restores
        // start at ssm_checkpoint_pos_offset, so the final KV length is that
        // offset plus everything we're about to forward.
        const total_ctx_for_chunk = options.ssm_checkpoint_pos_offset + prompt_ids.len;
        const PREFILL_CHUNK: usize = prefill_plan.prefillWidth(&xfm.config, total_ctx_for_chunk, options.pinned_prefill_chunk);
        // Where cold prefill time goes (chunked-forward vs eval vs last-token-forward), at debug level.
        const trace_enabled = log.isDebug();
        const chunk_peak = trace_enabled and trunk.diagEnvOn("SUSHI_PREFILL_CHUNK_PEAK");
        const prefill_sw = io_util.Stopwatch.init(io);

        // Phase 1: SSM checkpointing during prefill. When enabled, the chunked
        // prefill loop forces a chunk boundary at every multiple of
        // `ssm_checkpoint_stride`, then snapshots `ctx.ssm_entries` after that
        // chunk evaluates. Snapshots accumulate in `Generator.ssm_checkpoints`
        // for the scheduler to drain in `commitSlotIfApplicable`. Plain-attn
        // models have an empty `ssm_entries` slice, so this becomes a no-op
        // even at stride > 0 — but we still bail early so we never allocate
        // empty checkpoints.
        const has_vision = ctx.vision_embeddings != null;
        const arch_request = prefix_arch.prefillRequest(&ctx);
        const want_ssm_cp = prefill_plan.shouldCheckpointSsmPrefill(
            options.ssm_checkpoint_stride,
            (ctx.ssm_entries != null and ctx.ssm_entries.?.len > 0) or arch_request != null or prefix_arch.restorePointModel(xfm),
            has_vision,
        );
        // The snapshot backoff: a checkpoint AT the prompt end is
        // unreachable next turn.
        const want_state_cp = want_ssm_cp;
        // Coarsen the checkpoint stride so checkpointing never sub-divides the
        // prefill chunk, on ANY arch (see effectiveSsmCheckpointStride: fine
        // strides push every projection under prefillDqGemm's M>=2048 floor and
        // multiply per-chunk fixed costs — 17-25% cold-prefill tax measured on
        // dense AND MoE hybrids). Warm reuse keeps chunk-granularity snapshots
        // plus the always-on end-of-prompt snapshot (the append-growth case
        // llmprobe's cache-hit tests pin — verified green at coarse strides).
        // Coarsen against the UNCAPPED base chunk: the head_dim safety cap
        // above must not densify checkpoint spacing (16× more captures at
        // 255K ctx otherwise). nextChunkEnd already shortens a chunk to land
        // on stride boundaries, so a capped chunk stays compatible.
        // The stride covers the chunk and the load's hold grid (`bills.walkStrideBase`), the bills' own reading.
        const split_mod = @import("unit_split.zig");
        const cp_stride_base: usize = if (comptime split_mod.call_model_load_billing_extern)
            @import("billing/engine_call.zig").billingWalkStrideBase(&xfm.config, PREFILL_CHUNK, options.adaptive_chunk_width)
        else
            @import("module_root").model_load_billing_backend.billing_ledger_plan.walkStrideBase(&xfm.config, PREFILL_CHUNK, options.adaptive_chunk_width);
        const raw_ssm_cp_stride: usize = if (!want_ssm_cp)
            0
        else if (arch_request) |req|
            prefix_arch.requestCheckpointStride(req) orelse prefill_plan.effectiveSsmCheckpointStride(@intCast(options.ssm_checkpoint_stride), cp_stride_base)
        else
            prefill_plan.effectiveSsmCheckpointStride(@intCast(options.ssm_checkpoint_stride), cp_stride_base);
        const arch_capture_min: usize = if (want_ssm_cp and arch_request == null and (xfm.config.static_prefill_chunk != 0 or cp_stride_base >= 2048))
            (if (@import("arch/config.zig").billingFor(&xfm.config).ced_capture_stride) |f| f(&xfm.config) else null) orelse 0
        else
            0;
        const ssm_cp_stride: usize = if (arch_capture_min > 0)
            prefill_plan.effectiveCaptureGrid(raw_ssm_cp_stride, arch_capture_min)
        else
            raw_ssm_cp_stride;
        // Where a checkpoint is captured: GLM chunks on its chunk grid but keeps points only on the wider
        // restore-point grid; CED archs lift both stride and capture grid together so interior chunks skip the decoder.
        const cp_grid: usize = if (want_ssm_cp) (if (arch_request) |req| prefix_arch.requestCaptureStride(req) orelse ssm_cp_stride else ssm_cp_stride) else ssm_cp_stride;
        // Absolute KV position of `prompt_ids[0]`. Warm-path callers (the
        // scheduler after restoring a checkpoint) pass the matched prefix
        // length so the snapshots stamp positions valid in the full original
        // sequence, not relative offsets inside the tail-only prefill.
        const ssm_cp_offset: usize = options.ssm_checkpoint_pos_offset;

        // Qwen native MTP: build the head's committed-history KV cache during
        // prefill. Entry j pairs (trunk hidden at prompt position j, token at
        // j+1); the (hidden[last], t1) pair is appended by the first nextMtp
        // round. On KV-prefix reuse the history covers only the freshly
        // forwarded tail — RoPE offsets are cache-relative, so a late-starting
        // history is self-consistent (sliding-window history semantics).
        const mtp_active = options.mtp_enabled and options.mtp != null;
        const mtp_local_window = if (mtp_active) options.mtp.?.localHistoryWindow(xfm) else null;
        const mtp_start_pos: usize = if (mtp_local_window) |win| (prompt_ids.len - 1) -| win.prompt_prime else 0;
        var mtp_cache: ?MtpCacheRef = null;
        var mtp_position_base: usize = ssm_cp_offset + mtp_start_pos;
        var mtp_history_started = false;
        if (mtp_active) {
            if (mtp_given) |restored| {
                const can_keep = if (mtp_local_window) |win|
                    mtp_start_pos == 0 and restored.cache.step() + (prompt_ids.len - 1) < win.max_tokens
                else
                    true;
                if (can_keep) {
                    // A restored history already covers [base, ssm_cp_offset);
                    // the tail prefill APPENDS to it (RoPE offsets are
                    // cache-relative, so continuation is self-consistent).
                    std.debug.assert(restored.base + restored.cache.step() == ssm_cp_offset);
                    mtp_cache = restored.cache;
                    mtp_given = null;
                    mtp_position_base = restored.base;
                    mtp_history_started = true;
                } else {
                    // Skipping prompt tokens or exceeding the local window cap would leave a gap or overflow;
                    // drop the stale head cache and start fresh at `ssm_cp_offset + mtp_start_pos`.
                    var stale = restored;
                    stale.cache.deinit();
                    mtp_given = null;
                    mtp_cache = try options.mtp.?.makeCache(allocator);
                }
            } else {
                mtp_cache = try options.mtp.?.makeCache(allocator);
            }
        } else if (mtp_given) |*r| {
            r.cache.deinit();
            mtp_given = null;
        }
        errdefer if (mtp_cache) |*mc| mc.deinit();

        // Start of the final (logits) forward's token span. Without SSM
        // checkpointing this is the last prompt token (the classic 1-token
        // logits forward); with checkpointing the chunk loop stops
        // SSM_SNAPSHOT_BACKOFF tokens early so the always-on snapshot lands
        // where the next turn's prefix match can actually reach it (see
        // ssmSnapshotBackoff), and the final forward covers the held-back
        // tail + the last token in the same weight sweep.
        var final_start: usize = prompt_ids.len - 1;
        var adapt_state: mtp_plan.AdaptiveWidthState = .{
            .width_min = @intCast(PREFILL_CHUNK),
            .width_max = @intCast(PREFILL_CHUNK),
        };

        const prefix_len = prompt_ids.len - 1;
        const snapshot_backoff = if (prefix_len == 0)
            0
        else if (arch_request != null and want_state_cp)
            prefix_arch.requestCaptureBackoff(arch_request.?, options.ssm_checkpoint_max, ssm_cp_offset, prompt_ids.len)
        else
            prefill_plan.snapshotBackoffOf(want_state_cp, prefix_len, ssm_cp_offset > 0, arch_config.snapshotBackoff(&xfm.config, arch_config.TokenLookup.from(Tokenizer, tok), prompt_ids) orelse prefill_plan.SSM_SNAPSHOT_BACKOFF);
        const loop_end = prefix_len - snapshot_backoff;
        // Vision prompts chunk like text (issue #197) — the splice offset
        // below keeps the row scatter chunk-exact. Kill switch restores
        // the whole-prompt forward only on non-static-bill loads (`static_prefill_chunk == 0`).
        const vc = resolveVisionChunking(has_vision, prefill_plan.visionChunkedPrefillEnabled(), xfm.config.static_prefill_chunk, PREFILL_CHUNK, loop_end);
        const vision_chunked = vc.vision_chunked;
        const default_chunk = vc.default_chunk;

        // Every request bounds its caches at its last row before anything writes, a one-token tail (a full hot-cache
        // match) as much as a prompt: an unbound cache cannot grow (`KVCache.grownCapacity`). A grow is not in place,
        // so the whole request's capacity is reserved before the first chunk writes: a long prefill's peak carried a
        // second copy of everything so far (~7.75 GB at 458k on qwen4_exp, #353). Same number the admission guard
        // billed (`KVCache.reservedTokens`), in ABSOLUTE positions: `prompt_ids` is the tail after a prefix-cache hit.
        const past_end = if (comptime split_mod.call_model_load_billing_extern)
            @import("billing/engine_call.zig").billingSpeculativeRowsPastEnd(&xfm.config, .{ .mtp_on = mtp_active })
        else
            @import("module_root").model_load_billing_backend.billing_policy.speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = mtp_active });
        const reserved_tokens = try generate_mod.reserveRequestCapacity(ctx.cache, &xfm.config, total_ctx_for_chunk, max_tokens, default_chunk, past_end, s);
        try prefix_arch.bindRows(xfm, &ctx, ctx.cache.end_tokens);
        // The arch's own per-request buffers reserve at the same length; the head reserves its own KV and QSA
        // history inside `mc.reserve` relative to its base so a non-MTP slot never touches another slot's active head.
        if (mtp_cache) |*mc| {
            const raw_res = reserved_tokens -| mtp_position_base;
            const raw_end = ctx.cache.end_tokens -| mtp_position_base;
            const mtp_hold: trunk.Hold = if (mtp_local_window) |win| .{
                .reserve = @min(raw_res, win.max_tokens),
                .end = @min(raw_end, win.max_tokens),
            } else .{
                .reserve = raw_res,
                .end = raw_end,
            };
            try mc.reserve(mtp_hold, s);
        }
        prefix_arch.aux.reserveQsaHistoryWithHead(
            ctx.ssm_entries,
            null,
            .{ .reserve = reserved_tokens, .end = ctx.cache.end_tokens },
        );

        // Per-chunk adaptive width: the first chunk runs the arch's widest width, and every
        // boundary re-asks the same estimator. `cap_adapt` is the widest this arch forwards
        // for this prompt, never wider than `ssm_cp_stride`.
        const adapt_chunked = vc.adapt_chunked;
        // The scaled tail-merge bound reads the arch predicate, never `width_priced` (priced process-wide).
        const width_is_adaptive = adapt_chunked and options.adaptive_chunk_width;
        const bounds = if (comptime split_mod.call_model_load_billing_extern)
            @import("billing/engine_call.zig").billingChunkBoundsOf(&xfm.config)
        else
            @import("module_root").model_load_billing_backend.billing_ledger_plan.chunkBoundsOf(&xfm.config);
        const cap_adapt: u32 = if (!adapt_chunked) 0 else @intCast(@min(prefill_plan.effectivePrefillChunk(
            xfm.config.prefillScoreHeadDim(),
            xfm.config.num_attention_heads,
            total_ctx_for_chunk,
            xfm.config.has_sliding_window,
            xfm.config.isMoe(),
            xfm.config.longCtxGated(),
            0,
            bounds.max,
            bounds.max_given,
        ), @as(usize, bounds.max)));
        // `cp_thin` names this site's previous retention policy.
        const cp_thin: trunk.ThinPolicy =
            if (xfm.config.longCtxGated() or arch_request != null) .min_span_recency else .oldest;
        var cur_chunk: usize = default_chunk;
        var reprice_due = false;

        if (prompt_ids.len > 1) {
            final_start = loop_end;
            adapt_state.width_min = @intCast(default_chunk);
            adapt_state.width_max = @intCast(default_chunk);
            adapt_state.loop_end = ssm_cp_offset + loop_end;

            // Admission billed the request at `default_chunk`; where the hook may, the first chunk starts wider and
            // steps down only where it no longer fits.
            const start_chunk = prefill_plan.firstChunkWidth(&xfm.config, cur_chunk, cap_adapt, width_is_adaptive);
            if (start_chunk > cur_chunk) {
                cur_chunk = start_chunk;
                adapt_state.width_min = @intCast(start_chunk);
                adapt_state.width_max = @intCast(start_chunk);
                reprice_due = options.width_priced;
            }
        }
        // Clear consumed borrows so `self.options` holds no stale inputs.
        options.lookup_prompt = null;
        options.prediction_ids = &.{};
        options.ctx = null;
        return .{
            .io = io,
            .allocator = allocator,
            .xfm = xfm,
            .tok = tok,
            .prompt_ids = prompt_ids,
            .max_tokens = max_tokens,
            .eos_token_ids = eos_token_ids,
            .round_opts = round_opts,
            .sampling = sampling,
            .options = options,
            .ctx = ctx,
            .ids_i32 = ids_i32,
            .prompt_owned = prompt_owned,
            .prediction_owned = prediction_owned,
            .prefill_chunk = PREFILL_CHUNK,
            .has_vision = has_vision,
            .vision_chunked = vision_chunked,
            .arch_request = arch_request,
            .want_ssm_cp = want_ssm_cp,
            .ssm_cp_stride = ssm_cp_stride,
            .cp_grid = cp_grid,
            .ssm_cp_offset = ssm_cp_offset,
            .cp_thin = cp_thin,
            .mtp_active = mtp_active,
            .adapt_chunked = adapt_chunked,
            .width_is_adaptive = width_is_adaptive,
            .cap_adapt = cap_adapt,
            .loop_end = loop_end,
            .final_start = final_start,
            .cur_chunk = cur_chunk,
            .adapt_state = adapt_state,
            .reprice_due = reprice_due,
            .vision_rows_consumed = options.vision_rows_before,
            .mtp_cache = mtp_cache,
            .mtp_position_base = mtp_position_base,
            .mtp_start_pos = mtp_start_pos,
            .mtp_history_started = mtp_history_started,
            .trace_enabled = trace_enabled,
            .chunk_peak = chunk_peak,
            .prefill_sw = prefill_sw,
        };
    }

    /// Forwards the next chunk of the prefix, at most `cap` rows of it (0 = its own width: the load's width beside
    /// a decoding request, `ModelConfig.interleave_prefill_chunk`). `.done` once the prefix is in and its end
    /// point is taken.
    pub fn step(self: *PrefillJob, cap: usize) !Step {
        std.debug.assert(self.phase != .finished and self.phase != .failed);
        errdefer self.phase = .failed;
        try self.checkCancelled();
        if (self.phase == .prefix_done) return .done;
        if (self.prompt_ids.len == 1) {
            self.phase = .prefix_done;
            return .done;
        }
        // Packed prefill: this prompt's whole chunk loop is one joint span. The first step arrives at the group
        // (which runs the remaining members' units and the joint forwards) and then reads its span in place of
        // forwarding; `closePrefix`/`finish` likewise read their checkpoint/tail from the row. A group that declines
        // below `PACKED_GROUP_MIN_ROWS` leaves `ctx.prefilled` null and the solo path below runs unchanged; a joint
        // forward error propagates cleanly so we never run solo over partially-mutated KV/SSM state.
        if (self.packed_row == null) if (self.options.packed_group) |raw_group| {
            const group: *PackedGroup = @ptrCast(@alignCast(raw_group));
            if (!group.done and !group.member(self)) {
                const cp_pos: ?usize = if (self.want_ssm_cp and self.loop_end > 0 and prefix_arch.restorableCheckpoint(self.arch_request, self.loop_end + self.ssm_cp_offset)) blk: {
                    const final_abs = self.loop_end + self.ssm_cp_offset;
                    const already_have = self.ssm_checkpoints.items.len > 0 and self.ssm_checkpoints.items[self.ssm_checkpoints.items.len - 1].pos == final_abs;
                    break :blk if (already_have) null else final_abs;
                } else null;
                try group.arrive(self, self.ids_i32[self.pos..self.loop_end], self.ids_i32[self.loop_end..self.prompt_ids.len], cp_pos, self.options.packed_recruit, self.options.packed_recruit_ctx);
                for (group.rows[0..group.n]) |*row| if (row.job == self) {
                    self.packed_row = row;
                    self.packed_row_gen = group.gen;
                    break;
                };
            }
        };
        if (self.pos < self.loop_end) {
            try self.forwardChunk(cap);
            if (self.pos < self.loop_end) return .more;
            try self.checkCancelled();
        }
        try self.closePrefix();
        self.phase = .prefix_done;
        return .done;
    }

    /// Abandoned-request abort: the client disconnected and the conn thread flagged the slot.
    /// Salvages forwarded progress and captured SSM checkpoints when chunks have already run (`pos > 0`).
    fn checkCancelled(self: *PrefillJob) error{Cancelled}!void {
        const cf = self.options.cancel_flag orelse return;
        if (!cf.load(.acquire)) return;
        if (self.pos > 0) {
            if (self.options.cancelled_checkpoint_sink) |sink| {
                sink.forwarded = self.ssm_cp_offset + self.pos;
                if (self.ssm_checkpoints.items.len > 0) {
                    if (self.ctx.ssm_entries) |ents| {
                        prefix_arch.aux.commitQsaHistoryToLatest(self.ssm_checkpoints.items, ents, self.xfm.s) catch |err| {
                            log.warn("[hot-cache] cancelled prefill QSA handoff failed: {s} — committing without it\n", .{mlx.settledErrorName(err)});
                        };
                    }
                    if (self.ssm_checkpoints.toOwnedSlice(self.allocator)) |owned| {
                        sink.checkpoints = owned;
                        sink.alloc = self.allocator;
                    } else |_| {}
                }
            }
        }
        return error.Cancelled;
    }

    /// The last capture at or before divergence. The next capture may evict it.
    pub fn shareTarget(self: *const PrefillJob, shared: usize) usize {
        const tip = self.ssm_cp_offset + self.loop_end;
        if (shared >= tip) return tip;
        return if (self.cp_grid == 0) 0 else shared - shared % self.cp_grid;
    }

    pub fn canBorrowCheckpoint(self: *const PrefillJob, point: *const trunk.SSMCheckpoint) bool {
        if (!point.isReleased() and (!point.lean or point.tp_snap_id != 0)) return true;
        return prefix_arch.canBorrowCheckpoint(self.xfm, point);
    }

    pub fn borrowCheckpoint(self: *const PrefillJob, a: std.mem.Allocator, point: *const trunk.SSMCheckpoint) !?trunk.SSMCheckpoint {
        return prefix_arch.borrowCheckpoint(a, self.xfm, &self.ctx, point);
    }

    /// Steps the prefix has left at its width, or at `cap` where that is narrower (0 = none): its chunks, one
    /// while it is not `.done` (and 1 when `.prefix_done` is waiting on its `finish()` unit).
    pub fn stepsLeft(self: *const PrefillJob, cap: usize) u32 {
        if (self.phase == .prefix_done) return 1;
        if (self.phase != .stepping) return 0;
        const rows = self.loop_end -| self.pos;
        const width = @max(if (cap > 0) @min(self.cur_chunk, cap) else self.cur_chunk, 1);
        return @intCast(@max(1, std.math.divCeil(usize, rows, width) catch 1));
    }

    /// Prices the next chunk's width where one is due: after a wide start, and at each boundary of a prefill
    /// whose owner prices (`InitOptions.width_priced`). The owner calls it right before the next step, once
    /// whatever it runs between two chunks has allocated. A narrower width is taken at once; a wider one waits
    /// for `confirmWiden`, which follows.
    pub fn repriceWidth(self: *PrefillJob, pricing: Generator.WidthPricing) !void {
        if (!self.reprice_due) return;
        self.reprice_due = false;
        const at = self.ssm_cp_offset + self.pos;
        self.adapt_state.room = try chunkRoom(self.xfm, &self.ctx, &self.xfm.config, at);
        const w = pricing.call(pricing.ctx, at, @intCast(self.cur_chunk), self.cap_adapt, &self.adapt_state);
        if (w == 0 or w == self.cur_chunk) return;
        // The first chunk starts at the arch's widest: nothing wider is priced for it.
        if (w < self.cur_chunk) mtp_plan.commitAdaptiveWidth(&self.cur_chunk, &self.adapt_state, w) else if (self.pos > 0) self.pending_widen = w;
    }

    pub fn confirmWiden(self: *PrefillJob, pricing: Generator.WidthPricing) void {
        const want = self.pending_widen;
        if (want == 0) return;
        self.pending_widen = 0;
        if (pricing.confirm(pricing.ctx, self.ssm_cp_offset + self.pos, want)) {
            mtp_plan.commitAdaptiveWidth(&self.cur_chunk, &self.adapt_state, want);
        } else {
            self.adapt_state.supporting = 0;
        }
    }

    fn forwardChunk(self: *PrefillJob, cap: usize) !void {
        const allocator = self.allocator;
        const xfm = self.xfm;
        const options = &self.options;
        const ctx = &self.ctx;
        // An MLX failure in a previous chunk latched instead of killing the process (#353);
        // abandon this request, keep the server. No checkpoint salvage: the state failed.
        try mlx.checkError();
        if (comptime @import("build_options").test_seams) {
            // Every buffer the last chunk freed is returned once its passes complete.
            _ = mlx.mlx_synchronize(xfm.s);
            var active: usize = 0;
            _ = mlx.mlx_get_active_memory(&active);
            generate_mod.shared().held_between_chunks_for_test = @max(generate_mod.shared().held_between_chunks_for_test, active);
        }
        // Pick this chunk's end. Normal path: hit the configured chunk
        // size. Phase 1 path: if a checkpoint stride boundary lands
        // inside the would-be chunk, shrink the chunk so it ends
        // exactly on that boundary. That gives us an snapshot-point
        // every `stride` tokens without changing the model's seen
        // input — the forward result is identical to the unchunked
        // version because attention is causal and SSM/conv update
        // chunk-locally. Boundary alignment is in ABSOLUTE position
        // (pos + offset), so the saved snapshot list is correct for
        // the full prompt, not the truncated tail.
        const base_step = stepChunkWidth(self.cur_chunk, cap);
        // A packed prompt's chunk loop is its one joint span: the arrival already computed it, so the end is the
        // loop end regardless of the width this step would have taken solo.
        const pack_end: ?usize = if (self.packed_row != null and self.ctx.prefilled != null) self.loop_end else null;
        // The macro chunk reads the splice offset the chunk starts at, and only a chunked vision prefill tracks it.
        if (self.has_vision) ctx.vision_splice_offset = self.vision_rows_consumed;
        const macro_captures = arch_cooler.macroPrefillCaptures(xfm);
        const step_chunk = if (groupedPrefillAllowed(
            options.grouped_prefill,
            pack_end != null,
            cap,
            self.has_vision,
            self.vision_chunked,
            self.mtp_active,
            macro_captures,
            self.mtp_start_pos,
            self.pos,
        ))
            arch_cooler.macroPrefillChunkMax(xfm, ctx, base_step)
        else
            base_step;
        // A capturing group takes its interior restore points itself, so from a grid position it runs past them.
        const spans_points = macroSpansPoints(
            macro_captures,
            step_chunk,
            base_step,
            self.arch_request != null,
            self.want_ssm_cp,
            self.ssm_cp_stride,
            self.cp_grid,
            self.pos + self.ssm_cp_offset,
        );
        var end = if (pack_end) |pe| pe else if (spans_points) @min(self.pos + step_chunk, self.loop_end) else if (self.arch_request) |req|
            prefix_arch.requestChunkEnd(req, self.pos, self.loop_end, step_chunk, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive) orelse
                macroChunkEnd(xfm.config.static_prefill_chunk != 0, self.pos, self.loop_end, step_chunk, base_step, self.want_ssm_cp, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive)
        else
            macroChunkEnd(xfm.config.static_prefill_chunk != 0, self.pos, self.loop_end, step_chunk, base_step, self.want_ssm_cp, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive);
        const is_macro_chunk = step_chunk > base_step and (end - self.pos) > base_step;
        if (is_macro_chunk) {
            const min_tail = macro_math.minTailRows(arch_cooler.macroPrefillWindow(xfm), exl3.kernels.DECODE_ROWS_MAX);
            end = macro_math.clampMacroTail(self.pos, end, base_step, min_tail);
        }
        const use_macro_host = step_chunk > base_step and (end - self.pos) > base_step;
        // The next chunk's token ids are also what PLE/Engram prefill warming reads ahead of this chunk's eval.
        // When the next group also spans checkpoint boundaries, compute the same spanned + tail-clamped end
        // so cross-group layer-major Engram prefetch matches the next macro group's exact length.
        const ahead_step = if (use_macro_host) step_chunk else base_step;
        const ahead_end = if (end < self.loop_end)
            nextMacroAheadEnd(
                xfm.config.static_prefill_chunk != 0,
                use_macro_host,
                macro_captures,
                end,
                self.loop_end,
                ahead_step,
                base_step,
                self.arch_request != null,
                self.want_ssm_cp,
                self.ssm_cp_stride,
                self.cp_grid,
                self.ssm_cp_offset,
                self.width_is_adaptive,
                arch_cooler.macroPrefillWindow(xfm),
                exl3.kernels.DECODE_ROWS_MAX,
            )
        else
            self.prompt_ids.len;
        ctx.ahead_ids = self.ids_i32[end..ahead_end];
        ctx.ahead_ids_warmed = false;
        defer ctx.ahead_ids_warmed = false;
        // The model reads the next forward's Engram rows while this chunk runs: the next chunk, or the final span.
        if (prefix_arch.restorePointModel(xfm)) {
            ctx.prefill_rest = self.prompt_ids.len - end;
            // A narrower width can follow the owner's step-down or an adaptive interleave cap at this boundary.
            const floor: usize = if (self.adapt_chunked and options.width_priced) @min(self.cap_adapt, prefill_plan.PREFILL_CHUNK_FLOOR) else std.math.maxInt(usize);
            ctx.ahead_min_rows = aheadMinRows(options.skip_unread_tails, end, self.loop_end, ahead_end, floor, options.interleave_cap_floor);
            ctx.holds_point = self.want_ssm_cp and self.cp_grid > 0 and (end + self.ssm_cp_offset) % self.cp_grid == 0;
        }
        defer ctx.ahead_ids = &.{};
        defer ctx.prefill_rest = 0;
        defer ctx.ahead_min_rows = 0;
        defer ctx.holds_point = false;
        const chunk_len: c_int = @intCast(end - self.pos);
        const chunk_shape = [_]c_int{ 1, chunk_len };
        const chunk_input = if (use_macro_host)
            mlx.mlx_array_new()
        else
            try generate_mod.idsArray(xfm, @ptrCast(&self.ids_i32[self.pos]), &chunk_shape);
        defer if (chunk_input.ctx != null) {
            _ = mlx.mlx_array_free(chunk_input);
        };

        const chunk_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
        var chunk_hidden_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(chunk_hidden_all);
        // No row of a chunk before the tail is sampled: MLX never evaluates its logits, an eager engine would.
        timeline.registerMainThread();
        const prev_pp = mlx.engine.setPassPhase(.{
            .kind = .prefill,
            .active_slots = 1,
            .total_rows = @intCast(@min(chunk_len, std.math.maxInt(u16))),
        });
        defer _ = mlx.engine.setPassPhase(prev_pp);
        ctx.skip_lm_head = true;
        defer ctx.skip_lm_head = false;
        const chunk_mtp = self.mtp_active and end > self.mtp_start_pos;
        var macro: trunk.MacroCapture = .{
            .allocator = allocator,
            .want_hidden = chunk_mtp,
            .point_grid = if (self.want_ssm_cp) self.cp_grid else 0,
            .base = self.pos + self.ssm_cp_offset,
            .to_ssd = options.write_through_hook != null,
        };
        defer macro.deinit();
        ctx.macro_capture = if (use_macro_host and macro_captures) &macro else null;
        defer ctx.macro_capture = null;
        const chunk_logits = if (use_macro_host)
            (try arch_cooler.forwardMacroPrefillIds(xfm, ctx, self.ids_i32[self.pos..end])) orelse unreachable
        else if (chunk_mtp) blk: {
            var last_unused = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last_unused);
            break :blk try xfm.forwardWithCaptureAll(ctx, chunk_input, &last_unused, &chunk_hidden_all);
        } else try xfm.forwardWith(ctx, chunk_input);
        _ = mlx.mlx_array_free(chunk_logits);
        if (self.trace_enabled) {
            const dt = self.prefill_sw.read() - chunk_start_ns;
            self.chunked_ns += dt;
            log.debug(
                "  [prefill-trace] chunk pos={d} end={d} width={d} ms={d}\n",
                .{ self.pos, end, end - self.pos, dt / std.time.ns_per_ms },
            );
        }

        // MTP history for this chunk: hiddens [pos, end) pair with
        // tokens [pos+1, end+1) — prompt_ids[end] always exists since
        // the chunk loop spans [0, prefix_len) and prompt_ids has
        // prefix_len + 1 entries. When a local history window skips early
        // prompt rows (`mtp_start_pos > pos`), only rows from `mtp_start_pos`
        // onward are appended.
        if (chunk_mtp) {
            const skip = self.mtp_start_pos -| self.pos;
            if (!self.mtp_history_started) {
                std.debug.assert(self.mtp_cache.?.step() == 0);
                self.mtp_position_base = self.ssm_cp_offset + self.pos + skip;
                self.mtp_history_started = true;
            }
            const mtp_mrope_ctx: ?mtp_mod.MropeContext = if (arch_state.mropeOf(&ctx.arch_ctx)) |positions| .{
                .pos = positions.pos,
                .total = positions.total,
                .delta = positions.delta,
                .base = self.mtp_position_base,
            } else null;
            var at = self.pos;
            for (macro.hidden.items) |hid| {
                const rows: usize = @intCast(mlx.getShape(hid)[1]);
                try options.mtp.?.appendHistory(xfm, &self.mtp_cache.?, self.prompt_ids[at + 1 ..][0..rows], hid, @intCast(self.mtp_cache.?.step()), mtp_mrope_ctx, allocator);
                at += rows;
                if (at < end and macro.point_grid > 0 and (at + self.ssm_cp_offset) % macro.point_grid == 0) {
                    self.mtp_cache.?.activate();
                    arch_state.markHeadCheckpointLogged(xfm, at + self.ssm_cp_offset -| self.mtp_position_base);
                }
            }
            var sliced_hidden = mlx.mlx_array_new();
            defer if (sliced_hidden.ctx != null) {
                _ = mlx.mlx_array_free(sliced_hidden);
            };
            const append_hidden = if (skip > 0) blk: {
                const hsh = mlx.getShape(chunk_hidden_all);
                const s0 = [_]c_int{ 0, @intCast(skip), 0 };
                const s1 = [_]c_int{ hsh[0], hsh[1], hsh[2] };
                const st = [_]c_int{ 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&sliced_hidden, chunk_hidden_all, &s0, 3, &s1, 3, &st, 3, xfm.s));
                break :blk sliced_hidden;
            } else chunk_hidden_all;
            if (!use_macro_host) try options.mtp.?.appendHistory(
                xfm,
                &self.mtp_cache.?,
                self.prompt_ids[self.pos + skip + 1 .. end + 1],
                append_hidden,
                @intCast(self.mtp_cache.?.step()),
                mtp_mrope_ctx,
                allocator,
            );
        }

        // Eval KV cache — materializes this chunk's K/V, frees activation graph
        const eval_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
        {
            const host = mlx.engine.enter(xfm.outStream());
            defer host.end();
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            for (ctx.cache.entries) |*entry| {
                if (!entry.initialized) continue;
                _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys.array);
                _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values.array);
            }
            if (chunk_hidden_all.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(eval_vec, chunk_hidden_all);
            }
            // Materialize this chunk's MTP history entries alongside
            // the trunk KV so the chunk's activation graph (incl. the
            // full-hidden capture) can be freed before the next chunk.
            // MiMo's last chunk leaves its heads' catch-up to the first draft chain,
            // which runs after the scheduler streams t1.
            if (chunk_mtp) if (self.mtp_cache) |*mc| if (!mc.rebuiltFromTail() or end < self.loop_end) mc.appendEvalArrays(eval_vec);
            // Every chunk materializes the state it wrote, checkpointing or not: a snapshot then holds a concrete
            // tensor (a lazy one re-ran the last chunk's GDN scan, -4% on an 8K 27B prefill), and no state keeps
            // the chunk's graph and inputs alive into the next.
            if (ctx.ssm_entries) |entries| for (entries) |*ssm| {
                if (ssm.initialized) @import("ssm_cache.zig").appendEvalArrays(eval_vec, ssm);
            };
            // A chunk that left nothing to materialize asks for no eval.
            if (mlx.mlx_vector_array_size(eval_vec) > 0) try mlx.check(mlx.mlx_eval(eval_vec));
        }
        // Release macro sub-chunk hidden views right after eval so their ~400 MB ring buffers return to the pool
        // BEFORE inter-chunk/final pool trim runs below (rather than stranding past `forwardChunk` return).
        macro.clearHidden();
        if (prefill_plan.clearsPoolAfterChunk(mlx.engine.isStream(xfm.outStream()), end >= self.loop_end)) {
            if (xfm.config.static_ledger == null and mlx.engine.isStream(xfm.outStream())) {
                // Keep a bounded warm free pool across active off-ledger prefill/decode
                // chunks (`SUSHI_OFFLEDGER_POOL_KEEP_MB`) instead of thrashing to 0 B mid-request.
                mlx.engine.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes());
            } else {
                generate_mod.clearPool(xfm);
            }
        } else if (mlx.engine.isStream(xfm.outStream())) {
            // Non-blocking: evict largest completed idle pool buckets (e.g. 112 MiB w16
            // pre-dequant buffers and 32 MiB growing DSA [tile, n] score buckets) past a
            // bounded free cap so wired GPU memory stays flat across 92K+ prefills.
            // Wide off-ledger chunks (>=64 rows) on arches that trim per layer defer to
            // `layerPoolKeepBytes`; all other off-ledger arches retain `offledgerPoolKeepBytes`.
            const keep_opt = prefill_plan.interChunkPoolTrimCap(
                xfm.config.static_ledger != null,
                arch_config.fact(&xfm.config, "trims_pool_per_layer_wide"),
                mlx.engine.offledgerPoolKeepBytes(),
                end - self.pos,
            );
            if (keep_opt) |keep| mlx.engine.trimFreeAbove(keep);
        }
        if (self.trace_enabled) {
            const eval_dt = self.prefill_sw.read() - eval_start_ns;
            self.eval_ns += eval_dt;
            var mem_buf: [256]u8 = undefined;
            const line = formatPrefillMemLine(&mem_buf, self.pos, end, eval_dt / std.time.ns_per_ms, prefillMem());
            log.debug("{s}", .{line});
            // The next line's peak is then its own chunk's: what a transient bill is fitted to.
            if (self.chunk_peak) gpu_mem.resetPeak();
        }

        // This chunk's latch, read before anything persists it, snapshots it or yields
        // the thread: Metal returns zeros before it aborts, so a later read let the
        // write-through index garbage and a co-tenant decode eat the latch.
        try mlx.checkError();

        while (macro.points.items.len > 0) {
            try self.ssm_checkpoints.ensureUnusedCapacity(allocator, 1);
            self.ssm_checkpoints.appendAssumeCapacity(macro.points.orderedRemove(0));
            self.ssm_cp_peak = @max(self.ssm_cp_peak, @as(u32, @intCast(self.ssm_checkpoints.items.len)));
            const freed = prefill_plan.thinHeld(allocator, &self.ssm_checkpoints, options.ssm_checkpoint_max, self.cp_thin, options.lean_points, options.lean_checkpoint_max);
            if (freed and mlx.engine.isStream(xfm.outStream())) {
                if (xfm.config.static_ledger == null) mlx.engine.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes()) else mlx.engine.trim();
            }
        }

        // Phase 1: snapshot SSM state at stride-aligned boundaries.
        // We snapshot AFTER the eval above so the underlying buffers
        // are realized; the snapshot is just a refcount-share of the
        // already-resident state.
        const abs_end_for_cp2 = end + self.ssm_cp_offset;
        if (self.want_ssm_cp and self.cp_grid > 0 and abs_end_for_cp2 % self.cp_grid == 0 and prefix_arch.restorableCheckpoint(self.arch_request, abs_end_for_cp2)) {
            // A packed suffix has already advanced the live state past this stride boundary.
            const packed_cp = if (self.packed_row) |row| row.takeCheckpoint(abs_end_for_cp2) else null;
            const cp = packed_cp orelse try generate_mod.capturePrefillCheckpoint(allocator, xfm, ctx, self.arch_request, abs_end_for_cp2, options.write_through_hook != null);
            self.ssm_checkpoints.append(allocator, cp) catch |e| {
                var doomed = cp;
                doomed.deinit(allocator);
                return e;
            };
            self.ssm_cp_peak = @max(self.ssm_cp_peak, @as(u32, @intCast(self.ssm_checkpoints.items.len)));
            // The head's own QSA leftover at this position: its ring is 32 rows and
            // the clamp back to this checkpoint comes a whole generated tail later.
            if (self.mtp_active and self.mtp_history_started) {
                self.mtp_cache.?.activate();
                arch_state.markHeadCheckpointLogged(xfm, abs_end_for_cp2 -| self.mtp_position_base);
            }
            // Thin the interior, never the oldest (#330): drop-oldest survivors covered only
            // the last `max * stride` tokens and left no affordable trim point.
            const freed = prefill_plan.thinHeld(allocator, &self.ssm_checkpoints, options.ssm_checkpoint_max, self.cp_thin, options.lean_points, options.lean_checkpoint_max);
            if (freed and mlx.engine.isStream(xfm.outStream())) {
                if (xfm.config.static_ledger == null) mlx.engine.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes()) else mlx.engine.trim();
            }
        }

        if (self.vision_chunked) {
            self.vision_rows_consumed += prefill_plan.countSpliceRows(
                self.ids_i32[self.pos..end],
                xfm.config.image_token_id,
                xfm.config.video_token_id,
            );
        }
        self.pos = end;
        self.n_chunks += 1;
        // Publish progress once per chunk — same cadence discipline as
        // the live-token gauge (once per decode tick), never per token.
        if (options.prefill_computed) |c| c.* = @intCast(self.pos);
        if (options.prefill_progress_abs) |p| p.store(@intCast(self.pos + self.ssm_cp_offset), .monotonic);
        if (options.prefill_progress_ms) |p| p.store(self.prefill_sw.read() / std.time.ns_per_ms, .monotonic);
        if (options.prefill_wake) |w| w.call(w.ctx);
        // Persist this chunk now: the KV bytes for [0, pos) are final.
        const pos = self.pos + self.ssm_cp_offset;
        self.shared_prefix = false;
        if (self.want_ssm_cp and self.cp_grid > 0 and pos % self.cp_grid == 0) self.checkReaders(pos);
        if (options.write_through_hook) |wt| {
            wt.call(wt.ctx, pos, self.ssm_checkpoints.items, self.pos == self.loop_end);
        }

        // The next chunk's width is priced at this boundary, after the `mlx_clear_cache` (steady state).
        self.reprice_due = options.width_priced and self.adapt_chunked and self.pos < self.loop_end;
    }

    fn checkReaders(self: *PrefillJob, pos: usize) void {
        if (self.readers) |r| self.shared_prefix = self.shared_prefix or r.waiting(r.scheduler, r.slot, pos);
    }

    fn closePrefix(self: *PrefillJob) !void {
        const allocator = self.allocator;
        const xfm = self.xfm;
        const options = &self.options;
        const ctx = &self.ctx;
        try mlx.checkError();
        // One line per request when the width moved.
        if (self.adapt_state.transitions > 0) {
            log.info("[prefill] adaptive: {d} chunks, width {d}..{d}, {d} change(s)\n", .{
                self.n_chunks,
                self.adapt_state.width_min,
                self.adapt_state.width_max,
                self.adapt_state.transitions,
            });
        }

        // Phase 1: always-on snapshot at the post-prefill position
        // (= prefix_len, i.e., prompt_ids.len - 1). The stride loop
        // captures snapshots at [stride, 2*stride, ...]; this final
        // capture covers the most common warm-path case where the next
        // turn's prompt fully matches turn-1's prompt and matched lands
        // at prompt_ids.len. Without this, a stride=256 setup with a
        // 750-token prompt could only restore at position 512 (losing
        // ~234 tokens of potential reuse to the next stride boundary).
        // With it, the cache restores to position 749 (~99% of the
        // prompt) and only the last token + new tail re-forwards.
        // Skipped on `prompt_ids.len == 1` (no prefill chunks ran).
        if (self.want_ssm_cp and self.loop_end > 0) {
            // The snapshot sits at the chunk loop's end — snapshot_backoff
            // tokens BEFORE the prompt end, where the next turn's prefix
            // match can actually reach it (the template's generation
            // suffix renders differently in history, so a match always
            // falls a few tokens short of the full prompt).
            const final_abs = self.loop_end + self.ssm_cp_offset;
            // Skip if we already captured at this exact position (the
            // chunked loop would have done so when loop_end happens
            // to be a stride multiple).
            const already_have = self.ssm_checkpoints.items.len > 0 and
                self.ssm_checkpoints.items[self.ssm_checkpoints.items.len - 1].pos == final_abs;
            if (!already_have and prefix_arch.restorableCheckpoint(self.arch_request, final_abs)) {
                // SSM state is already materialized — the chunked loop
                // evaluated it at every chunk boundary. The final chunk
                // may have been a stride-aligned one (already evaluated)
                // or a partial tail (also evaluated). The snapshot is a
                // cheap refcount-share. A packed prompt's snapshot was taken
                // between the joint forwards (`PackedRow.takeCheckpoint`).
                const packed_cp: ?SSMCheckpoint = if (self.packed_row) |row| row.takeCheckpoint(final_abs) else null;
                const cp = packed_cp orelse try generate_mod.capturePrefillCheckpoint(allocator, xfm, ctx, self.arch_request, final_abs, options.write_through_hook != null);
                self.ssm_checkpoints.append(allocator, cp) catch |e| {
                    var doomed = cp;
                    doomed.deinit(allocator);
                    return e;
                };
                // DeepSeek's shared point leaves before the final span appends to the rows it views.
                if (options.write_through_hook) |wt| {
                    self.checkReaders(final_abs);
                    if (self.shared_prefix or prefix_arch.restorePointModel(xfm)) wt.call(wt.ctx, final_abs, self.ssm_checkpoints.items, true);
                }

                self.ssm_cp_peak = @max(self.ssm_cp_peak, @as(u32, @intCast(self.ssm_checkpoints.items.len)));
                // The head's own QSA leftover at this position: its ring is 32 rows and
                // the clamp back to this checkpoint comes a whole generated tail later.
                if (self.mtp_active and self.mtp_history_started) {
                    self.mtp_cache.?.activate();
                    arch_state.markHeadCheckpointLogged(xfm, final_abs -| self.mtp_position_base);
                }
                const freed = prefill_plan.thinHeld(allocator, &self.ssm_checkpoints, options.ssm_checkpoint_max, self.cp_thin, options.lean_points, options.lean_checkpoint_max);
                if (freed and mlx.engine.isStream(xfm.outStream())) {
                    if (xfm.config.static_ledger == null) mlx.engine.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes()) else mlx.engine.trim();
                }
            }
            // RAM readers can arrive during capture, before the final forward takes ownership of the points.
            if (options.write_through_hook == null) self.checkReaders(final_abs);
        }
    }

    /// Forwards the final span and samples the first token. The Generator owns the prompt copy, the restore points
    /// and the draft state from here.
    pub fn finish(self: *PrefillJob) !Generator {
        std.debug.assert(self.phase == .prefix_done);
        errdefer self.phase = .failed;
        try self.checkCancelled();
        const allocator = self.allocator;
        const xfm = self.xfm;
        const options = &self.options;
        const ctx = &self.ctx;
        // Chunked vision: the final-span forward continues the row scatter
        // where the chunk loop left it (an image ending in the final span
        // otherwise re-splices from row 0). One-shot engagement line — the
        // silent-no-op class.
        if (self.has_vision) {
            ctx.vision_splice_offset = self.vision_rows_consumed;
            if (self.vision_chunked and self.n_chunks > 1) log.debug("[vision] chunked prefill: {d} chunks, {d} placeholder rows consumed\n", .{ self.n_chunks, self.vision_rows_consumed });
        }

        // Process the final span — the last token, plus (under SSM
        // checkpointing) the snapshot-backoff tail held back from the chunk
        // loop. One forward, one weight sweep, logits sliced to the last
        // position so every consumer sees the classic [1, 1, V] shape.
        const tail_len: usize = self.prompt_ids.len - self.final_start;
        const last_shape = [_]c_int{ 1, @as(c_int, @intCast(tail_len)) };
        const last_input = try generate_mod.idsArray(xfm, @ptrCast(&self.ids_i32[self.final_start]), &last_shape);
        defer _ = mlx.mlx_array_free(last_input);

        // The MTP head needs the post-final-norm hidden as its first-step h_prev.
        // `forwardWithCapture` captures the LAST position regardless of span
        // length. When the span holds backed-off tokens the head's history must
        // also cover them (a hole right before the generation point is
        // acceptance-critical), so capture ALL positions and append.
        const need_capture = self.mtp_active;
        var captured_hidden: mlx.mlx_array = mlx.mlx_array_new();
        var has_captured_hidden = false;
        // A forward that fails may already have written the capture.
        errdefer _ = mlx.mlx_array_free(captured_hidden);
        const last_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
        const tail_mtp_capture = self.mtp_active and tail_len > 1 and (self.prompt_ids.len - 1) > self.mtp_start_pos;
        var tail_hidden_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail_hidden_all);
        // When packed prefill already ran the tail span, `forwardWithCaptureAll`/`forwardWithCapture`
        // set `ctx.capture_hidden`/`ctx.capture_hidden_all` and `forwardWith` reads them from `ctx.prefilled`.
        timeline.registerMainThread();
        const tail_rows: u16 = @intCast(@min(self.prompt_ids.len -| self.final_start, std.math.maxInt(u16)));
        const prev_tail_pp = mlx.engine.setPassPhase(.{ .kind = .prefill, .active_slots = 1, .total_rows = tail_rows });
        defer _ = mlx.engine.setPassPhase(prev_tail_pp);
        defer if (timeline.enabled()) {
            var extra: timeline.MemSnapshotExtra = .{
                .metal_alloc = metal.allocatedBytes(),
                .active_reqs = 1,
            };
            if (xfm.config.static_ledger) |l| {
                const snap = l.snapshot();
                extra.ledger_committed = snap.committed;
                extra.ledger_budget = snap.budget;
                extra.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
                extra.parked_bytes = snap.classBytes(.parked);
                extra.vision_attach = snap.of(.vision_attach);
            } else {
                extra.kv_bytes = kv_offload_types.slab_bytes.load(.monotonic);
            }
            timeline.recordMemSnapshotFull("prefill_done", extra);
        };
        const raw_logits = if (tail_mtp_capture) blk: {
            has_captured_hidden = true;
            break :blk try xfm.forwardWithCaptureAll(ctx, last_input, &captured_hidden, &tail_hidden_all);
        } else if (need_capture) blk: {
            has_captured_hidden = true;
            break :blk try xfm.forwardWithCapture(ctx, last_input, &captured_hidden);
        } else try xfm.forwardWith(ctx, last_input);
        if (options.prefill_progress_abs) |p| p.store(@intCast(self.prompt_ids.len + self.ssm_cp_offset), .monotonic);
        if (options.prefill_progress_ms) |p| p.store(self.prefill_sw.read() / std.time.ns_per_ms, .monotonic);
        // The prefill's last logits are this function's until a path frees them or hands them to the Generator.
        var held = raw_logits;
        errdefer if (held.ctx != null) {
            _ = mlx.mlx_array_free(held);
        };
        // History entries for the held-back span: (hidden[j], token[j+1]) for
        // j in [final_start, prefix_len) — same pairing as the chunk loop.
        // The last row's pair (hidden[last], t1) is appended by the first
        // nextMtp round, exactly as before.
        if (tail_mtp_capture) {
            const tail_skip = self.mtp_start_pos -| self.final_start;
            if (!self.mtp_history_started) {
                std.debug.assert(self.mtp_cache.?.step() == 0);
                self.mtp_position_base = self.ssm_cp_offset + self.final_start + tail_skip;
                self.mtp_history_started = true;
            }
            var tail_hist_hidden = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail_hist_hidden);
            const all_shape = mlx.getShape(tail_hidden_all);
            const start = [_]c_int{ 0, @intCast(tail_skip), 0 };
            const stop = [_]c_int{ all_shape[0], @intCast(tail_len - 1), all_shape[2] };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&tail_hist_hidden, tail_hidden_all, &start, 3, &stop, 3, &strides, 3, xfm.s));
            const tail_mrope_ctx: ?mtp_mod.MropeContext = if (arch_state.mropeOf(&ctx.arch_ctx)) |positions| .{
                .pos = positions.pos,
                .total = positions.total,
                .delta = positions.delta,
                .base = self.mtp_position_base,
            } else null;
            try options.mtp.?.appendHistory(
                xfm,
                &self.mtp_cache.?,
                self.prompt_ids[self.final_start + tail_skip + 1 .. self.prompt_ids.len],
                tail_hist_hidden,
                @intCast(self.mtp_cache.?.step()),
                tail_mrope_ctx,
                allocator,
            );
        } else if (self.mtp_active and !self.mtp_history_started) {
            const abs_after_prefill = @max(self.ssm_cp_offset + self.prompt_ids.len, ctx.moe_seq_offset.*);
            self.mtp_position_base = abs_after_prefill -| 1;
        }
        // Slice to the last position when the returned logits span more than one row,
        // copying into a decode-sized fixed ring so wide/final-span logits buffers release immediately.
        const lshape = mlx.getShape(raw_logits);
        const logits = if (tail_len == 1 or lshape[1] == 1) raw_logits else blk: {
            defer _ = mlx.mlx_array_free(raw_logits);
            held = .{ .ctx = null };
            const glue = try arch_cooler.beginGlue(xfm);
            errdefer glue.abort();
            var sliced = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sliced);
            const start = [_]c_int{ 0, lshape[1] - 1, 0 };
            const stop = [_]c_int{ lshape[0], lshape[1], lshape[2] };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&sliced, raw_logits, &start, 3, &stop, 3, &strides, 3, xfm.outStream()));
            try glue.keep(&sliced);
            try glue.end();
            break :blk sliced;
        };
        held = logits;
        if (self.trace_enabled) {
            const last_ns = self.prefill_sw.read() - last_start_ns;
            const total_ns = self.prefill_sw.read();
            const ms = std.time.ns_per_ms;
            log.debug(
                "  [prefill-trace] tokens={d} chunks={d} chunk_size={d} chunk_widths={d}..{d} chunked={d}ms eval={d}ms last_token={d}ms total={d}ms{s}\n",
                .{
                    self.prompt_ids.len,
                    self.n_chunks,
                    self.prefill_chunk,
                    self.adapt_state.width_min,
                    self.adapt_state.width_max,
                    self.chunked_ns / ms,
                    self.eval_ns / ms,
                    last_ns / ms,
                    total_ns / ms,
                    if (need_capture) " [capture-hidden]" else "",
                },
            );
        }

        // The prefill's clock stops when this returns: a first token that may not read the tail logits (masked later,
        // or forced) would leave their passes for the first decode read to wait on.
        if (self.sampling.constraint != null or self.sampling.call_force != null) try waitWritten(logits);

        // Constrained generation skips the lazy first-sample fast path: we cannot
        // sample the first token until we have applied the grammar mask, and we
        // cannot pipeline because grammar advancement depends on the realized id.
        if (self.sampling.constraint != null) {
            // Grammar-constrained requests never speculate; release the MTP
            // history cache if dispatch enabled it anyway.
            if (self.mtp_cache) |*mc| {
                mc.deinit();
                self.mtp_cache = null;
            }
            var gen = Generator{
                .opts = self.round_opts,
                .xfm = xfm,
                .model_has_mtp = options.model_has_mtp,
                .ctx = ctx.*,
                .tok = self.tok,
                .next_token_id = 0,
                .step = 0,
                .max_tokens = self.max_tokens,
                .sampling = self.sampling,
                .prompt_tokens = @intCast(self.prompt_ids.len),
                .completion_tokens = 0,
                .finish_reason = "length",
                .done = false,
                .eos_token_ids = self.eos_token_ids,
                .generated_ids = std.ArrayList(u32).empty,
                .timeout_ns = 0,
                .timer = io_util.Stopwatch.init(self.io),
                .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
                .has_last_hidden = has_captured_hidden,
                .prompt_ids_owned = self.prompt_owned.?,
                .prompt_ids_alloc = allocator,
                .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                .drafter_on = options.drafter_enabled and drafter_rows.eligible(self.sampling),
                .drafter_diag = drafter.drafterDiag(xfm),
                .drafter_policy = drafter_rows.Policy.initWithPriors(depth_bounds.shared().active, drafter.stageBlock(xfm), drafter.soloCostPriors(xfm)),
            };
            gen.pending = .{ .logits = logits };
            held = .{ .ctx = null };
            self.handOver(&gen);
            return gen;
        }

        // A forced tool call decides each successor after its predecessor is
        // known, which no draft path does: drafts never start for it.
        if (self.sampling.call_force != null) {
            if (self.mtp_cache) |*mc| {
                mc.deinit();
                self.mtp_cache = null;
            }
        }

        // MTP path: sample synchronously and DO NOT pre-forward the sampled token.
        // The first nextMtp call needs the cache at exactly prompt_len (last prompt
        // token forwarded; first sampled token deferred).
        if (self.sampling.call_force == null and self.mtp_active) {
            const sample_lazy = try generate_mod.firstSample(xfm, logits, self.sampling);
            defer _ = mlx.mlx_array_free(sample_lazy);
            _ = mlx.mlx_array_free(logits);
            held = .{ .ctx = null };
            try mlx.check(mlx.mlx_array_eval(sample_lazy));
            var first_val: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&first_val, sample_lazy));

            const mtp_cost_surface: spec_kind.MtpCostSurface = options.mtp.?.costSurface(xfm, ctx.cache.config);
            const mtp_cap = mtp_policy.resolveMtpDepthCapForSurface(options.mtp_depth, mtp_cost_surface);
            var gen = Generator{
                .opts = self.round_opts,
                .xfm = xfm,
                .model_has_mtp = options.model_has_mtp,
                .ctx = ctx.*,
                .tok = self.tok,
                .next_token_id = @intCast(first_val),
                .step = 0,
                .max_tokens = self.max_tokens,
                .sampling = blk: {
                    var sp = self.sampling;
                    sp.draw = 1; // t1 above was draw 0
                    break :blk sp;
                },
                .prompt_tokens = @intCast(self.prompt_ids.len),
                .completion_tokens = 0,
                .finish_reason = "length",
                .done = false,
                .eos_token_ids = self.eos_token_ids,
                .generated_ids = std.ArrayList(u32).empty,
                .timeout_ns = 0,
                .timer = io_util.Stopwatch.init(self.io),
                .last_hidden = if (need_capture) captured_hidden else mlx.mlx_array_new(),
                .has_last_hidden = need_capture,
                .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                .prompt_ids_owned = self.prompt_owned.?,
                .prompt_ids_alloc = allocator,
                .drafter_block_size = options.drafter_block_size,
                .mtp = options.mtp,
                .mtp_cache = self.mtp_cache,
                .mtp_position_base = self.mtp_position_base,
                .mtp_depth = mtp_cap,
                .mtp_depth_free = if (xfm.spec.mtp_depth_free != 0) xfm.spec.mtp_depth_free else mtp_policy.mtpDepthCapFree(options.mtp_depth),
                .mtp_ev_costs = mtp_cost_surface.ev_costs,
                // Start at the floor (depth 1 by default) and climb with evidence:
                // the cheap depth is the safe default (1.11x on cold/creative
                // content), and hot workloads promote within ~8 rounds.
                .mtp_depth_current = depth_bounds.floorFor(depth_bounds.shared().active, mtp_cap),
            };
            self.mtp_cache = null; // ownership transferred to the Generator
            // `pending` left empty — the lazy pipeline is
            // skipped under drafter / MTP. The speculative `next*` paths
            // drive every subsequent step with predictable cache offset.
            self.handOver(&gen);
            return gen;
        }

        // Phase 2: scheduler-managed slots ask init to sample t1 synchronously
        // and skip the lazy pre-forward. Cache lands at prompt_len with t1 NOT
        // in cache — matches `forwardBatchedDecode`'s expectation and
        // the drafter init path's invariant. Generator.next's transition
        // shim handles the bootstrap on the first decode tick.
        if (options.skip_lazy_preforward or options.drafter_enabled) {
            const sample_lazy = try generate_mod.firstSample(xfm, logits, self.sampling);
            defer _ = mlx.mlx_array_free(sample_lazy);
            try mlx.check(mlx.mlx_array_eval(sample_lazy));
            var first_val: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&first_val, sample_lazy));
            var pending_lp: ?TokenLogprob = if (options.top_logprobs) |lp_k|
                try generate_mod.computeTokenLogprob(allocator, logits, xfm.outStream(), @intCast(first_val), lp_k, self.tok.definedVocabSize())
            else
                null;
            errdefer if (pending_lp) |lp| lp.deinit(allocator);
            _ = mlx.mlx_array_free(logits);
            held = .{ .ctx = null };

            var gen = Generator{
                .opts = self.round_opts,
                .xfm = xfm,
                .model_has_mtp = options.model_has_mtp,
                .ctx = ctx.*,
                .tok = self.tok,
                .next_token_id = @intCast(first_val),
                .step = 0,
                .max_tokens = self.max_tokens,
                .sampling = blk: {
                    var sp = self.sampling;
                    sp.draw = 1; // t1 above was draw 0
                    break :blk sp;
                },
                .prompt_tokens = @intCast(self.prompt_ids.len),
                .completion_tokens = 0,
                .finish_reason = "length",
                .done = false,
                .eos_token_ids = self.eos_token_ids,
                .generated_ids = std.ArrayList(u32).empty,
                .timeout_ns = 0,
                .timer = io_util.Stopwatch.init(self.io),
                .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
                .has_last_hidden = has_captured_hidden,
                .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                .prompt_ids_owned = self.prompt_owned.?,
                .prompt_ids_alloc = allocator,
                .drafter_on = options.drafter_enabled and drafter_rows.eligible(self.sampling),
                .drafter_diag = drafter.drafterDiag(xfm),
                .drafter_policy = drafter_rows.Policy.initWithPriors(depth_bounds.shared().active, drafter.stageBlock(xfm), drafter.soloCostPriors(xfm)),
                .top_logprobs = options.top_logprobs,
                .pending_logprob = pending_lp,
            };
            pending_lp = null;
            self.handOver(&gen);
            return gen;
        }

        // Regular path: sample first token lazily, then build the next forward pass
        const lazy_token = try generate_mod.firstSample(xfm, logits, self.sampling);
        defer _ = mlx.mlx_array_free(lazy_token);

        const next_logits = try generate_mod.lazyForward(xfm, ctx, lazy_token, ctx.argmax_only);
        errdefer _ = mlx.mlx_array_free(next_logits);

        // Async-eval the decode pipeline (single-token graphs, much smaller)
        {
            const host = mlx.engine.enter(xfm.outStream());
            defer host.end();
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lazy_token);
            _ = mlx.mlx_vector_array_append_value(eval_vec, next_logits);
            _ = mlx.mlx_async_eval(eval_vec);
        }

        // Sync to get the first token value
        try mlx.check(mlx.mlx_array_eval(lazy_token));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy_token));
        _ = mlx.mlx_array_free(logits);
        held = .{ .ctx = null };

        var gen = Generator{
            .opts = self.round_opts,
            .xfm = xfm,
            .model_has_mtp = options.model_has_mtp,
            .ctx = ctx.*,
            .tok = self.tok,
            .next_token_id = @intCast(val),
            .step = 0,
            .max_tokens = self.max_tokens,
            .sampling = blk: {
                var sp = self.sampling;
                sp.draw = 1; // t1 above was draw 0
                break :blk sp;
            },
            .prompt_tokens = @intCast(self.prompt_ids.len),
            .completion_tokens = 0,
            .finish_reason = "length",
            .done = false,
            .eos_token_ids = self.eos_token_ids,
            .generated_ids = std.ArrayList(u32).empty,
            .timeout_ns = 0,
            .timer = io_util.Stopwatch.init(self.io),
            .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
            .has_last_hidden = has_captured_hidden,
            .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
            .prompt_ids_owned = self.prompt_owned.?,
            .prompt_ids_alloc = allocator,
        };

        gen.pending = .{ .logits = next_logits };

        self.handOver(&gen);
        return gen;
    }

    /// Gives `g`, which `finish` built around the prompt copy, the restore points too. Every path of `finish`
    /// calls this once before it returns, so `deinit` frees neither.
    fn handOver(self: *PrefillJob, g: *Generator) void {
        g.ssm_checkpoints = self.ssm_checkpoints;
        g.ssm_cp_peak = self.ssm_cp_peak;
        g.ssm_checkpoint_alloc = self.allocator;
        self.ssm_checkpoints = .empty;
        g.prediction_ids_owned = self.prediction_owned;
        self.prediction_owned = &.{};
        self.prompt_owned = null;
        self.phase = .finished;
    }

    pub fn deinit(self: *PrefillJob) void {
        const allocator = self.allocator;
        // Release any untaken packed-group spans/checkpoint if this job aborted or was cancelled mid-group,
        // unpinning Cooler fixed-ring slots and allowing `closePackedGroupIfDone` to close the group cleanly.
        if (self.packed_row) |row| {
            self.ctx.prefilled = null;
            if (self.options.packed_group) |raw_group| {
                const group: *PackedGroup = @ptrCast(@alignCast(raw_group));
                if (group.gen == self.packed_row_gen and row.job == self) {
                    row.deinit(allocator);
                }
            }
            self.packed_row = null;
        }
        if (self.mtp_cache) |*mc| {
            mc.deinit();
            self.mtp_cache = null;
        }
        for (self.ssm_checkpoints.items) |*cp| cp.deinit(allocator);
        self.ssm_checkpoints.deinit(allocator);
        self.ssm_checkpoints = .empty;
        if (self.prompt_owned) |owned| {
            allocator.free(owned);
            self.prompt_owned = null;
        }
        if (self.prediction_owned.len > 0) {
            allocator.free(self.prediction_owned);
            self.prediction_owned = &.{};
        }
        if (self.ids_i32.len > 0) {
            allocator.free(self.ids_i32);
            self.ids_i32 = &.{};
        }
        self.phase = .finished;
    }
};

/// Prefill the prompt and prepare for token-by-token generation.
/// Backwards-compatible — prefer `initWithOptions` for new callers.
pub fn init(
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
) !Generator {
    return initWithOptions(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling, eos_token_ids, .{});
}

pub fn initWithOptions(
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling_in: sampler.SamplingParams,
    eos_token_ids: []const u32,
    options_in: Generator.InitOptions,
) !Generator {
    return initPricingWidth(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling_in, eos_token_ids, options_in, null);
}

/// A whole prefill whose every chunk's width `pricing` prices, as the scheduler's loop does between two steps.
pub fn initPricingWidth(
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling_in: sampler.SamplingParams,
    eos_token_ids: []const u32,
    options_in: Generator.InitOptions,
    pricing: ?Generator.WidthPricing,
) !Generator {
    var options = options_in;
    options.width_priced = pricing != null;
    var job = try PrefillJob.init(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling_in, eos_token_ids, options);
    defer job.deinit();
    while (true) {
        if (pricing) |p| {
            try job.repriceWidth(p);
            job.confirmWiden(p);
        }
        if (try job.step(0) == .done) break;
    }
    return job.finish();
}

/// Convenience: generate all tokens at once (non-streaming).
pub fn generate(
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    timeout_ns: u64,
) !GenerationResult {
    var timer = io_util.Stopwatch.init(io);
    var gen = try initWithOptions(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling, eos_token_ids, .{});
    gen.timeout_ns = timeout_ns;
    defer gen.deinit(allocator);

    const prefill_ns = timer.read();
    const prefill_tps: f64 = if (prefill_ns > 0)
        @as(f64, @floatFromInt(prompt_ids.len)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(prefill_ns))
    else
        0.0;
    log.debug("Prefill: {d}ms ({d} tokens, {d:.3} tok/s)\n", .{
        prefill_ns / std.time.ns_per_ms,
        prompt_ids.len,
        prefill_tps,
    });

    var output_ids = std.ArrayList(u32).empty;
    defer output_ids.deinit(allocator);

    timer.reset();
    while (try gen.next(allocator)) |token_id| {
        try output_ids.append(allocator, token_id);
    }

    const decode_ns = timer.read();
    const num_decoded = output_ids.items.len;
    const decode_tps: f64 = if (decode_ns > 0)
        @as(f64, @floatFromInt(num_decoded)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(decode_ns))
    else
        0.0;
    log.debug("Decode: {d}ms ({d} tokens, {d:.3} tok/s)\n", .{
        decode_ns / std.time.ns_per_ms,
        num_decoded,
        decode_tps,
    });

    const text = try tok.decode(allocator, output_ids.items);
    errdefer allocator.free(text);
    const token_ids = try output_ids.toOwnedSlice(allocator);

    return .{
        .text = text,
        .token_ids = token_ids,
        .prompt_tokens = gen.prompt_tokens,
        .completion_tokens = gen.completion_tokens,
        .finish_reason = gen.finish_reason,
        .finish_details = gen.finish_details,
        .prefill_tps = prefill_tps,
        .decode_tps = decode_tps,
    };
}

/// `pool_in_use` and `pool_in_use_peak`: the engine pool's bytes in use now and at its fullest, free buffers left out:
/// what a Cooler bill prices.
const PrefillMem = struct { active: usize, cache: usize, peak: usize, pool_in_use: usize, pool_in_use_peak: usize };

fn prefillMem() PrefillMem {
    return .{ .active = gpu_mem.activeBytes(), .cache = gpu_mem.cacheBytes(), .peak = gpu_mem.peakBytes(), .pool_in_use = mlx.engine.poolTotal() - mlx.engine.poolFree(), .pool_in_use_peak = mlx.engine.poolPeak(.process) };
}

fn formatPrefillMemLine(buf: []u8, pos: usize, end: usize, eval_ms: u64, mem: PrefillMem) []const u8 {
    return std.fmt.bufPrint(buf, "  [prefill-trace] mem pos={d} end={d} eval_ms={d} active_bytes={d} cache_bytes={d} peak_bytes={d} pool_in_use_bytes={d} pool_in_use_peak_bytes={d}\n", .{
        pos,
        end,
        eval_ms,
        mem.active,
        mem.cache,
        mem.peak,
        mem.pool_in_use,
        mem.pool_in_use_peak,
    }) catch "";
}

test "prefill-trace mem line names active_bytes, cache_bytes and the engine pool's in-use bytes and peak" {
    var buf: [256]u8 = undefined;
    const line = formatPrefillMemLine(&buf, 8192, 16384, 12, .{ .active = 11, .cache = 22, .peak = 33, .pool_in_use = 55, .pool_in_use_peak = 44 });
    try std.testing.expect(std.mem.indexOf(u8, line, "pool_in_use_bytes=55") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "pool_in_use_peak_bytes=44") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "active_bytes=11") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "cache_bytes=22") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "peak_bytes=33") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "eval_ms=12") != null);
}

test "shared prefill: a reader arriving during checkpoint capture sees the handoff" {
    var job: PrefillJob = undefined;
    var point = [_]SSMCheckpoint{.{ .pos = 4096, .layers = &.{} }};
    job.ssm_checkpoints = .initBuffer(&point);
    job.ssm_checkpoints.items.len = 1;
    job.shared_prefix = false;
    job.ssm_cp_offset = 2048;
    job.pos = 2048;
    job.loop_end = job.pos;
    job.want_ssm_cp = true;
    job.options = .{};
    job.adapt_state = .{};
    var xfm = @import("test_support.zig").testTrunk("");
    job.xfm = &xfm;
    job.readers = .{ .scheduler = &job, .slot = &job, .waiting = struct {
        fn waiting(raw: *anyopaque, _: *anyopaque, pos: usize) bool {
            const j: *PrefillJob = @ptrCast(@alignCast(raw));
            return j.ssm_checkpoints.items[0].pos == pos;
        }
    }.waiting };
    try job.closePrefix();
    try testing.expect(job.shared_prefix);
}

test "PrefillJob.step returns error.Cancelled on a 1-token prompt and at pos == loop_end with salvage" {
    var cancel = std.atomic.Value(bool).init(true);
    var sink: Generator.CancelledCheckpointSink = .{};
    defer sink.deinit();

    // 1-token prompt: step must return error.Cancelled before setting prefix_done (and salvage nothing since pos == 0).
    var job1: PrefillJob = undefined;
    job1.allocator = testing.allocator;
    job1.phase = .stepping;
    job1.prompt_ids = &.{42};
    job1.loop_end = 0;
    job1.pos = 0;
    job1.ssm_cp_offset = 10;
    job1.ssm_checkpoints = .empty;
    job1.options = .{ .cancel_flag = &cancel, .cancelled_checkpoint_sink = &sink };
    try expectError(error.Cancelled, job1.step(0));
    try testing.expectEqual(@as(usize, 0), sink.forwarded);

    // pos == loop_end after chunks forwarded: step must abort before closePrefix and salvage forwarded progress.
    var job2: PrefillJob = undefined;
    job2.allocator = testing.allocator;
    job2.phase = .stepping;
    job2.prompt_ids = &.{ 1, 2, 3 };
    job2.loop_end = 2;
    job2.pos = 2;
    job2.ssm_cp_offset = 10;
    job2.want_ssm_cp = false;
    job2.adapt_state = .{ .width_min = 1, .width_max = 1 };
    job2.ssm_checkpoints = .empty;
    job2.ctx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    job2.options = .{ .cancel_flag = &cancel, .cancelled_checkpoint_sink = &sink };
    try expectError(error.Cancelled, job2.step(0));
    try testing.expectEqual(@as(usize, 12), sink.forwarded);

    // Cancelled between step() returning .done and finish() (interleaved yieldBeforePrefillFinish):
    // finish() must abort before running the final span, salvage forwarded progress, and mark .failed.
    sink.forwarded = 0;
    var job3: PrefillJob = undefined;
    job3.allocator = testing.allocator;
    job3.phase = .prefix_done;
    job3.pos = 4;
    job3.ssm_cp_offset = 10;
    job3.ssm_checkpoints = .empty;
    job3.options = .{ .cancel_flag = &cancel, .cancelled_checkpoint_sink = &sink };
    try expectError(error.Cancelled, job3.finish());
    try testing.expectEqual(.failed, job3.phase);
    try testing.expectEqual(@as(usize, 14), sink.forwarded);
}

test "PrefillJob transitions to .failed on error in step and allows idempotent deinit" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const first = arch_vtable.all()[0];
    const tag = first.tag;
    const model_type = first.model_types[0];
    var xfm = @import("test_support.zig").testTrunk(model_type);
    xfm.arch = tag;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slot_kv = try KVCache.init(a, 1);
    defer slot_kv.deinit();
    var slot_off: usize = 0;
    const ctx: ForwardCtx = .{
        .cache = &slot_kv,
        .moe_seq_offset = &slot_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    var cancelled = std.atomic.Value(bool).init(true);
    var job = try PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &.{ 1, 2 },
        4,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = ctx, .pinned_prefill_chunk = 1, .cancel_flag = &cancelled },
    );
    defer job.deinit();
    try testing.expectEqual(.stepping, job.phase);
    try expectError(error.Cancelled, job.step(0));
    try testing.expectEqual(.failed, job.phase);
    job.deinit();
    try testing.expectEqual(.finished, job.phase);
    job.deinit();
    try testing.expectEqual(.finished, job.phase);
}

test "prefill_job: stepChunkWidth drops to interleave_chunk beside decoders and widens back to 8192 when idle" {
    const cur_chunk: usize = 8192;
    const interleave: usize = 2048;
    const loop_end: usize = 40_000;
    const cp_grid: usize = 32768;

    // 1. Idle -> 8192, decoder arrives -> 2048, decoder finishes -> immediately widens back to 8192.
    try testing.expectEqual(@as(usize, 8192), stepChunkWidth(cur_chunk, 0));
    try testing.expectEqual(@as(usize, 2048), stepChunkWidth(cur_chunk, interleave));
    try testing.expectEqual(@as(usize, 8192), stepChunkWidth(cur_chunk, 0));

    // Walk chunk boundaries under alternating idle/active-decoder schedule; cur_chunk stays 8192.
    const caps = [_]usize{ 0, interleave, interleave, 0, 0 };
    var pos: usize = 0;
    var widths: [caps.len]usize = undefined;
    for (caps, 0..) |cap, i| {
        const step = stepChunkWidth(cur_chunk, cap);
        const end = prefill_plan.chunkEndFor(true, pos, loop_end, step, true, cp_grid, 0, false);
        widths[i] = end - pos;
        pos = end;
    }
    try testing.expectEqualSlices(usize, &.{ 8192, 2048, 2048, 8192, 8192 }, &widths);
}

test "prefill_job: aheadMinRows clamps by interleave_cap_floor to protect CED tailUnread" {
    const max_u = std.math.maxInt(usize);
    // Disabled or at/past loop_end -> 0.
    try testing.expectEqual(@as(usize, 0), aheadMinRows(false, 2048, 8192, 4096, max_u, 128));
    try testing.expectEqual(@as(usize, 0), aheadMinRows(true, 8192, 8192, 8193, max_u, 128));
    // Default interleave (floor=0 or 2048): preserves full next chunk width > 128 (CED extendState stays active).
    try testing.expectEqual(@as(usize, 2048), aheadMinRows(true, 2048, 8192, 4096, max_u, 0));
    try testing.expectEqual(@as(usize, 2048), aheadMinRows(true, 2048, 8192, 6144, max_u, 2048));
    // Adaptive interleave floor=128: clamps ahead_min_rows to 128 so DSv4.1 window=128 never skips decoder rings
    // before a subsequent 128-row adaptive chunk.
    try testing.expectEqual(@as(usize, 128), aheadMinRows(true, 2048, 8192, 4096, max_u, 128));
    try testing.expectEqual(@as(usize, 128), aheadMinRows(true, 2048, 8192, 4096, 512, 128));
    // Remaining chunk narrower than floor still wins.
    try testing.expectEqual(@as(usize, 64), aheadMinRows(true, 8128, 8192, 8192, max_u, 128));
}

test "prefill_job: SUSHI_VISION_CHUNKED=0 respects static_prefill_chunk and keeps vision splice chunked" {
    const loop_end: usize = 20_000; // exceeds 16384 Cooler ids_rows limit

    // Static-bill Cooler load (static_prefill_chunk = 4096): kill switch must NOT widen to loop_end
    // and must keep vision_chunked = true so vision_rows_consumed advances across chunks.
    const static_vc = resolveVisionChunking(true, false, 4096, 4096, loop_end);
    try testing.expect(static_vc.vision_chunked);
    try testing.expectEqual(@as(usize, 4096), static_vc.default_chunk);
    try testing.expect(static_vc.adapt_chunked);

    var pos: usize = 0;
    var chunks: usize = 0;
    while (pos < loop_end) {
        const end = prefill_plan.chunkEndFor(true, pos, loop_end, static_vc.default_chunk, false, 0, 0, false);
        try testing.expect(end > pos);
        try testing.expect(end - pos <= 4096);
        pos = end;
        chunks += 1;
    }
    try testing.expectEqual(@as(usize, 5), chunks);

    // Non-static-bill load (static_prefill_chunk == 0): kill switch still restores whole-prompt forward.
    const dynamic_vc = resolveVisionChunking(true, false, 0, 4096, loop_end);
    try testing.expect(!dynamic_vc.vision_chunked);
    try testing.expectEqual(loop_end, dynamic_vc.default_chunk);
    try testing.expect(!dynamic_vc.adapt_chunked);

    // Default chunked vision (enabled = true) and text-only prompts behave identically.
    const default_vc = resolveVisionChunking(true, true, 0, 4096, loop_end);
    try testing.expect(default_vc.vision_chunked);
    try testing.expectEqual(@as(usize, 4096), default_vc.default_chunk);
    try testing.expect(default_vc.adapt_chunked);

    const text_vc = resolveVisionChunking(false, false, 4096, 4096, loop_end);
    try testing.expect(!text_vc.vision_chunked);
    try testing.expectEqual(@as(usize, 4096), text_vc.default_chunk);
    try testing.expect(text_vc.adapt_chunked);
}

/// Whether `forwardChunk` may ask the architecture to widen `base_step` into a grouped macro prefill step.
fn groupedPrefillAllowed(
    grouped_prefill: bool,
    has_pack_end: bool,
    cap: usize,
    has_vision: bool,
    vision_chunked: bool,
    mtp_active: bool,
    macro_captures: bool,
    mtp_start_pos: usize,
    pos: usize,
) bool {
    return grouped_prefill and !has_pack_end and cap == 0 and (!has_vision or vision_chunked) and (!mtp_active or (macro_captures and mtp_start_pos <= pos));
}

test "prefill_job: grouped_prefill defaults on for served requests and disables macro widening when false" {
    const default_opts: Generator.InitOptions = .{};
    try testing.expect(default_opts.grouped_prefill);

    // Served text / chunked-vision / capturing-MTP requests allow grouped macro prefill.
    try testing.expect(groupedPrefillAllowed(default_opts.grouped_prefill, false, 0, false, false, false, false, 0, 0));
    try testing.expect(groupedPrefillAllowed(default_opts.grouped_prefill, false, 0, true, true, false, false, 0, 0));
    try testing.expect(groupedPrefillAllowed(default_opts.grouped_prefill, false, 0, false, false, true, true, 128, 128));

    // Bill-checked warm requests (`grouped_prefill = false`) always stay on plain chunks.
    try testing.expect(!groupedPrefillAllowed(false, false, 0, false, false, false, false, 0, 0));
    try testing.expect(!groupedPrefillAllowed(false, false, 0, false, false, true, true, 0, 0));

    // Existing guards still decline grouped macro prefill cleanly.
    try testing.expect(!groupedPrefillAllowed(true, true, 0, false, false, false, false, 0, 0));
    try testing.expect(!groupedPrefillAllowed(true, false, 1024, false, false, false, false, 0, 0));
    try testing.expect(!groupedPrefillAllowed(true, false, 0, true, false, false, false, 0, 0));
    try testing.expect(!groupedPrefillAllowed(true, false, 0, false, false, true, false, 0, 0));
    try testing.expect(!groupedPrefillAllowed(true, false, 0, false, false, true, true, 128, 64));
}

/// Whether a capturing macro prefill group may run past interior checkpoint boundaries (capturing them itself).
fn macroSpansPoints(
    macro_captures: bool,
    step_chunk: usize,
    base_step: usize,
    has_arch_request: bool,
    want_ssm_cp: bool,
    ssm_cp_stride: usize,
    cp_grid: usize,
    abs_pos: usize,
) bool {
    return macro_math.macroSpansPoints(macro_captures, step_chunk, base_step, has_arch_request, want_ssm_cp, ssm_cp_stride, cp_grid, abs_pos);
}

/// Like `prefill_plan.chunkEndFor`, but never tail-merges an off-ledger macro step (`step_chunk > base_step`)
/// past `pos + step_chunk`: with a windowless macro arch (`min_tail = 16`), a merged `17..511`-row tail would
/// survive `clampMacroTail` and overflow the headroom-priced `step_chunk` / `MAX_CHUNKS`.
fn macroChunkEnd(
    static_prefill: bool,
    pos: usize,
    loop_end: usize,
    step_chunk: usize,
    base_step: usize,
    want_ssm_cp: bool,
    ssm_cp_stride: usize,
    ssm_cp_offset: usize,
    width_is_adaptive: bool,
) usize {
    return prefill_plan.chunkEndFor(static_prefill or step_chunk > base_step, pos, loop_end, step_chunk, want_ssm_cp, ssm_cp_stride, ssm_cp_offset, width_is_adaptive);
}

fn nextMacroAheadEnd(
    static_prefill: bool,
    use_macro_host: bool,
    macro_captures: bool,
    end: usize,
    loop_end: usize,
    ahead_step: usize,
    base_step: usize,
    has_arch_request: bool,
    want_ssm_cp: bool,
    ssm_cp_stride: usize,
    cp_grid: usize,
    ssm_cp_offset: usize,
    width_is_adaptive: bool,
    sliding_window: usize,
    decode_rows_max: usize,
) usize {
    if (use_macro_host and macroSpansPoints(macro_captures, ahead_step, base_step, has_arch_request, want_ssm_cp, ssm_cp_stride, cp_grid, end + ssm_cp_offset)) {
        var next_end = @min(end + ahead_step, loop_end);
        if (next_end - end > base_step) {
            next_end = macro_math.clampMacroTail(end, next_end, base_step, macro_math.minTailRows(sliding_window, decode_rows_max));
        }
        return next_end;
    }
    return macroChunkEnd(static_prefill, end, loop_end, ahead_step, base_step, want_ssm_cp, ssm_cp_stride, ssm_cp_offset, width_is_adaptive);
}

test "prefill_job: macroChunkEnd never tail-merges an off-ledger macro step past step_chunk" {
    // Off-ledger (`static_prefill = false`) macro step (`step_chunk = 8192 > base_step = 2048`)
    // at off-grid offset (`ssm_cp_offset = 1000`, `ssm_cp_stride = 32768`): must NOT absorb 300-row tail past 8192.
    try testing.expectEqual(@as(usize, 8192), macroChunkEnd(false, 0, 8192 + 300, 8192, 2048, true, 32768, 1000, false));
    try testing.expectEqual(@as(usize, 4096), macroChunkEnd(false, 0, 4096 + 300, 4096, 2048, false, 0, 0, false));
    // Non-macro off-ledger step (`step_chunk == base_step`) still merges a short tail normally.
    try testing.expectEqual(@as(usize, 2048 + 300), macroChunkEnd(false, 0, 2048 + 300, 2048, 2048, false, 0, 0, false));
    // Matching nextMacroAheadEnd when `macroSpansPoints == false` (off-grid restore) stays capped at `end + ahead_step`.
    try testing.expectEqual(@as(usize, 16384), nextMacroAheadEnd(false, true, true, 8192, 16384 + 300, 8192, 2048, true, true, 32768, 32768, 1000, false, 0, 16));
}

test "prefill_job: nextMacroAheadEnd matches next spanned macro group across checkpoint grid" {
    // Hy4.1-Flash 32K+ prefill: base_step=4096, step_chunk=16384, ssm_cp_stride=4096, cp_grid=8192.
    // Next macro group starting at 16384 spans to 32768 (not clamped to checkpoint boundary 20480!).
    try testing.expectEqual(@as(usize, 32768), nextMacroAheadEnd(true, true, true, 16384, 40000, 16384, 4096, false, true, 4096, 8192, 0, false, 512, 16));
    // Trailing tiny tail <= min_tail (512) clamps to exact multiple of base_step (16384 + 8192 = 24576).
    try testing.expectEqual(@as(usize, 24576), nextMacroAheadEnd(true, true, true, 16384, 24576 + 200, 16384, 4096, false, true, 4096, 8192, 0, false, 512, 16));
    // Windowless macro arch (Mistral 5: macroPrefillWindow == 0, min_tail = 16): keeps tails > 16, clamps <= 16.
    try testing.expectEqual(@as(usize, 20480), nextMacroAheadEnd(false, true, true, 16384, 20480 + 16, 16384, 4096, true, true, 4096, 4096, 0, false, 0, 16));
    try testing.expectEqual(@as(usize, 20480 + 17), nextMacroAheadEnd(false, true, true, 16384, 20480 + 17, 16384, 4096, true, true, 4096, 4096, 0, false, 0, 16));
    try testing.expectEqual(@as(usize, 20480 + 516), nextMacroAheadEnd(false, true, true, 16384, 20480 + 516, 16384, 4096, true, true, 4096, 4096, 0, false, 0, 16));
    // Non-macro chunk still clamps to ssm_cp_stride via chunkEndFor.
    try testing.expectEqual(@as(usize, 20480), nextMacroAheadEnd(true, false, true, 16384, 40000, 4096, 4096, false, true, 4096, 8192, 0, false, 512, 16));
}

test "prefill_job: macroSpansPoints gates interior capture on grid alignment, stride, and macro_captures" {
    // Non-capturing or non-widened paths never span points (whether SSM or arch_request).
    try testing.expect(!macroSpansPoints(false, 8192, 2048, false, true, 2048, 2048, 0));
    try testing.expect(!macroSpansPoints(false, 8192, 2048, true, true, 4096, 4096, 0));
    try testing.expect(!macroSpansPoints(true, 2048, 2048, false, true, 2048, 2048, 0));
    // Capturing arch_request models (hy4flash, mistral5) span aligned checkpoint boundaries.
    try testing.expect(macroSpansPoints(true, 8192, 2048, true, true, 2048, 2048, 0));
    try testing.expect(macroSpansPoints(true, 16384, 4096, true, true, 4096, 4096, 4096));
    // Without SSM checkpointing, capturing macro spans cleanly.
    try testing.expect(macroSpansPoints(true, 8192, 2048, false, false, 0, 0, 137));
    try testing.expect(macroSpansPoints(true, 8192, 2048, true, false, 0, 0, 137));
    // Aligned stride, cp_grid, and abs_pos allow spanning; misaligned cp_grid, zero stride, or off-grid pos decline.
    try testing.expect(macroSpansPoints(true, 8192, 2048, false, true, 2048, 2048, 4096));
    try testing.expect(macroSpansPoints(true, 8192, 2048, false, true, 4096, 4096, 2048));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, false, true, 0, 2048, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, false, true, 2048, 3072, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, false, true, 2048, 2048, 1000));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, true, true, 2048, 3072, 0));
    try testing.expect(!macroSpansPoints(true, 8192, 2048, true, true, 2048, 2048, 1000));
}
