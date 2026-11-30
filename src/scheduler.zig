//! Plan 01 Phase 2 — continuous-batching scheduler.
//!
//! Owns the single inference thread (the only thread that calls into mlx
//! ops; mlx 0.31.2 made GPU streams thread-local so the model weights are
//! bound to the thread that builds them in `Trunk.init`). Connection
//! threads parse HTTP, build prompt token ids, call
//! `submit()` and then loop on `Slot.waitNext()` to read generated tokens
//! one at a time. The state machines for tool-call detection, thinking
//! blocks, SSE streaming, etc. live on the connection thread, unchanged.
//!
//! Per-slot state (KVCache, moe_seq_offset, ssm_entries, vision_embeddings)
//! lives on `Slot` itself; each slot's `ForwardCtx` points at those fields,
//! and the `Generator` constructed for the slot stores the ctx so
//! `xfm.forwardWith(&self.ctx, ...)` routes through slot-local state. The
//! shared Trunk holds the weights only — single-writer-per-tick on
//! the inference thread guards correctness while many slots can be in
//! flight at once.
//!
//! Decode tick logic (the Phase 3 gate):
//!   * `active.len == 1` (the common single-stream case) → legacy path:
//!     `Generator.next` / `nextPld` / `nextDrafter` with the same lazy
//!     pipeline that today's serial path uses. Bit-identical to pre-Phase-2.
//!   * `active.len >= 2` → batched: `forwardBatchedDecode` produces N logits
//!     in one kernel pass, sampled per-slot. PLD / drafter are forced off in
//!     this path (the speculative paths assume a single in-flight slot's
//!     KV cache; expensive to interleave).
//!   * `cancelled` slots are skipped and culled from `decoding`.
//!
//! Output channel: each slot owns a dynamic token buffer (`out_buf: std.ArrayList(u32)`
//! + read cursor `out_idx`, guarded by `out_mu` with `out_cond`/`out_event`) the
//! inference thread appends into and the connection thread drains sequentially.
//! Generation end is signaled by `finished` / `error_code` / `cancelled` plus wakeup.

const forward_refusal_mod = @import("forward_refusal.zig");
const std = @import("std");
const test_note = @import("test_note.zig");
const testTrunk = @import("test_support.zig").testTrunk;
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("mlx.zig");
const mlx_pages = @import("mlx_pages.zig");
const arch_state = @import("arch/arch_state.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("tokenizer.zig");
const generate_mod = @import("generate.zig");
const spec_stats = @import("spec_stats.zig");
const cache_stats = @import("cache_stats.zig");
const rp_mod = @import("reasoning_protocol.zig");
const model_mod = @import("model.zig");
const chat_mod = @import("chat.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const restore_dump = @import("restore_dump.zig");
const metrics_mod = @import("metrics.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const disk_placement = @import("disk_placement.zig");
const model_registry_mod = @import("model_registry.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const model_settings = @import("model_settings.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const sleep_inhibit = @import("sleep_inhibit.zig");

const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const Generator = generate_mod.Generator;
const Drafter = @import("arch/drafter.zig").Drafter;
const SamplingParams = sampler.SamplingParams;
const dflash_mod = @import("dflash.zig");
const group_cost_mod = @import("mtp_group_cost.zig");
const expert_stream_mod = @import("expert_stream.zig");
const DflashModel = dflash_mod.DflashModel;
const ChatConfig = chat_mod.ChatConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const slot_outcome = @import("slot_outcome.zig");
const mtp_tick = @import("mtp_tick.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const slot_admission = @import("slot_admission.zig");
const services_mod = @import("scheduler/services.zig");
const vision_queue = @import("vision_queue.zig");
const model_load = @import("model_load.zig");
const bills = @import("bills.zig");
const sched = @import("arch/sched.zig");
const arch_prefix = @import("arch/prefix.zig");

/// A session row with `request_id` 0 is a cached entry, not a request, so live ids start at 1.
pub const first_request_id: u64 = 1;

/// Submit-time parameters. `prompt_ids` and `eos_token_ids` are duped into the
/// slot so callers can free their copies immediately. `vision_embeddings`
/// ownership transfers into the slot when non-null (the slot will free on
/// deinit); a `submit` that fails hands it to the inference thread to free.
/// Test seam: the next slot submitted under `cache_key` ends after `after` tokens as on its end-of-turn token
/// (one-shot), so a served test can end a tiny's turn inside its thought and no other request.
pub const EndTurnForTest = struct { cache_key: u64, after: u32 };

pub const SubmitParams = struct {
    /// The id its handler took when it read the request (`Scheduler.takeRequestId`), which its log lines carry
    /// from the first. Null: a request no line named before its submit takes one there.
    request_id: ?u64 = null,
    prompt_ids: []const u32,
    /// Full original prompt for the MTP lookup. When null, defaults to
    /// `prompt_ids` (the lookup table = full_prompt + generated).
    full_prompt: ?[]const u32 = null,
    cached_tokens: u32 = 0,
    has_tools: bool = false,
    /// The server's final resolved thinking mode after request overrides and
    /// model defaults. DFlash economics key off this, not tool presence.
    enable_thinking: bool = false,
    sampling: SamplingParams,
    eos_token_ids: []const u32,
    max_tokens: u32,
    timeout_ns: u64 = 0,
    enable_drafter: bool = false,
    /// DFlash assistant for this model. Rides the SAME `enable_drafter`
    /// request switch (a model loads at most ONE of drafter/dflash);
    /// `drafter_block_size` carries the dflash-resolved block size too.
    dflash: ?*DflashModel = null,
    drafter_block_size: u32 = 4,
    enable_mtp: bool = false,
    allow_batch_mtp: bool = true,
    return_progress: bool = false,
    mtp: ?Drafter = null,
    /// 0 = auto (see generate_mod.resolveMtpDepthCap).
    mtp_depth: u32 = 0,
    /// Vision embeddings spliced at image-token positions during prefill.
    /// Ownership transferred to the slot; freed on slot.deinit.
    vision_embeddings: ?mlx.mlx_array = null,
    /// The request's media, encoded after the prefix restore. Ownership transfers to the slot on a
    /// successful submit; a failed one frees it.
    deferred_media: ?*vision_queue.DeferredMedia = null,
    /// Prefix-cache key for the media under the placeholder tokens (0 = none).
    vision_key: u64 = 0,
    /// Per media block of `full_prompt`, its start and chained key
    /// (`prefix_cache.MediaSpan`). Borrowed; the slot keeps a copy.
    media_chain: []const prefix_cache_mod.MediaSpan = &.{},
    /// Workload key for hot-cache eviction (`server.requestCacheKey`, 0 = anonymous).
    cache_key: u64 = 0,
    /// The client sent the prompt as token ids: they are the request, and are never respelled (`respellPrompt`).
    keep_ids: bool = false,
    /// Qwen3-VL interleaved M-RoPE: server-computed flat [3 × mrope_total] i32
    /// position-id table + decode delta. Ownership of `mrope_pos` transfers to
    /// the slot; freed on slot.deinit. Null for non-image / non-Qwen requests.
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    /// Wave 1.A: per-request override of the process-default KV-cache quant
    /// scheme. When non-null, this slot's KVCache is constructed with this
    /// config instead of `Scheduler.kv_quant`. Lets one server host a
    /// single model and let clients trade accuracy for context length on a
    /// per-call basis (`{"kv_quant": "off"|4|8}` body field).
    kv_quant_config: ?trunk.KVQuantConfig = null,
    /// Plan 05 Phase D: the target model for this request. The conn thread
    /// resolves this via `scheduler.ensureLoaded(id)` BEFORE submitting and
    /// keeps a refcount on it for the slot's lifetime, so the model can't
    /// be evicted mid-flight. The scheduler routes prefill/decode through
    /// `slot.model.handle` (and friends) instead of `sch.current_model`, so
    /// per-tick model switching is just a pointer hop. Required field
    /// post-Phase-D; tests using the legacy path pass the default model.
    model: *model_registry_mod.LoadedModel,
    /// The turn may end inside its thought and be continued by a second slot (`generation_stream.continueAfterThought`):
    /// its outcome is counted when its connection thread judges the turn (`slot_outcome.settleHeld`).
    may_continue: bool = false,
    /// Set on the continuation's slot: the reply it carries on, whose request it counts and logs as.
    continuation_of: ?slot_outcome.Head = null,
};

/// The KDA checkpoints a GLM request keeps for the prefix cache, as admission bills them: how many it
/// keeps, and whether its prefill moves each to SSD and drops the RAM copy (`checkpointsRelease`).
pub const CheckpointPlan = services_mod.CheckpointPlan;

pub const Services = services_mod.Services;


/// The error name latched when the real one cannot be copied; `Slot.deinit` must not free it.
const static_error_name: []const u8 = "OutOfMemory";

/// Result of `Slot.waitNext`. Driven by the inference thread; consumed by
/// the connection thread.
pub const NextResult = union(enum) {
    /// Next decoded token id.
    token: u32,
    /// Generation completed (EOS, max_tokens, timeout, etc.). `finish_reason`
    /// is set on the slot at this point.
    done: void,
    /// Another caller cancelled the slot before it finished (`/v1/slots/cancel`): no finish set its reason or
    /// statistics, and a pass may still hold it (`Scheduler.quiesce`).
    cancelled: void,
    /// Generation errored. `error_code` is set on the slot; the caller
    /// should surface it to the client and call `complete(slot)`.
    err: void,
};

/// Live prefill progress, written only while someone reads it: a `return_progress` stream or the metrics' live rows.
/// The prefix lookup starts `processed` at the restored prefix; the inference thread stores it once per chunk and once
/// the final span is forwarded (`generate.InitOptions` `prefill_progress_abs` /
/// `prefill_progress_ms`) and wakes a `return_progress` reader (`notePrefillProgress`), which ships a llama.cpp-shaped
/// `prompt_progress` chunk at most every `PROGRESS_INTERVAL_MS`. Atomic because the two threads meet here without any
/// lock the prefill could wait on.
pub const PrefillProgress = struct {
    /// Prompt tokens to process (`slot.full_prompt.len`, updated atomically if `respellPrompt` rewrites it).
    total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Absolute prompt tokens processed: the restored prefix plus the tail
    /// forwarded so far, never below `cache`.
    processed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Wall-clock milliseconds the prefill has spent forwarding, as of `processed`.
    elapsed_ms: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Prompt tokens the prefix lookup restored, published once before the
    /// chunk loop starts (0 from the prefill's entry until then).
    cache: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
};

fn firstMediaPlaceholder(
    has_media: bool,
    tokens: []const u32,
    image_token_id: u32,
    video_token_id: u32,
) ?usize {
    // The placeholder ids are ordinary vocabulary entries, so a text-only
    // prompt can contain one; a boundary exists only where media rows do.
    if (!has_media) return null;
    for (tokens, 0..) |token, i| {
        if ((image_token_id > 0 and token == image_token_id) or
            (video_token_id > 0 and token == video_token_id)) return i;
    }
    return null;
}

/// Per-request state. Owned by the Scheduler from `submit` until `complete`.
pub const Slot = struct {
    allocator: std.mem.Allocator,
    /// io reference for Stopwatch / async-eval (captured from Scheduler).
    io: std.Io,

    /// Plan 05 Phase D: target model for this request. Captured from
    /// `SubmitParams.model` and borrowed for the slot's lifetime; the conn
    /// thread holds a refcount (via `scheduler.ensureLoaded`) so the
    /// pointer stays valid until `complete()`. Prefill/decode route forward
    /// passes through `model.handle` (and `model.vision_encoder`,
    /// `model.drafter`, `model.prefix_cache`). Batched decode groups slots
    /// by this field so kernels never cross model boundaries.
    model: *model_registry_mod.LoadedModel,

    // ── Per-slot model state. Owned by the slot. ──
    cache: KVCache,
    moe_seq_offset: usize,
    ssm_entries: ?[]SSMCacheEntry,
    /// The arch's per-request state beside the KV cache, which `ctx.arch_ctx` points at; null where the arch keeps none.
    request: ?sched.NativeRequest = null,
    /// What the scheduler asks of the arch on every tick, resolved once at admission.
    facts: sched.Facts = .{},
    /// SSM stride checkpoints salvaged from a prefill the client cancelled:
    /// `Generator.initWithOptions` moves its captured checkpoints into this
    /// sink before returning `error.Cancelled` (they die with the failed
    /// construction otherwise). Consumed by `commitCancelledPrefillSlot`
    /// (ownership transfers into the hot-cache entry); freed by `deinit`
    /// when never consumed.
    cancelled_prefill: Generator.CancelledCheckpointSink = .{},
    /// A ringed cache's restore points (`KVCache.ringCheckpoint`): `.fork` right after a
    /// restore, `.prompt_end` right after prefill while the ring still holds it. The commit takes
    /// ownership, `deinit` frees them otherwise.
    ring_cps: prefix_cache_mod.SlotRingCps = .{},
    vision_embeddings: ?mlx.mlx_array,
    /// Kept to the slot's end: a retried cold prefill encodes it again from the start.
    deferred_media: ?*vision_queue.DeferredMedia = null,
    /// Set with `error.MediaRefused`, which the connection thread answers as a 4xx/5xx.
    media_refusal: ?vision_queue.MediaRefusal = null,
    /// What a forward refused mid-request for memory left for the client (`forward_refusal`).
    forward_refusal: ?forward_refusal_mod.Text = null,
    vision_key: u64,
    cache_key: u64 = 0,
    /// Hot-cache entry this request restored from (`LookupResult.entry_id`).
    restored_entry: u64 = 0,
    /// True when `restored_entry` was restored whole (`LookupResult.checked_out or LookupResult.whole_entry`),
    /// so this slot's reservation covers `e.tokens.len` in the `max_kv_tokens` pool.
    restored_whole: bool = false,
    /// The SSD entry and rows this request's prefix was read from (`LookupResult.disk_restore`).
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    skip_prefix_cache: bool = false,
    /// The client named the prompt's token ids itself: `respellPrompt` leaves them.
    keep_ids: bool = false,
    /// The records `full_prompt` was last read against by `respellPrompt` (`HotPrefixCache.recordsStamp`; 0 before
    /// the first read).
    respell_stamp: u64 = 0,
    /// First dynamic image/audio/video placeholder in `full_prompt`. Cache
    /// state before this position is safe to share across media hashes.
    media_start: ?usize,
    /// Owned copy of `SubmitParams.media_chain`.
    media_chain: []const prefix_cache_mod.MediaSpan,
    /// Qwen3-VL M-RoPE position-id table (flat [3 × mrope_total]) + decode delta.
    /// Owned by the slot; `mrope_pos` freed on deinit.
    mrope_pos: ?[]const i32,
    mrope_total: usize,
    mrope_delta: i32,

    /// Forward context backed by the fields above. Initialized in `init`
    /// and aliased by the Generator's own `ctx` field at prefill time.
    ctx: ForwardCtx,

    /// Generator (constructed on inference thread post-prefill).
    legacy_gen: ?Generator,

    // ── Submission data. Owned by the slot, freed in deinit. ──
    prompt_ids: []u32,
    full_prompt: []u32,
    sampling: SamplingParams,
    eos_token_ids: []u32,
    max_tokens: u32,
    timeout_ns: u64,
    has_tools: bool,
    enable_thinking: bool,
    enable_drafter: bool,
    dflash: ?*DflashModel,
    drafter_block_size: u32,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    return_progress: bool,
    mtp: ?Drafter,
    mtp_depth: u32,
    cached_tokens: u32,
    serial_reason_logged: bool = false,
    memory_hold_logged: bool = false,
    /// The `[queue]` line was logged for this pending slot (inference thread, `queue_mu`).
    queue_logged: bool = false,
    /// Bytes of cache growth admission priced for this request that it had not allocated yet;
    /// `slotOutstandingGrowth` is the part still unallocated.
    growth_commit: u64 = 0,
    /// What the request's admission bill priced it to hold at its peak, margin excluded: memory that comes back
    /// once it finishes (`slot_admission.liveHold`).
    admitted_held: u64 = 0,
    /// What the request reserved on its load's ledger (`static_bill.admit`); its end parks what its state holds.
    ledger: ?@import("static_bill.zig").Reservation = null,
    /// Counted in `Scheduler.live_hold` from its admission until its free.
    hold_counted: bool = false,
    /// This tick decodes plain (batched) although the slot's MTP head is armed: the
    /// batched forward captures its hidden so the next solo tick can resume speculating.
    mtp_plain_tick: bool = false,
    planner_plain_transition: bool = false,
    planner_price_transition: bool = false,
    planner_last_width: u8 = 255,
    /// The width the planner's last info line named for this row (`mtp_tick.plannerLineLevel`).
    planner_logged_width: u8 = 255,
    planner_force_plain: bool = false,
    /// `decode_ns` at this slot's last publish (`plannerOutputClock`).
    mtp_publish_decode_ns: u64 = 0,

    // ── State + output channel. ──
    state: sched_policy.SlotState,

    out_mu: std.Io.Mutex,
    out_cond: std.Io.Condition,
    /// Wake signal for `waitNextTimeout` — set alongside every `out_cond`
    /// broadcast. Events support timed waits (Io.Condition does not), which
    /// is what lets the conn thread poll the peer socket during long
    /// prefills instead of blocking until the first token.
    out_event: std.Io.Event,
    out_buf: std.ArrayList(u32),
    out_idx: usize,
    finished: bool,
    error_code: ?[]const u8,
    memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
    finish_reason: []const u8,
    /// Set ONLY by the degenerate-tail guard. The wire reason is "stop" so a
    /// client does not mistake the guard for output/context exhaustion; this
    /// sibling signal preserves the specific cause. Static string, never freed.
    finish_details: ?[]const u8,
    /// Index into the emitted tokens where the degenerate span begins;
    /// everything from here on is the loop. Non-streaming responses are cut
    /// here so the client cannot round-trip the loop into the next prompt.
    loop_trim_start: ?usize,
    /// t1 streamed at the MTP prefill handover; the first block still commits it, and its
    /// echo is not published twice (`takeHandoverEcho`).
    handover_token: ?u32 = null,
    /// `"spec"` or `"batch"` where the finishing tick knew; empty = derive from the slot's mode.
    stop_path: []const u8 = "",
    /// Test builds: this slot's token cap is `end_turn_for_test`'s, and reaching it ends the turn as its end token.
    end_turn_at_cap_for_test: bool = false,
    cancelled: std.atomic.Value(bool),
    /// The server, not the client, ended this slot (shutdown drain): readers see an error, never a finish reason.
    shutdown_cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Inference thread only: `cullDecodingWith` committed this cancelled slot, so its cleanup drain must not.
    committed_at_cull: bool = false,
    /// The request's outcome has been counted in `Metrics`: by the inference thread, or by `settleHeld` before the
    /// connection thread completes the slot.
    metrics_recorded: bool = false,
    /// Completion tokens already added to `generation_tokens_live` (inference thread).
    live_published: u32 = 0,
    /// `SubmitParams.may_continue`, and whether the slot's finish left its count to `settleHeld`.
    may_continue: bool = false,
    record_held: bool = false,
    continuation_of: ?slot_outcome.Head = null,
    /// Set by the connection thread when the request's own stop sequence completed, before it cancels
    /// the slot: that end is a normal stop, not a disconnect.
    stop_hit: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Inference-thread passes (a prefill, a decode tick) holding this slot, taken
    /// under `queue_mu`. `complete` waits it out: the handler owns sampling state
    /// the pass reads (`think_bound`, `constraint`) and frees it once `complete` returns.
    in_pass: std.atomic.Value(u32) = .init(0),
    /// Set when a hosted narrow tick inside another model's fill wait finishes this slot; `joinsTick()` stops
    /// admitting it to further hosted ticks and `cullDecodingWith` completes `finishSlot` in the top-level loop.
    deferred_finish_reason: ?[]const u8 = null,
    deferred_finish_error: ?[]const u8 = null,
    /// Set during a hosted narrow tick when `loopGuardTick` defers forced-token injection (`closeThoughtOnLoop` /
    /// `thinkBoundTick`) to the next top-level tick so `commitForcedTokens` never enters `beginWide()` while suspended.
    hosted_needs_toplevel: bool = false,
    /// Reasoning-protocol payload boundary, published by the inference thread
    /// BEFORE the token that carries it is pushed (single-writer atomics, so
    /// the conn thread reading token i already sees its span). `token_index`
    /// is the index into the generated stream; `maxInt(u32)` = not started.
    constraint_payload_at: std.atomic.Value(u32),
    constraint_payload_offset: std.atomic.Value(u32),

    // ── Stats (filled by inference thread, safe to read after finish). ──
    prompt_tokens: u32,
    /// Written solely by the inference thread via `@atomicStore` so `slot_admission.queueWaitLocked`
    /// may `@atomicLoad` concurrently; readers after `quiesce` read directly.
    completion_tokens: u32,
    prefill_tps: f64,
    decode_tps: f64,
    /// Monotonic submit sequence stamped by `submit` under `queue_mu`. Immutable
    /// after assignment; it is what keeps one request's `/metrics.json` session
    /// row the same row across polls (the wire `chatcmpl` id is minted later,
    /// at response time, and does not map to this).
    request_id: u64 = 0,
    abandoned_next: ?*Slot = null,
    cleanup_next: ?*Slot = null,
    /// Monotonic timestamp captured in `Slot.init`, BEFORE the queue wait.
    /// Anchors the exact time-to-first-token measurement.
    request_start_ts: std.Io.Timestamp,
    /// Wall-clock nanoseconds from `request_start_ts` (request arrival) to
    /// prefill completion = queue_wait + prefill = real time-to-first-token.
    /// Captured directly when prefill finishes (never derived by subtracting
    /// decode time), so it stays exact even if a slot finishes mid-tick. Used
    /// as `real_ttft_ns` for the metrics histogram; e2e = first_token_ns + decode_ns.
    first_token_ns: u64,
    /// Wall-clock nanoseconds spent forwarding the uncached prompt tail for this
    /// slot (excludes hosted decode ticks and `restore_ns`). Populated by the
    /// scheduler main loop.
    prefill_ns: u64,
    /// Wall-clock nanoseconds spent in prefix lookup and restore, timed apart from `prefill_ns`; null until a lookup ran.
    restore_ns: ?u64 = null,
    /// What speculation drafted, set where `logSpecStats` reports it.
    spec_mode: Generator.SpecMode = .none,
    spec_totals: spec_stats.Totals = .{},
    /// The tier the prefix lookup restored from, until the prefill completes and counts the hit.
    restore_tier: ?cache_stats.Source = null,
    /// Prompt tokens the prefill forwarded itself (the restored prefix excluded), for a request that ends inside it.
    prefill_computed: u32 = 0,
    /// `finishSpec` ran: `[spec-stats]` is logged and the server's totals added once.
    spec_recorded: bool = false,
    /// The prefill's state between its units, from its first to its end (inference thread).
    prefill: ?*SlotPrefill = null,
    /// Units of other prefills that ran while this one waited, since it last ran (`sched_policy.pickPrefill`).
    prefill_passed: u32 = 0,
    /// Wall-clock nanoseconds the slot spent in decode ticks. For batched
    /// decode the full tick wall-clock is added to every participating slot,
    /// so this matches the per-slot throughput a user actually observes
    /// (`completion_tokens / decode_ns`). Written solely by the inference thread
    /// via `@atomicStore` so `slot_admission.queueWaitLocked` may `@atomicLoad` concurrently.
    decode_ns: u64,
    /// pad-only flag: set by inference thread when the entire generation was
    /// token id 0. Server-level cache invalidation reads this after complete.
    was_pad_only: bool,

    /// Live prefill progress a `return_progress` stream reads (see `PrefillProgress`).
    prefill_progress: PrefillProgress = .{},

    /// Initialize but do NOT take ownership of caches — those are allocated
    /// inside `init` from the slot's allocator.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        config: *const ModelConfig,
        params: SubmitParams,
        kv_quant_config: trunk.KVQuantConfig,
    ) !*Slot {
        const slot = try allocator.create(Slot);
        errdefer allocator.destroy(slot);

        // Per-slot KVCache, honoring the process-level kv-quant setting.
        var cache = try KVCache.initWithConfig(allocator, config.num_hidden_layers, kv_quant_config);
        errdefer cache.deinit();
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);

        // Per-slot SSM cache. Mirror the same predicate `Trunk.initTrunk`
        // uses to allocate `xfm.ssm_entries` (`needsSsmEntries`). Without this
        // branch the slot's `ctx.ssm_entries` is null and the
        // linear-attention layers crash on `ctx.ssm_entries.?`. Pure-attention
        // MoE (isMoe() but interval == 0) must NOT get entries: a non-null
        // slice makes the hot prefix cache treat the model as hybrid and
        // cold-prefill every request.
        var ssm_entries: ?[]SSMCacheEntry = null;
        if (config.needsSsmEntries()) {
            const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
            for (entries) |*e| {
                e.* = .{
                    .conv_state = mlx.mlx_array_new(),
                    .ssm_state = mlx.mlx_array_new(),
                    .initialized = false,
                };
            }
            ssm_entries = entries;
        }
        errdefer if (ssm_entries) |entries| {
            for (entries) |*e| {
                trunk.ssm_cache.ssmFreeFixed(e);
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                arch_prefix.aux.ssmFreeQsaState(e);
            }
            allocator.free(entries);
        };
        var slot_request = try sched.initRequest(allocator, config);
        errdefer if (slot_request) |*request| request.deinit();

        // Dup owned slices.
        const prompt_owned = try allocator.dupe(u32, params.prompt_ids);
        errdefer allocator.free(prompt_owned);
        const full_prompt_src = params.full_prompt orelse params.prompt_ids;
        const full_prompt_owned = try allocator.dupe(u32, full_prompt_src);
        errdefer allocator.free(full_prompt_owned);
        const media_chain_owned = try allocator.dupe(prefix_cache_mod.MediaSpan, params.media_chain);
        errdefer allocator.free(media_chain_owned);
        const media_start = firstMediaPlaceholder(
            params.vision_embeddings != null or params.deferred_media != null,
            full_prompt_owned,
            config.image_token_id,
            config.video_token_id,
        );
        const eos_owned = try allocator.dupe(u32, params.eos_token_ids);
        errdefer allocator.free(eos_owned);

        slot.* = .{
            .allocator = allocator,
            .io = io,
            .model = params.model,
            .cache = cache,
            .moe_seq_offset = 0,
            .ssm_entries = ssm_entries,
            .request = slot_request,
            .facts = sched.facts(config),
            .vision_embeddings = params.vision_embeddings,
            .deferred_media = params.deferred_media,
            .vision_key = params.vision_key,
            .cache_key = params.cache_key,
            .keep_ids = params.keep_ids,
            .may_continue = params.may_continue,
            .continuation_of = params.continuation_of,
            .media_start = media_start,
            .media_chain = media_chain_owned,
            .mrope_pos = params.mrope_pos,
            .mrope_total = params.mrope_total,
            .mrope_delta = params.mrope_delta,
            .ctx = undefined, // set after slot is in stable storage so pointers are valid
            .legacy_gen = null,
            .prompt_ids = prompt_owned,
            .full_prompt = full_prompt_owned,
            .sampling = params.sampling,
            .eos_token_ids = eos_owned,
            .max_tokens = params.max_tokens,
            .timeout_ns = params.timeout_ns,
            .has_tools = params.has_tools,
            .enable_thinking = params.enable_thinking,
            .enable_drafter = params.enable_drafter,
            .dflash = params.dflash,
            .drafter_block_size = params.drafter_block_size,
            .enable_mtp = params.enable_mtp,
            .allow_batch_mtp = params.allow_batch_mtp,
            .return_progress = params.return_progress,
            .mtp = params.mtp,
            .mtp_depth = params.mtp_depth,
            .cached_tokens = params.cached_tokens,
            .state = .pending_prefill,
            .out_mu = .init,
            .out_cond = .init,
            .out_event = .unset,
            .out_buf = std.ArrayList(u32).empty,
            .out_idx = 0,
            .finished = false,
            .error_code = null,
            .finish_reason = "length",
            .finish_details = null,
            .loop_trim_start = null,
            .cancelled = std.atomic.Value(bool).init(false),
            .shutdown_cancelled = std.atomic.Value(bool).init(false),
            .constraint_payload_at = std.atomic.Value(u32).init(std.math.maxInt(u32)),
            .constraint_payload_offset = std.atomic.Value(u32).init(0),
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .prefill_tps = 0.0,
            .decode_tps = 0.0,
            .request_start_ts = std.Io.Timestamp.now(io, .boot),
            .first_token_ns = 0,
            .prefill_ns = 0,
            .decode_ns = 0,
            .was_pad_only = true,
            .prefill_progress = .{ .total = std.atomic.Value(u64).init(full_prompt_owned.len) },
        };

        // ForwardCtx points at fields owned by `slot` — must outlive the
        // Generator. The slot is heap-allocated so addresses are stable
        // until `complete` frees it.
        slot.ctx = .{
            .cache = &slot.cache,
            .moe_seq_offset = &slot.moe_seq_offset,
            .ssm_entries = slot.ssm_entries,
            .ssm_member_gen = trunk.nextSsmMemberGen(),
            .arch_ctx = arch_state.ctxForSlot(if (slot.request) |*request| request else null),
            .vision_embeddings = slot.vision_embeddings,
            .capture_hidden = null,
        };
        arch_state.setMrope(&slot.ctx.arch_ctx, slot.mrope_pos, slot.mrope_total, slot.mrope_delta);

        return slot;
    }

    /// Free everything the slot owns. Only safe to call when no thread can
    /// observe the slot anymore (i.e. after the inference thread has
    /// finished/errored it AND the connection thread has consumed the final
    /// `done`/`err` from `waitNext`).
    pub fn deinit(self: *Slot) void {
        closePrefill(self);
        if (self.model.handle) |h| arch_state.markTablesStale(arch_handle.trunk(h));
        if (self.legacy_gen) |*gen| {
            gen.deinit(self.allocator);
        }
        // Salvaged-but-never-consumed cancelled-prefill checkpoints.
        self.cancelled_prefill.deinit();
        self.ring_cps.deinit();
        self.cache.deinit();
        if (self.request) |*request| request.deinit();
        if (self.ssm_entries) |entries| {
            if (self.model.handle) |h| arch_state.dropGroup(arch_handle.trunk(h), entries);
            for (entries) |*e| {
                trunk.ssmFreeSpecCapture(e);
                trunk.ssm_cache.ssmFreeFixed(e);
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                arch_prefix.aux.ssmFreeQsaState(e);
            }
            self.allocator.free(entries);
        }
        if (self.vision_embeddings) |ve| vision_queue.freeVisionArray(ve);
        if (self.deferred_media) |d| d.deinit();
        if (self.mrope_pos) |mp| self.allocator.free(mp);
        self.allocator.free(self.prompt_ids);
        self.allocator.free(self.full_prompt);
        self.allocator.free(self.media_chain);
        self.allocator.free(self.eos_token_ids);
        if (self.error_code) |code| {
            if (code.ptr != static_error_name.ptr) self.allocator.free(code);
        }
        self.out_buf.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn setCompletionTokens(self: *Slot, n: u32) void {
        @atomicStore(u32, &self.completion_tokens, n, .monotonic);
    }

    pub fn incCompletionTokens(self: *Slot) void {
        const cur = @atomicLoad(u32, &self.completion_tokens, .monotonic);
        @atomicStore(u32, &self.completion_tokens, cur + 1, .monotonic);
    }

    pub fn setDecodeNs(self: *Slot, ns: u64) void {
        @atomicStore(u64, &self.decode_ns, ns, .monotonic);
    }

    pub fn addDecodeNs(self: *Slot, ns: u64) void {
        const cur = @atomicLoad(u64, &self.decode_ns, .monotonic);
        @atomicStore(u64, &self.decode_ns, cur +| ns, .monotonic);
    }

    /// Inference thread: record the reasoning→payload boundary so it is
    /// visible to the conn thread no later than the token that carries it.
    fn publishConstraintSpan(self: *Slot, token_index: u32, byte_offset: u32) void {
        self.constraint_payload_offset.store(byte_offset, .release);
        self.constraint_payload_at.store(token_index, .release);
    }

    /// Connection thread: where the constrained payload begins relative to
    /// the generated stream, or null while it has not begun. `token_index`
    /// matches the reader's own token count (token i carries the payload
    /// start when the returned index equals i).
    pub fn constraintPayloadStart(self: *const Slot) ?rp_mod.ConstraintSpan {
        const at = self.constraint_payload_at.load(.acquire);
        if (at == std.math.maxInt(u32)) return null;
        return .{ .token_index = at, .byte_offset = self.constraint_payload_offset.load(.acquire) };
    }

    /// True once, for the first token published after the handover when it is t1 again.
    fn takeHandoverEcho(self: *Slot, t: u32) bool {
        const h = self.handover_token orelse return false;
        self.handover_token = null;
        if (h == t) return true;
        log.err("[mtp] handover streamed {d} but the first committed token is {d}\n", .{ h, t });
        return false;
    }

    /// Inference thread: enqueue a generated token for the consumer.
    pub fn pushToken(self: *Slot, t: u32) void {
        if (self.takeHandoverEcho(t)) return;
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.out_buf.append(self.allocator, t) catch |err| self.latchErrorLocked(@errorName(err));
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    /// The end-of-turn token (or pad) that ended the turn, never pushed or counted: the generator's one record of it
    /// (`Generator.rowStop`), which the `[stop]` line and the reply's reader take from here.
    pub fn stopToken(self: *const Slot) ?u32 {
        return if (self.legacy_gen) |*g| g.stop_token else null;
    }

    /// The tick loop still drives this slot: not cancelled, finished, deferred-finish, or errored.
    pub fn joinsTick(self: *const Slot) bool {
        return self.deferred_finish_reason == null and
            sched_policy.joinsTick(self.cancelled.load(.acquire), self.finished, self.error_code != null);
    }

    /// Inference thread: signal normal completion. Safe to call multiple
    /// times (idempotent on `finished`).
    pub fn markFinished(self: *Slot, reason: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.state = sched_policy.finishState(self.finished) orelse return;
        self.finished = true;
        self.finish_reason = reason;
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    /// Inference thread: signal error. `name` is borrowed; we dupe so the
    /// connection thread can read it after the inference loop drops the slot.
    /// Whether a slot error name names a memory failure (`OutOfMemory` from the MLX latch or Zig's allocator).
    pub fn errorNameIsMemory(name: []const u8) bool {
        return std.mem.eql(u8, name, "OutOfMemory") or
            std.mem.eql(u8, name, "InsufficientMemory");
    }

    /// Whether the slot's latched error name is exactly `name`.
    pub fn errorNameIs(self: *Slot, name: []const u8) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const have = self.error_code orelse return false;
        return std.mem.eql(u8, have, name);
    }

    pub fn errorIsMemory(self: *Slot) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const name = self.error_code orelse return false;
        return errorNameIsMemory(name);
    }

    /// Caller holds `out_mu`. `error_code != null` is what the consumers and the cull read as
    /// terminal, so an uncopyable name falls back to a static one instead of leaving it null.
    fn latchErrorLocked(self: *Slot, name: []const u8) void {
        if (self.error_code == null) {
            if (std.mem.eql(u8, name, "PrefillChunkDoesNotFit") or std.mem.eql(u8, name, "PrefillDoesNotFit")) self.forward_refusal = forward_refusal_mod.take();
            self.error_code = self.allocator.dupe(u8, name) catch static_error_name;
            // The client sees only "generation failed" for most names; this line is the one place the name is kept.
            log.err("[slot] request {d} failed ({s}): {s}\n", .{ self.request_id, @tagName(self.state), name });
        }
        self.state = .errored;
    }

    pub fn markError(self: *Slot, name: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (!sched_policy.errorLands(self.error_code != null, self.finished)) return;
        self.latchErrorLocked(name);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    /// Connection thread: block until the next token, completion, or error.
    /// Returns `.token` for each generated id, then exactly one terminator
    /// (`.done`, `.cancelled` or `.err`).
    pub fn waitNext(self: *Slot) NextResult {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        while (true) {
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                return .{ .token = t };
            }
            if (self.error_code != null) return .{ .err = {} };
            if (self.finished) return .{ .done = {} };
            // Cancellation (client disconnect or server shutdown) must unblock a
            // blocked reader — `cancel()` only broadcasts; without this the
            // reader would sleep until the inference thread happened to finish
            // the slot, so shutdown could never drain in-flight requests and
            // raced `Scheduler.deinit` into a use-after-free (SIGSEGV in
            // `complete`). Buffered tokens above still drain first.
            if (self.cancelled.load(.acquire)) return self.cancelledResult();
            self.out_cond.waitUncancelable(self.io, &self.out_mu);
        }
    }

    /// Connection thread: like `waitNext`, but wakes with `null` (idle)
    /// after `timeout_ms` with no token or terminator. Lets the caller poll
    /// the peer socket and emit SSE keepalives during long prefills —
    /// Claude Code disconnects after ~60s of stream silence, and pre-2026-06
    /// the handler sat blocked in `waitNext` for the whole multi-minute
    /// prefill, never noticed the disconnect, and abandoned giant prefills
    /// piled up serially behind every client retry (the server looked dead
    /// while the GPU ground ghosts).
    pub fn waitNextTimeout(self: *Slot, timeout_ms: i64) ?NextResult {
        return self.waitNextTimed(timeout_ms, false);
    }

    /// `waitNextTimeout` for a reader that watches this slot's `prefill_progress`: a wake that leaves no token,
    /// terminator or error to read (a chunk's progress store) comes back as an idle, never re-armed away.
    pub fn waitNextProgressTimeout(self: *Slot, timeout_ms: i64) ?NextResult {
        return self.waitNextTimed(timeout_ms, true);
    }

    fn waitNextTimed(self: *Slot, timeout_ms: i64, progress_wake: bool) ?NextResult {
        while (true) {
            self.out_mu.lockUncancelable(self.io);
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                self.out_mu.unlock(self.io);
                return .{ .token = t };
            }
            if (self.error_code != null) {
                self.out_mu.unlock(self.io);
                return .{ .err = {} };
            }
            if (self.finished) {
                self.out_mu.unlock(self.io);
                return .{ .done = {} };
            }
            // Cancellation unblocks the reader promptly (see waitNext) so a
            // disconnected/shutdown request stops instead of waiting out the
            // generation — the precondition for draining conn threads before
            // teardown.
            if (self.cancelled.load(.acquire)) {
                self.out_mu.unlock(self.io);
                return self.cancelledResult();
            }
            // Arm the event under the lock: producers mutate under this lock
            // and set() before releasing it, so a set racing our reset leaves
            // the event set and the wait below returns immediately — no lost
            // wakeups. A spurious wake just reads as an early idle (benign).
            self.out_event.reset();
            self.out_mu.unlock(self.io);
            self.out_event.waitTimeout(self.io, .{ .duration = .{
                .raw = .fromMilliseconds(timeout_ms),
                .clock = .awake,
            } }) catch return null;
            if (progress_wake and !self.hasReadableState()) return null;
        }
    }

    fn hasReadableState(self: *Slot) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        return self.out_idx < self.out_buf.items.len or
            self.error_code != null or
            self.finished or
            self.cancelled.load(.acquire);
    }

    /// Inference thread: this chunk's prefill progress is stored; wake a reader parked in `waitNextProgressTimeout`.
    pub fn notePrefillProgress(self: *Slot) void {
        self.out_mu.lockUncancelable(self.io);
        self.out_event.set(self.io);
        self.out_mu.unlock(self.io);
    }

    fn cancelledResult(self: *Slot) NextResult {
        return if (self.shutdown_cancelled.load(.acquire)) .{ .err = {} } else .{ .cancelled = {} };
    }

    /// Connection thread: signal cancellation. The inference thread will
    /// drop this slot at the next tick boundary.
    /// Connection thread: the request's own stop sequence completed; end generation as a normal stop.
    pub fn cancelOnStop(self: *Slot) void {
        self.stop_hit.store(true, .release);
        self.cancel();
    }

    pub fn cancelForShutdown(self: *Slot) void {
        self.shutdown_cancelled.store(true, .release);
        self.cancel();
    }

    pub fn cancel(self: *Slot) void {
        self.cancelled.store(true, .release);
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator, model: *LoadedModel) Slot {
        return .{
            .allocator = allocator,
            .io = io,
            .model = model,
            .cache = .{ .entries = &.{}, .step = 0, .allocator = allocator, .config = .dense },
            .moe_seq_offset = 0,
            .ssm_entries = null,
            .request = null,
            .facts = .{},
            .cancelled_prefill = .{},
            .ring_cps = .{},
            .vision_embeddings = null,
            .deferred_media = null,
            .media_refusal = null,
            .forward_refusal = null,
            .vision_key = 0,
            .cache_key = 0,
            .restored_entry = 0,
            .restored_whole = false,
            .restored_disk = null,
            .skip_prefix_cache = false,
            .media_start = null,
            .media_chain = &.{},
            .mrope_pos = null,
            .mrope_total = 0,
            .mrope_delta = 0,
            .ctx = .{
                .cache = &SlotTestCtx.cache,
                .moe_seq_offset = &SlotTestCtx.offset,
                .ssm_entries = null,
                .vision_embeddings = null,
                .capture_hidden = null,
            },
            .legacy_gen = null,
            .prompt_ids = &.{},
            .full_prompt = &.{},
            .sampling = .{},
            .eos_token_ids = &.{},
            .max_tokens = 0,
            .timeout_ns = 0,
            .has_tools = false,
            .enable_thinking = false,
            .enable_drafter = false,
            .dflash = null,
            .drafter_block_size = 0,
            .enable_mtp = false,
            .allow_batch_mtp = false,
            .return_progress = false,
            .mtp = null,
            .mtp_depth = 0,
            .cached_tokens = 0,
            .serial_reason_logged = false,
            .memory_hold_logged = false,
            .queue_logged = false,
            .growth_commit = 0,
            .admitted_held = 0,
            .ledger = null,
            .hold_counted = false,
            .mtp_plain_tick = false,
            .planner_plain_transition = false,
            .planner_price_transition = false,
            .planner_last_width = 255,
            .planner_logged_width = 255,
            .planner_force_plain = false,
            .mtp_publish_decode_ns = 0,
            .state = .pending_prefill,
            .out_mu = .init,
            .out_cond = .init,
            .out_event = .unset,
            .out_buf = .empty,
            .out_idx = 0,
            .finished = false,
            .error_code = null,
            .memory_context_refusal = null,
            .finish_reason = "length",
            .finish_details = null,
            .loop_trim_start = null,
            .handover_token = null,
            .stop_path = "",
            .end_turn_at_cap_for_test = false,
            .cancelled = std.atomic.Value(bool).init(false),
            .shutdown_cancelled = std.atomic.Value(bool).init(false),
            .committed_at_cull = false,
            .metrics_recorded = false,
            .live_published = 0,
            .may_continue = false,
            .record_held = false,
            .continuation_of = null,
            .stop_hit = std.atomic.Value(bool).init(false),
            .in_pass = std.atomic.Value(u32).init(0),
            .constraint_payload_at = std.atomic.Value(u32).init(std.math.maxInt(u32)),
            .constraint_payload_offset = std.atomic.Value(u32).init(0),
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .prefill_tps = 0,
            .decode_tps = 0,
            .request_id = 0,
            .abandoned_next = null,
            .cleanup_next = null,
            .request_start_ts = std.Io.Timestamp.now(io, .boot),
            .first_token_ns = 0,
            .prefill_ns = 0,
            .restore_ns = null,
            .spec_mode = .none,
            .spec_totals = .{},
            .restore_tier = null,
            .prefill_computed = 0,
            .spec_recorded = false,
            .decode_ns = 0,
            .was_pad_only = false,
            .prefill_progress = .{},
        };
    }

    pub fn bindCtxForTest(self: *Slot) void {
        self.ctx.cache = &self.cache;
        self.ctx.moe_seq_offset = &self.moe_seq_offset;
        self.ctx.ssm_entries = self.ssm_entries;
        self.ctx.vision_embeddings = self.vision_embeddings;
        self.ctx.capture_hidden = null;
        arch_state.setMrope(&self.ctx.arch_ctx, self.mrope_pos, self.mrope_total, self.mrope_delta);
    }
};

const SlotTestCtx = struct {
    var cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.heap.page_allocator, .config = .dense };
    var offset: usize = 0;
};

/// Plan 05 Phase D: cold-load work item. Posted by `Scheduler.ensureLoaded`
/// when a request targets an `.unloaded` (or freshly-evicted) entry; the
/// inference thread drains the queue between ticks. The conn thread parses
/// `config.json` / tokenizer / chat_config on its own thread (CPU only,
/// no mlx ops) and hands the pre-parsed CPU state to the inference thread,
/// which does the mlx-allocating work (weights + Trunk + vision +
/// drafter + JIT + warmup) and installs everything on `entry`.
///
/// Eviction: when set, `evict_entry` is unloaded on the inference thread
/// BEFORE the new load starts. The conn thread has already marked the
/// victim `.evicting` and waited for refcount == 0, so freeing GPU memory
/// is safe.
pub const LoadRequest = struct {
    /// Target entry to populate. Already transitioned to `.loading` by
    /// the conn thread before posting; the inference thread completes the
    /// load and calls `registry.markReadyLocked(entry, bytes)` or
    /// `markErrorLocked` on failure.
    entry: *LoadedModel,
    /// Pre-parsed CPU state. Ownership transfers to `entry` on success;
    /// on failure the conn thread takes them back via the `done` cond-var
    /// and frees them.
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,

    /// Borrowed paths. Conn thread keeps the buffers alive until `done`.
    model_dir: []const u8,
    /// Optional single-pass catalog opened during the cold-load gate; borrowed until `done`.
    catalog: ?*const CheckpointCatalog = null,
    drafter_dir: []const u8 = "",
    /// `--no-drafter`: never load a drafter, including one MERGED into the
    /// checkpoint. `drafter_dir == ""` stopped meaning "off" the moment a
    /// checkpoint could carry its own, so the opt-out needs its own bit.
    no_drafter: bool = false,
    /// Auto-load the Qwen native MTP sidecar when the model dir ships one.
    mtp: ?bool = null,
    mtp_head_kv_quant: bool = false,
    /// Max MTP draft depth (CLI --mtp-max-depth; 0 = auto, resolved by
    /// generate_mod.resolveMtpDepthCap at load/Generator init).
    mtp_depth: u32 = 0,

    load_vision: bool = false,
    warmup_eager: bool = true,
    kv_quant: ?trunk.KVQuantConfig = null,
    prefix_cache_capacity: u32 = 1,
    prefix_cache_ram_enabled: bool = true,
    prefix_cache_mem_bytes: u64 = 0,
    prefix_cache_mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64 = null,
    /// SSD tier byte budget (mirrors `LoadParams.prefix_cache_disk_bytes`).
    prefix_cache_disk_bytes: u64 = 0,
    prefix_cache_disk_resolver: ?model_load.DiskResolver = null,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    expert_cache_fit_resolver: ?model_load.FitResolver = null,
    /// Phase 1 (perf-plan): SSM/conv state snapshot stride during prefill.
    /// Zero disables (hybrid models bypass the hot prefix cache, as before).
    /// Non-zero enables multi-turn warm reuse on hybrid SSM archs. Plumbed
    /// to `HotPrefixCache.shouldUse(enable_ssm_checkpoints = stride > 0)`
    /// and to every `Generator.initWithOptions` call so the prefill loop
    /// captures snapshots.
    ssm_checkpoint_stride: u32 = 0,
    /// Phase 1: maximum checkpoints retained per request. Older ones are
    /// dropped front-first when the buffer would grow past this. 0 = no cap
    /// beyond the prefix-cache byte budget.
    ssm_checkpoint_max: u32 = 16,
    /// Iteration 2: tokenize cache LRU capacity. Mirrored on
    /// `LoadParams.tokenize_cache_entries`; both paths feed
    /// `doLoadOnInferenceThread`.
    tokenize_cache_entries: u32 = 4,

    /// Victims to evict before the load (LRU-selected by the planner). Each is
    /// already marked `.evicting` with refcount == 0 by the conn thread under
    /// registry.mutex. The inference thread calls `unloadResident()` on each to
    /// free GPU memory, drops its resident-bytes accounting via
    /// `registry.accountEvictedLocked`, then `registry.finalizeEvictionLocked`.
    /// Borrows the conn thread's stack buffer; valid until `done`.
    evict_entries: []*LoadedModel = &.{},

    /// Output, read once `done`.
    outcome: model_registry_mod.LoadAttempt.Outcome = .pending,
    memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
    /// Output: the refusal text a load's memory check wrote, which the client gets whole.
    refusal_text: [load_refusal_cap]u8 = undefined,
    refusal_text_len: usize = 0,

    /// Conn-thread synchronization. Inference thread broadcasts when done.
    done: bool = false,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,

    pub fn recordRefusalText(self: *LoadRequest, text: []const u8) void {
        warnPastStore(text.len);
        self.refusal_text_len = @min(text.len, self.refusal_text.len);
        @memcpy(self.refusal_text[0..self.refusal_text_len], text[0..self.refusal_text_len]);
    }
};

/// Model-unload work item. Posted by `unloadModel` after the conn thread
/// marked the entry `.evicting` and drained its refcount. The inference thread
/// frees the entry's resident mlx state (stream-bound) and finalizes the
/// eviction accounting, then the entry returns to `.unloaded` (the stub stays
/// in the registry so it can reload later).
pub const UnloadRequest = struct {
    entry: *model_registry_mod.LoadedModel,
    shutdown: bool = false,
    done: bool = false,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,
};

const ColdLoadDisk = struct { bytes: u64, stride: u32 };

/// The SSD ask and checkpoint stride a cold load starts with: the settings as they are now, since
/// `POST /v1/settings` may have changed the ask since boot. `raw_stride` is the launch stride before the ask gates it.
fn coldLoadDisk(storage: services_mod.StorageHooks, raw_stride: u32, capacity: u32, ram_enabled: bool) ColdLoadDisk {
    const ask = storage.currentDiskAsk();
    return .{ .bytes = ask.bytes, .stride = storage.ssmCheckpointStride(raw_stride, capacity, ram_enabled, ask.bytes) };
}

pub const load_refusal_cap = 2048;

/// What the caller's own cold load reports beside its error, handed back to that caller as a value (`ensureLoaded`'s
/// out-parameter), never left on the thread for a later reader.
pub const LoadReport = struct {
    /// The error the load, or its files read, ended with.
    failed: ?anyerror = null,
    /// The context a memory refusal names.
    context: ?model_registry_mod.MemoryContextRefusal = null,
    /// The stored failure the request was answered with fast, when it ran no load of its own.
    stored: model_registry_mod.FailureName = .{},
    text: [load_refusal_cap]u8 = undefined,
    text_len: usize = 0,

    /// The text a setting, launch-flag or memory check wrote, which the client gets whole.
    pub fn record(self: *LoadReport, text: []const u8) void {
        warnPastStore(text.len);
        self.text_len = @min(text.len, self.text.len);
        @memcpy(self.text[0..self.text_len], text[0..self.text_len]);
    }

    pub fn refusalText(self: *const LoadReport) ?[]const u8 {
        return if (self.text_len == 0) null else self.text[0..self.text_len];
    }
};

fn warnPastStore(len: usize) void {
    if (len > load_refusal_cap) log.warn("[load] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ len, load_refusal_cap });
}

/// Continuous-batching scheduler. One per server. Owns the inference
/// thread, the queue of in-flight slots, AND (post-A1) the loaded model
/// state — Trunk + weights + vision encoder + drafter all live here,
/// allocated on the inference thread so mlx's thread-local GPU stream is
/// bound on the right thread from the start.
pub const Scheduler = struct {
    allocator: std.mem.Allocator,
    io: std.Io,

    // ── Plan 05 — multi-model state. Source of truth for model fields is
    //    `current_model` (a borrowed *LoadedModel owned by the registry).
    registry: *ModelRegistry,
    /// The model loaded last, the only per-model state the scheduler keeps: every view of a model derives from it
    /// (`hotPrefixCache`, `currentDflash`), so none outlives the model.
    current_model: ?*LoadedModel,

    drafter_block_size: u32,
    kv_quant: ?trunk.KVQuantConfig,
    /// `LoadParams.ctx_size`, retained so every load resolves its context
    /// against the launch flag (`model_settings.contextPick`).
    ctx_size_flag: u32,
    /// Launch-flag prefix-cache settings, retained so COLD-LOADED models
    /// (`ensureLoaded` → /v1/load-model, model switches) get the same
    /// prefix-cache behavior as the `--model` primary. Pre-plumbing these
    /// were hardcoded to (1, 0, stride 0) on the cold path, which silently
    /// crippled warm reuse — and disabled it entirely on hybrids — after
    /// every model switch.
    prefix_cache_capacity: u32,
    prefix_cache_ram_enabled: bool,
    prefix_cache_mem_bytes: u64,
    prefix_cache_mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64,
    prefix_cache_disk_resolver: ?model_load.DiskResolver,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64,
    expert_cache_fit_resolver: ?model_load.FitResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// Launch-flag MTP settings, retained (same rationale as the prefix-cache
    /// fields above) so COLD-LOADED models — on-demand `/v1/load-model`, model
    /// switches — honor `--no-mtp` / `--mtp-max-depth` like the `--model` primary.
    /// Pre-plumbing, the cold-load `LoadRequest` used its struct defaults
    /// (mtp on, default depth), silently ignoring these flags on every
    /// on-demand load and model switch.
    mtp: ?bool,
    mtp_head_kv_quant: bool,
    mtp_depth: u32,
    /// Launch-flag drafter settings, retained for cold loads. `--no-drafter`
    /// became load-bearing on this path the moment `dflash.resolveInDirDrafter`
    /// started probing `<model_dir>/drafter` at load: without it here, a server
    /// launched with speculation off re-enabled it on every model switched to.
    /// `drafter_dir` is the launch `--drafter` path and `primary_model_dir` the
    /// `--model` it belongs to — see `coldLoadDrafterDir` for why it is not
    /// simply copied across.
    no_drafter: bool,
    drafter_dir: []const u8,
    primary_model_dir: []const u8,

    // ── Borrowed refs (CPU-only state owned by the LoadedModel). ──
    drafter_path: []const u8,

    /// KV + recurrent state the live slots own beyond what the hot caches bill, and the state the current model keeps
    /// between requests, once per tick (`/props`).
    resident_live_kv_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Per-slot context snapshot for `/metrics.json`, published by the inference
    /// thread inside the `queue_mu` holds that already bracket the cull, the
    /// prefill entry, and the interleave chunk boundaries; readers copy under the
    /// same lock (the `cached_sessions` discipline, on the queue instead).
    live_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    live_session_count: usize = 0,
    /// A DeepSeek live record holds restore points not yet on SSD: the idle park flushes them (`flushLiveStates`).
    live_unflushed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Monotonic request-id sequence stamped on log lines and session rows: taken atomically via
    /// `takeRequestId` outside `queue_mu` (immutable on the slot; a thought continuation inherits its head's id).
    req_seq: std.atomic.Value(u64) = .init(first_request_id),
    /// Requests that reached the queue (queue_mu): a test tells one still on its way there from one queued.
    submitted_for_test: u64 = 0,
    /// Server-side service callbacks and flags injected at `init` (defaults to null no-ops in tests; isolated per-instance overrides allowed in tests).
    services: Services = .{},
    /// Test seam: one-shot end-of-turn override consumed under `queue_mu` in `submit`.
    end_turn_for_test: ?EndTurnForTest = null,
    /// Test seam: cancels a prefill after this many chunks, read under `queue_mu` in `prefillChunk`.
    cancel_after_chunks_for_test: ?u32 = null,
    /// Every ready model's hot-cache entries for `/metrics.json`, under `digest_mu`.
    cached_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    cached_session_count: usize = 0,

    /// Set on unload: the OS hands freed pages back lazily, so the budget revise repeats
    /// before each prefill batch while this is armed and settles as the ceiling recovers.
    budget_revise_sw: ?io_util.Stopwatch = null,
    /// Moves whenever the loop ran something that is no request's own decode (`ranOther`): a decode clock that spans
    /// a move has no sample (`sched_policy.EpochClock`). Inference thread only.
    work_epoch: u64 = 0,
    /// True while running a hosted narrow decode tick inside another model's fill wait. Suppresses top-level
    /// finalization side effects (`finishSlot` defers commit/release/flush/cache-clear to `cullDecodingWith`).
    in_hosted_tick: bool = false,
    /// Lifetime counters for hosted narrow decode ticks executed during fill waits (inference thread).
    hosted_ticks_total: u64 = 0,
    hosted_ns_total: u64 = 0,

    /// Guards `cached_sessions`.
    digest_mu: std.Io.Mutex = .init,

    max_concurrent: u32,
    /// Phase A7 test hook: when true, `runDecodeTick` forces the batched
    /// kernel even at `active.len == 1`. Set via the `SUSHI_FORCE_BATCHED`
    /// environment variable (`=1` to enable). Test-only — production uses
    /// the auto-gate that drops to `runSingleDecodeTick` for single-slot
    /// requests because that path is bit-identical to legacy and supports
    /// speculative decoding (which the batched kernel doesn't).
    force_batched: bool,

    queue_mu: std.Io.Mutex,
    queue_cond: std.Io.Condition,
    pending: std.ArrayList(*Slot),
    decoding: std.ArrayList(*Slot),
    /// Phase D: pending cold-load requests. Conn threads post here via
    /// `scheduler.ensureLoaded`; the inference thread drains between ticks
    /// (load runs after cleanup + vision/embed, before prefill). Multiple
    /// concurrent requesters for the same id share one load via the
    /// `.loading` state on the entry — `ensureLoaded` only posts when it
    /// successfully flips the entry from `.unloaded` → `.loading`.
    load_queue: std.ArrayList(*LoadRequest),
    /// Pending model-unload jobs. Conn threads post here via `unloadModel`
    /// after marking the entry `.evicting` + draining its refcount; the
    /// inference thread frees the mlx state (stream-bound, like cleanup).
    unload_queue: std.ArrayList(*UnloadRequest),
    /// SSD prefix-tier clears (`POST /v1/prefix-cache/clear`): the tier is the inference thread's.
    prefix_clear_queue: std.ArrayList(*prefix_cache_admin.ClearRequest),
    /// A saved SSD-cache setting asks the loop to try again, at once, the tiers the loads declined.
    rearm_forced: std.atomic.Value(bool),
    /// Ready models whose SSD tier the load declined while an SSD size is asked (`publishDiskStats`).
    tiers_declined: std.atomic.Value(u32),
    /// Inference thread: when the declined tiers were last looked at, and how long until the next look.
    rearm_sw: io_util.Stopwatch,
    rearm_wait_ns: u64,
    /// Slots awaiting cleanup, linked FIFO through `Slot.cleanup_next` (queue_mu).
    /// The conn thread queues a slot here in `complete()` instead of calling
    /// `slot.deinit()` directly — `deinit` frees mlx_arrays via refcount-decrement,
    /// and the underlying GPU memory release races against the inference thread's
    /// stream. Intrusive so `complete()` never allocates and never runs off-thread.
    cleanup_head: ?*Slot,
    cleanup_tail: ?*Slot,
    /// Condvar + waiter counter waking `waitPassesOut` when `Slot.in_pass` reaches 0.
    pass_cond: std.Io.Condition,
    pass_waiters: std.atomic.Value(u32),
    /// Slots whose `submit` failed after they were built, linked through `Slot.abandoned_next`
    /// (queue_mu). An intrusive list, so handing one over cannot fail for want of memory.
    abandoned: ?*Slot,
    /// Vision arrays of requests whose `submit` failed before a slot took them (queue_mu).
    /// Fixed-size, so handing one over never allocates; the inference thread frees them.
    orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array,
    orphan_vision_n: usize,
    /// Slots out of `pending` whose prefill pass is running: neither pending nor decoding, so
    /// a shutdown reaches them only here (queue_mu).
    prefilling: std.ArrayList(*Slot),
    /// Every admitted slot until its memory is freed, whichever list it is in or between (queue_mu).
    live_hold: slot_admission.LiveHold = .{},
    /// The rows of the widest joined forward this decode tick has dispatched (inference thread).
    tick_joined_rows: u32 = 0,
    /// Metrics sink. Null while metrics are off. Populated from LoadParams, and adopted by the inference thread
    /// (its only writer) once `POST /metrics/enable` publishes one. Read once per REQUEST in `finishSlot`.
    metrics: ?*metrics_mod.Metrics,
    /// Tokens forwarded so far by the prefill currently running on the
    /// inference thread; 0 when no prefill is in flight. The counterpart of the
    /// live-token gauge for the OTHER phase — without it the metrics
    /// panel shows nothing while a multi-minute prefill pins the GPU, because
    /// prompt-token counters and prefill-time histograms only advance when the
    /// request finishes. Written per prefill CHUNK, read by the gauge sampler.
    inflight_prefill_tokens: std.atomic.Value(u64),
    /// Post-cache tail the in-flight prefill will forward, same scale as
    /// `inflight_prefill_tokens`; 0 when none is running.
    inflight_prefill_expected: std.atomic.Value(u64),
    /// Counts `pending.len + decoding.len` for back-pressure.
    in_flight: u32,
    /// Capacity for back-pressure. `submit` waits when in_flight >= cap.
    /// `cap = max_concurrent + queue_depth`. queue_depth = 32 hardcoded
    /// (matches the legacy `max_queue_size`).
    queue_cap: u32,
    /// What one unit of a request's restore from SSD reads before the loop has the thread back.
    restore_unit_bytes: u64 = sched_policy.RESTORE_UNIT_BYTES,
    submit_cond: std.Io.Condition,

    inference_thread: ?std.Thread,
    /// `ServerConfig.test_on_cooler`, for the cold loads (read in test builds only).
    test_on_cooler: ?bool = null,
    /// `ServerConfig.test_skip_warm`, for the cold loads (read in test builds only).
    test_skip_warm: bool = false,
    budget_revise_gen: std.atomic.Value(u64) = .init(0),
    shutdown: std.atomic.Value(bool),
    /// Set by `beginShutdown`, the first step of a shutdown (queue_mu): from here no new request, load, image encode,
    /// unload or cache job is taken, while the inference thread still settles what was already in flight.
    draining: bool,
    /// Inference loop is parked on `queue_cond` under `queue_mu` (all idle cleanup/turn teardown for prior work is done).
    parked: bool = false,
    started: std.atomic.Value(bool),
    started_mu: std.Io.Mutex,
    started_cond: std.Io.Condition,

    /// Set true by the inference thread if model load fails. Read by `init`
    /// after `started` is signaled to decide whether to surface a load error.
    load_failed: std.atomic.Value(bool),
    /// Owned, dupe'd error name (e.g. "MissingVisionWeights"). null on
    /// success. Freed in `deinit`.
    load_error_name: ?[]const u8,
    /// Set (under `started_mu`) once the startup load has passed every refusal that runs before its weights load.
    prechecked: bool,
    /// The launch model's claim reference (`ModelRegistry.claimStartupLoad`), held until `releaseStartupPin`.
    startup_pin: ?*LoadedModel,

    /// Construct a Scheduler whose inference thread loads the model. Returns once that load has passed every refusal
    /// that runs before its weights load (`model_load.signalPrechecked`); the load runs on, and `awaitStartupLoad`
    /// waits for it. A refusal returns `error.LoadFailed` here, before anything listens; the inference thread has
    /// already cleaned up any partially-allocated mlx state by then.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        params: model_load.LoadParams,
        max_concurrent: u32,
    ) !*Scheduler {
        const self = try allocator.create(Scheduler);
        errdefer allocator.destroy(self);

        const cap = if (max_concurrent == 0) 1 else max_concurrent;
        // Phase A7: force-batched test hook. The byte-equivalence test sets
        // `SUSHI_FORCE_BATCHED=1` to verify that the batched-kernel
        // output matches the single-slot path token-for-token at temp=0,
        // single client. Uses libc getenv to stay allocator-free.
        const force_batched = blk: {
            const raw = std.c.getenv("SUSHI_FORCE_BATCHED");
            if (raw == null) break :blk false;
            const slice = std.mem.sliceTo(raw.?, 0);
            break :blk std.mem.eql(u8, slice, "1");
        };
        if (force_batched) {
            log.info("[scheduler] force_batched=on (SUSHI_FORCE_BATCHED=1) — single-slot ticks will route through batched kernel\n", .{});
        }
        self.* = .{
            .allocator = allocator,
            .io = io,
            .registry = params.registry,
            .current_model = null,
            .drafter_block_size = 0,
            .kv_quant = params.kv_quant,
            .ctx_size_flag = params.ctx_size,
            .prefix_cache_capacity = params.prefix_cache_capacity,
            .prefix_cache_ram_enabled = params.prefix_cache_ram_enabled,
            .prefix_cache_mem_bytes = params.prefix_cache_mem_bytes,
            .prefix_cache_mem_resolver = params.prefix_cache_mem_resolver,
            .prefix_cache_disk_resolver = params.prefix_cache_disk_resolver,
            .memory_budget_tenths = params.memory_budget_tenths,
            .ssd_budget_bytes = params.ssd_budget_bytes,
            .expert_cache_fit_resolver = params.expert_cache_fit_resolver,
            .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
            .ssm_checkpoint_max = params.ssm_checkpoint_max,
            .mtp = params.mtp,
            .mtp_head_kv_quant = params.mtp_head_kv_quant,
            .mtp_depth = params.mtp_depth,
            .no_drafter = params.no_drafter,
            .drafter_dir = params.drafter_dir,
            .primary_model_dir = params.model_dir,
            .drafter_path = params.drafter_dir,
            .max_concurrent = cap,
            .force_batched = force_batched,
            .queue_mu = .init,
            .queue_cond = .init,
            .pending = std.ArrayList(*Slot).empty,
            .decoding = std.ArrayList(*Slot).empty,
            .load_queue = std.ArrayList(*LoadRequest).empty,
            .unload_queue = std.ArrayList(*UnloadRequest).empty,
            .prefix_clear_queue = std.ArrayList(*prefix_cache_admin.ClearRequest).empty,
            .rearm_forced = std.atomic.Value(bool).init(false),
            .tiers_declined = std.atomic.Value(u32).init(0),
            .rearm_sw = io_util.Stopwatch.init(io),
            .rearm_wait_ns = sched_policy.REARM_PROBE_NS,
            .cleanup_head = null,
            .cleanup_tail = null,
            .pass_cond = .init,
            .pass_waiters = std.atomic.Value(u32).init(0),
            .abandoned = null,
            .orphan_vision = undefined,
            .orphan_vision_n = 0,
            .prefilling = std.ArrayList(*Slot).empty,
            .metrics = params.metrics,
            .inflight_prefill_tokens = std.atomic.Value(u64).init(0),
            .inflight_prefill_expected = std.atomic.Value(u64).init(0),
            .in_flight = 0,
            .queue_cap = cap + 32,
            .submit_cond = .init,
            .inference_thread = null,
            .shutdown = std.atomic.Value(bool).init(false),
            .draining = false,
            .started = std.atomic.Value(bool).init(false),
            .started_mu = .init,
            .started_cond = .init,
            .load_failed = std.atomic.Value(bool).init(false),
            .load_error_name = null,
            .prechecked = false,
            .startup_pin = null,
            .services = params.services,
            .end_turn_for_test = null,
            .cancel_after_chunks_for_test = null,
        };

        if (!params.no_initial_load and try params.registry.claimStartupLoad(
            params.entry,
            model_load.gateEstimateBytes(params.entry.bytes_on_disk, params.config.num_hidden_layers, params.config.hidden_size),
        )) self.startup_pin = params.entry;
        errdefer self.releaseStartupPin();

        const ctx = ThreadCtx{ .scheduler = self, .params = params };
        self.inference_thread = try std.Thread.spawn(.{}, inferenceLoop, .{ctx});

        self.started_mu.lockUncancelable(io);
        while (!self.started.load(.acquire) and !self.prechecked) {
            self.started_cond.waitUncancelable(io, &self.started_mu);
        }
        self.started_mu.unlock(io);
        if (self.started.load(.acquire)) try self.startupLoadOutcome();
        return self;
    }

    /// Blocks until the startup load is done. submit() relies on xfm/weights being live.
    pub fn awaitStartupLoad(self: *Scheduler) !void {
        self.started_mu.lockUncancelable(self.io);
        while (!self.started.load(.acquire)) {
            self.started_cond.waitUncancelable(self.io, &self.started_mu);
        }
        self.started_mu.unlock(self.io);
        try self.startupLoadOutcome();
    }

    fn startupLoadOutcome(self: *Scheduler) !void {
        if (!self.load_failed.load(.acquire)) return;
        // Inference thread already exited cleanly. Join + bubble up.
        if (self.inference_thread) |t| t.join();
        self.inference_thread = null;
        const name = self.load_error_name orelse "unknown";
        log.err("[scheduler] model load failed: {s}\n", .{name});
        return error.LoadFailed;
    }

    /// The current model's hot prefix cache: a view derived from `current_model` each time, never stored.
    pub fn hotPrefixCache(self: *const Scheduler) ?*prefix_cache_mod.HotPrefixCache {
        const model = self.current_model orelse return null;
        return if (model.prefix_cache) |*hc| hc else null;
    }

    /// The current model's DFlash drafter, derived as `hotPrefixCache` is.
    pub fn currentDflash(self: *const Scheduler) ?*DflashModel {
        const model = self.current_model orelse return null;
        return model.dflash;
    }

    pub fn releaseStartupPin(self: *Scheduler) void {
        const entry = self.startup_pin orelse return;
        self.startup_pin = null;
        self.registry.releaseStatus(entry);
    }

    pub fn deinit(self: *Scheduler) void {
        self.shutdown.store(true, .release);
        // Wake inference thread if it's waiting on queue_cond.
        self.queue_mu.lockUncancelable(self.io);
        self.queue_cond.broadcast(self.io);
        self.submit_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);

        if (self.inference_thread) |t| t.join();
        self.releaseStartupPin();

        // Drain any leftover slots — should be empty if all conn threads
        // called `complete` properly, but defensive. Inference thread has
        // already exited by now (joined above), so freeing here is safe.
        for (self.pending.items) |slot| slot.deinit();
        self.pending.deinit(self.allocator);
        for (self.decoding.items) |slot| slot.deinit();
        self.decoding.deinit(self.allocator);
        while (self.popCleanupLocked()) |slot| slot.deinit();
        destroyAbandoned(self.abandoned);
        for (self.orphan_vision[0..self.orphan_vision_n]) |ve| vision_queue.freeVisionArray(ve);
        self.prefilling.deinit(self.allocator);
        self.failQueuedWaiters();
        self.load_queue.deinit(self.allocator);
        self.unload_queue.deinit(self.allocator);
        self.prefix_clear_queue.deinit(self.allocator);

        // Plan 05: mlx-allocating state lives on the `LoadedModel` owned by
        // the registry. We can't free the entries here (registry teardown
        // happens later, after serve() returns), but we DO need to release
        // their mlx pieces while we still have a thread bound to the mlx
        // GPU stream — that's actually the calling thread, since the
        // existing pattern frees mlx_array refcount-zeros from
        // `Scheduler.deinit` directly. Walk EVERY .ready entry in the
        // registry (multi-model: more than just `current_model`).
        {
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            var it = self.registry.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const entry = entry_ptr.*;
                if (entry.state == .ready or entry.state == .evicting) {
                    entry.unloadResident();
                    self.registry.finalizeEvictionLocked(entry);
                }
            }
        }
        self.current_model = null;
        self.services.storage.invalidateHotCacheBudget();
        if (self.load_error_name) |n| self.allocator.free(n);

        self.allocator.destroy(self);
    }

    /// Whether new work is refused: a shutdown was asked (queue_mu). The flag counts before `beginShutdown`, which
    /// runs when the accept loop next sees it, up to a second later: no waiting request is admitted in that gap.
    fn refusingLocked(self: *const Scheduler) bool {
        return self.draining or self.shutdown.load(.acquire) or self.services.shutdownRequested();
    }

    /// Ends every queued cold load the inference thread has not taken with the shutdown error: their requesters roll
    /// back their entry and free what they hold.
    fn failQueuedWaiters(self: *Scheduler) void {
        for (self.load_queue.items) |req| finishShutdown(self, req);
        self.load_queue.clearRetainingCapacity();
        for (self.unload_queue.items) |req| {
            req.done_mu.lockUncancelable(self.io);
            req.shutdown = true;
            req.done = true;
            req.done_cond.broadcast(self.io);
            req.done_mu.unlock(self.io);
        }
        self.unload_queue.clearRetainingCapacity();
        for (self.prefix_clear_queue.items) |req| {
            req.done_mu.lockUncancelable(self.io);
            req.shutdown = true;
            req.done = true;
            req.done_cond.broadcast(self.io);
            req.done_mu.unlock(self.io);
        }
        self.prefix_clear_queue.clearRetainingCapacity();
    }

    fn finishShutdown(self: *Scheduler, req: *LoadRequest) void {
        req.done_mu.lockUncancelable(self.io);
        req.outcome = .shutdown;
        req.done = true;
        req.done_cond.broadcast(self.io);
        req.done_mu.unlock(self.io);
    }

    /// Hands `req` to the inference thread through `queue`, refused once a shutdown was asked.
    fn post(self: *Scheduler, queue: anytype, req: anytype) (error{Shutdown} || std.mem.Allocator.Error)!void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        if (self.refusingLocked()) return error.Shutdown;
        try queue.append(self.allocator, req);
        self.queue_cond.broadcast(self.io);
    }

    /// Submit a new request. Builds a Slot, queues it, returns the handle.
    /// Blocks if the queue is full (i.e. `in_flight >= queue_cap`). When
    /// the scheduler is shutting down this returns `error.Shutdown`.
    pub fn setEndTurnForTest(self: *Scheduler, v: ?EndTurnForTest) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.end_turn_for_test = v;
    }

    pub fn setCancelAfterChunksForTest(self: *Scheduler, n: ?u32) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.cancel_after_chunks_for_test = n;
    }

    pub fn submit(self: *Scheduler, params: SubmitParams) !*Slot {
        // Construct the slot up front so we don't hold the queue mutex
        // through any allocation. Per-request `kv_quant_config` override (Wave
        // 1.A) wins over the process-level default carried on the scheduler.
        // Phase D fix: use the slot's target-model config (not the
        // scheduler's startup-model config) so per-slot state allocation
        // (KVCache shape, SSM entries) matches the model that will
        // actually run the request. Critical when two models with
        // different architectures (e.g. pure-attention + hybrid SSM)
        // share one scheduler.
        const slot = self.initSlot(params) catch |err| {
            if (params.vision_embeddings) |ve| self.orphanVision(ve);
            if (params.deferred_media) |d| d.deinit();
            return err;
        };
        // The slot may own GPU arrays that only the inference thread frees.
        errdefer self.abandon(slot);

        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);

        while (self.in_flight >= self.queue_cap and !self.refusingLocked()) {
            self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
        }
        if (self.refusingLocked()) return error.Shutdown;

        try self.prefilling.ensureUnusedCapacity(self.allocator, self.in_flight + 1);
        // The stable id the log lines and the `/metrics.json` session rows carry, stamped before the slot becomes
        // visible to the inference thread; immutable from here.
        slot.request_id = params.request_id orelse self.takeRequestId();
        if (comptime @import("builtin").is_test) self.submitted_for_test += 1;

        try self.pending.append(self.allocator, slot);
        if (comptime @import("builtin").is_test) if (self.end_turn_for_test) |e| if (e.cache_key == params.cache_key) {
            self.end_turn_for_test = null;
            slot.max_tokens = @min(slot.max_tokens, e.after);
            slot.end_turn_at_cap_for_test = true;
        };
        self.in_flight += 1;
        self.queue_cond.broadcast(self.io);
        return slot;
    }

    fn abandon(self: *Scheduler, slot: *Slot) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        slot.abandoned_next = self.abandoned;
        self.abandoned = slot;
        self.queue_cond.broadcast(self.io);
    }

    fn initSlot(self: *Scheduler, params: SubmitParams) !*Slot {
        // The table became the slot's with the call (`SubmitParams.mrope_pos`): with no slot made, it is freed here.
        errdefer if (params.mrope_pos) |table| self.allocator.free(table);
        if ((params.full_prompt orelse params.prompt_ids).len == 0) return error.EmptyPrompt;
        const slot_config: *const ModelConfig = params.model.config orelse return error.ModelNotReady;
        const eff_kv_quant = params.kv_quant_config orelse
            trunk.KvCacheChoice.resolve(self.kv_quant, slot_config.overrides.kv_quant).config;
        try sched.checkKvQuant(slot_config, eff_kv_quant);
        return Slot.init(self.allocator, self.io, slot_config, params, eff_kv_quant);
    }

    /// `submit` failed before any slot owned `ve`; only the inference thread may free it. Waits
    /// for room rather than allocating; a shutting-down scheduler drops it with the process.
    pub fn orphanVision(self: *Scheduler, ve: mlx.mlx_array) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        while (self.orphan_vision_n == vision_queue.orphan_vision_cap and !self.refusingLocked()) {
            self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
        }
        if (self.orphan_vision_n == vision_queue.orphan_vision_cap) return;
        self.orphan_vision[self.orphan_vision_n] = ve;
        self.orphan_vision_n += 1;
        self.queue_cond.broadcast(self.io);
    }

    /// Hand the slot off to the inference thread for cleanup, and notify any
    /// submitter waiting for queue space. Must be called once per slot
    /// returned by `submit`. Safe whether or not the slot finished normally.
    ///
    /// Why not free here: `slot.deinit()` walks the per-slot KVCache and
    /// calls `mlx_array_free` on each entry. Refcount-shared GPU memory
    /// release queues work against the array's owning stream, which is the
    /// inference thread's. Freeing from a conn thread without that stream
    /// binding crashes mlx 0.31.2 ("no Stream(gpu, N) in current thread").
    /// So we remove the slot from any active list (so the inference thread
    /// stops touching it) and queue it for cleanup on the inference thread.
    pub fn complete(self: *Scheduler, slot: *Slot) void {
        // Mark cancelled so any in-flight tick filters this slot out of its
        // active list before we remove it from `decoding`. Idempotent.
        slot.cancelled.store(true, .release);

        self.queue_mu.lockUncancelable(self.io);

        // Remove from pending (rare — only if conn thread cancels before
        // prefill) and from decoding (the common case). After this, only the
        // cleanup queue references the slot, so the next inference-thread
        // cleanup drain can safely deinit it.
        var i: usize = 0;
        while (i < self.pending.items.len) : (i += 1) {
            if (self.pending.items[i] == slot) {
                _ = self.pending.orderedRemove(i);
                break;
            }
        }
        // No new pass can take it (cancelled); wait out the one that has it. It stays in `decoding`
        // meanwhile, so exclusive admission sees it until it reaches the cleanup queue, unless a cull
        // already dropped it, which commits first (`commitsAtCull`).
        waitPassesOut(self, &slot.in_pass);
        i = 0;
        while (i < self.decoding.items.len) : (i += 1) {
            if (self.decoding.items[i] == slot) {
                _ = self.decoding.orderedRemove(i);
                break;
            }
        }

        self.pushCleanupLocked(slot);
        if (self.in_flight > 0) self.in_flight -= 1;
        self.queue_cond.broadcast(self.io); // wake inference thread to drain
        self.submit_cond.broadcast(self.io); // wake any blocked submitter
        self.queue_mu.unlock(self.io);
    }

    /// Appends `slot` to the FIFO cleanup list (queue_mu held).
    pub fn pushCleanupLocked(self: *Scheduler, slot: *Slot) void {
        std.debug.assert(slot.cleanup_next == null and self.cleanup_tail != slot);
        slot.cleanup_next = null;
        if (self.cleanup_tail) |tail| {
            tail.cleanup_next = slot;
        } else {
            self.cleanup_head = slot;
        }
        self.cleanup_tail = slot;
    }

    /// Pops the oldest slot from the FIFO cleanup list (queue_mu held, or single-threaded teardown).
    pub fn popCleanupLocked(self: *Scheduler) ?*Slot {
        const head = self.cleanup_head orelse return null;
        self.cleanup_head = head.cleanup_next;
        if (self.cleanup_head == null) self.cleanup_tail = null;
        head.cleanup_next = null;
        return head;
    }

    /// True once both the cleanup list and the abandoned list are empty (queue_mu held).
    pub fn cleanupSettledLocked(self: *const Scheduler) bool {
        return self.cleanup_head == null and self.abandoned == null;
    }

    /// Drains all queued cleanup slots through `drainSlots` in batches of 16 (inference thread / tests).
    pub fn drainCleanupQueue(self: *Scheduler) void {
        while (true) {
            var batch: [16]*Slot = undefined;
            var n: usize = 0;
            {
                self.queue_mu.lockUncancelable(self.io);
                defer self.queue_mu.unlock(self.io);
                while (n < batch.len) {
                    batch[n] = self.popCleanupLocked() orelse break;
                    n += 1;
                }
            }
            if (n == 0) return;
            drainSlots(self, batch[0..n]);
        }
    }

    /// Frees every queued cleanup slot directly without running `drainSlots` (test cleanup helper).
    pub fn deinitCleanupQueueForTest(self: *Scheduler) void {
        while (self.popCleanupLocked()) |slot| slot.deinit();
    }

    /// Releases one pass reference on `slot` and wakes any waiter when `in_pass` hits 0.
    /// Caller must NOT hold `self.queue_mu`.
    pub fn leavePass(self: *Scheduler, slot: *Slot) void {
        self.leavePassBatch(&.{slot});
    }

    fn leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
        var wake = false;
        for (slots) |s| {
            if (s.in_pass.fetchSub(1, .seq_cst) == 1 and self.pass_waiters.load(.seq_cst) > 0) {
                wake = true;
            }
        }
        if (wake) {
            self.queue_mu.lockUncancelable(self.io);
            self.pass_cond.broadcast(self.io);
            self.queue_mu.unlock(self.io);
        }
    }

    /// Wait out the inference pass that holds a cancelled slot, so its statistics stop changing.
    /// The tick filters cancelled slots under `queue_mu`, so no new pass can take it afterwards.
    pub fn quiesce(self: *Scheduler, slot: *Slot) void {
        std.debug.assert(slot.cancelled.load(.acquire));
        self.queue_mu.lockUncancelable(self.io);
        waitPassesOut(self, &slot.in_pass);
        self.queue_mu.unlock(self.io);
    }

    /// The first step of a shutdown, one sweep under one lock: from here every new request, load, image encode, unload
    /// and cache job is refused with `error.Shutdown` (a submitter waiting for room included), every in-flight slot is
    /// cancelled so its connection thread unblocks and runs its `complete`, and every queued load and encode fails.
    /// `server.serve` then waits for the connection threads before `deinit`. Frees nothing: the threads own their slots.
    pub fn beginShutdown(self: *Scheduler) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.draining = true;
        for (self.pending.items) |slot| slot.cancelForShutdown();
        for (self.prefilling.items) |slot| slot.cancelForShutdown();
        for (self.decoding.items) |slot| slot.cancelForShutdown();
        self.failQueuedWaiters();
        self.submit_cond.broadcast(self.io);
        self.queue_cond.broadcast(self.io);
    }

    /// What a shutdown still waits on, for its log line: the requests not yet completed, by id, and the models still
    /// held, with their holds.
    pub fn stillHeld(self: *Scheduler, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        w.writeAll("requests") catch {};
        {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            for ([_][]const *Slot{ self.pending.items, self.prefilling.items, self.decoding.items }) |list| for (list) |slot| {
                w.print(" {d}", .{slot.request_id}) catch {};
            };
        }
        w.writeAll(", models") catch {};
        self.registry.mutex.lockUncancelable(self.io);
        defer self.registry.mutex.unlock(self.io);
        var it = self.registry.entries.valueIterator();
        while (it.next()) |e| {
            const n = e.*.refcount.load(.acquire);
            if (n > 0) w.print(" {s} ({d} holds)", .{ e.*.id, n }) catch {};
        }
        return w.buffered();
    }

    /// The next request's id: taken on the connection thread as a request is read, so every line about it, the
    /// first included, names it.
    pub fn takeRequestId(self: *Scheduler) u64 {
        return self.req_seq.fetchAdd(1, .monotonic);
    }

    pub fn beginTickJoined(self: *Scheduler) void {
        self.tick_joined_rows = 0;
    }

    /// A joined forward of `rows` is about to run: called where one is dispatched, so no caller can leave it out.
    /// Single-row dispatches are not joined (`batched_group_size == 0` means none shared a pass).
    pub fn noteJoinedForward(self: *Scheduler, rows: usize) void {
        if (rows < 2) return;
        self.tick_joined_rows = @max(self.tick_joined_rows, @as(u32, @intCast(rows)));
    }

    /// `batched_group_size`: the rows of the tick's widest joined forward, 0 when it joined none.
    pub fn publishTickJoined(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(self.tick_joined_rows);
    }

    /// Clear `batched_group_size` when no slots are decoding (idle or prefill-only).
    pub fn resetJoinedGauge(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(0);
    }

    pub const GaugeState = struct {
        phases: metrics_mod.Phases,
        busy: bool,
    };

    /// Queue counts plus whether the inference loop is actively servicing work (requests, loads, unloads, media),
    /// read in one hold of `queue_mu` for the adaptive gauge sampler.
    pub fn gaugeState(self: *Scheduler) GaugeState {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        var prefilling: u64 = 0;
        // A slot is appended to `decoding` before its prefill pass lets go of it.
        for (self.prefilling.items) |slot| {
            if (std.mem.indexOfScalar(*Slot, self.decoding.items, slot) == null) prefilling += 1;
        }
        return .{
            .phases = .{ .pending = self.pending.items.len, .prefilling = prefilling, .decoding = self.decoding.items.len },
            .busy = !self.parked or self.in_flight > 0 or hasWorkPendingLocked(self),
        };
    }

    /// The requests it holds, by where each one is: what the queue gauges publish (`Metrics.setPhases`).
    pub fn phaseCounts(self: *Scheduler) metrics_mod.Phases {
        return self.gaugeState().phases;
    }

    /// Cancel a single in-flight slot by its request_id (user/dashboard cancellation).
    /// Returns true if a matching slot was found and cancelled, false otherwise.
    pub fn cancelSlotById(self: *Scheduler, request_id: u64) bool {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        for (self.pending.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        for (self.prefilling.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        for (self.decoding.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        return false;
    }

    /// Plan 05 Phase D: resolve `id_or_empty` ("" / "sushi" → default)
    /// to a refcounted, ready `*LoadedModel`. Cold-loads on demand: if the
    /// entry is `.unloaded`, parses CPU state, picks an LRU victim if
    /// over caps, and posts a `LoadRequest` to the inference thread,
    /// blocking until the load completes.
    ///
    /// Caller MUST call `release(lm)` once done.
    ///
    /// Errors:
    ///   error.UnknownModelId    — id isn't in the registry.
    ///   error.NoDefaultModel    — id empty AND no default set.
    ///   error.NotEnoughMemory   — would exceed --max-resident-mem and no LRU victim.
    ///   error.ResidentModelsCapReached — --max-resident-models models are resident and none is evictable.
    ///   error.InsufficientMemory — memory preflight refused the load (free
    ///                             RAM can't hold weights + headroom).
    ///   error.LoadFailed        — inference thread reported a load failure.
    ///   error.Shutdown          — scheduler is shutting down.
    /// `report` (null: nobody answers from it) receives what this call's own load reports beside its error.
    pub fn ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        if (self.shutdownAsked()) return error.Shutdown;
        return self.refuseAfterShutdown(try self.ensureLoadedWith(id_or_empty, false, report));
    }

    /// `ensureLoaded` for an explicit load request: a model whose last load failed is tried again with the
    /// current settings and memory instead of answering from the stored failure.
    pub fn ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        if (self.shutdownAsked()) return error.Shutdown;
        return self.refuseAfterShutdown(try self.ensureLoadedWith(id_or_empty, true, report));
    }

    /// Every route asked after a shutdown answers it, whatever the model's state: checked at the entry of every model
    /// call, and again on a model held or loaded as the shutdown came.
    fn shutdownAsked(self: *const Scheduler) bool {
        return self.registry.shutting_down.load(.acquire) or self.services.shutdownRequested();
    }

    fn refuseAfterShutdown(self: *Scheduler, lm: *LoadedModel) error{Shutdown}!*LoadedModel {
        if (!self.shutdownAsked()) return lm;
        self.registry.releaseStatus(lm);
        return error.Shutdown;
    }

    fn ensureLoadedWith(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
        // A rescan can retire the entry this load resolved before it claims it: resolve again, and find the entry the
        // registry lists under that id now (a folder moved back) or none.
        var tries: u8 = 0;
        while (true) : (tries += 1) {
            return self.ensureLoadedOnce(id_or_empty, retry_failed, report) catch |err| switch (err) {
                error.EntryRetired => if (tries < 3) continue else error.UnknownModelId,
                else => err,
            };
        }
    }

    fn ensureLoadedOnce(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
        var unread: LoadReport = .{};
        const rep = report orelse &unread;
        rep.* = .{};
        // Fast path: ready entries. registry.ensureLoaded handles waiting
        // out .loading / .evicting transitions by other callers.
        const fast_result = self.registry.ensureLoadedNaming(id_or_empty, retry_failed, &rep.stored);
        if (fast_result) |lm| return lm else |err| switch (err) {
            error.NotLoaded => {}, // fall through to slow path
            else => return err,
        }

        // Slow path: cold load. Resolve the entry. Re-acquire mutex and
        // re-check state — between the fast-path call and now another
        // caller could have completed the load.
        const entry = try self.registry.resolveEntry(id_or_empty);
        var gate_buf: [512]u8 = undefined;
        if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

        // CPU-only pre-load: parse config / load tokenizer / load chat
        // config. Cheap (~tens of ms); kept outside the mutex so other
        // requests on other models stay unblocked. On failure, the attempt
        // stores it so /v1/models surfaces the failure (and future
        // ensureLoaded calls fail fast instead of re-tripping the same parse
        // error). FileNotFound / parse errors land here.
        var attempt = self.registry.beginAttempt(entry);
        defer attempt.end();
        const settings = model_settings.overrideFor(self.allocator, self.io, entry.path);
        const cpu_state = model_load.preloadCpuState(self.allocator, self.io, entry.path) catch |err| {
            attempt.outcome = .{ .failed = err };
            rep.failed = err;
            return ModelRegistry.loadErrorFromName(@errorName(err));
        };
        // Ownership: on success transfers to the entry inside the
        // inference thread's `doLoadOnInferenceThread`; on any error from
        // here on, free them ourselves before returning.
        var owned = cpu_state;
        var owned_active: bool = true;
        defer if (owned_active) model_load.freeCpuState(self.allocator, &owned);
        model_load.applyModelSettings(owned.config, settings);
        if (comptime @import("builtin").is_test) if (self.test_on_cooler) |on| @import("cooler_side.zig").forTest(owned.config, on);
        var launch_buf: [384]u8 = undefined;
        if (model_load.launchRefusal(&launch_buf, owned.config, self.kv_quant, self.ctx_size_flag)) |r| {
            log.err("{s}\n", .{r.line});
            rep.record(r.line);
            return r.err;
        }

        // Victims selected by the eviction planner (multi-victim: one load may
        // need to free several models to fit). Lives on this stack frame; the
        // slice handed to the LoadRequest stays valid while we block on `done`.
        var victims_buf: [16]*LoadedModel = undefined;
        var n_victims: usize = 0;

        if (self.memory_budget_tenths == 0 and self.ssd_budget_bytes == 0 and owned.config.overrides.budget_settings_conflict) {
            log.err("{s}\n", .{bills.budget_settings_conflict_msg});
            rep.record(bills.budget_settings_conflict_msg);
            return error.ConflictingBudgetSettings;
        }
        // Single-pass CheckpointCatalog opened ONCE across both the cold-load gate and the
        // inference-thread load (`req.catalog` borrows `&gate_catalog` until `req.done`).
        var gate_catalog = model_load.openLoadCatalog(self.io, self.allocator, entry.path, owned.config);
        defer if (gate_catalog) |*c| c.deinit();

        const settings_choice = model_load.resolveBudget(
            self.memory_budget_tenths,
            self.ssd_budget_bytes,
            owned.config.overrides.memory_budget_tenths,
            owned.config.overrides.ssd_budget_gb,
            owned.config.supportsExpertStreaming(),
        );
        const settings_budget = settings_choice.bytes;
        const streaming_gate_bytes: ?u64 = blk_gate: {
            const gate_scope = if (gate_catalog) |*c| c.enter() else null;
            defer if (gate_scope) |s| s.end();
            break :blk_gate if (expert_stream_mod.expertStreamingEngaged(
                owned.config.supportsExpertStreaming(),
                owned.config.expertStreamingRequired(),
                settings_budget,
            )) blk: {
                if (settings_budget == 0 and model_load.ramDefaultTierFor(owned.config) == null) return error.ExpertStreamingRequired;
                const mtp = model_load.mtpChoiceFor(self.mtp, owned.config);
                const head_supported = if (gate_catalog) |*c|
                    model_load.streamedHeadSupportedFromCatalog(self.io, self.allocator, c, owned.config)
                else
                    model_load.streamedHeadSupportedAt(self.io, self.allocator, owned.config, entry.path);
                const verdict = model_load.mtpStreamingVerdict(mtp, head_supported);
                switch (verdict) {
                    .keep => owned.config.stream_mtp_head = true,
                    .refuse => return error.ExpertStreamingMtpUnsupported,
                    .drop_settings => owned.config.overrides.mtp = false,
                    .drop_default, .off => {},
                }
                const assistant_bytes = try model_load.streamedAssistantBytes(self.io, self.allocator, owned.config, self.no_drafter, model_load.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path), entry.path);
                const geom = if (gate_catalog) |*c|
                    try model_load.computeStreamingGeometry(self.io, self.allocator, c, owned.config)
                else
                    try model_load.computeStreamingGeometryForDir(self.io, self.allocator, entry.path, owned.config);
                const load_vision = model_load.coldLoadVision(owned.config, true);
                const pack = model_load.packFromGeometry(&geom, owned.config, assistant_bytes);
                const gate_budget: model_load.SsdBudgetChoice = if (settings_choice.mode == .total_memory or settings_budget > 0)
                    settings_choice
                else
                    .{ .bytes = model_load.ramDefaultFromGeometry(self.io, owned.config, &geom, model_load.ramDefaultTierFor(owned.config).?, load_vision, assistant_bytes, null).bytes, .origin = .ram_default, .setting_ignored = false };
                const gate_solved = model_load.resolveStreamedColdLoadGate(&pack, gate_budget.mode, gate_budget.bytes, load_vision, mtp.on, true) catch |e| {
                    if (e == error.SsdBudgetBelowResident) {
                        var text_buf: [512]u8 = undefined;
                        const text = model_load.ssdBudgetBelowRefusalFromGeometry(&text_buf, owned.config, &geom, entry.path, gate_budget, load_vision, assistant_bytes);
                        log.err("{s}\n", .{text});
                        rep.record(text);
                    }
                    return e;
                };
                switch (gate_solved) {
                    .too_small => |ts| {
                        const src: bills.BudgetSource = if (settings_choice.origin == .flag) .flag else .setting;
                        var text_buf: [640]u8 = undefined;
                        if (ts.below_vision) {
                            const text = model_load.memoryBudgetVisionRefusal(&text_buf, settings_choice.tenths, pack.split.vision, ts.min_tenths, src);
                            log.err("{s}\n", .{text});
                            rep.record(text);
                            return error.SsdBudgetBelowVision;
                        }
                        const text = bills.memoryBudgetBelowText(&text_buf, settings_choice.tenths, .{
                            .min_tenths = ts.min_tenths,
                            .total_need_bytes = ts.floor.total_need_bytes,
                            .weights_and_scratch_bytes = ts.floor.weights_budget_bytes -| ts.floor.cache_bytes,
                            .cache_floor_bytes = ts.floor.cache_bytes,
                            .serving_bytes = ts.floor.serving_bytes,
                        }, src, false);
                        log.err("{s}\n", .{text});
                        rep.record(text);
                        return error.SsdBudgetBelowResident;
                    },
                    .gate_bytes => |bytes| break :blk bytes,
                }
            } else if (try sched.coldLoadBill(.{
                .io = self.io,
                .allocator = self.allocator,
                .config = owned.config,
                .path = entry.path,
                .load_vision = model_load.coldLoadVision(owned.config, false),
                .mtp_on = model_load.mtpChoiceFor(self.mtp, owned.config).on,
                .no_drafter = self.no_drafter,
                .drafter_dir = model_load.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                .load_serving_bill = self.services.storage.load_serving_bill,
            })) |bill|
                bill
            else if (model_mod.usesSushiQuantMemoryBill(owned.config))
                try model_load.residentColdLoadBillBytes(
                    self.io,
                    self.allocator,
                    owned.config,
                    entry.path,
                    model_load.coldLoadVision(owned.config, false),
                    model_load.mtpChoiceFor(self.mtp, owned.config).on,
                    self.no_drafter,
                    model_load.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                    self.services.storage.load_serving_bill,
                )
            else
                null;
        };

        // ── Stage 1 (registry mutex): claim .loading, plan eviction.
        {
            self.registry.mutex.lockUncancelable(self.io);
            errdefer self.registry.mutex.unlock(self.io); // the one unlock of every error return

            // Wait out any concurrent .loading / .evicting state.
            wait_loop: while (true) {
                switch (entry.state) {
                    .ready => {
                        _ = entry.refcount.fetchAdd(1, .acq_rel);
                        self.registry.mutex.unlock(self.io);
                        return entry;
                    },
                    .loading, .evicting => {
                        try self.registry.waitStateChangeLocked();
                        continue :wait_loop;
                    },
                    .unloaded, .error_state => {
                        if (entry.state == .error_state and !retry_failed) {
                            rep.stored.set(entry.error_name);
                            return ModelRegistry.loadErrorFromName(entry.error_name);
                        }
                        // Another model's load turns resident when it ends: plan after it, so a model switch queues
                        // behind it instead of loading past the count cap. A stored failure stays until the claim.
                        if (self.registry.otherLoadInFlightLocked(entry)) {
                            try self.registry.waitStateChangeLocked();
                            continue :wait_loop;
                        }
                        break :wait_loop;
                    },
                }
            }
            // Checked again under the mutex a download start holds while it enqueues, so the two never overlap.
            if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

            try attempt.claimLocked();

            // Estimate post-load bytes (`gateEstimateBytes`).
            const estimated: u64 = streaming_gate_bytes orelse model_load.gateEstimateBytes(entry.bytes_on_disk, owned.config.num_hidden_layers, owned.config.hidden_size);

            // Reserve this load's estimate BEFORE planning eviction, so a
            // concurrent loader sees the pending allocation in its own gate.
            // Without this, two loads can both read a stale resident total
            // (one's bytes not yet committed at markReady), both skip eviction,
            // and oversubscribe GPU memory → Metal OOM → process crash.
            self.registry.reserveLoadWithLedgerLocked(entry, estimated, @import("static_bill.zig").onLedger(owned.config, true));

            // Evict LRU victims until both caps hold for this reservation
            // (multi-victim). On failure — every other resident model is pinned
            // by an in-flight request — roll back and surface a 503 instead of
            // loading anyway and crashing.
            const n = self.registry.planEvictionsLocked(entry.id, &victims_buf) orelse {
                // Name the numbers. A refusal that logs NOTHING sends the user
                // hunting for a concurrent request that does not exist: on an
                // idle server the cause is always the static cap (#126), and
                // the flag that moves it is not otherwise discoverable.
                const count_cap = self.registry.countHeldLocked(entry.id) + 1 > self.registry.max_resident_models;
                if (count_cap) {
                    log.err("Refusing to load {s}: --max-resident-models is {d} and {d} model(s) are resident, none evictable (each is serving a request). Retry when one ends, or raise the cap.\n", .{
                        entry.id, self.registry.max_resident_models, self.registry.countLoadedLocked(),
                    });
                } else {
                    var text_buf: [768]u8 = undefined;
                    const refusal_mem = self.registry.memCapForRefusalLocked(entry.id, estimated);
                    const text = bills.residentBudgetRefusalText(&text_buf, estimated, refusal_mem.cap, refusal_mem.held, self.registry.countLoadedLocked());
                    log.err("Refusing to load {s}: {s}\n", .{ entry.id, text });
                    rep.record(text);
                }
                return if (count_cap) error.ResidentModelsCapReached else error.NotEnoughMemory;
            };
            n_victims = n;
            attempt.victims = victims_buf[0..n_victims];
            // Drain readers on each victim before the inference thread frees it.
            for (victims_buf[0..n_victims]) |v| try self.registry.waitForRefcountZeroLocked(v);
            self.registry.mutex.unlock(self.io);
        }

        // ── Stage 2: build + post LoadRequest, wait for completion.
        const cold_disk = coldLoadDisk(self.services.storage, self.ssm_checkpoint_stride, self.prefix_cache_capacity, self.prefix_cache_ram_enabled);
        if (comptime @import("builtin").is_test) owned.config.test_skip_warm = self.test_skip_warm;
        var req = LoadRequest{
            .entry = entry,
            .config = owned.config,
            .tok = owned.tok,
            .chat_config = owned.chat_config,
            .model_dir = entry.path,
            .catalog = if (gate_catalog) |*c| c else null,
            // Every retained launch setting is re-applied from self.
            // `--no-drafter` / `--drafter` reach cold loads too; the path
            // itself is scoped by `coldLoadDrafterDir`.
            .drafter_dir = model_load.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
            .no_drafter = self.no_drafter,
            .load_vision = model_load.coldLoadVision(owned.config, false),
            .warmup_eager = true,
            .kv_quant = self.kv_quant,
            // Cold loads get the SAME prefix-cache configuration as the
            // startup model — pre-plumbing these were (1, 0, stride 0),
            // which silently degraded warm reuse after every model switch.
            .prefix_cache_capacity = self.prefix_cache_capacity,
            .prefix_cache_ram_enabled = self.prefix_cache_ram_enabled,
            .prefix_cache_mem_bytes = self.prefix_cache_mem_bytes,
            .prefix_cache_mem_resolver = self.prefix_cache_mem_resolver,
            .prefix_cache_disk_bytes = cold_disk.bytes,
            .prefix_cache_disk_resolver = self.prefix_cache_disk_resolver,
            .memory_budget_tenths = self.memory_budget_tenths,
            .ssd_budget_bytes = self.ssd_budget_bytes,
            .expert_cache_fit_resolver = self.expert_cache_fit_resolver,
            .ssm_checkpoint_stride = cold_disk.stride,
            .ssm_checkpoint_max = self.ssm_checkpoint_max,
            // Cold loads honor the launch-flag MTP settings too (same reason
            // as prefix-cache above) — pre-plumbing these were LoadRequest
            // defaults, so --no-mtp / --mtp-max-depth were silently dropped on
            // every on-demand load and model switch.
            .mtp = self.mtp,
            .mtp_head_kv_quant = self.mtp_head_kv_quant,
            .mtp_depth = self.mtp_depth,
            .evict_entries = victims_buf[0..n_victims],
        };

        try self.post(&self.load_queue, &req);
        attempt.posted();

        // Block until the inference thread signals done.
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        req.done_mu.unlock(self.io);

        // On success the inference thread took ownership of cpu_state; otherwise we still hold it.
        attempt.outcome = req.outcome;
        switch (req.outcome) {
            .pending => unreachable, // `done` comes with an outcome
            .ok => {},
            .shutdown => return error.Shutdown,
            .failed => |err| {
                rep.failed = err;
                rep.context = req.memory_context_refusal;
                if (req.refusal_text_len > 0) rep.record(req.refusal_text[0..req.refusal_text_len]);
                // Mapped to a typed error so a memory-preflight refusal surfaces as a
                // named 503, not the generic "Model load failed" 500 (#144).
                return ModelRegistry.loadErrorFromName(@errorName(err));
            },
        }

        // Success — inference thread installed cpu_state onto the entry.
        owned_active = false;
        model_load.logConcurrency(owned.config);

        // Already referenced since the claim, so no other load evicted it; only an explicit
        // unload can have claimed it since `markReady`, and that is a 503, not a failed load.
        self.registry.mutex.lockUncancelable(self.io);
        const ready = entry.state == .ready;
        self.registry.mutex.unlock(self.io);
        if (!ready) return error.NotLoaded;
        attempt.kept = true;
        return entry;
    }

    /// Release a borrowed pointer obtained from `ensureLoaded`. Forwards
    /// to the registry so the refcount decrement + LRU clock bump happen
    /// under registry.mutex.
    pub fn release(self: *Scheduler, lm: *LoadedModel) void {
        self.registry.release(lm);
    }

    /// `release` for a status read — same refcount protocol, no recency
    /// stamp. See `ModelRegistry.releaseStatus`.
    pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        self.registry.releaseStatus(lm);
    }

    /// Free a model's resident GPU state, returning its registry stub to
    /// `.unloaded` so it can reload later. Idempotent — a non-resident model
    /// returns immediately. Marks the entry `.evicting`, drains in-flight
    /// requests (refcount → 0), then hands the mlx free to the inference
    /// thread (stream-bound). Blocks until the free completes.
    /// How long an unload waits for the requests that hold its model, new requests to it waiting behind it meanwhile,
    /// before it refuses with `error.ModelBusy` and the model serves on.
    const UNLOAD_DRAIN_MS: i64 = 30_000;
    /// `UNLOAD_DRAIN_MS`, which a test shortens.
    pub var unload_drain_ms: i64 = UNLOAD_DRAIN_MS;

    pub fn unloadModel(self: *Scheduler, id_or_empty: []const u8) !void {
        return self.unloadModelIfIdle(id_or_empty, null);
    }

    /// `unloadModel` with an optional idle precondition, re-checked under the
    /// registry mutex at the moment we commit.
    ///
    /// The sweep picks a victim, drops the mutex, then calls in, so a request
    /// can arrive in that gap: refcount and age are re-checked under the mutex
    /// before committing. (`planEvictionsLocked` picks and marks under one
    /// hold instead; the sweep cannot, because the unload itself is slow.)
    pub fn unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) !void {
        if (self.shutdownAsked()) return error.Shutdown;
        const entry = try self.registry.resolveEntry(id_or_empty);
        {
            self.registry.mutex.lockUncancelable(self.io);
            wait: while (true) {
                switch (entry.state) {
                    // Already free (or failed-load stub) → nothing to do.
                    .unloaded, .error_state => {
                        self.registry.mutex.unlock(self.io);
                        return;
                    },
                    // Another caller is mid load/evict — wait it out, then
                    // re-check (it may end up resident or unloaded).
                    .loading, .evicting => {
                        self.registry.waitStateChangeLocked() catch |err| {
                            self.registry.mutex.unlock(self.io);
                            return err;
                        };
                        continue :wait;
                    },
                    .ready => break :wait,
                }
            }
            if (idle_window_ms) |window_ms| {
                const now_ms = io_util.nowMsMonotonic(self.io);
                if (!model_registry_mod.ModelRegistry.idleEvictable(entry, now_ms, window_ms)) {
                    self.registry.mutex.unlock(self.io);
                    return;
                }
            }
            self.registry.markEvictingLocked(entry);
            const drained = self.registry.waitForRefcountZeroWithinLocked(entry, unload_drain_ms) catch |err| {
                self.registry.unmarkEvictingLocked(entry);
                self.registry.mutex.unlock(self.io);
                return err;
            };
            if (!drained) {
                const held = entry.refcount.load(.acquire);
                self.registry.unmarkEvictingLocked(entry);
                self.registry.mutex.unlock(self.io);
                log.warn("[registry] unload of {s} refused: {d} request(s) still hold it after {d} ms\n", .{ entry.id, held, unload_drain_ms });
                return error.ModelBusy;
            }
            self.registry.mutex.unlock(self.io);
        }

        var req = UnloadRequest{ .entry = entry };
        self.post(&self.unload_queue, &req) catch |err| {
            // Refused at the queue: the model serves on, so a request waiting on it does not wait on a job that never runs.
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
            return err;
        };
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        const shut = req.shutdown;
        req.done_mu.unlock(self.io);
        if (shut) {
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
            return error.Shutdown;
        }
    }

    /// A saved SSD-cache setting: the loop tries the declined tiers again at its next turn.
    pub fn requestDiskRearm(self: *Scheduler) void {
        self.rearm_forced.store(true, .release);
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.queue_cond.broadcast(self.io);
    }

    /// Runs an SSD prefix-tier job (a clear, or a new byte ceiling) on the inference thread and waits for the answer.
    pub fn prefixAdmin(self: *Scheduler, req_in: prefix_cache_admin.ClearRequest) !prefix_cache_admin.ClearRequest {
        var req = req_in;
        {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            if (self.refusingLocked()) return error.Shutdown;
            try self.prefix_clear_queue.append(self.allocator, &req);
            self.queue_cond.broadcast(self.io);
        }
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        const shut = req.shutdown;
        req.done_mu.unlock(self.io);
        if (shut) return error.Shutdown;
        return req;
    }

    pub const UnloadedIdle = struct { id: []const u8, bytes: u64 };

    /// Unloads the least recently used resident model nobody holds, other than `keep`, on the
    /// inference thread. Null when none was idle or a request took it before the commit.
    pub fn unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
        self.registry.mutex.lockUncancelable(self.io);
        const entry = self.registry.pickLruEvictable(keep) orelse {
            self.registry.mutex.unlock(self.io);
            return null;
        };
        const bytes = entry.bytes_resident;
        self.registry.mutex.unlock(self.io);

        self.unloadModelIfIdle(entry.id, 0) catch return null;

        self.registry.mutex.lockUncancelable(self.io);
        defer self.registry.mutex.unlock(self.io);
        if (entry.state == .ready) return null;
        return .{ .id = entry.id, .bytes = bytes };
    }


    /// Does this slot's next decode tick actually run the regular (non-speculative)
    /// path? The slot's `enable_*` flags carry the REQUEST's wish; `specTickMode` is
    /// the authoritative dispatch answer, and a generator can also have turned spec
    /// off at runtime. Same class as "a guard that shapes INIT options does not bind DISPATCH".
    fn slotTicksRegular(slot: *const Slot) bool {
        if (Planner.enabled() and slot.planner_force_plain) return true;
        const gen = if (slot.legacy_gen) |*g| g else return !(slot.enable_drafter or slot.enable_mtp);
        // A runtime-disabled generator is already ticking regular, so batching it
        // dispatches what it was going to dispatch anyway.
        return gen.spec_disabled_runtime or sched_policy.specTickMode(
            slot.enable_mtp,
            gen.mtp != null or gen.drafter_on,
            slot.enable_drafter,
            gen.dflash != null,
        ) == .regular;
    }

    /// Does this slot owe a module-head release? One single-slot tick lands it.
    fn slotReleasePending(slot: *const Slot) bool {
        const gen = if (slot.legacy_gen) |*g| g else return false;
        return gen.mtpReleasePending();
    }

    /// Active-tick gate. Decides whether a slot is eligible for the batched
    /// decode kernel. Hybrid SSM / MoE / encoder models can't ride
    /// the batched kernel (it doesn't model their state), so any slot
    /// targeting such a model falls through to the single-slot path. Phase
    /// D: the gate reads off the slot's own model config — multi-model
    /// means the scheduler's startup config is no longer authoritative.
    fn batchable(self: *const Scheduler, slot: *const Slot) bool {
        return self.batchVerdict(slot) == .ok;
    }

    /// Why a slot does or does not ride the batched kernel. `.ok` batches; every
    /// other arm decodes serial this tick and is what the `[batched] serial` line
    /// and `decode_serial_total{reason}` name.
    pub fn batchVerdict(self: *const Scheduler, slot: *const Slot) sched_policy.BatchVerdict {
        _ = self;
        return sched_policy.batchVerdictOf(.{
            .ticks_regular = slotTicksRegular(slot),
            .release_pending = slotReleasePending(slot),
            .grammar = slot.sampling.constraint != null,
            .forced_call_pending = if (slot.sampling.call_force) |cf| cf.pending() else false,
            .penalty = sampler.penaltyActive(slot.sampling),
            .model_batches = if (slot.model.handle) |h| sched.modelBatches(arch_handle.trunk(h)) else null,
        });
    }

    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
        return .{
            .allocator = allocator,
            .io = io,
            .registry = testSchedulerRegistry(io),
            .current_model = null,
            .drafter_block_size = 0,
            .kv_quant = null,
            .ctx_size_flag = 0,
            .prefix_cache_capacity = 0,
            .prefix_cache_ram_enabled = false,
            .prefix_cache_mem_bytes = 0,
            .prefix_cache_mem_resolver = null,
            .prefix_cache_disk_resolver = null,
            .memory_budget_tenths = 0,
            .ssd_budget_bytes = 0,
            .expert_cache_fit_resolver = null,
            .ssm_checkpoint_stride = 0,
            .ssm_checkpoint_max = 0,
            .mtp = null,
            .mtp_head_kv_quant = false,
            .mtp_depth = 0,
            .no_drafter = false,
            .drafter_dir = "",
            .primary_model_dir = "",
            .drafter_path = "",
            .resident_live_kv_bytes = std.atomic.Value(u64).init(0),
            .live_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
            .live_session_count = 0,
            .live_unflushed = std.atomic.Value(bool).init(false),
            .req_seq = .init(first_request_id),
            .cached_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
            .cached_session_count = 0,
            .budget_revise_sw = null,
            .digest_mu = .init,
            .max_concurrent = 1,
            .force_batched = false,
            .queue_mu = .init,
            .queue_cond = .init,
            .pending = .empty,
            .decoding = .empty,
            .load_queue = .empty,
            .unload_queue = .empty,
            .prefix_clear_queue = .empty,
            .rearm_forced = std.atomic.Value(bool).init(false),
            .tiers_declined = std.atomic.Value(u32).init(0),
            .rearm_sw = io_util.Stopwatch.init(io),
            .rearm_wait_ns = 0,
            .cleanup_head = null,
            .cleanup_tail = null,
            .pass_cond = .init,
            .pass_waiters = std.atomic.Value(u32).init(0),
            .abandoned = null,
            .orphan_vision = @splat(.{}),
            .orphan_vision_n = 0,
            .prefilling = .empty,
            .live_hold = .{},
            .metrics = null,
            .inflight_prefill_tokens = std.atomic.Value(u64).init(0),
            .inflight_prefill_expected = std.atomic.Value(u64).init(0),
            .in_flight = 0,
            .queue_cap = 1,
            .submit_cond = .init,
            .inference_thread = null,
            .test_on_cooler = null,
            .test_skip_warm = false,
            .budget_revise_gen = std.atomic.Value(u64).init(0),
            .shutdown = std.atomic.Value(bool).init(false),
            .draining = false,
            .started = std.atomic.Value(bool).init(false),
            .started_mu = .init,
            .started_cond = .init,
            .load_failed = std.atomic.Value(bool).init(false),
            .load_error_name = null,
            .prechecked = false,
            .startup_pin = null,
            .services = .{},
            .end_turn_for_test = null,
            .cancel_after_chunks_for_test = null,
        };
    }
};

fn testSchedulerRegistry(io: std.Io) *ModelRegistry {
    const One = struct {
        var registry: ?*ModelRegistry = null;
    };
    if (One.registry == null) One.registry = ModelRegistry.init(std.heap.page_allocator, io, null, 1, 0, null) catch unreachable;
    return One.registry.?;
}

pub fn testSlotModel() *LoadedModel {
    const One = struct {
        var model: LoadedModel = undefined;
        var ready: bool = false;
    };
    if (!One.ready) {
        One.model.id = "";
        One.model.path = "";
        One.model.config = null;
        One.model.handle = null;
        One.model.prefix_cache = null;
        One.ready = true;
    }
    return &One.model;
}

var kv_skew_split_logged: bool = false; // one-shot log guard

const ThreadCtx = struct {
    scheduler: *Scheduler,
    params: model_load.LoadParams,
};

/// Bypasses the model-load memory pre-flight. A module global, not a `LoadParams` field, so it applies uniformly to
/// startup loads and later hot-loads; atomic because the settings page flips it from an HTTP thread.
var skip_mem_preflight = std.atomic.Value(bool).init(false);

pub fn setSkipMemPreflight(on: bool) void {
    skip_mem_preflight.store(on, .release);
}

pub fn skipMemPreflight() bool {
    return skip_mem_preflight.load(.acquire);
}

test "a cold load takes the SSD ask and the checkpoint stride the settings hold now, not the boot snapshot" {
    const server_state = @import("server_state.zig");
    const saved = bills.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);

    const storage: services_mod.StorageHooks = .{
        .disk_ask = &bills.diskAsk,
        .effective_ssm_stride = &bills.effectiveSsmCheckpointStride,
    };

    server_state.setDiskAsk(0, .model_settings);
    const off = coldLoadDisk(storage, 256, 32, false);
    try std.testing.expectEqual(@as(u64, 0), off.bytes);
    try std.testing.expectEqual(@as(u32, 0), off.stride);

    server_state.setDiskAsk(40 << 30, .model_settings);
    const on = coldLoadDisk(storage, 256, 32, false);
    try std.testing.expectEqual(@as(u64, 40 << 30), on.bytes);
    try std.testing.expectEqual(@as(u32, 256), on.stride);
}

test "a loaded model's hot-cache budget is the resolver's clamp, never the raw launch flag" {
    const Stub = struct {
        fn clamp(_: *model_mod.ModelConfig, requested: u64, _: BudgetRevise, idle_out: *u64) u64 {
            idle_out.* = 7;
            return requested / 4;
        }
    };
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    const forty_gb: u64 = 40 << 30;
    var idle: u64 = 0;
    try testing.expectEqual(forty_gb / 4, hotCacheMemForLoad(true, Stub.clamp, &cfg, forty_gb, &idle));
    try testing.expectEqual(@as(u64, 7), idle);
    try testing.expectEqual(@as(u64, 0), hotCacheMemForLoad(false, Stub.clamp, &cfg, forty_gb, &idle));
    try testing.expectEqual(forty_gb, hotCacheMemForLoad(true, null, &cfg, forty_gb, &idle));
}

test "a load bills weights, then the larger of the measured warmup and the context bill" {

    try test_note.needArchs(&.{ "mimo2", "glm5" });
    const gib: u64 = 1 << 30;
    var f = try @import("bills_fixtures_test.zig").LoadBillFixtures.init();
    defer f.deinit();
    // Flash-Next's MTP head load peaks above its resident bytes, so only an MTP-on load pays for it.
    try testing.expectEqual(44 * gib + gib / 8, model_load.loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    try testing.expectEqual(44 * gib + gib * 5 / 4, model_load.loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    try testing.expectEqual(90 * gib + gib / 4, model_load.loadRequirementBytes(&f.mimo, 90 * gib, true, 0));
    const glm_state = f.glm.ssmCheckpointBytes() + f.glm.qsaRingBytes() + (f.glm.kvBytesPerToken() + f.glm.qsaHistoryBytesPerToken()) * 1024;
    try testing.expect(glm_state > 0);
    try testing.expectEqual(90 * gib + glm_state + gib * 3 / 8, model_load.loadRequirementBytes(&f.glm, 90 * gib, false, 0));
    // A requested context's admission bill replaces the warmup once it is the larger: no request has allocated
    // during the warmup, and request admission bills that context again.
    try testing.expectEqual(44 * gib + 6 * gib, model_load.loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
    try testing.expectEqual(44 * gib + gib * 5 / 4, model_load.loadRequirementBytes(&f.qwen, 44 * gib, true, gib));
    try testing.expectEqual(44 * gib + gib * 9 / 4, model_load.loadRequirementBytes(&f.qwen, 44 * gib, true, gib * 9 / 4));
}

test "a streamed Flash-Next load bills no expert fill peak; MiMo and GLM keep theirs" {

    try test_note.needArchs(&.{"qwen4"});
    const fill: u64 = 1_848_000_000;
    const qwen = ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    const mimo = ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), model_load.billedFillPeakBytes(&qwen, fill));
    try testing.expectEqual(fill, model_load.billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, model_load.billedFillPeakBytes(&glm, fill));
}

/// Republish the hot cache's residency for the connection thread's admission guard.
/// Called from the inference thread after a commit, eviction, invalidation or model switch.
const BUDGET_REVISE_WINDOW_NS: u64 = 10 * std.time.ns_per_s;

/// How a budget resolve differs from the load-time one: the cache's own resident bytes
/// are excluded from the machine read, and the resolver keeps quiet (`setBudget` logs).
pub const BudgetRevise = struct { exclude_bytes: u64 = 0, quiet: bool = false };

fn takeOwned(comptime T: type, held: *?T) ?T {
    defer held.* = null;
    return held.*;
}

pub fn hotCacheMemForLoad(
    ram_prefix_cache: bool,
    resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64,
    config: *model_mod.ModelConfig,
    requested: u64,
    ssd_idle_out: *u64,
) u64 {
    if (!ram_prefix_cache) return 0;
    const resolve = resolver orelse return requested;
    return resolve(config, requested, .{}, ssd_idle_out);
}

/// Re-clamp every resident model's hot-cache budget after residency changed (#364): the
/// load-time clamp read the machine with the other models on it and was never revisited, so
/// a model loaded beside a large one kept a ~0 budget for life. Each cache's own resident
/// entries are excluded from the read so a full cache cannot ratchet itself down.
fn reviseHotCacheBudgets(sch: *Scheduler) void {
    defer _ = sch.budget_revise_gen.fetchAdd(1, .release);
    const resolve = sch.prefix_cache_mem_resolver orelse return;
    sch.registry.mutex.lockUncancelable(sch.io);
    // The resolver publishes the process-global budget the admission guard reads, so the
    // current model goes last.
    for ([_]bool{ false, true }) |current_pass| {
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if ((entry == sch.current_model) != current_pass) continue;
            if (entry.state != .ready) continue;
            const hc = if (entry.prefix_cache) |*h| h else continue;
            if (!hc.ram_enabled) continue;
            const config = entry.config orelse continue;
            var idle: u64 = 0;
            hc.setBudget(resolve(config, sch.prefix_cache_mem_bytes, .{ .exclude_bytes = hc.residentBytes(), .quiet = true }, &idle));
            hc.ssd_idle_mem = idle;
            @import("static_bill.zig").syncParked(entry);
        }
    }
    sch.registry.mutex.unlock(sch.io);
    publishHotCacheResidency(sch);
}

pub fn publishHotCacheResidency(sch: *Scheduler) void {
    cache_stats.process.setHotBytes(publishModelGauges(sch));
    publishDiskStats(sch);
    if (sch.metrics != null) publishCachedSessions(sch);
}

/// Every model's `hot_gauge` from its own cache, none for a model that is not ready; returns what the ready models'
/// caches hold together. Caller must not hold `registry.mutex`.
fn publishModelGauges(sch: *Scheduler) u64 {
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var sum: u64 = 0;
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        const hc: ?*prefix_cache_mod.HotPrefixCache = if (entry.state != .ready) null else if (entry.prefix_cache) |*h| h else null;
        entry.hot_gauge.publish(entry.allocator, sch.io, hc);
        if (hc) |h| sum += h.residentBytes();
    }
    return sum;
}

/// Caller must not hold `registry.mutex`.
fn publishCachedSessions(sch: *Scheduler) void {
    var rows: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        outer: while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            const hc = if (entry.prefix_cache) |*h| h else continue;
            for (hc.entries.items) |*e| {
                if (n == rows.len) break :outer;
                const len: u32 = @intCast(@min(e.tokens.len, std.math.maxInt(u32)));
                rows[n] = .init(entry.id, .cached, len, len, 0, e.kv_bytes);
                rows[n].entry_id = e.id;
                n += 1;
            }
        }
    }
    sch.digest_mu.lockUncancelable(sch.io);
    defer sch.digest_mu.unlock(sch.io);
    @memcpy(sch.cached_sessions[0..n], rows[0..n]);
    sch.cached_session_count = n;
}


/// What one inference pass takes under `queue_mu` for teardown and model jobs.
const TeardownTake = struct {
    cleanup_n: usize,
    abandoned: ?*Slot,
    load: ?*LoadRequest,
    unload: ?*UnloadRequest,
};

/// Caller holds `queue_mu`.
pub fn takeTeardownLocked(sch: *Scheduler, batch: []*Slot) TeardownTake {
    var n: usize = 0;
    while (n < batch.len) {
        batch[n] = sch.popCleanupLocked() orelse break;
        n += 1;
    }
    const abandoned = sch.abandoned;
    sch.abandoned = null;
    // A queued slot's generator points into its model's transformer, and its connection released
    // the model before the job was queued: the job waits until the whole queue is destroyed.
    const settled = sch.cleanupSettledLocked();
    return .{
        .cleanup_n = n,
        .abandoned = abandoned,
        .load = if (settled and sch.load_queue.items.len > 0) sch.load_queue.orderedRemove(0) else null,
        .unload = if (settled and sch.unload_queue.items.len > 0) sch.unload_queue.orderedRemove(0) else null,
    };
}

pub fn destroyAbandoned(head: ?*Slot) void {
    var next = head;
    while (next) |slot| {
        next = slot.abandoned_next;
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        slot.deinit();
    }
}

/// Caller holds `queue_mu`; wakes a submit waiting for room in `orphan_vision`.
pub fn takeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
    const n = sch.orphan_vision_n;
    if (n == 0) return 0;
    @memcpy(out[0..n], sch.orphan_vision[0..n]);
    sch.orphan_vision_n = 0;
    sch.submit_cond.broadcast(sch.io);
    return n;
}

/// Caller holds `queue_mu`. Shared with the wait condition below.
fn hasWorkPendingLocked(sch: *const Scheduler) bool {
    // A refused pending slot waits for its connection to complete it, which wakes the loop.
    return (sch.pending.items.len > 0 and !sch.refusingLocked()) or
        sch.decoding.items.len > 0 or
        sch.prefilling.items.len > 0 or
        sch.cleanup_head != null or
        sch.abandoned != null or
        sch.orphan_vision_n > 0 or
        sch.load_queue.items.len > 0 or
        sch.unload_queue.items.len > 0 or
        sch.prefix_clear_queue.items.len > 0 or
        sch.rearm_forced.load(.acquire);
}

fn rearmCheckDue(sch: *const Scheduler) bool {
    const declined = sch.tiers_declined.load(.acquire);
    return sched_policy.rearmDue(sch.rearm_forced.load(.acquire), declined, if (declined > 0) sch.rearm_sw.read() else 0, sch.rearm_wait_ns);
}

/// The settings a cold load runs on, for a tier the load declined to attach later.
fn cacheAttach(sch: *const Scheduler) model_load.CacheAttach {
    return .{
        .capacity = sch.prefix_cache_capacity,
        .ram_enabled = sch.prefix_cache_ram_enabled,
        .mem_bytes = sch.prefix_cache_mem_bytes,
        .mem_resolver = sch.prefix_cache_mem_resolver,
        .disk_resolver = sch.prefix_cache_disk_resolver,
        .ssm_checkpoint_stride = coldLoadDisk(sch.services.storage, sch.ssm_checkpoint_stride, sch.prefix_cache_capacity, sch.prefix_cache_ram_enabled).stride,
        .ssm_checkpoint_max = sch.ssm_checkpoint_max,
    };
}

/// Between requests: re-arms the SSD tiers loads declined, once the volume has room again or an SSD-cache setting
/// was saved. A model a request holds waits for the next look. The check never blocks a request: the loop is its
/// only caller, and it runs when no tick is pending.
fn rearmDeclinedTiers(sch: *Scheduler) void {
    if (!rearmCheckDue(sch)) return;
    const forced = sch.rearm_forced.swap(false, .acq_rel);
    var found: [16]*LoadedModel = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            const config = entry.config orelse continue;
            if (entry.state != .ready or !config.prefix_cache_disk_declined or n == found.len) continue;
            found[n] = entry;
            n += 1;
        }
    }
    var busy = false;
    var armed = false;
    for (found[0..n]) |entry| {
        if (entry.refcount.load(.acquire) > 0) {
            busy = true;
            continue;
        }
        if (!model_load.rearmDiskTier(sch.allocator, sch.io, entry, cacheAttach(sch), if (forced) "SSD-cache setting changed" else "free space returned")) continue;
        armed = true;
    }
    sch.rearm_wait_ns = sched_policy.rearmWaitNs(busy);
    sch.rearm_sw.reset();
    if (!armed) return;
    reviseHotCacheBudgets(sch);
    publishHotCacheResidency(sch);
}

/// `--gpu-warm-secs` (0 = off): how long after its last prefill or decode the idle inference
/// thread keeps the GPU awake. Left idle, the driver drops the resident set's state, and the next
/// submission then waits before any work runs (docs/server-lifecycle.md#threads).
pub var gpu_warm_secs: u32 = 60;
pub var gpu_warm_tick_ns: u64 = sched_policy.GPU_WARM_TICK_NS;

pub fn effectiveGpuWarmParkNs(idle_ns: ?u64, window_ns: u64) ?u64 {
    const park = gpuWarmParkNs(idle_ns, window_ns) orelse return null;
    return @min(park, gpu_warm_tick_ns);
}
const gpuWarmTickDue = sched_policy.gpuWarmTickDue;
const gpuWarmParkNs = sched_policy.gpuWarmParkNs;
const gpuWarmBeforePark = sched_policy.gpuWarmBeforePark;

/// Inference thread only. Beside a load that holds the engine's scope, a model on MLX has its queue touched in a turn
/// of MLX's; with none loaded MLX is asked nothing.
fn gpuWarmTick(sch: *Scheduler) void {
    var on_mlx = false;
    if (mlx.engine.holding()) {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        on_mlx = sch.registry.anyOnMlxLocked();
    }
    const turn = mlx.engine.turnTo(!on_mlx);
    defer turn.end();
    mlx.gpuTouch();
}

const TO_PREFILL_MAX = 16;

/// A waiting request's prompt as the conversation it continues spelled it (`HotPrefixCache.respelledPrompt`): a
/// model writes tokens its tokenizer would merge, and the template renders its reply back as text. Run before
/// admission reads the prompt, so the caps, the lookup, the live states and the commit read one token vector.
/// Left as sent: a prompt the client sent as token ids, one with media (its rows are named by position), and one
/// that bypasses the cache. Read again only when the cache's records moved (`stamp`): the one it needs may be a
/// commit that had not landed.
pub fn respellPrompt(slot: *Slot) void {
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    respellAgainst(slot, hc, hc.recordsStamp());
}

fn respellAgainst(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, stamp: u64) void {
    if (slot.respell_stamp == stamp | 1) return;
    slot.respell_stamp = stamp | 1;
    if (slot.keep_ids or slot.skip_prefix_cache) return;
    if (slot.media_start != null or slot.vision_key != 0 or slot.media_chain.len > 0 or slot.vision_embeddings != null or slot.deferred_media != null or slot.mrope_pos != null) return;
    const tok = slot.model.tokenizer orelse return;
    const next = (hc.respelledPrompt(slot.allocator, slot.full_prompt, slot.has_tools, slot.cache.config, tok.speller()) catch return) orelse return;
    // A longer spelling takes its tokens from `max_tokens` where the request already filled the context, so the
    // request never asks for more than it was admitted with.
    if (next.len > slot.full_prompt.len) {
        const cfg = slot.model.config;
        var limit: u64 = if (cfg) |c| bills.getEffectiveContextLength(c) else std.math.maxInt(u64);
        if (cfg) |c| if (c.max_kv_tokens > 0) {
            limit = @min(limit, c.max_kv_tokens);
        };
        const over = (@as(u64, next.len) +| slot.max_tokens) -| @max(limit, @as(u64, slot.full_prompt.len) +| slot.max_tokens);
        if (over >= slot.max_tokens) {
            slot.allocator.free(next);
            return;
        }
        slot.max_tokens -= @intCast(over);
    }
    log.debug("[prefix] prompt respelled as its conversation's record: {d} -> {d} tokens req={d}\n", .{ slot.full_prompt.len, next.len, slot.request_id });
    slot.allocator.free(slot.full_prompt);
    slot.full_prompt = next;
    slot.prefill_progress.total.store(next.len, .release);
}

/// `respellPrompt` for the requests admission reads this pass, the records' stamp read once a cache.
fn respellPending(sch: *Scheduler) void {
    var cache: ?*prefix_cache_mod.HotPrefixCache = null;
    var stamp: u64 = 0;
    for (sch.pending.items[0..@min(sch.pending.items.len, slot_admission.CAND_MAX)]) |slot| {
        const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else continue;
        if (cache != hc) {
            cache = hc;
            stamp = hc.recordsStamp();
        }
        respellAgainst(slot, hc, stamp);
    }
}

/// Takes this pass's admits out of `pending` into `prefilling` and returns how many (queue_mu held).
fn admitPendingLocked(sch: *Scheduler) usize {
    // Nothing waits: no candidate list to build and no decoding slot to scan.
    if (sch.pending.items.len == 0 or sch.refusingLocked()) return 0;
    // An admitted request takes its ledger lines and reserves its rows in its first unit, which the loop runs next:
    // until then the caps and the memory below would not see it.
    for (sch.prefilling.items) |s| if (s.prefill == null) return 0;
    respellPending(sch);
    var planned: [TO_PREFILL_MAX]*Slot = undefined;
    var refused: [64]*Slot = undefined;
    const tick = slot_admission.admitWithinCaps(sch, &planned, &refused);
    var n_prefill: usize = 0;
    for (refused[0..tick.refused]) |s| removePendingLocked(sch, s);
    for (planned[0..tick.admits]) |slot| {
        removePendingLocked(sch, slot);
        _ = admitForPrefillLocked(sch, slot);
        n_prefill += 1;
    }
    var queue_line: [192]u8 = undefined;
    for (sch.pending.items) |held| {
        if (slot_admission.queueLogLine(sch, &queue_line, held)) |line| log.info("{s} req={d}\n", .{ line, held.request_id });
    }
    return n_prefill;
}

/// The loop's admission step: how many requests left `pending` for `prefilling`.
pub fn admitPending(sch: *Scheduler) usize {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return admitPendingLocked(sch);
}

/// Removes `slot` from `pending` if it is there (queue_mu held).
fn removePendingLocked(sch: *Scheduler, slot: *Slot) void {
    for (sch.pending.items, 0..) |p, i| if (p == slot) {
        _ = sch.pending.orderedRemove(i);
        return;
    };
}

fn inferenceLoop(ctx: ThreadCtx) void {
    const sch = ctx.scheduler;
    const params = ctx.params;
    // Covers shutdown and startup-load failure.
    defer sleep_inhibit.release();
    defer mlx.engine.close();

    // ── Phase A1 → Plan 05: load runs on this thread (mlx GPU stream
    //    binding). On failure, mark the entry `.error_state` in the
    //    registry AND set load_failed so `Scheduler.init` (a refusal) or `awaitStartupLoad` sees
    //    the same shape it always has.
    //
    // Headless boot (`no_initial_load`): start with NO primary model. The
    // server runs idle until a chat or media model is loaded on demand via
    // `/v1/load-model` (or a request targeting a discovered id). Used by the
    // app's "start headless, load gen on demand" flow.
    if (params.no_initial_load) {
        log.info("Headless: no primary model loaded; models load on demand.\n", .{});
        model_load.signalStarted(sch);
    } else {
        // Startup load runs before the wait loop can acquire.
        sleep_inhibit.setActive(true);
        if (model_load.doLoadOnInferenceThread(sch, params)) |_| {
            log.info("Model ready (loaded on inference thread).\n", .{});
            model_load.signalStarted(sch);
        } else |err| {
            model_load.recordLoadError(sch, @errorName(err));
            sch.registry.mutex.lockUncancelable(sch.io);
            sch.registry.markErrorLocked(params.entry, @errorName(err));
            sch.registry.mutex.unlock(sch.io);
            model_load.signalStarted(sch);
            return;
        }
    }

    // The GPU warm window (`--gpu-warm-secs`): open since the last pass that ran a prefill or a
    // decode tick (`worked`).
    var warm_since: ?io_util.Stopwatch = null;
    var warm_ticks: u32 = 0;
    // A model that just loaded opens the warm window, as a finished request does: idle, the pack's wired pages go.
    var worked = !params.no_initial_load;
    var loop: LoopState = .{};
    defer loop.active.deinit(sch.allocator);
    while (!sch.shutdown.load(.acquire)) {
        // 0a. Drain slots queued for cleanup. Conn threads hand finished
        //     slots here in `complete()` — we own the mlx stream binding,
        //     so freeing per-slot KVCache + vision_embeddings + ssm_entries
        //     is safe here even though those slots' arrays might trigger
        //     real GPU memory release on refcount-zero.
        var cleanup_batch: [16]*Slot = undefined;
        var cleanup_n: usize = 0;
        var abandoned: ?*Slot = null;
        var orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array = undefined;
        var orphan_vision_n: usize = 0;
        // Phase D: cold-load drain. Process ONE load per tick — loading a
        // model is heavy (~seconds; weight read + JIT compile + warmup)
        // and we want the rest of the inference loop to stay responsive.
        // Other pending loads wait in queue and get picked up next tick.
        var load_req: ?*LoadRequest = null;
        // Unload work item (one per tick, like load — heavy, and we re-check
        // the loop between them).
        var unload_req: ?*UnloadRequest = null;
        var clear_req: ?*prefix_cache_admin.ClearRequest = null;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const teardown = takeTeardownLocked(sch, &cleanup_batch);
            cleanup_n = teardown.cleanup_n;
            abandoned = teardown.abandoned;
            orphan_vision_n = takeOrphanedVisionLocked(sch, &orphan_vision);
            load_req = teardown.load;
            unload_req = teardown.unload;
            // After the teardown settles, like a load: a finished slot's flush has run by then.
            if (sch.cleanupSettledLocked() and sch.prefix_clear_queue.items.len > 0) clear_req = sch.prefix_clear_queue.orderedRemove(0);
        }
        drainSlots(sch, cleanup_batch[0..cleanup_n]);
        destroyAbandoned(abandoned);
        if (orphan_vision_n > 0) {
            // An orphaned encode has no model left to turn to: an array of MLX's is freed in a turn of MLX's, and one
            // of the engine's is freed by the engine on either side.
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            for (orphan_vision[0..orphan_vision_n]) |ve| vision_queue.freeVisionArray(ve);
        }
        if (load_req) |req| worked = model_load.runLoadRequest(sch, req) or worked;
        if (unload_req) |req| model_load.runUnloadRequest(sch, req);
        if (clear_req) |req| {
            prefix_cache_admin.runClear(sch.io, req);
            publishDiskStats(sch);
        }
        rearmDeclinedTiers(sch);
        if (load_req != null or unload_req != null) reviseHotCacheBudgets(sch);
        if (cleanup_n > 0 or abandoned != null or orphan_vision_n > 0 or load_req != null or unload_req != null or clear_req != null) ranOther(sch);
        switch (gpuWarmBeforePark(worked, unload_req != null)) {
            .keep => {},
            .restart => warm_since = io_util.Stopwatch.init(sch.io),
            .close => warm_since = null,
        }
        if (worked or unload_req != null) warm_ticks = 0;
        worked = false;
        if (unload_req != null) sch.budget_revise_sw = io_util.Stopwatch.init(sch.io);

        // 1. Wait for work, then admit: the admitted slots join `prefilling`.
        var n_prefill: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const warm_ns: u64 = @as(u64, gpu_warm_secs) * std.time.ns_per_s;
            while (!hasWorkPendingLocked(sch) and !rearmCheckDue(sch) and !sch.shutdown.load(.acquire)) {
                // No later tick runs while parked, so release here.
                sleep_inhibit.setActive(false);
                sch.parked = true;
                defer sch.parked = false;
                if (effectiveGpuWarmParkNs(if (warm_since) |sw| sw.read() else null, warm_ns)) |park_ns| {
                    const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                        .raw = .fromNanoseconds(@intCast(park_ns)),
                        .clock = .awake,
                    } })) |_| false else |err| err == error.Timeout;
                    if (timed_out and gpuWarmTickDue(hasWorkPendingLocked(sch), if (warm_since) |sw| sw.read() else null, warm_ns)) {
                        if (warm_ticks == 0) log.debug("[gpu-warm] keeping the GPU awake for {d} s\n", .{gpu_warm_secs});
                        warm_ticks += 1;
                        sch.parked = false;
                        sch.queue_mu.unlock(sch.io);
                        gpuWarmTick(sch);
                        sch.queue_mu.lockUncancelable(sch.io);
                    }
                } else {
                    if (warm_ticks > 0) log.debug("[gpu-warm] idle window over after {d} ticks\n", .{warm_ticks});
                    warm_since = null;
                    warm_ticks = 0;
                    if (sch.live_unflushed.load(.acquire)) {
                        const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                            .raw = .fromNanoseconds(live_flush_idle_secs * std.time.ns_per_s),
                            .clock = .awake,
                        } })) |_| false else |err| err == error.Timeout;
                        if (timed_out and !hasWorkPendingLocked(sch)) {
                            sch.parked = false;
                            sch.queue_mu.unlock(sch.io);
                            flushLiveStates(sch, "idle");
                            sch.queue_mu.lockUncancelable(sch.io);
                        }
                    } else if (sch.tiers_declined.load(.acquire) > 0) {
                        const left = sch.rearm_wait_ns -| sch.rearm_sw.read();
                        _ = sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                            .raw = .fromNanoseconds(@intCast(left + std.time.ns_per_ms)),
                            .clock = .awake,
                        } }) catch {};
                    } else {
                        sch.queue_cond.waitUncancelable(sch.io, &sch.queue_mu);
                    }
                }
            }
            if (sch.shutdown.load(.acquire)) break;
            // POST /metrics/enable publishes the sink from another thread; only this thread ever stores `sch.metrics`.
            sch.metrics = metrics_mod.adoptPublished(sch.metrics, metrics_mod.current());
            // Hold until the loop parks again.
            sleep_inhibit.setActive(true);
            sch.services.activity.noteActivity();

            // If only vision/embed/cleanup/load work is pending, loop back to drain it.
            if (sch.pending.items.len == 0 and sch.decoding.items.len == 0 and sch.prefilling.items.len == 0) continue;

        }
        n_prefill = admitPending(sch);

        if (sch.budget_revise_sw) |sw| {
            if (sw.read() > BUDGET_REVISE_WINDOW_NS) sch.budget_revise_sw = null;
            if (n_prefill > 0) reviseHotCacheBudgets(sch);
        }

        // 2. One unit of work, then back to the cleanup and the admission above: a tick of the streams decoding, or
        //    one unit of one request's prefill. The inference thread is the sole mlx caller, and nothing re-enters
        //    this loop.
        worked = loopUnit(sch, &loop);
    }
    endPrefilling(sch);
    flushLiveStates(sch, "shutdown");
    flushImatrixCaptures(sch);
}

/// The loop stops with requests still prefilling (a shutdown cancelled them): each one's pass ends here, so its
/// connection can complete it.
pub fn endPrefilling(sch: *Scheduler) void {
    while (true) {
        sch.queue_mu.lockUncancelable(sch.io);
        const next: ?*Slot = if (sch.prefilling.items.len > 0) sch.prefilling.items[0] else null;
        sch.queue_mu.unlock(sch.io);
        const slot = next orelse return;
        closePrefill(slot);
        {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        endPrefillPass(sch, slot);
    }
}

/// The loop's state across its passes.
pub const LoopState = struct {
    active: std.ArrayList(*Slot) = .empty,
    /// What the streams decoding are owed since the last prefill unit.
    share: sched_policy.DecodeShare = .{},
    /// Wall-time deficit tracker across active decoding models (single-model bypasses).
    model_share: sched_policy.ModelDecodeShare = .{},
    /// Last model identity ticked by `decodeTick`; switching models advances `work_epoch` so cross-model
    /// ticks never pollute `EpochClock` / MTP timing samples.
    last_decode_model: ?usize = null,
    /// The slot that unit was, while its prefill still runs.
    paid_for: ?*Slot = null,
};

/// One unit of work: a tick of the streams decoding, or one unit of one request's prefill. False when there was none.
pub fn loopUnit(sch: *Scheduler, loop: *LoopState) bool {
    const waiting = blk: {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var left = false;
        for (sch.prefilling.items) |s| left = left or s.cancelled.load(.acquire);
        break :blk .{ .any = sch.prefilling.items.len > 0, .left = left };
    };
    if (!waiting.any) {
        loop.paid_for = null;
        return decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, null);
    }
    // The streams decoding are paid first, unless a client left its prefill: its connection waits on the next unit.
    if (!waiting.left and loop.share.owed(prefillDecodeShare()) and decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, loop.paid_for)) return true;
    const slot = pickPrefillSlot(sch) orelse {
        loop.paid_for = null;
        return false;
    };
    // A slot cancelled before its first unit: finishSlot (not raw markFinished) so the metrics sink counts the
    // cancellation; safe pre-prefill, since the commit no-ops with legacy_gen == null.
    if (slot.prefill == null and slot.cancelled.load(.acquire)) {
        if (loop.paid_for == slot) loop.paid_for = null;
        {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        endPrefillPass(sch, slot);
        ranOther(sch);
        return true;
    }
    var sw = io_util.Stopwatch.init(sch.io);
    var hosted_ns: u64 = 0;
    const outcome = prefillUnitSettledWith(sch, slot, &loop.model_share, &hosted_ns);
    ranOther(sch);
    // Preserve remaining owed decode ticks and GPU-tail attribution when a different prefill exited on cancellation.
    if (outcome != .cancelled) {
        // With the interleave off the streams tick once when a prefill has ended, never inside one.
        if (prefillInterleaveEnabled()) loop.share.prefillRan(sw.read() -| hosted_ns) else if (outcome == .done) loop.share.prefillRan(0);
    }
    switch (outcome) {
        .more => loop.paid_for = slot,
        .done => {
            loop.paid_for = null;
            endPrefillPass(sch, slot);
        },
        .cancelled => {
            if (loop.paid_for == slot) loop.paid_for = null;
            endPrefillPass(sch, slot);
        },
    }
    // A stream that ended outside a tick (cancelled, or finished by its connection) leaves `decoding` now.
    cullDecoding(sch);
    return true;
}

/// The request whose prefill runs the next unit. One its client left runs first, so its connection is not kept
/// waiting; then one whose restore from SSD is pending, so no other request's lookup runs inside it; then one not
/// started yet, the earliest arrival (admission waits until every admitted request has taken
/// its ledger lines and its rows); then `sched_policy.pickPrefill`, every other one waiting passed over once. With
/// the interleave off a prefill that started runs to its end before another starts.
fn pickPrefillSlot(sch: *Scheduler) ?*Slot {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const all = sch.prefilling.items;
    if (all.len == 0) return null;
    var cancelled: ?usize = null;
    var restoring: ?usize = null;
    var unstarted: ?usize = null;
    var started: ?usize = null;
    for (all, 0..) |slot, i| {
        if (cancelled == null and slot.cancelled.load(.acquire)) cancelled = i;
        if (slot.prefill) |sp| if (sp.lookup != null) {
            restoring = i;
        };
        if (slot.prefill == null) {
            if (unstarted == null or slot.request_id < all[unstarted.?].request_id) unstarted = i;
        } else if (started == null) started = i;
    }
    const whole = !prefillInterleaveEnabled();
    const at = cancelled orelse restoring orelse (if (whole) started else null) orelse unstarted orelse blk: {
        const waiting = all[0..@min(all.len, sched_policy.MAX_BATCH_GROUP * 2)];
        var cands: [sched_policy.MAX_BATCH_GROUP * 2]sched_policy.PrefillCand = undefined;
        for (waiting, 0..) |slot, i| {
            cands[i] = .{ .remaining = prefillUnitsLeft(slot), .passed = slot.prefill_passed, .arrival = slot.request_id };
        }
        break :blk sched_policy.pickPrefill(cands[0..waiting.len]) orelse return null;
    };
    for (all, 0..) |slot, i| slot.prefill_passed = if (i == at) 0 else slot.prefill_passed +| 1;
    return all[at];
}

const PrefillOutcome = enum { more, done, cancelled };

/// One unit of `slot`'s prefill and what its end means for the slot.
fn prefillUnitSettled(sch: *Scheduler, slot: *Slot) PrefillOutcome {
    return prefillUnitSettledWith(sch, slot, null, null);
}

fn prefillUnitSettledWith(
    sch: *Scheduler,
    slot: *Slot,
    model_share: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) PrefillOutcome {
    const step = prefillUnitWithHosted(sch, slot, model_share, hosted_ns_out) catch |err| {
        if (err == error.Cancelled) {
            log.info("[scheduler] prefill aborted: client disconnected req={d}\n", .{slot.request_id});
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
            return .cancelled;
        }
        const sp = slot.prefill orelse {
            failPrefill(slot, err);
            return .done;
        };
        if (err == error.QsaHistoryGap and !sp.qsa_gap_retried) {
            retryQsaHistoryGap(slot, sp);
            return .more;
        }
        failPrefill(slot, err);
        return .done;
    };
    if (step == .more) return .more;
    if (postPrefillTerminal(sch, slot)) return .done;
    // The units' own time: what ran between them is billed to the streams it ran for.
    slot.prefill_ns = prefillComputeNs(slot.prefill.?.ns, slot.restore_ns);
    if (slot.prefill.?.hosted_ns > 0) log.debug("[interleave] prefill {d} ms, hosted decode {d} ms\n", .{
        slot.prefill_ns / std.time.ns_per_ms, slot.prefill.?.hosted_ns / std.time.ns_per_ms,
    });
    // Exact time-to-first-token: elapsed from request arrival
    // (Slot.init, pre-queue-wait) to prefill completion. Captured
    // here rather than derived by subtraction in finishSlot, so a
    // slot that finishes mid-tick can't skew it (metrics TTFT fix).
    slot.first_token_ns = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    sch.queue_mu.lockUncancelable(sch.io);
    sch.decoding.append(sch.allocator, slot) catch |err| {
        sch.queue_mu.unlock(sch.io);
        slot.markError(mlx.settledErrorName(err));
        releaseNativeState(slot);
        return .done;
    };
    sch.queue_mu.unlock(sch.io);
    return .done;
}

/// One tick for the streams decoding, each charged its full wall time (a batched tick's too: a stream advances at the
/// tick's cadence whoever shares it), then the cull: a stream that finished frees its slot, its KV and its end point at
/// once, whatever else the loop is in the middle of. When two or more models have active decoding slots, `model_share`
/// selects one model per tick so every model gets equal wall-time share and per-slot decode timings are never polluted
/// across models. `paid_for` is the prefill whose unit ran last. False when no stream is active.
fn decodeTick(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
) bool {
    var fill_ctx: FillWaitCtx = .{
        .sch = sch,
        .model_share = model_share,
    };
    return decodeTickWithHosted(sch, active, share, model_share, last_decode_model, paid_for, &fill_ctx, {}, struct {
        fn run(_: void, s: *Scheduler, slots: []*Slot) u64 {
            var decode_sw = io_util.Stopwatch.init(s.io);
            runDecodeTick(s, slots) catch |err| failTick(slots, err, "[scheduler]");
            return decode_sw.read();
        }
    }.run);
}

fn decodeTickWith(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) bool {
    return decodeTickWithHosted(sch, active, share, model_share, last_decode_model, paid_for, null, runner_ctx, run_fn);
}

fn decodeTickWithHosted(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
    fill_ctx_opt: ?*FillWaitCtx,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) bool {
    active.clearRetainingCapacity();
    var chosen_model: ?usize = null;
    var tick_model: ?usize = null;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var model_ids: [sched_policy.MAX_DECODE_MODELS]usize = undefined;
        var model_count: usize = 0;
        var overflowed_models = false;
        for (sch.decoding.items) |s| {
            if (!s.joinsTick()) continue;
            const id = @intFromPtr(s.model);
            const seen = for (model_ids[0..model_count]) |m| {
                if (m == id) break true;
            } else false;
            if (!seen) {
                if (model_count < model_ids.len) {
                    model_ids[model_count] = id;
                    model_count += 1;
                } else {
                    overflowed_models = true;
                }
            }
        }
        if (overflowed_models) {
            // More than MAX_DECODE_MODELS distinct active models: fall back cleanly to an unpartitioned tick
            // so 17th+ models never starve.
            model_share.reset();
            chosen_model = null;
            tick_model = null;
        } else {
            chosen_model = model_share.pick(model_ids[0..model_count]);
            tick_model = chosen_model orelse if (model_count == 1) model_ids[0] else null;
        }
        for (sch.decoding.items) |s| {
            if (!s.joinsTick()) continue;
            if (chosen_model) |m| if (@intFromPtr(s.model) != m) continue;
            active.append(sch.allocator, s) catch break;
            _ = s.in_pass.fetchAdd(1, .acq_rel);
        }
    }
    defer sch.leavePassBatch(active.items);
    if (active.items.len > 0) {
        if (tick_model) |tm| {
            if (last_decode_model.* != null and last_decode_model.*.? != tm) ranOther(sch);
            last_decode_model.* = tm;
        } else {
            if (last_decode_model.* != null) ranOther(sch);
            last_decode_model.* = null;
        }
        const tick_ns = blk: {
            if (fill_ctx_opt) |fc| {
                fc.hosted_ns = 0;
                fc.hosted_overshoot_ns = 0;
                fc.hosted_ticks = 0;
                fc.host_slots = active.items;
            }
            defer if (fill_ctx_opt) |fc| {
                fc.host_slots = &.{};
            };
            const fill_guard = if (fill_ctx_opt) |fc|
                if (tick_model != null) armFillWaitFor(fc, active.items[0].model) else null
            else
                null;
            defer if (fill_guard) |g| g.end();
            break :blk run_fn(runner_ctx, sch, active.items);
        };
        const hosted_ns: u64 = if (fill_ctx_opt) |fc| fc.hosted_ns else 0;
        const hosted_overshoot_ns: u64 = if (fill_ctx_opt) |fc| fc.hosted_overshoot_ns else 0;
        // Only subtract wall-clock overshoot past the SSD fill wait: overlapped hosted work ran concurrently with
        // this model's own SSD read and did not shorten its real wall-clock decode tick.
        const own_tick_ns = tick_ns -| hosted_overshoot_ns;
        // The first tick after a prefill unit may have waited out GPU work the unit left: that part is the unit's,
        // while its prefill still runs to take it. Keyed by `tick_model` so fast/slow models keep independent baselines,
        // and excluding only any `hosted_overshoot_ns` that extended this tick past its SSD fill waits.
        const share_key: usize = tick_model orelse 0;
        const paying: ?*SlotPrefill = if (paid_for) |p| p.prefill else null;
        const unit_ns = if (paying != null) share.decodeRanFor(share_key, own_tick_ns) else blk: {
            _ = share.decodeRanFor(share_key, own_tick_ns);
            break :blk 0;
        };
        const own_ns = own_tick_ns - unit_ns;
        if (chosen_model) |m| model_share.record(m, own_ns);
        for (active.items) |s| s.addDecodeNs(own_ns);
        if (paying) |sp| {
            sp.ns +|= unit_ns;
            sp.hosted_ns +|= own_ns +| hosted_ns;
            if (!sp.interleaved) log.debug("[interleave] engaged: decode ticks between prefill chunks\n", .{});
            sp.interleaved = true;
        }
    } else sch.resetJoinedGauge();
    cullDecoding(sch);
    // A request that ended outside the tick (during prefill, or cancelled) moved the total too.
    publishLiveTokens(sch.metrics, active.items);
    return active.items.len > 0;
}

/// A request whose prefill failed fails alone, by its settled error's name.
pub fn failPrefill(slot: *Slot, err: anyerror) void {
    const name = mlx.settledErrorName(err);
    log.err("[scheduler] prefill failed for slot: {s} req={d}\n", .{ name, slot.request_id });
    slot.markError(name);
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    releaseNativeState(slot);
}

/// Drops a restored prefix entry that tripped `QsaHistoryGap` and resets the slot for a cold prefill retry.
fn retryQsaHistoryGap(slot: *Slot, sp: *SlotPrefill) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.model.prefix_cache) |*hc| {
        hc.releaseCheckout(@intFromPtr(slot), "QSA history gap");
        // The entry this request restored from, whatever another's lookup has named since.
        hc.setLastRestored(sp.restored);
        _ = prefix_cache_mod.HotPrefixCache.dropQsaGapEntry(hc);
    }
    sp.restored = .{};
    @import("static_bill.zig").syncParked(slot.model);
    if (slot.ssm_entries) |ents| prefix_cache_mod.HotPrefixCache.resetSsmEntries(ents);
    if (slot.legacy_gen) |*g| {
        g.deinit(slot.allocator);
        slot.legacy_gen = null;
    }
    if (slot.model.handle) |h| {
        const xf = arch_handle.trunk(h);
        slot.cache.truncate(0, xf.s) catch |e| log.warn("[hot-cache] dropping the restored rows failed: {s}\n", .{mlx.settledErrorName(e)});
        arch_state.resetTables(xf);
        sched.resetForRetry(slot, xf);
    }
    slot.moe_seq_offset = 0;
    discardRestore(slot);
    slot.prefill_computed = 0;
    slot.skip_prefix_cache = true;
    log.warn("[hot-cache] restored entry failed the QSA history check — dropped, cold prefill\n", .{});
    sp.qsa_gap_retried = true;
}

/// A decode tick that failed fails the slots it ran, by its settled error's name.
/// One unit of a tick (a row, a joined group, a planner's round): its requests fail by its error, settled, and the
/// tick goes on to the next unit. A unit is the work one error can reach.
pub fn tickUnit(slots: []const *Slot, result: anyerror!void, tag: []const u8) void {
    result catch |e| failTick(slots, e, tag);
}

pub fn failTick(active: []const *Slot, err: anyerror, tag: []const u8) void {
    const name = mlx.settledErrorName(err);
    log.err("{s} decode tick failed: {s}\n", .{ tag, name });
    for (active) |s| s.markError(name);
}

/// What a prefill computed for: its units' time (the loop's ticks between them are their rows') less its restore
/// lookups (`Slot.restore_ns`, reported apart).
fn prefillComputeNs(units_ns: u64, restore_ns: ?u64) u64 {
    return units_ns -| (restore_ns orelse 0);
}

/// A restore that landed `matched` tokens from `source`: on the slot at once, so a live row shows it through the
/// prefill. `discardRestore` takes it back.
fn noteRestore(slot: anytype, matched: u32, source: cache_stats.Source) void {
    slot.cached_tokens = matched;
    slot.restore_tier = source;
}

/// Records a prefix restore on `slot` and updates prefill progress before publishing so a live session row
/// always shows consistent `cached_tokens == prefill.cache == prefill.processed` during chunk 0.
fn publishRestoredPrefill(sch: *Scheduler, slot: *Slot, matched: u32, source: cache_stats.Source, watch_prefill: bool) void {
    if (matched > 0) noteRestore(slot, matched, source);
    if (watch_prefill) {
        slot.prefill_progress.processed.store(matched, .release);
        slot.prefill_progress.cache.store(matched, .release);
    }
    if (matched > 0 and sch.metrics != null) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        publishLiveKvResidency(sch);
    }
}

/// Counts the tier hit of the restore a request keeps, once its prefill completes: a restore a retry or an abort throws
/// away is no hit, so hits never exceed the requests that logged `cached_tokens`.
fn recordKeptRestore(slot: anytype) void {
    const tier = slot.restore_tier orelse return;
    slot.restore_tier = null;
    cache_stats.process.recordHit(tier);
}

/// The cold re-prefill of a request whose restore failed its check: nothing it restored stays.
fn discardRestore(slot: anytype) void {
    slot.restore_tier = null;
    slot.cached_tokens = 0;
    if (@hasField(@TypeOf(slot.*), "restored_entry")) slot.restored_entry = 0;
    if (@hasField(@TypeOf(slot.*), "restored_whole")) slot.restored_whole = false;
    if (@hasField(@TypeOf(slot.*), "restored_disk")) slot.restored_disk = null;
    if (@hasField(@TypeOf(slot.*), "cache")) slot.cache.ring_marks = &.{};
    if (@hasField(@TypeOf(slot.*), "ring_cps")) slot.ring_cps.deinit();
    if (@hasField(@TypeOf(slot.*), "prefill_progress")) {
        slot.prefill_progress.processed.store(0, .monotonic);
        slot.prefill_progress.cache.store(0, .monotonic);
    }
}

pub fn postPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
    return postPrefillTerminalWith(sch, slot, commitSlotIfApplicable);
}

/// A slot cancelled as its prefill ends joins neither `decoding` nor the cleanup queue until its connection completes
/// it, so the next exclusive request may take the state first: it commits here, before the release, as a cull does.
pub fn postPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: *const fn (*Scheduler, *Slot) void) bool {
    if (slot.state == .errored) return true;
    if (!slot.cancelled.load(.acquire)) return false;
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (commitsAtCull(slot)) {
        commit(sch, slot);
        slot.committed_at_cull = true;
    }
    releaseNativeState(slot);
    return true;
}

/// The slot still belongs to its connection thread until that thread calls `complete`; the
/// inference thread just stops touching it.
pub fn cullDecoding(sch: *Scheduler) void {
    cullDecodingWith(sch, commitSlotIfApplicable);
}

pub fn cullDecodingWith(sch: *Scheduler, commit: *const fn (*Scheduler, *Slot) void) void {
    // One drop decision per slot, under the lock `complete()` removes under. A slot dropped here is
    // out of `decoding`, and its memory lives until this thread's cleanup drain.
    var dropped: std.ArrayList(*Slot) = .empty;
    defer dropped.deinit(sch.allocator);
    sch.queue_mu.lockUncancelable(sch.io);
    var i: usize = 0;
    while (i < sch.decoding.items.len) {
        const s = sch.decoding.items[i];
        const drop = !s.joinsTick();
        // An allocation failure keeps the slot for the next tick; every pass skips it meanwhile.
        if (drop and if (dropped.append(sch.allocator, s)) true else |_| false) {
            _ = sch.decoding.orderedRemove(i);
        } else i += 1;
    }
    if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
    publishLiveKvResidency(sch);
    sch.queue_mu.unlock(sch.io);
    // A GLM decode-phase cancel commits before its native state is released; the cleanup drain's
    // commit would read a reset request and add nothing.
    for (dropped.items) |s| {
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        if (s.deferred_finish_reason) |reason| {
            s.deferred_finish_reason = null;
            const deferred_err = s.deferred_finish_error;
            s.deferred_finish_error = null;
            if (deferred_err) |name| {
                s.markError(name);
                releaseNativeState(s);
            } else if (s.error_code != null) {
                releaseNativeState(s);
            } else if (s.cancelled.load(.acquire)) {
                if (commitsAtCull(s)) {
                    commit(sch, s);
                    s.committed_at_cull = true;
                }
                releaseNativeState(s);
            } else {
                slot_outcome.finishSlot(sch, s, reason);
            }
            continue;
        }
        if (commitsAtCull(s)) {
            commit(sch, s);
            s.committed_at_cull = true;
        }
        releaseNativeState(s);
    }
    if (dropped.items.len > 0) {
        sch.queue_mu.lockUncancelable(sch.io);
        publishLiveKvResidency(sch);
        sch.queue_mu.unlock(sch.io);
        ranOther(sch);
    }
}

/// A cancelled decode-phase slot commits at the cull when its state is not the slot's own, or is reset right after
/// (`sched.commitsAtCull`), or its model runs on the static ledger (so `static_bill.requestEnded` observes the
/// committed prefix-cache entry before releasing the slot's reservation).
fn commitsAtCull(s: *const Slot) bool {
    if (!sched_policy.cancelOpen(s.cancelled.load(.acquire), s.finished, s.error_code != null)) return false;
    if (s.model.config) |c| if (c.static_ledger != null) return true;
    return sched.commitsAtCull(s);
}

/// The cleanup drain's step for one slot the connection thread completed, before its deinit (inference thread).
/// Ends drained slots, the inference loop's and every harness's one path: each request's end, its metrics, the slots
/// freed, each model's pool brought to rest only then (a slot's deinit returns buffers to it), and the hold released.
pub fn drainSlots(sch: *Scheduler, slots: []const *Slot) void {
    if (slots.len == 0) return;
    for (slots) |s| cleanupSlot(sch, s);
    recordDrained(sch.metrics, slots);
    const freed = slot_admission.heldBy(slots);
    // A slot's config outlives the slot; the drain's models, each once.
    var models: [16]*const ModelConfig = undefined;
    var n: usize = 0;
    var extra: std.ArrayList(*const ModelConfig) = .empty;
    defer extra.deinit(sch.allocator);
    var overflow_rest_cfg: ?*const ModelConfig = null;
    for (slots) |s| if (s.model.config) |c| {
        const seen = std.mem.indexOfScalar(*const ModelConfig, models[0..n], c) != null or
            std.mem.indexOfScalar(*const ModelConfig, extra.items, c) != null;
        if (!seen) {
            if (n < models.len) {
                models[n] = c;
                n += 1;
            } else {
                extra.append(sch.allocator, c) catch {
                    if (overflow_rest_cfg == null and @import("cooler_side.zig").onEngine(c)) {
                        overflow_rest_cfg = c;
                    }
                };
            }
        }
    };
    deinitSlotsReturningPool(slots);
    const cooler = @import("arch/cooler.zig");
    for (models[0..n]) |c| cooler.rest(c);
    for (extra.items) |c| cooler.rest(c);
    if (overflow_rest_cfg) |c| cooler.rest(c);
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    slot_admission.releaseHoldLocked(sch, freed);
}

pub fn cleanupSlot(sch: *Scheduler, s: *Slot) void {
    const turn = arch_handle.turnFor(s.model.handle, s.model.config);
    defer turn.end();
    // If a hosted tick deferred this slot's finish with a latched error and the connection cancelled before
    // `cullDecodingWith` ran, preserve and apply the error BEFORE checking `s.error_code == null` so corrupted
    // KV is never committed by `commitCancelledAtCleanup`.
    const deferred_err = s.deferred_finish_error;
    s.deferred_finish_reason = null;
    s.deferred_finish_error = null;
    if (deferred_err) |name| s.markError(name);
    // Decode-phase cancel: `complete()` pulled this slot straight
    // into the cleanup queue, so it never went through finishSlot
    // and its committed KV (prompt + every emitted token) would die
    // right here with the slot. Commit it first — the same guards
    // as a normal finish apply inside (pad-only / error / vision /
    // empty all decline) — then flush what was committed to the
    // SSD tier, since no finishSlot will. Normally-finished slots
    // arrive here with `finished` already set (finishSlot committed
    // them) and skip; errored slots decline via the error guard.
    // Runs on the inference thread — the sole mlx caller — which is
    // what makes the refcount-sharing snapshot legal here.
    if (s.cancelled.load(.acquire) and !s.finished and s.error_code == null) {
        // Streams end this way on a stop sequence or a client that leaves: finishSlot's line is theirs too.
        if (s.legacy_gen) |*g| {
            slot_outcome.finishSpec(s, g);
            g.logArchMeters();
        }
        commitCancelledAtCleanup(sch, s, commitSlotIfApplicable);
        if (s.model.prefix_cache) |*hc| {
            if (s.model.handle) |h| {
                const flushed = hc.disk_dirty;
                hc.flushPendingDisk(arch_handle.stream(h));
                if (flushed) @import("static_bill.zig").syncParked(s.model);
            }
        }
        mlx.settleHandled("[disk-cache] a cancelled request's flush");
    }
    slot_outcome.finishSpecAtCleanup(s);
    if (s.model.handle) |h| arch_state.resetTables(arch_handle.trunk(h));
    // Second slot-end path: a client that left mid-decode never reaches the inference thread's release, so its
    // checkout, its state and its reservation end here, before `closeRequest` closes the engine pass and `s.deinit()`
    // frees or parks what they stand for.
    releaseRequestState(s, "slot cleanup");
    if (s.model.config) |c| sched.closeRequest(c);
    slot_admission.publishModelReserved(sch, s.model);
}

pub fn commitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: *const fn (*Scheduler, *Slot) void) void {
    if (!s.committed_at_cull) commit(sch, s);
}

/// The end of a request's native state, the one sequence of every path that ends one: its prefix-cache checkout is
/// released (so an entry it held counts as parked and evictable), its state is freed or parked on the model, and its
/// reservation gives way to what the model now parks (`requestEnded`, or `syncParked` if a checkout/state moved without
/// a live ledger reservation). The bill reads the parked bytes after the state moved, never before. A no-op second call
/// on an already-ended slot changes no ledger line.
pub fn releaseRequestState(slot: *Slot, why: []const u8) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    const static_bill = @import("static_bill.zig");
    // Drop any pending decode lookahead logits/token views immediately so an ended slot awaiting
    // `complete()` never pins a logits ring buffer (or MLX/Cooler array) past `releaseState`.
    if (slot.legacy_gen) |*g| g.dropPending();
    // Drop any un-written restored shared views immediately so an ended prefiller awaiting `complete()`
    // never holds refcount +1 on a hot-cache snapshot after leaving `prefilling`.
    slot.cache.releaseSharedViews();
    const released_checkout = if (slot.model.prefix_cache) |*hc| hc.releaseCheckoutMoved(@intFromPtr(slot), why) else false;
    slot.restored_entry = 0;
    slot.restored_whole = false;
    const state_before = if (slot.request) |*r| r.residentBytes() else 0;
    sched.releaseState(slot);
    const state_after = if (slot.request) |*r| r.residentBytes() else 0;
    const had_ledger = slot.ledger != null;
    static_bill.requestEnded(slot);
    if (!had_ledger and (released_checkout or state_before != state_after)) static_bill.syncParked(slot.model);
}

/// Native GLM has no reusable prefix snapshot: a slot the inference thread stops touching
/// (finished, errored or cancelled) releases its reserved target state before the next
/// admission read, not when its connection thread completes it. A request on a load's ledger parks what its state
/// holds here too: its connection thread completes it after the next request may run.
pub fn releaseNativeStateWith(slot: *Slot, reason: []const u8) void {
    releaseRequestState(slot, reason);
}

pub fn releaseNativeState(slot: *Slot) void {
    releaseNativeStateWith(slot, "slot release");
}

/// Caller holds `queue_mu`; inference thread only (it owns the slots' arrays).
/// `prefilling` is the slot mid-prefill, which is not in `decoding` yet.
/// The byte total feeds `/props` and is always published; the rows only with a `--metrics` sink.
fn publishLiveKvResidency(sch: *Scheduler) void {
    const observe = sch.metrics != null;
    sch.live_session_count = 0;
    var bytes: u64 = 0;
    var current_billed = false;
    for (sch.prefilling.items) |p| {
        const b = slotStateBytes(p);
        bytes += b -| slotDonatedBytes(p);
        current_billed = current_billed or p.model == sch.current_model;
        if (observe) recordLiveSession(sch, p, .prefill, b);
    }
    for (sch.decoding.items) |s| {
        const b = slotStateBytes(s);
        bytes += b -| slotDonatedBytes(s);
        current_billed = current_billed or s.model == sch.current_model;
        if (observe) recordLiveSession(sch, s, .decode, b);
    }
    // What the current model keeps between requests: a live slot of it bills that (`modelStateBytes`), else it is
    // here; the conversations it parks beside its running requests are here either way.
    if (sch.current_model) |m| bytes += if (current_billed) sched.parkedBesideLive(m) else sched.parkedStateBytes(m);
    sch.resident_live_kv_bytes.store(bytes, .monotonic);
}

fn recordLiveSession(sch: *Scheduler, s: *const Slot, phase: metrics_mod.Session.Phase, state_bytes: u64) void {
    if (sch.live_session_count == sch.live_sessions.len) return;
    const prompt: u32 = if (phase == .prefill) @intCast(s.full_prompt.len) else s.prompt_tokens;
    // A continuation shows as the reply it carries on: its id, tokens, cap and age.
    const head = s.continuation_of;
    const generated = s.completion_tokens + if (head) |h| h.completion_tokens else 0;
    var session = metrics_mod.Session.init(s.model.id, phase, prompt + s.completion_tokens, s.cached_tokens, generated, state_bytes);
    // sushi extensions over the upstream row: the stable submit sequence, the
    // request's own output cap, and its age — measured from the immutable
    // arrival anchor `Slot.init` stamped, re-derived at every publish so a
    // long tick never leaves a stale age behind.
    session.request_id = if (head) |h| h.request_id else s.request_id;
    session.max_tokens = s.max_tokens + if (head) |h| h.completion_tokens else 0;
    const own_ns: u64 = @intCast(s.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    const age_ns = own_ns + if (head) |h| h.age_ns else 0;
    session.elapsed_seconds = @as(f64, @floatFromInt(age_ns)) / @as(f64, @floatFromInt(std.time.ns_per_s));
    session.entry_id = s.restored_entry;
    if (phase == .prefill) session.prefill = .{
        .total = @intCast(@min(s.full_prompt.len, std.math.maxInt(u32))),
        .cache = s.prefill_progress.cache.load(.monotonic),
        .processed = s.prefill_progress.processed.load(.monotonic),
        .time_ms = s.prefill_progress.elapsed_ms.load(.monotonic),
    };
    sch.live_sessions[sch.live_session_count] = session;
    sch.live_session_count += 1;
}

/// GPU bytes the slot's own state holds: its KV layers, the hybrid's recurrent entries and the
/// ring restore points it holds. A restored share whose buffer the hot cache still owns is billed
/// to that entry (`shared_view`), not here.
pub fn slotStateBytes(s: *const Slot) u64 {
    var bytes = s.cache.residentBytes();
    bytes += sched.requestBytes(s);
    if (s.legacy_gen) |*gen| {
        if (gen.dflash_ctx) |*ctx| bytes += ctx.cache.residentBytes();
    }
    if (s.ssm_entries) |ents| for (ents) |*e| {
        bytes += trunk.ssmEntryBytes(e);
    };
    return bytes + s.ring_cps.bytes() + sched.modelStateBytes(s);
}

/// The part of `slotStateBytes` that the hot-cache bytes already bill: a donated checkout's buffers, which its
/// model's cache counts.
fn slotDonatedBytes(s: *const Slot) u64 {
    const hc = if (s.model.prefix_cache) |*h| h else return 0;
    return hc.donatedBytes(@intFromPtr(s));
}

/// Seconds of an empty queue after which a DeepSeek record's restore points that are not on SSD are written.
const live_flush_idle_secs: u64 = 300;

/// Writes the live restore points of one resident model that keeps any (DeepSeek). Inference thread.
pub fn flushLiveState(entry: *model_registry_mod.LoadedModel, why: []const u8) void {
    const turn = arch_handle.turnFor(entry.handle, entry.config);
    defer turn.end();
    sched.flushResident(entry, why);
    @import("static_bill.zig").syncParked(entry);
}

/// `flushLiveState` for every resident model, the registry lock held only to list them.
fn flushLiveStates(sch: *Scheduler, why: []const u8) void {
    sch.live_unflushed.store(false, .release);
    var picked: [16]*model_registry_mod.LoadedModel = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            if (n < picked.len and entry_ptr.*.state == .ready) {
                picked[n] = entry_ptr.*;
                n += 1;
            }
        }
    }
    for (picked[0..n]) |entry| flushLiveState(entry, why);
}

/// Shutdown exit: an armed activation capture is written HERE, the last point
/// this thread is alive. `Scheduler.deinit` unloads on the caller's thread,
/// where the capture's mlx stream does not exist.
fn flushImatrixCaptures(sch: *Scheduler) void {
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        if (entry_ptr.*.handle) |h| arch_handle.flushImatrix(h);
    }
}

fn dflashContextCoversPrefix(context_len: usize, prefix_len: usize) bool {
    return context_len == prefix_len;
}

/// Only an all-pad generation poisons the prefix; a zero-token one still holds a real prefill.
fn commitDeclinesPadOnly(n_gen: usize, all_pad: bool) bool {
    return n_gen > 0 and all_pad;
}

/// Whether the slot's model runs on Sushi Cooler, where a request reserved its last row.
fn coolerSlot(slot: *const Slot) bool {
    const config = slot.model.config orelse return false;
    return @import("cooler_side.zig").onEngine(config);
}

/// A Sushi Cooler request reserved its last row, and a hot-cache entry bills the capacity of its buffers: the cache is cut
/// to the rows it holds before it is committed (`KVCache.shrinkToRows`, priced by `bills.commitTrimBytes`).
/// Skipped when RAM prefix caching is off (`!hc.ram_enabled`), since SSD-only commits slice `0..step` rows directly and
/// `slot.cache` is released when the slot drains.
fn shrinkForCommit(slot: *Slot, hc: *const prefix_cache_mod.HotPrefixCache) !void {
    if (!hc.ram_enabled or !coolerSlot(slot)) return;
    try slot.cache.shrinkToRows(arch_handle.trunk(slot.model.handle.?).s);
}

/// Phase A6: commit a successfully completed slot's KV cache to the hot
/// prefix cache. Called from the inference thread BEFORE `markFinished`
/// broadcasts, so the slot is still alive (the conn thread is blocked in
/// `waitNext`). Skipped for pad-only generations, vision-bearing slots
/// (stale embeddings would be reused), and slots with no generated tokens.
pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    // Phase D: per-model prefix cache — read off the slot's LoadedModel.
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (slot.error_code != null) return;
    // `finishSlot` can be reached on an EOS the failing forward itself produced, before the
    // tick wrapper reads the latch: an unread latch means the KV under this commit may be garbage.
    if (mlx.errorPending()) return;
    defer mlx.settleHandled("[hot-cache] the commit");
    // Transient commit metadata (`commit_end_note`, `commit_restored`, `commit_media_chain`, `commit_slot`) must never
    // leak to the next request even when `sched.commitOwn` skips early or an error returns before `commitImpl`.
    defer _ = hc.takeCommitMeta();
    const gen_ptr = if (slot.legacy_gen) |*g| g else {
        // A Generator-less slot whose cache is non-empty is a prefill the
        // client disconnected from mid-chunk-loop: initWithOptions threw
        // error.Cancelled before `slot.legacy_gen = gen` ever ran, but every
        // chunk that DID forward still lives in slot.cache. Commit that
        // forwarded prefix instead of dropping it. This arm sits ABOVE the
        // pad-only guard: `was_pad_only` starts true and only flips on the
        // first pushed token, so a slot that never pushed one is not
        // pad-POISONED, it is merely empty.
        commitCancelledPrefillSlot(slot, hc);
        publishHotCacheResidency(sch);
        return;
    };
    const n_gen = gen_ptr.generated_ids.items.len;
    if (commitDeclinesPadOnly(n_gen, slot.was_pad_only)) return;

    // Construct the full token sequence: the original prompt + everything
    // generated this turn. The cache reflects exactly this state — Generator
    // forwarded each emitted token into slot.cache as it was sampled.
    const total_len = slot.full_prompt.len + gen_ptr.generated_ids.items.len;
    sched.prepareCommit(slot) catch |err| {
        log.warn("[hot-cache] {s} failed: {s} — not committed\n", .{ sched.prepareCommitLabel(slot), mlx.settledErrorName(err) });
        return;
    };
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    const total_tokens = sch.allocator.alloc(u32, total_len) catch return;
    defer sch.allocator.free(total_tokens);
    @memcpy(total_tokens[0..slot.full_prompt.len], slot.full_prompt);
    @memcpy(total_tokens[slot.full_prompt.len..], gen_ptr.generated_ids.items);
    sched.publishLive(sch, slot, hc, total_tokens);

    // Phase 1: drain any SSM checkpoints captured by the Generator's prefill
    // loop and hand them to the cache alongside the KV snapshot. For plain-
    // attn models this returns an empty slice (no allocator hit). Ownership
    // transfers to the cache via `commitWithSsm`; freeing happens on
    // eviction.
    if (takeDecodeEndPoint(slot, gen_ptr)) |end| {
        hc.commit_end_note = end.label();
        if (end == .taken) {
            log.info("[prefix] decode-end restore point at {d}\n", .{total_len});
        } else {
            log.info("[prefix] no decode-end restore point: {s}\n", .{end.label()});
        }
    }
    settleThoughtPoint(slot, gen_ptr);
    const ssm_cps_slice = gen_ptr.takeSsmCheckpoints();
    const ssm_cps_opt: ?[]trunk.SSMCheckpoint = if (ssm_cps_slice.len > 0) ssm_cps_slice else null;
    if (ssm_cps_slice.len == 0 and gen_ptr.ssm_checkpoint_alloc != null) {
        // Empty list — free the (zero-length) slice we got back so the
        // allocator's bookkeeping stays clean.
        gen_ptr.ssm_checkpoint_alloc.?.free(ssm_cps_slice);
    }
    if (sched.commitOwn(hc, slot, gen_ptr, total_tokens, ssm_cps_opt, slot.full_prompt.len)) {
        publishHotCacheResidency(sch);
        return;
    }
    // MTP committed history: unlike dflash there is no exact-coverage
    // requirement — the restore clamps to the matched length and declines a
    // history that ends short, so a partial history (the deferred-stash lag,
    // a runtime disable) is still worth committing. What MUST hold is that
    // only COMMITTED entries are snapshotted: truncate off the speculative
    // draft tail first (offset-only, cheap). Cut and settle the head's KV and
    // QSA bank BEFORE `handoffHistory` copies the trunk's pooled QSA banks so
    // the two never coexist in the pool (`bills.commitTrimBytes`).
    const mtp_commit: ?prefix_cache_mod.DflashCommit = blk: {
        const mc = if (gen_ptr.mtp_cache) |*m| m else break :blk null;
        // A released module head is another slot's to read now; the history stopped
        // growing at the switch anyway.
        if (gen_ptr.mtpModuleHeadReleased()) break :blk null;
        const committed = gen_ptr.mtpCommittedHistoryLen();
        if (committed == 0) break :blk null;
        mc.truncate(committed, arch_handle.trunk(slot.model.handle.?).s) catch |err| {
            log.warn("[hot-cache] mtp history trim failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
        const own_rows = hc.ram_enabled and coolerSlot(slot);
        if (own_rows) if (mc.kv()) |head_kv| head_kv.shrinkToRows(arch_handle.trunk(slot.model.handle.?).s) catch |err| {
            log.warn("[hot-cache] cutting the mtp history to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
        // An in-checkpoint head commits its own half beside the KV.
        mc.activate();
        const head = mc.head();
        const parts = if (head) |t| sched.mtpHeadCommit(slot, t, own_rows) orelse break :blk null else sched.HeadParts{};
        break :blk .{
            .cache = mc.kv() orelse break :blk null,
            .base_pos = gen_ptr.mtp_position_base,
            .head = parts.entry,
            .head_pos_base = parts.pos_base,
            .head_marks = parts.marks,
        };
    };
    if (ssm_cps_opt) |cps| sched.handoffHistory(slot, cps);
    // A runtime fallback leaves the dormant assistant context at its last
    // speculative boundary while serial decode continues growing the trunk.
    // Only pair the assistant payload with this prefix when both end at the
    // exact same absolute position; otherwise the next turn must rebuild it.
    const dflash_commit: ?prefix_cache_mod.DflashCommit = if (gen_ptr.dflash_ctx) |*dc|
        if (dflashContextCoversPrefix(dc.absLen(), total_len))
            .{ .cache = &dc.cache, .base_pos = dc.base_pos }
        else
            null
    else
        null;
    // Ownership transfers to the cache on every outcome, like the checkpoints.
    const ring_cps = slot.ring_cps;
    slot.ring_cps = .{};
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot);
    const finish_st = hc.commitWithRing(&slot.cache, total_tokens, slot.has_tools, slot.vision_key, slot.cache_key, slot.media_start, ssm_cps_opt, dflash_commit, mtp_commit, slot.full_prompt.len, ring_cps) catch |err| {
        // Ownership of the checkpoints transferred to the cache regardless of
        // the outcome — its error paths free them (#330 adjacent: freeing
        // here too was a double free, with a different allocator).
        log.warn("[hot-cache] commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    publishHotCacheResidency(sch);
    // The decline paths already log their reason inside the cache; a silent
    // `_ =` here is fine — this caller has no commit-shaped log to lie about.
    _ = finish_st;
}

/// Logical committed length for a cancelled-prefill commit: the tokens
/// actually forwarded into the KV when the chunk loop aborted, clamped to
/// the prompt and gated on the floor below which an entry is LRU pollution
/// rather than saved work. Pure so the policy is unit-testable without a slot.
fn cancelledPrefillCommitLen(step: usize, prompt_len: usize) ?usize {
    const len = @min(step, prompt_len);
    if (len < prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS) return null;
    return len;
}

/// Commit the forwarded prefix of a prefill the client disconnected from
/// (error.Cancelled out of `Generator.initWithOptions`; `legacy_gen` was
/// never assigned). The partial KV in `slot.cache` is valid — every chunk
/// that ran was a real forward — so the next request sharing this prefix
/// skips exactly those chunks. The entry key is the forwarded prefix ONLY:
/// `full_prompt` beyond `cache.step` was never forwarded and must not ride
/// the key (a key longer than its KV is the alignment-error class).
///
/// Hybrids commit iff checkpoints were salvaged (`slot.cancelled_prefill`):
/// `initWithOptions` hands its captured stride checkpoints to the slot on
/// the abort, and they restore exactly like a normal finish's. KV-only
/// hybrid entries still restore as a cold miss ("hybrid miss") while
/// occupying an LRU slot, so a salvage-less hybrid prefill is declined —
/// the cancel landed before the first stride boundary. decode-phase cancels
/// keep their checkpoints in the live Generator and commit through the
/// normal arm above.
fn commitCancelledPrefillSlot(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache) void {
    const salvage = &slot.cancelled_prefill;
    // Hybrid restore requires SSM checkpoints; a checkpoint-less hybrid
    // entry restores as a cold miss ("hybrid miss") while occupying an LRU
    // slot. Non-hybrids commit KV-only.
    if (slot.ssm_entries != null and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no stride checkpoints — a hybrid entry would restore as a miss; not committed\n", .{});
        return;
    }
    if (sched.cancelledNeedsCheckpoints(slot) and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no checkpoints — {s} would restore as a miss; not committed\n", .{sched.cancelledEntryLabel(slot)});
        return;
    }
    // The sink's `forwarded` is the authoritative length — `cache.step`
    // only advances when Generator init completes, so it reads 0 on every
    // aborted prefill.
    const len = cancelledPrefillCommitLen(salvage.forwarded, slot.full_prompt.len) orelse {
        log.debug("[hot-cache] cancelled prefill forwarded < {d} tokens — below the commit floor; not committed\n", .{prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS});
        return;
    };
    const cps: ?[]trunk.SSMCheckpoint = if (salvage.checkpoints.len > 0) salvage.checkpoints else null;
    sched.prepareCommit(slot) catch return;
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    // Pass the media boundary RAW: when the cancelled prefill forwarded less
    // than the media position, the cache re-keys the pure-text entry to the
    // null vision key (a kept pixel key with no boundary is the
    // conservative-rejection poison shape; live 2026-09-07).
    // A cancelled prefill stopped mid-prompt, so the entry claims only the media blocks it
    // forwarded (`truncatedMediaKey`), not the whole request's chain.
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, len);
    const media_start: ?usize = if (media.start) |v| @as(usize, v) else null;
    // Ownership of the checkpoints transfers to the cache unconditionally —
    // its error paths free them (#330 adjacent) — so detach from the slot
    // BEFORE the call or Slot.deinit frees them a second time.
    slot.cancelled_prefill = .{};
    defer _ = hc.takeCommitMeta();
    if (sched.commitOwn(hc, slot, null, slot.full_prompt[0..len], cps, len)) return;
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot);
    const st = hc.commitWithMediaState(&slot.cache, slot.full_prompt[0..len], slot.has_tools, media.key, slot.cache_key, media_start, cps, null, null, len) catch |err| {
        log.warn("[hot-cache] cancelled-prefill commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    // Truthful outcome only: a budget decline must never print as a commit
    // (live 2026-09-07: "skipped oversized" + "committed N/M" were the SAME
    // event and the cache looked healthy while a 122k session re-prefilled
    // ~95k tokens per retry).
    switch (st) {
        .ok => |n| log.info("[hot-cache] committed {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .disk_only => |n| log.info("[disk-cache] captured {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .kept_resident => |n| log.info("[hot-cache] kept resident {d}-token entry; oversized candidate declined\n", .{n}),
        .declined => {},
    }
}

/// Publish every resident model's SSD tier (budget, bytes in use, entries, bytes written) onto its own `LoadedModel`.
/// Inference thread.
pub fn publishDiskStats(sch: *Scheduler) void {
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    const asked = sch.services.storage.currentDiskAsk().bytes > 0;
    var declined: u32 = 0;
    defer sch.tiers_declined.store(declined, .release);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        // A loading model's snapshot is its load's (the namespace its tier attached), and an evicting one keeps its
        // last: it owns that namespace until it is unloaded, so a namespace clear meets its 409.
        if (entry.state == .loading or entry.state == .evicting) continue;
        var snap: model_registry_mod.DiskStats.Snapshot = .{};
        if (entry.state == .ready) {
            if (asked) if (entry.config) |c| {
                if (c.prefix_cache_disk_declined) declined += 1;
            };
            if (entry.prefix_cache) |*hc| if (hc.disk) |*d| {
                snap = .{ .budget = d.max_bytes, .used = d.diskBytes(), .entries = d.entryCount(), .written = d.stats.snapshot().totalWritten(), .namespace = disk_placement.namespaceOfRoot(d.root, d.private_root) };
            };
        }
        entry.disk_stats.publish(snap);
    }
}

/// Free finished slots on the inference thread. The request-end clear ran before this, so a
/// slot that reserved its whole KV up front parked it in MLX's pool, sized to its own prompt
/// (reused by no later request, and the admission bill never counts it back): return it.
fn deinitSlotsReturningPool(slots: []const *Slot) void {
    var returns_pool = false;
    for (slots) |s| {
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        // A model on the engine's stream returns nothing to MLX's pool.
        if (s.model.config) |c| returns_pool = returns_pool or (c.reservesKvCapacity() and !mlx.engine.active);
        s.deinit();
    }
    if (!returns_pool) return;
    const turn = mlx.engine.turnTo(false);
    defer turn.end();
    _ = mlx.mlx_clear_cache();
}

/// Kill switch for prefill-side interleaving (SUSHI_PREFILL_INTERLEAVE=0: a prefill that started runs to its end
/// before another, at its own width, and the streams tick once after each). Default ON.
var prefill_interleave_cached: ?bool = null;
pub fn prefillInterleaveEnabled() bool {
    if (prefill_interleave_cached) |v| return v;
    const raw = std.c.getenv("SUSHI_PREFILL_INTERLEAVE");
    const on = raw == null or !std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0");
    prefill_interleave_cached = on;
    return on;
}

pub var prefill_decode_share: f32 = 0.25;

pub fn prefillDecodeShare() f32 {
    return if (prefillInterleaveEnabled()) prefill_decode_share else 0;
}

/// SSD-first write-through: persist each completed prefill chunk as the prefill produces it,
/// so a cancelled or killed prefill leaves a restorable prefix, to its last point on the tier's grid.
/// Armed only with a live background writer, so the inference thread never pays the file write.
/// `prompt_end`: this call's position is the prompt's end, where a point off the grid may be the request's tip.
fn prefillWriteThroughCb(opaque_ctx: *anyopaque, abs_kv_pos: usize, cps: []trunk.SSMCheckpoint, prompt_end: bool) void {
    const wc: *WriteThroughCtx = @ptrCast(@alignCast(opaque_ctx));
    const slot = wc.slot;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (!hc.ssd_first) return;
    const d = if (hc.disk) |*dd| dd else return;
    if (d.writer == null) return;
    if (abs_kv_pos == 0 or abs_kv_pos > slot.full_prompt.len) return;
    const s = if (slot.model.handle) |h| arch_handle.stream(h) else return;
    wc.chunks += 1;
    // A chunk record covers a prefix, so it may claim only the media blocks inside it.
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, abs_kv_pos);
    if (sched.writeThrough(hc, slot, &wc.entry_id, slot.full_prompt[0..abs_kv_pos], media, cps, prompt_end, s)) return;
    hc.commit_media_chain = slot.media_chain;
    // RAM-backed mode banks one chunk as crash salvage. SSD-only mode must keep pace with
    // prefill or the first completed turn can leave most of its prefix unavailable after restart.
    hc.writeThroughHybrid(
        slot.cache.entries,
        slot.cache.config,
        slot.full_prompt[0..abs_kv_pos],
        slot.has_tools,
        media,
        slot.restored_disk,
        cps,
        slot.ssm_entries orelse &.{},
        if (hc.ram_enabled) WRITE_THROUGH_FLUSH_BOUND_BYTES else std.math.maxInt(u64),
        s,
    );
}

/// The write-through hook's per-call flush bound: one byte, so the chunk loop stops after the first chunk it writes.
pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = 1;

const WriteThroughCtx = struct {
    slot: *Slot,
    chunks: u32 = 0,
    /// The SSD entry this prefill is writing, for an arch whose entry grows across chunks.
    entry_id: ?u64 = null,
};

/// The write-through only pays when this turn's prefill produces at least one whole disk
/// chunk: below that it persisted a warm turn's whole restored prefix inside TTFT
/// (+183/+369/+737 ms at 16k/32k/64k) for a prefix the end-of-request commit persists anyway.
fn writeThroughSpanReached(new_span: usize, chunk_tokens: u32) bool {
    return new_span >= chunk_tokens;
}

var write_through_span_declined_logged = std.atomic.Value(bool).init(false);
/// The one gate for the write-through: SSD-first + a live writer + a disk tier + a new span
/// worth at least one chunk.
fn writeThroughArmed(slot: *Slot, new_span: usize) bool {
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return false;
    if (!hc.ssd_first) return false;
    const d = if (hc.disk) |*dd| dd else return false;
    if (d.writer == null) return false;
    if (slot.facts.always_write_through) return true;
    if (!writeThroughSpanReached(new_span, d.chunk_tokens)) {
        if (!write_through_span_declined_logged.swap(true, .monotonic)) {
            log.info("  [disk-cache] prefill write-through declined: {d} new tokens is under one chunk ({d}) — the end-of-request commit persists this turn\n", .{ new_span, d.chunk_tokens });
        }
        return false;
    }
    return true;
}

/// The checkpoints a request may list when no write-through frees them as they land: with an SSD tier
/// behind the cache it holds at most `SSM_RESIDENT_MAX` states, which is what `server.ssmResidentCap` bills.
/// A write-through request holds two whatever it lists (`HotPrefixCache.writeThroughHybrid`).
fn ssmCheckpointCap(slot: *Slot, cp_max: u32, write_through: bool) u32 {
    if (!ssmCheckpointCapped(slot, write_through)) return cp_max;
    const cap = trunk.SSM_RESIDENT_MAX - 1;
    return if (cp_max == 0) cap else @min(cp_max, cap);
}

fn ssmCheckpointCapped(slot: *Slot, write_through: bool) bool {
    if (write_through or !slot.facts.caps_ssm_checkpoints) return false;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return false;
    return hc.disk != null;
}

/// Does this request's prefill move each checkpoint to SSD and free its RAM copy? Admission bills
/// from this answer and the prefill arms its hook from the same one.
fn checkpointsRelease(slot: *Slot, new_span: usize) bool {
    return slot.facts.releases_checkpoints and writeThroughArmed(slot, new_span);
}

/// Context for a prefill's width pricing (`SlotPrefill.pricing`). `cfg` is optional (embedded engines).
const ChunkWidthCtx = struct {
    sch: *Scheduler,
    cfg: ?*const model_mod.ModelConfig,
    kv_bits: u64,
    /// This slot's own per-model cache, never `sch.hotPrefixCache()`; only `stagedHostBytes`
    /// is read, on the inference thread.
    hc: ?*prefix_cache_mod.HotPrefixCache,
    /// The prefill loop's end the width was last asked at (`AdaptiveWidthState.loop_end`), which a widen re-prices at.
    loop_end: ?usize = null,
    /// The cache's room the width was last asked at (`AdaptiveWidthState.room`), which a widen re-prices from.
    room: trunk.Room = .{},
};

/// Host bytes the SSD writer is holding for this slot right now.
fn chunkWidthStagedBytes(wc: *ChunkWidthCtx) u64 {
    const hc = wc.hc orelse return 0;
    return hc.stagedHostBytes();
}

fn chunkWidenConfirmCb(opaque_ctx: *anyopaque, pos: usize, want: u32) bool {
    const wc: *ChunkWidthCtx = @ptrCast(@alignCast(opaque_ctx));
    const cfg = wc.cfg orelse return false;
    const ok = wc.sch.services.admission.widen_ok orelse return false;
    return ok(cfg, wc.kv_bits, pos, want, wc.loop_end, wc.room, chunkWidthStagedBytes(wc));
}

fn chunkWidthCb(
    opaque_ctx: *anyopaque,
    pos: usize,
    cur: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
) u32 {
    const wc: *ChunkWidthCtx = @ptrCast(@alignCast(opaque_ctx));
    const cfg = wc.cfg orelse return cur;
    const pick = wc.sch.services.admission.adapt orelse return cur;
    wc.loop_end = st.loop_end;
    wc.room = st.room;
    const next = pick(cfg, wc.kv_bits, pos, cur, cap, st, chunkWidthStagedBytes(wc));
    return next;
}

/// Called with `sch.queue_mu` held; returns with it held. Registers in `pass_waiters`
/// before checking `in_pass` with `.seq_cst` so a concurrent `leavePass` cannot miss waking us.
fn waitPassesOut(sch: *Scheduler, in_pass: *std.atomic.Value(u32)) void {
    if (in_pass.load(.acquire) == 0) return;
    _ = sch.pass_waiters.fetchAdd(1, .seq_cst);
    defer _ = sch.pass_waiters.fetchSub(1, .seq_cst);
    while (in_pass.load(.seq_cst) != 0) {
        sch.pass_cond.waitUncancelable(sch.io, &sch.queue_mu);
    }
}

fn hasActiveDecoders(sch: *Scheduler) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.decoding.items) |s| if (s.joinsTick()) return true;
    return false;
}

/// Take `pending[idx]` into this tick's prefill pass (queue_mu held; the caller removes it
/// from `pending`).
fn admitForPrefillLocked(sch: *Scheduler, slot: *Slot) *Slot {
    var start_line: [64]u8 = undefined;
    const waited_ns: u64 = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    if (slot_admission.queueStartLine(&start_line, slot, waited_ns)) |line| log.info("{s} req={d}\n", .{ line, slot.request_id });
    _ = slot.in_pass.fetchAdd(1, .acq_rel);
    slot_admission.countHoldLocked(sch, slot);
    // `submit` reserved room for every in-flight slot.
    sch.prefilling.appendAssumeCapacity(slot);
    return slot;
}

/// The prefill pass over `slot` is over, however it ended.
fn endPrefillPass(sch: *Scheduler, slot: *Slot) void {
    closePrefill(slot);
    sch.queue_mu.lockUncancelable(sch.io);
    for (sch.prefilling.items, 0..) |s, i| {
        if (s != slot) continue;
        _ = sch.prefilling.swapRemove(i);
        break;
    }
    if (slot.in_pass.fetchSub(1, .seq_cst) == 1 and sch.pass_waiters.load(.seq_cst) > 0) {
        sch.pass_cond.broadcast(sch.io);
    }
    sch.queue_mu.unlock(sch.io);
}

/// t1 is on the host once an MTP prefill ends; the first round would only stream it after its
/// verify. An EOS t1 stays with the round, which ends the answer the usual way.
fn handoverToken(mtp: bool, completion_tokens: u32, done: bool, t1: u32, eos: []const u32) ?u32 {
    if (!mtp or completion_tokens != 0 or done or generate_mod.isEosId(t1, eos)) return null;
    return t1;
}

fn publishHandoverToken(slot: *Slot, gen: *const Generator) void {
    const t1 = handoverToken(gen.mtp != null, gen.completion_tokens, gen.done, gen.next_token_id, slot.eos_token_ids) orelse return;
    slot.pushToken(t1);
    slot.handover_token = t1;
}

/// The SSM checkpoint stride a request's prefill walks at: the load's, where its hot cache attached, else none (a
/// snapshot nothing keeps is never taken). `bills.launchCheckpointStride` is the same answer from the launch's settings.
pub fn walkCheckpointStride(model: *const model_registry_mod.LoadedModel) u32 {
    return if (model.prefix_cache != null) model.ssm_checkpoint_stride else 0;
}

pub const PrefillStep = enum { more, done };

/// A lookup's restore targets and its own time.
const Lookup = struct {
    target: ?sched.RestoreTarget,
    rec: prefix_cache_mod.Recurrent,
    dfl: ?dflash_mod.DflashCtx = null,
    dfl_base: usize = 0,
    mtp: ?generate_mod.MtpCacheRef = null,
    mtp_base: usize = 0,
    ns: u64 = 0,

    fn deinit(l: *Lookup) void {
        if (l.dfl) |*dc| dc.deinit();
        if (l.mtp) |*mc| mc.deinit();
    }
};

/// A request's prefill as the units the loop runs one at a time: its restore, each step of its media encode, and each
/// chunk of its prefix (the first with the admission pass and the plan, the last with the final span and the
/// handover). It is the slot's from its first unit to its prefill's end; the job and the write-through point into it.
pub const SlotPrefill = struct {
    sch: *Scheduler,
    phase: enum { restore, encode, plan, chunks } = .restore,
    /// The units' own time: what ran between them is other requests'.
    ns: u64 = 0,
    /// A decode tick ran between two of its units.
    interleaved: bool = false,
    /// Its last unit was the prefix-cache lookup alone (a media request's, before its encode).
    looked_up: bool = false,
    /// Decode time the loop ran between its units, for its debug line.
    hosted_ns: u64 = 0,
    /// What its lookup restored from, put back on the cache before a later unit reads it.
    restored: prefix_cache_mod.HotPrefixCache.Restored = .{},
    /// What its lookup restores into, from the lookup to the end of the restore: more than one unit when the restore
    /// reads SSD in steps.
    lookup: ?Lookup = null,
    qsa_gap_retried: bool = false,
    /// `--metrics` is on, and what the prefill added to the in-flight gauges.
    observed: bool = false,
    gauge_tokens: u64 = 0,
    gauge_expected: u64 = 0,
    chunks_seen: u32 = 0,

    use_head_mtp: bool = false,
    use_drafter_rounds: bool = false,
    use_dflash: bool = false,
    hot_matched: u32 = 0,
    /// Are the restored rows the slot's own (a checkout, or an SSD restore)? Only then are they credited.
    hot_checked_out: bool = false,
    /// Restored with the prefix, until the job adopts them.
    dflash_restored: ?dflash_mod.DflashCtx = null,
    mtp_restored: ?generate_mod.MtpRestored = null,
    vision_consumed: usize = 0,
    vision_skipped: usize = 0,
    media: ?vision_queue.MediaEncode = null,
    cp_stride: u32 = 0,
    write_through_on: bool = false,
    write_through: WriteThroughCtx,
    width: ChunkWidthCtx,
    job: ?Generator.PrefillJob = null,

    fn of(sch: *Scheduler, slot: *Slot) !*SlotPrefill {
        if (slot.prefill) |sp| return sp;
        const sp = try slot.allocator.create(SlotPrefill);
        sp.* = .{ .sch = sch, .write_through = .{ .slot = slot }, .width = .{ .sch = sch, .cfg = slot.model.config, .kv_bits = 16, .hc = null } };
        slot.prefill = sp;
        return sp;
    }

    /// Frees what the prefill holds and puts it back before its first unit (inside a turn of the slot's model).
    fn reset(sp: *SlotPrefill, slot: *Slot) void {
        if (sp.lookup) |*lk| {
            // A restore left pending is this request's: it ends with nothing installed and its state empty.
            if (slot.model.prefix_cache) |*hc| if (hc.pending_restore != null) {
                const xfm = arch_handle.trunk(slot.model.handle.?);
                const had_deferred = if (hc.disk) |*d| d.budget_deferred else false;
                if (lk.target != null) sched.restoreResume(slot, xfm);
                _ = hc.finishRestore(&slot.moe_seq_offset, error.Cancelled);
                if (had_deferred) publishDiskStats(sp.sch);
                if (lk.target != null) sched.restoreEnd(slot, xfm);
            };
            lk.deinit();
        }
        if (sp.job) |*j| j.deinit();
        if (sp.media) |*m| m.end();
        if (sp.dflash_restored) |*dc| dc.deinit();
        if (sp.mtp_restored) |*mr| mr.cache.deinit();
        slot.cache.ring_marks = &.{};
        const sch = sp.sch;
        _ = sch.inflight_prefill_tokens.fetchSub(sp.gauge_tokens, .monotonic);
        _ = sch.inflight_prefill_expected.fetchSub(sp.gauge_expected, .monotonic);
        const kept = .{ sp.ns, sp.interleaved, sp.qsa_gap_retried, sp.width, sp.hosted_ns, sp.restored };
        sp.* = .{ .sch = sch, .ns = kept[0], .interleaved = kept[1], .qsa_gap_retried = kept[2], .write_through = .{ .slot = slot }, .width = kept[3], .hosted_ns = kept[4], .restored = kept[5] };
    }

    /// The in-flight gauges are sums over the prefills running: this one's part follows its job.
    fn publish(sp: *SlotPrefill, slot: *const Slot) void {
        if (!sp.observed) return;
        const sch = sp.sch;
        const tokens: u64 = slot.prefill_computed;
        const expected: u64 = if (sp.job) |*j| j.loop_end else sp.gauge_expected;
        _ = sch.inflight_prefill_tokens.fetchAdd(tokens -% sp.gauge_tokens, .monotonic);
        _ = sch.inflight_prefill_expected.fetchAdd(expected -% sp.gauge_expected, .monotonic);
        sp.gauge_tokens = tokens;
        sp.gauge_expected = expected;
    }

    fn pricing(sp: *SlotPrefill) ?Generator.WidthPricing {
        return if (sp.sch.services.admission.adapt != null) .{ .ctx = &sp.width, .call = chunkWidthCb, .confirm = chunkWidenConfirmCb } else null;
    }
};

/// The prefill of `slot` is over, however it ended: what it still holds is freed.
pub fn closePrefill(slot: *Slot) void {
    const sp = slot.prefill orelse return;
    {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        sp.reset(slot);
    }
    slot.allocator.destroy(sp);
    slot.prefill = null;
}

/// Units a prefill has left, for the loop's pick: its chunks at its width, and what comes before them.
fn prefillUnitsLeft(slot: *const Slot) u32 {
    // Before its lookup a prefill is that one unit: a short turn on a long conversation is long only until it restores.
    const sp = slot.prefill orelse return 1;
    if (sp.phase == .restore) return 1;
    // Counted at the width a chunk runs beside a decoding request, whether one decodes now or not.
    const beside: usize = if (slot.model.config) |c| c.interleave_prefill_chunk else 0;
    if (sp.job) |*j| return j.stepsLeft(beside);
    const pinned: usize = if (slot.model.config) |c| c.pinned_prefill_chunk else 0;
    const own = if (pinned != 0) pinned else sched_policy.UNPINNED_PICK_WIDTH;
    const width = if (beside != 0) @min(own, beside) else own;
    const chunks = std.math.divCeil(usize, slot.full_prompt.len -| sp.hot_matched, width) catch 1;
    const before: usize = if (sp.phase == .encode) (if (sp.media) |*m| m.stepsLeft() else @intFromBool(slot.deferred_media != null)) else 0;
    return @intCast(@min(@max(chunks, 1) + before, std.math.maxInt(u32)));
}

/// Whether `model` uses non-resident expert streaming and can wait on SSD expert fills.
fn isStreamedModel(model: *const LoadedModel) bool {
    const h = model.handle orelse return false;
    const eng = arch_handle.trunk(h).expert_stream orelse return false;
    return !eng.allResident();
}

/// Whether `s` can safely run inside a hosted narrow decode tick while `host_model` is suspended in a fill wait:
/// strictly another model, resident (never blocking on SSD), no vision splice, no deferred top-level forced-token
/// transition pending, and strictly narrow.
pub fn isHostedSlotEligible(s: *const Slot, host_model: usize) bool {
    if (!s.joinsTick()) return false;
    if (s.hosted_needs_toplevel) return false;
    if (@intFromPtr(s.model) == host_model) return false;
    const h = s.model.handle orelse return false;
    if (s.ctx.vision_embeddings != null) return false;
    if (s.legacy_gen) |*g| {
        if (g.sampling.think_bound) |tb| if (tb.wouldBeDue(g.generated_ids.items)) return false;
    }
    if (arch_handle.trunk(h).expert_stream) |eng| {
        if (!eng.allResident()) return false;
    }
    return sched.allowsHostedNarrow(s);
}

/// Fast check under `queue_mu`: whether any other resident model has an eligible narrow decoding slot.
pub fn hasReadyHostedSlot(sch: *Scheduler, host_model: usize) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.decoding.items) |s| {
        if (isHostedSlotEligible(s, host_model)) return true;
    }
    return false;
}

const FillWaitCtx = struct {
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_slots: []const *Slot = &.{},
    hosted_ns: u64 = 0,
    hosted_overshoot_ns: u64 = 0,
    hosted_ticks: u64 = 0,

    fn hasReady(ctx_: *anyopaque, host_model: usize) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        return hasReadyHostedSlot(self.sch, host_model);
    }

    fn yieldTick(ctx_: *anyopaque, host_model: usize) ?u64 {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        const ns = runHostedNarrowTick(self.sch, self.model_share, host_model) orelse return null;
        self.hosted_ns +|= ns;
        self.hosted_ticks += 1;
        // Mark suspended decode slots epoch-moved and non-solo so intra-tick speculative round timers
        // (DFly2/DSpark/DFlash/MTP) never record a round polluted by hosted ticks into their cost models.
        for (self.host_slots) |hs| if (hs.legacy_gen) |*g| {
            g.epoch_moved = true;
            g.spec_cost_solo = false;
        };
        return ns;
    }

    fn noteOvershoot(ctx_: *anyopaque, overshoot_ns: u64) void {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        self.hosted_overshoot_ns +|= overshoot_ns;
    }
};

fn armFillWaitFor(ctx: *FillWaitCtx, model: *const LoadedModel) ?expert_stream_mod.FillWaitGuard {
    if (!isStreamedModel(model)) return null;
    return expert_stream_mod.armFillWaitHook(.{
        .ctx = ctx,
        .host_model = @intFromPtr(model),
        .has_ready = FillWaitCtx.hasReady,
        .yield_tick = FillWaitCtx.yieldTick,
        .note_overshoot = FillWaitCtx.noteOvershoot,
    });
}

/// Executes ONE strictly narrow decode tick of another resident model while `host_model` is suspended waiting on
/// an SSD expert fill. Switches and restores the engine turn, bumps `work_epoch`, credits `h_ns` to the hosted
/// slots and `model_share`, and NEVER runs prefill, wide forwards, load/unload/evict, or cull/commit/releaseParked.
pub fn runHostedNarrowTick(
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_model: usize,
) ?u64 {
    return runHostedNarrowTickWith(sch, model_share, host_model, {}, struct {
        fn run(_: void, s: *Scheduler, slots: []*Slot) u64 {
            var decode_sw = io_util.Stopwatch.init(s.io);
            const target = slots[0].model;
            const turn = arch_handle.turnFor(target.handle, target.config);
            defer turn.end();
            const was_hosted = s.in_hosted_tick;
            s.in_hosted_tick = true;
            defer s.in_hosted_tick = was_hosted;
            const had_err = mlx.errorPending();
            s.beginTickJoined();
            defer s.publishTickJoined();
            defer for (slots) |slot| if (slot.legacy_gen) |*g| {
                g.epoch_moved = false;
            };
            runHostedSideTick(s, slots, slotOnEngine(slots[0])) catch |err| failTick(slots, err, "[hosted]");
            // Flush any open Cooler pass before `turn.end()` leaves the hosted model's turn.
            if (mlx.engine.hasOpenPass()) mlx.engine.submit() catch |err| {
                mlx.engine.close();
                failTick(slots, err, "[hosted]");
            };
            mlx.checkLatch() catch |err| failTick(slots, err, "[hosted]");
            mlx.dropLatchedErrorUnless(had_err);
            return decode_sw.read();
        }
    }.run);
}

pub fn runHostedSideTick(sch: *Scheduler, active: []*Slot, own: bool) !void {
    if (active.len == 0) return;
    defer publishLiveTokens(sch.metrics, active);
    for (active) |s| {
        if (s.legacy_gen) |*g| g.enterEpoch(sch.work_epoch);
        if (s.legacy_gen) |*g| g.spec_cost_solo = false;
    }
    runSideTick(sch, active, own) catch |e| return mlx.settledError(e);
}

fn runHostedNarrowTickWith(
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_model: usize,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) ?u64 {
    var picked_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var picked_n: usize = 0;
    var chosen_model: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var model_ids: [sched_policy.MAX_DECODE_MODELS]usize = undefined;
        var model_count: usize = 0;
        for (sch.decoding.items) |s| {
            if (!isHostedSlotEligible(s, host_model)) continue;
            const id = @intFromPtr(s.model);
            const seen = for (model_ids[0..model_count]) |m| {
                if (m == id) break true;
            } else false;
            if (!seen and model_count < model_ids.len) {
                model_ids[model_count] = id;
                model_count += 1;
            }
        }
        if (model_count == 0) return null;
        chosen_model = model_share.pickHosted(model_ids[0..model_count]) orelse return null;
        for (sch.decoding.items) |s| {
            if (!isHostedSlotEligible(s, host_model)) continue;
            if (@intFromPtr(s.model) != chosen_model) continue;
            if (picked_n == picked_buf.len) break;
            picked_buf[picked_n] = s;
            picked_n += 1;
            _ = s.in_pass.fetchAdd(1, .acq_rel);
        }
    }
    const picked = picked_buf[0..picked_n];
    if (picked.len == 0) return null;
    defer sch.leavePassBatch(picked);
    ranOther(sch);
    const h_ns = run_fn(runner_ctx, sch, picked);
    ranOther(sch);
    model_share.record(chosen_model, h_ns);
    for (picked) |s| s.addDecodeNs(h_ns);
    sch.hosted_ticks_total += 1;
    sch.hosted_ns_total +|= h_ns;
    return h_ns;
}

/// One unit of a request's prefill (`SlotPrefill`). No latch outlives it, whatever its exit: a failure is its settled
/// error, and a latch a step it handled left fails the prefill here, not another request's tick. A unit that fails
/// leaves the prefill as it was before its first unit.
pub fn prefillUnit(sch: *Scheduler, slot: *Slot) !PrefillStep {
    return prefillUnitWithHosted(sch, slot, null, null);
}

fn prefillUnitWithHosted(
    sch: *Scheduler,
    slot: *Slot,
    model_share_opt: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) !PrefillStep {
    const sp = try SlotPrefill.of(sch, slot);
    var local_share: sched_policy.ModelDecodeShare = .{};
    var fill_ctx: FillWaitCtx = .{
        .sch = sch,
        .model_share = model_share_opt orelse &local_share,
    };
    var sw = io_util.Stopwatch.init(sch.io);
    defer {
        const wall_ns = sw.read();
        const h_ns = fill_ctx.hosted_ns;
        const overshoot_ns = fill_ctx.hosted_overshoot_ns;
        // Only subtract wall-clock overshoot past the SSD fill wait from `sp.ns`; keep full `h_ns` for
        // `sp.hosted_ns` and `DecodeShare.prefillRan` interleave accounting.
        sp.ns +|= wall_ns -| overshoot_ns;
        sp.hosted_ns +|= h_ns;
        if (fill_ctx.hosted_ticks > 0) sp.interleaved = true;
        if (hosted_ns_out) |out| out.* = h_ns;
    }
    const step = blk: {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        const fill_guard = armFillWaitFor(&fill_ctx, slot.model);
        defer if (fill_guard) |g| g.end();
        const result = prefillPhases(sch, slot, sp);
        // No `errdefer`: the error leaves this block as a value, which runs none.
        if (result) |_| {} else |_| sp.reset(slot);
        break :blk result;
    } catch |e| return mlx.settledError(e);
    mlx.checkLatch() catch |e| {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        sp.reset(slot);
        return e;
    };
    sp.publish(slot);
    return step;
}

/// A request's prefill run whole: its units in turn, and after an encode step or a chunk that is not its last the
/// ticks the loop owes the streams decoding. For a harness that holds the slot itself and counts those ticks; the loop
/// picks among several prefills and pays after every unit, the lookup too (`loopUnit`).
pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {
    defer closePrefill(slot);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;
    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(sch.allocator);
    while (true) {
        var sw = io_util.Stopwatch.init(sch.io);
        var hosted_ns: u64 = 0;
        const step = blk: {
            defer {
                ranOther(sch);
                cullDecoding(sch);
            }
            break :blk try prefillUnitWithHosted(sch, slot, &model_share, &hosted_ns);
        };
        if (step == .done) return;
        share.prefillRan(sw.read() -| hosted_ns);
        // `runPrefill` honors its harness contract: interleave decode ticks only after an encode step or a non-last
        // chunk, not after lookup or the pre-`finish()` yield on `.prefix_done` (which `loopUnit` pays for).
        const at_last_chunk = if (slot.prefill.?.job) |*j| j.phase == .prefix_done else false;
        if (slot.prefill.?.looked_up or at_last_chunk) continue;
        while (prefillInterleaveEnabled() and share.owed(prefillDecodeShare()) and !slot.cancelled.load(.acquire)) {
            if (!decodeTick(sch, &active, &share, &model_share, &last_decode_model, slot)) break;
        }
    }
}

/// The loop ran something that is no request's own decode: every decode clock's open interval is no sample
/// (`sched_policy.EpochClock`).
fn ranOther(sch: *Scheduler) void {
    sch.work_epoch +%= 1;
}

fn prefillProgressWake(ctx: *anyopaque) void {
    const slot: *Slot = @ptrCast(@alignCast(ctx));
    slot.notePrefillProgress();
}

fn prefillPhases(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill) !PrefillStep {
    sp.looked_up = false;
    // In `.chunks`, `PrefillJob.step` checks cancel itself so it can salvage forwarded progress and SSM checkpoints.
    // In every earlier phase no chunks have run yet: abort before evicting cache, donating checkouts, or encoding media.
    if (sp.phase != .chunks and slot.cancelled.load(.acquire)) return error.Cancelled;
    if (sp.phase == .restore) {
        // A restore from SSD reads in units of its own, which touch no state: the streams tick between them.
        if (try prefillRestore(sch, slot, sp) == .more) return .more;
        const has_media = if (slot.deferred_media) |d| blk: {
            const skip = vision_queue.skippedMedia(d.blocks, sp.vision_consumed);
            if (skip.blocks >= d.blocks.len) {
                if (slot.vision_embeddings) |old| {
                    vision_queue.freeVisionArray(old);
                    slot.vision_embeddings = null;
                }
                sp.vision_skipped = skip.rows;
                slot.ctx.vision_embeddings = null;
                break :blk false;
            }
            break :blk true;
        } else false;
        sp.phase = if (has_media) .encode else .plan;
        // A request's restore is installed, it is admitted and it forwards its first chunk in one unit: nothing of
        // another request (a lookup, an eviction, a commit) runs between its restored state and its first rows, as the
        // prefix cache's per-model state expects. Only a media request's encode steps come between, as units of their own.
        sp.looked_up = has_media;
        if (sp.looked_up) return .more;
    }
    if (sp.phase == .encode) {
        if (slot.deferred_media) |d| return prefillEncode(sch, slot, sp, d);
        sp.phase = .plan;
    }
    if (sp.phase == .plan) {
        try prefillPlan(sch, slot, sp);
        sp.phase = .chunks;
    }
    return prefillChunk(sch, slot, sp);
}

/// One step of the request's media encode (an image, or a video's frame group): the loop has the thread back after
/// each, and the slot's cancel flag stops it before the next, freeing what it made.
fn prefillEncode(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill, d: *const vision_queue.DeferredMedia) !PrefillStep {
    if (sp.media == null) {
        if (slot.vision_embeddings) |old| {
            vision_queue.freeVisionArray(old);
            slot.vision_embeddings = null;
        }
        sp.media = @as(vision_queue.MediaEncode, undefined);
        sp.media.?.begin(sch, slot.model, d, sp.vision_consumed, .{ .cancel = &slot.cancelled }) catch |e| {
            sp.media = null;
            return e;
        };
    }
    if (sp.media.?.step() == .more) return .more;
    const encoded = sp.media.?.finish(&slot.media_refusal) catch |err| {
        if (err == error.MediaRefused) log.warn("[scheduler] media refused: {s}\n", .{if (slot.media_refusal) |*r| r.text() else "no text"});
        return err;
    };
    sp.media.?.end();
    sp.media = null;
    slot.vision_embeddings = encoded.embeddings;
    sp.vision_skipped = encoded.skipped_rows;
    slot.ctx.vision_embeddings = slot.vision_embeddings;
    sp.phase = .plan;
    return .more;
}

/// Before a request's lookup: it is admitted on its ledger and its spec modes are wired.
fn prefillAdmit(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill) !void {
    // The in-flight gauges are given back on EVERY exit path (`SlotPrefill.reset`); the panel names the phase from
    // `phaseCounts` before a chunk lands. Gated on `--metrics`, per the observability contract.
    const observe = sch.metrics != null;
    if (observe) {
        sp.observed = true;
        // Advertise the prefilling slot before its first chunk lands: the cull
        // publish only lists `decoding`, so without this the row is invisible
        // for the whole (possibly multi-minute) prefill.
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        publishLiveKvResidency(sch);
    }
    // A load on the ledger admits the request on its lines before it allocates anything.
    {
        var protect: slot_admission.EntryIdSet = .{};
        defer protect.deinit(sch.allocator);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            try protect.addLiveExcluding(sch.allocator, sch, @intFromPtr(slot.model), slot);
        }
        try @import("static_bill.zig").admitProtecting(slot, protect.items());
    }
    const watch_prefill = slot.return_progress or observe;
    if (watch_prefill) {
        slot.prefill_progress.total.store(slot.full_prompt.len, .release);
        slot.prefill_progress.cache.store(0, .monotonic);
        slot.prefill_progress.processed.store(0, .monotonic);
        slot.prefill_progress.elapsed_ms.store(0, .monotonic);
    }

    // Refresh ctx in case slot was relocated (paranoia — slot is heap so no,
    // but cheap).
    slot.ctx.cache = &slot.cache;
    slot.ctx.moe_seq_offset = &slot.moe_seq_offset;
    slot.ctx.ssm_entries = slot.ssm_entries;
    slot.ctx.vision_embeddings = slot.vision_embeddings;
    arch_state.setMrope(&slot.ctx.arch_ctx, slot.mrope_pos, slot.mrope_total, slot.mrope_delta);
    slot.ctx.capture_hidden = null;
    if (slot.model.handle) |h| try arch_state.releaseGroup(arch_handle.trunk(h), &slot.ctx);

    // A module-owned arch that CAN rewind (`moduleStateSpecRollback`) may run
    // its own MTP head; PLD/drafter stay off there for the reasons in
    // `specInitWiring`.
    // Module CLASS (owned or shared-readonly), not ownership alone: qwen4
    // batches its plain slots but its spec wiring stays the module one.
    const owns_module_state = slot.model.handle != null and
        arch_handle.trunk(slot.model.handle.?).moduleSpecWiring();
    const module_spec_rollback = slot.model.handle != null and
        arch_handle.trunk(slot.model.handle.?).moduleStateSpecRollback();
    const wiring = sched_policy.specInitWiring(
        owns_module_state,
        module_spec_rollback,
        slot.enable_mtp,
        slot.mtp != null,
        slot.enable_drafter,
        slot.dflash != null,
    );
    // A block drafter's head (DeepSeek's DSpark, Hy4-Flash's DFly2): no head cache, no hidden capture; the model holds
    // its own state.
    const use_mtp = wiring.use_mtp;
    const use_drafter_rounds = use_mtp and if (slot.mtp) |h| h.kind().blockDrafter() else false;
    const use_head_mtp = use_mtp and !use_drafter_rounds;
    const use_dflash = wiring.use_dflash or sched.nativeDflashArmed(slot);
    log.debug("[spec-wiring] mtp={} dflash={} (slot: drafter_flag={} dflash_handle={})\n", .{
        use_mtp,             use_dflash,
        slot.enable_drafter, slot.dflash != null,
    });
    sp.use_head_mtp = use_head_mtp;
    sp.use_drafter_rounds = use_drafter_rounds;
    sp.use_dflash = use_dflash;
}

/// The prefill's first step: the request is admitted, its spec modes are wired and its prefix restored. `.more`: its
/// restore from SSD is planned and has reads left, one bounded step of them a unit (`restore_unit_bytes`); the model
/// is the other requests' between two of them. The unit that reads the last installs the state and goes on.
fn prefillRestore(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill) !PrefillStep {
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const stepping = sp.lookup != null;
    if (!stepping) try prefillAdmit(sch, slot, sp);
    const hc = if (slot.model.prefix_cache) |*c| c else {
        sp.hot_matched = 0;
        sp.hot_checked_out = false;
        sp.vision_consumed = 0;
        return .done;
    };
    // Kept for the units after this one, a lookup that fails too (its retry drops what it restored).
    defer sp.restored = hc.lastRestored();
    const sw = io_util.Stopwatch.init(sch.io);
    var lookup_res: anyerror!prefix_cache_mod.LookupResult = undefined;
    if (!stepping) {
        // Phase A6: prefill source-of-truth is `slot.full_prompt` — the conn
        // thread's `reuseKVCache` may have trimmed `slot.prompt_ids` based on
        // `xfm.cache` (the legacy global cache), but the slot has its own cache
        // which started empty. Always start from the full prompt and let the hot
        // prefix cache trim it back via the slot's own cache state.
        const target = sched.restoreTarget(slot, xfm_ptr);
        sp.lookup = .{ .target = target, .rec = if (target) |t| t.rec else if (slot.ssm_entries) |e| .{ .ssm = e } else .none };
        const lk = &sp.lookup.?;
        // Only build a restore target when this request will actually draft: a non-dflash turn leaves the payload
        // in the entry for the next one that does. The DFlash assistant's context and the MTP head's committed
        // history ride the prefix cache, since a restore forwards no trunk layers to rebuild them from.
        if (sp.use_dflash and slot.dflash != null) lk.dfl = dflash_mod.DflashCtx.init(slot.allocator, slot.dflash.?, 0) catch null;
        if (sp.use_head_mtp and slot.mtp != null) lk.mtp = slot.mtp.?.makeCache(slot.allocator) catch null;
        lookup_res = restoreLookup(sch, slot, hc, lk, xfm_ptr, .stepped);
        const pending = if (lookup_res) |r| r.pending else |_| false;
        if (pending) {
            if (target != null) sched.restorePause(slot, xfm_ptr);
            lk.ns += sw.read();
            return .more;
        }
    } else {
        const lk = &sp.lookup.?;
        const failed: ?anyerror = if (hc.stepRestore(sch.restore_unit_bytes)) |more| blk: {
            if (more) {
                lk.ns += sw.read();
                return .more;
            }
            break :blk null;
        } else |err| err;
        const had_deferred = if (hc.disk) |*d| d.budget_deferred else false;
        if (lk.target != null) sched.restoreResume(slot, xfm_ptr);
        const finished = hc.finishRestore(&slot.moe_seq_offset, failed);
        if (had_deferred) publishDiskStats(sch);
        // A restore that would not install left the state empty: the lookup runs again past the SSD tier.
        lookup_res = finished orelse restoreLookup(sch, slot, hc, lk, xfm_ptr, .off);
    }
    const lk = &sp.lookup.?;
    defer {
        lk.deinit();
        sp.lookup = null;
    }
    lk.ns += sw.read();
    const lookup_ns = lk.ns;
    // A retried prefill looks up twice: accumulate before returning on retryable errors so failed lookup I/O
    // never leaks into `slot.prefill_ns` / `timings.prompt_ms`.
    slot.restore_ns = (slot.restore_ns orelse 0) + lookup_ns;
    const target = lk.target;
    if (target != null) sched.restoreEnd(slot, xfm_ptr);
    const watch_prefill = slot.return_progress or sp.observed;
    var hot_matched: u32 = 0;
    // Are the restored rows the slot's own (a checkout, or an SSD restore)? Only then are they credited.
    var hot_checked_out: bool = false;
    var dflash_restored: ?dflash_mod.DflashCtx = null;
    errdefer if (dflash_restored) |*dc| dc.deinit();
    var mtp_restored: ?generate_mod.MtpRestored = null;
    errdefer if (mtp_restored) |*mr| mr.cache.deinit();
    var lookup = lookup_res catch |err| blk: {
        if (err == error.QsaHistoryGap) return err;
        log.warn("[hot-cache] lookup failed: {s} — proceeding with cold prefill\n", .{mlx.settledErrorName(err)});
        break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
    };
    // If `restoreEnd` dropped an unshrinkable restored state, fall back to full cold prefill.
    if (target != null and slot.cache.step == 0) {
        if (lookup.checked_out) hc.releaseCheckout(@intFromPtr(slot), "restoreEnd cold fallback");
        hc.setLastRestored(.{});
        lookup = .{ .matched = 0, .full_match = false };
    }
    var restore_line_buf: [192]u8 = undefined;
    if (prefix_cache_mod.restoreLogLine(
        &restore_line_buf,
        if (target) |t| t.log_tag else "[prefix]",
        lookup.matched,
        slot.full_prompt.len,
        if (lookup.matched == 0) "nothing" else if (hc.last_restored_live) "the live state" else if (hc.last_restored_held) "a held restore point (RAM)" else if (hc.last_restored_disk_id != null) "SSD" else "RAM",
        lookup_ns / std.time.ns_per_ms,
    )) |line| log.info("{s} req={d}\n", .{ line, slot.request_id }) else |_| {}
    if (lookup.matched > 0 and lookup.matched <= slot.full_prompt.len) {
        hot_matched = @intCast(lookup.matched);
        hot_checked_out = lookup.ownsRestoredRows();
        slot.restored_entry = lookup.entry_id;
        slot.restored_whole = lookup.entry_id != 0 and (lookup.checked_out or lookup.whole_entry);
        slot.restored_disk = lookup.disk_restore;
    }
    publishRestoredPrefill(sch, slot, hot_matched, if (hot_matched > 0) hc.lastRestoredTier() else .hot, watch_prefill);
    // The entry this request restored off may be evicted before it commits, so the fork
    // keeps its own restore point; a full reuse is covered by the prompt end.
    if (hot_matched >= prefix_cache_mod.RING_RESTORE_MIN_TOKENS and !lookup.full_match and slot.ring_cps.fork == null) {
        slot.ring_cps.fork = slot.cache.ringCheckpoint(hot_matched, xfm_ptr.s) catch |err| blk: {
            log.warn("[hot-cache] ring checkpoint at the restore failed: {s}\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
    }
    if (lk.dfl) |*dc| {
        // Adopt only a context that lines up EXACTLY with the trunk
        // cursor — `nextDflash` asserts `absLen() == cache.step`, and
        // a blind start is always a valid fallback.
        if (lookup.dflash_base != null and lk.dfl_base + dc.cache.step == hot_matched) {
            dc.base_pos = lk.dfl_base;
            dflash_restored = dc.*;
        } else {
            dc.deinit();
        }
        lk.dfl = null;
    }
    if (lk.mtp) |*mc| {
        // Same exact-alignment rule (the Generator asserts
        // `base + step == ssm_cp_offset` on adoption).
        if (lookup.mtp_base != null and lk.mtp_base + mc.step() == hot_matched) {
            mtp_restored = .{ .cache = mc.*, .base = lk.mtp_base };
        } else {
            mc.deinit();
        }
        lk.mtp = null;
    }
    if (restore_dump.tapeOn()) restore_dump.tapeLookup(.{
        .hc = hc,
        .request = slot.request_id,
        .prompt = slot.full_prompt,
        .matched = hot_matched,
        .cache = &slot.cache,
        .rec = lk.rec,
        .dflash = if (dflash_restored) |*d| d else null,
        .dflash_base = lookup.dflash_base,
        .mtp = if (mtp_restored) |*m| &m.cache else null,
        .mtp_base = lookup.mtp_base,
        .entry_id = lookup.entry_id,
        .s = xfm_ptr.s,
    });
    sp.hot_matched = hot_matched;
    sp.hot_checked_out = hot_checked_out;
    sp.dflash_restored = takeOwned(dflash_mod.DflashCtx, &dflash_restored);
    sp.mtp_restored = takeOwned(generate_mod.MtpRestored, &mtp_restored);
    // Placeholder rows the restored prefix already holds: their embeddings are never read, so the
    // media is encoded only now that the restore is known.
    sp.vision_consumed = if (hot_matched > 0)
        prefill_plan.countSpliceRows(@ptrCast(slot.full_prompt[0..hot_matched]), xfm_ptr.config.image_token_id, xfm_ptr.config.video_token_id)
    else
        0;
    return .done;
}

/// The request's prefix-cache lookup into its restore targets `lk`. Restore by move: the slot names itself, opting into
/// the checkout; `finishSlot` releases it on every path that ends the slot.
fn restoreLookup(sch: *Scheduler, slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, lk: *Lookup, xfm_ptr: *Trunk, disk_arm: prefix_cache_mod.DiskArm) !prefix_cache_mod.LookupResult {
    const target = lk.target;
    const dfl_restore: ?prefix_cache_mod.DflashTarget = if (lk.dfl) |*dc| .{ .cache = &dc.cache, .base_pos = &lk.dfl_base } else null;
    const mtp_kv: ?*KVCache = if (lk.mtp) |*mc| mc.kv() else null;
    // qwen4_exp: the head's QSA half travels with its KV; adoption is all-or-nothing.
    const mtp_head: ?*Trunk = if (lk.mtp) |*mc| mc.head() else null;
    var live_shared: slot_admission.EntryIdSet = .{};
    defer live_shared.deinit(sch.allocator);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        try live_shared.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
    }
    return hc.lookupImpl(
        &slot.cache,
        &slot.moe_seq_offset,
        lk.rec,
        xfm_ptr.s,
        slot.full_prompt,
        slot.has_tools,
        slot.vision_key,
        slot.media_start,
        slot.media_chain,
        if (target == null or target.?.takes_dflash) dfl_restore else null,
        if (target == null or target.?.takes_mtp) (if (mtp_kv) |k| .{ .cache = k, .base_pos = &lk.mtp_base, .head = mtp_head } else null) else null,
        @intFromPtr(slot),
        slot.skip_prefix_cache,
        live_shared.items(),
        disk_arm,
    );
}

/// Before the first chunk: the admission pass, the request's width and checkpoints, and the job that forwards it.
fn prefillPlan(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill) !void {
    const observe = sp.observed;
    const watch_prefill = slot.return_progress or observe;
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const hot_matched = sp.hot_matched;
    var hot_checked_out = sp.hot_checked_out;
    const prefill_tokens: []const u32 = slot.full_prompt[hot_matched..];
    // Another request's lookup may have run since this one's (a media request's encode steps are units).
    if (slot.model.prefix_cache) |*hc| hc.setLastRestored(sp.restored);
    // Phase 1 (perf-plan): forward the SSM-checkpoint stride from the
    // LoadedModel so the prefill loop snapshots SSM state at stride-aligned
    // positions for hybrid archs. Plain-attn models have empty ssm_entries
    // and ignore the stride entirely (no-op even at stride > 0). When the
    // hot prefix cache is disabled or off, set stride to 0 to skip
    // snapshot work that would just be discarded.
    var cp_stride: u32 = walkCheckpointStride(slot.model);
    var cp_max: u32 = slot.model.ssm_checkpoint_max;

    // Evict the hot cache to admit (#353). Here, not on the connection thread: the inference
    // thread is the sole mlx caller and the restore has already happened, so the entry this
    // request uses is the MRU one. The estimator is re-asked after every eviction.
    // `admitted_prefill_chunk` is the pre-eviction width (0 = no pass ran); the width is
    // re-asked after the pass against the live delta.
    var admitted_prefill_chunk: u32 = 0;
    var evicted_live_bytes: u64 = 0;
    // `publishHotCacheResidency` is not gated.
    if (slot_admission.admissionPassArmed(slot.model.config)) if (sch.services.admission.fits) |fits_fn| {
        if (slot.model.config) |cfg| {
            // Bills the request's own kv-quant scheme and vision chunking, not the process defaults.
            const Probe = struct {
                cfg: *const model_mod.ModelConfig,
                seq: usize,
                max_tokens: u32,
                kv_cfg: trunk.KVQuantConfig,
                unchunked: bool,
                /// The prefix the hot cache restored and the capacity its buffers hold: already
                /// inside active memory, so billing them again invents a copy.
                warm_matched: u64,
                warm_capacity: u64,
                /// Only a checked-out restore is credited: a refcount share is copied by the first append.
                warm_will_donate: bool,
                enable_mtp: bool,
                /// The KDA checkpoints a GLM request keeps: billed here only, and fewer where they do not fit.
                checkpoints: CheckpointPlan,
                fits: *const fn (*const model_mod.ModelConfig, usize, u32, trunk.KVQuantConfig, bool, u64, u64, bool, bool, CheckpointPlan) bool,
                fn call(ctx: ?*anyopaque) bool {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    return self.fits(self.cfg, self.seq, self.max_tokens, self.kv_cfg, self.unchunked, self.warm_matched, self.warm_capacity, self.warm_will_donate, self.enable_mtp, self.checkpoints);
                }
                fn keeping(ctx: ?*anyopaque, n: u32) bool {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    self.checkpoints.keep = n;
                    return call(ctx);
                }
            };
            var probe = Probe{
                .cfg = cfg,
                .seq = slot.full_prompt.len,
                .max_tokens = slot.max_tokens,
                .kv_cfg = slot.cache.config,
                .unchunked = prefill_plan.visionPrefillUnchunked(slot.vision_embeddings != null),
                .warm_matched = hot_matched,
                .warm_capacity = slot.cache.residentCapacityTokens(),
                .warm_will_donate = hot_checked_out,
                .enable_mtp = slot.enable_mtp,
                .checkpoints = .{
                    .keep = if (slot.facts.bills_checkpoints and cp_stride > 0) cp_max else 0,
                    .released = checkpointsRelease(slot, slot.full_prompt.len - hot_matched),
                    .thought = thoughtPointWanted(slot, cp_stride > 0),
                },
                .fits = fits_fn,
            };
            var fits = Probe.call(&probe);
            var live_shared: slot_admission.EntryIdSet = .{};
            defer live_shared.deinit(sch.allocator);
            if (!fits and !hot_checked_out and hot_matched > 0) {
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                try live_shared.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
            }
            // A shared restore is billed a whole second copy; taking the entry over moves it instead
            // (declined while any sibling slot still shares the entry's buffers).
            if (!fits and !hot_checked_out and hot_matched > 0) if (slot.model.prefix_cache) |*hc| {
                if (hc.checkoutRestored(@intFromPtr(slot), false, live_shared.items())) {
                    hot_checked_out = true;
                    probe.warm_will_donate = true;
                    fits = Probe.call(&probe);
                }
            };
            if (!fits) {
                // The width admission was billed at, read before anything is evicted.
                if (sch.services.admission.request_chunk) |pick_pre| {
                    admitted_prefill_chunk = pick_pre(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp);
                }
                // Per-model, off the slot: `sch.hotPrefixCache()` is whichever model loaded last's.
                // Captured by pointer: a `|hc|` capture would evict from a stack copy.
                var protect: slot_admission.EntryIdSet = .{};
                defer protect.deinit(sch.allocator);
                if (sp.restored.entry_id != 0) try protect.add(sch.allocator, sp.restored.entry_id);
                {
                    sch.queue_mu.lockUncancelable(sch.io);
                    defer sch.queue_mu.unlock(sch.io);
                    try protect.addLive(sch.allocator, sch, @intFromPtr(slot.model));
                    try protect.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
                }
                var report = if (slot.model.prefix_cache) |*hc|
                    // Never evict the entry this request or any live sibling restored from: its buffers are shared.
                    hc.evictLruToAdmitProtecting(slot.full_prompt.len, &probe, Probe.call, protect.items())
                else
                    prefix_cache_mod.EvictionReport{ .admitted = false };
                // A partial share is taken over only when no eviction made room: the entry keeps just the shared prefix.
                if (!report.admitted and !hot_checked_out and hot_matched > 0) if (slot.model.prefix_cache) |*hc| {
                    if (hc.checkoutRestored(@intFromPtr(slot), true, live_shared.items())) {
                        hot_checked_out = true;
                        probe.warm_will_donate = true;
                        report.admitted = Probe.call(&probe);
                    }
                };
                publishHotCacheResidency(sch);
                slot_admission.publishModelReserved(sch, slot.model);
                // What the allocator returned, not what the cache was billed for.
                evicted_live_bytes = report.bytes;
                const kept: ?u32 = if (!report.admitted and slot.facts.bills_checkpoints and cp_stride > 0)
                    slot_admission.fewerCheckpointsToAdmit(cp_max, &probe, Probe.keeping)
                else
                    null;
                if (kept) |n| {
                    sched.logCheckpointsKept(slot, n, cp_max);
                    cp_max = n;
                    if (n == 0) cp_stride = 0;
                }
                if (!report.admitted and kept == null) {
                    log.warn("[scheduler] prefill refused: {d} tokens do not fit after evicting every hot-cache entry but the one it restores from\n", .{slot.full_prompt.len});
                    if (sch.services.admission.refused_log) |report_fn| {
                        slot.memory_context_refusal = report_fn(cfg, slot.model, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp, probe.checkpoints);
                    }
                    // Not `error.OutOfMemory` (the MLX latch's name, a 503): this is a request the
                    // machine cannot hold, a named 400.
                    return error.PrefillDoesNotFit;
                }
            }
        }
    };

    // The prefill width for this request, chosen after the admission pass evicted. Falls
    // back to the load-time pin without the hook or the arch opt-in.
    const req_prefill_chunk: u32 = if (slot.model.config) |cfg| blk: {
        const pin = cfg.pinned_prefill_chunk;
        const pick = sch.services.admission.request_chunk orelse break :blk pin;
        const reasked = pick(
            cfg,
            slot.full_prompt.len,
            slot.max_tokens,
            slot.cache.config,
            prefill_plan.visionPrefillUnchunked(slot.vision_embeddings != null),
            hot_matched,
            slot.cache.residentCapacityTokens(),
            hot_checked_out,
            slot.enable_mtp,
        );
        const decision = slot_admission.postEvictionPrefillChunk(admitted_prefill_chunk, reasked);
        const kv_bits: u64 = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits;
        // The request's restore: its decode regrow starts from the capacity the restored cache holds.
        const warm: @import("bills.zig").WarmPrefix = .{ .matched_tokens = hot_matched, .capacity_tokens = slot.cache.residentCapacityTokens(), .will_donate = hot_checked_out, .mtp_on = slot.enable_mtp };
        slot.growth_commit = slot_admission.growthCommitAt(cfg, slot.full_prompt.len, slot.max_tokens, kv_bits, slot.growth_commit, decision, warm);
        if (decision.widened) {
            log.info("[prefill] re-ask: width {d} -> {d} after the eviction pass returned {d} MB\n", .{ admitted_prefill_chunk, decision.width, evicted_live_bytes >> 20 });
        } else if (decision.moved) {
            log.warn("[prefill] re-ask: width {d} is NARROWER than the admitted {d} after the eviction pass returned {d} MB — memory moved between the two reads; the re-ask is the live reading, so it runs\n", .{ decision.width, admitted_prefill_chunk, evicted_live_bytes >> 20 });
        }
        break :blk decision.width;
    } else 0;

    // In SSD-only mode (RAM prefix cache off), a request whose entire reach (prompt + max_tokens) sits below
    // `MIN_PERSIST_TOKENS` can never be persisted to SSD nor retained in RAM, so skip taking throwaway checkpoints.
    if (slot.model.prefix_cache) |*hc| {
        if (!hc.ram_enabled and hc.disk != null and slot.full_prompt.len +| slot.max_tokens < kv_disk_cache.MIN_PERSIST_TOKENS) {
            cp_stride = 0;
        }
    }
    const write_through_on = writeThroughArmed(slot, prefill_tokens.len);
    cp_max = ssmCheckpointCap(slot, cp_max, write_through_on);
    sp.width = .{
        .sch = sch,
        .cfg = slot.model.config,
        .kv_bits = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits,
        .hc = if (slot.model.prefix_cache) |*p| p else null,
    };

    // A ringed cache keeps restore points only where its prefill passes: mark the message starts,
    // where a new session sharing this one's preamble diverges.
    if (slot.model.prefix_cache != null and slot.cache.swa_ring_window > 0) {
        var at: [prefix_cache_mod.RING_MARKS_MAX]usize = undefined;
        const positions = if (slot.model.tokenizer.?.specialTokenId(prefix_cache_mod.RING_MARK_TOKEN)) |im_start|
            prefix_cache_mod.ringMarkPositions(slot.full_prompt, hot_matched, im_start, &at)
        else
            at[0..0];
        slot.ring_cps.armMarks(&slot.cache, positions);
    }
    slot.cache.ring_marks = slot.ring_cps.markSlice();

    // Ownership of the restored spec caches transfers AT THE CALL:
    // the job's init adopts them and frees them via its own errdefers on
    // any failure past adoption (a mid-prefill disconnect throws
    // error.Cancelled from its chunk loop). MtpCacheRef/DflashCtx hold the
    // KVCache BY VALUE, so a second deinit from our errdefers walked freed
    // mlx handles — SIGSEGV in freeKVEntry (issue #266). Clear FIRST.
    const dflash_pass = takeOwned(dflash_mod.DflashCtx, &sp.dflash_restored);
    const mtp_pass = takeOwned(generate_mod.MtpRestored, &sp.mtp_restored);
    // Restore by move, the transfer: the last point at which nothing has written to `slot.cache`.
    // Everything above can still refuse and `releaseCheckout` then hands the entry back whole;
    // nothing between here and the job's `init` may fail.
    if (slot.model.prefix_cache) |*hc| hc.donateCheckout(@intFromPtr(slot));
    if (hot_checked_out) slot.cache.adoptRestored();
    const pricing = sp.pricing();
    sp.cp_stride = cp_stride;
    sp.write_through_on = write_through_on;
    sp.job = try Generator.PrefillJob.init(
        sch.io,
        slot.allocator,
        xfm_ptr,
        slot.model.tokenizer.?,
        prefill_tokens,
        slot.max_tokens,
        slot.sampling,
        slot.eos_token_ids,
        .{
            .drafter_block_size = slot.drafter_block_size,
            .dflash_enabled = sp.use_dflash,
            .dflash = if (sp.use_dflash) slot.dflash else null,
            // The dflash-resolved block rides the shared drafter_block_size.
            .dflash_block_size = slot.drafter_block_size,
            // Use the resolved thinking mode and normalize the M5/block-16
            // calibration to this machine's effective assistant width.
            .mtp_enabled = sp.use_head_mtp,
            .mtp = if (sp.use_head_mtp) slot.mtp else null,
            // The model's head before this request's opt-out (`entry.mtp` already ANDs `--no-mtp`).
            .model_has_mtp = slot.mtp != null,
            .mtp_depth = slot.mtp_depth,
            .lookup_prompt = slot.full_prompt,
            .ctx = slot.ctx,
            // Regular path: skip the lazy preforward so cache.step lands at
            // exactly prompt_len with t1 NOT in cache. Generator.next's
            // transition shim sync-forwards [t1] on the first decode call.
            // DFlash/MTP init paths already skip preforward unconditionally.
            .skip_lazy_preforward = !sp.use_head_mtp and !sp.use_dflash,
            .drafter_enabled = sp.use_drafter_rounds,
            .ssm_checkpoint_stride = cp_stride,
            .ssm_checkpoint_max = cp_max,
            .ssm_checkpoint_pos_offset = hot_matched,
            // The encoded rows start at the first block the restore does not cover: the splice
            // resumes at the placeholder rows the restored prefix holds of them.
            .vision_rows_before = if (slot.vision_embeddings != null) sp.vision_consumed - sp.vision_skipped else 0,
            // The width the admission guard billed for this request; the forward can never run wider.
            .pinned_prefill_chunk = req_prefill_chunk,
            .dflash_ctx_restored = dflash_pass,
            .mtp_cache_restored = mtp_pass,
            // Abandoned-prefill abort: the conn thread sets slot.cancelled
            // when the client disconnects; the job checks it before each
            // chunk so a ghost 40K prefill stops within one chunk.
            .cancel_flag = &slot.cancelled,
            // Salvage sink: on abort the job moves its captured SSM
            // stride checkpoints here (they die with it otherwise) so the
            // cancelled-prefill commit can restore hybrids too.
            .cancelled_checkpoint_sink = &slot.cancelled_prefill,
            .prefill_computed = &slot.prefill_computed,
            .prefill_progress_abs = if (watch_prefill) &slot.prefill_progress.processed else null,
            .prefill_progress_ms = if (watch_prefill) &slot.prefill_progress.elapsed_ms else null,
            .prefill_wake = if (slot.return_progress) .{ .ctx = slot, .call = prefillProgressWake } else null,
            .write_through_hook = if (write_through_on)
                .{ .ctx = &sp.write_through, .call = prefillWriteThroughCb }
            else
                null,
            .width_priced = pricing != null,
            // The pricing above is process-wide, so it is not the arch gate.
            .adaptive_chunk_width = slot_admission.adaptiveChunkWidthFor(sch.services.admission, sp.width.cfg),
        },
    );
}

/// The width a chunk beside a decoding request is capped at: the one the load fixed (0 = the chunk keeps its own).
fn interleaveCap(sch: *Scheduler, slot: *const Slot) usize {
    const cfg = slot.model.config orelse return 0;
    if (cfg.interleave_prefill_chunk == 0 or !prefillInterleaveEnabled()) return 0;
    return if (hasActiveDecoders(sch)) cfg.interleave_prefill_chunk else 0;
}

/// One chunk of the prefix; the last one forwards the final span too and hands the slot its Generator.
fn prefillChunk(sch: *Scheduler, slot: *Slot, sp: *SlotPrefill) !PrefillStep {
    const job = &sp.job.?;
    const pricing = sp.pricing();
    // Priced here, not as the last chunk ended: what ran since (other requests' ticks, and their prefills' rows) has
    // allocated, and a narrower width follows from what is left as much as a wider one is confirmed against it.
    if (pricing) |p| {
        try job.repriceWidth(p);
        job.confirmWiden(p);
    }
    const pos_before = job.pos;
    const stepped = try job.step(interleaveCap(sch, slot));
    const ran_chunk = job.pos > pos_before;
    if (stepped == .more or sched_policy.yieldBeforePrefillFinish(prefillInterleaveEnabled(), ran_chunk, hasActiveDecoders(sch))) {
        sp.chunks_seen += 1;
        // Refresh the snapshot at the chunk boundary: the prefill row's token
        // counts, its growing KV and every decode row's age move between chunks,
        // and inside a long prefill this is the only point that republishes them.
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        if (comptime @import("builtin").is_test) if (sch.cancel_after_chunks_for_test) |n| {
            if (sp.chunks_seen == n) slot.cancelled.store(true, .release);
        };
        publishLiveKvResidency(sch);
        return .more;
    }
    var gen = try job.finish();
    job.deinit();
    sp.job = null;
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const hot_matched = sp.hot_matched;
    const cp_stride = sp.cp_stride;
    slot.cache.ring_marks = &.{};
    slot.ring_cps.keepCompleteMarks(&slot.cache);
    gen.timeout_ns = slot.timeout_ns;
    gen.work_epoch = sch.work_epoch;

    slot.legacy_gen = gen;
    sched.armThoughtPoint(slot, &slot.legacy_gen.?, sp.write_through_on and cp_stride > 0);
    armThoughtPoint(slot, &slot.legacy_gen.?, cp_stride > 0);
    armDecodeEndPoint(slot, &slot.legacy_gen.?, cp_stride > 0);
    publishHandoverToken(slot, &slot.legacy_gen.?);
    // A long reply compacts the ring past the prompt end, where the next turn diverges.
    if (slot.model.prefix_cache != null and slot.ring_cps.prompt_end == null) {
        slot.ring_cps.prompt_end = slot.cache.ringCheckpoint(slot.full_prompt.len, xfm_ptr.s) catch |err| blk: {
            log.warn("[hot-cache] ring checkpoint failed: {s}; the entry restores at its end only\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
    }
    // The last chunks' transient is freed AFTER the loop's own per-chunk clear, so it
    // parks in MLX's pool up to the cap and the first decode tick allocates on top of
    // it. Returned once here, at the handover — long-context gate only.
    if (slot.legacy_gen) |*g| g.clearPoolBeforeDecode();
    // The conn thread's `cached_tokens` counted against `xfm.cache` (legacy
    // global cache) which the slot doesn't use. The slot's `cached_tokens`
    // is the hot-cache match (or 0 if the hot cache missed / isn't
    // configured) — those are the only tokens actually present in slot.cache
    // before this turn's prefill. With this override, slot.prompt_tokens
    // reports the full prompt length: gen.prompt_tokens (= prefill_tokens.len)
    // covers the un-cached tail, and `hot_matched` covers the restored prefix.
    slot.cached_tokens = hot_matched;
    recordKeptRestore(slot);
    slot.prompt_tokens = gen.prompt_tokens + slot.cached_tokens;
    slot.state = .decoding;
    if (hot_matched == 0) {
        const cold_pos = if (slot.moe_seq_offset > 0) slot.moe_seq_offset else slot.cache.step;
        _ = restore_dump.dumpRestoreIfEnabled(&slot.cache, slot.ssm_entries, xfm_ptr.s, .{
            .kind = "cold",
            .pos = cold_pos,
            .source = "cold",
        });
    }
    return .done;
}

/// Advances the live-token gauge by what each slot generated since it was last published. The gauge is the sum of
/// those steps, so a request's end (counted into the totals on another thread, at another time) never moves it.
/// Called on the inference thread only, over every slot that may have generated since the last call.
pub fn publishLiveTokens(metrics: ?*metrics_mod.Metrics, slots: anytype) void {
    const m = metrics orelse return;
    var step: u64 = 0;
    for (slots) |s| {
        step += s.completion_tokens -| s.live_published;
        s.live_published = @max(s.live_published, s.completion_tokens);
    }
    if (step > 0) m.generation_tokens_live.set(m.generation_tokens_live.load() + step);
}

/// The cleanup drain's request counts and the last of the drained slots' tokens: a reply cut by a stop sequence
/// enters the totals here, and the loop may park next, so the gauge follows now.
fn recordDrained(metrics: ?*metrics_mod.Metrics, drained: anytype) void {
    for (drained) |s| slot_outcome.recordSlotCleanup(metrics, s);
    publishLiveTokens(metrics, drained);
}

pub fn slotOnEngine(s: *Slot) bool {
    return arch_handle.onEngine(s.model.handle, s.model.config);
}

pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;
    sch.beginTickJoined();
    defer sch.publishTickJoined();
    defer for (active) |s| if (s.legacy_gen) |*g| {
        g.epoch_moved = false;
    };
    return decodeTickRows(sch, active);
}

/// `runDecodeTick` for rows of a tick that is already running (the planner's, over the rows it has left).
pub fn decodeTickRows(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;

    // Publish the live-token gauge after the whole tick (all decode work + any finishSlot calls) on every
    // return path: O(active), never per token. Finished slots are excluded, so the last slot's completion
    // drives the gauge to the total (live == total at rest).
    defer publishLiveTokens(sch.metrics, active);

    // Contention discipline for the spec cost model's kv term: it learns
    // from realized round times, and contention only ever ADDS time. Rather
    // than try to correct for it, a busy server simply stops sampling.
    for (active) |s| {
        if (s.legacy_gen) |*g| g.enterEpoch(sch.work_epoch);
        if (s.legacy_gen) |*g| g.spec_cost_solo = active.len == 1;
    }

    // A planner's round, a head detached and a group's forward are their model's work: each side's slots are a tick
    // of their own, in that side's turn. No latch outlives the tick, whatever its exit.
    arch_handle.perSide(*Slot, active, slotOnEngine, sch, runSideTick) catch |e| return mlx.settledError(e);
    try mlx.checkLatch();
}

/// One tick of the slots of one side: models on MLX (`own` false), or on the engine's own stream.
fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {
    // MLX's command buffers are a model on MLX's; the engine commits its own.
    const buffers: ?mlx.DecodeBuffers = if (own) null else .begin();
    defer if (buffers) |b| b.end();

    // The slots the planner's tick did not take: the regular path's.
    var active = all;
    if (Planner.enabled()) {
        for (all) |slot| if (slot.legacy_gen) |*gen| {
            gen.mtp_planner_width = null;
            gen.mtp_planner_probe = false;
            gen.mtp_planner_recovering = false;
            slot.planner_plain_transition = false;
            slot.planner_force_plain = false;
        };
        active = all[mtp_tick.runPlannerTicks(sch, all)..];
        // A slot the planner owns and did not take decodes plain this tick, not in a round of its own.
        for (active) |slot| if (slot.legacy_gen) |*gen| {
            if (gen.mtp_planner_owned) slot.planner_force_plain = true;
        };
        if (active.len == 0) return;
    }
    defer if (Planner.enabled()) for (active) |slot| {
        slot.planner_force_plain = false;
        if (slot.legacy_gen) |*gen| gen.mtp_planner_pending = false;
    };

    // Phase 3 gate: at len==1, route to legacy single-slot path. Bit-identical
    // to pre-Phase-2 behavior including PLD/drafter speculative decoding.
    // Phase A7 test hook: `SUSHI_FORCE_BATCHED=1` bypasses the gate so the
    // byte-equivalence test can run the batched kernel at active.len==1 and
    // assert it matches the single-slot path token-for-token.
    if (active.len == 1 and !sch.force_batched) {
        tickUnit(active[0..1], runSingleDecodeTick(sch, active[0]), "[scheduler] a row");
        return;
    }

    // active.len >= 2 (or force_batched at len==1): split into batchable +
    // non-batchable. Batchable slots share one `forwardBatchedDecode` call.
    // Non-batchable (slots running PLD/drafter or grammar-constrained) fall
    // back to legacy single-slot decode this tick.
    //
    // Plan 05 Phase D: batched decode requires all participating slots to
    // share a transformer. We partition `batchable` by `slot.model` and
    // emit one batched call per model. The non-batchable bucket doesn't
    // care — each slot runs against its own `slot.model.handle`.
    var batchable_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var batchable_n: usize = 0;
    var mtp_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var mtp_n: usize = 0;
    var rows_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var rows_n: usize = 0;
    for (active) |s| {
        const why = sch.batchVerdict(s);
        switch (sched_policy.bucketOf(why, sched.tickClass(s), .{ .batch = batchable_n, .mtp = mtp_n, .rows = rows_n })) {
            .batch => {
                batchable_buf[batchable_n] = s;
                batchable_n += 1;
            },
            .mtp => {
                mtp_buf[mtp_n] = s;
                mtp_n += 1;
            },
            .rows => {
                rows_buf[rows_n] = s;
                rows_n += 1;
            },
            .serial => {
                // legacy single-slot for spec / grammar / overflow
                slot_admission.noteSerial(sch, s, why);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a serial row");
            },
        }
    }
    // A crowded MTP group (measured past 3 slots on the 27B) beats its sub-grouped verify
    // rounds with ONE plain batched tick; those slots keep their head resumable by
    // capturing the hidden the tick forwards (`mtp_plain_tick`).
    var mtp_group_n: usize = 0;
    {
        sched_policy.sortByModel(*Slot, mtp_buf[0..mtp_n]);
        var i: usize = 0;
        while (i < mtp_n) {
            const j = sched_policy.modelRunEnd(*Slot, mtp_buf[0..mtp_n], i);
            if (sched_policy.crowdFits(j - i, mtp_tick.mtpCrowdThresholdFor(mtp_buf[i]), batchable_n) and !mtp_tick.anyPenalised(mtp_buf[i..j])) {
                for (mtp_buf[i..j]) |slot| {
                    const gen = &slot.legacy_gen.?;
                    gen.mtpDetachHead(slot.allocator, true) catch |e| {
                        slot.markError(mlx.settledErrorName(e));
                        continue;
                    };
                    gen.mtp_group_cap = 0;
                    slot.mtp_plain_tick = true;
                    batchable_buf[batchable_n] = slot;
                    batchable_n += 1;
                }
            } else {
                for (mtp_buf[i..j]) |slot| {
                    mtp_buf[mtp_group_n] = slot;
                    mtp_group_n += 1;
                }
            }
            i = j;
        }
    }
    mtp_tick.runMtpGroups(sch, mtp_buf[0..mtp_group_n]);
    // A DFlash2 GLM slot in company decodes as a plain row of the grouped tick (a row for another
    // request beats a draft row, glm5-arch#concurrency); alone it drafts.
    for (rows_buf[0..rows_n]) |slot| {
        if (sched.rowsInCompany(slot, rows_buf[0..rows_n], batchable_buf[0..batchable_n]) and batchable_n < batchable_buf.len) {
            batchable_buf[batchable_n] = slot;
            batchable_n += 1;
        } else tickUnit((&slot)[0..1], runSingleDecodeTick(sch, slot), "[scheduler] a row");
    }
    if (batchable_n == 0) return;

    // Group batchable slots by model pointer (in-place partition by sort).
    // The order of slots within a model doesn't matter for batched decode;
    // we only need contiguous runs per model.
    sched_policy.sortByModel(*Slot, batchable_buf[0..batchable_n]);

    var start: usize = 0;
    while (start < batchable_n) {
        const end = sched_policy.modelRunEnd(*Slot, batchable_buf[0..batchable_n], start);
        var group = batchable_buf[start..end];
        const row_cap = sched_policy.rowsKept(group.len, group[0].facts.row_cap);
        if (group.len > row_cap) {
            for (group[row_cap..]) |s| {
                slot_admission.noteSerial(sch, s, .row_cap);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the group's cap");
            }
            group = group[0..row_cap];
        }
        // One predicate for both halves of the pad-waste change: the kv-length rule and the sort.
        const gate_batch_kv_len = group[0].facts.long_ctx;
        // Per-row attention reads each slot's own cache: nothing pads.
        const pads = group[0].facts.pads_batch;
        // Cap the group by padding waste: the batched kernel pads every slot's
        // KV to the longest in the group, so one long-context stream would make
        // its short neighbours build a tensor orders of magnitude bigger than
        // they need. Sort ascending by kv_len and let `batchedKvKeepCount` say
        // how many still fit; the tail decodes serially this tick.
        if (pads and group.len >= 2) {
            var kv_lens: [32]u32 = undefined;
            const keep = slot_admission.padWasteKeepCount(group, gate_batch_kv_len, &kv_lens);
            if (keep < group.len) {
                if (!kv_skew_split_logged) {
                    kv_skew_split_logged = true;
                    log.info("[batched] pad-waste cap: kept {d} of {d} slots (waste {d:.2}x, kv_len {d}..{d}), rest serial\n", .{
                        keep,
                        group.len,
                        sched_policy.batchedPadWaste(kv_lens[0..group.len]),
                        kv_lens[0],
                        kv_lens[group.len - 1],
                    });
                }
                for (group[keep..]) |s| {
                    slot_admission.noteSerial(sch, s, .pad_waste);
                    tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the pad-waste cap");
                }
                group = group[0..keep];
            }
        }
        // Honor force_batched even when only one slot is batchable so the
        // test hook actually exercises forwardBatchedDecode at N=1.
        if (group.len >= 2 or (sch.force_batched and group.len == 1)) {
            tickUnit(group, runBatchedDecodeTick(sch, group), "[batched] a joined group");
        } else if (group.len == 1) {
            tickUnit(group, runSingleDecodeTick(sch, group[0]), "[scheduler] a row");
        }
        start = end;
    }
}


/// The decode time charged to the slot between two of its publishes (`decode_ns` moves when a tick it sat in ends),
/// for the planner's stats line: what the loop ran between its ticks (a prefill chunk, a restore) is not in it, and no
/// clock is reset by hand. It prices nothing: the planner reads a round's own measured cost.
fn plannerOutputClock(slot: *Slot, gen: *Generator) void {
    const gap_ns = slot.decode_ns -| slot.mtp_publish_decode_ns;
    slot.mtp_publish_decode_ns = slot.decode_ns;
    if (!Planner.enabled() or !gen.mtp_planner_owned) return;
    gen.mtp_planner_max_gap_ms = @max(gen.mtp_planner_max_gap_ms, @as(f32, @floatFromInt(gap_ns)) / std.time.ns_per_ms);
}

pub fn publishSpeculativeBlock(sch: *Scheduler, slot: *Slot, gen: *Generator, tokens: []const u32) void {
    if (publishBlockTokens(slot, gen, tokens)) |reason| slot_outcome.finishSlot(sch, slot, reason);
}

/// Publishes `tokens` one by one; the result is the reason the block ended the slot, null when it did not.
fn publishBlockTokens(slot: *Slot, gen: *Generator, tokens: []const u32) ?[]const u8 {
    // Ahead of the block: a reader handed any of its tokens already sees where the payload starts.
    if (gen.takeConstraintSpan()) |span| slot.publishConstraintSpan(span.token_index, span.byte_offset);
    if (gen.mtp != null and tokens.len > 0) {
        plannerOutputClock(slot, gen);
    }
    // The Generator has already committed the whole block internally. Publish
    // it incrementally so streaming, cancellation, EOS and usage all observe
    // the same per-token boundary. The generator-side cap guarantees max_tokens
    // cannot land before the returned block ends.
    for (tokens, 0..) |t, i| {
        if (slot.cancelled.load(.acquire)) {
            if (gen.mtp != null) log.debug("[mtp-publish] cancelled after round: discarded={d}\n", .{tokens.len - i});
            return null;
        }
        if (gen.rowStop(t)) {
            slot.stop_path = "spec";
            return "stop";
        }
        slot.pushToken(t);
        slot.incCompletionTokens();
        if (t != 0) slot.was_pad_only = false;
        if (slot.completion_tokens >= slot.max_tokens) return "length";
    }
    std.debug.assert(slot.completion_tokens == gen.completion_tokens);
    return null;
}

/// Every single-slot decode tick funnels through here, so a decode-time MLX failure is
/// attributed to the slot whose forward raised it instead of the next request's prefill.
/// The repetition-loop guard every decode tick runs first. True = the slot was finished here.
pub fn loopGuardTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    if (!sch.in_hosted_tick) slot.hosted_needs_toplevel = false;
    // Stop a runaway repetition loop before generating more. Some models
    // collapse after a large/confusing tool result into spamming
    // one short cycle — e.g. the thinking opener — forever;
    // with no repeat penalty by default and a generous max_tokens, nothing else
    // halts it until the cap. Checked here, before this tick's step, so it
    // covers the regular, PLD, and drafter paths uniformly.
    const loop_guard_start = gen.loopGuardStart();
    if (slot_outcome.loopStopDecisionTracked(&gen.loop_guard, gen.generated_ids.items, loop_guard_start)) |relative_stop| {
        if (gen.hasPrePayloadConstraint()) {
            switch (try gen.forceConstraintTransition(slot.allocator)) {
                .committed => |boundary| {
                    slot.pushToken(boundary);
                    slot.incCompletionTokens();
                    std.debug.assert(slot.completion_tokens == gen.completion_tokens);
                    if (boundary != 0) slot.was_pad_only = false;
                    log.warn("[grammar] reasoning boundary forced after repetition loop at {d} generated tokens req={d}\n", .{ gen.generated_ids.items.len - 1, slot.request_id });
                    return true;
                },
                .activated => return true,
                // The completion cap won the race with recovery: fall through
                // to the ordinary loop-stop cut.
                .refused => {},
            }
        }
        if (try closeThoughtOnLoop(sch, slot, gen)) return true;
        var stop = relative_stop;
        stop.trim_start += loop_guard_start;
        // Never cut silently: the 2026-07-14 php.html post-mortem took log
        // archaeology because this guard left no trace of having fired. The
        // tier and the trim point are logged too — five cuts in a row is a
        // different diagnosis from one, and the trim is what breaks the chain.
        log.warn("[loop-stop] degenerate tail loop cut after {d} generated tokens (finish_reason={s} details={s} tier={s} trim_start={d}) req={d}\n", .{
            gen.generated_ids.items.len, stop.finish_reason, stop.finish_details,
            @tagName(stop.tier),         stop.trim_start,
            slot.request_id,
        });
        slot.finish_details = stop.finish_details;
        if (slot_outcome.loopTrimEnabled()) slot.loop_trim_start = stop.trim_start;
        slot_outcome.finishSlot(sch, slot, stop.finish_reason);
        return true;
    }
    return thinkBoundTick(sch, slot, gen);
}

pub const LoopAction = enum { cut, close_thought };

/// A loop convicted INSIDE an open think block is recoverable once per request: the
/// bound's early-stop line and closer are committed and the model answers. Anything else
/// (answer-side loop, a second loop, no room before `max_tokens`) keeps the ordinary cut.
pub fn loopRecoveryAction(tb: *mtp_plan.ThinkBound, ids: []const u32, completion_tokens: u32, max_tokens: u32, recovered: bool) LoopAction {
    tb.observe(ids);
    if (recovered or tb.fired or !tb.in_think) return .cut;
    if (!generate_mod.forcedBoundaryCanContinue(completion_tokens, max_tokens, tb.forced.len + 1)) return .cut;
    return .close_thought;
}

/// The thought a loop was convicted in is closed instead of the turn ending. The closing line
/// is built here, not at request start: a request carrying a `think_bound` is refused DFlash2.
/// True = the slot's tick is spent.
fn closeThoughtOnLoop(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    var lazy: ?mtp_plan.ThinkBound = null;
    defer if (lazy) |b| slot.allocator.free(b.forced);
    const tb: *mtp_plan.ThinkBound = gen.sampling.think_bound orelse blk: {
        const tok = slot.model.tokenizer orelse return false;
        lazy = sch.services.thinking.closeBound(slot.allocator, slot.model, tok, slot.full_prompt, slot.enable_thinking) orelse return false;
        break :blk &lazy.?;
    };
    if (loopRecoveryAction(tb, gen.generated_ids.items, gen.completion_tokens, gen.max_tokens, gen.think_closed_by_loop) == .cut) return false;
    if (sch.in_hosted_tick) {
        // Defer forced-token thought close to the next top-level tick so `commitForcedTokens` never runs a
        // multi-token `beginWide()` forward while another execution is suspended.
        slot.hosted_needs_toplevel = true;
        return true;
    }
    log.warn("[loop-recover] repetition loop inside the thought at {d} generated tokens; closing it req={d}\n", .{ gen.generated_ids.items.len, slot.request_id });
    tb.fired = true;
    gen.think_closed_by_loop = true;
    _ = try commitThoughtClose(sch, slot, gen, tb.forced);
    return true;
}

/// A thinking budget at its limit: commit the early-stop line and the closer
/// through the model this tick; an MTP or drafter-round slot goes back to speculating, any other spec mode
/// decodes the answer regular (`spec_disable_reason = .think_bound`). True = the slot's tick is spent.
fn thinkBoundTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    const tb = gen.sampling.think_bound orelse return false;
    tb.observe(gen.generated_ids.items);
    if (!tb.due()) return false;
    if (sch.in_hosted_tick) {
        slot.hosted_needs_toplevel = true;
        return true;
    }
    tb.fired = true;
    if (!generate_mod.forcedBoundaryCanContinue(gen.completion_tokens, gen.max_tokens, tb.forced.len + 1)) {
        log.warn("[think-bound] budget {d} reached with no room to close the thought (max_tokens {d}) req={d}\n", .{ tb.budget, gen.max_tokens, slot.request_id });
        return false;
    }
    if (!try commitThoughtClose(sch, slot, gen, tb.forced)) {
        log.info("[think-bound] reasoning budget {d} reached at {d} generated tokens; thought closed req={d}\n", .{ tb.budget, gen.generated_ids.items.len, slot.request_id });
    }
    return true;
}

/// Commits `forced` (early-stop line, closer, separator) through the model and decodes the rest
/// regular. True = the slot finished on the way.
fn commitThoughtClose(sch: *Scheduler, slot: *Slot, gen: *Generator, forced: []const u32) !bool {
    const r = try gen.commitForcedTokens(slot.allocator, forced);
    defer slot.allocator.free(r.emitted);
    for (r.emitted) |t| pushForcedToken(slot, t);
    std.debug.assert(slot.completion_tokens == gen.completion_tokens);
    if (r.stopped) {
        slot_outcome.finishSlot(sch, slot, gen.finish_reason);
        return true;
    }
    if (gen.drafter_on) switch (try gen.drafterResumeAfterForced(slot.allocator)) {
        .resumed => |closer| {
            pushForcedToken(slot, closer);
            std.debug.assert(slot.completion_tokens == gen.completion_tokens);
            return false;
        },
        .stopped => {
            slot_outcome.finishSlot(sch, slot, gen.finish_reason);
            return true;
        },
        .refused => {},
    } else if (try gen.mtpResumeAfterForced(slot.allocator)) return false;
    gen.spec_disabled_runtime = true;
    gen.spec_disable_reason = .think_bound;
    return false;
}

fn pushForcedToken(slot: *Slot, t: u32) void {
    slot.pushToken(t);
    slot.incCompletionTokens();
    if (t != 0) slot.was_pad_only = false;
}

/// The request shape that takes a thought point: admission bills the state from this answer, the arming acts on it.
fn thoughtPointWanted(slot: *const Slot, checkpoints_on: bool) bool {
    if (!checkpoints_on or !slot.has_tools or !slot.enable_thinking) return false;
    if (slot.full_prompt.len < kv_disk_cache.MIN_PERSIST_TOKENS) return false;
    return switch (slot.facts.thought_point) {
        .off => false,
        .always => true,
        .with_mtp => slot.enable_mtp,
    };
}

/// Qwen over MTP and GLM over DFlash2 keep a recurrent state that restores only at a saved point, and a thinking request
/// with tools is re-rendered with its thought: the state right behind the generated `</think>` (on GLM the pool position
/// at or below it) is a restore point the next prompt shares (docs/engine-prefix-cache.md#thought-points).
fn armThoughtPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    if (!thoughtPointWanted(slot, checkpoints_on)) return;
    const grid: u32 = sched.thoughtGrid(slot, gen) orelse if (gen.mtp != null and !gen.drafter_on and slot.ssm_entries != null)
        1
    else
        return;
    const tok = slot.model.tokenizer orelse return;
    const open = tok.specialTokenId("<think>") orelse return;
    const close = tok.specialTokenId("</think>") orelse return;
    if (std.mem.indexOfScalar(u32, slot.full_prompt[slot.full_prompt.len - 2 ..], open) == null) return;
    gen.thought_point = .{ .closer = close, .grid = grid, .min_tokens = mtp_plan.thought_point_min_tokens, .base = slot.full_prompt.len };
}

/// A request whose MTP head drafts for a recurrent trunk ends its reply on a restore point the next turn shares
/// (docs/engine-prefix-cache.md#decode-end-points).
fn armDecodeEndPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    if (!checkpoints_on or slot.ssm_entries == null) return;
    if (gen.mtp_cache == null or gen.drafter_on or gen.dflash != null) return;
    gen.end_point_armed = true;
}

/// At a natural finish the slot's state stands right behind its reply, which the next prompt repeats: it becomes the
/// entry's newest restore point. Null when the request armed none.
fn takeDecodeEndPoint(slot: *Slot, gen: *Generator) ?mtp_plan.EndPoint {
    if (!gen.end_point_armed) return null;
    const stop = gen.stop_token orelse return .not_eos;
    if (slot.cancelled.load(.acquire) or !generate_mod.isEosId(stop, slot.eos_token_ids)) return .not_eos;
    const generated = gen.generated_ids.items;
    if (generated.len == 0) return .not_eos;
    if (!replyReRendered(slot, generated)) return .edges;
    // The template writes `<|im_end|>` after the reply: only that stop is the next prompt's token at the point.
    const im_end = if (slot.model.tokenizer) |tok| tok.specialTokenId("<|im_end|>") else null;
    return gen.handOverEndPoint(slot.full_prompt.len + generated.len, if (im_end == stop) stop else null);
}

/// Does the next prompt repeat `generated` token for token? Read off the edges the template trims.
fn replyReRendered(slot: *Slot, generated: []const u32) bool {
    const tok = slot.model.tokenizer orelse return false;
    const a = slot.allocator;
    const first = tok.decode(a, generated[0..1]) catch return false;
    defer a.free(first);
    const last = tok.decode(a, generated[generated.len - 1 ..]) catch return false;
    defer a.free(last);
    var answer: ?[]u8 = null;
    defer if (answer) |t| a.free(t);
    if (tok.specialTokenId("</think>")) |close| if (std.mem.indexOfScalar(u32, generated, close)) |at| {
        if (at < 2) return false;
        const tail = tok.decode(a, generated[at - 2 .. at]) catch return false;
        defer a.free(tail);
        if (!mtp_plan.thoughtEdgesSurvive(.newline_before_closer, first, tail)) return false;
        answer = tok.decode(a, generated[at + 1 .. @min(at + 3, generated.len)]) catch return false;
    };
    return mtp_plan.replyEdgesSurvive(first, answer, last);
}

/// A thought the next prompt would re-render differently is no restore point: its state is dropped before the commit.
fn settleThoughtPoint(slot: *Slot, gen: *Generator) void {
    const tp = gen.thought_point orelse return;
    if (tp.state != .taken) return;
    const tok = slot.model.tokenizer orelse return gen.dropThoughtPoint();
    const generated = gen.generated_ids.items;
    const end = std.mem.indexOfScalar(u32, generated, tp.closer) orelse return gen.dropThoughtPoint();
    if (end < 2) return gen.dropThoughtPoint();
    const first = tok.decode(slot.allocator, generated[0..1]) catch return gen.dropThoughtPoint();
    defer slot.allocator.free(first);
    const tail = tok.decode(slot.allocator, generated[end - 2 .. end]) catch return gen.dropThoughtPoint();
    defer slot.allocator.free(tail);
    const style: mtp_plan.CloserStyle = if (gen.native_dflash) .bare_closer else .newline_before_closer;
    if (!mtp_plan.thoughtEdgesSurvive(style, first, tail)) {
        log.info("[prefix] no thought restore point: the template re-renders the thought's edges\n", .{});
        gen.dropThoughtPoint();
    }
}

fn thinkBoundFired(gen: *const Generator) bool {
    if (gen.think_closed_by_loop) return true;
    const tb = gen.sampling.think_bound orelse return false;
    return tb.fired;
}

/// A fired bound decodes plain unless an MTP head or a block drafter resumed behind it (DFlash2 still decodes plain).
pub fn thinkBoundForcesPlain(gen: *const Generator) bool {
    return thinkBoundFired(gen) and (gen.spec_disable_reason == .think_bound or (gen.mtp == null and !gen.drafter_on));
}

/// Drafts a thinking bound lets the slot's next MTP round carry, so it accepts no further than serial decode
/// closes the thought: null = unbounded, 0 = the room's last token runs plain. `observe` first.
pub fn thinkBoundDraftLimit(gen: *const Generator) ?u32 {
    const room = (gen.sampling.think_bound orelse return null).room() orelse return null;
    return mtp_plan.mtpDraftCapForRoom(room) orelse 0;
}

/// A solo or grouped MTP round keeps the tighter of its own cap and the thought room, or runs the
/// last room token serial.
pub fn capMtpRoundToThinkBound(gen: *Generator) void {
    const limit = thinkBoundDraftLimit(gen) orelse return;
    if (limit == 0) {
        gen.mtp_serial_left = 1;
    } else gen.mtp_group_cap = if (gen.mtp_group_cap > 0) @min(gen.mtp_group_cap, limit) else limit;
}

/// Drive one Generator step (regular / DFlash / MTP) and push emitted
/// tokens into the slot's output ring. Mirrors the existing
/// `StreamingTokenStream` adapter contract: 0..N tokens per call, with EOS
/// stopping the slot but NOT being emitted.
pub fn runSingleDecodeTick(sch: *Scheduler, slot: *Slot) !void {
    return runSingleTick(sch, slot, .run);
}

/// Whether a single-slot tick runs the per-tick guards (`loopGuardTick`), or finds them run for this tick already.
const Guards = enum { run, done };

fn runSingleTick(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    runSingleDecodeTickInner(sch, slot, guards) catch |e| switch (e) {
        // A reasoning-protocol dead end is this request's failure; the tick
        // error path would fail every active slot.
        error.NoValidProtocolToken, error.InvalidProtocolTransition, error.InvalidProtocolPayload => {
            log.err("[grammar] reasoning protocol failed ({s}); failing this request only req={d}\n", .{ @errorName(e), slot.request_id });
            slot.markError(@errorName(e));
        },
        else => inner_err = e,
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] decode aborted: MLX failure mid-generation ({s}) — failing this request, the server keeps serving req={d}\n", .{ @errorName(mlx_err), slot.request_id });
        slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runSingleDecodeTickInner(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const gen = if (slot.legacy_gen) |*g| g else {
        slot.markError("no_generator");
        return;
    };

    if (guards == .run and try loopGuardTick(sch, slot, gen)) return;
    if (Planner.enabled() and slot.planner_force_plain) {
        gen.mtp_hidden_stale = true;
    }
    if (slot.model.handle) |h| try arch_state.releaseGroup(arch_handle.trunk(h), &slot.ctx);

    // NOTE: no `!gen.spec_disabled_runtime` short-circuit here — the
    // generators handle the disabled fallback internally.
    const tick_mode: sched_policy.SpecTickMode = if ((Planner.enabled() and slot.planner_force_plain) or thinkBoundForcesPlain(gen)) .regular else sched_policy.specTickMode(
        slot.enable_mtp,
        gen.mtp != null or gen.drafter_on,
        slot.enable_drafter,
        gen.dflash != null,
    );
    if (tick_mode == .mtp and gen.drafter_on) {
        const result = try gen.nextDrafterRound(slot.allocator);
        if (result == null) {
            slot_outcome.finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        sched.afterSpecBlock(slot, gen, result.?.tokens);
        return;
    }
    if (tick_mode == .mtp) {
        gen.mtp_group_cap = 0;
        capMtpRoundToThinkBound(gen);
        const result = try gen.nextMtp(slot.allocator);
        if (result == null) {
            slot_outcome.finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    if (tick_mode == .dflash) {
        const result = try gen.nextDflash(slot.allocator);
        if (result == null) {
            slot_outcome.finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    // Regular path. A request that never armed MTP teaches the round-cost table what a plain
    // serial token costs; `observeSerialTick` owns the drop rules and `serialCellWanted`.
    const tick_on = generate_mod.tickUbenchArmed();
    var tick_sw = if (tick_on) io_util.Stopwatch.init(sch.io) else undefined;
    const tok_opt = try gen.next(slot.allocator);
    const next_ns: u64 = if (tick_on) tick_sw.read() else 0;
    if (tok_opt == null) {
        slot_outcome.finishSlot(sch, slot, gen.finish_reason);
        return;
    }
    gen.observeSerialTick();
    if (Planner.enabled()) {
        if (slot.planner_force_plain) gen.mtp_planner_plain_ticks += 1;
        plannerOutputClock(slot, gen);
    }
    const t = tok_opt.?;
    // Publish the reasoning→payload boundary (if this is the token that
    // carries it) BEFORE the token itself, so a streaming reader handed token
    // i already sees its span.
    if (gen.takeConstraintSpan()) |span| {
        slot.publishConstraintSpan(span.token_index, span.byte_offset);
    }
    slot.pushToken(t);
    if (t != 0) slot.was_pad_only = false;
    slot.setCompletionTokens(gen.completion_tokens);
    if (tick_on) {
        const rest_ns = tick_sw.read() - next_ns;
        log.info("[tick-ubench] sched next={d:.3} ms rest={d:.3} ms\n", .{
            @as(f64, @floatFromInt(next_ns)) / 1e6,
            @as(f64, @floatFromInt(rest_ns)) / 1e6,
        });
    }
}

test "DFlash cache payload is committed only when it spans the trunk prefix" {
    try testing.expect(dflashContextCoversPrefix(128, 128));
    try testing.expect(!dflashContextCoversPrefix(96, 128));
}

test "firstMediaPlaceholder finds every dynamic media kind and ignores disabled ids" {
    const tokens = [_]u32{ 0, 11, 22, 33, 44 };
    try testing.expectEqual(@as(?usize, 2), firstMediaPlaceholder(true, &tokens, 22, 0));
    try testing.expectEqual(@as(?usize, 4), firstMediaPlaceholder(true, &tokens, 0, 44));
    try testing.expectEqual(@as(?usize, 2), firstMediaPlaceholder(true, &tokens, 22, 44));
    try testing.expect(firstMediaPlaceholder(true, &tokens, 0, 0) == null);
}

test "cancelled-prefill commit length: floor, clamp, and zero" {
    // A cancelled prefill only pays its way into the LRU once the forwarded
    // prefix is past the chat-template-prologue class (~dozens of tokens);
    // below the floor the entry is pollution, not saved work.
    try testing.expect(cancelledPrefillCommitLen(0, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(1, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(255, 1000) == null);
    try testing.expectEqual(@as(?usize, 256), cancelledPrefillCommitLen(256, 1000));
    try testing.expectEqual(@as(?usize, 300), cancelledPrefillCommitLen(300, 1000));
    // cache.step can never exceed the prompt (restore clamps to matched and
    // chunks stop at the tail); clamp defensively anyway so a bad step can
    // never key tokens the KV does not hold.
    try testing.expectEqual(@as(?usize, 1000), cancelledPrefillCommitLen(5000, 1000));
    // A short prompt is not worth an entry at any step.
    try testing.expect(cancelledPrefillCommitLen(50, 50) == null);
}

test "a decode-phase cancel that never passed the cull commits at the cleanup drain, once" {
    const Hook = struct {
        var commits: usize = 0;
        fn commit(_: *Scheduler, _: *Slot) void {
            commits += 1;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.committed_at_cull = false;
    Hook.commits = 0;
    commitCancelledAtCleanup(&sch, &slot, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
    slot.committed_at_cull = true;
    commitCancelledAtCleanup(&sch, &slot, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
}

test "releaseRequestState on an already-ended slot leaves the ledger's parked line untouched" {
    const ledger_mod = @import("ledger.zig");
    var led: ledger_mod.Ledger = .{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 128 * 1024);

    var cfg: ModelConfig = .{};
    cfg.static_ledger = &led;

    var model: model_registry_mod.LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();

    // Already-ended slot (`ledger == null`, no checkout, no resident request state) cleaned up while another
    // request owns the model's live state (so `parkedBytes(model) == 0`): must not zero `.parked`.
    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.ledger = null;
    slot.request = null;

    releaseRequestState(&slot, "slot cleanup");
    try testing.expectEqual(@as(u64, 128 * 1024), led.of(.parked));

    // When a slot with `ledger == null` actually releases a checked-out prefix-cache entry, `.parked` IS updated.
    const hc = &model.prefix_cache.?;
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 64 * 1024,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    prefix_cache_mod.HotPrefixCache.beginCheckout(&hc.entries.items[0], @intFromPtr(&slot), .whole);
    releaseRequestState(&slot, "slot cleanup");
    try testing.expectEqual(@as(u64, 64 * 1024), led.of(.parked));
}

test "a cancelled prefill with no Generator commits its forwarded prefix, pad-only flag or not" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.metrics = null;
    sch.current_model = null;
    sch.digest_mu = .init;
    var model: model_registry_mod.LoadedModel = undefined;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();
    model.handle = null;
    model.config = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var no_ssm: [0]SSMCacheEntry = .{};
    const Case = struct { forwarded: usize, hybrid: bool, committed: bool };
    for ([_]Case{
        .{ .forwarded = 400, .hybrid = false, .committed = true },
        .{ .forwarded = 400, .hybrid = true, .committed = false },
        .{ .forwarded = prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS - 1, .hybrid = false, .committed = false },
    }) |c| {
        const before = model.prefix_cache.?.entries.items.len;
        var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
        slot.bindCtxForTest();
        slot.model = &model;
        slot.error_code = null;
        slot.legacy_gen = null;
        slot.request = null;
        slot.cancelled_prefill = .{ .forwarded = c.forwarded };
        slot.ssm_entries = if (c.hybrid) &no_ssm else null;
        slot.full_prompt = &tokens;
        slot.media_chain = &.{};
        slot.vision_key = 0;
        slot.media_start = null;
        slot.has_tools = false;
        slot.cache_key = 0;
        slot.was_pad_only = true;
        slot.cache = try KVCache.init(testing.allocator, 2);
        defer slot.cache.deinit();
        try prefix_cache_mod.testFillCache(&slot.cache, s, 2, 600);
        commitSlotIfApplicable(&sch, &slot);
        try testing.expectEqual(before + @intFromBool(c.committed), model.prefix_cache.?.entries.items.len);
        if (c.committed) try testing.expectEqual(c.forwarded, model.prefix_cache.?.entries.items[before].tokens.len);
    }
}

test "a spec cache handed to Generator init is out of the caller's errdefer reach, so a cancelled init frees it once" {
    const Owned = struct {
        frees: *u32,
        fn deinit(self: *@This()) void {
            self.frees.* += 1;
        }
    };
    const Run = struct {
        fn run(held: *?Owned) !void {
            errdefer if (held.*) |*o| o.deinit();
            var adopted = takeOwned(Owned, held).?;
            errdefer adopted.deinit();
            return error.Cancelled;
        }
    };
    var frees: u32 = 0;
    var held: ?Owned = .{ .frees = &frees };
    try testing.expectError(error.Cancelled, Run.run(&held));
    try testing.expectEqual(@as(u32, 1), frees);
}

/// Per-slot follow-up to a batched forward: `record` moves the id ledger, `publish` samples and streams.
const BatchedTickAction = struct { record: bool, publish: bool };

fn batchedTickAction(cancelled: bool) BatchedTickAction {
    // The KV row is already written, so the ledger records it even when cancelled.
    return .{ .record = true, .publish = !cancelled };
}

/// Batched decode kernel for >=2 active slots. All slots must have already
/// done a non-spec prefill (`skip_lazy_preforward = true`) so cache.step is
/// at prompt_len with `next_token_id` carrying t1. We forward those N tokens
/// in one kernel pass, sample per-slot, push the OLD next_token_id (= the
/// token we just committed to cache via the forward), and load the new
/// sampled id back into next_token_id.
const Planner = @import("mtp_group_planner.zig");
const mtp_plan = @import("mtp_plan.zig");
const prefill_plan = @import("prefill_plan.zig");
const sampler = @import("sampler.zig");

/// One joined tick of `active`. A group the filter leaves narrower than its arch's joined width ticks its one
/// survivor as a single row, outside the batched turn.
pub fn runBatchedDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (try runJoinedRows(sch, active)) |alone| {
        tickUnit((&alone)[0..1], runSingleTick(sch, alone, .done), "[batched] a row its group left alone");
    }
}

fn runJoinedRows(sch: *Scheduler, active: []*Slot) !?*Slot {
    const turn = arch_handle.turnFor(active[0].model.handle, active[0].model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    var alone: ?*Slot = null;
    if (runBatchedDecodeTickInner(sch, active)) |row| alone = row else |e| inner_err = e;
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] batched decode aborted: MLX failure ({s}) — failing all {d} slots in the group\n", .{ @errorName(mlx_err), active.len });
        for (active) |s| s.markError(@errorName(mlx_err));
        return null;
    };
    if (inner_err) |e| return e;
    return alone;
}

/// Count the pending token once, immediately before forwarding it. Sampling and
/// planner preflight must not count it: a slot may change decode paths between ticks.
fn batchEntryStops(gen: *Generator) !bool {
    return gen.checkStop();
}

/// The slots a plain batched tick forwards, in `live`: each past the per-tick guards every decode
/// path runs (loop stop, thinking budget), drained of its pipeline state, the ones that finish
/// or spend their tick left out.
pub fn batchedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    return try entryStopRows(sch, live[0..drained], &pads);
}

/// The first half of `batchedTickRows`: the guards and the drain, the rows that end there left out.
fn drainTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    var live_n: usize = 0;
    for (active) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else {
            slot.markError("no_generator");
            continue;
        };
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (gen.pending != null) {
            const emitted = gen.drainPipelineForBatch(slot.allocator) catch |err| {
                slot.markError(mlx.settledErrorName(err));
                continue;
            };
            if (emitted) |tok| {
                slot.pushToken(tok);
                if (Planner.enabled() and gen.mtp_planner_owned) {
                    gen.mtp_planner_plain_ticks += 1;
                    plannerOutputClock(slot, gen);
                }
                if (tok != 0) slot.was_pad_only = false;
                slot.setCompletionTokens(gen.completion_tokens);
                if (gen.rowStop(gen.next_token_id)) {
                    slot.stop_path = "batch";
                    slot_outcome.finishSlot(sch, slot, "stop");
                    continue;
                }
                if (slot.completion_tokens >= slot.max_tokens) {
                    slot_outcome.finishSlot(sch, slot, "length");
                    continue;
                }
            } else {
                // checkStop fired on the pipelined lookahead (EOS / pad-run
                // / max_tokens / timeout); nothing to emit.
                slot.setCompletionTokens(gen.completion_tokens);
                slot.stop_path = "batch";
                slot_outcome.finishSlot(sch, slot, gen.finish_reason);
                continue;
            }
        }
        live[live_n] = slot;
        live_n += 1;
    }
    return live_n;
}

/// The second half of `batchedTickRows`: a drain sampled a NEW pending token, which needs the same accounting as a
/// token carried from a previous batch. Compacts `rows` to the ones that go on; `pads` takes each one's pad run from
/// before its count, so a row that then ticks alone can be counted again by its own path.
fn entryStopRows(sch: *Scheduler, rows: []*Slot, pads: []u32) !usize {
    var kept: usize = 0;
    for (rows) |slot| {
        const gen = &slot.legacy_gen.?;
        const pad = gen.consecutive_pad;
        if (try batchEntryStops(gen)) {
            slot.setCompletionTokens(gen.completion_tokens);
            slot.stop_path = "batch";
            slot_outcome.finishSlot(sch, slot, gen.finish_reason);
            continue;
        }
        rows[kept] = slot;
        pads[kept] = pad;
        kept += 1;
    }
    return kept;
}

const JoinedRows = union(enum) { none, alone: *Slot, joined: usize };

/// The rows of a joined tick of `active` after the filter, in `live`, against the narrowest forward the arch runs
/// (`width_min`, one or two): a row left alone ticks as a single slot, which runs the guards and counts its pending
/// token itself, so this leaves neither of them run.
fn joinedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot, width_min: usize) !JoinedRows {
    std.debug.assert(width_min >= 1 and width_min <= 2);
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const kept = if (drained >= width_min) try entryStopRows(sch, live[0..drained], &pads) else drained;
    if (kept >= width_min) return .{ .joined = kept };
    if (kept == 0) return .none;
    if (drained >= width_min) live[0].legacy_gen.?.consecutive_pad = pads[0];
    return .{ .alone = live[0] };
}

/// A GDN group with a slot that has no recurrent state yet cannot merge: it decodes serially this
/// tick (skipping would advance nothing, so a group that never becomes ready would spin). Decided
/// before `batchedTickRows` so a slot's pending token is stop-checked on exactly one path.
fn serialFallback(sch: *Scheduler, xfm: *const Trunk, active: []*Slot, comptime serial: anytype) !bool {
    const all_ready = for (active) |s| {
        const gen = if (s.legacy_gen) |*g| g else continue;
        if (!sched.readyToBatch(xfm, &gen.ctx)) break false;
    } else true;
    if (all_ready) return false;
    for (active) |s| try serial(sch, s);
    return true;
}

fn runBatchedDecodeTickInner(sch: *Scheduler, active: []*Slot) !?*Slot {
    const N = active.len;
    if (N == 0) return null;
    const allocator = sch.allocator;

    // Phase D: all batched slots must share the same model — the caller
    // (`runDecodeTick`) partitions by `slot.model` before dispatching here.
    // The first slot's transformer is authoritative; debug-assert the rest
    // match to surface partitioning bugs early.
    const xfm_ptr: *Trunk = arch_handle.trunk(active[0].model.handle.?);
    if (std.debug.runtime_safety) {
        for (active) |s| std.debug.assert(arch_handle.trunk(s.model.handle.?) == xfm_ptr);
    }

    if (try serialFallback(sch, xfm_ptr, active, runSingleDecodeTick)) return null;

    const observe_plain = Planner.enabled() and sched.plannerObservesPlainRows(xfm_ptr) and N <= Planner.MAX_ROWS;
    var price_watch = io_util.Stopwatch.init(active[0].io);
    var price_key: group_cost_mod.GroupShape = .{};
    var price_clean = observe_plain;
    if (observe_plain) {
        const zeros: [Planner.MAX_ROWS]u8 = @splat(0);
        price_key = mtp_tick.plannerShape(active, zeros[0..N]);
        xfm_ptr.spec.cost_trace = .{ .active = true };
        for (active) |slot| {
            const gen = &slot.legacy_gen.?;
            if (gen.pending != null or slot.planner_plain_transition or slot.mtp_plain_tick or gen.epoch_moved) price_clean = false;
        }
    }
    defer if (observe_plain) {
        xfm_ptr.spec.cost_trace.active = false;
    };

    // Legacy→batched transition: a slot arriving from a legacy single-slot
    // tick (or fresh from prefill) carries lazy pipeline state — a lookahead
    // token ALREADY FORWARDED into its KV cache plus `pending.logits` for
    // the position after it. Consume that state via `drainPipelineForBatch`
    // (emit the lookahead, sample the new next_token_id from the pending
    // logits). Dropping it and re-forwarding `next_token_id` — the pre-fix
    // behavior — appended a duplicate cache position and re-emitted an
    // already-emitted token, corrupting any stream whose slot joined a
    // batch mid-generation (tests/test_batched_transition.sh). Slots that
    // finish during the drain are excluded from the batch.
    if (N > sched_policy.MAX_BATCH_GROUP) return error.BatchGroupTooWide;
    var live_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    const live = live_buf[0..N];
    // The width the arch's joined forward runs is its own: a group the filter leaves narrower ticks its row alone.
    const tick_rows = try joinedTickRows(sch, active, live, if (sch.force_batched) 1 else sched.joinedRowsMin(xfm_ptr));
    const live_n = switch (tick_rows) {
        .none => return null,
        .alone => |slot| return slot,
        .joined => |n| n,
    };
    var batch = live[0..live_n];

    // Build inputs.
    var next_tokens_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const next_tokens = next_tokens_buf[0..live_n];
    var ctxs_buf: [sched_policy.MAX_BATCH_GROUP]*ForwardCtx = undefined;
    const ctxs = ctxs_buf[0..live_n];
    var rope_offsets_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const rope_offsets = rope_offsets_buf[0..live_n];

    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        next_tokens[i] = gen.next_token_id;
        ctxs[i] = &gen.ctx;
    }

    // The arch names the kernel the group takes; a slot that has not prefilled yet carries no recurrent state to
    // merge, so that tick stays serial rather than merging a wrong width.
    const arm_ready = sched.batchArm(xfm_ptr, ctxs);
    // Position source is per PATH: a GDN trunk positions from the slot's `moe_seq_offset` -- `KVCache.step` only
    // advances on layer 0, which is a linear layer there, so it reads 0 forever and every batched token was
    // roped at position 0.
    for (batch, 0..) |slot, i| rope_offsets[i] = @intCast(if (arm_ready != null and arm_ready.?.moe_positions) slot.moe_seq_offset else slot.cache.step);
    var want_hidden = false;
    for (batch) |slot| {
        want_hidden = want_hidden or slot.mtp_plain_tick;
        if (Planner.enabled() and slot.legacy_gen.?.mtp_planner_owned) {
            const gen = &slot.legacy_gen.?;
            if (slot.mtp_plain_tick) gen.mtp_planner_prime_ticks += 1 else {
                gen.mtp_hidden_stale = true;
                gen.mtp_planner_plain_ticks += 1;
            }
        }
    }
    var hidden_rows: ?[]mlx.mlx_array = null;
    defer if (hidden_rows) |rows| {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        allocator.free(rows);
    };
    const arm = arm_ready orelse return error.NoBatchedKernel;
    sch.noteJoinedForward(batch.len);
    const logits_arr = try sched.batchedForward(sch, allocator, xfm_ptr, &batch, next_tokens, ctxs, rope_offsets, arm, if (want_hidden) &hidden_rows else null);
    defer {
        for (logits_arr) |a| _ = mlx.mlx_array_free(a);
        allocator.free(logits_arr);
    }
    if (hidden_rows) |rows| {
        for (batch, 0..) |slot, i| {
            if (!slot.mtp_plain_tick) continue;
            slot.mtp_plain_tick = false;
            const gen = &slot.legacy_gen.?;
            if (gen.has_last_hidden) _ = mlx.mlx_array_free(gen.last_hidden);
            gen.last_hidden = rows[i];
            rows[i] = mlx.mlx_array_new();
            gen.has_last_hidden = true;
            if (Planner.enabled()) gen.mtp_hidden_stale = false;
        }
    }
    for (batch) |slot| slot.mtp_plain_tick = false;
    // The batched forward advances only its scratch offset; each slot's own
    // position moves here so a slot leaving the batch resumes serial from
    // the right place (qwen4's QSA reads it for kv length + tail rule).
    if (arm.advances_offset) {
        for (batch) |slot| slot.moe_seq_offset += 1;
    }

    // `gen.sampling`, not `slot.sampling`: the Generator's copy passed
    // the initWithOptions chokepoint and carries the model's
    // reserved-token suppression mask; the slot's copy is the raw
    // request params.
    var sample_params: [sched_policy.MAX_BATCH_GROUP]sampler.SamplingParams = undefined;
    var sample_rows: [sched_policy.MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var sample_ids: [sched_policy.MAX_BATCH_GROUP]i32 = undefined;
    std.debug.assert(batch.len == logits_arr.len);
    std.debug.assert(batch.len <= sample_params.len);
    {
        var gens: [sched_policy.MAX_BATCH_GROUP]*generate_mod.Generator = undefined;
        for (batch, 0..) |slot, i| {
            gens[i] = &slot.legacy_gen.?;
            sample_params[i] = slot.legacy_gen.?.sampling;
            sample_rows[i] = logits_arr[i];
        }
        // An arch that plans its samples draws each row through its own request's root; every other load samples the
        // rows as one batch.
        const planned = try sched.sampleJoinedRows(xfm_ptr, gens[0..batch.len], sample_rows[0..batch.len], sample_params[0..batch.len], sample_ids[0..batch.len]);
        if (!planned and batch.len > 0) {
            try sampler.sampleRows(sample_ids[0..batch.len], sample_rows[0..batch.len], sample_params[0..batch.len], xfm_ptr.s);
        }
        for (batch, 0..) |slot, i| slot.legacy_gen.?.sampling.draw = sample_params[i].draw;
    }

    // Sample per slot, emit prev id, set new next_token_id.
    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        const act = batchedTickAction(slot.cancelled.load(.acquire));
        const sampled: ?i32 = if (act.publish) sample_ids[i] else null;

        const emit = gen.next_token_id;
        gen.generated_ids.append(slot.allocator, emit) catch |err| {
            slot.markError(@errorName(err));
            continue;
        };
        gen.advanceStep(1);
        // The tick forwarded `emit` and nothing past it: the trunk stands right behind the committed tokens.
        if (gen.end_point_armed) gen.trunk_stands_at = gen.ctx.moe_seq_offset.*;
        if (emit != 0) slot.was_pad_only = false;
        const val = sampled orelse continue;
        gen.next_token_id = @intCast(val);
        if (Planner.enabled()) plannerOutputClock(slot, gen);

        slot.pushToken(emit);
        slot.setCompletionTokens(gen.completion_tokens);

        // The sampled token is on the host, not forwarded: an end of turn stops the row where its reply ends.
        if (gen.rowStop(gen.next_token_id)) {
            slot.stop_path = "batch";
            slot_outcome.finishSlot(sch, slot, "stop");
            continue;
        }
        if (slot.completion_tokens >= slot.max_tokens) {
            slot_outcome.finishSlot(sch, slot, "length");
            continue;
        }
    }
    if (price_clean and live_n == N) {
        for (batch) |slot| {
            if (slot.state != .decoding or slot.cancelled.load(.acquire)) return null;
        }
        price_key.attention = xfm_ptr.spec.cost_trace.attention;
        price_key.moe = xfm_ptr.spec.cost_trace.moe;
        const emitted: [Planner.MAX_ROWS]u32 = @splat(1);
        const ms = @as(f32, @floatFromInt(price_watch.read())) / std.time.ns_per_ms;
        _ = xfm_ptr.spec.mtp_group_cost.observeShape(price_key, ms, emitted[0..N], .round);
    }
    for (batch) |slot| slot.legacy_gen.?.epoch_moved = false;
    return null;
}

const testing = std.testing;
pub const expectError = @import("test_expect.zig").expectError;

test "a live MTP slot never ticks regular, an unarmed one always does" {
    try testing.expectEqual(sched_policy.SpecTickMode.mtp, sched_policy.specTickMode(true, true, false, false));
    try testing.expectEqual(sched_policy.SpecTickMode.regular, sched_policy.specTickMode(true, false, false, false));
}

test "a saved SSD-cache setting makes the re-arm check due at once, a declined tier otherwise waits its minute" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.queue_cond = .init;
    sch.rearm_forced = .init(false);
    sch.tiers_declined = .init(1);
    sch.rearm_sw = io_util.Stopwatch.init(testing.io);
    sch.rearm_wait_ns = sched_policy.REARM_PROBE_NS;
    try testing.expect(!rearmCheckDue(&sch));
    sch.requestDiskRearm();
    try testing.expect(rearmCheckDue(&sch));
    sch.rearm_forced.store(false, .release);
    sch.tiers_declined.store(0, .release);
    sch.rearm_wait_ns = 0;
    try testing.expect(!rearmCheckDue(&sch));
}

test "complete keeps a slot in decoding until its pass is out, so admission never misses it" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = try model_mod.parseConfigFromJson(allocator, @embedFile("fixtures/glm5_config.json"));
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    _ = sch.pending.orderedRemove(0);
    try sch.decoding.append(allocator, slot);
    _ = slot.in_pass.fetchAdd(1, .acq_rel);
    const visible = blk: {
        const t = try std.Thread.spawn(.{}, Scheduler.complete, .{ &sch, slot });
        defer {
            sch.leavePass(slot);
            t.join();
        }
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "complete to wait for the slot's pass" };
        while (sch.pass_waiters.load(.acquire) == 0) try waiting.tick();
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        break :blk sch.decoding.items.len + @intFromBool(sch.cleanup_head != null);
    };
    try testing.expectEqual(@as(usize, 1), visible);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expect(sch.cleanup_head == slot and sch.cleanup_tail == slot and slot.cleanup_next == null);
}

test "the live-token gauge adds each slot's new tokens once, whatever the slot's end does around it" {
    var m = metrics_mod.Metrics.init();
    var a = slot_outcome.OutcomeStub{ .completion_tokens = 10 };
    var b = slot_outcome.OutcomeStub{ .completion_tokens = 20 };
    var active = [_]*slot_outcome.OutcomeStub{ &a, &b };
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 30), m.generation_tokens_live.load());
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 30), m.generation_tokens_live.load());
    a.completion_tokens = 15;
    a.finished = true;
    b.error_code = "OutOfMemory";
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 35), m.generation_tokens_live.load());
}

test "the live-token gauge equals the total at rest after a reply that ended on a stop sequence" {
    var m = metrics_mod.Metrics.init();
    var other = slot_outcome.OutcomeStub{ .completion_tokens = 40 };
    var stopped = slot_outcome.OutcomeStub{ .completion_tokens = 900 };
    var active = [_]*slot_outcome.OutcomeStub{ &stopped, &other };
    publishLiveTokens(&m, active[0..]);
    // The stream's stop sequence cancels the slot; the tick's cull drops it uncounted.
    stopped.stop_hit.store(true, .release);
    stopped.complete();
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 940), m.generation_tokens_live.load());
    // The drain counts it as a success while `other` still decodes.
    recordDrained(&m, &[_]*slot_outcome.OutcomeStub{&stopped});
    try testing.expectEqual(@as(u64, 900), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 940), m.generation_tokens_live.load());
}

test "the live-token gauge never loses the tokens of a request cancelled or failed mid-decode" {
    var m = metrics_mod.Metrics.init();
    var gone = slot_outcome.OutcomeStub{ .completion_tokens = 300 };
    var broke = slot_outcome.OutcomeStub{ .completion_tokens = 50 };
    var other = slot_outcome.OutcomeStub{ .completion_tokens = 40 };
    var active = [_]*slot_outcome.OutcomeStub{ &gone, &broke, &other };
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 390), m.generation_tokens_live.load());
    gone.complete();
    broke.error_code = "OutOfMemory";
    recordDrained(&m, &[_]*slot_outcome.OutcomeStub{ &gone, &broke });
    try testing.expectEqual(@as(u64, 390), m.generation_tokens_live.load());
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 350), m.generation_tokens_unfinished_total.load());
}

pub fn expectOutcomes(m: *const metrics_mod.Metrics, success: u64, cancelled: u64, failed: u64, rejected: u64) !void {
    try testing.expectEqual(success, m.requests_success_total.load());
    try testing.expectEqual(cancelled, m.requests_cancelled_total.load());
    try testing.expectEqual(failed, m.requests_failed_total.load());
    try testing.expectEqual(rejected, m.requests_rejected_total.load());
}

test "writeThroughSpanReached: a sub-chunk warm turn never persists inside the prefill" {
    const chunk: u32 = 1024;
    // Warm turn: a restored 32k prefix plus a 31-token instruction tail.
    try testing.expect(!writeThroughSpanReached(31, chunk));
    try testing.expect(!writeThroughSpanReached(0, chunk));
    try testing.expect(!writeThroughSpanReached(1023, chunk));
    try testing.expect(writeThroughSpanReached(1024, chunk));
    try testing.expect(writeThroughSpanReached(4096, chunk));
    try testing.expect(writeThroughSpanReached(65_665, chunk));
    try testing.expect(writeThroughSpanReached(4096, 4096));
    try testing.expect(!writeThroughSpanReached(4095, 4096));
}

test "prefix-cache commit declines a pad-only generation, never a zero-token one" {
    // Bar: a zero-token answer still commits; only an all-pad generation is declined.
    try testing.expect(!commitDeclinesPadOnly(0, true));
    try testing.expect(!commitDeclinesPadOnly(0, false));
    try testing.expect(commitDeclinesPadOnly(3, true));
    try testing.expect(!commitDeclinesPadOnly(3, false));
}

test "a speculative block ending on EOS records the stop token and leaves it out of the count" {
    var gen: Generator = undefined;
    gen.mtp = null;
    gen.sampling = .{};
    gen.completion_tokens = 0;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    defer slot.out_buf.deinit(testing.allocator);
    slot.handover_token = null;
    slot.cancelled = .init(false);
    var eos = [_]u32{ 248046, 248044 };
    slot.eos_token_ids = &eos;
    slot.completion_tokens = 0;
    slot.max_tokens = 100;
    slot.was_pad_only = true;
    slot.stop_path = "";
    gen.eos_token_ids = &eos;
    gen.stop_token = null;
    slot.legacy_gen = gen;
    const g = &slot.legacy_gen.?;

    const reason = publishBlockTokens(&slot, g, &.{ 1510, 248046 }) orelse return error.TestExpectedFinish;
    try testing.expectEqualStrings("stop", reason);
    try testing.expectEqual(@as(?u32, 248046), slot.stopToken());
    try testing.expectEqualStrings("spec", slot.stop_path);
    try testing.expectEqual(@as(u32, 1), slot.completion_tokens);
    try testing.expectEqualSlices(u32, &.{1510}, slot.out_buf.items);

    // A block that runs out of tokens without an EOS or the cap names no stop token.
    g.stop_token = null;
    slot.completion_tokens = 1;
    g.completion_tokens = 3;
    try testing.expect(publishBlockTokens(&slot, g, &.{ 5, 6 }) == null);
    try testing.expectEqual(@as(?u32, null), slot.stopToken());
}

test "the planner's publish gap is the decode time charged to the slot between two publishes, whatever ran between its ticks" {
    var gen: Generator = undefined;
    gen.mtp_planner_owned = true;
    gen.mtp_planner_max_gap_ms = 0;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.decode_ns = 0;
    plannerOutputClock(&slot, &gen);
    slot.decode_ns += 40 * std.time.ns_per_ms;
    plannerOutputClock(&slot, &gen);
    try testing.expectEqual(@as(f32, 40), gen.mtp_planner_max_gap_ms);
    // No tick of the slot's ended since: a second publish reads nothing, however long the loop spent elsewhere.
    plannerOutputClock(&slot, &gen);
    slot.decode_ns += 10 * std.time.ns_per_ms;
    plannerOutputClock(&slot, &gen);
    try testing.expectEqual(@as(f32, 40), gen.mtp_planner_max_gap_ms);
}

test "complete waits out an inference pass that still holds the slot" {
    // The pass reads handler-owned sampling state (`think_bound`) until it drops
    // `in_pass`; returning earlier lets the handler free what the pass still reads.
    const io = std.testing.io;
    var sch = Scheduler.initForTest(io, testing.allocator);
    var slot = Slot.initForTest(io, testing.allocator, testSlotModel());
    slot.in_pass = .init(1);
    const Pass = struct {
        sch: *Scheduler,
        slot: *Slot,
        read_done: std.atomic.Value(bool) = .init(false),
        fn run(p: *@This()) void {
            // A wait that times out still drops the pass, with `read_done` false, which the test reads.
            var waiting: @import("test_wait.zig").Bounded = .{ .what = "complete to wait for the slot's pass" };
            const met = while (p.sch.pass_waiters.load(.acquire) == 0) waiting.tick() catch break false else true;
            p.read_done.store(met, .release);
            p.sch.leavePass(p.slot);
        }
    };
    var pass: Pass = .{ .sch = &sch, .slot = &slot };
    const t = try std.Thread.spawn(.{}, Pass.run, .{&pass});
    sch.queue_mu.lockUncancelable(io);
    waitPassesOut(&sch, &slot.in_pass);
    const done = pass.read_done.load(.acquire);
    sch.queue_mu.unlock(io);
    t.join();
    try testing.expect(done);
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));
}

test "a cancel mid batched tick keeps generated_ids level with the KV rows" {
    // Bar: kv rows == full_prompt + generated_ids even when the slot cancels mid tick.
    const prompt_len: usize = 7;
    var kv_rows = prompt_len;
    var ids: usize = 0;
    for ([_]bool{ false, false, false, true }) |cancelled| {
        kv_rows += 1;
        const act = batchedTickAction(cancelled);
        if (act.record) ids += 1;
        if (cancelled) try testing.expect(!act.publish);
    }
    try testing.expectEqual(kv_rows, prompt_len + ids);
}

test "retained position: a padded row can never take the full-accept arm" {
    // Unpadded full accept commits 1+m and keeps the trunk state the forward left.
    try testing.expect(generate_mod.Generator.mtpFullAccept(2, 2, 3));
    try testing.expectEqual(@as(u32, 3), generate_mod.Generator.mtpRetained(2));
    // Same accept count, row padded to a neighbour's width: rollback arm.
    try testing.expect(!generate_mod.Generator.mtpFullAccept(2, 2, 5));
    try testing.expectEqual(@as(u32, 3), generate_mod.Generator.mtpRetained(2));
    // Partial and zero accepts are rollback at any width.
    try testing.expect(!generate_mod.Generator.mtpFullAccept(1, 2, 3));
    try testing.expect(!generate_mod.Generator.mtpFullAccept(0, 2, 3));
    try testing.expectEqual(@as(u32, 1), generate_mod.Generator.mtpRetained(0));
}

test "single MTP slot reaches the round entry through runDecodeTick, and its refusal fails that slot alone" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("mimo2") or !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const round_cost = @import("round_cost.zig");
    var xfm = testTrunk("qwen4_exp");
    // The slot's model carries the round-cost table a load leaves it: the tick must leave it as it was.
    xfm.spec.round_cost = .{ .layout = round_cost.layoutFor(xfm.config), .folded = 3 };
    var model: model_registry_mod.LoadedModel = undefined;
    model.handle = null;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.loop_guard = .{};
    gen.drafter_on = false;
    gen.mtp_planner_owned = false;
    gen.generated_ids = .empty;
    gen.loop_guard_start = 0;
    gen.think_closed_by_loop = false;
    gen.mtp = Drafter.of("qwen4", &xfm);
    gen.mtp_cache = generate_mod.MtpCacheRef.of("mimo2", undefined);
    gen.has_last_hidden = true;
    gen.dflash = null;
    gen.done = false;
    // A forced tool call is a request a draft round cannot honour: the round entry refuses it.
    var forced = generate_mod.CallForce{ .forced = &.{1}, .call_at = 0, .closer_id = null, .phase = .answer, .last = 0 };
    gen.sampling = .{ .call_force = &forced };
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.state = .decoding;
    slot.request_id = 0;
    slot.model = &model;
    slot.legacy_gen = gen;
    slot.enable_mtp = true;
    slot.enable_drafter = false;
    slot.finished = false;
    slot.error_code = null;
    defer if (slot.error_code) |code| testing.allocator.free(code);
    slot.cancelled = std.atomic.Value(bool).init(false);
    slot.completion_tokens = 0;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.force_batched = false;
    sch.metrics = null;
    var active = [_]*Slot{&slot};
    // The tick's decode checkpoint consumes any MLX error latched before it and errors the slot instead.
    try testing.expect(!mlx.errorPending());
    try runDecodeTick(&sch, &active);
    try testing.expectEqualStrings("SpecDecodeUnsupported", slot.error_code.?);
    try testing.expectEqual(sched_policy.SlotState.errored, slot.state);
    try testing.expect(slot.legacy_gen.?.spec_cost_solo);
    try testing.expectEqual(@as(u32, 0), slot.legacy_gen.?.mtp_group_cap);
    // A refused round feeds nothing to its model's cost table.
    try testing.expectEqual(@as(u32, 3), round_cost.totalFolded(&xfm.spec.round_cost));
    try testing.expectEqual(@as(u32, 0), xfm.spec.round_cost.stored_at);
}

test "planner and batch entry count each pending punctuation token once" {
    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.eos_token_ids = &.{2};
    gen.step = 0;
    gen.max_tokens = 100;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    const tokens = [_]u32{ 0, 17, 0, 0, 17, 0, 0, 0 };
    const counts = [_]u32{ 1, 0, 1, 2, 0, 1, 2, 3 };
    for (tokens, counts, 0..) |token, expected, i| {
        gen.next_token_id = token;
        const before = gen.consecutive_pad;
        // A planner can inspect the same pending token repeatedly before dispatch.
        try testing.expect(!(try gen.checkDispatchStop()));
        try testing.expect(!(try gen.checkDispatchStop()));
        try testing.expectEqual(before, gen.consecutive_pad);
        // A slot can leave the batch for a solo/MTP tick without resetting the run.
        const stopped = if (i % 2 == 0) try batchEntryStops(&gen) else try gen.checkStop();
        try testing.expectEqual(i == tokens.len - 1, stopped);
        try testing.expectEqual(expected, gen.consecutive_pad);
        gen.step += 1;
    }
    gen.done = false;
    gen.consecutive_pad = 0;
    gen.next_token_id = 2;
    try testing.expect(try gen.checkDispatchStop());
    try testing.expectEqualStrings("stop", gen.finish_reason);
    try testing.expectEqual(@as(u32, 0), gen.consecutive_pad);
    gen.done = false;
    gen.next_token_id = 17;
    gen.step = gen.max_tokens;
    try testing.expect(try gen.checkDispatchStop());
    try testing.expectEqualStrings("length", gen.finish_reason);
}

test "a slot with no pipeline state is stop-checked before it joins a batch, EOS is never forwarded" {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);
    var gen: Generator = undefined;
    gen.generated_ids = ids;
    gen.eos_token_ids = &.{2};
    gen.next_token_id = 2;
    gen.step = 0;
    gen.max_tokens = 8;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    // A fresh DFlash2 slot: prefill sampled EOS synchronously and left no pending pipeline.
    try testing.expect(try batchEntryStops(&gen));
    try testing.expect(gen.done);
    try testing.expectEqualStrings("stop", gen.finish_reason);
    try testing.expectEqual(@as(u32, 0), gen.step);
    try testing.expectEqual(@as(usize, 0), gen.generated_ids.items.len);

    // Sampling does not account for the pending token; entry counts it once.
    gen.done = false;
    gen.next_token_id = 0;
    gen.consecutive_pad = 1;
    try testing.expect(!(try batchEntryStops(&gen)));
    try testing.expectEqual(@as(u32, 2), gen.consecutive_pad);
    try testing.expect(!gen.done);

    // A spent budget or stall ends it as the solo path does.
    gen.next_token_id = 5;
    gen.step = 8;
    try testing.expect(try batchEntryStops(&gen));
    try testing.expectEqualStrings("length", gen.finish_reason);
}

test "a slot the batched tick hands back to the serial path counts its pending pad once" {

    try test_note.needArchs(&.{"qwen4"});
    const Serial = struct {
        var calls: usize = 0;
        fn tick(_: *Scheduler, slot: *Slot) !void {
            calls += 1;
            _ = try slot.legacy_gen.?.checkStop();
        }
    };
    var xfm = testTrunk("qwen4_exp");
    xfm.config.full_attention_interval = 4;
    xfm.moe_layers = &.{};
    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.eos_token_ids = &.{2};
    gen.next_token_id = 0;
    gen.step = 0;
    gen.max_tokens = 100;
    gen.consecutive_pad = 1;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    gen.ctx.ssm_entries = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.legacy_gen = gen;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var active = [_]*Slot{&slot};

    Serial.calls = 0;
    try testing.expect(try serialFallback(&sch, &xfm, &active, Serial.tick));
    try testing.expectEqual(@as(usize, 1), Serial.calls);
    try testing.expectEqual(@as(u32, 2), slot.legacy_gen.?.consecutive_pad);
    try testing.expect(!slot.legacy_gen.?.done);

    // A group whose slots all carry state merges: nothing runs serially and nothing is counted.
    slot.legacy_gen.?.ctx.ssm_entries = &.{};
    try testing.expect(!(try serialFallback(&sch, &xfm, &active, Serial.tick)));
    try testing.expectEqual(@as(usize, 1), Serial.calls);
    try testing.expectEqual(@as(u32, 2), slot.legacy_gen.?.consecutive_pad);
}

test "firstMediaPlaceholder: a placeholder id in ORDINARY TEXT is not a media boundary" {
    // The ids are ordinary vocabulary entries, so a text-only prompt can carry
    // one (live: a pasted source file held 248056 at index 18338 of a 73k
    // prompt). A media boundary exists only where media rows do.
    const image_id: u32 = 248056;
    const text_only = [_]u32{ 7, 8, image_id, 9 };
    try testing.expectEqual(@as(?usize, null), firstMediaPlaceholder(false, &text_only, image_id, 0));
    try testing.expectEqual(@as(?usize, 2), firstMediaPlaceholder(true, &text_only, image_id, 0));
}

pub fn submitTestScheduler(allocator: std.mem.Allocator, queue_cap: u32) Scheduler {
    var sch = Scheduler.initForTest(testing.io, allocator);
    sch.kv_quant = .dense;
    sch.queue_cap = queue_cap;
    return sch;
}

test "the first request after boot carries a non-zero request_id, so the dashboard can show and cancel it" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    try testing.expect(slot.request_id != 0);
}

test "a model load or unload waits for every queued slot to be destroyed" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    const allocator = testing.allocator;
    for ([_]bool{ false, true }) |evicting| {
        var sch = submitTestScheduler(allocator, 32);
        defer sch.pending.deinit(allocator);
        defer sch.deinitCleanupQueueForTest();
        defer sch.prefilling.deinit(allocator);
        defer sch.load_queue.deinit(allocator);
        defer sch.unload_queue.deinit(allocator);
        var load: LoadRequest = undefined;
        var unload = UnloadRequest{ .entry = &model };
        for (0..17) |_| {
            const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
            sch.complete(slot);
        }
        if (evicting) try sch.load_queue.append(allocator, &load) else try sch.unload_queue.append(allocator, &unload);
        var destroyed: usize = 0;
        var model_job_after: ?usize = null;
        var batch: [16]*Slot = undefined;
        for (0..4) |_| {
            const take = takeTeardownLocked(&sch, &batch);
            for (batch[0..take.cleanup_n]) |s| s.deinit();
            destroyed += take.cleanup_n;
            if (take.load != null or take.unload != null) {
                model_job_after = destroyed;
                break;
            }
        }
        try testing.expectEqual(@as(?usize, 17), model_job_after);
    }
}

test "a per-request kv_quant override (16, \"16\", 8, 6, 4) reaches the submitted slot's cache as that scheme" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var plain = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 1 };
    var model: LoadedModel = undefined;
    model.config = &plain;
    model.handle = null;
    model.prefix_cache = null;

    const Case = struct { body: std.json.Value, want: trunk.KVQuantConfig };
    for ([_]Case{
        .{ .body = .{ .integer = 16 }, .want = trunk.KVQuantConfig.dense },
        .{ .body = .{ .string = "16" }, .want = trunk.KVQuantConfig.dense },
        .{ .body = .{ .integer = 8 }, .want = trunk.KVQuantConfig.affine(8) },
        .{ .body = .{ .integer = 6 }, .want = trunk.KVQuantConfig.affine(6) },
        .{ .body = .{ .string = "6" }, .want = trunk.KVQuantConfig.affine(6) },
        .{ .body = .{ .integer = 4 }, .want = trunk.KVQuantConfig.affine(4) },
    }) |c| {
        const override = trunk.KVQuantConfig.fromJsonValue(c.body).?;
        const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1, .kv_quant_config = override });
        try testing.expectEqual(c.want, slot.ctx.cache.config);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
}

test "an empty prompt is refused at submit, before any slot reaches the inference thread" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    const result = sch.submit(.{ .model = &model, .prompt_ids = &.{}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 4 });
    try expectError(error.EmptyPrompt, result);
    try testing.expectEqual(@as(usize, 0), sch.pending.items.len);
}

test "a submit refused before a slot exists frees the M-RoPE table it was handed" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    // The table is the slot's from the call on: no slot was made, so the refusal frees it (the test allocator sees a leak).
    const table = try allocator.alloc(i32, 3);
    try expectError(error.EmptyPrompt, sch.submit(.{ .model = &model, .prompt_ids = &.{}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 4, .mrope_pos = table, .mrope_total = 1 }));
}

test "a freed MiMo slot returns its KV to the OS, not to MLX's pool" {

    try test_note.needArchs(&.{"mimo2"});
    try mlx.requireGpu();
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    const s = mlx.gpuStream();
    const kv_bytes: usize = 64 << 20;
    var mimo = ModelConfig{ .model_type = "mimo_v2", .num_hidden_layers = 1, .has_sliding_window = true, .sliding_window = 128, .head_dim = 192 };
    var plain = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 1 };
    try testing.expect(mimo.reservesKvCapacity() and !plain.reservesKvCapacity());
    for ([_]*ModelConfig{ &mimo, &plain }) |cfg| {
        var model: LoadedModel = undefined;
        model.config = cfg;
        model.handle = null;
        model.prefix_cache = null;
        _ = mlx.mlx_clear_cache();
        const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.complete(slot);
        const done = sch.popCleanupLocked().?;
        // The reservation a long request made, as the slot's own KV buffer.
        var kv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_arange(&kv, 0, @floatFromInt(kv_bytes / 4), 1, .float32, s));
        try mlx.check(mlx.mlx_array_eval(kv));
        _ = mlx.mlx_synchronize(s);
        _ = mlx.mlx_array_free(done.cache.entries[0].keys.array);
        done.cache.entries[0].keys = mlx_pages.InPlace.adopt(kv, .paged);
        deinitSlotsReturningPool(&.{done});
        var pooled: usize = 0;
        _ = mlx.mlx_get_cache_memory(&pooled);
        if (cfg == &mimo) {
            try testing.expectEqual(@as(usize, 0), pooled);
        } else {
            try testing.expect(pooled >= kv_bytes);
        }
    }
    _ = mlx.mlx_clear_cache();
}

test "the admission pass respells a waiting prompt as its conversation's record before it is admitted, and leaves one sent as token ids, one that bypasses the cache and one run with other tools as sent; a longer spelling takes its tokens from a max_tokens that filled the context" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // One merged token for `.` and two newlines, which the model wrote apart.
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        try name.appendSlice(arena_state.allocator(), buf[0..try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf)]);
    }
    try tok.id_to_token.put(merged, name.items);
    const record = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
    const prompt = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', merged, 'd', 'o', 'n', 'e', 257, 256, 'n', 'e', 'x', 't' };

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_context = @intCast(prompt.len + 10);
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.tokenizer = &tok;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(a, 4);
    defer model.prefix_cache.?.deinit();
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);

    const base: SubmitParams = .{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const plain = try sch.submit(base);
    var p = base;
    p.keep_ids = true;
    const ids = try sch.submit(p);
    const bypass = try sch.submit(base);
    bypass.skip_prefix_cache = true;
    p = base;
    p.has_tools = true;
    const tools = try sch.submit(p);
    p = base;
    p.max_tokens = 10;
    const full = try sch.submit(p);
    const vkey = try sch.submit(base);
    vkey.vision_key = 0x1234;
    p = base;
    const mchain = [_]prefix_cache_mod.MediaSpan{.{ .start = 1, .key = 0x5678 }};
    p.media_chain = &mchain;
    const media = try sch.submit(p);
    try model.prefix_cache.?.entries.append(a, .{
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = a, .config = plain.cache.config },
        .last_used = 1,
        .quant_config = plain.cache.config,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitPendingLocked(&sch);
    var admitted: [TO_PREFILL_MAX]*Slot = undefined;
    const n_admitted = sch.prefilling.items.len;
    @memcpy(admitted[0..n_admitted], sch.prefilling.items);
    sch.queue_mu.unlock(sch.io);
    // Respelled: the record's tokens through the reply, then the prompt's own.
    try testing.expectEqual(prompt.len + 2, plain.full_prompt.len);
    try testing.expectEqual(@as(u64, prompt.len + 2), plain.prefill_progress.total.load(.acquire));
    try testing.expectEqualSlices(u32, &record, plain.full_prompt[0..record.len]);
    try testing.expectEqualSlices(u32, prompt[12..], plain.full_prompt[record.len..]);
    try testing.expectEqual(@as(u32, 1), plain.max_tokens);
    try testing.expectEqualSlices(u32, &prompt, ids.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, bypass.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, tools.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, vkey.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, media.full_prompt);
    // Its max_tokens filled the context: the two tokens the spelling adds come out of it.
    try testing.expectEqual(prompt.len + 2, full.full_prompt.len);
    try testing.expectEqual(@as(u64, prompt.len + 2), full.prefill_progress.total.load(.acquire));
    try testing.expectEqual(@as(u32, 8), full.max_tokens);

    for (admitted[0..n_admitted]) |s| endPrefillPass(&sch, s);
    for ([_]*Slot{ plain, ids, bypass, tools, full, vkey, media }) |s| sch.complete(s);
    sch.deinitCleanupQueueForTest();
}

test "shutdown cancels a slot whose prefill is running, so the prefill stops at its next chunk" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    // The inference thread's admission step, as `inferenceLoop` runs it.
    sch.queue_mu.lockUncancelable(sch.io);
    const taken = admitForPrefillLocked(&sch, slot);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    try testing.expectEqual(slot, taken);
    sch.beginShutdown();
    const cancelled = slot.cancelled.load(.acquire);
    endPrefillPass(&sch, slot);
    sch.complete(slot);
    sch.deinitCleanupQueueForTest();
    try testing.expect(cancelled);
}

test "the scheduler's phase counts are its lists: a queued request is pending alone, and a slot its prefill has just handed to decode is decoding, not both" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var slots: [7]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel()));
    try testing.expectEqual(metrics_mod.Phases{}, sch.phaseCounts());
    // Seven requests on a four-row load: three queued, one in its prefill, three decoding.
    for (slots[0..3]) |*s| try sch.pending.append(testing.allocator, s);
    try sch.prefilling.append(testing.allocator, &slots[3]);
    for (slots[4..7]) |*s| try sch.decoding.append(testing.allocator, s);
    try testing.expectEqual(metrics_mod.Phases{ .pending = 3, .prefilling = 1, .decoding = 3 }, sch.phaseCounts());
    // The pass over a slot ends after `decoding` has it: between the two it is one request.
    try sch.prefilling.append(testing.allocator, &slots[6]);
    try testing.expectEqual(metrics_mod.Phases{ .pending = 3, .prefilling = 1, .decoding = 3 }, sch.phaseCounts());
}

test "a decode tick's gauge is the rows of its widest joined forward, whoever dispatched it, and 0 for a tick that joined none" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;
    m.batched_group_size.set(2);
    // A planner's tick: a grouped head round over three rows, then its one plain row's forward.
    sch.beginTickJoined();
    sch.noteJoinedForward(3);
    sch.noteJoinedForward(1);
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 3), m.batched_group_size.load());
    sch.beginTickJoined();
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
    // A single-row dispatch is not joined: the gauge stays 0.
    m.batched_group_size.set(2);
    sch.beginTickJoined();
    sch.noteJoinedForward(1);
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
}

test "batched_group_size resets to 0 when the last decoding slots cull or a tick finds none" {
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var slots: [2]Slot = @splat(Slot.initForTest(testing.io, testing.allocator, &model));
    for (&slots, 1..) |*slot, id| {
        slot.bindCtxForTest();
        slot.io = testing.io;
        slot.request_id = id;
        slot.cancelled = .init(false);
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
        slot.finished = false;
        slot.state = .decoding;
        slot.error_code = null;
    }
    try sch.decoding.append(testing.allocator, &slots[0]);
    try sch.decoding.append(testing.allocator, &slots[1]);

    const noopCommit = struct {
        fn run(_: *Scheduler, _: *Slot) void {}
    }.run;

    // Culling one finished slot while another still decodes keeps the gauge intact.
    m.batched_group_size.set(2);
    slots[0].finished = true;
    cullDecodingWith(&sch, noopCommit);
    try testing.expectEqual(@as(usize, 1), sch.decoding.items.len);
    try testing.expectEqual(@as(u64, 2), m.batched_group_size.load());

    // Culling the last decoding slot resets batched_group_size to 0.
    slots[1].finished = true;
    cullDecodingWith(&sch, noopCommit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());

    // A tick with no active decoding slots also clears a stale gauge.
    m.batched_group_size.set(3);
    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(testing.allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;
    try testing.expect(!decodeTick(&sch, &active, &share, &model_share, &last_decode_model, null));
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
}

test "request ids are taken one by one from any thread, and a submit keeps the id its handler took" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    const Taker = struct {
        fn run(s: *Scheduler, out: *[64]u64) void {
            for (out) |*id| id.* = s.takeRequestId();
        }
    };
    var got: [4][64]u64 = undefined;
    var threads: [4]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();
    for (&threads, &got) |*t, *out| {
        t.* = try std.Thread.spawn(.{}, Taker.run, .{ &sch, out });
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    spawned = 0;
    var seen: [256]bool = @splat(false);
    for (got) |ids| for (ids) |id| {
        try testing.expect(!seen[id - first_request_id]);
        seen[id - first_request_id] = true;
    };
    try testing.expectEqual(first_request_id + 256, sch.takeRequestId());

    // A submit carrying a handler-allocated request_id keeps it; request_id == 0 takes the next sequence id.
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sub_sch = submitTestScheduler(testing.allocator, 2);
    defer sub_sch.pending.deinit(testing.allocator);
    defer sub_sch.decoding.deinit(testing.allocator);
    defer sub_sch.deinitCleanupQueueForTest();
    defer sub_sch.prefilling.deinit(testing.allocator);
    const took = sub_sch.takeRequestId();
    const s1 = try sub_sch.submit(.{ .request_id = took, .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const s2 = try sub_sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    defer {
        sub_sch.complete(s1);
        sub_sch.complete(s2);
        sub_sch.deinitCleanupQueueForTest();
    }
    try testing.expectEqual(took, s1.request_id);
    try testing.expectEqual(took + 1, s2.request_id);
}

test "publishRestoredPrefill publishes matching cached_tokens and prefill progress before chunk 0" {
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var prompt: [1024]u32 = @splat(1);
    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.io = testing.io;
    slot.request_id = 7;
    slot.full_prompt = &prompt;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    try sch.prefilling.append(testing.allocator, &slot);

    publishRestoredPrefill(&sch, &slot, 512, .hot, true);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    const row = sch.live_sessions[0];
    try testing.expectEqual(@as(u32, 512), row.cached_tokens);
    try testing.expect(row.prefill != null);
    try testing.expectEqual(@as(u32, 512), row.prefill.?.cache);
    try testing.expectEqual(@as(u32, 512), row.prefill.?.processed);
}

test "cancelSlotById cancels the slot with that id in any queue and no other" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var slots: [4]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel()));
    for (&slots, 1..) |*slot, id| {
        slot.bindCtxForTest();
        slot.io = testing.io;
        slot.request_id = id;
        slot.cancelled = .init(false);
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
    }
    try sch.pending.append(testing.allocator, &slots[0]);
    try sch.prefilling.append(testing.allocator, &slots[1]);
    try sch.decoding.append(testing.allocator, &slots[2]);
    try sch.decoding.append(testing.allocator, &slots[3]);

    try testing.expect(!sch.cancelSlotById(99));
    for (&slots) |*slot| try testing.expect(!slot.cancelled.load(.acquire));

    for ([_]u64{ 1, 2, 3 }) |id| {
        try testing.expect(sch.cancelSlotById(id));
        for (&slots) |*slot| try testing.expectEqual(slot.request_id <= id, slot.cancelled.load(.acquire));
    }
}

test "a shutdown refuses a submit that comes after its first step, and the one waiting for room" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 1);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const held = try sch.submit(params);
    var waited: anyerror!*Slot = error.NotRun;
    const waiter = try std.Thread.spawn(.{}, struct {
        fn run(s: *Scheduler, p: SubmitParams, out: *anyerror!*Slot) void {
            out.* = s.submit(p);
        }
    }.run, .{ &sch, params, &waited });
    sch.beginShutdown();
    sch.complete(held);
    waiter.join();
    try testing.expectError(error.Shutdown, waited);
    try testing.expectError(error.Shutdown, sch.submit(params));
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a shutdown asked and not yet begun admits no waiting request, takes no new one and parks the loop" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const waiting = try sch.submit(params);
    // The accept loop sees the flag up to a second later; `beginShutdown` runs only then.
    shutdown_flag.store(true, .release);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        try testing.expectEqual(@as(usize, 0), admitPendingLocked(&sch));
        try testing.expect(!hasWorkPendingLocked(&sch));
    }
    try testing.expectError(error.Shutdown, sch.submit(params));
    sch.beginShutdown();
    try testing.expect(waiting.waitNext() == .err);
    sch.complete(waiting);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a shutdown drain ends a queued request with an error, a client cancel ends it as cancelled" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const gone = try sch.submit(params);
    gone.cancel();
    try testing.expect(gone.waitNext() == .cancelled);
    const drained = try sch.submit(params);
    sch.beginShutdown();
    // The server ended it: readers see an error, never a finish reason.
    try testing.expect(drained.waitNextTimeout(0).? == .err);
    try testing.expect(drained.waitNext() == .err);
    sch.complete(drained);
    sch.complete(gone);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}


test "decode share: the default is 0.25 and reaches /props" {
    const saved = prefill_interleave_cached;
    defer prefill_interleave_cached = saved;
    prefill_interleave_cached = true;
    try testing.expectEqual(@as(f32, 0.25), prefill_decode_share);
    try testing.expectEqual(@as(f32, 0.25), prefillDecodeShare());
}

test "decode share: the kill switch disables the effective share" {
    const saved_share = prefill_decode_share;
    const saved_interleave = prefill_interleave_cached;
    defer { prefill_decode_share = saved_share; prefill_interleave_cached = saved_interleave; }
    prefill_decode_share = 0.5;
    prefill_interleave_cached = false;
    try testing.expectEqual(@as(f32, 0), prefillDecodeShare());
    prefill_interleave_cached = true;
    try testing.expectEqual(@as(f32, 0.5), prefillDecodeShare());
    try testing.expectEqual(std.math.maxInt(u64), sched_policy.decodeShareBudgetNs(std.math.maxInt(u64), 0.9));
}


test "prefill pick: the loop runs the request with the fewest units left, one its client left before any, and counts each wait" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    // Ten units, two and four at 100 rows a chunk, in the order they arrived.
    const ids: [1000]u32 = @splat(1);
    var slots: [3]*Slot = undefined;
    for (&slots, [_]usize{ 1000, 150, 400 }) |*slot, len| {
        slot.* = try sch.submit(.{ .model = &model, .prompt_ids = ids[0..len], .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = admitForPrefillLocked(&sch, slot.*);
        _ = sch.pending.orderedRemove(0);
        sch.queue_mu.unlock(sch.io);
    }
    defer for (slots) |slot| {
        endPrefillPass(&sch, slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    };
    // Before its lookup a prefill is one unit whatever its prompt: the earliest arrival runs.
    try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    for (slots) |slot| {
        slot.prefill_passed = 0;
        (try SlotPrefill.of(&sch, slot)).phase = .plan;
    }
    try testing.expectEqual(slots[1], pickPrefillSlot(&sch).?);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 1 }, &.{ slots[0].prefill_passed, slots[1].prefill_passed, slots[2].prefill_passed });
    // What its restore covered is not left to run: the long prompt with 900 rows restored is one unit.
    slots[0].prefill.?.hot_matched = 900;
    try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    slots[0].prefill.?.hot_matched = 0;
    // With the interleave off a prefill that started runs to its end before another gets a unit.
    {
        const saved = prefill_interleave_cached;
        defer prefill_interleave_cached = saved;
        prefill_interleave_cached = false;
        try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    }
    // One not started yet runs before any that has, whatever they have left: admission waits on it.
    closePrefill(slots[2]);
    try testing.expectEqual(slots[2], pickPrefillSlot(&sch).?);
    (try SlotPrefill.of(&sch, slots[2])).phase = .plan;
    for (slots) |slot| slot.prefill_passed = 0;
    // The client of the four-unit one leaves: its connection waits on this pass, so it runs next.
    slots[2].cancelled.store(true, .release);
    try testing.expectEqual(slots[2], pickPrefillSlot(&sch).?);
    try testing.expectEqualSlices(u32, &.{ 1, 1, 0 }, &.{ slots[0].prefill_passed, slots[1].prefill_passed, slots[2].prefill_passed });
}

test "prefillPhases aborts immediately on cancel in encode, plan, and retried restore" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const dm = try allocator.create(vision_queue.DeferredMedia);
    dm.* = .{
        .allocator = allocator,
        .images = try allocator.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }}),
        .videos = try allocator.alloc(chat_mod.VideoData, 0),
        .blocks = try allocator.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 1 }}),
    };
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{ 1, 2 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .deferred_media = dm,
    });
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    _ = sch.pending.orderedRemove(0);
    const sp = try SlotPrefill.of(&sch, slot);
    slot.cancelled.store(true, .release);

    // Cancelled in .encode must return error.Cancelled immediately without starting MediaEncode (which would fail VisionEncoderNotLoaded).
    sp.phase = .encode;
    try testing.expectError(error.Cancelled, prefillPhases(&sch, slot, sp));
    try testing.expect(sp.media == null);

    // Cancelled in .plan must return error.Cancelled immediately without touching model.handle or hot cache.
    sp.phase = .plan;
    try testing.expectError(error.Cancelled, prefillPhases(&sch, slot, sp));

    // Cancelled in .restore (e.g. after QSA-gap retry) must return error.Cancelled immediately.
    sp.phase = .restore;
    try testing.expectError(error.Cancelled, prefillPhases(&sch, slot, sp));
}

test "loopUnit advances work_epoch on pre-start cancel and preserves owed decode share on mid-prefill cancel" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;
    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    // 1. Cancelled before first unit: finishSlot runs cache clear / flush, so work_epoch must move.
    const slot1 = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot1);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    defer {
        endPrefilling(&sch);
        sch.complete(slot1);
        sch.deinitCleanupQueueForTest();
    }
    slot1.cancelled.store(true, .release);
    var loop: LoopState = .{};
    defer loop.active.deinit(allocator);
    const epoch0 = sch.work_epoch;
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expect(sch.work_epoch != epoch0);

    // 2. Cancelled mid-prefill: sibling cancel preserves both loop.share and loop.paid_for == slotA;
    // cancelling slotA itself clears loop.paid_for to null.
    const slot_a = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_b = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_c = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot_a);
    _ = admitForPrefillLocked(&sch, slot_b);
    _ = admitForPrefillLocked(&sch, slot_c);
    sch.pending.clearRetainingCapacity();
    sch.queue_mu.unlock(sch.io);
    defer {
        endPrefilling(&sch);
        for ([_]*Slot{ slot_a, slot_b, slot_c }) |sl| sch.complete(sl);
        sch.deinitCleanupQueueForTest();
    }
    const makeCancelledJob = struct {
        fn init(alloc: std.mem.Allocator, sl: *Slot) Generator.PrefillJob {
            var j: Generator.PrefillJob = undefined;
            j.allocator = alloc;
            j.phase = .stepping;
            j.prompt_ids = sl.full_prompt;
            j.ids_i32 = &.{};
            j.prompt_owned = null;
            j.loop_end = 1;
            j.pos = 0;
            j.reprice_due = false;
            j.pending_widen = 0;
            j.ssm_cp_offset = 0;
            j.ssm_checkpoints = .empty;
            j.mtp_cache = null;
            j.dflash_ctx = null;
            j.dfl_out_buf = &.{};
            j.dfl_cl = .{ .ids = &.{}, .out = &.{} };
            j.options = .{ .cancel_flag = &sl.cancelled, .cancelled_checkpoint_sink = &sl.cancelled_prefill };
            return j;
        }
    }.init;
    const sp_a = try SlotPrefill.of(&sch, slot_a);
    sp_a.phase = .chunks;
    sp_a.job = makeCancelledJob(allocator, slot_a);
    const sp_b = try SlotPrefill.of(&sch, slot_b);
    sp_b.phase = .chunks;
    sp_b.job = makeCancelledJob(allocator, slot_b);

    loop.share.prefillRan(200 * std.time.ns_per_ms);
    loop.paid_for = slot_a;
    const owed_before = loop.share.unit_ns;

    // 2a. Pre-start cancel of sibling slot_c must preserve loop.paid_for == slot_a and owed share.
    slot_c.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expectEqual(@intFromPtr(slot_a), if (loop.paid_for) |p| @intFromPtr(p) else 0);

    // 2b. Mid-prefill cancel of sibling slot_b must preserve loop.paid_for == slot_a and owed share.
    slot_b.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expectEqual(@intFromPtr(slot_a), if (loop.paid_for) |p| @intFromPtr(p) else 0);

    // 2c. Mid-prefill cancel of slot_a itself must clear loop.paid_for to null (no dangling *Slot).
    slot_a.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expect(loop.paid_for == null);
}

test "pickPrefillSlot finds cancelled and unstarted slots past the candidate slice cap" {
    const allocator = testing.allocator;
    const N = sched_policy.MAX_BATCH_GROUP * 2 + 2;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, N + 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    var slots: [N]*Slot = undefined;
    for (&slots) |*slot| {
        slot.* = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = admitForPrefillLocked(&sch, slot.*);
        _ = sch.pending.orderedRemove(0);
        sch.queue_mu.unlock(sch.io);
        (try SlotPrefill.of(&sch, slot.*)).phase = .plan;
    }
    defer for (slots) |slot| {
        endPrefillPass(&sch, slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    };

    // Unstarted slot past MAX_BATCH_GROUP * 2 must still be picked first.
    closePrefill(slots[N - 1]);
    try testing.expectEqual(slots[N - 1], pickPrefillSlot(&sch).?);

    // Cancelled slot past MAX_BATCH_GROUP * 2 must beat even an unstarted slot.
    slots[N - 2].cancelled.store(true, .release);
    try testing.expectEqual(slots[N - 2], pickPrefillSlot(&sch).?);
}

test "prefillUnitsLeft does not add a phantom media unit in plan phase" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const dm = try allocator.create(vision_queue.DeferredMedia);
    dm.* = .{
        .allocator = allocator,
        .images = try allocator.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }}),
        .videos = try allocator.alloc(chat_mod.VideoData, 0),
        .blocks = try allocator.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 1 }}),
    };
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{ 1, 2, 3 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .deferred_media = dm,
    });
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    _ = sch.pending.orderedRemove(0);
    const sp = try SlotPrefill.of(&sch, slot);
    sp.phase = .encode;
    try testing.expectEqual(@as(u32, 2), prefillUnitsLeft(slot));
    sp.phase = .plan;
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(slot));
}

test "endPrefilling closes SlotPrefill before finishSlot and keeps in_pass until finishSlot returns" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    const sp = try SlotPrefill.of(&sch, slot);
    sp.observed = true;
    sp.gauge_tokens = 17;
    sp.gauge_expected = 32;
    _ = sch.inflight_prefill_tokens.fetchAdd(17, .monotonic);
    _ = sch.inflight_prefill_expected.fetchAdd(32, .monotonic);

    endPrefilling(&sch);
    try testing.expect(slot.prefill == null);
    try testing.expect(slot.finished);
    try testing.expectEqual(@as(usize, 0), sch.prefilling.items.len);
    try testing.expectEqual(@as(usize, 0), slot.in_pass.load(.acquire));
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_tokens.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_expected.load(.monotonic));
}

test "MTP handover: t1 streams at the prefill handover unless it ends the answer or nothing speculates" {
    const eos = [_]u32{ 2, 7 };
    try testing.expectEqual(@as(?u32, 42), handoverToken(true, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, false, 7, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(false, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 1, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, true, 42, &eos));
}

test "MTP handover: the first block's echo of the streamed t1 is swallowed once, anything else is published" {
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.handover_token = 42;
    try testing.expect(slot.takeHandoverEcho(42));
    try testing.expectEqual(@as(?u32, null), slot.handover_token);
    try testing.expect(!slot.takeHandoverEcho(42));
    slot.handover_token = 42;
    try testing.expect(!slot.takeHandoverEcho(43));
    try testing.expectEqual(@as(?u32, null), slot.handover_token);
}

test "an error whose name cannot be copied still ends the consumer and leaves scheduling" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.queue_mu = .init;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    defer sch.decoding.deinit(testing.allocator);
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/err-alloc";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = failing.allocator();
    slot.model = &model;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.ring_cps = .{};
    slot.restored_entry = 0;
    slot.restored_disk = null;
    slot.full_prompt = &.{};
    slot.prompt_tokens = 4;
    slot.completion_tokens = 0;
    slot.cached_tokens = 0;
    slot.request_id = 0;
    slot.max_tokens = 8;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    slot.legacy_gen = null;
    slot.request = null;
    slot.state = .decoding;
    slot.finished = false;
    slot.error_code = null;
    slot.cancelled = .init(false);
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    slot.out_idx = 0;
    try sch.decoding.append(testing.allocator, &slot);
    slot.markError("MlxFailure");
    try testing.expect(slot.waitNextTimeout(0).? == .err);
    try testing.expect(slot.waitNext() == .err);
    cullDecoding(&sch);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
}

test "publishLiveKvResidency snapshots decode and prefill rows with stable ids" {
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 999; // a stale count must not survive a publish
    sch.decoding = .empty;
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/live-test";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    // Only the fields the publish path reads: rows are value copies.
    slot.model = &model;
    slot.legacy_gen = null;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.request = null;
    slot.ring_cps = .{};
    slot.restored_entry = 0;
    slot.restored_disk = null;
    slot.full_prompt = &.{};
    slot.prompt_tokens = 1000;
    slot.completion_tokens = 7;
    slot.cached_tokens = 900;
    slot.request_id = 42;
    slot.max_tokens = 32000;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    var ptrs = [_]*Slot{&slot};
    sch.decoding.items = &ptrs;
    sch.decoding.capacity = ptrs.len;
    sch.prefilling = .empty;

    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    const d = &sch.live_sessions[0];
    try testing.expectEqualStrings("org/live-test", d.model());
    try testing.expectEqual(metrics_mod.Session.Phase.decode, d.phase);
    // Decode row: prompt_tokens + completion_tokens, the generated tail split
    // out for the dashboard's context-fill bar.
    try testing.expectEqual(@as(u32, 1007), d.context_tokens);
    try testing.expectEqual(@as(u32, 900), d.cached_tokens);
    try testing.expectEqual(@as(u32, 7), d.generated_tokens);
    try testing.expectEqual(@as(u64, 42), d.request_id);
    try testing.expectEqual(@as(u32, 32000), d.max_tokens);
    try testing.expectApproxEqAbs(@as(f64, 0), d.elapsed_seconds, 10.0);

    // An empty KV cache and no SSM entries bill EXACTLY zero — the state
    // bytes come from the slot's own arrays, never a modeled estimate.
    try testing.expectEqual(@as(u64, 0), d.state_bytes);

    // A republish (the next poll) carries the SAME request_id — the row
    // identity a per-request downstream key needs — and a non-decreasing age.
    const first_elapsed = d.elapsed_seconds;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(u64, 42), sch.live_sessions[0].request_id);
    try testing.expect(sch.live_sessions[0].elapsed_seconds >= first_elapsed);

    // Prefilling slot (not in `decoding` yet) gets its own row: two live rows.
    var prompt_ids: [64]u32 = undefined;
    slot.full_prompt = &prompt_ids;
    var pre = [_]*Slot{&slot};
    sch.prefilling.items = &pre;
    sch.prefilling.capacity = pre.len;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[0].phase);
    // The prefill row bills the FULL prompt (the decode row's `prompt_tokens`
    // only lands at prefill completion): 64 + 7.
    try testing.expectEqual(@as(u32, 71), sch.live_sessions[0].context_tokens);
    try testing.expectEqual(metrics_mod.Session.Phase.decode, sch.live_sessions[1].phase);

    // The step-5 cull republishes without the prefilling row; the slot still
    // decoding keeps only its decode row.
    sch.prefilling.items = &.{};
    sch.prefilling.capacity = 0;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    // Culling the slot empties the snapshot: a poll must never resurrect a
    // finished row.
    _ = sch.decoding.orderedRemove(0);
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);

    // Zero-when-off: with no sink the publish is a single reset — no rows.
    var ptrs2 = [_]*Slot{&slot};
    sch.decoding.items = &ptrs2;
    sch.metrics = null;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);
}

test "publishLiveKvResidency gives each prefilling slot its own prompt_progress numbers in the live rows" {
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    sch.prefilling = .empty;
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/prefill-two";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var prompts = [_][4]u32{
        .{ 7, 8, 9, 10 },
        .{ 7, 8, 9, 10 },
    };
    var slots: [2]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    for (&slots, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        slot.legacy_gen = null;
        slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
        slot.ssm_entries = null;
        slot.request = null;
        slot.ring_cps = .{};
        slot.restored_entry = 0;
        slot.restored_disk = null;
        slot.full_prompt = prompts[i][0 .. if (i == 0) 4 else 2];
        slot.prompt_tokens = 0;
        slot.completion_tokens = 0;
        slot.cached_tokens = 0;
        slot.request_id = @intCast(i + 1);
        slot.max_tokens = 8;
        slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
        slot.prefill_progress = .{};
    }
    slots[0].prefill_progress.cache.store(2, .monotonic);
    slots[0].prefill_progress.processed.store(3, .monotonic);
    slots[0].prefill_progress.elapsed_ms.store(120, .monotonic);
    slots[1].prefill_progress.processed.store(1, .monotonic);
    slots[1].prefill_progress.elapsed_ms.store(35, .monotonic);
    var ptrs = [_]*Slot{ &slots[0], &slots[1] };
    sch.prefilling.items = &ptrs;
    sch.prefilling.capacity = ptrs.len;

    // Two requests prefilling at once: each row carries its own numbers, never one shared reading.
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[0].phase);
    const first = sch.live_sessions[0].prefill.?;
    try testing.expectEqual(@as(u32, 4), first.total);
    try testing.expectEqual(@as(u64, 2), first.cache);
    try testing.expectEqual(@as(u64, 3), first.processed);
    try testing.expectEqual(@as(u64, 120), first.time_ms);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[1].phase);
    const second = sch.live_sessions[1].prefill.?;
    try testing.expectEqual(@as(u32, 2), second.total);
    try testing.expectEqual(@as(u64, 0), second.cache);
    try testing.expectEqual(@as(u64, 1), second.processed);
    try testing.expectEqual(@as(u64, 35), second.time_ms);

    // The feed renders each as its own `prefill` object, in `prompt_progress`'s shape.
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try metrics_mod.renderJson(&mm, sch.live_sessions[0..sch.live_session_count], &w.writer);
    const json = w.written();
    for ([_][]const u8{
        "\"prefill\":{\"total\":4,\"cache\":2,\"processed\":3,\"time_ms\":120}",
        "\"prefill\":{\"total\":2,\"cache\":0,\"processed\":1,\"time_ms\":35}",
    }) |member| if (std.mem.indexOf(u8, json, member) == null) {
        std.debug.print("no {s} in: {s}\n", .{ member, json });
        return error.NoPrefillMember;
    };

    // A row of another phase carries none.
    sch.prefilling.items = ptrs[0..1];
    sch.prefilling.capacity = 1;
    var dec = [_]*Slot{&slots[1]};
    sch.decoding.items = &dec;
    sch.decoding.capacity = dec.len;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expect(sch.live_sessions[0].prefill != null);
    try testing.expect(sch.live_sessions[1].prefill == null);
}

test "the live KV bill counts ring restore points and nets out a donated checkout the hot cache bills" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = null;
    sch.live_session_count = 0;
    sch.resident_live_kv_bytes = .init(999);
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/live-test";
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
    model.handle = null;
    model.config = null;
    defer model.prefix_cache.?.entries.deinit(testing.allocator);
    sch.current_model = &model;

    var cp_entries = [_]trunk.KVCacheEntry{trunk.newEmptyKVEntry()};
    var cp_keys = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&cp_keys, &[_]c_int{ 1, 1, 8, 4 }, 4, .bfloat16, s);
    cp_entries[0].keys = mlx_pages.InPlace.adopt(cp_keys, .paged);
    defer cp_entries[0].keys.deinit();
    var cp_values = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&cp_values, &[_]c_int{ 1, 1, 8, 4 }, 4, .bfloat16, s);
    cp_entries[0].values = mlx_pages.InPlace.adopt(cp_values, .paged);
    defer cp_entries[0].values.deinit();
    cp_entries[0].initialized = true;
    const cp_bytes: u64 = 2 * (8 * 4) * 2;

    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.legacy_gen = null;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.request = null;
    slot.ring_cps = .{ .fork = .{ .entries = &cp_entries, .step = 8, .allocator = testing.allocator, .config = .dense } };
    slot.full_prompt = &.{};
    slot.prompt_tokens = 8;
    slot.completion_tokens = 0;
    slot.cached_tokens = 8;
    slot.request_id = 1;
    slot.max_tokens = 16;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    slot.restored_entry = 7;
    var ptrs = [_]*Slot{&slot};
    sch.decoding = .empty;
    sch.decoding.items = &ptrs;
    sch.decoding.capacity = ptrs.len;

    // `/props` reads the bill without `--metrics`: no rows, but the bytes are published.
    publishLiveKvResidency(&sch);
    try testing.expectEqual(cp_bytes, sch.resident_live_kv_bytes.load(.monotonic));
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);

    try model.prefix_cache.?.entries.append(testing.allocator, .{
        .tokens = &.{},
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 48,
        .checkout = .{ .slot = @intFromPtr(&slot), .kind = .whole, .donated = 48 },
    });
    var mm = metrics_mod.Metrics.init();
    sch.metrics = &mm;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(cp_bytes - 48, sch.resident_live_kv_bytes.load(.monotonic));
    const row = &sch.live_sessions[0];
    try testing.expectEqual(cp_bytes, row.state_bytes);
    try testing.expectEqual(@as(u64, 7), row.entry_id);
}

test "ensureLoaded: a load refused because every other resident model is pinned leaves the registry unlocked and unpinned" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel); // an in-flight request

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;

    try testing.expectError(error.ResidentModelsCapReached, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    // The failed claim unlocked once: a second unlock would leave this free or release another thread's hold.
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);

    // A model of no served arch is refused as that before the eviction gate plans for it.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"not_a_served_arch\"}" });
    try testing.expectError(error.ArchitectureUnsupported, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.ready, resident.state);
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);
    resident.refcount.store(0, .release);
}

test "ensureLoadedFresh: a model whose load failed is tried again, not answered from the failure, and a refusal keeps the failure" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.markErrorLocked(target, "OutOfMemory");
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel);

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;

    // An ordinary request keeps failing fast, and the failure stays on /v1/models.
    try testing.expectError(error.InsufficientMemory, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    // An explicit load runs the whole attempt again: here it reaches the eviction gate and its own verdict, which
    // decides nothing about the model, so the stored failure stays as it was.
    try testing.expectError(error.ResidentModelsCapReached, sch.ensureLoadedFresh("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    try testing.expectEqualStrings("OutOfMemory", target.error_name.?);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);
    resident.refcount.store(0, .release);
}

/// One `unloadModel` or `ensureLoaded` on a thread of its own, for a test that ends what it waits on.
const ModelCall = struct {
    sch: *Scheduler,
    id: []const u8,
    load: bool,
    got: anyerror!void = error.NotRun,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = if (self.load) if (self.sch.ensureLoaded(self.id, null)) |lm| self.sch.release(lm) else |e| e else self.sch.unloadModel(self.id);
        self.done.store(true, .release);
    }
    fn answeredWithin(self: *@This(), ms: u32) bool {
        for (0..ms) |_| {
            if (self.done.load(.acquire)) return true;
            const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        return self.done.load(.acquire);
    }
};

test "an unload ended before the inference thread takes it leaves its model ready, and a shutdown ends its waits" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "m", 10);
    var sch = submitTestScheduler(testing.allocator, 1);
    defer sch.unload_queue.deinit(testing.allocator);
    sch.registry = reg;
    const drain_was = Scheduler.unload_drain_ms;
    Scheduler.unload_drain_ms = 1000;
    defer Scheduler.unload_drain_ms = drain_was;

    // Refused at the queue: the shutdown was asked and the registry not yet told, or the queue could not grow.
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(e, 10);
    reg.mutex.unlock(reg.io);
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    for ([_]bool{ true, false }) |asked| {
        shutdown_flag.store(asked, .release);
        defer shutdown_flag.store(false, .release);
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        sch.allocator = if (asked) testing.allocator else failing.allocator();
        defer sch.allocator = testing.allocator;
        try testing.expectError(if (asked) error.Shutdown else error.OutOfMemory, sch.unloadModel("m"));
        try testing.expectEqual(model_registry_mod.LoadState.ready, e.state);
    }

    // Waiting on another job, then draining the requests that hold the model: the shutdown ends both at once.
    for ([_]model_registry_mod.LoadState{ .loading, .ready }) |state| {
        reg.shutting_down.store(false, .release);
        e.state = state;
        if (state == .ready) e.refcount.store(1, .release);
        defer e.refcount.store(0, .release);
        var call: ModelCall = .{ .sch = &sch, .id = "m", .load = false };
        const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
        try testing.expect(!call.answeredWithin(50));
        reg.beginShutdown();
        const answered = call.answeredWithin(500);
        if (!answered) {
            reg.mutex.lockUncancelable(reg.io);
            if (e.state == .loading) reg.markUnloadedLocked(e);
            reg.mutex.unlock(reg.io);
        }
        t.join();
        try testing.expect(answered);
        try testing.expectError(error.Shutdown, call.got);
        try testing.expectEqual(state, e.state);
    }
}

test "a cold load ended before the inference thread takes it returns its model and its victim, and a shutdown ends its wait" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const victim = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(victim, 10);
    reg.mutex.unlock(io);

    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);

    // What a test does at the gate check the claim makes under the registry mutex, or at the one before the files.
    const Gate = struct {
        var reg_: *ModelRegistry = undefined;
        var sch_: *Scheduler = undefined;
        var failing: std.testing.FailingAllocator = undefined;
        var mode: enum { none, fail_post, claim_meanwhile } = .none;
        fn check(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const at_claim = !reg_.mutex.tryLock();
            if (!at_claim) reg_.mutex.unlock(reg_.io);
            switch (mode) {
                .none => {},
                // Past the claim the next allocation is the post's.
                .fail_post => if (at_claim) {
                    sch_.allocator = failing.allocator();
                },
                .claim_meanwhile => if (!at_claim) {
                    reg_.entries.get("b").?.state = .loading;
                },
            }
            return null;
        }
    };
    Gate.reg_ = reg;
    Gate.sch_ = &sch;
    Gate.failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    reg.load_gate = Gate.check;

    // Refused at the queue: the shutdown was asked, or the queue could not grow.
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    for ([_]bool{ true, false }) |asked| {
        shutdown_flag.store(asked, .release);
        defer shutdown_flag.store(false, .release);
        Gate.mode = if (asked) .none else .fail_post;
        defer sch.allocator = testing.allocator;
        try testing.expectError(if (asked) error.Shutdown else error.OutOfMemory, sch.ensureLoaded("b", null));
        try testing.expectEqual(model_registry_mod.LoadState.ready, victim.state);
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
        try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
        try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    }

    // Another load claims the model while this one reads its files: the shutdown ends the wait for it.
    Gate.mode = .claim_meanwhile;
    var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
    const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
    try testing.expect(!call.answeredWithin(200));
    reg.beginShutdown();
    const answered = call.answeredWithin(500);
    if (!answered) {
        reg.mutex.lockUncancelable(io);
        reg.markErrorLocked(target, "Unblocked");
        reg.mutex.unlock(io);
    }
    t.join();
    try testing.expect(answered);
    try testing.expectError(error.Shutdown, call.got);
    target.state = .unloaded;
}

test "ensureLoaded: a load whose files fail to read stores the failure only on a model nobody else loaded meanwhile" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.registry = reg;
    sch.test_on_cooler = null;

    // Another request loads the model while this one reads its files, which no longer read.
    const Meanwhile = struct {
        var r: *ModelRegistry = undefined;
        var to: ?model_registry_mod.LoadState = null;
        fn gate(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const e = r.entries.get("b").?;
            const state = to orelse return null;
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            if (state == .ready) r.markReadyLocked(e, 10) else e.state = state;
            return null;
        }
    };
    Meanwhile.r = reg;
    reg.load_gate = Meanwhile.gate;
    for ([_]model_registry_mod.LoadState{ .ready, .loading }) |state| {
        Meanwhile.to = state;
        try testing.expectError(error.LoadFailed, sch.ensureLoaded("b", null));
        try testing.expectEqual(state, target.state);
        target.state = .unloaded;
    }
    // With nothing meanwhile the failure is stored.
    Meanwhile.to = null;
    try testing.expectError(error.LoadFailed, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
}

test "ensureLoaded: a streamed pack with no ssd budget is gated at its RAM-tier default, not at 0" {
    const fixture = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // The fixture ships weights only: link them beside a stub tokenizer, as a pack folder holds both.
    for ([_][]const u8{ "config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors", "engram_token_map.json" }) |name| {
        const target_path = try std.fs.path.join(testing.allocator, &.{ fixture, name });
        defer testing.allocator.free(target_path);
        try tmp.dir.symLink(io, target_path, name, .{});
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model_mod.parseConfig(io, testing.allocator, dir);
    defer cfg.deinit(testing.allocator);
    if (model_load.ramDefaultTierFor(&cfg) == null) return error.SkipZigTest;

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel);

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;
    sch.no_drafter = true;
    sch.drafter_dir = "";
    sch.primary_model_dir = "";

    // The plan the gate bills reaches the eviction verdict: the pinned resident model cannot go.
    try testing.expectError(error.ResidentModelsCapReached, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    resident.refcount.store(0, .release);
}

pub var queue_test_prompt: [4096]u32 = undefined;

test "the hot-tier bytes gauge sums the RAM tier of every ready model, and each model's gauge is its own cache's" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    var entries: [3]*LoadedModel = undefined;
    for ([_][]const u8{ "a", "b", "c" }, [_]u64{ 100, 20, 3 }, [_]model_registry_mod.LoadState{ .ready, .ready, .evicting }, &entries) |id, bytes, state, *e| {
        const entry = try reg.registerStub(id, id, 1);
        entry.state = state;
        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
        entry.prefix_cache.?.current_kv_bytes = bytes;
        e.* = entry;
    }
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    try testing.expectEqual(@as(u64, 120), publishModelGauges(&sch));
    for (entries, [_]u64{ 100, 20, 0 }) |e, bytes| try testing.expectEqual(bytes, e.hot_gauge.resident.load(.monotonic));
    for (entries) |e| e.state = .unloaded;
}

test "a restore is on the slot as it lands: its tokens and its source, before the prefill forwards a chunk" {
    const Stub = struct { restore_tier: ?cache_stats.Source = null, cached_tokens: u32 = 0 };
    var slot = Stub{};
    noteRestore(&slot, 900, .held);
    try testing.expectEqual(@as(u32, 900), slot.cached_tokens);
    try testing.expectEqual(@as(?cache_stats.Source, .held), slot.restore_tier);
    discardRestore(&slot);
    try testing.expectEqual(@as(u32, 0), slot.cached_tokens);
}

test "a prefill's time is its compute: its units less the restore lookups in them" {
    const ms = std.time.ns_per_ms;
    // 3.5 s in its units, 1 s of it restoring from SSD.
    try testing.expectEqual(@as(u64, 2500 * ms), prefillComputeNs(3500 * ms, 1000 * ms));
    try testing.expectEqual(@as(u64, 5000 * ms), prefillComputeNs(5000 * ms, null));
    try testing.expectEqual(@as(u64, 0), prefillComputeNs(2 * ms, 4 * ms));
}

test "tier hits: a restore a retry throws away is not counted, the one a prefill keeps is, once" {
    const Stub = struct { restore_tier: ?cache_stats.Source = null, cached_tokens: u32 = 0 };
    const before = cache_stats.process.snapshot();
    var retried = Stub{ .restore_tier = .ssd, .cached_tokens = 900 };
    discardRestore(&retried);
    recordKeptRestore(&retried);
    try testing.expectEqual(@as(u32, 0), retried.cached_tokens);
    var kept = Stub{ .restore_tier = .ssd, .cached_tokens = 900 };
    recordKeptRestore(&kept);
    recordKeptRestore(&kept);
    var cold = Stub{};
    recordKeptRestore(&cold);
    const after = cache_stats.process.snapshot();
    try testing.expectEqual(before.hits[0], after.hits[0]);
    try testing.expectEqual(before.hits[1] + 1, after.hits[1]);
}

fn readLogFileForTest(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return buf[0..0];
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return buf[0..if (n > 0) @intCast(n) else 0];
}

test "a slot that fails names its error in the log, whichever path latched it" {
    const dir = "/tmp/sushi-slot-errlog";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }

    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.request_id = 77;
    slot.state = .pending_prefill;
    slot.finished = false;
    slot.error_code = null;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    defer if (slot.error_code) |code| testing.allocator.free(code);

    slot.markError("GlmStreamRequestBusy");
    slot.markError("SecondFailureIsIgnored");
    slot.out_mu.lockUncancelable(testing.io);
    slot.latchErrorLocked("NeverLands");
    slot.out_mu.unlock(testing.io);

    var other: Slot = slot;
    other.error_code = null;
    other.request_id = 78;
    other.out_mu.lockUncancelable(testing.io);
    other.latchErrorLocked("OutOfMemory");
    other.out_mu.unlock(testing.io);
    defer if (other.error_code) |code| if (code.ptr != static_error_name.ptr) testing.allocator.free(code);

    log.closeFile();
    var buf: [2048]u8 = undefined;
    const text = readLogFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, text, "request 77") != null);
    try testing.expect(std.mem.indexOf(u8, text, "GlmStreamRequestBusy") != null);
    try testing.expect(std.mem.indexOf(u8, text, "SecondFailureIsIgnored") == null);
    try testing.expect(std.mem.indexOf(u8, text, "NeverLands") == null);
    try testing.expect(std.mem.indexOf(u8, text, "request 78") != null);
    try testing.expect(std.mem.indexOf(u8, text, "OutOfMemory") != null);
}

/// The scheduler of a cold-load test, its launch settings at their test values.
fn coldLoadTestScheduler(reg: *ModelRegistry) Scheduler {
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.registry = reg;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;
    sch.test_on_cooler = null;
    sch.no_drafter = true;
    sch.drafter_dir = "";
    sch.primary_model_dir = "";
    sch.ssm_checkpoint_stride = 0;
    sch.ssm_checkpoint_max = 0;
    sch.prefix_cache_capacity = 0;
    sch.prefix_cache_ram_enabled = false;
    sch.prefix_cache_mem_bytes = 0;
    sch.prefix_cache_mem_resolver = null;
    sch.prefix_cache_disk_resolver = null;
    sch.expert_cache_fit_resolver = null;
    sch.mtp_head_kv_quant = false;
    sch.mtp_depth = 0;
    return sch;
}

/// The inference thread's answer to the next posted load, as `model_load.failLoadRequest` gives it: it fails with `err`.
const FailNextLoad = struct {
    sch: *Scheduler,
    err: anyerror,
    stop: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        const s = self.sch;
        s.queue_mu.lockUncancelable(s.io);
        while (s.load_queue.items.len == 0 and !self.stop.load(.acquire)) s.queue_cond.waitUncancelable(s.io, &s.queue_mu);
        if (s.load_queue.items.len == 0) return s.queue_mu.unlock(s.io);
        const req = s.load_queue.orderedRemove(0);
        s.queue_mu.unlock(s.io);
        req.done_mu.lockUncancelable(s.io);
        req.outcome = .{ .failed = self.err };
        req.done = true;
        req.done_cond.broadcast(s.io);
        req.done_mu.unlock(s.io);
    }
    fn end(self: *@This()) void {
        self.stop.store(true, .release);
        self.sch.queue_mu.lockUncancelable(self.sch.io);
        self.sch.queue_cond.broadcast(self.sch.io);
        self.sch.queue_mu.unlock(self.sch.io);
    }
};

test "a setting saved after a cold load read its settings and before it claims the model keeps that load's failure from being stored" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const C = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    // The save names this model, or a server key and so every model; the load then fails on the inference thread, or
    // at its files.
    const Row = struct { server_wide: bool, tokenizer: []const u8 };
    const tok = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}";
    for ([_]Row{ .{ .server_wide = false, .tokenizer = tok }, .{ .server_wide = true, .tokenizer = tok }, .{ .server_wide = false, .tokenizer = "not json" } }) |row| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(io, &buf)];
        // tokenizer.json is a FIFO the load reads after its settings (`model_settings.overrideFor`): until the test
        // writes it, the load has read its settings and not claimed the model.
        var fifo_buf: [std.fs.max_path_bytes + 32]u8 = undefined;
        const fifo = try std.fmt.bufPrintSentinel(&fifo_buf, "{s}/tokenizer.json", .{dir}, 0);
        if (C.mkfifo(fifo.ptr, 0o600) != 0) return error.MkfifoFailed;

        var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
        defer reg.deinit();
        const target = try reg.registerStub("b", dir, 10);
        var sch = coldLoadTestScheduler(reg);
        defer sch.load_queue.deinit(testing.allocator);

        var infer = FailNextLoad{ .sch = &sch, .err = error.FileNotFound };
        const it = try std.Thread.spawn(.{}, FailNextLoad.run, .{&infer});
        defer it.join();
        defer infer.end();
        var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
        const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
        defer t.join();
        // The writing end opens once the load opened its reading end.
        var fd: c_int = -1;
        for (0..20_000) |_| {
            fd = std.c.open(fifo.ptr, .{ .ACCMODE = .WRONLY, .NONBLOCK = true });
            if (fd >= 0) break;
            const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        if (fd < 0) return error.LoadNeverReadItsTokenizer;
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
        if (row.server_wide) reg.forgetLoadFailures() else reg.forgetLoadFailure(target);
        _ = std.c.write(fd, row.tokenizer.ptr, row.tokenizer.len);
        _ = std.c.close(fd);
        try testing.expect(call.answeredWithin(20_000));
        try testing.expectError(error.LoadFailed, call.got);
        // The load ran on the settings read before the save: the next request loads again.
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    }
}

test "a queued cold load a shutdown ends with no memory left for its answer still sets back its claim and its victim" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const victim = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(victim, 10);
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);

    var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
    const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
    // The load is posted, its claim and victim marked, and no inference thread takes it.
    var posted = false;
    for (0..20_000) |_| {
        sch.queue_mu.lockUncancelable(io);
        posted = sch.load_queue.items.len == 1;
        sch.queue_mu.unlock(io);
        if (posted) break;
        const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    sch.beginShutdown();
    sch.allocator = testing.allocator;
    const answered = call.answeredWithin(5000);
    t.join();
    const target_state = target.state;
    const victim_state = victim.state;
    // The registry's deinit needs both at rest, whatever the verdict.
    reg.mutex.lockUncancelable(io);
    if (victim.state == .evicting) reg.unmarkEvictingLocked(victim);
    if (target.state == .loading) reg.markUnloadedLocked(target);
    reg.mutex.unlock(io);
    try testing.expect(posted);
    try testing.expect(answered);
    try testing.expectError(error.Shutdown, call.got);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target_state);
    try testing.expectEqual(model_registry_mod.LoadState.ready, victim_state);
}

test "an explicit load of a failed model refused at its claim keeps the stored failure" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "Exl3ShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);
    // A download into the folder starts between the gate before the files and the one at the claim.
    const Gate = struct {
        var r: *ModelRegistry = undefined;
        fn check(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const at_claim = !r.mutex.tryLock();
            if (!at_claim) r.mutex.unlock(r.io);
            return if (at_claim) "a download into this folder is running" else null;
        }
    };
    Gate.r = reg;
    reg.load_gate = Gate.check;
    try testing.expectError(error.PackDownloading, sch.ensureLoadedFresh("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    try testing.expectEqualStrings("Exl3ShardStampMismatch", target.error_name.?);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
}

test "a cold load whose files read runs out of memory is not stored, as a load's OutOfMemory is not" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);
    // Every allocation of the files read fails, as under memory pressure.
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    const got = sch.ensureLoaded("b", null);
    sch.allocator = testing.allocator;
    try testing.expectError(error.InsufficientMemory, got);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

test "a files-read failure is not stored on a model another request loaded and unloaded during the read" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const C = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    // tokenizer.json is a FIFO that holds the files read until the test writes it.
    var fifo_buf: [std.fs.max_path_bytes + 32]u8 = undefined;
    const fifo = try std.fmt.bufPrintSentinel(&fifo_buf, "{s}/tokenizer.json", .{dir}, 0);
    if (C.mkfifo(fifo.ptr, 0o600) != 0) return error.MkfifoFailed;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);
    var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
    const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
    defer t.join();
    var fd: c_int = -1;
    for (0..20_000) |_| {
        fd = std.c.open(fifo.ptr, .{ .ACCMODE = .WRONLY, .NONBLOCK = true });
        if (fd >= 0) break;
        const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    if (fd < 0) return error.LoadNeverReadItsTokenizer;
    // Meanwhile another request loads the model, serves, and an unload frees it.
    reg.mutex.lockUncancelable(io);
    try testing.expect(reg.tryBeginLoadLocked(target));
    reg.markReadyLocked(target, 10);
    _ = target.refcount.fetchSub(1, .acq_rel);
    reg.markEvictingLocked(target);
    reg.finalizeEvictionLocked(target);
    reg.mutex.unlock(io);
    _ = std.c.write(fd, "not json", 8);
    _ = std.c.close(fd);
    try testing.expect(call.answeredWithin(20_000));
    try testing.expectError(error.LoadFailed, call.got);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

fn writeTinyDir(tmp: *std.testing.TmpDir) !void {
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
}

fn sleep1ms() void {
    const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
    _ = std.c.nanosleep(&ts, null);
}

/// One `ensureLoadedFresh("b")` on a thread of its own.
const FreshCall = struct {
    sch: *Scheduler,
    got: anyerror!void = error.NotRun,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = if (self.sch.ensureLoadedFresh("b", null)) |lm| self.sch.release(lm) else |e| e;
        self.done.store(true, .release);
    }
};

test "an explicit retry whose load turns ready before it is marked posted frees the kept failure's name" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeTinyDir(&tmp);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "Exl3ShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);
    // Hold the queue so the request stops at its post, then the registry once it has claimed.
    sch.queue_mu.lockUncancelable(io);
    var call: FreshCall = .{ .sch = &sch };
    var cs: ?model_load.CpuState = null;
    defer if (cs) |*s| model_load.freeCpuState(testing.allocator, s);
    const t = try std.Thread.spawn(.{}, FreshCall.run, .{&call});
    defer t.join();
    var claimed = false;
    for (0..20_000) |_| {
        if (reg.mutex.tryLock()) {
            if (target.state == .loading) {
                claimed = true;
                break;
            }
            reg.mutex.unlock(io);
        }
        sleep1ms();
    }
    sch.queue_mu.unlock(io);
    if (!claimed) return error.NeverClaimed;
    // Registry held: the request posts, then waits in posted(). The "inference thread" takes the load and marks it
    // ready first, as a load that finishes before the request thread is scheduled again does.
    var req: *LoadRequest = undefined;
    while (true) {
        sch.queue_mu.lockUncancelable(io);
        if (sch.load_queue.items.len > 0) {
            req = sch.load_queue.orderedRemove(0);
            sch.queue_mu.unlock(io);
            break;
        }
        sch.queue_mu.unlock(io);
        sleep1ms();
    }
    // The attempt holds the kept name: the entry carries one only while `.error_state`.
    const name_on_entry_while_loading = target.error_name != null;
    reg.markReadyLocked(target, 10);
    reg.mutex.unlock(io);
    cs = .{ .config = req.config, .tok = req.tok, .chat_config = req.chat_config };
    req.done_mu.lockUncancelable(io);
    req.outcome = .ok;
    req.done = true;
    req.done_cond.broadcast(io);
    req.done_mu.unlock(io);
    for (0..20_000) |_| {
        if (call.done.load(.acquire)) break;
        sleep1ms();
    }
    try call.got;
    try testing.expect(!name_on_entry_while_loading);
    // Return the entry to rest so deinit frees nothing it never installed; the leak check is testing.allocator's.
    reg.mutex.lockUncancelable(io);
    target.state = .unloaded;
    reg.current_resident_bytes = 0;
    reg.mutex.unlock(io);
}

/// Wraps testing.allocator: the first allocation made while `target` is claimed and the registry mutex is free saves
/// a setting for it (as settings_api does), then fails, so the attempt ends before its post.
const SaveThenFail = struct {
    reg: *ModelRegistry,
    target: *LoadedModel,
    fired: bool = false,
    fn allocator(self: *@This()) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        if (!self.fired and self.target.state == .loading and self.reg.mutex.tryLock()) {
            const claimed = self.target.state == .loading;
            self.reg.mutex.unlock(self.reg.io);
            if (claimed) {
                self.fired = true;
                self.reg.forgetLoadFailure(self.target);
                return null;
            }
        }
        return testing.allocator.rawAlloc(len, a, ra);
    }
    fn resize(_: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        return testing.allocator.rawResize(m, a, n, ra);
    }
    fn remap(_: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        return testing.allocator.rawRemap(m, a, n, ra);
    }
    fn free(_: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        testing.allocator.rawFree(m, a, ra);
    }
};

test "a setting saved while an explicit retry holds its claim ends the stored failure even when the retry ends before its post" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeTinyDir(&tmp);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "Exl3ShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.load_queue.deinit(testing.allocator);
    var hook: SaveThenFail = .{ .reg = reg, .target = target };
    sch.allocator = hook.allocator();
    const got = sch.ensureLoadedFresh("b", null);
    sch.allocator = testing.allocator;
    if (got) |lm| {
        sch.release(lm);
        return error.LoadSucceeded;
    } else |_| {}
    try testing.expect(hook.fired);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    // The save ended the failure: an ordinary request loads again instead of answering the old one.
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

test "a request answered fast from a stored failure carries that failure's name in its report" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", "/b", 10);
    reg.mutex.lockUncancelable(testing.io);
    reg.markErrorLocked(target, "FileNotFound");
    reg.mutex.unlock(testing.io);
    var sch = coldLoadTestScheduler(reg);
    var report: LoadReport = .{};
    try testing.expectError(error.LoadFailed, sch.ensureLoaded("b", &report));
    try testing.expectEqualStrings("FileNotFound", report.stored.get().?);
    try testing.expect(report.failed == null);
}

test "the disk-stats publisher keeps the namespace of a model that is loading or evicting, so a namespace clear meets its 409" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/m", 1);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    sch.tiers_declined = std.atomic.Value(u32).init(0);
    defer entry.state = .unloaded;
    for ([_]model_registry_mod.LoadState{ .loading, .evicting }) |st| {
        entry.state = st;
        entry.disk_stats.publish(.{ .namespace = 0xa1, .budget = 1 });
        publishDiskStats(&sch);
        try testing.expectEqual(@as(u64, 0xa1), entry.disk_stats.snapshot().namespace);
    }
    // An unloaded model owns none.
    entry.state = .unloaded;
    publishDiskStats(&sch);
    try testing.expectEqual(@as(u64, 0), entry.disk_stats.snapshot().namespace);
}

test "beginShutdown fails a queued unload with error.Shutdown and restores the entry" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("a", "/a", 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(entry, 10);
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.unload_queue.deinit(testing.allocator);

    const State = struct {
        sch: *Scheduler,
        done: std.Io.Event = .unset,
        got: anyerror!void = {},
        fn run(s: *@This()) void {
            s.got = s.sch.unloadModel("a");
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    sch.queue_mu.lockUncancelable(io);
    while (sch.unload_queue.items.len == 0) {
        sch.queue_cond.waitTimeout(io, &sch.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break;
    }
    const queued = sch.unload_queue.items.len == 1;
    sch.queue_mu.unlock(io);
    if (!queued) {
        sch.beginShutdown();
        th.join();
        std.debug.print("unloadModel never posted to unload_queue within 10000 ms\n", .{});
        return error.UnloadNeverQueued;
    }
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        for (sch.unload_queue.items) |req| {
            req.done_mu.lockUncancelable(io);
            req.done = true;
            req.done_cond.broadcast(io);
            req.done_mu.unlock(io);
        }
        sch.unload_queue.clearRetainingCapacity();
        sch.queue_mu.unlock(io);
    }
    th.join();
    const state_after = entry.state;
    reg.mutex.lockUncancelable(io);
    if (entry.state == .evicting) reg.unmarkEvictingLocked(entry);
    reg.mutex.unlock(io);
    if (!woke) {
        std.debug.print("beginShutdown left queued unload waiting past 10000 ms\n", .{});
        return error.QueuedUnloadOutlivedShutdown;
    }
    try testing.expectError(error.Shutdown, st.got);
    try testing.expectEqual(model_registry_mod.LoadState.ready, state_after);
}

test "beginShutdown fails a queued prefix-cache clear with error.Shutdown" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("a", "/a", 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.prefix_clear_queue.deinit(testing.allocator);

    const State = struct {
        sch: *Scheduler,
        entry: *LoadedModel,
        done: std.Io.Event = .unset,
        got: anyerror!prefix_cache_admin.ClearRequest = error.TestUnexpectedResult,
        fn run(s: *@This()) void {
            s.got = s.sch.prefixAdmin(.{ .entry = s.entry });
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch, .entry = entry };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    sch.queue_mu.lockUncancelable(io);
    while (sch.prefix_clear_queue.items.len == 0) {
        sch.queue_cond.waitTimeout(io, &sch.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break;
    }
    const queued = sch.prefix_clear_queue.items.len == 1;
    sch.queue_mu.unlock(io);
    if (!queued) {
        sch.beginShutdown();
        th.join();
        std.debug.print("prefixAdmin never posted to prefix_clear_queue within 10000 ms\n", .{});
        return error.ClearNeverQueued;
    }
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        for (sch.prefix_clear_queue.items) |req| {
            req.done_mu.lockUncancelable(io);
            req.done = true;
            req.done_cond.broadcast(io);
            req.done_mu.unlock(io);
        }
        sch.prefix_clear_queue.clearRetainingCapacity();
        sch.queue_mu.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("beginShutdown left queued prefix clear waiting past 10000 ms\n", .{});
        return error.QueuedClearOutlivedShutdown;
    }
    try testing.expectError(error.Shutdown, st.got);
}

test "beginShutdown wakes orphanVision when the orphan queue is full" {
    const io = testing.io;
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.orphan_vision_n = vision_queue.orphan_vision_cap;

    const State = struct {
        sch: *Scheduler,
        entered: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        fn run(s: *@This()) void {
            s.entered.set(s.sch.io);
            s.sch.orphanVision(undefined);
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    st.entered.waitUncancelable(io);
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        sch.shutdown.store(true, .release);
        sch.submit_cond.broadcast(io);
        sch.queue_mu.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("beginShutdown left orphanVision waiting past 10000 ms\n", .{});
        return error.OrphanVisionOutlivedShutdown;
    }
}

test "failPrefill tags the prefill failure line with req=N" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/fail_prefill.log", .{dir});

    const saved_level = log.getLevel();
    log.setLevel(.info);
    defer log.setLevel(saved_level);
    try log.openFile(path, 0);
    defer log.closeFile();

    var slot = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    slot.request_id = 42;
    failPrefill(&slot, error.OutOfMemory);
    defer if (slot.error_code) |ec| if (ec.ptr != static_error_name.ptr) testing.allocator.free(ec);
    log.closeFile();

    const text = try tmp.dir.readFileAlloc(testing.io, "fail_prefill.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(text);
    errdefer std.debug.print("failPrefill log: {s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "[scheduler] prefill failed for slot: OutOfMemory req=42\n") != null);
}

test "interleaved prefills: prefillRestore declines up-front checkout while a sibling slot shares the entry" {
    try test_note.needArchs(&.{"qwen4"});
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    prefix_cache_mod.restore_move_override = true;
    defer prefix_cache_mod.restore_move_override = null;

    var xfm = testTrunk("");
    xfm.config.num_hidden_layers = 1;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch = .qwen4;

    var toks: [600]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 31);
    var prompt: [608]u32 = undefined;
    @memcpy(prompt[0..toks.len], &toks);
    for (prompt[toks.len..], 0..) |*t, i| t.* = @intCast(9000 + i);

    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(allocator, 4, 0);
    hc.ssd_first = true;
    {
        var seed = try KVCache.init(allocator, 1);
        defer seed.deinit();
        try prefix_cache_mod.testFillCache(&seed, s, 1, toks.len);
        for (seed.entries) |*e| {
            if (e.keys.array.ctx != null) _ = mlx.mlx_array_eval(e.keys.array);
            if (e.values.array.ctx != null) _ = mlx.mlx_array_eval(e.values.array);
        }
        _ = try hc.commit(&seed, &toks, false);
    }
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const id_e = hc.entries.items[0].id;

    var model: LoadedModel = undefined;
    model.id = "test/interleaved-checkout";
    model.config = &xfm.config;
    model.handle = arch_handle.handleOf(&xfm);
    model.prefix_cache = hc;
    defer if (model.prefix_cache) |*p| p.deinit();
    model.mtp = null;
    model.dflash = null;
    model.vision_encoder = null;
    model.tokenizer = null;
    model.ssm_checkpoint_stride = 0;
    model.ssm_checkpoint_max = 0;
    model.reserved_tokens = .init(0);

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    // Slot A holds a shared view of entry E (e.g., restored a partial prefix or yielded into .encode).
    const slot_a = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_b = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot_a);
    _ = admitForPrefillLocked(&sch, slot_b);
    sch.pending.clearRetainingCapacity();
    sch.queue_mu.unlock(sch.io);
    defer {
        for ([_]*Slot{ slot_a, slot_b }) |sl| {
            endPrefillPass(&sch, sl);
            sch.complete(sl);
        }
        sch.deinitCleanupQueueForTest();
    }

    // Slot A restores E without checkout (shared_view = true on slot_a.cache).
    var off_a: usize = 0;
    const hit_a = try model.prefix_cache.?.lookupAndRestore(&slot_a.cache, &off_a, null, s, &prompt, false, 0, null, null);
    try testing.expectEqual(toks.len, hit_a.matched);
    try testing.expect(!hit_a.checked_out);
    slot_a.restored_entry = id_e;
    try testing.expect(slot_a.cache.entries[0].shared_view);

    // Slot B runs prefillRestore while Slot A still holds shared_view on E:
    // B MUST NOT check out E up front or via checkoutRestored!
    const sp_b = try SlotPrefill.of(&sch, slot_b);
    try testing.expectEqual(PrefillStep.done, try prefillRestore(&sch, slot_b, sp_b));
    try testing.expectEqual(@as(u32, toks.len), sp_b.hot_matched);
    try testing.expect(!sp_b.hot_checked_out);
    try testing.expect(model.prefix_cache.?.entries.items[0].checkout == null);
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(live_shared.contains(id_e));
        model.prefix_cache.?.setLastRestored(sp_b.restored);
        try testing.expect(!model.prefix_cache.?.checkoutRestored(@intFromPtr(slot_b), false, live_shared.items()));
    }

    // Even if Slot A is marked finished and queued in `cleanup_head` with shared_view still live,
    // addLiveShared still blocks checkout until A releases its shared views.
    slot_a.finished = true;
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(live_shared.contains(id_e));
    }
    releaseRequestState(slot_a, "test");
    try testing.expect(!slot_a.cache.hasSharedView());
    try testing.expectEqual(@as(u64, 0), slot_a.restored_entry);
    try testing.expect(!slot_a.restored_whole);
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(!live_shared.contains(id_e));
        model.prefix_cache.?.setLastRestored(sp_b.restored);
        try testing.expect(model.prefix_cache.?.checkoutRestored(@intFromPtr(slot_b), false, live_shared.items()));
        model.prefix_cache.?.releaseCheckout(@intFromPtr(slot_b), "test");
    }

    // Re-restore A so it shares E again, then clear shared_view via first write:
    // a fresh prefillRestore by B CAN now check out E up front.
    slot_a.finished = false;
    _ = try model.prefix_cache.?.lookupAndRestore(&slot_a.cache, &off_a, null, s, &prompt, false, 0, null, null);
    slot_a.restored_entry = id_e;
    try testing.expect(slot_a.cache.hasSharedView());
    try prefix_cache_mod.testFillCache(&slot_a.cache, s, 1, 1);
    try testing.expect(!slot_a.cache.hasSharedView());
    sp_b.reset(slot_b);
    try testing.expectEqual(PrefillStep.done, try prefillRestore(&sch, slot_b, sp_b));
    try testing.expect(sp_b.hot_checked_out);
    try testing.expect(model.prefix_cache.?.entries.items[0].checkout != null);
    model.prefix_cache.?.releaseCheckout(@intFromPtr(slot_b), "test");
}

test "turnFor: postPrefillTerminalWith, cullDecodingWith, failPrefill, and QSA-gap retry enter MLX turn beside a held Cooler scope" {
    try test_note.needArchs(&.{"qwen4"});
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    var xfm = @import("test_support.zig").testTrunk("");
    xfm.arch = .qwen4;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.config.num_hidden_layers = 1;

    var led = @import("ledger.zig").Ledger{};
    var cfg = ModelConfig{ .num_hidden_layers = 1, .static_ledger = &led };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = arch_handle.handleOf(&xfm);
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const Hook = struct {
        var calls: usize = 0;
        var active: bool = true;
        var rest: bool = true;

        fn reset() void {
            calls = 0;
            active = true;
            rest = true;
        }

        fn commit(_: *Scheduler, _: *Slot) void {
            calls += 1;
            active = mlx.engine.active;
            rest = mlx.engine.mlx_at_rest.on.load(.acquire);
        }
    };

    // Build MLX-side slot caches BEFORE holding the engine scope so setup itself is in MLX's turn.
    const slot_term = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_cull = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_fail = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_retry = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        for ([_]*Slot{ slot_term, slot_cull, slot_fail, slot_retry }) |sl| {
            closePrefill(sl);
            sch.complete(sl);
        }
        while (sch.popCleanupLocked()) |sl| {
            const turn = arch_handle.turnFor(sl.model.handle, sl.model.config);
            defer turn.end();
            sl.deinit();
        }
    }

    for ([_]*Slot{ slot_term, slot_cull, slot_fail, slot_retry }) |sl| {
        try prefix_cache_mod.testFillCache(&sl.cache, s, 1, 4);
        sl.cache.entries[0].shared_view = true;
    }
    const sp_retry = try SlotPrefill.of(&sch, slot_retry);
    slot_term.cancelled.store(true, .release);
    slot_cull.cancelled.store(true, .release);
    try sch.decoding.append(allocator, slot_cull);

    const was_enabled = mlx.engine.enabled;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();
    try testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));

    // 1. postPrefillTerminalWith: commit callback and releaseNativeState run inside MLX's turn.
    Hook.reset();
    const breaks0 = mlx.rest_breaks.load(.monotonic);
    try testing.expect(postPrefillTerminalWith(&sch, slot_term, Hook.commit));
    try testing.expectEqual(@as(usize, 1), Hook.calls);
    try testing.expect(!Hook.active);
    try testing.expect(!Hook.rest);
    try testing.expectEqual(breaks0, mlx.rest_breaks.load(.monotonic));
    try testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));

    // 2. cullDecodingWith: commit callback and releaseNativeState run inside MLX's turn.
    Hook.reset();
    const breaks1 = mlx.rest_breaks.load(.monotonic);
    cullDecodingWith(&sch, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.calls);
    try testing.expect(!Hook.active);
    try testing.expect(!Hook.rest);
    try testing.expectEqual(breaks1, mlx.rest_breaks.load(.monotonic));
    try testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));

    // 3. failPrefill: releaseNativeState frees MLX shared views inside MLX's turn with zero rest_breaks.
    const breaks2 = mlx.rest_breaks.load(.monotonic);
    failPrefill(slot_fail, error.OutOfMemory);
    try testing.expectEqual(breaks2, mlx.rest_breaks.load(.monotonic));
    try testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));

    // 4. QSA-gap retry: cache.truncate / resetTables / resetForRetry run inside MLX's turn with zero rest_breaks.
    const breaks3 = mlx.rest_breaks.load(.monotonic);
    retryQsaHistoryGap(slot_retry, sp_retry);
    try testing.expectEqual(breaks3, mlx.rest_breaks.load(.monotonic));
    try testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));
}

test "QSA-gap retry clears restored_entry, restored_disk, sp.restored, and ring_cps.fork on the slot" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    var cfg = ModelConfig{ .num_hidden_layers = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3, 4 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    try prefix_cache_mod.testFillCache(&slot.cache, s, 1, 8);
    const sp = try SlotPrefill.of(&sch, slot);
    slot.restored_entry = 42;
    slot.restored_whole = true;
    slot.restored_disk = .{ .id = 7, .rows = 256 };
    slot.restore_tier = .hot;
    slot.cached_tokens = 256;
    slot.prefill_progress.processed.store(256, .monotonic);
    slot.prefill_progress.cache.store(256, .monotonic);
    sp.restored = .{ .entry_id = 42, .snapshot_gen = 3, .shared = 256, .disk_id = 7 };
    slot.ring_cps.fork = try slot.cache.snapshot();
    slot.ring_cps.armMarks(&slot.cache, &.{ 4, 8 });
    slot.cache.ring_marks = slot.ring_cps.markSlice();

    retryQsaHistoryGap(slot, sp);

    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    try testing.expect(slot.restored_disk == null);
    try testing.expect(slot.restore_tier == null);
    try testing.expectEqual(@as(u32, 0), slot.cached_tokens);
    try testing.expectEqual(@as(u32, 0), slot.prefill_progress.processed.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), slot.prefill_progress.cache.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sp.restored.entry_id);
    try testing.expectEqual(@as(usize, 0), sp.restored.shared);
    try testing.expect(sp.restored.disk_id == null);
    try testing.expect(slot.ring_cps.fork == null);
    try testing.expectEqual(@as(usize, 0), slot.ring_cps.n_marks);
    try testing.expectEqual(@as(usize, 0), slot.cache.ring_marks.len);
    try testing.expect(slot.skip_prefix_cache);
    try testing.expect(sp.qsa_gap_retried);
}

test "decodeTickWith: time-fair cross-model selection, untouched skipped in_pass, isolated decode_ns, and work_epoch switches" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var fast_model: LoadedModel = undefined;
    fast_model.config = &cfg;
    fast_model.handle = null;
    fast_model.prefix_cache = null;
    fast_model.vision_encoder = null;
    var slow_model: LoadedModel = undefined;
    slow_model.config = &cfg;
    slow_model.handle = null;
    slow_model.prefix_cache = null;
    slow_model.vision_encoder = null;

    var slots: [3]Slot = undefined;
    const models = [_]*LoadedModel{ &fast_model, &fast_model, &slow_model };
    for (&slots, models, 0..) |*slot, m, idx| {
        slot.* = Slot.initForTest(std.testing.io, allocator, m);
        slot.request_id = idx + 1;
        slot.state = .decoding;
    }
    for (&slots) |*slot| try sch.decoding.append(allocator, slot);

    const fast_ns: u64 = 35 * std.time.ns_per_ms;
    const slow_ns: u64 = 229 * std.time.ns_per_ms;

    const Ctx = struct {
        fast: *LoadedModel,
        slow: *LoadedModel,
        all: *[3]Slot,
        fast_ticks: u64 = 0,
        slow_ticks: u64 = 0,
        bad_in_pass: bool = false,
        mixed_models: bool = false,
        bad_count: bool = false,
        last_model: ?*LoadedModel = null,
    };
    var ctx: Ctx = .{ .fast = &fast_model, .slow = &slow_model, .all = &slots };
    const runner = struct {
        fn run(c: *Ctx, _: *Scheduler, batch: []*Slot) u64 {
            const picked = batch[0].model;
            c.last_model = picked;
            for (batch) |s| {
                if (s.model != picked) c.mixed_models = true;
                if (s.in_pass.load(.acquire) != 1) c.bad_in_pass = true;
            }
            for (c.all) |*s| {
                if (s.model != picked and s.in_pass.load(.acquire) != 0) c.bad_in_pass = true;
            }
            if (picked == c.fast) {
                if (batch.len != 2) c.bad_count = true;
                c.fast_ticks += 1;
                return fast_ns;
            } else {
                if (batch.len != 1) c.bad_count = true;
                c.slow_ticks += 1;
                return slow_ns;
            }
        }
    }.run;

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    var prev_model: ?*LoadedModel = null;
    for (0..80) |_| {
        const epoch_before = sch.work_epoch;
        try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
        const picked = ctx.last_model.?;
        if (prev_model != null and prev_model.? != picked) {
            try testing.expectEqual(epoch_before + 1, sch.work_epoch);
        } else {
            try testing.expectEqual(epoch_before, sch.work_epoch);
        }
        prev_model = picked;
        for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    }

    try testing.expect(!ctx.bad_in_pass);
    try testing.expect(!ctx.mixed_models);
    try testing.expect(!ctx.bad_count);
    // 229 / 35 = 6.543 -> ~10-12 slow ticks, ~68-70 fast ticks (~50/50 wall share).
    try testing.expect(ctx.slow_ticks >= 9 and ctx.slow_ticks <= 13);
    try testing.expect(ctx.fast_ticks >= ctx.slow_ticks * 6 and ctx.fast_ticks <= ctx.slow_ticks * 7);
    // Each slot's decode_ns reflects ONLY its own model's ticks (zero cross-model timing pollution).
    try testing.expectEqual(ctx.fast_ticks * fast_ns, slots[0].decode_ns);
    try testing.expectEqual(ctx.fast_ticks * fast_ns, slots[1].decode_ns);
    try testing.expectEqual(ctx.slow_ticks * slow_ns, slots[2].decode_ns);
    const diff = if (slots[0].decode_ns >= slots[2].decode_ns) slots[0].decode_ns - slots[2].decode_ns else slots[2].decode_ns - slots[0].decode_ns;
    try testing.expect(diff <= slow_ns);

    // Single-model bypass: remove slow_model's slot (leaves only fast_model's 2 slots).
    _ = sch.decoding.pop();
    const epoch_solo0 = sch.work_epoch;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
    try testing.expectEqual(@as(usize, 0), model_share.len);
    try testing.expectEqual(@as(usize, 2), active.items.len);
    if (prev_model.? == &fast_model) {
        try testing.expectEqual(epoch_solo0, sch.work_epoch);
    } else {
        try testing.expectEqual(epoch_solo0 + 1, sch.work_epoch);
    }
    const epoch_solo1 = sch.work_epoch;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
    try testing.expectEqual(epoch_solo1, sch.work_epoch);
}

test "prefillUnitsLeft returns 1 in prefix_done and PrefillJob.step honors cancel before finish" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3, 4 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    const sp = try SlotPrefill.of(&sch, slot);
    sp.phase = .chunks;
    var j: Generator.PrefillJob = undefined;
    j.allocator = allocator;
    j.phase = .prefix_done;
    j.prompt_ids = slot.full_prompt;
    j.ids_i32 = &.{};
    j.prompt_owned = null;
    j.loop_end = 3;
    j.pos = 3;
    j.cur_chunk = 2;
    j.reprice_due = false;
    j.pending_widen = 0;
    j.ssm_cp_offset = 0;
    j.ssm_checkpoints = .empty;
    j.mtp_cache = null;
    j.dflash_ctx = null;
    j.dfl_out_buf = &.{};
    j.dfl_cl = .{ .ids = &.{}, .out = &.{} };
    j.options = .{ .cancel_flag = &slot.cancelled, .cancelled_checkpoint_sink = &slot.cancelled_prefill };
    sp.job = j;

    // A yielded prefill waiting on its `finish()` unit reports 1 unit left to pickPrefill.
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(slot));
    // Uncancelled step in `.prefix_done` advances straight to `.done` without touching `pos`.
    try testing.expectEqual(Generator.PrefillJob.Step.done, try sp.job.?.step(0));
    try testing.expectEqual(@as(usize, 3), sp.job.?.pos);

    // If cancelled while yielded between last chunk and finish(), step() aborts with Cancelled
    // and salvages forwarded progress instead of running `finish()`.
    slot.cancelled.store(true, .release);
    try testing.expectError(error.Cancelled, sp.job.?.step(0));
    try testing.expectEqual(@as(usize, 3), slot.cancelled_prefill.forwarded);
}

test "decodeTickWith: interleaved prefill preserves per-model DecodeShare baselines and >MAX_DECODE_MODELS falls back unpartitioned" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var fast_model: LoadedModel = undefined;
    fast_model.config = &cfg;
    fast_model.handle = null;
    fast_model.prefix_cache = null;
    fast_model.vision_encoder = null;
    var slow_model: LoadedModel = undefined;
    slow_model.config = &cfg;
    slow_model.handle = null;
    slow_model.prefix_cache = null;
    slow_model.vision_encoder = null;

    var fast_slot = Slot.initForTest(std.testing.io, allocator, &fast_model);
    var slow_slot = Slot.initForTest(std.testing.io, allocator, &slow_model);
    for ([_]*Slot{ &fast_slot, &slow_slot }, 0..) |slot, idx| {
        slot.request_id = idx + 1;
        slot.state = .decoding;
    }
    var prefill_slot = Slot.initForTest(std.testing.io, allocator, &fast_model);
    const sp = try SlotPrefill.of(&sch, &prefill_slot);
    defer {
        allocator.destroy(sp);
        prefill_slot.prefill = null;
    }

    try sch.decoding.append(allocator, &fast_slot);
    try sch.decoding.append(allocator, &slow_slot);

    const fast_ns: u64 = 35 * ms;
    const slow_ns: u64 = 229 * ms;
    const RunCtx = struct {
        fast: *LoadedModel,
        extra_tail_ns: u64 = 0,
        last: ?*LoadedModel = null,
    };
    var rctx: RunCtx = .{ .fast = &fast_model };
    const runner = struct {
        fn run(c: *RunCtx, _: *Scheduler, batch: []*Slot) u64 {
            c.last = batch[0].model;
            const base: u64 = if (batch[0].model == c.fast) fast_ns else slow_ns;
            const tail = c.extra_tail_ns;
            c.extra_tail_ns = 0;
            return base + tail;
        }
    }.run;

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    // 1. Clean tick on fast_model (35ms): sets fast's baseline = 35ms, model_share charges fast 35ms (so slow runs next!).
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &rctx, runner));
    try testing.expectEqual(&fast_model, rctx.last.?);
    try testing.expectEqual(fast_ns, fast_slot.decode_ns);

    // 2. Interleaved prefill (100ms) followed by first post-prefill decode tick on slow_model (229ms, 0 tail):
    //    MUST NOT clamp slow_model to 2 * 35ms = 70ms!
    share.prefillRan(100 * ms);
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, &prefill_slot, &rctx, runner));
    try testing.expectEqual(&slow_model, rctx.last.?);
    try testing.expectEqual(slow_ns, slow_slot.decode_ns);
    try testing.expectEqual(@as(u64, 0), sp.ns);
    try testing.expectEqual(slow_ns, sp.hosted_ns);
    try testing.expectEqual(100 * ms, share.unit_ns);

    // Advance fast ticks until slow runs a second clean tick (establishing slow's 229ms baseline), then leave fast behind slow.
    share.ticks = null;
    while (true) {
        try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &rctx, runner));
        if (rctx.last.? == &slow_model) break;
    }
    // Slow just ran (229ms ahead of fast), so next pick is fast_model!
    const fast_before = fast_slot.decode_ns;
    const sp_ns_before = sp.ns;
    share.prefillRan(100 * ms);
    rctx.extra_tail_ns = 200 * ms; // 200ms prefill GPU tail lands on fast_model's 35ms tick (total 235ms)
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, &prefill_slot, &rctx, runner));
    try testing.expectEqual(&fast_model, rctx.last.?);
    // Split against fast_model's 35ms baseline: own = 70ms, unit tail = 165ms (NOT hidden by slow's 229ms baseline!).
    try testing.expectEqual(fast_before + 70 * ms, fast_slot.decode_ns);
    try testing.expectEqual(sp_ns_before + 165 * ms, sp.ns);
    try testing.expectEqual((100 + 165) * ms, share.unit_ns);

    // 3. >MAX_DECODE_MODELS (17 distinct active models) falls back to an unpartitioned tick so model #17 never starves.
    sch.decoding.clearRetainingCapacity();
    var many_models: [sched_policy.MAX_DECODE_MODELS + 1]LoadedModel = undefined;
    var many_slots: [sched_policy.MAX_DECODE_MODELS + 1]Slot = undefined;
    for (&many_models, &many_slots, 0..) |*m, *slot, idx| {
        m.* = undefined;
        m.config = &cfg;
        m.handle = null;
        m.prefix_cache = null;
        m.vision_encoder = null;
        slot.* = Slot.initForTest(std.testing.io, allocator, m);
        slot.request_id = 100 + idx;
        slot.state = .decoding;
        try sch.decoding.append(allocator, slot);
    }
    var seen_len: usize = 0;
    const count_runner = struct {
        fn run(out_len: *usize, _: *Scheduler, batch: []*Slot) u64 {
            out_len.* = batch.len;
            return 10 * ms;
        }
    }.run;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &seen_len, count_runner));
    try testing.expectEqual(sched_policy.MAX_DECODE_MODELS + 1, seen_len);
    try testing.expectEqual(@as(usize, 0), model_share.len);
    try testing.expectEqual(10 * ms, many_slots[sched_policy.MAX_DECODE_MODELS].decode_ns);
}

test "drainSlots handles more than 16 distinct model configs without OOB or UAF on overflow OOM" {
    const allocator = testing.allocator;
    const n_models = 20;
    var sch = submitTestScheduler(allocator, n_models);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    var cfgs: [n_models]ModelConfig = @splat(.{ .num_hidden_layers = 0 });
    var models: [n_models]LoadedModel = @splat(testSlotModel().*);
    for (&models, &cfgs, 0..) |*m, *cfg, i| {
        // Exercise duplicate config deduplication alongside >16 distinct configs.
        m.config = if (i == 17) &cfgs[0] else cfg;
        m.vision_encoder = null;
    }

    var drained: [n_models]*Slot = undefined;
    for (&models, &drained) |*m, *out| {
        const slot = try sch.submit(.{ .model = m, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        _ = sch.pending.orderedRemove(0);
        sch.complete(slot);
        out.* = slot;
    }
    for (drained) |expected| try testing.expectEqual(expected, sch.popCleanupLocked().?);
    try testing.expect(sch.cleanup_head == null and sch.cleanup_tail == null);
    drainSlots(&sch, &drained);

    // OOM on extra.append after the 16-entry stack buffer fills: must not UAF freed slots or leak.
    for (&models, &drained) |*m, *out| {
        const slot = try sch.submit(.{ .model = m, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        _ = sch.pending.orderedRemove(0);
        sch.complete(slot);
        out.* = slot;
    }
    for (drained) |expected| try testing.expectEqual(expected, sch.popCleanupLocked().?);
    try testing.expect(sch.cleanup_head == null and sch.cleanup_tail == null);
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    defer sch.allocator = allocator;
    drainSlots(&sch, &drained);
    try testing.expect(failing.has_induced_failure);
}

test "hosted narrow tick: eligibility, cross-model isolation, deferred finishSlot, and ModelDecodeShare credit" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;

    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_host = testTrunk("qwen3");
    t_host.expert_stream = null;
    var t_other = testTrunk("qwen3");
    t_other.expert_stream = null;

    var host_model: LoadedModel = undefined;
    host_model.config = &cfg;
    host_model.handle = arch_handle.fixtureHandle(&t_host);
    host_model.prefix_cache = null;
    host_model.vision_encoder = null;

    var other_model: LoadedModel = undefined;
    other_model.config = &cfg;
    other_model.handle = arch_handle.fixtureHandle(&t_other);
    other_model.prefix_cache = null;
    other_model.vision_encoder = null;

    var host_slot = Slot.initForTest(std.testing.io, allocator, &host_model);
    host_slot.request_id = 1;
    host_slot.state = .decoding;

    var other_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    other_slot.request_id = 2;
    other_slot.state = .decoding;

    var vision_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    vision_slot.request_id = 3;
    vision_slot.state = .decoding;
    vision_slot.ctx.vision_embeddings = .{ .ctx = @ptrFromInt(0x100) };

    const host_id = @intFromPtr(&host_model);
    const other_id = @intFromPtr(&other_model);

    // 1. Eligibility rules: excludes host_model itself and slots with vision_embeddings.
    try testing.expect(!isHostedSlotEligible(&host_slot, host_id));
    try testing.expect(isHostedSlotEligible(&other_slot, host_id));
    try testing.expect(!isHostedSlotEligible(&vision_slot, host_id));

    try sch.decoding.append(allocator, &host_slot);
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    try sch.decoding.append(allocator, &vision_slot);
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    try sch.decoding.append(allocator, &other_slot);
    try testing.expect(hasReadyHostedSlot(&sch, host_id));

    // 2. Seed ModelDecodeShare with both models; hosted tick must run ONLY other_slot, bump work_epoch,
    //    credit other_slot.decode_ns and model_share, leave host_slot untouched, and defer finishSlot cleanly.
    var model_share: sched_policy.ModelDecodeShare = .{};
    _ = model_share.pick(&.{ host_id, other_id });
    model_share.record(host_id, 40 * ms);
    const epoch_before = sch.work_epoch;

    const Ctx = struct {
        ran_count: usize = 0,
        saw_only_other: bool = true,
        host_in_pass_zero: bool = true,
        other_slot_ptr: *Slot,
        host_slot_ptr: *Slot,
    };
    var rctx: Ctx = .{ .other_slot_ptr = &other_slot, .host_slot_ptr = &host_slot };
    const runner = struct {
        fn run(c: *Ctx, s: *Scheduler, batch: []*Slot) u64 {
            c.ran_count += 1;
            if (batch.len != 1 or batch[0] != c.other_slot_ptr) c.saw_only_other = false;
            if (c.host_slot_ptr.in_pass.load(.acquire) != 0) c.host_in_pass_zero = false;
            // Simulate finishSlot during a hosted tick: must defer instead of touching native state / cache.
            const was = s.in_hosted_tick;
            s.in_hosted_tick = true;
            defer s.in_hosted_tick = was;
            slot_outcome.finishSlot(s, batch[0], "stop");
            return 25 * ms;
        }
    }.run;

    const got_ns = runHostedNarrowTickWith(&sch, &model_share, host_id, &rctx, runner);
    try testing.expectEqual(@as(?u64, 25 * ms), got_ns);
    try testing.expectEqual(@as(usize, 1), rctx.ran_count);
    try testing.expect(rctx.saw_only_other);
    try testing.expect(rctx.host_in_pass_zero);
    try testing.expect(sch.work_epoch > epoch_before);
    try testing.expectEqual(@as(u64, 0), host_slot.decode_ns);
    try testing.expectEqual(25 * ms, other_slot.decode_ns);
    try testing.expectEqual(@as(u64, 1), sch.hosted_ticks_total);
    try testing.expectEqual(25 * ms, sch.hosted_ns_total);
    // Deferred finish stopped other_slot from joining further hosted ticks without marking finished yet!
    try testing.expect(!other_slot.finished);
    try testing.expectEqualStrings("stop", other_slot.deferred_finish_reason.?);
    try testing.expect(!other_slot.joinsTick());
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    // ModelDecodeShare retained host_id and credited other_id with 25ms (host=15ms, other=0ms after rebase).
    try testing.expectEqual(@as(usize, 2), model_share.len);
    try testing.expectEqual(@as(u32, 0), other_slot.in_pass.load(.acquire));

    // 3. Top-level cullDecodingWith drains deferred_finish_reason via finishSlot.
    cullDecodingWith(&sch, struct {
        fn noop(_: *Scheduler, _: *Slot) void {}
    }.noop);
    try testing.expect(other_slot.finished);
    try testing.expectEqualStrings("stop", other_slot.finish_reason);
    try testing.expectEqual(@as(?[]const u8, null), other_slot.deferred_finish_reason);
}

test "decodeTickWithHosted: overlapped hosted_ns has 0 overshoot while overshooting hosted_ns subtracts only overshoot from host accounting" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;

    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_host = testTrunk("qwen3");
    t_host.expert_stream = null;
    var t_other = testTrunk("qwen3");
    t_other.expert_stream = null;

    var host_model: LoadedModel = undefined;
    host_model.config = &cfg;
    host_model.handle = arch_handle.fixtureHandle(&t_host);
    host_model.prefix_cache = null;
    host_model.vision_encoder = null;

    var other_model: LoadedModel = undefined;
    other_model.config = &cfg;
    other_model.handle = arch_handle.fixtureHandle(&t_other);
    other_model.prefix_cache = null;
    other_model.vision_encoder = null;

    var host_slot = Slot.initForTest(std.testing.io, allocator, &host_model);
    host_slot.request_id = 10;
    host_slot.state = .decoding;

    var other_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    other_slot.request_id = 20;
    other_slot.state = .decoding;

    try sch.decoding.append(allocator, &host_slot);
    try sch.decoding.append(allocator, &other_slot);

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    var fill_ctx: FillWaitCtx = .{
        .sch = &sch,
        .model_share = &model_share,
    };

    const host_id = @intFromPtr(&host_model);
    const other_id = @intFromPtr(&other_model);
    const Ctx = struct {
        fill_ctx: *FillWaitCtx,
        model_share: *sched_policy.ModelDecodeShare,
        host_id: usize,
        overshoot_ns: u64,
        ran_model: usize = 0,
    };
    const runner = struct {
        fn run(c: *Ctx, s: *Scheduler, batch: []*Slot) u64 {
            c.ran_model = @intFromPtr(batch[0].model);
            // Simulate 3 hosted ticks of 50ms each (= 150ms) inside host_model's 220ms decode tick.
            for (0..3) |_| {
                const h_ns = runHostedNarrowTickWith(s, c.model_share, c.host_id, {}, struct {
                    fn hosted(_: void, _: *Scheduler, _: []*Slot) u64 {
                        return 50 * ms;
                    }
                }.hosted).?;
                c.fill_ctx.hosted_ns +|= h_ns;
                c.fill_ctx.hosted_ticks += 1;
            }
            if (c.overshoot_ns > 0) FillWaitCtx.noteOvershoot(c.fill_ctx, c.overshoot_ns);
            return 220 * ms;
        }
    }.run;

    // 1. Overlapped case (`hosted_ns <= fill_ns`, 0 overshoot): host keeps full 220ms (NO double-subtraction!).
    var rctx_overlap: Ctx = .{ .fill_ctx = &fill_ctx, .model_share = &model_share, .host_id = host_id, .overshoot_ns = 0 };
    try testing.expect(decodeTickWithHosted(&sch, &active, &share, &model_share, &last_decode_model, null, &fill_ctx, &rctx_overlap, runner));
    try testing.expectEqual(host_id, rctx_overlap.ran_model);
    try testing.expectEqual(220 * ms, host_slot.decode_ns);
    try testing.expectEqual(150 * ms, other_slot.decode_ns);
    // ModelDecodeShare: host=220ms, other=150ms -> other is behind by 70ms -> picked next!
    try testing.expectEqual(@as(?usize, other_id), model_share.pick(&.{ host_id, other_id }));
    // DecodeShare recorded host's true 220ms clean baseline (not falsely shrunk to 70ms).
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(host_id, 220 * ms));

    // 2. Overshot case (`hosted_ns > fill_ns`, 150ms hosted with 100ms overshoot past SSD read):
    //    host gets 220ms - 100ms = 120ms; hosted slot gets full 150ms.
    host_slot.decode_ns = 0;
    other_slot.decode_ns = 0;
    share = .{};
    model_share = .{};
    last_decode_model = null;
    var rctx_over: Ctx = .{ .fill_ctx = &fill_ctx, .model_share = &model_share, .host_id = host_id, .overshoot_ns = 100 * ms };
    try testing.expect(decodeTickWithHosted(&sch, &active, &share, &model_share, &last_decode_model, null, &fill_ctx, &rctx_over, runner));
    try testing.expectEqual(host_id, rctx_over.ran_model);
    try testing.expectEqual(120 * ms, host_slot.decode_ns);
    try testing.expectEqual(150 * ms, other_slot.decode_ns);
    // ModelDecodeShare: other=150ms, host=120ms -> host is 30ms behind -> picked next!
    try testing.expectEqual(@as(?usize, host_id), model_share.pick(&.{ host_id, other_id }));
    // DecodeShare recorded host's clean baseline as 120ms -> 2 * 120ms = 240ms cap -> 300ms tick yields 60ms tail!
    share.prefillRan(100 * ms);
    try testing.expectEqual(60 * ms, share.decodeRanFor(host_id, 300 * ms));
}

test "hosted finishSlot preserves MLX error latch for sibling slots and cleanupSlot applies deferred_finish_error before cancel commit" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_mod = testTrunk("qwen3");
    var m: LoadedModel = undefined;
    m.config = &cfg;
    m.handle = arch_handle.fixtureHandle(&t_mod);
    m.prefix_cache = null;
    m.vision_encoder = null;

    // 1. Hosted finishSlot peeks the global MLX error latch WITHOUT clearing it, so sibling slots still see the
    //    latched error at `mlx.checkLatch()` / `failTick`.
    var s0 = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s0.error_code) |e| allocator.free(e);
    s0.request_id = 1;
    s0.state = .decoding;
    var s1 = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s1.error_code) |e| allocator.free(e);
    s1.request_id = 2;
    s1.state = .decoding;

    const had_err = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_err);
    mlx.latchError("[test] simulated metal error during hosted tick");
    try testing.expect(mlx.errorPending());

    {
        const was_hosted = sch.in_hosted_tick;
        sch.in_hosted_tick = true;
        defer sch.in_hosted_tick = was_hosted;
        slot_outcome.finishSlot(&sch, &s0, "stop");
        // Latch MUST remain pending so sibling `s1` and `runHostedNarrowTick`'s `mlx.checkLatch()` still fail!
        try testing.expect(mlx.errorPending());
        try testing.expectEqualStrings("stop", s0.deferred_finish_reason.?);
        try testing.expect(s0.deferred_finish_error != null);
    }
    var batch = [_]*Slot{ &s0, &s1 };
    mlx.checkLatch() catch |err| failTick(&batch, err, "[hosted-test]");
    mlx.dropLatchedErrorUnless(had_err);
    try testing.expect(!mlx.errorPending());
    try testing.expect(s0.error_code != null);
    try testing.expect(s1.error_code != null);

    // 2. Cancel race before `cullDecodingWith`: cleanupSlot must preserve `deferred_finish_error` and mark the
    //    slot errored BEFORE checking `s.error_code == null` so corrupted KV is never committed.
    var s_race = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s_race.error_code) |e| allocator.free(e);
    s_race.request_id = 3;
    s_race.state = .decoding;
    s_race.cancelled.store(true, .release);
    s_race.deferred_finish_reason = "stop";
    s_race.deferred_finish_error = "MlxError";
    try testing.expect(s_race.error_code == null);

    cleanupSlot(&sch, &s_race);
    try testing.expectEqualStrings("MlxError", s_race.error_code.?);
    try testing.expectEqual(@as(?[]const u8, null), s_race.deferred_finish_reason);
    try testing.expectEqual(@as(?[]const u8, null), s_race.deferred_finish_error);
    try testing.expect(!s_race.committed_at_cull);
    try testing.expect(!s_race.finished);
}

test "loopGuardTick defers thinkBoundTick and closeThoughtOnLoop during hosted ticks without firing commitForcedTokens" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_mod = testTrunk("qwen3");
    var m: LoadedModel = undefined;
    m.config = &cfg;
    m.handle = arch_handle.fixtureHandle(&t_mod);
    m.prefix_cache = null;
    m.vision_encoder = null;

    var slot = Slot.initForTest(std.testing.io, allocator, &m);
    slot.request_id = 42;
    slot.state = .decoding;

    const forced = [_]u32{ 99, 100 };
    var tb: mtp_plan.ThinkBound = .{
        .budget = 4,
        .opener_id = 10,
        .closer_id = 100,
        .forced = &forced,
        .in_think = true,
    };

    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.loop_guard = .{};
    gen.loop_guard_start = 0;
    gen.completion_tokens = 4;
    gen.max_tokens = 64;
    gen.think_closed_by_loop = false;
    gen.sampling = .{ .think_bound = &tb };
    slot.legacy_gen = gen;
    defer {
        slot.legacy_gen.?.generated_ids.deinit(allocator);
        slot.legacy_gen = null;
    }
    try slot.legacy_gen.?.generated_ids.appendSlice(allocator, &.{ 1, 2, 3, 4 });

    // `isHostedSlotEligible` sees `tb.wouldBeDue` and refuses before even entering a hosted tick.
    try testing.expect(!isHostedSlotEligible(&slot, 0x9999));

    // Direct `loopGuardTick` while `in_hosted_tick` defers without firing `tb` or calling `commitForcedTokens`!
    sch.in_hosted_tick = true;
    try testing.expect(try loopGuardTick(&sch, &slot, &slot.legacy_gen.?));
    sch.in_hosted_tick = false;
    try testing.expect(!tb.fired);
    try testing.expect(slot.hosted_needs_toplevel);
    try testing.expect(!slot.finished);
    try testing.expectEqual(@as(?[]const u8, null), slot.deferred_finish_reason);

    // Repetition loop inside an open think block during a hosted tick also defers without cutting or calling commitForcedTokens.
    tb.budget = 1000;
    tb.cursor = 0;
    tb.count = 0;
    tb.fired = false;
    slot.hosted_needs_toplevel = false;
    slot.legacy_gen.?.generated_ids.clearRetainingCapacity();
    for (0..50) |_| try slot.legacy_gen.?.generated_ids.appendSlice(allocator, &.{ 7, 8, 9 });
    slot.legacy_gen.?.completion_tokens = @intCast(slot.legacy_gen.?.generated_ids.items.len);
    slot.legacy_gen.?.max_tokens = 512;
    slot.legacy_gen.?.loop_guard = .{};

    sch.in_hosted_tick = true;
    try testing.expect(try loopGuardTick(&sch, &slot, &slot.legacy_gen.?));
    sch.in_hosted_tick = false;
    try testing.expect(!tb.fired);
    try testing.expect(!slot.legacy_gen.?.think_closed_by_loop);
    try testing.expect(slot.hosted_needs_toplevel);
    try testing.expectEqual(@as(?[]const u8, null), slot.deferred_finish_reason);
    try testing.expect(!isHostedSlotEligible(&slot, 0x9999));
}

test "allowsHostedNarrow rejects Cooler loads without plans and rejects drafter diag or oversized copy rows" {
    const allocator = testing.allocator;
    const cooler_side = @import("cooler_side.zig");
    const registry = @import("arch/registry.zig");

    if (comptime @hasField(registry.Tag, "qwen4")) {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        cooler_side.forTest(&cfg, true);
        var trunk_q = testTrunk("qwen4_exp");
        trunk_q.config = cfg;
        trunk_q.s = mlx.engine.stream();
        trunk_q.arch_state.qwen4.plans = null;
        var m: LoadedModel = undefined;
        m.config = &cfg;
        m.handle = arch_handle.fixtureHandle(&trunk_q);
        m.prefix_cache = null;
        m.vision_encoder = null;
        var s = Slot.initForTest(std.testing.io, allocator, &m);
        s.state = .decoding;
        try testing.expect(!sched.allowsHostedNarrow(&s));
    }
    if (comptime @hasField(registry.Tag, "hy4flash")) {
        const hy4_model = @import("hy4flash/hy4_model.zig");
        const hy4_plan = @import("hy4flash/hy4_plan.zig");
        const hy4_fwd = @import("hy4flash/hy4_forward.zig");
        const core = @import("tensor/core.zig");
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        cooler_side.forTest(&cfg, true);
        var trunk_h = testTrunk("hy_v4_flash");
        trunk_h.config = cfg;
        trunk_h.s = mlx.engine.stream();
        var hm: hy4_model.Model = undefined;
        hm.plans = null;
        trunk_h.arch_state.hy4flash.model = &hm;
        var m: LoadedModel = undefined;
        m.config = &cfg;
        m.handle = arch_handle.fixtureHandle(&trunk_h);
        m.prefix_cache = null;
        m.vision_encoder = null;
        var s = Slot.initForTest(std.testing.io, allocator, &m);
        s.state = .decoding;
        // plans == null on Cooler load -> refused!
        try testing.expect(!sched.allowsHostedNarrow(&s));

        var fake_na: core.NarrowArena = undefined;
        var fake_drafter: @import("hy4flash/hy4_dfly.zig").Drafter = undefined;
        var fake_plans: hy4_plan.Plans = .{ .gpa = allocator, .reach = 1, .kv = s.cache.config, .drafter = &fake_drafter };
        fake_plans.host.narrow_arena = &fake_na;
        hm.plans = &fake_plans;
        var g: Generator = undefined;
        g.drafter_on = true;
        g.drafter_diag = .off;
        g.drafter_copy_rows = null;
        s.legacy_gen = g;
        defer s.legacy_gen = null;
        // Default drafter_copy (copy_rows == null, diag == .off) -> allowed!
        try testing.expect(sched.allowsHostedNarrow(&s));
        // drafter_diag != .off -> refused!
        s.legacy_gen.?.drafter_diag = .{ .rows = 12 };
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .sweep;
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .off;
        // Oversized drafter_copy_rows -> refused!
        s.legacy_gen.?.drafter_copy_rows = @as(usize, @intCast(hy4_fwd.verify_rows_max)) + 1;
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_copy_rows = @as(usize, @intCast(hy4_fwd.verify_rows_max));
        try testing.expect(sched.allowsHostedNarrow(&s));
    }
    if (comptime @hasField(registry.Tag, "dsv41")) {
        const dsv41_model = @import("dsv41/dsv41_model.zig");
        const dsv41_plan = @import("dsv41/dsv41_plan.zig");
        const core = @import("tensor/core.zig");
        var cfg: ModelConfig = .{ .model_type = "deepseek_v41" };
        cooler_side.forTest(&cfg, true);
        var trunk_d = testTrunk("deepseek_v41");
        trunk_d.config = cfg;
        trunk_d.s = mlx.engine.stream();
        var dm: dsv41_model.Model = undefined;
        dm.plans = null;
        dm.dspark = null;
        dm.serves_rows = false;
        dm.joined_rows_cap = 0;
        dm.logits_rows = 8;
        dm.cfg = .{ .dspark = .{ .block = 3 } };
        trunk_d.arch_state.dsv41.model = &dm;
        var m: LoadedModel = undefined;
        m.config = &cfg;
        m.handle = arch_handle.fixtureHandle(&trunk_d);
        m.prefix_cache = null;
        m.vision_encoder = null;
        var s = Slot.initForTest(std.testing.io, allocator, &m);
        s.state = .decoding;
        // plans == null on Cooler load -> refused!
        try testing.expect(!sched.allowsHostedNarrow(&s));

        var fake_na: core.NarrowArena = undefined;
        var fake_plans: dsv41_plan.Plans = .{ .gpa = allocator, .reach = 1, .joined = dm.servedJoinedRows() };
        fake_plans.sample.planned = true;
        fake_plans.host.narrow_arena = &fake_na;
        dm.plans = &fake_plans;
        const fake_dspark: @TypeOf(dm.dspark.?) = undefined;
        dm.dspark = fake_dspark;
        var g: Generator = undefined;
        g.drafter_on = true;
        g.drafter_diag = .off;
        g.drafter_copy_rows = null;
        s.legacy_gen = g;
        defer s.legacy_gen = null;
        const vmax = dsv41_plan.groupVerifyMax(&dm);
        try testing.expect(sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .{ .rows = 12 };
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .off;
        s.legacy_gen.?.drafter_copy_rows = vmax + 1;
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_copy_rows = vmax;
        try testing.expect(sched.allowsHostedNarrow(&s));
    }
}

test "complete queues FIFO without allocating under FailingAllocator and never runs deinit off the inference thread" {
    const allocator = testing.allocator;
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn completeAll(sch: *Scheduler, slots: []const *Slot) void {
            for (slots) |s| sch.complete(s);
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    Probe.frees = 0;
    Probe.off_thread_frees = 0;
    vision_queue.slot_vision_free_test_hook = Probe.free;
    defer vision_queue.slot_vision_free_test_hook = null;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.prefilling.deinit(allocator);

    var slots: [3]*Slot = undefined;
    {
        var built: usize = 0;
        errdefer for (slots[0..built]) |s| s.deinit();
        for (&slots, 1..) |*out, rid| {
            const slot = try sch.initSlot(.{
                .model = &model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            });
            slot.request_id = rid;
            out.* = slot;
            built += 1;
            try sch.decoding.append(allocator, slot);
        }
    }

    // Arm FailingAllocator with zero spare budget BEFORE complete() runs on a connection thread.
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    defer sch.allocator = allocator;

    const conn = try std.Thread.spawn(.{}, Probe.completeAll, .{ &sch, &slots });
    conn.join();

    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    try testing.expectEqual(@as(usize, 0), Probe.frees);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);

    // Inference thread drains in strict FIFO order (1, 2, 3) with queue settled afterward.
    sch.allocator = allocator;
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    try testing.expectEqual(@as(usize, 3), take.cleanup_n);
    try testing.expectEqual(@as(u64, 1), batch[0].request_id);
    try testing.expectEqual(@as(u64, 2), batch[1].request_id);
    try testing.expectEqual(@as(u64, 3), batch[2].request_id);
    drainSlots(&sch, batch[0..take.cleanup_n]);
    try testing.expectEqual(@as(usize, 3), Probe.frees);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
}

test "waitPassesOut wakes promptly via pass_cond without 1 ms polling and never loses a concurrent wakeup" {
    const io = testing.io;
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(io, allocator);
    var slot = Slot.initForTest(io, allocator, testSlotModel());
    slot.cancelled = .init(true);

    const Worker = struct {
        sch: *Scheduler,
        slot: *Slot,
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        round: u32 = 0,
        wait_for_register: bool = false,
        stop: bool = false,

        fn run(self: *@This()) void {
            var seen: u32 = 0;
            while (true) {
                var wait_reg = false;
                {
                    self.mu.lockUncancelable(self.sch.io);
                    defer self.mu.unlock(self.sch.io);
                    while (self.round == seen and !self.stop) {
                        self.cond.waitUncancelable(self.sch.io, &self.mu);
                    }
                    if (self.stop) return;
                    seen = self.round;
                    wait_reg = self.wait_for_register;
                }
                if (wait_reg) {
                    var waiting: @import("test_wait.zig").Bounded = .{ .what = "waiter to register in pass_waiters" };
                    while (self.sch.pass_waiters.load(.acquire) == 0) {
                        waiting.tick() catch return;
                    }
                }
                self.sch.leavePass(self.slot);
            }
        }
    };

    var worker: Worker = .{ .sch = &sch, .slot = &slot };
    const t = try std.Thread.spawn(.{}, Worker.run, .{&worker});
    defer {
        worker.mu.lockUncancelable(io);
        worker.stop = true;
        worker.cond.broadcast(io);
        worker.mu.unlock(io);
        t.join();
    }

    // 1. Prompt wakeup: 500 forced condvar wakeups would take >= 500 ms with 1 ms polling.
    const prompt_rounds: u32 = 500;
    var sw = io_util.Stopwatch.init(io);
    var round: u32 = 0;
    while (round < prompt_rounds) : (round += 1) {
        slot.in_pass.store(1, .release);
        worker.mu.lockUncancelable(io);
        worker.wait_for_register = true;
        worker.round += 1;
        worker.cond.signal(io);
        worker.mu.unlock(io);
        sch.quiesce(&slot);
    }
    const elapsed_ns = sw.read();
    try testing.expect(elapsed_ns < 250 * std.time.ns_per_ms);

    // 2. Dekker race stress: 4000 unguarded concurrent leavePass vs waitPassesOut rounds.
    var r: u32 = 0;
    while (r < 4000) : (r += 1) {
        slot.in_pass.store(1, .release);
        worker.mu.lockUncancelable(io);
        worker.wait_for_register = false;
        worker.round += 1;
        worker.cond.signal(io);
        worker.mu.unlock(io);
        sch.quiesce(&slot);
    }
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));

    // 3. endPrefillPass also wakes a blocked waiter on pass_cond.
    var prefill_slot = Slot.initForTest(io, allocator, testSlotModel());
    prefill_slot.cancelled = .init(true);
    defer sch.prefilling.deinit(allocator);
    try sch.prefilling.ensureUnusedCapacity(allocator, 1);
    sch.queue_mu.lockUncancelable(io);
    _ = admitForPrefillLocked(&sch, &prefill_slot);
    sch.queue_mu.unlock(io);

    const end_thread = try std.Thread.spawn(.{}, struct {
        fn run(s: *Scheduler, sl: *Slot) void {
            var waiting: @import("test_wait.zig").Bounded = .{ .what = "quiesce to wait on prefill in_pass" };
            while (s.pass_waiters.load(.acquire) == 0) waiting.tick() catch return;
            endPrefillPass(s, sl);
        }
    }.run, .{ &sch, &prefill_slot });
    sch.quiesce(&prefill_slot);
    end_thread.join();
    try testing.expectEqual(@as(u32, 0), prefill_slot.in_pass.load(.acquire));
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));
}

test "two schedulers hold distinct Services and test seams without cross-talk" {
    const Probes = struct {
        var hits_a: u32 = 0;
        var hits_b: u32 = 0;

        fn fitsTrue(
            _: *const model_mod.ModelConfig,
            _: usize,
            _: u32,
            _: trunk.KVQuantConfig,
            _: bool,
            _: u64,
            _: u64,
            _: bool,
            _: bool,
            _: CheckpointPlan,
        ) bool {
            return true;
        }

        fn fitsFalse(
            _: *const model_mod.ModelConfig,
            _: usize,
            _: u32,
            _: trunk.KVQuantConfig,
            _: bool,
            _: u64,
            _: u64,
            _: bool,
            _: bool,
            _: CheckpointPlan,
        ) bool {
            return false;
        }

        fn noteA() void {
            hits_a += 1;
        }

        fn noteB() void {
            hits_b += 1;
        }
    };

    Probes.hits_a = 0;
    Probes.hits_b = 0;
    var shutdown_a = std.atomic.Value(bool).init(false);
    var shutdown_b = std.atomic.Value(bool).init(true);

    var sch_a = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var sch_b = Scheduler.initForTest(std.testing.io, std.testing.allocator);

    try testing.expect(sch_a.services.admission.fits == null);
    try testing.expect(sch_b.services.admission.fits == null);
    try testing.expect(sch_a.services.shutdown_flag == null);
    try testing.expect(sch_b.services.shutdown_flag == null);

    sch_a.services = .{
        .admission = .{ .fits = &Probes.fitsTrue },
        .activity = .{ .note_activity = &Probes.noteA },
        .shutdown_flag = &shutdown_a,
    };
    sch_b.services = .{
        .admission = .{ .fits = &Probes.fitsFalse },
        .activity = .{ .note_activity = &Probes.noteB },
        .shutdown_flag = &shutdown_b,
    };

    sch_a.setEndTurnForTest(.{ .cache_key = 11, .after = 3 });
    sch_b.setCancelAfterChunksForTest(2);

    var cfg: model_mod.ModelConfig = .{};
    try testing.expect(sch_a.services.admission.fits.?(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try testing.expect(!sch_b.services.admission.fits.?(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try testing.expect(!sch_a.services.shutdownRequested());
    try testing.expect(sch_b.services.shutdownRequested());

    sch_a.services.activity.noteActivity();
    try testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try testing.expectEqual(@as(u32, 0), Probes.hits_b);

    sch_b.services.activity.noteActivity();
    try testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try testing.expectEqual(@as(u32, 1), Probes.hits_b);

    try testing.expectEqual(@as(?u32, 3), if (sch_a.end_turn_for_test) |e| e.after else null);
    try testing.expectEqual(@as(?EndTurnForTest, null), sch_b.end_turn_for_test);
    try testing.expectEqual(@as(?u32, null), sch_a.cancel_after_chunks_for_test);
    try testing.expectEqual(@as(?u32, 2), sch_b.cancel_after_chunks_for_test);
}
