//! Plan 05 — multi-model registry. Owns the discovery list and a set of
//! `LoadedModel` entries (loaded + unloaded). Provides refcounted access via
//! `ensureLoaded`/`release` so the per-request handler in `server.zig` can
//! route to the right model without globals, and so the inference thread
//! can swap which model's weights are "current" between scheduler ticks.
//!
//! Phase A scope: skeleton — types, bookkeeping (refcount, LRU clock,
//! summed-bytes accounting), snapshot for `/v1/models`. `ensureLoaded`
//! accepts already-`.ready` entries and waits on `.loading` ones; the
//! cold-load posting path that promotes `.unloaded` → `.loading` → `.ready`
//! lives in Phase D where the scheduler hook lands. Test helpers exercise
//! the bookkeeping without touching mlx.
//!
//! Threading model: connection threads call `ensureLoaded`/`release`. The
//! inference thread (Phase D) sees `.loading` work items via the same
//! `vision_queue`/`embed_queue`-shaped channel; cold-load completion
//! broadcasts on `state_cond` so blocked callers wake.

const std = @import("std");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const expert_quant = @import("expert_quant.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const vision_mod = @import("media_types.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const tokenize_cache_mod = @import("text_chat.zig").tokenize_cache;
const token_mask_mod = @import("text_chat.zig").token_mask;
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const model_discovery = @import("model_discovery.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const model_settings = @import("model_settings.zig");
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");
const arch_drafter = @import("arch/drafter.zig");
const log = @import("log.zig");
const pack_state = @import("pack_state.zig");
const runtime_state = @import("runtime_state.zig");
const residency_policy = @import("billing/residency.zig");
const fast_model_mod = @import("fast_model.zig");

pub const FastModelMode = fast_model_mod.FastModelMode;
pub const FastModelResolution = fast_model_mod.FastModelResolution;

/// Default KV/context reserve ceiling (512 MiB) added when estimating real (>= 64 MiB) unloaded fast models.
pub const DEFAULT_FAST_MODEL_KV_RESERVE_BYTES: u64 = 512 << 20;
const FAST_MODEL_REAL_PACK_THRESHOLD_BYTES: u64 = 64 << 20;

/// Optional sizing & logging parameters for `ModelRegistry.resolveFastModelWithProbe` and `canFitBesideLoaded`.
pub const FastModelProbe = struct {
    /// Total estimated footprint (weights + KV/context reserve). Null derives from `defaultFastModelEstimateBytes`.
    estimate_bytes: ?u64 = null,
    /// Extra KV/context reserve bytes added when `estimate_bytes` is null (0 = auto proportional up to 512 MiB for >= 64 MiB packs).
    kv_reserve_bytes: u64 = 0,
    /// Whether the fast model runs on the static billing ledger (false conservatively enforces both caps).
    on_ledger: bool = false,
    /// When true, logs a single info line per `(residency_gen, fast_id)` on `fallback_no_headroom`.
    log_fallback: bool = false,
};

/// Conservative footprint estimate for an unloaded fast model: weights + 10% overhead + KV/context reserve.
/// Returns 0 when `entry.bytes_on_disk` is unknown or zero (which fails closed in headroom checks).
pub fn defaultFastModelEstimateBytes(entry: *const LoadedModel, kv_reserve_bytes: u64) u64 {
    const disk = entry.bytes_on_disk orelse return 0;
    if (disk == 0) return 0;
    const reserve = if (kv_reserve_bytes > 0)
        kv_reserve_bytes
    else if (disk >= FAST_MODEL_REAL_PACK_THRESHOLD_BYTES)
        @min(DEFAULT_FAST_MODEL_KV_RESERVE_BYTES, disk / 4)
    else
        0;
    return disk +| (disk / 10) +| reserve;
}

/// Bumped every time a model becomes `.ready`; readers compare against the value they last acted on.
pub inline fn loadGeneration() *std.atomic.Value(u64) {
    return &runtime_state.shared().model_load_generation;
}

const arch_handle = @import("arch/handle.zig");
const Weights = model_weights.Weights;
pub const ModelConfig = model_mod.ModelConfig;
pub const Tokenizer = tokenizer_mod.Tokenizer;
pub const ChatConfig = chat_mod.ChatConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const mtp_depth_bounds = @import("mtp_depth_bounds.zig");
const HotPrefixCache = prefix_cache_mod.HotPrefixCache;
const TokenizeCache = tokenize_cache_mod.TokenizeCache;

/// Lifecycle of an entry. State transitions are guarded by `ModelRegistry.mutex`;
/// the inference thread writes, connection threads read under the same lock and
/// wait on `state_cond` for transitions.
pub const LoadState = enum {
    /// Discovered but never loaded — no GPU memory committed. ensureLoaded
    /// promotes to `.loading` (Phase D).
    unloaded,
    /// Inference thread is faulting weights / building the Trunk.
    /// ensureLoaded callers block on `state_cond`.
    loading,
    /// Live in GPU memory. Refcounted; safe to use for inference.
    ready,
    /// Load failed. `error_name` is populated; ensureLoaded returns
    /// `error.LoadFailed` until the entry resets.
    error_state,
    /// LRU eviction in progress. Refcount must be 0 before the inference
    /// thread enters this state.
    evicting,
};

/// One discovered + possibly-loaded model. The mlx-allocating fields
/// (weights/transformer/vision_encoder/drafter) are optional so a stub
/// entry can exist for `unloaded`/`error_state`/`loading` without faking
/// half-built mlx state.
/// Immutable tokenizer-dependent data, owned by the loaded model. A marker
/// has one lifetime even when different rendered prompts select it.
pub const ReasoningMarker = struct {
    arena: std.heap.ArenaAllocator,
    text: []const u8,
    atomic: ?u32,
    open_candidates: []const u32,
    close_candidates: []const u32,
    suffix: []const rp_mod.SuffixRun,
    tokens: []const u32,

    fn init(gpa: std.mem.Allocator, tok: *const Tokenizer, tb: *const token_mask_mod.TokenBytes, marker: []const u8) !ReasoningMarker {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var open: std.ArrayList(u32) = .empty;
        var close: std.ArrayList(u32) = .empty;
        const eos_id = tb.eosId();
        for (tb.bytesSlice(), 0..) |maybe, id| {
            const bytes = maybe orelse continue;
            if (eos_id != null and id == eos_id.?) continue;
            if (rp_mod.openerCandidateBytesMatch(marker, bytes)) try open.append(a, @intCast(id));
            if (std.mem.indexOf(u8, bytes, marker) != null) try close.append(a, @intCast(id));
        }
        const suffixes = try a.alloc(rp_mod.SuffixRun, marker.len);
        @memset(suffixes, .{ .offset = 0, .len = 0 });
        var tokens: std.ArrayList(u32) = .empty;
        for (0..marker.len) |k| {
            const ids = try tok.encode(gpa, marker[k..]);
            defer gpa.free(ids);
            if (ids.len == 0 or ids.len > rp_mod.MAX_FORCED_TOKENS) continue;
            const decoded = try tok.decode(gpa, ids);
            defer gpa.free(decoded);
            if (!std.mem.eql(u8, decoded, marker[k..])) continue;
            suffixes[k] = .{ .offset = @intCast(tokens.items.len), .len = @intCast(ids.len) };
            try tokens.appendSlice(a, ids);
        }
        const owned_text = try a.dupe(u8, marker);
        const open_ids = try open.toOwnedSlice(a);
        const close_ids = try close.toOwnedSlice(a);
        const owned_tokens = try tokens.toOwnedSlice(a);
        return .{
            .arena = arena,
            .text = owned_text,
            .atomic = tok.specialTokenId(marker),
            .open_candidates = open_ids,
            .close_candidates = close_ids,
            .suffix = suffixes,
            .tokens = owned_tokens,
        };
    }
};

/// Numeric context diagnostics shared by load refusals and per-request admission.
pub const MemoryContextRefusal = struct {
    requested: u64,
    maximum: u32,
    needed: u64,
    available: u64,
    kv_bits: u64,
    chunk: u64,
    /// The max_tokens the request asked, and the largest that its bill fits (0: the prompt alone does not fit).
    asked_max_tokens: u32 = 0,
    fitting_max_tokens: u32 = 0,
    /// A published pack of this model is smaller (`ModelConfig.smaller_pack`); false names none.
    smaller_pack: bool = false,
};

/// One model's SSD prefix tier as the inference thread last saw it: the budget, bytes in use, entry
/// count and bytes written since the tier opened. A sequence lock keeps a reader's numbers from one publish.
pub const DiskStats = struct {
    pub const Snapshot = struct {
        budget: u64 = 0,
        used: u64 = 0,
        entries: u64 = 0,
        written: u64 = 0,
        /// The fingerprint directory the tier lives in, as a number; 0 with no tier.
        namespace: u64 = 0,
    };

    seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    budget: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    used: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    entries: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    written: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    namespace: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Inference thread only (the single writer).
    pub fn publish(self: *DiskStats, snap: Snapshot) void {
        _ = self.seq.fetchAdd(1, .seq_cst);
        self.budget.store(snap.budget, .seq_cst);
        self.used.store(snap.used, .seq_cst);
        self.entries.store(snap.entries, .seq_cst);
        self.written.store(snap.written, .seq_cst);
        self.namespace.store(snap.namespace, .seq_cst);
        _ = self.seq.fetchAdd(1, .seq_cst);
    }

    pub fn snapshot(self: *const DiskStats) Snapshot {
        while (true) {
            const before = self.seq.load(.seq_cst);
            if (before & 1 == 1) continue;
            const snap: Snapshot = .{
                .budget = self.budget.load(.seq_cst),
                .used = self.used.load(.seq_cst),
                .entries = self.entries.load(.seq_cst),
                .written = self.written.load(.seq_cst),
                .namespace = self.namespace.load(.seq_cst),
            };
            if (self.seq.load(.seq_cst) == before) return snap;
        }
    }
};

/// An entry's arch hint: one atomic pointer to an immutable string header, so a reader without the registry's mutex
/// sees the old string or the new one whole (a slice is two words and could tear). The headers the registry makes live
/// in its arena (`internArch`) until it is freed; a header made by `static` is a comptime constant.
pub const ArchHint = struct {
    ref: std.atomic.Value(*const []const u8) = .init(&none),

    const none: []const u8 = "";

    /// For a hand-built entry (a test): the hint is `s`, held by the program for good.
    pub fn static(comptime s: []const u8) ArchHint {
        const Header = struct {
            const text: []const u8 = s;
        };
        return .{ .ref = .init(&Header.text) };
    }

    pub fn get(self: *const ArchHint) []const u8 {
        return self.ref.load(.acquire).*;
    }
};

pub const LoadedModel = struct {
    allocator: std.mem.Allocator,

    /// Identifier exposed via `/v1/models` and the request `model` field.
    /// Allocator-owned dupe of the discovery id (path basename, e.g.
    /// "Qwen3.8-Flash-Next-Sushi-4bpw"). Also used as the StringHashMap key — the map
    /// stores this slice directly, so it must outlive the entry's presence
    /// in `ModelRegistry.entries`.
    id: []const u8,
    /// Full absolute path on disk. Allocator-owned dupe.
    path: []const u8,
    /// Approximate weight bytes on disk (sum of *.safetensors). Used for
    /// pre-load eviction estimates so we don't oversubscribe wired memory.
    bytes_on_disk: ?u64,
    /// Part of `bytes_on_disk` read through symlinks to files outside the pack folder.
    bytes_linked: u64 = 0,
    /// Every regular file in the pack folder; see `DiscoveredModel.bytes_total`.
    bytes_total: ?u64 = null,
    /// The disk read (`ModelRegistry.beginReadLocked`) its facts came from: an older read never overwrites them.
    facts_read: u64 = 0,
    /// `model_type` peeked from config.json (empty when unknown). Lets /v1/models advertise arch-derived capabilities
    /// while the entry is still an `.unloaded` stub. Read through `archHint`: a refresh replaces it while a reader
    /// that does not hold `mutex` may be reading, and the registry keeps every string it ever held until it is freed.
    arch_hint: ArchHint,
    streaming_index_complete: bool = false,
    /// True when discovered from the opt-in Hugging Face Hub cache (so disabling `hf_cache` retires unloaded stubs).
    from_hf_cache: bool = false,
    /// Snapshot of whether the folder, `config.json`/`params.json`, or any `*.safetensors` existed when this entry
    /// was registered on disk, so `pruneVanishedOnDisk` drops entries whose folder or model files were moved to Trash
    /// without dropping synthetic non-existent unit-test stubs.
    had_dir: bool = false,
    had_config: bool = false,
    had_safetensors: bool = false,
    /// True while `deleteModelWithSettings` holds this entry for on-disk deletion. Guarded by `ModelRegistry.mutex`.
    deleting: bool = false,

    // ── Mlx-allocating state. Non-null iff state == .ready (or transitioning
    //    out of .ready via eviction). Owned by this entry; freed in deinit.

    /// Parsed `config.json`. Heap-allocated pointer so the address is stable
    /// across LoadedModel relocations (the registry stores `*LoadedModel`
    /// so the LoadedModel itself never moves, but downstream consumers
    /// borrow `*const ModelConfig` and we want one consistent ownership
    /// pattern across config/tokenizer/chat_config).
    config: ?*ModelConfig,
    /// `/props` gauge: the model's live reservations plus its retained hot-cache tokens, published by the inference
    /// thread (the only thread that may walk the hot cache). 0 = nothing reserved.
    reserved_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    weights: ?*Weights,
    handle: ?arch_handle.Handle,
    /// Per-model tokenizer (different vocabularies across models). Phase 05
    /// moves ownership here from main.zig so the tokenizer's lifetime
    /// matches the model's residency.
    tokenizer: ?*Tokenizer,
    /// Per-model chat config — chat templates and EOS-token strings vary
    /// across model families.
    chat_config: ?*ChatConfig,
    vision_encoder: ?*VisionEncoder,
    /// Echoed in `/v1/models`; empty when no external drafter path is attached. Allocator-owned dupe if non-empty.
    drafter_path: []const u8,
    drafter_block_size: u32,
    /// The model's MTP head, when it has one: a Qwen sidecar / in-checkpoint
    /// head auto-loaded from the model dir, or an arch whose head is part of
    /// its own trunk. Null when neither is present.
    mtp: ?arch_drafter.Drafter = null,
    /// Default draft depth for MTP rounds (CLI `--mtp-max-depth`).
    mtp_depth: u32 = mtp_depth_bounds.DEFAULT_DEPTH,
    /// Per-model hot prefix cache — plan 05 drops the module-global hot
    /// cache. `model_id`-keyed isolation falls out of "one cache per
    /// LoadedModel" by construction.
    prefix_cache: ?HotPrefixCache,
    /// `prefix_cache` as the connection thread's admission bill reads it.
    hot_gauge: prefix_cache_mod.HotCacheGauge = .{},
    /// This model's SSD tier, published by the inference thread (`/props`, the per-turn usage line,
    /// the admission guard's writer bill).
    disk_stats: DiskStats = .{},
    /// Phase 1 (perf-plan): SSM/conv state snapshot stride during prefill,
    /// in tokens. 0 = disabled (hybrid models bypass the hot prefix cache,
    /// preserving legacy behavior). Non-zero enables multi-turn warm reuse
    /// on hybrid SSM archs. Set by `doLoadOnInferenceThread` from
    /// `LoadParams.ssm_checkpoint_stride`.
    ssm_checkpoint_stride: u32 = 0,
    /// Phase 1: per-request cap on snapshots retained.
    ssm_checkpoint_max: u32 = 16,

    /// Iteration 2 (perf-plan Phase 4 #3): LRU cache of chat-template
    /// render+tokenize results, keyed by a digest of (messages, tools,
    /// flags). Targets the warm-reuse path where Jinja+BPE was
    /// observed at 240 ms on a 1813-tok prompt — 7× the actual
    /// Metal prefill on a KV-cache hit. Null when the load's
    /// `tokenize_cache_entries` is 0 (a test disables it).
    tokenize_cache: ?TokenizeCache = null,

    /// Grammar-mask token-byte table for this model's vocabulary, and the
    /// lock that serializes its lazy build. See `grammarTokenBytes`.
    token_bytes: ?token_mask_mod.TokenBytes = null,
    token_bytes_mutex: std.Io.Mutex = .init,

    /// Stable marker indexes and exact recovery encodings, built lazily under
    /// the token-byte lock and retained until model teardown.
    reasoning_markers: std.ArrayList(*ReasoningMarker) = .empty,

    // ── Bookkeeping. Updated under `ModelRegistry.mutex`. ──

    /// Number of in-flight callers holding a borrowed pointer. Incremented
    /// by `ensureLoaded`, decremented by `release`. Eviction is blocked
    /// while refcount > 0. Atomic so the inference thread can observe it
    /// without re-acquiring the registry mutex inside a tick.
    refcount: std.atomic.Value(u32),
    /// Monotonic clock — bumped on every `release`. Higher = more recent.
    /// LRU eviction picks the lowest among `.ready` entries with
    /// refcount == 0.
    last_used_ns: i64,
    /// `boot`-clock milliseconds at the last `release` (or `markReady` for an
    /// entry that has served nothing yet). `last_used_ns` is a bare ordering
    /// counter and cannot answer "how long has this been idle", which is what
    /// the idle sweep needs. The `boot` clock counts across pmset sleep, so a
    /// model idle when the lid closed is evictable on wake rather than starting
    /// its window over.
    last_used_ms: std.atomic.Value(i64) = std.atomic.Value(i64).init(0),
    /// Resident GPU bytes for this entry (weights + vision + drafter),
    /// summed at load time. Zero for non-`.ready` entries.
    bytes_resident: u64,
    /// Exact bytes currently contributed by this entry to `ModelRegistry.off_ledger_resident_bytes` (0 for static-ledger or non-ready entries).
    off_ledger_counted_bytes: u64 = 0,
    /// Estimated bytes reserved against `ModelRegistry.reserved_bytes` while
    /// this entry is mid-load (`.loading`). Lets concurrent loaders see this
    /// pending allocation in the budget gate so two loads can't both pass and
    /// oversubscribe GPU memory. Released (zeroed) at markReady/Error/Unloaded.
    load_estimate: u64 = 0,
    /// True while this entry is `.loading` a static-ledger model (subject to the static ceiling rather than the
    /// auto 80% working-set cap when `mem_cap_binds_alone == false`). Cleared when the reservation releases.
    load_on_ledger: bool = false,
    state: LoadState,
    /// Allocator-owned error name when state == .error_state. Echoed in
    /// the `/v1/models` snapshot so clients can see why a load failed
    /// (e.g. "LoadFailed", "MissingVisionWeights"). Null otherwise.
    error_name: ?[]const u8,
    /// Kept through a transient memory refusal's unloaded reset; cleared on retry or success.
    memory_context_refusal: ?MemoryContextRefusal = null,
    /// Counts the saves of a setting that reaches loading (`forgetLoadFailureLocked`): a `LoadAttempt` that read its
    /// settings at an older count never stores its failure.
    settings_gen: u64 = 0,
    /// Counts the claims of this entry (`tryBeginLoadLocked`): an attempt whose files read failed stores the failure
    /// only on an entry no other load claimed since it began.
    claim_gen: u64 = 0,

    /// The arch hint as a static string; the one way to read it.
    pub fn archHint(self: *const LoadedModel) []const u8 {
        return self.arch_hint.get();
    }

    /// The folder `path` opens now (`FolderId`), never one kept from registration: a case rename or a retargeted link
    /// moves what a path loads, and every comparison of folders must see the folder the load would read.
    pub fn folderNow(self: *const LoadedModel, io: std.Io) FolderId.Error!FolderId {
        return FolderId.of(io, self.path);
    }

    /// Token → bytes table backing the JSON grammar mask, built lazily on this
    /// entry's first schema-constrained request. Its lifetime matches
    /// `tokenizer` exactly: ids only mean bytes in the vocabulary they were
    /// decoded from, so a table borrowed from another resident model masks
    /// the wrong ids. Guarded by `token_bytes_mutex` — connection threads
    /// build it, not the inference thread.
    pub fn grammarTokenBytes(
        self: *LoadedModel,
        gpa: std.mem.Allocator,
        io: std.Io,
    ) !*const token_mask_mod.TokenBytes {
        self.token_bytes_mutex.lockUncancelable(io);
        defer self.token_bytes_mutex.unlock(io);
        return self.tokenBytesLocked(gpa);
    }

    fn tokenBytesLocked(self: *LoadedModel, gpa: std.mem.Allocator) !*const token_mask_mod.TokenBytes {
        if (self.token_bytes) |*tb| return tb;
        const tok = self.tokenizer orelse return error.NoTokenizer;
        log.info("[grammar] building token-byte table for {s} (one-time, ~50ms)\n", .{self.id});
        self.token_bytes = try token_mask_mod.build(gpa, tok);
        return &self.token_bytes.?;
    }

    /// Intern tokenizer-dependent marker data without invalidating references
    /// held by other requests. All entries share the loaded model's lifetime.
    pub fn reasoningMarker(self: *LoadedModel, gpa: std.mem.Allocator, io: std.Io, text: []const u8) !*const ReasoningMarker {
        if (text.len == 0 or text.len > rp_mod.MAX_MARKER_BYTES) return error.UnsupportedReasoningMarker;
        self.token_bytes_mutex.lockUncancelable(io);
        defer self.token_bytes_mutex.unlock(io);
        for (self.reasoning_markers.items) |marker| {
            if (std.mem.eql(u8, marker.text, text)) return marker;
        }
        const tok = self.tokenizer orelse return error.NoTokenizer;
        const tb = try self.tokenBytesLocked(gpa);
        const marker = try self.allocator.create(ReasoningMarker);
        errdefer self.allocator.destroy(marker);
        marker.* = try ReasoningMarker.init(self.allocator, tok, tb, text);
        errdefer marker.arena.deinit();
        try self.reasoning_markers.append(self.allocator, marker);
        return marker;
    }

    /// Free all owned state. Safe to call regardless of `state` — null
    /// model fields are skipped. Mlx-allocating fields are freed in
    /// drafter → vision → transformer → weights order to mirror the
    /// dependency chain in `Scheduler.deinit`. Note: mlx-allocating frees
    /// must run on the scheduler's inference thread (thread-local GPU
    /// stream); the caller arranges this via `unloadResident` invoked
    /// from the inference thread before registry teardown.
    pub fn deinit(self: *LoadedModel) void {
        self.hot_gauge.reset(self.allocator);
        if (self.mtp) |h| {
            h.destroyHead(self.allocator);
            self.mtp = null;
        }
        if (self.vision_encoder) |v| {
            v.deinit();
            self.allocator.destroy(v);
            self.vision_encoder = null;
        }
        if (self.handle) |h| {
            arch_handle.destroy(h, self.allocator);
            self.handle = null;
        }
        if (self.weights) |w| {
            w.deinit();
            self.allocator.destroy(w);
            self.weights = null;
        }
        self.freeCpuState();
        if (self.prefix_cache) |*hc| {
            hc.deinit();
            self.prefix_cache = null;
        }
        if (self.error_name) |n| self.allocator.free(n);
        if (self.drafter_path.len > 0) self.allocator.free(self.drafter_path);
        self.allocator.free(self.id);
        self.allocator.free(self.path);
    }

    /// Free the CPU-only state `unloadResident` deliberately RETAINS —
    /// `token_bytes`, `reasoning_markers`, `tokenizer`, `chat_config`, `config`, `tokenize_cache`. A
    /// reload installs a fresh set over the retained one, so every install site
    /// calls this first or the previous generation is orphaned. Idempotent.
    ///
    /// READER CONTRACT: this runs on the inference thread, OFF the registry
    /// mutex, with the entry `.loading`. So the mutex alone does not make a
    /// read of these five fields safe — a reader holding no refcount must take
    /// the mutex AND skip them while `.loading`.
    ///
    /// Order matches `deinit`: `token_bytes` is decoded from the tokenizer's
    /// vocabulary, so it must never outlive the ids it describes. What
    /// serialises this against `grammarTokenBytes` and the tokenize cache is
    /// the REFCOUNT, not their own mutexes — a reload cannot begin until every
    /// borrower has released.
    pub fn releaseRetainedCpuState(self: *LoadedModel) void {
        // The reader contract is only sound while one of these holds: the entry
        // is mid-reload, or it has never published CPU state at all (the boot
        // load installs into a fresh stub before the listener binds, where this
        // is a no-op). Anything that later reloads an entry without claiming
        // `.loading` would make every guarded reader a use-after-free, so fail
        // loudly here rather than silently there.
        std.debug.assert(self.state == .loading or self.config == null);
        self.freeCpuState();
    }

    /// The CPU state a past load left, for an entry the registry no longer lists (`retireLocked`, under
    /// `mutex`). No reader can reach it: a lookup by id no longer finds it, a request holds no reference to an unheld
    /// entry, and a holder of its pointer from before the retire reads only `id`, `path`, `state` and `bytes_on_disk`
    /// (a load claims only a listed entry, `LoadAttempt.claimLocked`), so no `.loading` guard is needed.
    pub fn releaseRetiredCpuState(self: *LoadedModel) void {
        std.debug.assert((self.state == .unloaded or self.state == .error_state) and self.refcount.load(.seq_cst) == 0);
        self.freeCpuState();
    }

    /// The one free of the five retained CPU fields and what is derived from them. Order matches the dependency:
    /// `token_bytes` and the markers are decoded from the tokenizer's vocabulary, so none outlives the ids it describes.
    fn freeCpuState(self: *LoadedModel) void {
        if (self.token_bytes) |*tb| {
            tb.deinit();
            self.token_bytes = null;
        }
        for (self.reasoning_markers.items) |marker| {
            marker.arena.deinit();
            self.allocator.destroy(marker);
        }
        self.reasoning_markers.clearAndFree(self.allocator);
        if (self.tokenizer) |tok| {
            tok.deinit();
            self.allocator.destroy(tok);
            self.tokenizer = null;
        }
        if (self.chat_config) |cc| {
            cc.deinit();
            self.allocator.destroy(cc);
            self.chat_config = null;
        }
        if (self.config) |c| {
            @import("billing/ledger.zig").close(c);
            c.deinit(self.allocator);
            self.allocator.destroy(c);
            self.config = null;
        }
        if (self.tokenize_cache) |*tc| {
            tc.deinit();
            self.tokenize_cache = null;
        }
    }

    /// Free only the mlx-allocating state (weights/transformer/vision/
    /// drafter/prefix_cache), leaving CPU-only fields (config/tokenizer/
    /// chat_config) AND the discovery stub (id/path/bytes_on_disk) intact.
    /// Used by eviction so the registry keeps the entry around for later
    /// listing/reload, AND by `Scheduler.deinit` so mlx frees happen on the
    /// inference thread. It leaves `state` alone: the entry turns `.unloaded`
    /// only in `finalizeEvictionLocked`, under the mutex, once the memory is back.
    pub fn unloadResident(self: *LoadedModel) void {
        // Nobody holds a model that unloads, so no bill reads its gauge meanwhile.
        self.hot_gauge.reset(self.allocator);
        if (self.mtp) |h| {
            h.destroyHead(self.allocator);
            self.mtp = null;
        }
        if (self.vision_encoder) |v| {
            v.deinit();
            self.allocator.destroy(v);
            self.vision_encoder = null;
        }
        if (self.handle) |h| {
            arch_handle.destroy(h, self.allocator);
            self.handle = null;
        }
        if (self.weights) |w| {
            w.deinit();
            self.allocator.destroy(w);
            self.weights = null;
        }
        if (self.prefix_cache) |*hc| {
            hc.deinit();
            self.prefix_cache = null;
        }
        if (self.drafter_path.len > 0) {
            self.allocator.free(self.drafter_path);
            self.drafter_path = "";
        }
        self.drafter_block_size = 0;
        self.bytes_resident = 0;
        // The tokenizer stays for listing and for requests still formatting; the prompt segments it kept are a
        // resident model's working memory, and the next load builds a tokenizer of its own.
        if (self.tokenizer) |t| {
            t.clearCaches();
        }
        // The prefill-chunk pin was resolved from LIVE memory at load, so it
        // can be stale-narrow (pinned while a since-evicted model was
        // resident). Widening a RESIDENT model's pin would let a prefill run
        // wider than a bill the guard already issued, so the re-resolve rides
        // the reload: clear it here and the next load's `server.pinPrefillChunk`
        // re-pins from then-current memory. `pinned_context` stays — clients
        // budget against it for the whole session. A static-bill load's fixed chunk is the next load's to fix too.
        if (self.config) |c| {
            c.pinned_prefill_chunk = 0;
            c.static_prefill_chunk = 0;
            c.interleave_prefill_chunk = 0;
            c.tail_alias_wide_arena = true;
            @atomicStore(u64, &c.off_ledger_resident_bytes, 0, .release);
            @import("billing/ledger.zig").close(c);
        }
    }
};

/// True when `entry` is governed by a static ledger (either already `.ready` with `static_ledger != null`, or
/// `.loading` with `load_on_ledger == true`).
fn isLedgerEntry(entry: *const LoadedModel) bool {
    if (entry.state == .loading) return entry.load_on_ledger;
    const config = entry.config orelse return false;
    return config.static_ledger != null;
}

/// What a resident model on the ledger adds to a reading outside it past its resident bytes (D90 amendment):
/// its seqlock-atomic post-cede unseen budget (`postCedeUnseen`, preserving `@max(floor, committed -| parked)`
/// without double-subtracting `.parked`), matching preflight so a donor that can cede to fit is never evicted
/// while its non-cedable floor is always respected. 0 for non-ledger models.
pub fn ledgerUnseenOf(entry: *const LoadedModel) u64 {
    const config = entry.config orelse return 0;
    const l = config.static_ledger orelse return 0;
    return l.cedeSnapshot().postCedeUnseenFor(entry.bytes_resident);
}

/// Snapshot of a single entry, returned by `ModelRegistry.snapshot` for
/// the `/v1/models` JSON listing. All slices are borrowed from the
/// underlying entry — caller must finish reading before the snapshot slice
/// is freed (registry mutex protects entry lifetime; snapshot is taken
/// under the lock so the data won't disappear under the caller).
pub const ModelStatus = struct {
    id: []const u8,
    loaded: bool,
    bytes_resident: u64,
    bytes_on_disk: ?u64,
    bytes_linked: u64 = 0,
    bytes_total: ?u64 = null,
    last_used_ns: i64,
    state: []const u8,
    error_name: ?[]const u8,

    pub fn stateName(s: LoadState) []const u8 {
        return switch (s) {
            .unloaded => "unloaded",
            .loading => "loading",
            .ready => "ready",
            .error_state => "error",
            .evicting => "evicting",
        };
    }
};

/// Transient load failures decided by a setting or live memory/disk headroom: the entry returns to
/// `.unloaded` (never cached as `.error_state`) so the next load re-reads `model-settings.json` and
/// retries against current headroom.
pub const TransientLoadRefusal = error{
    InsufficientMemory,
    ConflictingBudgetSettings,
    WeightBudgetExceedsMemoryBudget,
    ContextSizeAboveWindow,
    ContextSizeAboveKvTokens,
    PrefillChunkSettingRefused,
    GlmKvQuantUnsupported,
    ExpertCacheDoesNotFit,
    SsdBudgetBelowResident,
    SsdBudgetBelowVision,
    SsdBudgetExceedsWiredLimit,
    KvOffloadSlabTooSmall,
    KvOffloadDirInvalid,
    KvOffloadDiskInsufficient,
};

/// Permanent pack, architecture, format, or launch-flag load failures: stored on the entry in
/// `.error_state` until explicitly retried or settings change.
pub const PermanentPackError = error{
    LaunchFlagUnsupported,
    ArchitectureUnsupported,
    CoolerRequired,
    ModelFormatUnsupported,
    ExpertStreamingRequired,
    ExpertStreamingMtpUnsupported,
    MtpHeadMissing,
    ExpertStreamingUnsupportedLayout,
    ExpertSlabImportCopied,
    ExpertLayoutUnsupported,
    TrellisGroupMissing,
    TrellisGroupNameInvalid,
    TrellisMixedGroupLayout,
    TrellisGroupGeometry,
    TrellisGroupDtype,
    TrellisRouterWidthMismatch,
    TrellisTopKExceedsExperts,
    TrellisRaggedStreamingUnsupported,
    TrellisRateGroupsUnsupported,
    TrellisRouterGroupsUnsupported,
    TrellisTopKExceedsReduceBank,
    TrellisGeometry,
    TrellisWindowUnsupported,
    TrellisShardStampMismatch,
    TrellisTileOrderUnsupported,
    TrellisTileOrderMixed,
    TrellisTileOrderMismatch,
    TrellisTileOrderNeedsGroups,
    TrellisRateGroupsStreamingUnsupported,
    TrellisGateUpRateMismatch,
    TrellisCodebookTableUnknown,
    TrellisCodebookTableDigestMismatch,
    TrellisCodebookTableWindowMismatch,
    TrellisCodebookTableCodebookMismatch,
    TrellisCodebookTableRateMissing,
    TrellisCodebookTableLegacyConfig,
    TrellisCodebookTableUndecodable,
    PackRevisionMixed,
};

/// Every load error whose identity survives the inference-thread / registry boundary so the HTTP
/// layer answers with a named 503 (`generation_stream.preservedLoadRefusal`) instead of collapsing
/// into the generic 500 `LoadFailed`. Adding an error to `TransientLoadRefusal` or `PermanentPackError`
/// automatically wires `ModelRegistry.loadErrorFromName`, `LoadAttempt.isRefusalName`, and requires an
/// exhaustive arm in `preservedLoadRefusal`.
pub const PreservedLoadError = TransientLoadRefusal || PermanentPackError;

pub const LoadErrorAlias = struct {
    name: []const u8,
    err: PreservedLoadError,
};

/// Non-canonical stored error names that resolve onto a canonical `PreservedLoadError`.
pub const preserved_load_error_aliases = [_]LoadErrorAlias{
    .{ .name = "OutOfMemory", .err = error.InsufficientMemory },
    // What a load's budget refuses: a load on the ledger at its chunk or seal, any load at its warm's chunk.
    .{ .name = "ContextDoesNotFit", .err = error.InsufficientMemory },
    .{ .name = "ModelBillPastBudget", .err = error.InsufficientMemory },
    .{ .name = "PrefillChunkDoesNotFit", .err = error.InsufficientMemory },
    .{ .name = "WarmChunkDoesNotFit", .err = error.InsufficientMemory },
};

/// True iff `err` belongs to `TransientLoadRefusal`.
pub fn isTransientLoadRefusal(err: PreservedLoadError) bool {
    inline for (comptime @typeInfo(TransientLoadRefusal).error_set.error_names.?) |name| {
        if (err == @field(TransientLoadRefusal, name)) return true;
    }
    return false;
}

/// Narrows an arbitrary error to `PreservedLoadError`, or null when it is not preserved.
pub fn asPreservedLoadError(err: anyerror) ?PreservedLoadError {
    inline for (comptime @typeInfo(PreservedLoadError).error_set.error_names.?) |name| {
        if (err == @field(PreservedLoadError, name)) return @field(PreservedLoadError, name);
    }
    return null;
}

/// Load failures a setting or the memory limit decides: comptime-derived from `TransientLoadRefusal`
/// and every alias in `preserved_load_error_aliases` resolving to it. The entry goes back to `.unloaded`,
/// so the next load re-reads `model-settings.json`. Every other failure is the pack's and is stored.
pub const refusals = blk: {
    const transient_names = @typeInfo(TransientLoadRefusal).error_set.error_names.?;
    var alias_count: usize = 0;
    for (preserved_load_error_aliases) |alias| {
        if (isTransientLoadRefusal(alias.err)) alias_count += 1;
    }
    var names: [transient_names.len + alias_count][]const u8 = undefined;
    var i: usize = 0;
    for (transient_names) |ename| {
        names[i] = ename;
        i += 1;
    }
    for (preserved_load_error_aliases) |alias| {
        if (isTransientLoadRefusal(alias.err)) {
            names[i] = alias.name;
            i += 1;
        }
    }
    break :blk names;
};

/// The name of the stored failure a request was refused with, copied while the registry held it: by the time the answer
/// is written an explicit retry may have claimed the entry.
pub const FailureName = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

    pub fn of(name: []const u8) FailureName {
        var f: FailureName = .{};
        f.set(name);
        return f;
    }

    pub fn set(self: *FailureName, name: ?[]const u8) void {
        const n = name orelse return;
        self.len = @min(n.len, self.buf.len);
        @memcpy(self.buf[0..self.len], n[0..self.len]);
    }

    pub fn get(self: *const FailureName) ?[]const u8 {
        return if (self.len == 0) null else self.buf[0..self.len];
    }
};

/// One load of one model by the request that asked for it, from the read of its settings to its end: the settings
/// generation it read, the marks it made (its claim, the victims it marked for eviction) and how it ended. `end` runs
/// once, on that request's thread, and stores the outcome or sets every mark back: no mark outlives its attempt. The
/// launch load is not one: its failure ends the process.
pub const LoadAttempt = struct {
    registry: *ModelRegistry,
    entry: *LoadedModel,
    /// `entry.settings_gen` before the attempt read model-settings.json.
    settings_gen: u64,
    /// `entry.claim_gen` at the start, then after this attempt's own claim.
    claim_gen: u64,
    claimed: bool = false,
    /// The entry's stored failure name, owned by the attempt from its claim until the load is posted (`posted` frees
    /// it): a refusal decides nothing about the model, so it gives the failure back. The entry carries a name only
    /// while `.error_state`.
    kept_name: ?[]const u8 = null,
    /// Marked `.evicting` by this attempt; once the inference thread takes the load they are its to free.
    victims: []const *LoadedModel = &.{},
    outcome: Outcome = .pending,
    /// Captured error name from the failing thread (via `err_name.format(err)`) so cross-thread
    /// handoffs preserve unmapped cross-unit error names even when `err == error.EngineFailed`.
    failed_name: FailureName = .{},
    /// The caller keeps the claim's reference past `end`: the model it loaded is ready.
    kept: bool = false,

    pub const Outcome = union(enum) {
        /// Ended before the inference thread took it.
        pending,
        ok,
        /// The load or its files read ended with this error. The error itself, never a name: whether it is stored or a
        /// refusal is `isRefusal`'s answer alone, so no site can class it by hand.
        failed: anyerror,
        /// A shutdown ended it before the inference thread took it.
        shutdown,

        pub fn errorName(self: Outcome) ?[]const u8 {
            return switch (self) {
                .failed => |err| err_name.format(err),
                .pending, .ok, .shutdown => null,
            };
        }
    };

    pub fn recordFailed(self: *LoadAttempt, err: anyerror, captured_name: ?[]const u8) void {
        self.outcome = .{ .failed = err };
        self.failed_name.set(captured_name orelse err_name.format(err));
    }

    pub fn isRefusalName(name: []const u8) bool {
        inline for (comptime @typeInfo(TransientLoadRefusal).error_set.error_names.?) |ename| {
            if (std.mem.eql(u8, ename, name)) return true;
        }
        inline for (preserved_load_error_aliases) |alias| {
            if (comptime isTransientLoadRefusal(alias.err)) {
                if (std.mem.eql(u8, alias.name, name)) return true;
            }
        }
        return false;
    }

    /// A refusal a setting or the memory limit decides (`refusals`): not stored, so the next load re-reads the settings.
    pub fn isRefusal(err: anyerror) bool {
        return isRefusalName(err_name.format(err));
    }

    /// Claims the entry, the caller holding `mutex`. An explicit retry's stored failure is kept until `posted`.
    /// `error.EntryRetired` when a rescan retired the entry since the caller resolved it: the registry lists another
    /// (or none) under its id, and a load of this one would be resident beyond every walk of the list.
    pub fn claimLocked(self: *LoadAttempt) error{EntryRetired}!void {
        if (!self.registry.listsLocked(self.entry) or self.entry.deleting) return error.EntryRetired;
        if (self.entry.state == .error_state) {
            self.kept_name = self.entry.error_name;
            self.entry.error_name = null;
            self.entry.state = .unloaded;
        }
        std.debug.assert(self.registry.tryBeginLoadLocked(self.entry));
        self.claimed = true;
        self.claim_gen = self.entry.claim_gen;
    }

    /// The load is the inference thread's now: an explicit retry's stored failure ends here.
    pub fn posted(self: *LoadAttempt) void {
        if (self.kept_name) |n| self.registry.allocator.free(n);
        self.kept_name = null;
    }

    pub fn end(self: *LoadAttempt) void {
        const reg = self.registry;
        const entry = self.entry;
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        switch (self.outcome) {
            .ok => {},
            .pending, .shutdown => {
                for (self.victims) |v| if (v.state == .evicting) reg.unmarkEvictingLocked(v);
                if (self.claimed and entry.state == .loading) {
                    // A setting saved meanwhile ended the failure, as it would have at rest.
                    if (self.kept_name != null and entry.settings_gen == self.settings_gen) {
                        reg.restoreFailureLocked(entry, self.kept_name.?);
                        self.kept_name = null;
                    } else reg.markUnloadedLocked(entry);
                }
            },
            // Stored only when nothing it read has changed since: no setting saved, no other load of the entry (for a
            // files read, which claims nothing), no shutdown asked. Unclaimed, there is nothing to set back.
            .failed => |err| {
                const ename = self.failed_name.get() orelse err_name.format(err);
                // Unclaimed, the entry must also be at rest: a claim held now is another load's.
                const at_rest = self.claimed or entry.state == .unloaded or entry.state == .error_state;
                const store = !isRefusalName(ename) and entry.settings_gen == self.settings_gen and entry.claim_gen == self.claim_gen and
                    at_rest and !reg.shutting_down.load(.acquire);
                if (store) reg.markErrorLocked(entry, ename) else if (self.claimed) reg.markUnloadedLocked(entry);
            },
        }
        if (self.kept_name) |n| reg.allocator.free(n);
        self.kept_name = null;
        if (self.claimed and !self.kept) reg.releaseRefLocked(entry);
    }
};

/// The roots a rescan walks: the boot roots plus the settings file's models directory, unless a launch flag pins them.
pub fn rootsWithFileDir(buf: *[9][]const u8, boot_roots: []const []const u8, pinned: bool, file_dir: ?[]const u8) []const []const u8 {
    if (pinned) return boot_roots;
    const dir = file_dir orelse return boot_roots;
    if (boot_roots.len >= buf.len) return boot_roots;
    for (boot_roots) |r| if (std.mem.eql(u8, r, dir)) return boot_roots;
    @memcpy(buf[0..boot_roots.len], boot_roots);
    buf[boot_roots.len] = dir;
    return buf[0 .. boot_roots.len + 1];
}

/// What holds the "sushi" alias. `explicit` (`--model`, `setDefault`) pins it while its model is loaded; `explicit_unloaded`
/// is that default while its model is gone, which the next chat-capable load takes and a reload makes `explicit` again;
/// `promoted` follows the latest chat-capable load.
pub const DefaultSource = enum { none, explicit, explicit_unloaded, promoted };

/// Registry of all discovered + loaded models. One instance per server.
///
/// Lifecycle:
///   1. `init` is called from `serve()`, given an owned `DiscoveryResult`
///      (or null for the legacy single-model case). Pre-populates `.unloaded`
///      stubs for every discovered id so `/v1/models` and `ensureLoaded`
///      can address them by name from t0.
///   2. `serve()` chooses a default model (from `--model` or the first
///      discovered) and (Phase B) hands its load spec to the scheduler.
///      On success the entry transitions `.unloaded` → `.loading` → `.ready`.
///   3. Per-request handlers (Phase C) call `ensureLoaded(scheduler, id)`
///      and `release`. The borrowed `*LoadedModel` is valid until `release`.
///   4. `deinit` tears down every entry; the discovery result is freed.
pub const ModelRegistry = struct {
    allocator: std.mem.Allocator,
    io: std.Io,

    /// Owned discovery (or null when `--model-dir` wasn't passed and the
    /// server was started with just `--model`). When null, `entries` still
    /// holds one synthetic entry for the loaded model so the rest of the
    /// API works uniformly.
    discovery: ?model_discovery.DiscoveryResult,

    /// The settings file `rescan` reads; null is `~/.sushi/model-settings.json`. Borrowed.
    settings_path: ?[]const u8 = null,

    /// Set by the server: why the pack folder `folder` (the one the entry's path opens at the check) cannot load now (a
    /// download or update is replacing its files), written into `buf`, or null. May run under `mutex`: it must never take it.
    load_gate: ?LoadGateFn = null,
    /// Set by the server: true iff an active pack or loop-adapter download job is currently writing `folder`.
    /// Distinct from `load_gate` (which also rejects vanished/incomplete folders via `pack_state.of`).
    /// May run under `mutex`: it must never take `mutex`.
    active_download_gate: ?ActiveDownloadGateFn = null,
    active_download_any: ?ActiveDownloadAnyFn = null,

    /// Map of id → entry. Keys are borrowed from `LoadedModel.id`; entries
    /// are heap-allocated and owned by the registry. Iteration order isn't
    /// guaranteed; snapshot sorts by `last_used_ns` desc for stable output.
    entries: std.StringHashMap(*LoadedModel),
    /// The arch strings entries have held, one header per distinct string (`internArch`), kept until the registry is freed
    /// so a reader that took an old `ArchHint` never sees freed memory.
    arch_names: std.heap.ArenaAllocator,
    arch_interned: std.StringHashMapUnmanaged(*const []const u8) = .empty,
    /// Entries a rescan took out of `entries` because their folder is gone. Freed only at deinit: a pointer a caller
    /// took from `peek` (no refcount) stays valid, and `default_id` may borrow one's id.
    retired: std.ArrayList(*LoadedModel) = .empty,
    /// Number of unused slots in `retired` currently reserved by in-flight `deleteModelWithSettings` calls across
    /// mutex unlock, so concurrent retirements cannot consume a deleter's slot. Guarded by `mutex`.
    retired_reserved: usize = 0,

    /// Default model id used when a request doesn't specify `model` (or
    /// specifies the literal "sushi"). Borrowed from the corresponding
    /// entry's `id`; valid for the registry's lifetime.
    default_id: []const u8,
    /// Who holds `default_id`; the registry alone moves it.
    default_source: DefaultSource = .none,

    /// Cap on `.ready` entries. ensureLoaded evicts before exceeding.
    max_resident_models: u32,
    /// Cap on summed bytes_resident across `.ready` entries.
    /// 0 disables the byte cap (count cap still applies).
    max_resident_mem: u64,
    /// An explicit `--max-resident-mem` binds a model loading alone too; the auto 80% working-set cap only bounds
    /// co-residence (with total resident + ledger post-cede floor bounded by `static_ceiling_bytes`), and a sole model
    /// is the load preflight's call.
    mem_cap_binds_alone: bool = true,
    /// Planning static-bill ceiling (`bills_machine.ceilingNowStatic().planning()`), populated in `main.zig` and settable in
    /// unit tests. When `mem_cap_binds_alone == false`, total projected memory (all ledger + off-ledger models) is
    /// bounded by `@max(max_resident_mem, static_ceiling_bytes)` so overflowing ledger or mixed pairs evict LRU cleanly.
    static_ceiling_bytes: u64 = 0,
    /// When non-null, `server.idleEvictLoop` evicts `.ready` entries with
    /// refcount == 0 whose `last_used_ms` is older than this window. Read
    /// there, not here — the registry only carries the setting.
    idle_evict_secs: ?u32,

    mutex: std.Io.Mutex,
    /// Broadcast whenever an entry's `state` changes. Connection threads
    /// blocked in `ensureLoaded` (on a `.loading`/`.evicting` entry) wake
    /// here. The mutex is the predicate; the cond-var is the wake signal.
    state_cond: std.Io.Condition,
    /// A shutdown was asked: every wait on `state_cond` returns `error.Shutdown` instead of waiting (`beginShutdown`).
    shutting_down: std.atomic.Value(bool) = .init(false),
    state_waiters: std.atomic.Value(u32) = .init(0),
    /// Disk reads begun (a rescan's walk, one folder's probe), numbered under `mutex` before they read: two rescans
    /// at once walk outside the lock, so the older read must never apply over the newer.
    reads_begun: u64 = 0,
    /// The newest rescan walk that reconciled: a walk older than it is dropped whole.
    walk_applied: u64 = 0,
    /// Monotonic ms timestamp of the last `pruneVanishedOnDisk` sweep (rate-limits `/v1/models` polls).
    last_prune_ms: i64 = 0,

    /// Running sum of `bytes_resident` across `.ready` entries. Updated
    /// under `mutex` on every state transition.
    current_resident_bytes: u64,
    /// Lock-free atomic sum of `bytes_resident` across `.ready` off-ledger (`static_ledger == null`) entries,
    /// read by `billing/policy.otherModelsPromised` without acquiring `mutex`.
    off_ledger_resident_bytes: std.atomic.Value(u64) = .init(0),
    /// Sum of `load_estimate` across entries that are mid-load (`.loading`).
    /// Counted alongside `current_resident_bytes` in the eviction gate so an
    /// in-flight load is visible to a concurrent loader — without this, two
    /// loads can both read a stale (pre-commit) resident total, both skip
    /// eviction, and oversubscribe GPU memory (→ Metal OOM crash).
    reserved_bytes: u64,
    /// Monotonic counter feeding `LoadedModel.last_used_ns`. We avoid
    /// reading the wall clock under the mutex; ordering is all the LRU
    /// pick needs.
    lru_clock: i64,
    /// Per-registry residency generation bumped on every load/unload/eviction/error state transition.
    residency_gen: std.atomic.Value(u64) = .init(0),
    /// Wyhash token of `(residency_gen, fast_id)` for the last `fallback_no_headroom` info log,
    /// so repeated polls stay silent until residency changes or a different fast model is configured.
    fast_fallback_logged_token: std.atomic.Value(u64) = .init(0),

    pub const LoadGateFn = *const fn (io: *const std.Io, buf_ptr: [*]u8, buf_len: usize, folder: *const FolderId, out_len: *usize) callconv(.c) ?[*]const u8;
    pub const ActiveDownloadGateFn = *const fn (io: *const std.Io, folder: *const FolderId) callconv(.c) bool;
    pub const ActiveDownloadAnyFn = *const fn () callconv(.c) bool;

    pub fn wrapLoadGate(comptime f: fn (std.Io, []u8, *const FolderId) ?[]const u8) LoadGateFn {
        return struct {
            fn call(io: *const std.Io, buf_ptr: [*]u8, buf_len: usize, folder: *const FolderId, out_len: *usize) callconv(.c) ?[*]const u8 {
                if (f(io.*, buf_ptr[0..buf_len], folder)) |s| {
                    out_len.* = s.len;
                    return s.ptr;
                }
                out_len.* = 0;
                return null;
            }
        }.call;
    }

    pub fn wrapActiveDownloadGate(comptime f: fn (std.Io, *const FolderId) bool) ActiveDownloadGateFn {
        return struct {
            fn call(io: *const std.Io, folder: *const FolderId) callconv(.c) bool {
                return f(io.*, folder);
            }
        }.call;
    }

    /// Rebinds `self.io` onto the caller compile unit's `std.Io.Threaded` vtable under `-Dunits=true`
    /// so `host.o` and `engine.o` both see their own local I/O error IDs (`FileNotFound`, `NotDir`, ...).
    inline fn localIo(self: *const ModelRegistry) std.Io {
        return io_util.local(self.io);
    }

    /// Create the registry. Takes ownership of `discovery` (if non-null)
    /// and pre-populates entries from it.
    ///
    /// Caller responsibilities:
    ///   * Choose `default_id` so it matches either a discovered model id
    ///     or a freshly-registered synthetic entry (`registerEntry`).
    ///   * Call `registerEntry` for the loaded `--model` *before* using the
    ///     registry if it wasn't already in `discovery`.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        discovery: ?model_discovery.DiscoveryResult,
        max_resident_models: u32,
        max_resident_mem: u64,
        idle_evict_secs: ?u32,
    ) !*ModelRegistry {
        const self = try allocator.create(ModelRegistry);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .discovery = discovery,
            .entries = std.StringHashMap(*LoadedModel).init(allocator),
            .arch_names = .init(allocator),
            .default_id = "",
            .max_resident_models = if (max_resident_models == 0) 1 else max_resident_models,
            .max_resident_mem = max_resident_mem,
            .idle_evict_secs = idle_evict_secs,
            .mutex = .init,
            .state_cond = .init,
            .current_resident_bytes = 0,
            .reserved_bytes = 0,
            .lru_clock = 0,
        };

        // Pre-populate `.unloaded` stubs for every discovered model. The
        // scheduler's load path (Phase B/D) will promote one of these to
        // `.ready` during startup, and `ensureLoaded` may promote others
        // on-demand. Allocation failures here roll back any partial
        // entries via errdefer so we don't leak strings on OOM.
        if (discovery) |d| {
            errdefer self.deinitInternal();
            for (d.models) |m| {
                const disk: DiskPresence = if (m.has_dir)
                    .{ .exists = true, .has_config = m.has_config, .has_safetensors = m.has_safetensors }
                else
                    probeDiskPresence(self.localIo(), m.path);
                const stub = try self.registerStubAt(m.id, m.path, m.folder, m.bytes_on_disk, m.model_type, m.streaming_index_complete, disk);
                stub.bytes_linked = m.bytes_linked;
                stub.bytes_total = m.bytes_total;
                stub.from_hf_cache = m.from_hf_cache;
            }
        }

        return self;
    }

    /// Frees everything the registry owns. Safe regardless of `state` on
    /// each entry. Called once at server shutdown after the scheduler has
    /// joined (so the inference thread isn't mid-load).
    pub fn deinit(self: *ModelRegistry) void {
        self.deinitInternal();
        self.allocator.destroy(self);
    }

    fn deinitInternal(self: *ModelRegistry) void {
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            entry.deinit();
            self.allocator.destroy(entry);
        }
        self.entries.deinit();
        for (self.retired.items) |entry| {
            entry.deinit();
            self.allocator.destroy(entry);
        }
        self.retired.deinit(self.allocator);
        self.arch_names.deinit();
        if (self.discovery) |*d| d.deinit();
    }

    /// The header of arch string `s`, made once per distinct string. Caller holds `mutex` (or is the single boot thread).
    fn internArch(self: *ModelRegistry, s: []const u8) std.mem.Allocator.Error!*const []const u8 {
        if (s.len == 0) return &ArchHint.none;
        if (self.arch_interned.get(s)) |header| return header;
        const arena = self.arch_names.allocator();
        const text = try arena.dupe(u8, s);
        const header = try arena.create([]const u8);
        header.* = text;
        try self.arch_interned.put(arena, text, header);
        return header;
    }

    /// Insert an `.unloaded` stub for a model. Returns the heap-allocated
    /// entry; ownership stays with the registry. id and path are duped so
    /// caller buffers can be transient.
    ///
    /// Used by `init` for discovery and by `serve()` to register the
    /// loaded `--model` when it wasn't in `--model-dir`.
    pub fn registerStub(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64) !*LoadedModel {
        return self.registerStubWithArch(id, path, bytes_on_disk, "");
    }

    /// `registerStub` variant carrying the discovery-peeked `model_type` so
    /// the stub can advertise arch-derived capabilities before loading.
    pub fn registerStubWithArch(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64, arch_hint: []const u8) !*LoadedModel {
        return self.registerStubWithMeta(id, path, bytes_on_disk, arch_hint, false);
    }

    pub fn registerStubWithMeta(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64, arch_hint: []const u8, streaming_index_complete: bool) !*LoadedModel {
        const folder = FolderId.of(self.localIo(), path) catch return error.InvalidModelPath;
        const disk = probeDiskPresence(self.localIo(), path);
        return self.registerStubAt(id, path, folder, bytes_on_disk, arch_hint, streaming_index_complete, disk);
    }

    /// `registerStubWithMeta` for a caller that has the folder's identity and disk presence snapshot (computed
    /// outside `mutex`). A folder has one entry: a second id or spelling of it is `error.FolderRegistered`, never
    /// a second model over the same weights. The identity is only compared here; an entry keeps none, and
    /// `peekByPathLocked` derives each entry's from its path.
    fn registerStubAt(self: *ModelRegistry, id: []const u8, path: []const u8, folder: FolderId, bytes_on_disk: ?u64, arch_hint: []const u8, streaming_index_complete: bool, disk: DiskPresence) !*LoadedModel {
        if (self.entries.get(id) != null) return error.DuplicateId;
        if (self.peekByPathLocked(&folder) != null) return error.FolderRegistered;

        const stub = try self.allocator.create(LoadedModel);
        errdefer self.allocator.destroy(stub);
        const id_owned = try self.allocator.dupe(u8, id);
        errdefer self.allocator.free(id_owned);
        const path_owned = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(path_owned);

        stub.* = .{
            .allocator = self.allocator,
            .id = id_owned,
            .path = path_owned,
            .bytes_on_disk = bytes_on_disk,
            .arch_hint = .{ .ref = .init(try self.internArch(arch_hint)) },
            .streaming_index_complete = streaming_index_complete,
            .had_dir = disk.exists,
            .had_config = disk.has_config,
            .had_safetensors = disk.has_safetensors,
            .config = null,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .last_used_ms = std.atomic.Value(i64).init(0),
            .bytes_resident = 0,
            .state = .unloaded,
            .error_name = null,
        };

        // putNoClobber so we surface a stronger error than overwrite — the
        // earlier `entries.get` guard makes this defensive.
        try self.entries.putNoClobber(stub.id, stub);
        return stub;
    }

    /// Register-by-path (/v1/load-model with an absolute path): validate
    /// `abs_path` exactly like discovery would (config.json, supported
    /// model_type + quant mode) and insert an `.unloaded` stub for the folder, carrying the arch hint and weight
    /// bytes. A folder that already has an entry is that entry, whatever spelling named it (`FolderId`), and a live
    /// entry's path is never re-pointed. Returns the entry's stable id slice (owned by the registry).
    ///
    /// Exists for models OUTSIDE the --model-dir scan: the app registers a pack
    /// from its download root here no matter which org dir the chat model (and
    /// thus --model-dir) points at.
    pub fn registerByPath(self: *ModelRegistry, io: std.Io, abs_path: []const u8) ![]const u8 {
        const trimmed = std.mem.trimEnd(u8, abs_path, "/");
        if (std.fs.path.basename(trimmed).len == 0) return error.InvalidModelPath;
        const folder = FolderId.of(io, trimmed) catch return error.InvalidModelPath;

        // Fast path: already registered (discovered, --model, or a previous
        // register-by-path). No filesystem probe.
        if (self.peekByFolder(&folder)) |existing| return existing.id;

        const read = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            break :blk self.beginReadLocked();
        };
        const probe = try model_discovery.probeModelDir(io, self.allocator, trimmed);
        const streaming_index_complete = expert_quant.isExpertStreamingArch(probe.model_type) and
            model_discovery.streamingIndexComplete(io, self.allocator, trimmed) != null;
        const disk = probeDiskPresence(io, trimmed);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // Re-check under the lock — another conn thread may have raced us.
        if (self.peekByPathLocked(&folder)) |existing| return existing.id;
        const id = try self.newFolderIdLocked(trimmed);
        defer self.allocator.free(id);
        const stub = try self.registerStubAt(id, trimmed, folder, probe.bytes_on_disk, probe.model_type, streaming_index_complete, disk);
        stub.bytes_linked = probe.bytes_linked;
        stub.bytes_total = probe.bytes_total;
        stub.facts_read = read;
        return stub.id;
    }

    /// The entry of the `--model` folder, registered when discovery did not list it.
    pub fn registerLaunchFolder(self: *ModelRegistry, model_dir: []const u8) !*LoadedModel {
        return self.registerLaunchFolderWithAlias(model_dir, null);
    }

    /// The entry of the `--model` folder, registered when discovery did not list it.
    /// When `alias` is non-null, renames (or registers) the launch entry under `alias` as its
    /// served model ID, returning `error.AliasConflict` if another registered folder already
    /// uses `alias`.
    pub fn registerLaunchFolderWithAlias(self: *ModelRegistry, model_dir: []const u8, alias: ?[]const u8) !*LoadedModel {
        if (alias) |target| if (target.len == 0) return error.InvalidAlias;
        const folder = FolderId.of(self.localIo(), model_dir) catch return error.InvalidModelPath;
        const disk = probeDiskPresence(self.localIo(), model_dir);
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        if (self.peekByPathLocked(&folder)) |existing| {
            const target = alias orelse return existing;
            if (std.mem.eql(u8, existing.id, target)) return existing;
            if (self.entries.get(target)) |other| {
                if (other != existing) return error.AliasConflict;
            }
            const new_id = try self.allocator.dupe(u8, target);
            errdefer self.allocator.free(new_id);
            const old_id = existing.id;
            const was_default = std.mem.eql(u8, self.default_id, old_id);
            try self.entries.putNoClobber(new_id, existing);
            _ = self.entries.remove(old_id);
            existing.id = new_id;
            if (was_default) self.default_id = new_id;
            self.allocator.free(old_id);
            return existing;
        }
        if (alias) |target| {
            if (self.entries.get(target) != null) return error.AliasConflict;
            return self.registerStubAt(target, model_dir, folder, null, "", false, disk);
        }
        const id = try self.newFolderIdLocked(model_dir);
        defer self.allocator.free(id);
        return self.registerStubAt(id, model_dir, folder, null, "", false, disk);
    }

    /// The id for a folder no entry has: its name, else `<parent>/<name>` as discovery spells an org folder, else
    /// `error.IdTaken`: an id never names another folder's model. Caller holds `mutex` and frees the returned slice.
    fn newFolderIdLocked(self: *ModelRegistry, path: []const u8) ![]u8 {
        const trimmed = std.mem.trimEnd(u8, path, "/");
        const base = std.fs.path.basename(trimmed);
        if (base.len == 0) return error.InvalidModelPath;
        if (self.entries.get(base) == null) return self.allocator.dupe(u8, base);
        const parent = std.fs.path.dirname(trimmed) orelse return error.IdTaken;
        const org = std.fs.path.basename(parent);
        if (org.len == 0) return error.IdTaken;
        const two = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ org, base });
        errdefer self.allocator.free(two);
        if (self.entries.get(two) != null) return error.IdTaken;
        return two;
    }

    /// Set the default model id used for requests that omit `model` or
    /// pass the literal "sushi". The id must already exist (via
    /// `registerStub`); caller borrows the entry's own `id` slice so the
    /// pointer is stable for the registry's lifetime. Locked: besides the
    /// single-threaded boot callers, `/v1/load-model` `"default": true`
    /// re-points this from conn threads while others read it.
    pub fn setDefault(self: *ModelRegistry, id: []const u8) !void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        const entry = self.entries.get(id) orelse return error.UnknownModelId;
        self.default_id = entry.id;
        self.default_source = .explicit;
    }

    /// The entry whose folder is the one `path` names (any spelling of it), or null: no entry is ever another
    /// folder's, whatever its name. Same read-only contract as `peek`; a request path and a discovery entry's
    /// `org/name` id meet only here.
    pub fn peekByPath(self: *ModelRegistry, path: []const u8) ?*LoadedModel {
        const folder = FolderId.of(self.localIo(), path) catch return null;
        return self.peekByFolder(&folder);
    }

    pub fn peekByFolder(self: *ModelRegistry, folder: *const FolderId) ?*LoadedModel {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        return self.peekByPathLocked(folder);
    }

    /// The entry whose path opens `folder` now. Each entry's folder is derived from its path at the call, so a folder
    /// renamed or relinked after the entry was registered is still found. Caller holds `mutex`.
    pub fn peekByPathLocked(self: *ModelRegistry, folder: *const FolderId) ?*LoadedModel {
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const now = entry_ptr.*.folderNow(self.localIo()) catch continue;
            if (now.eql(folder)) return entry_ptr.*;
        }
        return null;
    }

    /// Re-run discovery over the roots the server booted with and reconcile the registry with what it found
    /// (`POST /v1/models/rescan`: the Model Browser downloads models while the server runs, and a boot-only scan
    /// can't see them): new folders become `.unloaded` stubs, an entry no load holds takes its folder's facts again
    /// (a pull that finished; a failed load there becomes retryable), and one whose folder is gone is dropped
    /// (`reconcileLocked`). A held or loaded entry is never changed. A `--model`-only server with no settings-file
    /// models directory rescans nothing (`absorbDownload` still lists what the Downloads tab fetched).
    pub fn rescan(self: *ModelRegistry) !Rescanned {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        return self.rescanWithSettings(self.settings_path orelse model_settings.defaultPath(&path_buf));
    }

    /// After a download into the pack folder `path`: the rescan, and that folder itself when no root the server walks
    /// holds it (a `--model`-only server walks none), so the pack is listed without a restart and no other folder is.
    pub fn absorbDownload(self: *ModelRegistry, path: []const u8) !u32 {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        return self.absorbDownloadWithSettings(self.settings_path orelse model_settings.defaultPath(&path_buf), path);
    }

    pub fn absorbDownloadWithSettings(self: *ModelRegistry, settings_path: []const u8, path: []const u8) !u32 {
        const added = (try self.rescanWithSettings(settings_path)).added;
        if (self.peekByPath(path) != null) {
            self.refreshFolderFacts(path);
            return added;
        }
        _ = self.registerByPath(self.localIo(), path) catch return added;
        return added + 1;
    }

    /// After a download into `path`: the entry at that folder takes the folder's facts as they are now, or leaves the
    /// list when the folder is no model discovery lists.
    fn refreshFolderFacts(self: *ModelRegistry, path: []const u8) void {
        const e = self.peekByPath(path) orelse return;
        self.mutex.lockUncancelable(self.localIo());
        const read = self.beginReadLocked();
        const at = e.path;
        const had_st = e.had_safetensors;
        const copy = self.allocator.dupe(u8, at) catch {
            self.mutex.unlock(self.localIo());
            return;
        };
        self.mutex.unlock(self.localIo());
        defer self.allocator.free(copy);
        const verdict = self.probeVerdict(copy, had_st);
        const folder = FolderId.of(self.localIo(), copy) catch FolderId.unset;
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        switch (verdict) {
            .facts => |probed| self.applyProbedLocked(e, at, read, probed) catch |err|
                log.warn("[registry] {s}: facts not refreshed: {s}\n", .{ e.id, @errorName(err) }),
            .not_listable => {
                const busy = if (folder.len > 0) self.hasActiveDownloadFolder(&folder) else self.hasAnyActiveDownload();
                if (!busy and self.mayRetireLocked(e, at, read)) self.retireLocked(e) catch |err|
                    log.warn("[registry] {s}: not dropped from the model list: {s}\n", .{ e.id, @errorName(err) });
            },
            .unknown => {},
        }
    }

    /// What a probe of one folder read: the arguments of `refreshFactsLocked`.
    pub const Probed = struct { model_type: []const u8, bytes_on_disk: ?u64, bytes_linked: u64, bytes_total: ?u64, streaming_index_complete: bool };

    /// What a read of one folder says of the entry whose path opens it.
    const Verdict = union(enum) {
        /// A folder discovery lists: its facts now.
        facts: Probed,
        /// A folder discovery skips (gone, no or unreadable config.json, an arch or quantization no build serves, a
        /// drafter) with no pull writing it: the entry is no model.
        not_listable,
        /// Nothing to apply: a pull writes the folder (its own rescan settles the entry), or the read failed for a
        /// reason that is not the folder's.
        unknown,
    };

    /// An unheld entry no walk found. `at` is the entry's own path string when `copy` was taken (the probe reads the
    /// copy outside the mutex); `verdict` is what that read said. `superseded` is true when the walk already found a
    /// different folder with the same model id (e.g. a `models_dir` copy shadowing an HF cache stub, or an updated HF
    /// snapshot replacing an older `refs/main` revision).
    pub const Candidate = struct {
        entry: *LoadedModel,
        at: []const u8,
        copy: []u8,
        from_hf_cache: bool = false,
        had_safetensors: bool = false,
        superseded: bool = false,
        folder: FolderId = .unset,
        verdict: Verdict = .unknown,
    };

    /// Reads the folder at `path`, which the caller owns (never the mutex held: a streaming pack's index opens stores).
    fn probeVerdict(self: *ModelRegistry, path: []const u8, had_safetensors: bool) Verdict {
        const probe = model_discovery.probeModelDir(self.localIo(), self.allocator, path) catch |err| switch (err) {
            error.ModelDirNotFound, error.UnsupportedArch, error.UnsupportedQuantMode => return if (self.pullWritesAt(path)) .unknown else .not_listable,
            else => return .unknown,
        };
        if (had_safetensors and probe.bytes_on_disk == null) {
            const disk = probeDiskPresence(self.localIo(), path);
            if (disk.indeterminate) return .unknown;
            if (!disk.has_safetensors) {
                return if (self.pullWritesAt(path)) .unknown else .not_listable;
            }
        }
        const streaming = expert_quant.isExpertStreamingArch(probe.model_type) and
            model_discovery.streamingIndexComplete(self.localIo(), self.allocator, path) != null;
        return .{ .facts = .{ .model_type = probe.model_type, .bytes_on_disk = probe.bytes_on_disk, .bytes_linked = probe.bytes_linked, .bytes_total = probe.bytes_total, .streaming_index_complete = streaming } };
    }

    fn hasAnyActiveDownload(self: *const ModelRegistry) bool {
        if (self.active_download_any) |any| return any();
        return self.active_download_gate != null;
    }

    fn hasActiveDownloadFolder(self: *const ModelRegistry, folder: *const FolderId) bool {
        const gate = self.active_download_gate orelse return false;
        const local_io = self.localIo();
        return gate(&local_io, folder);
    }

    fn hasActiveDownloadAt(self: *const ModelRegistry, path: []const u8) bool {
        if (self.active_download_gate == null) return false;
        const folder = FolderId.of(self.localIo(), path) catch return self.hasAnyActiveDownload();
        return self.hasActiveDownloadFolder(&folder);
    }

    /// Whether an active download job or an on-disk `.pull-incomplete` marker in an existing folder is
    /// currently writing `path` (so a half-written `config.json` must not drop the entry). Never calls
    /// `load_gate` / `pack_state.of`, which rejects trashed/missing/incomplete folders.
    fn pullWritesAt(self: *ModelRegistry, path: []const u8) bool {
        return self.hasActiveDownloadAt(path) or pack_state.isPulling(self.localIo(), path);
    }

    /// Whether a `not_listable` verdict read from the path string `at`, as of read `read`, still stands for `e`: it is
    /// listed under that path, nothing holds it and no newer read gave it facts. Caller holds `mutex`.
    fn mayRetireLocked(self: *ModelRegistry, e: *LoadedModel, at: []const u8, read: u64) bool {
        return self.listsLocked(e) and e.path.ptr == at.ptr and e.path.len == at.len and unheldLocked(e) and read >= e.facts_read;
    }

    /// `probed`, read from a copy of the path `read_from` (the entry's own string when the probe began), is the entry's
    /// facts only if that is still the entry's path string; `refreshFactsLocked` then drops it for an entry a load
    /// holds. Caller holds `mutex`.
    pub fn applyProbedLocked(self: *ModelRegistry, e: *LoadedModel, read_from: []const u8, read: u64, probed: Probed) !void {
        if (e.path.ptr != read_from.ptr or e.path.len != read_from.len) return;
        try self.refreshFactsLocked(e, read, probed.model_type, probed.bytes_on_disk, probed.bytes_linked, probed.bytes_total, probed.streaming_index_complete);
    }

    /// An entry no load holds takes the folder's facts as discovery read them now: a pack listed while its pull was
    /// partial would otherwise bill its partial bytes for good, and a folder replaced by another arch's pack would keep
    /// the old arch. A failed load becomes retryable. Caller holds `mutex`.
    pub fn refreshFactsLocked(self: *ModelRegistry, e: *LoadedModel, read: u64, arch_hint: []const u8, bytes_on_disk: ?u64, bytes_linked: u64, bytes_total: ?u64, streaming_index_complete: bool) !void {
        if (e.deleting) return;
        const arch_header = try self.internArch(arch_hint);
        switch (e.state) {
            .unloaded => {},
            // As a settings save does: an attempt reading the files meanwhile stores no failure over it.
            .error_state => self.forgetLoadFailureLocked(e),
            else => return,
        }
        // A read that began before the one these facts came from is older than them.
        if (read < e.facts_read) return;
        e.facts_read = read;
        e.arch_hint.ref.store(arch_header, .release);
        e.bytes_on_disk = bytes_on_disk;
        e.bytes_linked = bytes_linked;
        e.bytes_total = bytes_total;
        e.streaming_index_complete = streaming_index_complete;
        if (e.had_dir and bytes_on_disk != null) e.had_safetensors = true;
    }

    /// `rescan` reading the settings file at `settings_path`.
    /// What a rescan changed: entries registered for new folders, and entries dropped (their folder is gone, or another
    /// entry has it).
    pub const Rescanned = struct { added: u32 = 0, removed: u32 = 0 };

    pub fn rescanWithSettings(self: *ModelRegistry, settings_path: []const u8) !Rescanned {
        return self.rescanWithSettingsAndHf(settings_path, null);
    }

    pub fn rescanWithSettingsAndHf(self: *ModelRegistry, settings_path: []const u8, hf_root_override: ?[]const u8) !Rescanned {
        const boot_roots = if (self.discovery) |d| d.roots else &.{};
        // The settings file's models directory joins the boot roots, so a changed one is found without a restart.
        var file = model_settings.load(self.allocator, self.localIo(), settings_path);
        defer file.deinit();
        const srv = model_settings.server(&file);
        var with_file: [9][]const u8 = undefined;
        const roots = rootsWithFileDir(&with_file, boot_roots, model_settings.shared().launch_locks.models_dir.set, srv.models_dir);
        const hf_on = model_settings.hfCache(model_settings.shared().launch_locks.hf_cache.set, srv.hf_cache).value;
        const hf_root_owned: ?[]u8 = if (hf_on and hf_root_override == null)
            model_discovery.hfHubCacheRoot(self.allocator) catch null
        else
            null;
        defer if (hf_root_owned) |p| self.allocator.free(p);
        const hf_root: ?[]const u8 = if (hf_on) (hf_root_override orelse hf_root_owned) else null;
        const read = blk: {
            self.mutex.lockUncancelable(self.localIo());
            defer self.mutex.unlock(self.localIo());
            break :blk self.beginReadLocked();
        };
        var found: ?model_discovery.DiscoveryResult = if (roots.len == 0 and hf_root == null) null else try model_discovery.discoverModelsWithHf(self.localIo(), self.allocator, roots, hf_root);
        defer if (found) |*f| f.deinit();
        const walked = if (found) |f| f.models else &.{};
        // The folders no walk found are read here too, outside the mutex and under the walk's number, and reconcile
        // applies every verdict: it reads no config.json itself.
        var candidates: std.ArrayList(Candidate) = .empty;
        defer {
            for (candidates.items) |c| self.allocator.free(c.copy);
            candidates.deinit(self.allocator);
        }
        {
            self.mutex.lockUncancelable(self.localIo());
            defer self.mutex.unlock(self.localIo());
            try self.collectUnlistedLocked(walked, &candidates);
        }
        for (candidates.items) |*c| {
            // Unheld stubs that came from the opt-in HF cache leave the list when `hf_cache` is turned off or when
            // the walk already found a superseding copy of the same id (a `models_dir` pack or a newer HF snapshot).
            c.verdict = if (c.from_hf_cache and (!hf_on or c.superseded)) .not_listable else self.probeVerdict(c.copy, c.had_safetensors);
            if (c.verdict == .not_listable) {
                c.folder = FolderId.of(self.localIo(), c.copy) catch .unset;
            }
        }
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        return (try self.applyWalkLocked(read, walked, candidates.items)) orelse .{};
    }

    /// Walk `read`'s reconcile, unless a newer walk already reconciled: then null, and nothing changes (the newer walk
    /// read the disk after this one did). `candidates` are the entries no found folder is, with what a read of their
    /// own folders said. Caller holds `mutex`.
    pub fn applyWalkLocked(self: *ModelRegistry, read: u64, found: []const model_discovery.DiscoveredModel, candidates: []const Candidate) !?Rescanned {
        if (read < self.walk_applied) return null;
        self.walk_applied = read;
        return try self.reconcileLocked(found, read, candidates);
    }

    /// The unheld entries whose folder no found folder is: no root lists them (registered by path, or `--model`), or a
    /// root's walk skipped their folder (gone, or a config discovery skips). Each comes with a copy of its path for the
    /// read that follows outside the mutex. Caller holds `mutex`.
    fn collectUnlistedLocked(self: *ModelRegistry, found: []const model_discovery.DiscoveredModel, out: *std.ArrayList(Candidate)) !void {
        var it = self.entries.valueIterator();
        entries: while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (!unheldLocked(e)) continue;
            if (e.folderNow(self.localIo())) |now| {
                for (found) |m| if (m.folder.eql(&now)) continue :entries;
            } else |_| {}
            const copy = try self.allocator.dupe(u8, e.path);
            errdefer self.allocator.free(copy);
            var superseded = false;
            for (found) |m| {
                if (std.mem.eql(u8, m.id, e.id)) {
                    superseded = true;
                    break;
                }
            }
            try out.append(self.allocator, .{
                .entry = e,
                .at = e.path,
                .copy = copy,
                .from_hf_cache = e.from_hf_cache,
                .had_safetensors = e.had_safetensors,
                .superseded = superseded,
            });
        }
    }

    /// The inventory against the disk, in one pass under `mutex`: drops what is gone (`retireVanishedLocked`), then
    /// joins each folder discovery found to the entry whose path opens it, whatever id registered that entry, and
    /// refreshes it (`refreshFactsLocked`); a folder no entry opens is added under its discovery id, unless that id
    /// names another folder's entry (first wins, as at boot). It reads no config.json: a folder is listable when the
    /// walk found it, and an entry the walk did not find is judged by its `candidates` verdict.
    fn reconcileLocked(self: *ModelRegistry, found: []const model_discovery.DiscoveredModel, read: u64, candidates: []const Candidate) !Rescanned {
        const removed = try self.retireVanishedLocked(read, candidates);
        var added: u32 = 0;
        for (found) |m| {
            if (self.peekByPathLocked(&m.folder)) |e| {
                // Only promote (HF-cache stub -> explicit models_dir); never demote an explicit --model/registerByPath entry.
                if (!m.from_hf_cache) e.from_hf_cache = false;
                try self.refreshFactsLocked(e, read, m.model_type, m.bytes_on_disk, m.bytes_linked, m.bytes_total, m.streaming_index_complete);
                continue;
            }
            if (self.entries.get(m.id) != null) continue;
            const disk: DiskPresence = .{ .exists = m.has_dir, .has_config = m.has_config, .has_safetensors = m.has_safetensors };
            const stub = try self.registerStubAt(m.id, m.path, m.folder, m.bytes_on_disk, m.model_type, m.streaming_index_complete, disk);
            stub.bytes_linked = m.bytes_linked;
            stub.bytes_total = m.bytes_total;
            stub.from_hf_cache = m.from_hf_cache;
            stub.facts_read = read;
            added += 1;
        }
        for (candidates) |c| switch (c.verdict) {
            .facts => |probed| self.applyProbedLocked(c.entry, c.at, read, probed) catch |err|
                log.warn("[registry] {s}: facts not refreshed: {s}\n", .{ c.entry.id, @errorName(err) }),
            .not_listable, .unknown => {},
        };
        return .{ .added = added, .removed = removed };
    }

    /// An entry no load or deletion holds: unloaded or failed, no reference, not mid-delete. Only such an entry is ever dropped.
    fn unheldLocked(e: *const LoadedModel) bool {
        return !e.deleting and (e.state == .unloaded or e.state == .error_state) and e.refcount.load(.seq_cst) == 0;
    }

    /// Takes out of `entries` every unheld entry whose read says its folder is no model discovery lists (gone, without
    /// a config.json or with one discovery skips, no pull writing it), whatever root, or none, listed it, and every
    /// unheld entry whose path now opens the folder of another entry (a link moved onto it): one folder has one entry.
    /// An entry whose path opens another folder, nothing else's, stays and follows it (`FolderId` is derived from the
    /// path each time). A load in flight, a loaded model and a held one stay. Caller holds `mutex`.
    fn retireVanishedLocked(self: *ModelRegistry, read: u64, candidates: []const Candidate) !u32 {
        var gone: std.ArrayList(*LoadedModel) = .empty;
        defer gone.deinit(self.allocator);
        for (candidates) |c| {
            if (c.verdict != .not_listable or !self.mayRetireLocked(c.entry, c.at, read)) continue;
            const busy = if (c.folder.len > 0) self.hasActiveDownloadFolder(&c.folder) else blk: {
                const f = FolderId.of(self.localIo(), c.at) catch break :blk self.hasAnyActiveDownload();
                break :blk self.hasActiveDownloadFolder(&f);
            };
            if (busy) continue;
            try gone.append(self.allocator, c.entry);
        }
        const dropped = gone.items.len;
        const Seen = struct { e: *LoadedModel, folder: FolderId };
        var seen: std.ArrayList(Seen) = .empty;
        defer seen.deinit(self.allocator);
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (std.mem.indexOfScalar(*LoadedModel, gone.items[0..dropped], e) != null) continue;
            try seen.append(self.allocator, .{ .e = e, .folder = e.folderNow(self.localIo()) catch continue });
        }
        // Held entries first, then by id: the copy that stays does not depend on the map's order.
        std.sort.pdq(Seen, seen.items, {}, struct {
            fn less(_: void, a: Seen, b: Seen) bool {
                const a_held = !unheldLocked(a.e);
                if (a_held != !unheldLocked(b.e)) return a_held;
                return std.mem.lessThan(u8, a.e.id, b.e.id);
            }
        }.less);
        for (seen.items, 0..) |cand, i| {
            if (!unheldLocked(cand.e)) continue;
            for (seen.items[0..i]) |kept| if (kept.folder.eql(&cand.folder)) {
                if (self.hasActiveDownloadFolder(&cand.folder)) break;
                try gone.append(self.allocator, cand.e);
                break;
            };
        }
        for (gone.items) |e| try self.retireLocked(e);
        return @intCast(gone.items.len);
    }

    /// Takes `e` out of `entries`; its memory is kept until the registry goes, since `peek` pointers
    /// borrow its id and path, but its CPU state of past loads is not. Caller holds `mutex`; `e` is unheld.
    fn retireLocked(self: *ModelRegistry, e: *LoadedModel) !void {
        try self.retired.ensureUnusedCapacity(self.allocator, self.retired_reserved + 1);
        self.retireLockedAssumeCapacity(e);
    }

    fn setEntryOffLedgerResidentLocked(self: *ModelRegistry, entry: *LoadedModel, bytes: u64) void {
        const prev = entry.off_ledger_counted_bytes;
        if (bytes > prev) {
            _ = self.off_ledger_resident_bytes.fetchAdd(bytes - prev, .acq_rel);
        } else if (bytes < prev) {
            _ = self.off_ledger_resident_bytes.fetchSub(prev - bytes, .acq_rel);
        }
        entry.off_ledger_counted_bytes = bytes;
        if (entry.config) |c| @atomicStore(u64, &c.off_ledger_resident_bytes, bytes, .release);
        if (entry.handle) |h| @atomicStore(u64, &arch_handle.trunk(h).config.off_ledger_resident_bytes, bytes, .release);
    }

    fn retireLockedAssumeCapacity(self: *ModelRegistry, e: *LoadedModel) void {
        self.setEntryOffLedgerResidentLocked(e, 0);
        std.debug.assert(self.retired.capacity - self.retired.items.len > self.retired_reserved);
        self.retired.appendAssumeCapacity(e);
        _ = self.entries.remove(e.id);
        if (std.mem.eql(u8, self.default_id, e.id)) {
            self.default_id = "";
            self.default_source = .none;
            var best: ?*LoadedModel = null;
            var it = self.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const cand = entry_ptr.*;
                if (cand.state != .ready or cand.config == null) continue;
                if (best) |cur| {
                    if (cand.last_used_ns > cur.last_used_ns or
                        (cand.last_used_ns == cur.last_used_ns and std.mem.lessThan(u8, cand.id, cur.id)))
                    {
                        best = cand;
                    }
                } else {
                    best = cand;
                }
            }
            if (best) |b| {
                self.default_id = b.id;
                self.default_source = .promoted;
                log.info("[registry] default model -> {s} (promoted after retiring {s})\n", .{ b.id, e.id });
            }
        }
        e.releaseRetiredCpuState();
        self.state_cond.broadcast(self.localIo());
        log.info("[registry] {s}: its folder is gone, is no model discovery lists, or another entry holds it; dropped from the model list\n", .{e.id});
    }

    pub const DeleteResult = struct {
        id: []u8,
        freed_bytes: u64,
        folder: FolderId = .unset,
    };

    pub const DeleteError = error{
        UnknownModelId,
        HfCacheReadOnly,
        OutsideModelsDir,
        DownloadInProgress,
        ModelBusy,
        DeleteFailed,
        OutOfMemory,
    };

    /// Walk upward from `start_dir` (which must be an existing canonical directory) looking for a `FolderId` match
    /// against `root_fids`. Returns the matched root index and whether `start_dir` itself is a strict descendant of
    /// that root (`depth > 0`), using canonical filesystem path identity (`FolderId`).
    fn matchAncestorRoot(io: std.Io, start_dir: []const u8, root_fids: []const FolderId) ?struct { root_idx: usize, depth: usize } {
        var cur: []const u8 = start_dir;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            const fid = FolderId.of(io, cur) catch return null;
            for (root_fids, 0..) |rf, i| {
                if (fid.eql(&rf)) return .{ .root_idx = i, .depth = depth };
            }
            const next = std.fs.path.dirname(cur) orelse return null;
            if (next.len == cur.len) return null;
            cur = next;
        }
        return null;
    }

    fn hasHfSnapshotSegment(path: []const u8) bool {
        if (std.mem.indexOf(u8, path, "/models--")) |m_idx| {
            if (std.mem.indexOf(u8, path[m_idx + "/models--".len ..], "/snapshots/") != null) return true;
        }
        return false;
    }

    const WritableRoots = struct {
        fids: [10]FolderId = undefined,
        len: usize = 0,
        home_fid: ?FolderId = null,
        hf_fid: ?FolderId = null,

        fn slice(self: *const WritableRoots) []const FolderId {
            return self.fids[0..self.len];
        }
    };

    fn resolveWritableRoots(self: *ModelRegistry, allocator: std.mem.Allocator, settings_path: []const u8) WritableRoots {
        const io = self.localIo();
        var out: WritableRoots = .{};
        const boot_roots = if (self.discovery) |d| d.roots else &.{};
        var file = model_settings.load(self.allocator, io, settings_path);
        defer file.deinit();
        const srv = model_settings.server(&file);
        var with_file: [10][]const u8 = undefined;
        var roots = rootsWithFileDir(with_file[0..9], boot_roots, model_settings.shared().launch_locks.models_dir.set, srv.models_dir);
        var default_root_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.c.getenv("HOME")) |h| {
            const home = std.mem.span(h);
            if (home.len > 0) {
                out.home_fid = FolderId.of(io, home) catch null;
                if (roots.len == 0 and !model_settings.shared().launch_locks.models_dir.set) {
                    if (std.fmt.bufPrint(&default_root_buf, "{s}/.sushi/models", .{home})) |def_root| {
                        with_file[0] = def_root;
                        roots = with_file[0..1];
                    } else |_| {}
                }
            }
        }
        const hf_root_owned = model_discovery.hfHubCacheRoot(allocator) catch null;
        defer if (hf_root_owned) |p| allocator.free(p);
        if (hf_root_owned) |hf_root| {
            if (std.Io.Dir.cwd().openDir(io, hf_root, .{})) |hd| {
                var hdir = hd;
                hdir.close(io);
                out.hf_fid = FolderId.of(io, hf_root) catch null;
            } else |_| {}
        }

        // Only existing directories can serve as writable roots, and never `/`, `$HOME`, or the HF Hub cache.
        for (roots) |r| {
            if (r.len == 0 or !std.fs.path.isAbsolute(r)) continue;
            var rd = std.Io.Dir.cwd().openDir(io, r, .{}) catch continue;
            rd.close(io);
            const rf = FolderId.of(io, r) catch continue;
            if (std.mem.eql(u8, rf.bytes(), "/")) continue;
            if (out.home_fid) |hf| if (rf.eql(&hf)) continue;
            if (out.hf_fid) |hcf| if (rf.eql(&hcf)) continue;
            out.fids[out.len] = rf;
            out.len += 1;
        }
        return out;
    }

    const ValidatedTarget = struct {
        parent_dir: ?std.Io.Dir,
        canon_parent: [:0]u8,
        canon_target: ?[:0]u8,
        base_name: []u8,
        target_st: ?std.Io.File.Stat,
        parent_depth: usize,

        fn deinit(self: *ValidatedTarget, io: std.Io, allocator: std.mem.Allocator) void {
            if (self.parent_dir) |*pd| pd.close(io);
            allocator.free(self.canon_parent);
            if (self.canon_target) |ct| allocator.free(ct);
            allocator.free(self.base_name);
        }
    };

    fn validateDeletePath(self: *ModelRegistry, allocator: std.mem.Allocator, wr: *const WritableRoots, target_path: []const u8) DeleteError!ValidatedTarget {
        const io = self.localIo();
        const clean_target = std.mem.trimEnd(u8, target_path, "/");
        if (clean_target.len == 0 or !std.fs.path.isAbsolute(clean_target)) return error.OutsideModelsDir;
        if (hasHfSnapshotSegment(clean_target)) return error.HfCacheReadOnly;

        const parent_path = std.fs.path.dirname(clean_target) orelse return error.OutsideModelsDir;
        const base_slice = std.fs.path.basename(clean_target);
        if (base_slice.len == 0 or std.mem.eql(u8, base_slice, ".") or std.mem.eql(u8, base_slice, "..")) {
            return error.OutsideModelsDir;
        }
        const base_name = try allocator.dupe(u8, base_slice);
        errdefer allocator.free(base_name);

        var missing_parent = false;
        const canon_parent = std.Io.Dir.cwd().realPathFileAlloc(io, parent_path, allocator) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound => blk: {
                missing_parent = true;
                const parent_fid = FolderId.of(io, parent_path) catch return error.OutsideModelsDir;
                break :blk try allocator.dupeSentinel(u8, parent_fid.bytes(), 0);
            },
            else => return error.OutsideModelsDir,
        };
        errdefer allocator.free(canon_parent);

        if (hasHfSnapshotSegment(canon_parent)) return error.HfCacheReadOnly;
        if (wr.hf_fid) |hcf| {
            const hf_slice = [_]FolderId{hcf};
            if (matchAncestorRoot(io, canon_parent, &hf_slice) != null) return error.HfCacheReadOnly;
        }

        if (missing_parent) {
            // The `<org>` parent was already trashed; verify containment via FolderId walk so we retire cleanly
            // instead of returning 403 OutsideModelsDir.
            const parent_match = matchAncestorRoot(io, canon_parent, wr.slice()) orelse return error.OutsideModelsDir;
            if (parent_match.depth == 0) return error.OutsideModelsDir;
            return .{
                .parent_dir = null,
                .canon_parent = canon_parent,
                .canon_target = null,
                .base_name = base_name,
                .target_st = null,
                .parent_depth = parent_match.depth,
            };
        }

        var parent_dir = std.Io.Dir.openDirAbsolute(io, canon_parent, .{}) catch return error.OutsideModelsDir;
        errdefer parent_dir.close(io);

        // Stat without following symlinks so a symlinked pack folder unlinks only the link itself.
        const target_st: ?std.Io.File.Stat = parent_dir.statFile(io, base_name, .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return error.DeleteFailed,
        };
        const is_symlink = if (target_st) |st| st.kind == .sym_link else false;

        // Verify `canon_parent` lives inside (or equals) an active writable models root.
        const parent_match = matchAncestorRoot(io, canon_parent, wr.slice()) orelse return error.OutsideModelsDir;
        var canon_target: ?[:0]u8 = null;
        errdefer if (canon_target) |ct| allocator.free(ct);
        if (target_st != null and !is_symlink) {
            // Resolve through the already-opened `parent_dir` fd so intermediate symlinks cannot diverge.
            const ct = parent_dir.realPathFileAlloc(io, base_name, allocator) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.OutsideModelsDir,
            };
            canon_target = ct;
            if (hasHfSnapshotSegment(ct)) return error.HfCacheReadOnly;
            if (wr.hf_fid) |hcf| {
                const hf_slice = [_]FolderId{hcf};
                if (matchAncestorRoot(io, ct, &hf_slice) != null) return error.HfCacheReadOnly;
            }
            if (std.mem.eql(u8, ct, "/")) return error.OutsideModelsDir;
            const target_fid = FolderId.of(io, ct) catch return error.OutsideModelsDir;
            if (wr.home_fid) |hf| if (target_fid.eql(&hf)) return error.OutsideModelsDir;
            for (wr.slice()) |rf| if (target_fid.eql(&rf)) return error.OutsideModelsDir;
            const target_parent = std.fs.path.dirname(ct) orelse return error.OutsideModelsDir;
            _ = matchAncestorRoot(io, target_parent, wr.slice()) orelse return error.OutsideModelsDir;
        }
        return .{
            .parent_dir = parent_dir,
            .canon_parent = canon_parent,
            .canon_target = canon_target,
            .base_name = base_name,
            .target_st = target_st,
            .parent_depth = parent_match.depth,
        };
    }

    /// Pre-unload validation for `POST /v1/models/delete`: checks whether `id` is eligible to be deleted
    /// (known, not HF cache, not actively downloading, and inside an active writable models directory)
    /// BEFORE unloading a `.ready` model from GPU memory.
    pub fn validateDeleteTarget(self: *ModelRegistry, allocator: std.mem.Allocator, id: []const u8) DeleteError!void {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        return self.validateDeleteTargetWithSettings(allocator, self.settings_path orelse model_settings.defaultPath(&path_buf), id);
    }

    pub fn validateDeleteTargetWithSettings(self: *ModelRegistry, allocator: std.mem.Allocator, settings_path: []const u8, id: []const u8) DeleteError!void {
        const io = self.localIo();
        const wr = self.resolveWritableRoots(allocator, settings_path);
        const path_copy: []u8 = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            const e = self.peekLocked(id) orelse return error.UnknownModelId;
            if (e.from_hf_cache) return error.HfCacheReadOnly;
            if (e.deleting or e.state == .loading or e.state == .evicting or e.refcount.load(.acquire) > 0) {
                return error.ModelBusy;
            }
            break :blk try allocator.dupe(u8, e.path);
        };
        defer allocator.free(path_copy);
        if (self.hasActiveDownloadAt(path_copy)) return error.DownloadInProgress;
        var validated = try self.validateDeletePath(allocator, &wr, path_copy);
        validated.deinit(io, allocator);
    }

    /// Delete an unloaded model's folder from disk and retire its registry entry (`POST /v1/models/delete`).
    /// Callers must unload a `.ready` entry before calling this. Refuses Hugging Face Hub cache entries,
    /// active downloads, held/loaded entries, and any path outside the active writable models directories.
    pub fn deleteModel(self: *ModelRegistry, allocator: std.mem.Allocator, id: []const u8) DeleteError!DeleteResult {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        return self.deleteModelWithSettings(allocator, self.settings_path orelse model_settings.defaultPath(&path_buf), id);
    }

    pub fn deleteModelWithSettings(self: *ModelRegistry, allocator: std.mem.Allocator, settings_path: []const u8, id: []const u8) DeleteError!DeleteResult {
        const io = self.localIo();
        const wr = self.resolveWritableRoots(allocator, settings_path);

        // Snapshot target identity and verify it is unheld under the registry mutex.
        const Snapshot = struct {
            entry: *LoadedModel,
            path_ptr: [*]const u8,
            path_len: usize,
            id_copy: []u8,
            path_copy: []u8,
            freed_bytes: u64,
        };
        const snap: Snapshot = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            const e = self.peekLocked(id) orelse return error.UnknownModelId;
            if (e.from_hf_cache) return error.HfCacheReadOnly;
            if (!unheldLocked(e)) return error.ModelBusy;
            const id_copy = try allocator.dupe(u8, e.id);
            errdefer allocator.free(id_copy);
            const path_copy = try allocator.dupe(u8, e.path);
            break :blk .{
                .entry = e,
                .path_ptr = e.path.ptr,
                .path_len = e.path.len,
                .id_copy = id_copy,
                .path_copy = path_copy,
                .freed_bytes = (e.bytes_total orelse e.bytes_on_disk orelse 0) -| e.bytes_linked,
            };
        };
        errdefer allocator.free(snap.id_copy);
        defer allocator.free(snap.path_copy);

        if (self.hasActiveDownloadAt(snap.path_copy)) return error.DownloadInProgress;

        var validated = try self.validateDeletePath(allocator, &wr, snap.path_copy);
        defer validated.deinit(io, allocator);

        // Atomically re-verify, reserve retirement capacity, and claim `deleting` under mutex BEFORE touching disk
        // so no load, rescan, download, or duplicate delete can race while `deleteTree` runs, and a disk error
        // rolls back `deleting` without silently dropping an intact entry.
        const target_folder = FolderId.of(io, snap.path_copy) catch FolderId.unset;
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            if (!self.listsLocked(snap.entry) or snap.entry.path.ptr != snap.path_ptr or snap.entry.path.len != snap.path_len) {
                return error.UnknownModelId;
            }
            if (snap.entry.from_hf_cache) return error.HfCacheReadOnly;
            if (!unheldLocked(snap.entry)) return error.ModelBusy;
            if (if (target_folder.len > 0) self.hasActiveDownloadFolder(&target_folder) else self.hasAnyActiveDownload()) {
                return error.DownloadInProgress;
            }
            try self.retired.ensureUnusedCapacity(self.allocator, self.retired_reserved + 1);
            self.retired_reserved += 1;
            snap.entry.deleting = true;
        }
        var retired_ok = false;
        defer if (!retired_ok) {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.retired_reserved -= 1;
            snap.entry.deleting = false;
            self.state_cond.broadcast(io);
        };

        var actual_freed: u64 = 0;
        if (validated.target_st != null) {
            if (validated.parent_dir) |*parent_dir| {
                const cur_st = parent_dir.statFile(io, validated.base_name, .{ .follow_symlinks = false }) catch |err| switch (err) {
                    error.FileNotFound => null,
                    else => return error.DeleteFailed,
                };
                if (cur_st) |st| {
                    if (st.kind == .sym_link) {
                        parent_dir.deleteFile(io, validated.base_name) catch return error.DeleteFailed;
                        actual_freed = 0;
                    } else {
                        parent_dir.deleteTree(io, validated.base_name) catch return error.DeleteFailed;
                        actual_freed = snap.freed_bytes;
                    }
                }
            }
        }

        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.retired_reserved -= 1;
            snap.entry.deleting = false;
            self.retireLockedAssumeCapacity(snap.entry);
            self.walk_applied = self.beginReadLocked();
            retired_ok = true;
        }

        // Clean up an empty `<org>` directory strictly inside the models root (best-effort).
        if (validated.parent_dir != null and validated.parent_depth > 0) {
            if (std.fs.path.dirname(validated.canon_parent)) |grandparent| {
                const org_name = std.fs.path.basename(validated.canon_parent);
                if (org_name.len > 0) {
                    if (std.Io.Dir.openDirAbsolute(io, grandparent, .{})) |gd| {
                        var gp_dir = gd;
                        defer gp_dir.close(io);
                        gp_dir.deleteDir(io, org_name) catch {};
                    } else |_| {}
                }
            }
        }

        // Clean up any saved per-model override section in model-settings.json (best-effort).
        _ = model_settings.removeModelSectionIfPresent(self.allocator, io, settings_path, snap.path_copy) catch {};
        if (validated.canon_target) |ct| {
            if (!std.mem.eql(u8, ct, snap.path_copy)) {
                _ = model_settings.removeModelSectionIfPresent(self.allocator, io, settings_path, ct) catch {};
            }
        }

        model_discovery.clearStubMetaCache(io);
        log.info("[registry] deleted model {s} from disk ({s}, {d} bytes)\n", .{ snap.id_copy, snap.path_copy, actual_freed });
        return .{ .id = snap.id_copy, .freed_bytes = actual_freed, .folder = target_folder };
    }

    const DiskPresence = struct {
        exists: bool = false,
        has_config: bool = false,
        has_safetensors: bool = false,
        /// True when a transient/non-absence filesystem error (e.g. `EMFILE`, `EIO`, `AccessDenied`) prevented
        /// confirming absence; callers must never retire an entry based on an indeterminate probe.
        indeterminate: bool = false,
    };

    /// Lightweight presence check for a model folder on disk: tests directory existence, `config.json` or
    /// `params.json`, and whether at least one readable `*.safetensors` regular file (or non-dangling symlink
    /// to one) is present, so moving either the pack folder or its model files to Trash is detected immediately.
    fn probeDiskPresence(io: std.Io, path: []const u8) DiskPresence {
        if (path.len == 0) return .{};
        const local_io = io_util.local(io);
        var dir = std.Io.Dir.cwd().openDir(local_io, path, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound, error.NotDir => return .{},
            else => return .{ .indeterminate = true },
        };
        defer dir.close(local_io);
        var cfg_err = false;
        const has_cfg = blk: {
            if (dir.statFile(local_io, "config.json", .{})) |st| {
                if (st.kind == .file) break :blk true;
            } else |err| switch (err) {
                error.FileNotFound, error.NotDir => {},
                else => cfg_err = true,
            }
            if (dir.statFile(local_io, "params.json", .{})) |st| {
                if (st.kind == .file) break :blk true;
            } else |err| switch (err) {
                error.FileNotFound, error.NotDir => {},
                else => cfg_err = true,
            }
            break :blk false;
        };
        var has_st = false;
        var st_err = false;
        var it = dir.iterate();
        while (true) {
            const ent_opt = it.next(local_io) catch {
                st_err = true;
                break;
            };
            const ent = ent_opt orelse break;
            if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
            const st = dir.statFile(local_io, ent.name, .{}) catch |err| switch (err) {
                error.FileNotFound, error.NotDir => continue,
                else => {
                    st_err = true;
                    continue;
                },
            };
            if (st.kind == .file) {
                has_st = true;
                break;
            }
        }
        return .{
            .exists = true,
            .has_config = has_cfg,
            .has_safetensors = has_st,
            .indeterminate = (!has_cfg and cfg_err) or (!has_st and st_err),
        };
    }

    /// Retire unheld entries whose folder or model files vanished from disk (e.g. moved to Trash in Finder).
    /// Rate-limited to at most once per second unless `force` is true, and performs all filesystem I/O outside
    /// `self.mutex`. Never retires loaded/in-flight models, synthetic non-existent stubs, or folders with an active pull.
    pub fn pruneVanishedOnDisk(self: *ModelRegistry, force: bool) u32 {
        const io = self.localIo();
        const now_ms = io_util.nowMsMonotonic(io);
        const Cand = struct {
            entry: *LoadedModel,
            at: []const u8,
            path_copy: []u8,
            had_dir: bool,
            had_config: bool,
            had_safetensors: bool,
            folder: FolderId = .unset,
            vanished: bool = false,
        };
        var cands: std.ArrayList(Cand) = .empty;
        defer {
            for (cands.items) |c| self.allocator.free(c.path_copy);
            cands.deinit(self.allocator);
        }
        const read: u64 = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            if (!force and self.last_prune_ms != 0 and now_ms - self.last_prune_ms < 1000) return 0;
            self.last_prune_ms = now_ms;
            const r = self.beginReadLocked();
            var it = self.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const e = entry_ptr.*;
                if (!unheldLocked(e)) continue;
                if (!e.had_dir and !e.had_config and !e.had_safetensors) continue;
                const copy = self.allocator.dupe(u8, e.path) catch continue;
                cands.append(self.allocator, .{
                    .entry = e,
                    .at = e.path,
                    .path_copy = copy,
                    .had_dir = e.had_dir,
                    .had_config = e.had_config,
                    .had_safetensors = e.had_safetensors,
                }) catch {
                    self.allocator.free(copy);
                    continue;
                };
            }
            break :blk r;
        };
        if (cands.items.len == 0) return 0;

        var any_vanished = false;
        for (cands.items) |*c| {
            if (self.pullWritesAt(c.path_copy)) continue;
            const disk = probeDiskPresence(io, c.path_copy);
            if (disk.indeterminate) continue;
            if ((c.had_dir and !disk.exists) or (c.had_config and !disk.has_config) or (c.had_safetensors and !disk.has_safetensors)) {
                c.folder = FolderId.of(io, c.path_copy) catch .unset;
                c.vanished = true;
                any_vanished = true;
            }
        }
        if (!any_vanished) return 0;

        var removed: u32 = 0;
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            for (cands.items) |c| {
                if (!c.vanished) continue;
                if (!self.mayRetireLocked(c.entry, c.at, read)) continue;
                if (if (c.folder.len > 0) self.hasActiveDownloadFolder(&c.folder) else self.hasAnyActiveDownload()) continue;
                self.retireLocked(c.entry) catch continue;
                removed += 1;
            }
            if (removed > 0) self.walk_applied = self.beginReadLocked();
        }
        if (removed > 0) model_discovery.clearStubMetaCache(io);
        return removed;
    }

    /// Look up an entry by id without taking a refcount. Returns null if
    /// the id is unknown. Callers that intend to use the entry for
    /// inference MUST go through `ensureLoaded` instead — this is for read-
    /// only paths (e.g. `/v1/models` listing, log lines).
    ///
    /// The lock is dropped before this returns, so the RESULT is only good
    /// for id/path identity. Reading the entry's retained CPU state needs
    /// `peekLocked` under one unbroken hold — see
    /// `LoadedModel.releaseRetainedCpuState`.
    pub fn peek(self: *ModelRegistry, id: []const u8) ?*LoadedModel {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        return self.peekLocked(id);
    }

    /// `peek` for a caller that already holds `mutex` and must read the
    /// entry's `state` and its retained CPU state without the two drifting
    /// apart. Caller holds `mutex`.
    /// The number of a disk read about to begin. Caller holds `mutex`.
    pub fn beginReadLocked(self: *ModelRegistry) u64 {
        self.reads_begun += 1;
        return self.reads_begun;
    }

    /// Whether `e` is the entry the registry lists under its id (a retired one is not). Caller holds `mutex`.
    pub fn listsLocked(self: *ModelRegistry, e: *const LoadedModel) bool {
        return self.entries.get(e.id) == e;
    }

    pub fn peekLocked(self: *ModelRegistry, id: []const u8) ?*LoadedModel {
        return self.entries.get(id);
    }

    /// Resolve `id_or_empty` ("" or "sushi" → default) to the entry.
    /// Pure ID resolution; does not touch state or refcounts. Returns
    /// `error.UnknownModelId` if the id isn't registered or
    /// `error.NoDefaultModel` if `id_or_empty` is empty AND no default is
    /// set. The returned pointer is borrowed; valid for the registry's
    /// lifetime.
    /// Why `entry` cannot load now (`load_gate`), or null.
    pub fn loadBlocked(self: *const ModelRegistry, buf: []u8, entry: *const LoadedModel) ?[]const u8 {
        const gate = self.load_gate orelse return null;
        const local_io = self.localIo();
        const folder = entry.folderNow(local_io) catch return std.fmt.bufPrint(buf, "The folder of {s} is not a usable path", .{entry.id}) catch "The folder of this model is not a usable path";
        var out_len: usize = 0;
        const ptr = gate(&local_io, buf.ptr, buf.len, &folder, &out_len) orelse return null;
        return ptr[0..out_len];
    }

    pub fn resolveEntry(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        const id = if (id_or_empty.len == 0 or std.mem.eql(u8, id_or_empty, "sushi"))
            self.default_id
        else
            id_or_empty;
        if (id.len == 0) return error.NoDefaultModel;
        return self.entries.get(id) orelse error.UnknownModelId;
    }

    /// Resolve `id` (or the default when `id` is null/empty/"sushi")
    /// to a refcounted `*LoadedModel`. Phase A skeleton: succeeds only on
    /// already-`.ready` entries and waits out `.loading`/`.evicting`
    /// transitions; returns `error.NotLoaded` for `.unloaded` and
    /// `error.LoadFailed` for `.error_state`. Phase D's cold-load path
    /// lives on `Scheduler.ensureLoaded` (which calls into this fast-path
    /// first; on `error.NotLoaded` it triggers a load on the inference
    /// thread and re-enters here when the entry transitions to `.ready`).
    ///
    /// Caller MUST call `release(lm)` once done with the returned pointer.
    pub fn ensureLoaded(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        return self.ensureLoadedNaming(id_or_empty, false, null);
    }

    /// `ensureLoaded` that treats a failed entry as `error.NotLoaded`, so the caller can start a new attempt.
    pub fn ensureLoadedRetrying(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        return self.ensureLoadedNaming(id_or_empty, true, null);
    }

    /// `stored` (null: unread) receives the name of the stored failure a request is refused with, in the same hold.
    pub fn ensureLoadedNaming(self: *ModelRegistry, id_or_empty: []const u8, retry_failed: bool, stored: ?*FailureName) !*LoadedModel {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());

        const id = if (id_or_empty.len == 0 or std.mem.eql(u8, id_or_empty, "sushi"))
            self.default_id
        else
            id_or_empty;

        if (id.len == 0) return error.NoDefaultModel;

        const entry = self.entries.get(id) orelse return error.UnknownModelId;

        while (true) {
            if (!self.listsLocked(entry)) return error.UnknownModelId;
            if (entry.deleting) {
                try self.waitStateChangeLocked();
                continue;
            }
            switch (entry.state) {
                .ready => {
                    _ = entry.refcount.fetchAdd(1, .acq_rel);
                    return entry;
                },
                .loading, .evicting => {
                    try self.waitStateChangeLocked();
                    continue;
                },
                .error_state => {
                    if (retry_failed) return error.NotLoaded;
                    if (stored) |s| s.set(entry.error_name);
                    return loadErrorFromName(entry.error_name);
                },
                .unloaded => return error.NotLoaded,
            }
        }
    }

    /// Phase D: claim the right to perform a cold load for `entry`. Caller
    /// MUST already hold `mutex`. Transitions `.unloaded` → `.loading` and
    /// broadcasts so any other ensureLoaded callers join the wait. Returns
    /// false if the entry isn't in `.unloaded` state (someone else is
    /// already loading it, or it's already ready/error). On false, the
    /// caller should re-check state and wait or fast-path.
    /// On true the claimant holds a reference from here on: a model that turns `.ready` with
    /// none is another load's eviction victim before the claimant wakes.
    pub fn tryBeginLoadLocked(self: *ModelRegistry, entry: *LoadedModel) bool {
        if (entry.state != .unloaded or entry.deleting) return false;
        entry.state = .loading;
        entry.claim_gen +%= 1;
        _ = entry.refcount.fetchAdd(1, .acq_rel);
        entry.memory_context_refusal = null;
        self.state_cond.broadcast(self.localIo());
        return true;
    }

    /// The launch model's load, claimed before the listener accepts, the way a cold load claims its own: it lists
    /// `loading`, a request for it waits in `ensureLoaded` instead of starting a second load, and its estimate counts in
    /// another model's eviction gate. The caller holds the claim's reference until its boot is done. A folder the load
    /// gate refuses is never claimed (`error.PackDownloading`), as with any other load.
    pub fn claimStartupLoad(self: *ModelRegistry, entry: *LoadedModel, estimated: u64) error{PackDownloading}!bool {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        var why: [512]u8 = undefined;
        if (self.loadBlocked(&why, entry) != null) return error.PackDownloading;
        if (!self.tryBeginLoadLocked(entry)) return false;
        self.reserveLoadLocked(entry, estimated);
        return true;
    }

    /// Phase D: roll back a failed load attempt back to `.unloaded` so a
    /// later request can retry. Caller holds `mutex`. The entry's resident
    /// fields should already be cleaned up (or never installed) before
    /// calling.
    pub fn markUnloadedLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        _ = self.residency_gen.fetchAdd(1, .monotonic);
        self.releaseReservationLocked(entry);
        self.setEntryOffLedgerResidentLocked(entry, 0);
        entry.state = .unloaded;
        entry.bytes_resident = 0;
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = null;
        self.state_cond.broadcast(self.localIo());
    }

    /// A claim that never reached the inference thread gives its entry back to the failure it kept, `name` (owned)
    /// included. Caller holds `mutex`.
    fn restoreFailureLocked(self: *ModelRegistry, entry: *LoadedModel, name: []const u8) void {
        self.releaseReservationLocked(entry);
        entry.error_name = name;
        entry.state = .error_state;
        self.state_cond.broadcast(self.localIo());
    }

    /// Phase D: begin evicting `entry`. Caller holds `mutex`. Subsequent
    /// ensureLoaded callers wait on `.evicting`. Returns immediately;
    /// caller MUST call `waitForRefcountZeroLocked` to drain readers
    /// before freeing GPU memory.
    pub fn markEvictingLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        std.debug.assert(entry.state == .ready);
        entry.state = .evicting;
        self.state_cond.broadcast(self.localIo());
    }

    /// Waits for the next state change, the caller holding `mutex`; `error.Shutdown` once a shutdown was asked, whose
    /// entries may never change again.
    pub fn waitStateChangeLocked(self: *ModelRegistry) error{Shutdown}!void {
        if (self.shutting_down.load(.acquire)) return error.Shutdown;
        _ = self.state_waiters.fetchAdd(1, .acq_rel);
        defer _ = self.state_waiters.fetchSub(1, .acq_rel);
        self.state_cond.waitUncancelable(self.localIo(), &self.mutex);
    }

    /// From here every wait on an entry's state or on its readers ends with `error.Shutdown`; wakes those waiting now.
    pub fn beginShutdown(self: *ModelRegistry) void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        self.shutting_down.store(true, .release);
        self.state_cond.broadcast(self.localIo());
    }

    /// Phase D: block until `entry.refcount == 0`. Caller holds `mutex`.
    /// Wakes when any `release` lands on a zero refcount.
    pub fn waitForRefcountZeroLocked(self: *ModelRegistry, entry: *LoadedModel) error{Shutdown}!void {
        while (entry.refcount.load(.acquire) != 0) {
            if (self.shutting_down.load(.acquire)) return error.Shutdown;
            self.state_cond.waitUncancelable(self.localIo(), &self.mutex);
        }
    }

    /// `waitForRefcountZeroLocked` for at most `ms`; false when a reader still holds `entry` then.
    pub fn waitForRefcountZeroWithinLocked(self: *ModelRegistry, entry: *LoadedModel, ms: i64) error{Shutdown}!bool {
        _ = self.state_waiters.fetchAdd(1, .acq_rel);
        defer _ = self.state_waiters.fetchSub(1, .acq_rel);
        const deadline = io_util.nowMsMonotonic(self.localIo()) + ms;
        while (entry.refcount.load(.acquire) != 0) {
            if (self.shutting_down.load(.acquire)) return error.Shutdown;
            const left = deadline - io_util.nowMsMonotonic(self.localIo());
            if (left <= 0) return false;
            self.state_cond.waitTimeout(self.localIo(), &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(left), .clock = .awake } }) catch {};
        }
        return true;
    }

    /// Phase D: finalize an eviction after `unloadResident()` has been
    /// called on the inference thread. Caller holds `mutex`. Updates the
    /// summed-bytes accounting and flips state to `.unloaded`.
    pub fn finalizeEvictionLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        _ = self.residency_gen.fetchAdd(1, .monotonic);
        self.setEntryOffLedgerResidentLocked(entry, 0);
        // bytes_resident was zeroed by unloadResident already; we still
        // subtract its previous accounting here. Because we already
        // synced `current_resident_bytes` at markReady time, just clear.
        // Defensive: cap subtraction at zero in case of double-call.
        // (unloadResident sets bytes_resident=0 itself, so we tracked the
        // pre-eviction value externally — pass-through here is a no-op.)
        entry.state = .unloaded;
        entry.error_name = null;
        // A default whose model left no longer pins the alias: the next chat-capable load takes it, as on a headless
        // server, so a "sushi" request never loads the unloaded default beside the model the user loaded.
        if (std.mem.eql(u8, self.default_id, entry.id) and self.default_source == .explicit) self.default_source = .explicit_unloaded;
        self.state_cond.broadcast(self.localIo());
    }

    /// A load of another model than `entry` is in flight. Caller holds `mutex`.
    pub fn otherLoadInFlightLocked(self: *const ModelRegistry, entry: *const LoadedModel) bool {
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| if (entry_ptr.* != entry and entry_ptr.*.state == .loading) return true;
        return false;
    }

    pub fn countLoadedLocked(self: *const ModelRegistry) u32 {
        var n: u32 = 0;
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state == .ready or entry.state == .evicting) n += 1;
        }
        return n;
    }

    /// Phase D: subtract `bytes` from the resident accounting. Caller holds
    /// `mutex`. Used after `unloadResident()` to keep `current_resident_bytes`
    /// in sync with the actual GPU footprint.
    pub fn accountEvictedLocked(self: *ModelRegistry, bytes: u64) void {
        if (self.current_resident_bytes >= bytes) {
            self.current_resident_bytes -= bytes;
        } else {
            self.current_resident_bytes = 0;
        }
    }

    /// Release a borrowed pointer obtained from `ensureLoaded`. Decrements
    /// the refcount and bumps `last_used_ns` so LRU picks an older entry
    /// over this one next. Wakes anyone waiting on eviction.
    pub fn release(self: *ModelRegistry, lm: *LoadedModel) void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        self.lru_clock += 1;
        lm.last_used_ns = self.lru_clock;
        lm.last_used_ms.store(io_util.nowMsMonotonic(self.localIo()), .release);
        self.releaseRefLocked(lm);
    }

    /// Release a borrow taken for a STATUS read, leaving both recency stamps
    /// alone. A poll is not use: the app's tray polls `/props` every 3s, so
    /// stamping here pins every resident model against `--idle-evict-secs`
    /// forever and the sweep never fires. The refcount protocol is unchanged,
    /// so the pointer is still protected for as long as the caller holds it.
    pub fn releaseStatus(self: *ModelRegistry, lm: *LoadedModel) void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        self.releaseRefLocked(lm);
    }

    /// Shared tail of `release` and `releaseStatus`. Caller holds `mutex`.
    fn releaseRefLocked(self: *ModelRegistry, lm: *LoadedModel) void {
        const prev = lm.refcount.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        // Broadcast so an evictor waiting for refcount == 0 wakes.
        if (prev == 1) self.state_cond.broadcast(self.localIo());
    }

    /// Pick the least-recently-used `.ready` entry whose refcount is 0,
    /// excluding `exclude_id` (typically the entry the caller is about to
    /// load — never evict ourselves). Returns null if no evictable entry
    /// exists. Caller holds `mutex`.
    pub fn pickLruEvictable(self: *ModelRegistry, exclude_id: []const u8) ?*LoadedModel {
        return self.pickLruEvictableFiltered(exclude_id, false);
    }

    /// Stack-backed point-in-time snapshot of active (`.ready`, `.loading`, `.evicting`) entries for
    /// `residency_policy` decisions. Zero heap allocation up to 64 concurrently active models; falls back
    /// seamlessly to `self.allocator` above that.
    const ActiveSnapshot = struct {
        const stack_cap = 64;

        ptrs_stack: [stack_cap]*LoadedModel = undefined,
        entries_stack: [stack_cap]residency_policy.Entry = undefined,
        ptrs_heap: ?[]*LoadedModel = null,
        entries_heap: ?[]residency_policy.Entry = null,
        ptrs: []*LoadedModel = &.{},
        entries: []residency_policy.Entry = &.{},
        target_index: ?usize = null,
        allocator: ?std.mem.Allocator = null,

        fn captureLocked(self: *ActiveSnapshot, reg: *const ModelRegistry, target_id: ?[]const u8) error{OutOfMemory}!void {
            var active_count: usize = 0;
            var it_count = reg.entries.valueIterator();
            while (@constCast(&it_count).next()) |entry_ptr| {
                switch (entry_ptr.*.state) {
                    .ready, .loading, .evicting => active_count += 1,
                    .unloaded, .error_state => {},
                }
            }
            if (active_count <= stack_cap) {
                self.ptrs = self.ptrs_stack[0..active_count];
                self.entries = self.entries_stack[0..active_count];
            } else {
                const ptrs_mem = try reg.allocator.alloc(*LoadedModel, active_count);
                errdefer reg.allocator.free(ptrs_mem);
                const entries_mem = try reg.allocator.alloc(residency_policy.Entry, active_count);
                self.ptrs_heap = ptrs_mem;
                self.entries_heap = entries_mem;
                self.ptrs = ptrs_mem;
                self.entries = entries_mem;
                self.allocator = reg.allocator;
            }
            var idx: usize = 0;
            var it = reg.entries.valueIterator();
            while (@constCast(&it).next()) |entry_ptr| {
                const entry = entry_ptr.*;
                const pstate: residency_policy.State = switch (entry.state) {
                    .ready => .ready,
                    .loading => .loading,
                    .evicting => .evicting,
                    .unloaded, .error_state => continue,
                };
                if (target_id) |tid| {
                    if (std.mem.eql(u8, entry.id, tid)) self.target_index = idx;
                }
                var post_cede_unseen: u64 = 0;
                var cedable_now: u64 = 0;
                var cedable_after_parked: u64 = 0;
                var ledger_budget: u64 = 0;
                var ledger_floor: u64 = 0;
                if (entry.state == .ready) {
                    if (entry.config) |cfg| if (cfg.static_ledger) |l| {
                        const cs = l.cedeSnapshot();
                        post_cede_unseen = cs.postCedeUnseenFor(entry.bytes_resident);
                        cedable_now = cs.cedable_now;
                        cedable_after_parked = cs.cedable_after_parked;
                        ledger_budget = cs.budget;
                        ledger_floor = cs.floor;
                    };
                }
                self.ptrs[idx] = entry;
                self.entries[idx] = .{
                    .index = idx,
                    .state = pstate,
                    .pinned = entry.refcount.load(.acquire) != 0,
                    .is_ledger = isLedgerEntry(entry),
                    .last_used_ns = entry.last_used_ns,
                    .last_used_ms = entry.last_used_ms.load(.acquire),
                    .bytes_resident = entry.bytes_resident,
                    .load_estimate = entry.load_estimate,
                    .post_cede_unseen = post_cede_unseen,
                    .cedable_now = cedable_now,
                    .cedable_after_parked = cedable_after_parked,
                    .ledger_budget = ledger_budget,
                    .ledger_floor = ledger_floor,
                };
                idx += 1;
            }
        }

        fn deinit(self: *ActiveSnapshot) void {
            if (self.allocator) |a| {
                if (self.ptrs_heap) |p| a.free(p);
                if (self.entries_heap) |e| a.free(e);
            }
        }
    };

    pub fn residencyPolicyLocked(self: *const ModelRegistry) residency_policy.Policy {
        return .{
            .max_resident_models = self.max_resident_models,
            .max_resident_mem = self.max_resident_mem,
            .mem_cap_binds_alone = self.mem_cap_binds_alone,
            .static_ceiling_bytes = self.static_ceiling_bytes,
        };
    }

    fn totalsLocked(self: *const ModelRegistry) residency_policy.Totals {
        return .{
            .resident_bytes = self.current_resident_bytes,
            .reserved_bytes = self.reserved_bytes,
        };
    }

    fn pickLruEvictableFiltered(self: *ModelRegistry, exclude_id: []const u8, skip_ledger: bool) ?*LoadedModel {
        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, exclude_id) catch return null;
        defer snap.deinit();
        const pos = residency_policy.pickLruVictimPos(snap.entries, snap.target_index, &.{}, skip_ledger) orelse return null;
        return snap.ptrs[pos];
    }

    /// Is this entry idle-evictable right now: resident, nobody holding it,
    /// and untouched for at least `window_ms`. The sweep's pick and its commit
    /// both ask THIS, so the two can never drift apart. Caller holds `mutex`.
    pub fn idleEvictable(entry: *LoadedModel, now_ms: i64, window_ms: i64) bool {
        if (entry.state != .ready) return false;
        if (entry.refcount.load(.acquire) != 0) return false;
        // `now_ms - used` and not `used < deadline`: the boot clock's epoch
        // is arbitrary, so the subtraction is the only meaningful form.
        return now_ms - entry.last_used_ms.load(.acquire) >= window_ms;
    }

    pub const IdleEvictScan = struct {
        victim: ?*LoadedModel = null,
        /// Earliest ms until any idle (`.ready`, `refcount == 0`) entry expires; null when none exists.
        min_remaining_ms: ?i64 = null,
    };

    /// Scans `.ready` unborrowed entries: returns the oldest already-due victim (if any) plus the shortest
    /// remaining idle window so `idleEvictLoop` can park at 0 wakeups/s when empty or sleep to the next expiry.
    /// Caller holds `mutex`.
    pub fn idleEvictScanLocked(self: *ModelRegistry, now_ms: i64, window_ms: i64) IdleEvictScan {
        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, null) catch return .{};
        defer snap.deinit();
        const scan = residency_policy.scanIdleEvictable(snap.entries, now_ms, window_ms);
        return .{
            .victim = if (scan.victim_index) |idx| snap.ptrs[idx] else null,
            .min_remaining_ms = scan.min_remaining_ms,
        };
    }

    /// Pick one idle-evictable entry, oldest first. Null when nothing
    /// qualifies. Caller holds `mutex`. One entry per call, so the caller can
    /// drop the mutex for the (slow, stream-bound) unload and re-ask.
    pub fn pickIdleEvictable(self: *ModelRegistry, now_ms: i64, window_ms: i64) ?*LoadedModel {
        return self.idleEvictScanLocked(now_ms, window_ms).victim;
    }

    /// Mark an entry as `.ready` after the inference thread finishes
    /// loading. Must be called under `mutex`; broadcasts on the cond-var
    /// so blocked `ensureLoaded` callers wake. Caller has already
    /// populated weights/transformer/etc on `entry`; this just updates
    /// the bookkeeping + state field.
    pub fn markReadyLocked(self: *ModelRegistry, entry: *LoadedModel, bytes_resident: u64) void {
        _ = loadGeneration().fetchAdd(1, .monotonic);
        _ = self.residency_gen.fetchAdd(1, .monotonic);
        self.releaseReservationLocked(entry); // pending estimate → actual residency
        entry.bytes_resident = bytes_resident;
        entry.state = .ready;
        runtime_state.watchPack(entry.path);
        entry.memory_context_refusal = null;
        entry.error_name = null;
        self.lru_clock += 1;
        entry.last_used_ns = self.lru_clock;
        // A model loaded and never used still has an idle window: without this
        // it would carry last_used_ms == 0 and be evicted on the sweep's first
        // tick, undoing an explicit /v1/load-model the moment it finished.
        entry.last_used_ms.store(io_util.nowMsMonotonic(self.localIo()), .release);
        self.current_resident_bytes += bytes_resident;
        const on_ledger = if (entry.config) |c| c.static_ledger != null else false;
        self.setEntryOffLedgerResidentLocked(entry, if (on_ledger) 0 else bytes_resident);
        // Headless default promotion: a server started without --model has no
        // default, so requests addressing the "sushi" alias (the app's
        // chat/avatar surfaces, Claude Code) 503 with no_model even after the
        // user loads a chat model via /v1/load-model — the live gen-first→
        // chat-later hole (2026-07-05). The LATEST chat-capable load is the
        // default, so a model-less request never swaps back to an older model;
        // an explicit default (`--model`, `setDefault`) is never stolen.
        if (std.mem.eql(u8, self.default_id, entry.id)) {
            if (self.default_source == .explicit_unloaded) self.default_source = .explicit;
        } else if ((self.default_id.len == 0 or self.default_source != .explicit) and entry.config != null) {
            self.default_id = entry.id;
            self.default_source = .promoted;
            log.info("[registry] default model -> {s} (latest chat-capable load on a headless server)\n", .{entry.id});
        }
        self.state_cond.broadcast(self.localIo());
    }

    /// Reserve `estimated` bytes against `reserved_bytes` for an entry that has
    /// just claimed `.loading`. Counted in the eviction gate so concurrent
    /// loads see this pending allocation. Released by markReady/Error/Unloaded.
    /// Caller holds `mutex`.
    pub fn reserveLoadLocked(self: *ModelRegistry, entry: *LoadedModel, estimated: u64) void {
        self.reserveLoadWithLedgerLocked(entry, estimated, false);
    }

    /// Reserves `estimated` bytes for an in-flight load of `entry`, recording whether the incoming load will
    /// be governed by a static ledger (`on_ledger`). Caller holds `mutex`.
    pub fn reserveLoadWithLedgerLocked(self: *ModelRegistry, entry: *LoadedModel, estimated: u64, on_ledger: bool) void {
        // Release any stale prior reservation first (defensive; should be 0).
        self.releaseReservationLocked(entry);
        entry.load_estimate = estimated;
        entry.load_on_ledger = on_ledger;
        self.reserved_bytes += estimated;
    }

    /// Drop an entry's in-flight load reservation (no-op if it never reserved).
    /// Caller holds `mutex`.
    fn releaseReservationLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        entry.load_on_ledger = false;
        if (entry.load_estimate == 0) return;
        if (self.reserved_bytes >= entry.load_estimate) {
            self.reserved_bytes -= entry.load_estimate;
        } else {
            self.reserved_bytes = 0;
        }
        entry.load_estimate = 0;
    }

    /// Undo a `markEvictingLocked` — return a victim that was selected for
    /// eviction back to `.ready` (used when an eviction PLAN can't be fully
    /// satisfied and must roll back). Caller holds `mutex`.
    pub fn unmarkEvictingLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        std.debug.assert(entry.state == .evicting);
        entry.state = .ready;
        self.state_cond.broadcast(self.localIo());
    }

    /// Effective static-bill ceiling under the auto cap (`mem_cap_binds_alone == false`).
    pub fn effectiveStaticCeiling(self: *const ModelRegistry) u64 {
        return self.residencyPolicyLocked().effectiveStaticCeiling();
    }

    /// One surviving ledger donor's planned cede contribution in `previewLoadLocked`.
    pub const PreviewDonor = struct {
        entry: *LoadedModel,
        idle_bytes: u64,
        parked_bytes: u64,
        total_bytes: u64,
        budget_before: u64,
        budget_after: u64,
        floor_bytes: u64,
    };

    /// Dry-run residency plan for loading a target model (used by `GET /v1/models/load-preview`).
    /// Never mutates registry state, refcounts, reservations, or donor ledgers.
    pub const LoadPreview = struct {
        policy: residency_policy.Policy,
        already_loaded: bool = false,
        in_transition: bool = false,
        other_loading: bool = false,
        fits: bool = false,
        loads_alone: bool = false,
        refusal_reason: ?residency_policy.RefusalReason = null,
        bounds: residency_policy.RefusalBounds = .{ .cap = 0, .held = 0 },
        unload_len: usize = 0,
        cede_len: usize = 0,
        pinned_len: usize = 0,
        total_cede_bytes: u64 = 0,
        idle_cede_bytes: u64 = 0,
        parked_cede_bytes: u64 = 0,
        shortfall_remaining: u64 = 0,
    };

    /// Unified eviction planner backed by `residency_policy.planLoad`: snapshots active entries atomically under
    /// `self.mutex`, decides the exact victim list or structured refusal without speculative state mutation, and
    /// marks chosen victims `.evicting` only on `.admit`. Caller holds `mutex`.
    pub fn planEvictionsDetailedLocked(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel) residency_policy.PlanOutcome {
        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, exclude_id) catch {
            return .{ .refuse = .{
                .reason = .victim_buffer_full,
                .bounds = .{ .cap = self.max_resident_mem, .held = self.current_resident_bytes +| self.reserved_bytes },
                .pinned_count = 0,
            } };
        };
        defer snap.deinit();

        const target_entry = self.entries.get(exclude_id);
        const incoming: residency_policy.Incoming = if (target_entry) |e| .{
            .target_index = snap.target_index,
            .estimate_bytes = e.load_estimate,
            .on_ledger = e.load_on_ledger,
            .already_reserved = e.state == .loading,
        } else .{
            .target_index = null,
            .estimate_bytes = 0,
            .on_ledger = false,
            .already_reserved = false,
        };

        var idx_stack: [64]usize = undefined;
        var idx_heap: ?[]usize = null;
        defer if (idx_heap) |h| self.allocator.free(h);
        const victim_indices: []usize = if (out.len <= idx_stack.len)
            idx_stack[0..out.len]
        else blk: {
            idx_heap = self.allocator.alloc(usize, out.len) catch {
                return .{ .refuse = .{
                    .reason = .victim_buffer_full,
                    .bounds = residency_policy.refusalBounds(self.residencyPolicyLocked(), self.totalsLocked(), snap.entries, incoming),
                    .pinned_count = residency_policy.countPinned(snap.entries, snap.target_index),
                } };
            };
            break :blk idx_heap.?;
        };

        const outcome = residency_policy.planLoad(
            self.residencyPolicyLocked(),
            self.totalsLocked(),
            snap.entries,
            incoming,
            victim_indices,
        );
        switch (outcome) {
            .admit => |ad| {
                for (victim_indices[0..ad.victims_len], 0..) |v_idx, i| {
                    const victim = snap.ptrs[v_idx];
                    self.markEvictingLocked(victim);
                    out[i] = victim;
                }
            },
            .refuse => {},
        }
        return outcome;
    }

    /// Select LRU victims to evict so that, once `entry` (already `.loading`,
    /// with its estimate reserved) becomes resident, both caps hold. Marks each
    /// chosen victim `.evicting` and writes it into `out`; returns the count,
    /// or null if the caps can't be met (no more evictable victims, or `out`
    /// too small) — leaving the registry untouched on refusal. Caller holds `mutex`
    /// and must drain each returned victim's refcount, then hand them to the load request to free.
    pub fn planEvictionsLocked(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel) ?usize {
        return switch (self.planEvictionsDetailedLocked(exclude_id, out)) {
            .admit => |ad| ad.victims_len,
            .refuse => null,
        };
    }

    /// Dry-run pre-load residency preview for `target` at `(estimate_bytes, on_ledger)`: reports which idle
    /// resident models would be unloaded, which surviving ledger donors would cede headroom (idle vs parked D86),
    /// or which pinned active models prevent admission. Never mutates registry or ledger state. Caller holds `mutex`.
    pub fn previewLoadLocked(
        self: *const ModelRegistry,
        target: *LoadedModel,
        estimate_bytes: u64,
        on_ledger: bool,
        fallback_ceiling: u64,
        unload_out: []*LoadedModel,
        cede_out: []PreviewDonor,
        pinned_out: []*LoadedModel,
    ) LoadPreview {
        const policy = self.residencyPolicyLocked();
        const other_loading = self.otherLoadInFlightLocked(target);
        if (target.state == .ready) {
            return .{
                .policy = policy,
                .already_loaded = true,
                .other_loading = other_loading,
                .fits = true,
            };
        }
        if (target.state == .loading or target.state == .evicting) {
            return .{
                .policy = policy,
                .in_transition = true,
                .other_loading = other_loading,
                .fits = target.state == .loading,
            };
        }

        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, target.id) catch {
            return .{
                .policy = policy,
                .other_loading = other_loading,
                .fits = false,
                .refusal_reason = .victim_buffer_full,
            };
        };
        defer snap.deinit();

        const incoming: residency_policy.Incoming = .{
            .target_index = snap.target_index,
            .estimate_bytes = estimate_bytes,
            .on_ledger = on_ledger,
            .already_reserved = false,
        };

        var victim_idx_stack: [64]usize = undefined;
        const victim_cap = @min(unload_out.len, victim_idx_stack.len);
        const outcome = residency_policy.planLoad(
            policy,
            self.totalsLocked(),
            snap.entries,
            incoming,
            victim_idx_stack[0..victim_cap],
        );
        switch (outcome) {
            .admit => |ad| {
                for (victim_idx_stack[0..ad.victims_len], 0..) |v_idx, i| {
                    unload_out[i] = snap.ptrs[v_idx];
                }
                const shortfall = residency_policy.previewCedeShortfall(
                    policy,
                    snap.entries,
                    incoming,
                    victim_idx_stack[0..ad.victims_len],
                    fallback_ceiling,
                );
                var donor_act_stack: [64]residency_policy.DonorAction = undefined;
                const donor_cap = @min(cede_out.len, donor_act_stack.len);
                const cede = residency_policy.planDonorCede(
                    snap.entries,
                    snap.target_index,
                    victim_idx_stack[0..ad.victims_len],
                    shortfall,
                    donor_act_stack[0..donor_cap],
                );
                for (donor_act_stack[0..cede.len], 0..) |act, i| {
                    cede_out[i] = .{
                        .entry = snap.ptrs[act.index],
                        .idle_bytes = act.idle_bytes,
                        .parked_bytes = act.parked_bytes,
                        .total_bytes = act.total_bytes,
                        .budget_before = act.budget_before,
                        .budget_after = act.budget_after,
                        .floor_bytes = act.floor_bytes,
                    };
                }
                return .{
                    .policy = policy,
                    .other_loading = other_loading,
                    .fits = true,
                    .loads_alone = ad.loads_alone,
                    .unload_len = ad.victims_len,
                    .cede_len = cede.len,
                    .total_cede_bytes = cede.total_given,
                    .idle_cede_bytes = cede.idle_given,
                    .parked_cede_bytes = cede.parked_given,
                    .shortfall_remaining = cede.shortfall_remaining,
                };
            },
            .refuse => |r| {
                var pinned_idx_stack: [64]usize = undefined;
                const pinned_cap = @min(pinned_out.len, pinned_idx_stack.len);
                const n_pin = residency_policy.collectPinnedBlockers(snap.entries, snap.target_index, pinned_idx_stack[0..pinned_cap]);
                for (pinned_idx_stack[0..n_pin], 0..) |p_idx, i| {
                    pinned_out[i] = snap.ptrs[p_idx];
                }
                return .{
                    .policy = policy,
                    .other_loading = other_loading,
                    .fits = false,
                    .refusal_reason = r.reason,
                    .bounds = r.bounds,
                    .pinned_len = n_pin,
                };
            },
        }
    }

    /// Strict non-evicting headroom check: returns true iff `entry` is already loaded/loading OR can be
    /// loaded beside every currently resident/loading model (accounting for each ready ledger's non-cedable
    /// post-cede commitment and the incoming model's weights + KV/context estimate) with ZERO evictions.
    /// Caller holds `mutex`.
    pub fn canFitBesideLoadedLocked(
        self: *const ModelRegistry,
        entry: *const LoadedModel,
        estimate_bytes: u64,
        on_ledger: bool,
    ) bool {
        if (entry.deleting) return false;
        switch (entry.state) {
            .ready, .loading => return true,
            .evicting, .error_state => return false,
            .unloaded => {},
        }
        if (estimate_bytes == 0) return false;
        var why_buf: [256]u8 = undefined;
        if (self.loadBlocked(&why_buf, entry) != null) return false;

        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, entry.id) catch return false;
        defer snap.deinit();

        const policy = self.residencyPolicyLocked();
        const held_count = residency_policy.countHeld(snap.entries, snap.target_index);
        if (held_count +| 1 > policy.effectiveMaxModels()) return false;

        const totals = self.totalsLocked();
        const unseen = residency_policy.sumPostCedeUnseen(snap.entries, snap.target_index, &.{});
        const total_projected = totals.resident_bytes +| totals.reserved_bytes +| unseen +| estimate_bytes;

        var nl_resident: u64 = 0;
        var nl_reserved: u64 = 0;
        var max_ledger_budget: u64 = 0;
        for (snap.entries) |e| {
            switch (e.state) {
                .ready => {
                    if (!e.is_ledger) nl_resident +|= e.bytes_resident;
                    if (e.ledger_budget > max_ledger_budget) max_ledger_budget = e.ledger_budget;
                },
                .evicting => if (!e.is_ledger) {
                    nl_resident +|= e.bytes_resident;
                },
                .loading => if (!e.is_ledger and (snap.target_index == null or e.index != snap.target_index.?)) {
                    nl_reserved +|= e.load_estimate;
                },
                .unloaded, .error_state => {},
            }
        }
        const non_ledger_projected = nl_resident +| nl_reserved +| (if (on_ledger) @as(u64, 0) else estimate_bytes);

        if (policy.max_resident_mem == 0) {
            // Under `--max-resident-mem 0`, still enforce the wired static ceiling (or active ledger budget)
            // so fast-model autoload never oversubscribes the GPU ceiling.
            const fallback_cap = if (policy.static_ceiling_bytes > 0) policy.static_ceiling_bytes else max_ledger_budget;
            if (fallback_cap > 0 and total_projected > fallback_cap) return false;
        } else if (policy.mem_cap_binds_alone) {
            if (total_projected > policy.max_resident_mem) return false;
        } else {
            if (non_ledger_projected > policy.max_resident_mem) return false;
            const static_ceil = policy.effectiveStaticCeiling();
            if (static_ceil > 0 and total_projected > static_ceil) return false;
        }
        return true;
    }

    /// Public thread-safe wrapper for `canFitBesideLoadedLocked`.
    pub fn canFitBesideLoaded(self: *ModelRegistry, id: []const u8, probe: FastModelProbe) bool {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        const entry = self.entries.get(id) orelse return false;
        const est = probe.estimate_bytes orelse defaultFastModelEstimateBytes(entry, probe.kv_reserve_bytes);
        return self.canFitBesideLoadedLocked(entry, est, probe.on_ledger);
    }

    /// Headroom-aware fast-model resolution with default sizing probe.
    /// Never evicts the primary serving model; if `configured_fast_model` is evicted later by another load,
    /// the next call seamlessly re-evaluates headroom and falls back to `primary_id`.
    pub fn resolveFastModel(
        self: *ModelRegistry,
        configured_fast_model: ?[]const u8,
        primary_id: ?[]const u8,
    ) FastModelResolution {
        return self.resolveFastModelWithProbe(configured_fast_model, primary_id, .{});
    }

    /// Headroom-aware fast-model resolution with explicit probe parameters (sizing, ledger mode, fallback logging).
    pub fn resolveFastModelWithProbe(
        self: *ModelRegistry,
        configured_fast_model: ?[]const u8,
        primary_id: ?[]const u8,
        probe: FastModelProbe,
    ) FastModelResolution {
        const primary: ?[]const u8 = if (primary_id) |p| (if (p.len > 0) p else null) else null;
        const cfg: ?[]const u8 = if (configured_fast_model) |c| (if (c.len > 0) c else null) else null;
        if (cfg == null) {
            return .{
                .configured = null,
                .active = primary,
                .mode = .default_primary,
            };
        }

        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());

        const entry = self.entries.get(cfg.?) orelse return .{
            .configured = cfg,
            .active = primary,
            .mode = .fallback_not_found,
        };

        switch (entry.state) {
            .ready => return .{
                .configured = cfg,
                .active = entry.id,
                .mode = .explicit_loaded,
            },
            .loading => return .{
                .configured = cfg,
                .active = entry.id,
                .mode = .explicit_autoloaded,
            },
            .unloaded => {
                const est = probe.estimate_bytes orelse defaultFastModelEstimateBytes(entry, probe.kv_reserve_bytes);
                if (self.canFitBesideLoadedLocked(entry, est, probe.on_ledger)) {
                    return .{
                        .configured = cfg,
                        .active = entry.id,
                        .mode = .explicit_autoloaded,
                    };
                }
                if (probe.log_fallback) self.logFastFallbackOnce(cfg.?, primary);
                return .{
                    .configured = cfg,
                    .active = primary,
                    .mode = .fallback_no_headroom,
                };
            },
            .evicting, .error_state => {
                if (probe.log_fallback) self.logFastFallbackOnce(cfg.?, primary);
                return .{
                    .configured = cfg,
                    .active = primary,
                    .mode = .fallback_no_headroom,
                };
            },
        }
    }

    fn logFastFallbackOnce(self: *ModelRegistry, fast_id: []const u8, primary: ?[]const u8) void {
        var hasher = std.hash.Wyhash.init(0x5f4a_5354_4d4f_444c);
        const gen = self.residency_gen.load(.monotonic);
        hasher.update(std.mem.asBytes(&gen));
        hasher.update(fast_id);
        const raw = hasher.final();
        const token: u64 = if (raw == 0) 1 else raw;
        if (self.fast_fallback_logged_token.swap(token, .acq_rel) != token) {
            log.info("[fast-model] {s}: insufficient headroom beside loaded models; falling back to {s}\n", .{
                fast_id,
                primary orelse "<none>",
            });
        }
    }

    /// Binding cap and resident+in-flight bytes beside `exclude_id` (excluding `exclude_id`'s own reservation),
    /// matching the exact bound that tripped `planEvictionsLocked`. Caller holds `mutex`.
    pub fn memCapForRefusalLocked(self: *const ModelRegistry, exclude_id: []const u8, incoming_estimate: u64) struct { cap: u64, held: u64 } {
        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, exclude_id) catch {
            return .{ .cap = self.max_resident_mem, .held = self.current_resident_bytes +| (self.reserved_bytes -| incoming_estimate) };
        };
        defer snap.deinit();
        const target = self.entries.get(exclude_id);
        const bounds = residency_policy.refusalBounds(
            self.residencyPolicyLocked(),
            self.totalsLocked(),
            snap.entries,
            .{
                .target_index = snap.target_index,
                .estimate_bytes = incoming_estimate,
                .on_ledger = if (target) |e| e.load_on_ledger else false,
                .already_reserved = true,
            },
        );
        return .{ .cap = bounds.cap, .held = bounds.held };
    }

    /// Resident + in-flight bytes counted by `planEvictionsLocked` beside `exclude_id` (excluding `exclude_id`'s own
    /// reservation), for refusal text that names the exact same figure `planEvictionsLocked` checked. Caller holds `mutex`.
    pub fn heldMemBesideLocked(self: *const ModelRegistry, exclude_id: []const u8, incoming_estimate: u64) u64 {
        return self.memCapForRefusalLocked(exclude_id, incoming_estimate).held;
    }

    /// Total bytes ready ledger donors (excluding `exclude_id`) can cede above their seal floors once parked state is
    /// flushed (`cedableAfterParked`). Caller must NOT hold `mutex`.
    pub fn cedableLedgerBytes(self: *ModelRegistry, exclude_id: []const u8) u64 {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        var total: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready or std.mem.eql(u8, entry.id, exclude_id)) continue;
            const cfg = entry.config orelse continue;
            const l = cfg.static_ledger orelse continue;
            total +|= l.cedableAfterParked();
        }
        return total;
    }

    /// Collects ready ledger donors (excluding `exclude_id`) with `cedableAfterParked() > 0`, ranked via
    /// `residency_policy.rankDonors` over a single atomic per-donor snapshot (largest `cedable_after_parked`,
    /// then largest `cedable_now`, then LRU). Inference thread only (so returned `*LoadedModel` pointers remain
    /// `.ready` across the load).
    pub fn collectLedgerDonors(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel) []*LoadedModel {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        if (out.len == 0) return out[0..0];
        var snap: ActiveSnapshot = .{};
        snap.captureLocked(self, exclude_id) catch return out[0..0];
        defer snap.deinit();
        var idx_stack: [64]usize = undefined;
        const cap = @min(out.len, idx_stack.len);
        const count = residency_policy.rankDonors(snap.entries, snap.target_index, &.{}, idx_stack[0..cap]);
        for (idx_stack[0..count], 0..) |idx, i| out[i] = snap.ptrs[idx];
        return out[0..count];
    }

    /// Map a stored load-failure name back to the typed error `ensureLoaded`
    /// surfaces. A memory-preflight refusal keeps its identity so the HTTP
    /// layer answers with a named 503 instead of the generic "Model load
    /// failed" 500 (#144); everything else is `LoadFailed` with the name
    /// kept in the entry's `error_name`.
    /// `OutOfMemory` counts too: an allocator failure during a load is the same
    /// actionable thing to the user as the preflight's own refusal, and it
    /// reached the client as a generic "Model load failed" 500 before
    /// (2026-08-08). Merge note: this arm came from the branch's
    /// `scheduler.loadErrorFor`, which this function replaced — the name-based
    /// half survived the refactor, the second name did not.
    pub fn loadErrorFromName(name: ?[]const u8) (PreservedLoadError || error{LoadFailed}) {
        if (name) |n| {
            inline for (comptime @typeInfo(PreservedLoadError).error_set.error_names.?) |ename| {
                if (std.mem.eql(u8, n, ename)) return @field(PreservedLoadError, ename);
            }
            inline for (preserved_load_error_aliases) |alias| {
                if (std.mem.eql(u8, n, alias.name)) return alias.err;
            }
        }
        return error.LoadFailed;
    }

    /// Mark an entry as `.error_state` and store `error_name` (duped).
    /// Future `ensureLoaded` calls fail with `error.LoadFailed` until the
    /// entry is reset to `.unloaded` (Phase D may add a retry path).
    pub fn markErrorLocked(self: *ModelRegistry, entry: *LoadedModel, error_name: []const u8) void {
        _ = self.residency_gen.fetchAdd(1, .monotonic);
        self.releaseReservationLocked(entry);
        self.setEntryOffLedgerResidentLocked(entry, 0);
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = self.allocator.dupe(u8, error_name) catch null;
        entry.state = .error_state;
        self.state_cond.broadcast(self.localIo());
    }

    /// A settings change that reaches loading invalidates the stored failure: the entry goes back to unloaded, so the next
    /// request loads again with the new settings. A loading model's coming failure is not stored either. The settings
    /// are keyed by folder, and a folder has one entry.
    pub fn forgetLoadFailure(self: *ModelRegistry, entry: *LoadedModel) void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        self.forgetLoadFailureLocked(entry);
    }

    /// `forgetLoadFailure` for every model, after a server-wide setting changed.
    pub fn forgetLoadFailures(self: *ModelRegistry) void {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        var it = self.entries.valueIterator();
        while (it.next()) |entry| self.forgetLoadFailureLocked(entry.*);
    }

    fn forgetLoadFailureLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        entry.settings_gen +%= 1;
        if (entry.state == .error_state) self.markUnloadedLocked(entry);
    }

    /// A load of `entry` by the calling request, taking the settings generation before it reads model-settings.json.
    pub fn beginAttempt(self: *ModelRegistry, entry: *LoadedModel) LoadAttempt {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());
        return .{ .registry = self, .entry = entry, .settings_gen = entry.settings_gen, .claim_gen = entry.claim_gen };
    }

    /// Snapshot of every entry for `/v1/models`. Sort: default first
    /// (so single-model clients reading `data[0]` keep working), then by
    /// `last_used_ns` descending so the active model floats to the top of
    /// the rest. Slice memory is owned by `result_alloc`; the embedded
    /// string slices are borrowed from the registry (snapshot is taken
    /// under the lock, so caller must finish reading before any
    /// registry-mutating operation).
    pub fn snapshot(self: *ModelRegistry, result_alloc: std.mem.Allocator) ![]ModelStatus {
        self.mutex.lockUncancelable(self.localIo());
        defer self.mutex.unlock(self.localIo());

        const out = try result_alloc.alloc(ModelStatus, self.entries.count());
        var idx: usize = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            out[idx] = .{
                .id = entry.id,
                .loaded = entry.state == .ready,
                .bytes_resident = entry.bytes_resident,
                .bytes_on_disk = entry.bytes_on_disk,
                .bytes_linked = entry.bytes_linked,
                .bytes_total = entry.bytes_total,
                .last_used_ns = entry.last_used_ns,
                .state = ModelStatus.stateName(entry.state),
                .error_name = entry.error_name,
            };
            idx += 1;
        }

        // Bring default to front; sort the rest by last_used_ns desc.
        const default_id = self.default_id;
        std.sort.pdq(ModelStatus, out, default_id, lessThanByDefaultThenRecent);
        return out;
    }

    fn lessThanByDefaultThenRecent(default_id: []const u8, a: ModelStatus, b: ModelStatus) bool {
        const a_def = std.mem.eql(u8, a.id, default_id);
        const b_def = std.mem.eql(u8, b.id, default_id);
        if (a_def != b_def) return a_def;
        return a.last_used_ns > b.last_used_ns;
    }
};

comptime {
    @setEvalBranchQuota(50_000);
    err_name.assertKnown(PreservedLoadError);
    const transient_names = @typeInfo(TransientLoadRefusal).error_set.error_names.?;
    const permanent_names = @typeInfo(PermanentPackError).error_set.error_names.?;
    for (transient_names) |tname| {
        for (permanent_names) |pname| {
            if (std.mem.eql(u8, tname, pname)) {
                @compileError("PreservedLoadError '" ++ tname ++ "' must not appear in both TransientLoadRefusal and PermanentPackError");
            }
        }
        if (!LoadAttempt.isRefusalName(tname)) {
            @compileError("TransientLoadRefusal '" ++ tname ++ "' must satisfy LoadAttempt.isRefusalName");
        }
    }
    for (permanent_names) |pname| {
        if (LoadAttempt.isRefusalName(pname)) {
            @compileError("PermanentPackError '" ++ pname ++ "' must not satisfy LoadAttempt.isRefusalName");
        }
    }
    for (@typeInfo(PreservedLoadError).error_set.error_names.?) |ename| {
        const want = @field(PreservedLoadError, ename);
        if (ModelRegistry.loadErrorFromName(ename) != want) {
            @compileError("PreservedLoadError '" ++ ename ++ "' did not round-trip through loadErrorFromName");
        }
        const narrowed = asPreservedLoadError(want) orelse {
            @compileError("PreservedLoadError '" ++ ename ++ "' failed asPreservedLoadError narrowing");
        };
        if (narrowed != want) {
            @compileError("PreservedLoadError '" ++ ename ++ "' narrowed to wrong error");
        }
    }
    for (preserved_load_error_aliases) |alias| {
        if (ModelRegistry.loadErrorFromName(alias.name) != alias.err) {
            @compileError("preserved_load_error_aliases entry '" ++ alias.name ++ "' did not resolve");
        }
        if (LoadAttempt.isRefusalName(alias.name) != isTransientLoadRefusal(alias.err)) {
            @compileError("preserved_load_error_aliases entry '" ++ alias.name ++ "' refusal classification drifted");
        }
    }
    for (refusals) |name| {
        if (ModelRegistry.loadErrorFromName(name) == error.LoadFailed) {
            @compileError("refusals entry '" ++ name ++ "' is not preserved by loadErrorFromName");
        }
        if (!LoadAttempt.isRefusalName(name)) {
            @compileError("refusals entry '" ++ name ++ "' failed LoadAttempt.isRefusalName");
        }
    }
    for ([_][]const u8{
        "InsufficientMemory",
        "OutOfMemory",
        "ConflictingBudgetSettings",
        "WeightBudgetExceedsMemoryBudget",
        "SsdBudgetExceedsWiredLimit",
        "SsdBudgetBelowResident",
        "SsdBudgetBelowVision",
        "ExpertCacheDoesNotFit",
        "ContextSizeAboveWindow",
        "ContextSizeAboveKvTokens",
        "GlmKvQuantUnsupported",
        "ContextDoesNotFit",
        "ModelBillPastBudget",
        "PrefillChunkDoesNotFit",
        "PrefillChunkSettingRefused",
        "WarmChunkDoesNotFit",
        "KvOffloadDiskInsufficient",
        "KvOffloadDirInvalid",
        "KvOffloadSlabTooSmall",
    }) |legacy_refusal| {
        if (!LoadAttempt.isRefusalName(legacy_refusal)) {
            @compileError("legacy refusal '" ++ legacy_refusal ++ "' must remain a refusal");
        }
    }
    if (ModelRegistry.loadErrorFromName("FileNotFound") != error.LoadFailed) {
        @compileError("unknown load error must map to error.LoadFailed");
    }
    if (ModelRegistry.loadErrorFromName(null) != error.LoadFailed) {
        @compileError("null load error name must map to error.LoadFailed");
    }
}
