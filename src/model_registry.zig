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
const test_note = @import("test_note.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const expert_quant = @import("expert_quant.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const chat_mod = @import("chat.zig");
const vision_mod = @import("vision.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const tokenize_cache_mod = @import("text/tokenize_cache.zig");
const token_mask_mod = @import("text/token_mask.zig");
const rp_mod = @import("reasoning_protocol.zig");
const model_discovery = @import("model_discovery.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const model_settings = @import("model_settings.zig");
const io_util = @import("io_util.zig");
const generate_mod = @import("generate.zig");
const log = @import("log.zig");
const pack_update = @import("pack_update.zig");
const residency_policy = @import("residency_policy.zig");

/// Bumped every time a model becomes `.ready`; readers compare against the value they last acted on.
pub var load_generation = std.atomic.Value(u64).init(0);

const arch_handle = @import("arch/handle.zig");
const Weights = model_weights.Weights;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const dflash_mod = @import("dflash.zig");
const DflashModel = dflash_mod.DflashModel;
const mtp_mod = @import("mtp.zig");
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
        for (tb.bytes, 0..) |maybe, id| {
            const bytes = maybe orelse continue;
            if (tb.eos_id != null and id == tb.eos_id.?) continue;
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
    /// DFlash block-drafter sidecar (`drafter_path`/`drafter_block_size` describe it).
    dflash: ?*DflashModel = null,
    /// Echoed in `/v1/models` so the Swift app can show the drafter checkpoint
    /// path; empty when no drafter is loaded. Allocator-owned dupe.
    drafter_path: []const u8,
    drafter_block_size: u32,
    /// The model's MTP head, when it has one: a Qwen sidecar / in-checkpoint
    /// head auto-loaded from the model dir, or an arch whose head is part of
    /// its own trunk. Null when neither is present.
    mtp: ?generate_mod.MtpHeadRef = null,
    /// Default draft depth for MTP rounds (CLI `--mtp-max-depth`).
    mtp_depth: u32 = mtp_mod.DEFAULT_DEPTH,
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
            // Only MiMo's heads are a separately allocated object; an
            // in-trunk head would be owned by the Trunk and freed with
            // it — destroying it here would double-free the whole model.
            h.destroyHead(self.allocator);
            self.mtp = null;
        }
        if (self.dflash) |d| {
            d.deinit();
            self.allocator.destroy(d);
            self.dflash = null;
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
            @import("static_bill.zig").close(c);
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
            // Only MiMo's heads are a separately allocated object; an
            // in-trunk head would be owned by the Trunk and freed with
            // it — destroying it here would double-free the whole model.
            h.destroyHead(self.allocator);
            self.mtp = null;
        }
        if (self.dflash) |d| {
            d.deinit();
            self.allocator.destroy(d);
            self.dflash = null;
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
            if (t.segment_cache) |c| c.clear();
            if (t.prompt_tok_cache) |c| c.clear();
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
            @import("static_bill.zig").close(c);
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
fn ledgerUnseenOf(entry: *const LoadedModel) u64 {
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

/// Load failures a setting or the memory limit decides: the entry goes back to `.unloaded`, so the next load re-reads
/// model-settings.json. Every other failure is the pack's and is stored.
pub const refusals = [_][]const u8{ "InsufficientMemory", "OutOfMemory", "ConflictingBudgetSettings", "SsdBudgetExceedsWiredLimit", "SsdBudgetBelowResident", "SsdBudgetBelowVision", "ExpertCacheDoesNotFit", "ContextSizeAboveWindow", "ContextSizeAboveKvTokens", "GlmKvQuantUnsupported", "ContextDoesNotFit", "ModelBillPastBudget", "PrefillChunkDoesNotFit", "PrefillChunkSettingRefused", "WarmChunkDoesNotFit" };

/// The name of the stored failure a request was refused with, copied while the registry held it: by the time the answer
/// is written an explicit retry may have claimed the entry.
pub const FailureName = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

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
                .failed => |err| @errorName(err),
                .pending, .ok, .shutdown => null,
            };
        }
    };

    /// A refusal a setting or the memory limit decides (`refusals`): not stored, so the next load re-reads the settings.
    pub fn isRefusal(err: anyerror) bool {
        for (refusals) |n| if (std.mem.eql(u8, n, @errorName(err))) return true;
        return false;
    }

    /// Claims the entry, the caller holding `mutex`. An explicit retry's stored failure is kept until `posted`.
    /// `error.EntryRetired` when a rescan retired the entry since the caller resolved it: the registry lists another
    /// (or none) under its id, and a load of this one would be resident beyond every walk of the list.
    pub fn claimLocked(self: *LoadAttempt) error{EntryRetired}!void {
        if (!self.registry.listsLocked(self.entry)) return error.EntryRetired;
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
                // Unclaimed, the entry must also be at rest: a claim held now is another load's.
                const at_rest = self.claimed or entry.state == .unloaded or entry.state == .error_state;
                const store = !isRefusal(err) and entry.settings_gen == self.settings_gen and entry.claim_gen == self.claim_gen and
                    at_rest and !reg.shutting_down.load(.acquire);
                if (store) reg.markErrorLocked(entry, @errorName(err)) else if (self.claimed) reg.markUnloadedLocked(entry);
            },
        }
        if (self.kept_name) |n| reg.allocator.free(n);
        self.kept_name = null;
        if (self.claimed and !self.kept) reg.releaseRefLocked(entry);
    }
};

/// The roots a rescan walks: the boot roots plus the settings file's models directory, unless a launch flag pins them.
fn rootsWithFileDir(buf: *[9][]const u8, boot_roots: []const []const u8, pinned: bool, file_dir: ?[]const u8) []const []const u8 {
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
const DefaultSource = enum { none, explicit, explicit_unloaded, promoted };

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
    load_gate: ?*const fn (io: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 = null,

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

    /// Running sum of `bytes_resident` across `.ready` entries. Updated
    /// under `mutex` on every state transition.
    current_resident_bytes: u64,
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
                const stub = try self.registerStubAt(m.id, m.path, m.folder, m.bytes_on_disk, m.model_type, m.streaming_index_complete);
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
        const folder = FolderId.of(self.io, path) catch return error.InvalidModelPath;
        return self.registerStubAt(id, path, folder, bytes_on_disk, arch_hint, streaming_index_complete);
    }

    /// `registerStubWithMeta` for a caller that has the folder's identity. A folder has one entry: a second id or
    /// spelling of it is `error.FolderRegistered`, never a second model over the same weights. The identity is only
    /// compared here; an entry keeps none, and `peekByPathLocked` derives each entry's from its path.
    fn registerStubAt(self: *ModelRegistry, id: []const u8, path: []const u8, folder: FolderId, bytes_on_disk: ?u64, arch_hint: []const u8, streaming_index_complete: bool) !*LoadedModel {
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

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // Re-check under the lock — another conn thread may have raced us.
        if (self.peekByPathLocked(&folder)) |existing| return existing.id;
        const id = try self.newFolderIdLocked(trimmed);
        defer self.allocator.free(id);
        const stub = try self.registerStubAt(id, trimmed, folder, probe.bytes_on_disk, probe.model_type, streaming_index_complete);
        stub.bytes_linked = probe.bytes_linked;
        stub.bytes_total = probe.bytes_total;
        stub.facts_read = read;
        return stub.id;
    }

    /// The entry of the `--model` folder, registered when discovery did not list it.
    pub fn registerLaunchFolder(self: *ModelRegistry, model_dir: []const u8) !*LoadedModel {
        const folder = FolderId.of(self.io, model_dir) catch return error.InvalidModelPath;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.peekByPathLocked(&folder)) |existing| return existing;
        const id = try self.newFolderIdLocked(model_dir);
        defer self.allocator.free(id);
        return self.registerStubAt(id, model_dir, folder, null, "", false);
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const entry = self.entries.get(id) orelse return error.UnknownModelId;
        self.default_id = entry.id;
        self.default_source = .explicit;
    }

    /// The entry whose folder is the one `path` names (any spelling of it), or null: no entry is ever another
    /// folder's, whatever its name. Same read-only contract as `peek`; a request path and a discovery entry's
    /// `org/name` id meet only here.
    pub fn peekByPath(self: *ModelRegistry, path: []const u8) ?*LoadedModel {
        const folder = FolderId.of(self.io, path) catch return null;
        return self.peekByFolder(&folder);
    }

    pub fn peekByFolder(self: *ModelRegistry, folder: *const FolderId) ?*LoadedModel {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.peekByPathLocked(folder);
    }

    /// The entry whose path opens `folder` now. Each entry's folder is derived from its path at the call, so a folder
    /// renamed or relinked after the entry was registered is still found. Caller holds `mutex`.
    pub fn peekByPathLocked(self: *ModelRegistry, folder: *const FolderId) ?*LoadedModel {
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const now = entry_ptr.*.folderNow(self.io) catch continue;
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
        _ = self.registerByPath(self.io, path) catch return added;
        return added + 1;
    }

    /// After a download into `path`: the entry at that folder takes the folder's facts as they are now, or leaves the
    /// list when the folder is no model discovery lists.
    fn refreshFolderFacts(self: *ModelRegistry, path: []const u8) void {
        const e = self.peekByPath(path) orelse return;
        self.mutex.lockUncancelable(self.io);
        const read = self.beginReadLocked();
        const at = e.path;
        const copy = self.allocator.dupe(u8, at) catch {
            self.mutex.unlock(self.io);
            return;
        };
        self.mutex.unlock(self.io);
        defer self.allocator.free(copy);
        const verdict = self.probeVerdict(copy);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        switch (verdict) {
            .facts => |probed| self.applyProbedLocked(e, at, read, probed) catch |err|
                log.warn("[registry] {s}: facts not refreshed: {s}\n", .{ e.id, @errorName(err) }),
            .not_listable => if (self.mayRetireLocked(e, at, read)) self.retireLocked(e) catch |err|
                log.warn("[registry] {s}: not dropped from the model list: {s}\n", .{ e.id, @errorName(err) }),
            .unknown => {},
        }
    }

    /// What a probe of one folder read: the arguments of `refreshFactsLocked`.
    const Probed = struct { model_type: []const u8, bytes_on_disk: ?u64, bytes_linked: u64, bytes_total: ?u64, streaming_index_complete: bool };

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
    const Candidate = struct {
        entry: *LoadedModel,
        at: []const u8,
        copy: []u8,
        from_hf_cache: bool = false,
        superseded: bool = false,
        verdict: Verdict = .unknown,
    };

    /// Reads the folder at `path`, which the caller owns (never the mutex held: a streaming pack's index opens stores).
    fn probeVerdict(self: *ModelRegistry, path: []const u8) Verdict {
        const probe = model_discovery.probeModelDir(self.io, self.allocator, path) catch |err| switch (err) {
            error.ModelDirNotFound, error.UnsupportedArch, error.UnsupportedQuantMode => return if (self.pullWritesAt(path)) .unknown else .not_listable,
            else => return .unknown,
        };
        const streaming = expert_quant.isExpertStreamingArch(probe.model_type) and
            model_discovery.streamingIndexComplete(self.io, self.allocator, path) != null;
        return .{ .facts = .{ .model_type = probe.model_type, .bytes_on_disk = probe.bytes_on_disk, .bytes_linked = probe.bytes_linked, .bytes_total = probe.bytes_total, .streaming_index_complete = streaming } };
    }

    /// Whether a pull writes the folder `path` opens (the load gate): its config.json may be half written.
    fn pullWritesAt(self: *ModelRegistry, path: []const u8) bool {
        const gate = self.load_gate orelse return false;
        const folder = FolderId.of(self.io, path) catch return false;
        var buf: [512]u8 = undefined;
        return gate(self.io, &buf, &folder) != null;
    }

    /// Whether a `not_listable` verdict read from the path string `at`, as of read `read`, still stands for `e`: it is
    /// listed under that path, nothing holds it and no newer read gave it facts. Caller holds `mutex`.
    fn mayRetireLocked(self: *ModelRegistry, e: *LoadedModel, at: []const u8, read: u64) bool {
        return self.listsLocked(e) and e.path.ptr == at.ptr and e.path.len == at.len and unheldLocked(e) and read >= e.facts_read;
    }

    /// `probed`, read from a copy of the path `read_from` (the entry's own string when the probe began), is the entry's
    /// facts only if that is still the entry's path string; `refreshFactsLocked` then drops it for an entry a load
    /// holds. Caller holds `mutex`.
    fn applyProbedLocked(self: *ModelRegistry, e: *LoadedModel, read_from: []const u8, read: u64, probed: Probed) !void {
        if (e.path.ptr != read_from.ptr or e.path.len != read_from.len) return;
        try self.refreshFactsLocked(e, read, probed.model_type, probed.bytes_on_disk, probed.bytes_linked, probed.bytes_total, probed.streaming_index_complete);
    }

    /// An entry no load holds takes the folder's facts as discovery read them now: a pack listed while its pull was
    /// partial would otherwise bill its partial bytes for good, and a folder replaced by another arch's pack would keep
    /// the old arch. A failed load becomes retryable. Caller holds `mutex`.
    fn refreshFactsLocked(self: *ModelRegistry, e: *LoadedModel, read: u64, arch_hint: []const u8, bytes_on_disk: ?u64, bytes_linked: u64, bytes_total: ?u64, streaming_index_complete: bool) !void {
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
    }

    /// `rescan` reading the settings file at `settings_path`.
    /// What a rescan changed: entries registered for new folders, and entries dropped (their folder is gone, or another
    /// entry has it).
    pub const Rescanned = struct { added: u32 = 0, removed: u32 = 0 };

    pub fn rescanWithSettings(self: *ModelRegistry, settings_path: []const u8) !Rescanned {
        return self.rescanWithSettingsAndHf(settings_path, null);
    }

    fn rescanWithSettingsAndHf(self: *ModelRegistry, settings_path: []const u8, hf_root_override: ?[]const u8) !Rescanned {
        const boot_roots = if (self.discovery) |d| d.roots else &.{};
        // The settings file's models directory joins the boot roots, so a changed one is found without a restart.
        var file = model_settings.load(self.allocator, self.io, settings_path);
        defer file.deinit();
        const srv = model_settings.server(&file);
        var with_file: [9][]const u8 = undefined;
        const roots = rootsWithFileDir(&with_file, boot_roots, model_settings.launch_locks.models_dir.set, srv.models_dir);
        const hf_on = model_settings.hfCache(model_settings.launch_locks.hf_cache.set, srv.hf_cache).value;
        const hf_root_owned: ?[]u8 = if (hf_on and hf_root_override == null)
            model_discovery.hfHubCacheRoot(self.allocator) catch null
        else
            null;
        defer if (hf_root_owned) |p| self.allocator.free(p);
        const hf_root: ?[]const u8 = if (hf_on) (hf_root_override orelse hf_root_owned) else null;
        const read = blk: {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            break :blk self.beginReadLocked();
        };
        var found: ?model_discovery.DiscoveryResult = if (roots.len == 0 and hf_root == null) null else try model_discovery.discoverModelsWithHf(self.io, self.allocator, roots, hf_root);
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
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            try self.collectUnlistedLocked(walked, &candidates);
        }
        for (candidates.items) |*c| {
            // Unheld stubs that came from the opt-in HF cache leave the list when `hf_cache` is turned off or when
            // the walk already found a superseding copy of the same id (a `models_dir` pack or a newer HF snapshot).
            c.verdict = if (c.from_hf_cache and (!hf_on or c.superseded)) .not_listable else self.probeVerdict(c.copy);
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return (try self.applyWalkLocked(read, walked, candidates.items)) orelse .{};
    }

    /// Walk `read`'s reconcile, unless a newer walk already reconciled: then null, and nothing changes (the newer walk
    /// read the disk after this one did). `candidates` are the entries no found folder is, with what a read of their
    /// own folders said. Caller holds `mutex`.
    fn applyWalkLocked(self: *ModelRegistry, read: u64, found: []const model_discovery.DiscoveredModel, candidates: []const Candidate) !?Rescanned {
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
            if (e.folderNow(self.io)) |now| {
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
            try out.append(self.allocator, .{ .entry = e, .at = e.path, .copy = copy, .from_hf_cache = e.from_hf_cache, .superseded = superseded });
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
            const stub = try self.registerStubAt(m.id, m.path, m.folder, m.bytes_on_disk, m.model_type, m.streaming_index_complete);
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

    /// An entry no load holds: unloaded or failed, no reference. Only such an entry is ever dropped.
    fn unheldLocked(e: *const LoadedModel) bool {
        return (e.state == .unloaded or e.state == .error_state) and e.refcount.load(.seq_cst) == 0;
    }

    /// Takes out of `entries` every unheld entry whose read says its folder is no model discovery lists (gone, without
    /// a config.json or with one discovery skips, no pull writing it), whatever root, or none, listed it, and every
    /// unheld entry whose path now opens the folder of another entry (a link moved onto it): one folder has one entry.
    /// An entry whose path opens another folder, nothing else's, stays and follows it (`FolderId` is derived from the
    /// path each time). A load in flight, a loaded model and a held one stay. Caller holds `mutex`.
    fn retireVanishedLocked(self: *ModelRegistry, read: u64, candidates: []const Candidate) !u32 {
        var gone: std.ArrayList(*LoadedModel) = .empty;
        defer gone.deinit(self.allocator);
        for (candidates) |c| if (c.verdict == .not_listable and self.mayRetireLocked(c.entry, c.at, read)) try gone.append(self.allocator, c.entry);
        const dropped = gone.items.len;
        const Seen = struct { e: *LoadedModel, folder: FolderId };
        var seen: std.ArrayList(Seen) = .empty;
        defer seen.deinit(self.allocator);
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (std.mem.indexOfScalar(*LoadedModel, gone.items[0..dropped], e) != null) continue;
            try seen.append(self.allocator, .{ .e = e, .folder = e.folderNow(self.io) catch continue });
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
        try self.retired.append(self.allocator, e);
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
        log.info("[registry] {s}: its folder is gone, is no model discovery lists, or another entry holds it; dropped from the model list\n", .{e.id});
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.peekLocked(id);
    }

    /// `peek` for a caller that already holds `mutex` and must read the
    /// entry's `state` and its retained CPU state without the two drifting
    /// apart. Caller holds `mutex`.
    /// The number of a disk read about to begin. Caller holds `mutex`.
    fn beginReadLocked(self: *ModelRegistry) u64 {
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
    pub fn loadBlocked(self: *ModelRegistry, buf: []u8, entry: *const LoadedModel) ?[]const u8 {
        const gate = self.load_gate orelse return null;
        const folder = entry.folderNow(self.io) catch return std.fmt.bufPrint(buf, "The folder of {s} is not a usable path", .{entry.id}) catch "The folder of this model is not a usable path";
        return gate(self.io, buf, &folder);
    }

    pub fn resolveEntry(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const id = if (id_or_empty.len == 0 or std.mem.eql(u8, id_or_empty, "sushi"))
            self.default_id
        else
            id_or_empty;

        if (id.len == 0) return error.NoDefaultModel;

        const entry = self.entries.get(id) orelse return error.UnknownModelId;

        while (true) {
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
        if (entry.state != .unloaded) return false;
        entry.state = .loading;
        entry.claim_gen +%= 1;
        _ = entry.refcount.fetchAdd(1, .acq_rel);
        entry.memory_context_refusal = null;
        self.state_cond.broadcast(self.io);
        return true;
    }

    /// The launch model's load, claimed before the listener accepts, the way a cold load claims its own: it lists
    /// `loading`, a request for it waits in `ensureLoaded` instead of starting a second load, and its estimate counts in
    /// another model's eviction gate. The caller holds the claim's reference until its boot is done. A folder the load
    /// gate refuses is never claimed (`error.PackDownloading`), as with any other load.
    pub fn claimStartupLoad(self: *ModelRegistry, entry: *LoadedModel, estimated: u64) error{PackDownloading}!bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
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
        self.releaseReservationLocked(entry);
        entry.state = .unloaded;
        entry.bytes_resident = 0;
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = null;
        self.state_cond.broadcast(self.io);
    }

    /// A claim that never reached the inference thread gives its entry back to the failure it kept, `name` (owned)
    /// included. Caller holds `mutex`.
    fn restoreFailureLocked(self: *ModelRegistry, entry: *LoadedModel, name: []const u8) void {
        self.releaseReservationLocked(entry);
        entry.error_name = name;
        entry.state = .error_state;
        self.state_cond.broadcast(self.io);
    }

    /// Phase D: begin evicting `entry`. Caller holds `mutex`. Subsequent
    /// ensureLoaded callers wait on `.evicting`. Returns immediately;
    /// caller MUST call `waitForRefcountZeroLocked` to drain readers
    /// before freeing GPU memory.
    pub fn markEvictingLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        std.debug.assert(entry.state == .ready);
        entry.state = .evicting;
        self.state_cond.broadcast(self.io);
    }

    /// Waits for the next state change, the caller holding `mutex`; `error.Shutdown` once a shutdown was asked, whose
    /// entries may never change again.
    pub fn waitStateChangeLocked(self: *ModelRegistry) error{Shutdown}!void {
        if (self.shutting_down.load(.acquire)) return error.Shutdown;
        _ = self.state_waiters.fetchAdd(1, .acq_rel);
        defer _ = self.state_waiters.fetchSub(1, .acq_rel);
        self.state_cond.waitUncancelable(self.io, &self.mutex);
    }

    /// From here every wait on an entry's state or on its readers ends with `error.Shutdown`; wakes those waiting now.
    pub fn beginShutdown(self: *ModelRegistry) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.shutting_down.store(true, .release);
        self.state_cond.broadcast(self.io);
    }

    /// Phase D: block until `entry.refcount == 0`. Caller holds `mutex`.
    /// Wakes when any `release` lands on a zero refcount.
    pub fn waitForRefcountZeroLocked(self: *ModelRegistry, entry: *LoadedModel) error{Shutdown}!void {
        while (entry.refcount.load(.acquire) != 0) {
            if (self.shutting_down.load(.acquire)) return error.Shutdown;
            self.state_cond.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// `waitForRefcountZeroLocked` for at most `ms`; false when a reader still holds `entry` then.
    pub fn waitForRefcountZeroWithinLocked(self: *ModelRegistry, entry: *LoadedModel, ms: i64) error{Shutdown}!bool {
        _ = self.state_waiters.fetchAdd(1, .acq_rel);
        defer _ = self.state_waiters.fetchSub(1, .acq_rel);
        const deadline = io_util.nowMsMonotonic(self.io) + ms;
        while (entry.refcount.load(.acquire) != 0) {
            if (self.shutting_down.load(.acquire)) return error.Shutdown;
            const left = deadline - io_util.nowMsMonotonic(self.io);
            if (left <= 0) return false;
            self.state_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(left), .clock = .awake } }) catch {};
        }
        return true;
    }

    /// Phase D: finalize an eviction after `unloadResident()` has been
    /// called on the inference thread. Caller holds `mutex`. Updates the
    /// summed-bytes accounting and flips state to `.unloaded`.
    pub fn finalizeEvictionLocked(self: *ModelRegistry, entry: *LoadedModel) void {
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
        self.state_cond.broadcast(self.io);
    }

    /// Phase D: count of currently-loaded (`.ready` or `.evicting`) entries.
    /// Caller holds `mutex`. Used by the cap-check before starting a load.
    /// What the count cap holds: models resident or being evicted, and those another load than `exclude_id`'s has
    /// claimed, which turn resident when it ends. Caller holds `mutex`.
    pub fn countHeldLocked(self: *const ModelRegistry, exclude_id: []const u8) u32 {
        var n: u32 = self.countLoadedLocked();
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state == .loading and !std.mem.eql(u8, entry.id, exclude_id)) n += 1;
        }
        return n;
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

    /// Whether a loaded model runs on MLX. Caller holds `mutex`.
    pub fn anyOnMlxLocked(self: *const ModelRegistry) bool {
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready and entry.state != .evicting) continue;
            if (!arch_handle.onEngine(entry.handle, entry.config)) return true;
        }
        return false;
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.lru_clock += 1;
        lm.last_used_ns = self.lru_clock;
        lm.last_used_ms.store(io_util.nowMsMonotonic(self.io), .release);
        self.releaseRefLocked(lm);
    }

    /// Release a borrow taken for a STATUS read, leaving both recency stamps
    /// alone. A poll is not use: the app's tray polls `/props` every 3s, so
    /// stamping here pins every resident model against `--idle-evict-secs`
    /// forever and the sweep never fires. The refcount protocol is unchanged,
    /// so the pointer is still protected for as long as the caller holds it.
    pub fn releaseStatus(self: *ModelRegistry, lm: *LoadedModel) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.releaseRefLocked(lm);
    }

    /// Shared tail of `release` and `releaseStatus`. Caller holds `mutex`.
    fn releaseRefLocked(self: *ModelRegistry, lm: *LoadedModel) void {
        const prev = lm.refcount.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        // Broadcast so an evictor waiting for refcount == 0 wakes.
        if (prev == 1) self.state_cond.broadcast(self.io);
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
        _ = load_generation.fetchAdd(1, .monotonic);
        self.releaseReservationLocked(entry); // pending estimate → actual residency
        entry.bytes_resident = bytes_resident;
        entry.state = .ready;
        pack_update.watch(entry.path);
        entry.memory_context_refusal = null;
        entry.error_name = null;
        self.lru_clock += 1;
        entry.last_used_ns = self.lru_clock;
        // A model loaded and never used still has an idle window: without this
        // it would carry last_used_ms == 0 and be evicted on the sweep's first
        // tick, undoing an explicit /v1/load-model the moment it finished.
        entry.last_used_ms.store(io_util.nowMsMonotonic(self.io), .release);
        self.current_resident_bytes += bytes_resident;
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
        self.state_cond.broadcast(self.io);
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
        self.state_cond.broadcast(self.io);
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

    /// What every resident load on the ledger adds to a reading past its bytes: its seqlock-atomic post-cede floor
    /// (`postCedeUnseen`), matching preflight. Caller holds `mutex`.
    pub fn ledgerUnseenLocked(self: *const ModelRegistry, exclude_id: []const u8) u64 {
        var total: u64 = 0;
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state == .ready and !std.mem.eql(u8, entry.id, exclude_id)) total +|= ledgerUnseenOf(entry);
        }
        return total;
    }

    /// Total bytes ready ledger donors (excluding `exclude_id`) can cede above their seal floors once parked state is
    /// flushed (`cedableAfterParked`). Caller must NOT hold `mutex`.
    pub fn cedableLedgerBytes(self: *ModelRegistry, exclude_id: []const u8) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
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
    pub fn loadErrorFromName(name: ?[]const u8) error{ LoadFailed, InsufficientMemory, ConflictingBudgetSettings, ContextSizeAboveWindow, ContextSizeAboveKvTokens, LaunchFlagUnsupported, PrefillChunkSettingRefused, GlmKvQuantUnsupported, ArchitectureUnsupported, ModelFormatUnsupported, ExpertCacheDoesNotFit, ExpertStreamingRequired, SsdBudgetBelowResident, SsdBudgetBelowVision, SsdBudgetExceedsWiredLimit, ExpertStreamingMtpUnsupported, MtpHeadMissing, ExpertStreamingUnsupportedLayout, ExpertSlabImportCopied, ExpertLayoutUnsupported, Exl3TopKExceedsReduceBank, Exl3TrellisGeometry, Exl3WindowUnsupported, Exl3ShardStampMismatch, Exl3TileOrderUnsupported, Exl3TileOrderMixed, Exl3TileOrderMismatch, Exl3TileOrderNeedsGroups, Exl3RateGroupsStreamingUnsupported, Exl3GateUpRateMismatch, Exl3CodebookTableUnknown, Exl3CodebookTableDigestMismatch, Exl3CodebookTableWindowMismatch, Exl3CodebookTableCodebookMismatch, Exl3CodebookTableRateMissing, Exl3CodebookTableLegacyConfig, Exl3CodebookTableUndecodable, PackRevisionMixed } {
        if (name) |n| {
            if (std.mem.eql(u8, n, "InsufficientMemory")) return error.InsufficientMemory;
            if (std.mem.eql(u8, n, "ConflictingBudgetSettings")) return error.ConflictingBudgetSettings;
            if (std.mem.eql(u8, n, "ContextSizeAboveWindow")) return error.ContextSizeAboveWindow;
            if (std.mem.eql(u8, n, "ContextSizeAboveKvTokens")) return error.ContextSizeAboveKvTokens;
            if (std.mem.eql(u8, n, "LaunchFlagUnsupported")) return error.LaunchFlagUnsupported;
            if (std.mem.eql(u8, n, "PrefillChunkSettingRefused")) return error.PrefillChunkSettingRefused;
            if (std.mem.eql(u8, n, "GlmKvQuantUnsupported")) return error.GlmKvQuantUnsupported;
            if (std.mem.eql(u8, n, "ArchitectureUnsupported")) return error.ArchitectureUnsupported;
            if (std.mem.eql(u8, n, "ModelFormatUnsupported")) return error.ModelFormatUnsupported;
            if (std.mem.eql(u8, n, "OutOfMemory")) return error.InsufficientMemory;
            // What a load's budget refuses: a load on the ledger at its chunk or seal, any load at its warm's chunk.
            if (std.mem.eql(u8, n, "ContextDoesNotFit") or std.mem.eql(u8, n, "ModelBillPastBudget") or std.mem.eql(u8, n, "PrefillChunkDoesNotFit") or std.mem.eql(u8, n, "WarmChunkDoesNotFit")) return error.InsufficientMemory;
            if (std.mem.eql(u8, n, "ExpertCacheDoesNotFit")) return error.ExpertCacheDoesNotFit;
            if (std.mem.eql(u8, n, "ExpertStreamingRequired")) return error.ExpertStreamingRequired;
            if (std.mem.eql(u8, n, "SsdBudgetBelowResident")) return error.SsdBudgetBelowResident;
            if (std.mem.eql(u8, n, "SsdBudgetBelowVision")) return error.SsdBudgetBelowVision;
            if (std.mem.eql(u8, n, "SsdBudgetExceedsWiredLimit")) return error.SsdBudgetExceedsWiredLimit;
            if (std.mem.eql(u8, n, "ExpertStreamingMtpUnsupported")) return error.ExpertStreamingMtpUnsupported;
            if (std.mem.eql(u8, n, "MtpHeadMissing")) return error.MtpHeadMissing;
            if (std.mem.eql(u8, n, "ExpertStreamingUnsupportedLayout")) return error.ExpertStreamingUnsupportedLayout;
            if (std.mem.eql(u8, n, "ExpertSlabImportCopied")) return error.ExpertSlabImportCopied;
            if (std.mem.eql(u8, n, "ExpertLayoutUnsupported")) return error.ExpertLayoutUnsupported;
            if (std.mem.eql(u8, n, "Exl3TopKExceedsReduceBank")) return error.Exl3TopKExceedsReduceBank;
            if (std.mem.eql(u8, n, "Exl3TrellisGeometry")) return error.Exl3TrellisGeometry;
            if (std.mem.eql(u8, n, "Exl3RateGroupsStreamingUnsupported")) return error.Exl3RateGroupsStreamingUnsupported;
            if (std.mem.eql(u8, n, "Exl3GateUpRateMismatch")) return error.Exl3GateUpRateMismatch;
            if (std.mem.eql(u8, n, "Exl3WindowUnsupported")) return error.Exl3WindowUnsupported;
            if (std.mem.eql(u8, n, "Exl3ShardStampMismatch")) return error.Exl3ShardStampMismatch;
            if (std.mem.eql(u8, n, "Exl3TileOrderUnsupported")) return error.Exl3TileOrderUnsupported;
            if (std.mem.eql(u8, n, "Exl3TileOrderMixed")) return error.Exl3TileOrderMixed;
            if (std.mem.eql(u8, n, "Exl3TileOrderMismatch")) return error.Exl3TileOrderMismatch;
            if (std.mem.eql(u8, n, "Exl3TileOrderNeedsGroups")) return error.Exl3TileOrderNeedsGroups;
            if (std.mem.eql(u8, n, "Exl3CodebookTableUnknown")) return error.Exl3CodebookTableUnknown;
            if (std.mem.eql(u8, n, "Exl3CodebookTableDigestMismatch")) return error.Exl3CodebookTableDigestMismatch;
            if (std.mem.eql(u8, n, "Exl3CodebookTableWindowMismatch")) return error.Exl3CodebookTableWindowMismatch;
            if (std.mem.eql(u8, n, "Exl3CodebookTableCodebookMismatch")) return error.Exl3CodebookTableCodebookMismatch;
            if (std.mem.eql(u8, n, "Exl3CodebookTableRateMissing")) return error.Exl3CodebookTableRateMissing;
            if (std.mem.eql(u8, n, "Exl3CodebookTableLegacyConfig")) return error.Exl3CodebookTableLegacyConfig;
            if (std.mem.eql(u8, n, "Exl3CodebookTableUndecodable")) return error.Exl3CodebookTableUndecodable;
            if (std.mem.eql(u8, n, "PackRevisionMixed")) return error.PackRevisionMixed;
        }
        return error.LoadFailed;
    }

    test "a memory refusal keeps its own error out to the client" {
        // Live 2026-08-08: the image engine refused for memory, the name was
        // freed, and the pane showed a generic "Model load failed" with an
        // empty log — the one failure the user could have fixed, rendered
        // unactionable. Both spellings of "out of memory" have to survive.
        try std.testing.expectEqual(error.InsufficientMemory, loadErrorFromName("InsufficientMemory"));
        try std.testing.expectEqual(error.InsufficientMemory, loadErrorFromName("OutOfMemory"));
        try std.testing.expectEqual(error.ArchitectureUnsupported, loadErrorFromName("ArchitectureUnsupported"));
        try std.testing.expectEqual(error.ModelFormatUnsupported, loadErrorFromName("ModelFormatUnsupported"));
        try std.testing.expectEqual(error.ExpertCacheDoesNotFit, loadErrorFromName("ExpertCacheDoesNotFit"));
        try std.testing.expectEqual(error.ExpertStreamingRequired, loadErrorFromName("ExpertStreamingRequired"));
        try std.testing.expectEqual(error.SsdBudgetBelowResident, loadErrorFromName("SsdBudgetBelowResident"));
        try std.testing.expectEqual(error.SsdBudgetBelowVision, loadErrorFromName("SsdBudgetBelowVision"));
        try std.testing.expectEqual(error.SsdBudgetExceedsWiredLimit, loadErrorFromName("SsdBudgetExceedsWiredLimit"));
        try std.testing.expectEqual(error.ExpertStreamingMtpUnsupported, loadErrorFromName("ExpertStreamingMtpUnsupported"));
        try std.testing.expectEqual(error.MtpHeadMissing, loadErrorFromName("MtpHeadMissing"));
        try std.testing.expectEqual(error.ExpertStreamingUnsupportedLayout, loadErrorFromName("ExpertStreamingUnsupportedLayout"));
        try std.testing.expectEqual(error.ExpertSlabImportCopied, loadErrorFromName("ExpertSlabImportCopied"));
        try std.testing.expectEqual(error.ExpertLayoutUnsupported, loadErrorFromName("ExpertLayoutUnsupported"));
        try std.testing.expectEqual(error.Exl3TopKExceedsReduceBank, loadErrorFromName("Exl3TopKExceedsReduceBank"));
        try std.testing.expectEqual(error.Exl3TrellisGeometry, loadErrorFromName("Exl3TrellisGeometry"));
        try std.testing.expectEqual(error.Exl3WindowUnsupported, loadErrorFromName("Exl3WindowUnsupported"));
        try std.testing.expectEqual(error.Exl3ShardStampMismatch, loadErrorFromName("Exl3ShardStampMismatch"));
        try std.testing.expectEqual(error.Exl3TileOrderUnsupported, loadErrorFromName("Exl3TileOrderUnsupported"));
        try std.testing.expectEqual(error.Exl3TileOrderMixed, loadErrorFromName("Exl3TileOrderMixed"));
        try std.testing.expectEqual(error.PackRevisionMixed, loadErrorFromName("PackRevisionMixed"));
        try std.testing.expectEqual(error.Exl3TileOrderMismatch, loadErrorFromName("Exl3TileOrderMismatch"));
        try std.testing.expectEqual(error.Exl3TileOrderNeedsGroups, loadErrorFromName("Exl3TileOrderNeedsGroups"));
        try std.testing.expectEqual(error.Exl3CodebookTableUnknown, loadErrorFromName("Exl3CodebookTableUnknown"));
        try std.testing.expectEqual(error.Exl3CodebookTableDigestMismatch, loadErrorFromName("Exl3CodebookTableDigestMismatch"));
        try std.testing.expectEqual(error.Exl3CodebookTableWindowMismatch, loadErrorFromName("Exl3CodebookTableWindowMismatch"));
        try std.testing.expectEqual(error.Exl3CodebookTableCodebookMismatch, loadErrorFromName("Exl3CodebookTableCodebookMismatch"));
        try std.testing.expectEqual(error.Exl3CodebookTableRateMissing, loadErrorFromName("Exl3CodebookTableRateMissing"));
        try std.testing.expectEqual(error.Exl3CodebookTableLegacyConfig, loadErrorFromName("Exl3CodebookTableLegacyConfig"));
        try std.testing.expectEqual(error.Exl3CodebookTableUndecodable, loadErrorFromName("Exl3CodebookTableUndecodable"));
        // Everything else stays a load failure — guessing a diagnosis is worse
        // than reporting the honest generic one.
        try std.testing.expectEqual(error.LoadFailed, loadErrorFromName("FileNotFound"));
        try std.testing.expectEqual(error.LoadFailed, loadErrorFromName(null));
    }

    test "a qwen4_exp config refusal keeps its own name in the 503 text" {
        // Load-time bound checks refuse by NAME; never rewrite them into a memory diagnosis.
        for ([_][]const u8{
            "InvalidQwen4ConfigField",
            "InvalidQwen4NgramSize",
            "InvalidQwen4NgramHeads",
            "InvalidQwen4NgramVocab",
            "InvalidQwen4Indexer",
            "InvalidQwen4PleLayer",
            "Qwen4PleNotInstalled",
            "NgramTableHeader",
            "NgramTableBits",
            "NgramTableRegion",
            "NgramTableTruncated",
        }) |name| {
            try std.testing.expectEqual(error.LoadFailed, loadErrorFromName(name));
        }
    }

    /// Mark an entry as `.error_state` and store `error_name` (duped).
    /// Future `ensureLoaded` calls fail with `error.LoadFailed` until the
    /// entry is reset to `.unloaded` (Phase D may add a retry path).
    pub fn markErrorLocked(self: *ModelRegistry, entry: *LoadedModel, error_name: []const u8) void {
        self.releaseReservationLocked(entry);
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = self.allocator.dupe(u8, error_name) catch null;
        entry.state = .error_state;
        self.state_cond.broadcast(self.io);
    }

    /// A settings change that reaches loading invalidates the stored failure: the entry goes back to unloaded, so the next
    /// request loads again with the new settings. A loading model's coming failure is not stored either. The settings
    /// are keyed by folder, and a folder has one entry.
    pub fn forgetLoadFailure(self: *ModelRegistry, entry: *LoadedModel) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.forgetLoadFailureLocked(entry);
    }

    /// `forgetLoadFailure` for every model, after a server-wide setting changed.
    pub fn forgetLoadFailures(self: *ModelRegistry) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var it = self.entries.valueIterator();
        while (it.next()) |entry| self.forgetLoadFailureLocked(entry.*);
    }

    fn forgetLoadFailureLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        entry.settings_gen +%= 1;
        if (entry.state == .error_state) self.markUnloadedLocked(entry);
    }

    /// A load of `entry` by the calling request, taking the settings generation before it reads model-settings.json.
    pub fn beginAttempt(self: *ModelRegistry, entry: *LoadedModel) LoadAttempt {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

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

// ── Tests ─────────────────────────────────────────────────────────────────
//
// Phase A tests exercise the registry's bookkeeping (state transitions,
// refcount math, LRU pick, snapshot output) without invoking the real
// mlx-allocating load path. We synthesize `.ready` entries directly to
// keep tests fast and free of GPU dependencies; the real load path is
// covered by integration tests once Phase D lands.

const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

fn makeReadyStub(reg: *ModelRegistry, id: []const u8, bytes: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, bytes);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    reg.markReadyLocked(stub, bytes);
    return stub;
}

test "ModelRegistry: init/deinit empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "ModelRegistry: registerStub + setDefault" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try testing.expectEqualStrings("foo", reg.default_id);
    try expectError(error.DuplicateId, reg.registerStub("foo", "/path/to/foo", 1024));
    try expectError(error.UnknownModelId, reg.setDefault("bar"));
}

test "ModelRegistry: registerStubWithArch keeps the discovery arch hint" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const hinted = try reg.registerStubWithArch("q4", "/path/to/q4", 64, "qwen4_exp");
    try testing.expectEqualStrings("qwen4_exp", hinted.archHint());
    // Plain registerStub keeps an empty hint (no arch known).
    const plain = try reg.registerStub("foo", "/path/to/foo", 1024);
    try testing.expectEqualStrings("", plain.archHint());
}

test "ModelRegistry: streaming discovery verdict is cached on the stub" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithMeta("q4", "/models/q4", 360, "qwen4_exp", true);
    try testing.expect(stub.streaming_index_complete);
}

test "ModelRegistry: registerByPath reuses the entry at the same folder without a probe, and never another folder's by its name" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("q4-x", "/models/q4-x", 64, "qwen4_exp");
    // The folder does not exist, so an answer here came from the registry alone.
    const id = try reg.registerByPath(io, "/models/q4-x/");
    try testing.expectEqual(stub.id.ptr, id.ptr);
    // Another folder of the same name is probed as its own model, not taken for this one.
    try expectError(error.ModelDirNotFound, reg.registerByPath(io, "/nonexistent/parent/q4-x/"));
}

test "ModelRegistry: peekByPath dedupes org/name discovery ids against basename registration" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    // Discovery registered this model under its org/name id (two-level scan).
    const stub = try reg.registerStubWithArch("mlx-community/q4-x", "/models/mlx-community/q4-x", 64, "qwen4_exp");
    // The --model path registration must find the SAME entry via its path
    // (basename "q4-x" doesn't match the org/name id) — otherwise the
    // same weights end up registered twice and can double-load.
    const by_path = reg.peekByPath("/models/mlx-community/q4-x");
    try testing.expect(by_path != null);
    try testing.expectEqual(stub, by_path.?);
    // Trailing slash normalizes.
    try testing.expectEqual(stub, reg.peekByPath("/models/mlx-community/q4-x/").?);
    try testing.expect(reg.peekByPath("/models/elsewhere") == null);
    // registerByPath also resolves through the path before creating a stub
    // (basename fast path misses, path match hits, no filesystem probe).
    const id = try reg.registerByPath(io, "/models/mlx-community/q4-x/");
    try testing.expectEqualStrings("mlx-community/q4-x", id);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

test "ModelRegistry: registerByPath rejects a nonexistent directory" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    try expectError(error.ModelDirNotFound, reg.registerByPath(io, "/nonexistent/parent/some-model"));
    try expectError(error.InvalidModelPath, reg.registerByPath(io, "/"));
}

test "LoadedModel: a reload frees the CPU state the previous load left behind" {
    // Bar: a reload must not orphan the previous generation (testing.allocator fails on leak).
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);

    // First load installs CPU state. `ngram_table_path` is the one allocated
    // field on ModelConfig, so it is what proves the release frees the struct's
    // contents and not just the struct.
    try attachTestTokenizer(entry, &.{ .{ 0, "a" }, .{ 1, "b" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");

    // Unload retains it by contract.
    entry.unloadResident();
    try testing.expect(entry.tokenizer != null);
    try testing.expect(entry.config != null);

    // `token_bytes` is decoded from the tokenizer's vocabulary, so order matters.
    _ = try entry.grammarTokenBytes(testing.allocator, reg.io);
    entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(testing.allocator, 4);
    try testing.expect(entry.token_bytes != null);

    // Reload: `.loading` is the precondition the reader contract rests on, so
    // the test claims it the way `tryBeginLoadLocked` does.
    entry.state = .loading;
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
    try testing.expect(entry.config == null);
    try testing.expect(entry.token_bytes == null);
    try testing.expect(entry.tokenize_cache == null);
    try attachTestTokenizer(entry, &.{ .{ 0, "c" }, .{ 1, "d" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");
}

test "LoadedModel: releaseRetainedCpuState is safe on an entry that never loaded" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);
    // Bar: the first load calls this too, so a never-loaded entry is a no-op.
    entry.releaseRetainedCpuState();
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
}

test "ModelRegistry: pickIdleEvictable picks past the window, ignores inside it" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);

    // Bar: a model that just finished loading is not due. An UNSTAMPED entry
    // reads 0 and is instantly due against the real clock, so assert the stamp
    // itself before asking — reading the baseline off the stamp under test
    // would hold whether or not markReadyLocked ever wrote it.
    const now = a.last_used_ms.load(.acquire);
    try testing.expect(now > 0);
    try testing.expect(reg.pickIdleEvictable(io_util.nowMsMonotonic(reg.io), 900_000) == null);
    try testing.expect(reg.pickIdleEvictable(now + 899_999, 900_000) == null);

    // One millisecond past the window it is due.
    try testing.expect(reg.pickIdleEvictable(now + 900_000, 900_000).? == a);
}

test "ModelRegistry: idleEvictable refuses a borrowed or freshly-used entry" {
    // Bar: the sweep's commit re-check asks this after dropping the mutex, so
    // a request that landed in that gap must cancel the eviction.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const used = a.last_used_ms.load(.acquire);

    try testing.expect(ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    // Borrowed right now: age must never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 10_000_000, 900_000));
    _ = a.refcount.fetchSub(1, .acq_rel);
    // Inside the window.
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 899_999, 900_000));
    // Not resident: nothing to free.
    a.state = .unloaded;
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    a.state = .ready;
}

test "ModelRegistry: pickIdleEvictable never picks an entry with a live request" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const base = a.last_used_ms.load(.acquire);

    // A borrowed entry is being served right now. Unloading underneath it
    // frees weights an in-flight request is mid-forward through, so age must
    // never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(reg.pickIdleEvictable(base + 10_000_000, 900_000) == null);
    }

    // Released → due again, but `release` RESTAMPS: a model that just finished
    // serving is the newest, not the oldest. Backdate first so the restamp is
    // observable — without it `after` would equal `stale` and every assertion
    // below would hold anyway.
    const stale = a.last_used_ms.load(.acquire) - 10_000_000;
    a.last_used_ms.store(stale, .release);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const after = a.last_used_ms.load(.acquire);
        try testing.expect(after > stale);
        try testing.expect(reg.pickIdleEvictable(stale + 900_000, 900_000) == null);
        try testing.expect(reg.pickIdleEvictable(after + 900_000, 900_000).? == a);
    }
}

test "ModelRegistry: releaseStatus leaves the idle clock alone" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    // Backdate past the window so the entry is due, then borrow it the way a
    // status poll does. Absolute, not read off the stamp under test: a
    // baseline taken from `last_used_ms` makes every assertion below vacuous.
    const stale: i64 = 1_000;
    const now: i64 = stale + 1_000_000;
    a.last_used_ms.store(stale, .release);
    _ = a.refcount.fetchAdd(1, .acq_rel);

    reg.releaseStatus(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        // The refcount still came back, so the entry is releasable...
        try testing.expectEqual(@as(u32, 0), a.refcount.load(.acquire));
        // ...and the poll did not count as use, so it is still due.
        try testing.expectEqual(stale, a.last_used_ms.load(.acquire));
        try testing.expect(reg.pickIdleEvictable(now, 900_000).? == a);
    }

    // The contrast that makes the above mean something: a real release DOES
    // restamp, and that is what pins the entry.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(a.last_used_ms.load(.acquire) > stale);
    }
}

test "ModelRegistry: pickIdleEvictable skips non-ready and takes the oldest first" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const old_entry = try makeReadyStub(reg, "old", 1024);
    const new_entry = try makeReadyStub(reg, "new", 1024);
    // Registered but never loaded: no weights to free, must never be a victim.
    _ = try reg.registerStub("stub", "/path/to/stub", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    old_entry.last_used_ms.store(1_000, .release);
    new_entry.last_used_ms.store(5_000, .release);

    // Both are past the window; the older one goes first.
    try testing.expect(reg.pickIdleEvictable(1_000_000, 900_000).? == old_entry);
    // Only the older one is past it.
    try testing.expect(reg.pickIdleEvictable(901_000, 900_000).? == old_entry);
    // Neither is past the window: scan reports the earliest remaining time.
    const scan = reg.idleEvictScanLocked(100_000, 900_000);
    try testing.expect(scan.victim == null);
    try testing.expectEqual(@as(?i64, 801_000), scan.min_remaining_ms);
}

test "ModelRegistry: ensureLoaded fails on unloaded stub" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try expectError(error.NotLoaded, reg.ensureLoaded("foo"));
    try expectError(error.UnknownModelId, reg.ensureLoaded("bar"));
}

test "ModelRegistry: ensureLoaded + release refcount math" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    const a = try reg.ensureLoaded("foo");
    try testing.expectEqual(lm, a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    const b = try reg.ensureLoaded("foo");
    try testing.expectEqual(@as(u32, 2), lm.refcount.load(.acquire));

    reg.release(a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    reg.release(b);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
}

test "unloadResident resets the prefill-chunk pin but never the context pin" {
    // The chunk is pinned from LIVE memory (server.pinPrefillChunk), so a
    // model loaded while a bigger one was resident pins narrow — and the pin
    // is idempotent, so without this reset it stays narrow for the rest of
    // the session even after the pressure is gone. Widening a RESIDENT
    // model's pin would let a prefill run wider than a bill the admission
    // guard already issued, so the re-resolve rides the reload instead:
    // eviction clears the pin and the next load re-pins from then-current
    // memory. `pinned_context` is the number clients budget against for the
    // whole session — that one stays frozen.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const cfg = try testing.allocator.create(ModelConfig);
    cfg.* = .{};
    cfg.pinned_prefill_chunk = 512;
    cfg.static_prefill_chunk = 512;
    cfg.pinned_context = 8192;
    lm.config = cfg;

    lm.unloadResident();
    try testing.expectEqual(@as(u32, 0), cfg.pinned_prefill_chunk);
    try testing.expectEqual(@as(u32, 0), cfg.static_prefill_chunk);
    try testing.expectEqual(@as(u32, 8192), cfg.pinned_context);
}

test "an entry being unloaded cannot be claimed for a load until its eviction is finalized" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    reg.markEvictingLocked(lm);

    // The inference thread frees the arrays without the registry mutex, then waits for the memory to unwire.
    // A request that claims the entry in that gap loses its claim to the finalize below.
    lm.unloadResident();
    try testing.expect(!reg.tryBeginLoadLocked(lm));

    reg.finalizeEvictionLocked(lm);
    try testing.expect(reg.tryBeginLoadLocked(lm));
}

test "ModelRegistry: default routing on empty / sushi" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    const a = try reg.ensureLoaded("");
    try testing.expectEqual(lm, a);
    reg.release(a);

    const b = try reg.ensureLoaded("sushi");
    try testing.expectEqual(lm, b);
    reg.release(b);
}

test "ModelRegistry: ensureLoaded fails when no default and id empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "foo", 1024);
    // default_id never set
    try expectError(error.NoDefaultModel, reg.ensureLoaded(""));
}

test "ModelRegistry: ensureLoaded reports error_state" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("broken", "/path/to/broken", 1024);
    try reg.setDefault("broken");
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "MissingVisionWeights");
    reg.mutex.unlock(reg.io);
    try expectError(error.LoadFailed, reg.ensureLoaded("broken"));
    try testing.expect(stub.error_name != null);
    try testing.expectEqualStrings("MissingVisionWeights", stub.error_name.?);
}

const StartupWaiter = struct {
    reg: *ModelRegistry,
    got: ?anyerror!*LoadedModel = null,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = self.reg.ensureLoaded("");
        self.done.store(true, .release);
    }
    fn stillWaiting(self: *@This()) bool {
        var i: usize = 0;
        while (self.reg.state_waiters.load(.acquire) == 0 and !self.done.load(.acquire) and i < 500) : (i += 1) {
            std.Thread.yield() catch {};
        }
        return !self.done.load(.acquire);
    }
    fn waitAnswered(self: *@This()) bool {
        for (0..500) |_| {
            if (self.done.load(.acquire)) return true;
            const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        return self.done.load(.acquire);
    }
};

test "ModelRegistry: a launch model claimed for its startup load lists loading, and a request waits for it" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("launch", "/path/to/launch", 1024);
    try reg.setDefault("launch");
    try testing.expect(try reg.claimStartupLoad(e, 4096));
    try testing.expect(!try reg.claimStartupLoad(e, 4096));
    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);
    try testing.expectEqualStrings("loading", snap[0].state);
    try testing.expectEqual(@as(u64, 4096), reg.reserved_bytes);

    var w: StartupWaiter = .{ .reg = reg };
    const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
    try testing.expect(w.stillWaiting());
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(e, 1000);
    reg.mutex.unlock(reg.io);
    t.join();
    try testing.expectEqual(e, try w.got.?);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    try testing.expectEqual(@as(u32, 2), e.refcount.load(.acquire));
    reg.release(e);
    reg.releaseStatus(e);
    try testing.expectEqual(@as(u32, 0), e.refcount.load(.acquire));
}

test "ModelRegistry: a shutdown ends a wait on a loading or evicting entry and an unload's drain with error.Shutdown" {
    for ([_]LoadState{ .loading, .evicting }) |state| {
        var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
        defer reg.deinit();
        const e = try reg.registerStub("m", "/path/to/m", 1024);
        try reg.setDefault("m");
        e.state = state;
        var w: StartupWaiter = .{ .reg = reg };
        const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
        try testing.expect(w.stillWaiting());
        reg.beginShutdown();
        const answered = w.waitAnswered();
        if (!answered) {
            reg.mutex.lockUncancelable(reg.io);
            reg.markUnloadedLocked(e);
            reg.mutex.unlock(reg.io);
        }
        t.join();
        try testing.expect(answered);
        try testing.expectError(error.Shutdown, w.got.?);
    }
    // The drain an unload waits in, its model held by a request a shutdown has not ended yet.
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/path/to/m", 1024);
    e.state = .evicting;
    e.refcount.store(1, .release);
    defer e.refcount.store(0, .release);
    const Drain = struct {
        fn run(r: *ModelRegistry, entry: *LoadedModel, out: *error{Shutdown}!bool) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            out.* = r.waitForRefcountZeroWithinLocked(entry, 2000);
        }
    };
    var drained: error{Shutdown}!bool = true;
    {
        const t = try std.Thread.spawn(.{}, Drain.run, .{ reg, e, &drained });
        defer {
            reg.beginShutdown();
            t.join();
        }
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "the drain to wait on the entry" };
        while (reg.state_waiters.load(.acquire) == 0) try waiting.tick();
    }
    try testing.expectError(error.Shutdown, drained);
}

test "ModelRegistry: a startup load that fails reaches the waiting request by name" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("launch", "/path/to/launch", 1024);
    try reg.setDefault("launch");
    try testing.expect(try reg.claimStartupLoad(e, 4096));
    var w: StartupWaiter = .{ .reg = reg };
    const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
    try testing.expect(w.stillWaiting());
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(e, "InsufficientMemory");
    reg.mutex.unlock(reg.io);
    t.join();
    try expectError(error.InsufficientMemory, w.got.?);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    reg.releaseStatus(e);
}

test "ModelRegistry: a cold load planned while another model's load still runs keeps --max-resident-models" {
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const a = try reg.registerStub("a", "/count-cap/a", 10);
    const b = try reg.registerStub("b", "/count-cap/b", 10);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    reg.markReadyLocked(a, 10);
    // A load of b claims it and plans: a is its victim, freed before b's load body runs.
    try testing.expect(reg.tryBeginLoadLocked(b));
    reg.reserveLoadLocked(b, 10);
    var out: [4]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked("b", &out));
    reg.finalizeEvictionLocked(a);
    // A load of a claims it while b still loads, and plans.
    try testing.expect(reg.tryBeginLoadLocked(a));
    reg.reserveLoadLocked(a, 10);
    const planned = reg.planEvictionsLocked("a", &out);
    reg.markReadyLocked(b, 10);
    if (planned != null) reg.markReadyLocked(a, 10) else reg.markUnloadedLocked(a);
    const resident = reg.countLoadedLocked();
    a.refcount.store(0, .release);
    b.refcount.store(0, .release);
    try testing.expect(resident <= reg.max_resident_models);
}

test "ModelRegistry: a refused load is unloaded, any other failure is stored, and a retrying request starts a new attempt after either" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("m", "/path/to/m", 1024);
    inline for (refusals ++ [_][]const u8{ "FileNotFound", "LoadFailed", "Exl3ShardStampMismatch" }) |name| {
        var attempt = reg.beginAttempt(stub);
        reg.mutex.lockUncancelable(reg.io);
        try attempt.claimLocked();
        reg.mutex.unlock(reg.io);
        attempt.outcome = .{ .failed = @field(anyerror, name) };
        attempt.end();
        const refused = for (refusals) |r| {
            if (std.mem.eql(u8, r, name)) break true;
        } else false;
        try expectError(error.NotLoaded, reg.ensureLoadedRetrying("m"));
        try testing.expect(if (reg.ensureLoaded("m")) |_| false else |err| (err == error.NotLoaded) == refused);
        try testing.expectEqual(if (refused) LoadState.unloaded else LoadState.error_state, stub.state);
        try testing.expectEqual(refused, stub.error_name == null);
    }
    try expectError(error.Exl3ShardStampMismatch, reg.ensureLoaded("m"));
}

test "ModelRegistry: a settings change that reaches loading forgets the stored failure, so the next request loads again" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const a = try reg.registerStub("a", "/path/to/a", 1024);
    const b = try reg.registerStub("b", "/path/to/b", 1024);
    const c = try reg.registerStub("c", "/path/to/c", 1024);
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(a, "SsdBudgetBelowResident");
    reg.markErrorLocked(b, "FileNotFound");
    reg.markReadyLocked(c, 1);
    reg.mutex.unlock(reg.io);

    try expectError(error.SsdBudgetBelowResident, reg.ensureLoaded("a"));
    reg.forgetLoadFailure(a);
    try expectError(error.NotLoaded, reg.ensureLoaded("a"));
    try expectError(error.LoadFailed, reg.ensureLoaded("b"));
    reg.forgetLoadFailures();
    try expectError(error.NotLoaded, reg.ensureLoaded("b"));
    try testing.expectEqual(LoadState.ready, c.state);
    reg.forgetLoadFailure(c);
    try testing.expectEqual(LoadState.ready, c.state);
}

test "ModelRegistry: a folder registers once: a second id or spelling of it is refused" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const nested = try reg.registerStub("org/m", "/models/org/m", 1024);
    try expectError(error.FolderRegistered, reg.registerStub("m", "/models/org/m/", 1024));
    try expectError(error.FolderRegistered, reg.registerStub("m", "/models//org/./m", 1024));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    // A save for the model ends its stored failure; another folder's stays.
    const other = try reg.registerStub("x", "/models/x", 1024);
    reg.mutex.lockUncancelable(reg.io);
    for ([_]*LoadedModel{ nested, other }) |e| reg.markErrorLocked(e, "FileNotFound");
    reg.mutex.unlock(reg.io);
    reg.forgetLoadFailure(nested);
    try testing.expectEqual(LoadState.unloaded, nested.state);
    try testing.expectEqual(LoadState.error_state, other.state);
}

test "ModelRegistry: a setting that reaches loading saved while the model loads ends the failure that load then stores" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const one = try reg.registerStub("one", "/path/to/one", 1024);
    const all = try reg.registerStub("all", "/path/to/all", 1024);
    for ([_]*LoadedModel{ one, all }) |e| {
        // The next attempt, which fails with no save meanwhile, stores its failure again.
        for ([_]bool{ true, false }) |saved| {
            var attempt = reg.beginAttempt(e);
            reg.mutex.lockUncancelable(reg.io);
            try attempt.claimLocked();
            reg.mutex.unlock(reg.io);
            if (saved) if (e == one) reg.forgetLoadFailure(e) else reg.forgetLoadFailures();
            attempt.outcome = .{ .failed = error.FileNotFound };
            attempt.end();
            try expectError(if (saved) error.NotLoaded else error.LoadFailed, reg.ensureLoaded(e.id));
            try testing.expectEqual(@as(u32, 0), e.refcount.load(.acquire));
        }
    }
}

test "ModelRegistry: memory-refused loads keep their identity, other failures expose their name" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("krea", "/path/to/krea", 1024);

    // #144: a memory-preflight refusal must not collapse into the generic
    // "Model load failed" 500 — it maps back to the memory error so the HTTP
    // layer can answer with a named 503.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "InsufficientMemory");
    reg.mutex.unlock(reg.io);
    try expectError(error.InsufficientMemory, reg.ensureLoaded("krea"));

    // Any other failure stays LoadFailed, with the stored name readable for
    // the "Model load failed: <name>" message.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "FileNotFound");
    reg.mutex.unlock(reg.io);
    try expectError(error.LoadFailed, reg.ensureLoaded("krea"));
    try testing.expectEqualStrings("FileNotFound", stub.error_name.?);
}

test "ModelRegistry: pickLruEvictable orders by last_used_ns, ignores refcounted" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    const a = try makeReadyStub(reg, "a", 100);
    const b = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);

    // Touch order: a (oldest via init), then b, then c (most recent).
    // markReadyLocked already bumped lru_clock in registration order, but
    // be explicit by re-releasing each so last_used_ns reflects test intent.
    _ = a;
    _ = b;
    _ = c;
    const aa = try reg.ensureLoaded("a");
    reg.release(aa); // a now newest
    const bb = try reg.ensureLoaded("b");
    reg.release(bb); // b now newest, a oldest
    const cc = try reg.ensureLoaded("c");
    reg.release(cc); // c now newest, a oldest

    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("").?;
        try testing.expectEqualStrings("a", lru.id);
    }

    // Hold a refcount on `a` — eviction should now skip it and pick `b`.
    const held = try reg.ensureLoaded("a");
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("").?;
        try testing.expectEqualStrings("b", lru.id);
    }
    reg.release(held);

    // Exclude `a` explicitly — pick `b` even with `a` released.
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("a").?;
        try testing.expectEqualStrings("b", lru.id);
    }
}

test "ModelRegistry: snapshot places default first then most-recent" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);
    try reg.setDefault("b");

    // Touch c last so it floats to the top of non-default entries.
    const cc = try reg.ensureLoaded("c");
    reg.release(cc);
    _ = c;

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 3), snap.len);
    try testing.expectEqualStrings("b", snap[0].id); // default first
    try testing.expectEqualStrings("c", snap[1].id); // most-recent of rest
    try testing.expectEqualStrings("a", snap[2].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqual(@as(u64, 200), snap[0].bytes_resident);
    try testing.expectEqualStrings("ready", snap[0].state);
}

test "ModelRegistry: snapshot reports unloaded entries" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try reg.registerStub("ghost", "/path/ghost", 4096);
    _ = try makeReadyStub(reg, "live", 1024);
    try reg.setDefault("live");

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 2), snap.len);
    try testing.expectEqualStrings("live", snap[0].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqualStrings("ghost", snap[1].id);
    try testing.expect(!snap[1].loaded);
    try testing.expectEqualStrings("unloaded", snap[1].state);
    try testing.expectEqual(@as(?u64, 4096), snap[1].bytes_on_disk);
}

test "ModelRegistry: markReadyLocked sums resident bytes" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 250);
    try testing.expectEqual(@as(u64, 350), reg.current_resident_bytes);
}

test "ModelRegistry: peek does not refcount" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const peeked = reg.peek("foo").?;
    try testing.expect(lm == peeked);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    try testing.expect(reg.peek("nope") == null);
}

/// Attach a decode-capable tokenizer whose vocabulary is `tokens` (id → piece)
/// to `lm`, the way the real loader hands ownership to the entry.
fn attachTestTokenizer(lm: *LoadedModel, tokens: []const struct { u32, []const u8 }) !void {
    const tok = try lm.allocator.create(Tokenizer);
    tok.* = Tokenizer.initEmpty(lm.allocator);
    for (tokens) |t| try tok.id_to_token.put(t[0], t[1]);
    lm.tokenizer = tok;
}

test "grammar token-byte table is per MODEL, never a process-wide singleton" {
    // Two resident models, two vocabularies, the SAME ids meaning different
    // bytes. A table built for one and handed to the other maps every id to
    // the wrong bytes, so the JSON grammar mask allows tokens whose real
    // bytes are off-schema — live 2026-08-11, one model served under another's
    // table answered a `json_object` request with "## Attributes".
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();

    const a = try makeReadyStub(reg, "model-a", 1024);
    try attachTestTokenizer(a, &.{ .{ 0, "{" }, .{ 1, "##" } });
    const b = try makeReadyStub(reg, "model-b", 1024);
    try attachTestTokenizer(b, &.{ .{ 0, "##" }, .{ 1, "{" } });

    const tb_a = try a.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("{", tb_a.bytes[0].?);
    try testing.expectEqualStrings("##", tb_a.bytes[1].?);

    const tb_b = try b.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("##", tb_b.bytes[0].?);
    try testing.expectEqualStrings("{", tb_b.bytes[1].?);

    // Cached per entry: a second call hands back the same table, not a rebuild.
    try testing.expectEqual(tb_b, try b.grammarTokenBytes(testing.allocator, io));
}

// ── Eviction planner + reservation accounting (oversubscription fix) ──
//
// These pin the invariant that prevented the Metal-OOM crash: a cold load
// reserves its estimate so a concurrent load sees the pending allocation, and
// the planner evicts enough LRU victims to fit (multi-victim) or fails cleanly
// (→ 503) rather than loading anyway and oversubscribing GPU memory.

/// Claim `.loading` + reserve `estimate` for a fresh stub, the way the
/// scheduler's ensureLoaded slow path does. Returns the loading entry.
fn beginLoad(reg: *ModelRegistry, id: []const u8, estimate: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, estimate);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    reg.reserveLoadLocked(stub, estimate);
    return stub;
}

test "planEvictions: evicts one LRU victim to fit the memory budget" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40); // oldest
    _ = try makeReadyStub(reg, "b", 40);
    try testing.expectEqual(@as(u64, 80), reg.current_resident_bytes);

    const c = try beginLoad(reg, "c", 40); // 80 + 40 = 120 > 100 → must evict
    try testing.expectEqual(@as(u64, 40), reg.reserved_bytes);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(c.id, &buf).?;
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqualStrings("a", buf[0].id); // LRU victim
    try testing.expectEqual(LoadState.evicting, buf[0].state);
}

test "a load's claimant holds its reference through markReady, so another load cannot evict the model" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    const a = try beginLoad(reg, "a", 40);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    reg.markReadyLocked(a, 40);
    try testing.expectEqual(@as(?*LoadedModel, null), reg.pickLruEvictable("b"));
    a.refcount.store(0, .release);
}

test "planEvictions: multi-victim — evicts as many as needed to fit" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40);
    _ = try makeReadyStub(reg, "b", 40);
    _ = try makeReadyStub(reg, "c", 40); // current = 120 (budget shrank under us)

    const d = try beginLoad(reg, "d", 40); // need to free 2×40 to fit 40 in 100
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(d.id, &buf).?;
    try testing.expectEqual(@as(usize, 2), n); // a and b (the two oldest)
}

test "planEvictions: returns null and rolls back when every victim is pinned" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 80);
    _ = a.refcount.fetchAdd(1, .acq_rel); // pinned by an in-flight request

    const b = try beginLoad(reg, "b", 80); // 80 + 80 = 160 > 100 → must evict a
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    const plan = reg.planEvictionsLocked(b.id, &buf);
    try testing.expectEqual(@as(?usize, null), plan); // can't evict the pinned victim
    try testing.expectEqual(LoadState.ready, a.state); // rolled back, not left .evicting
    // Scheduler then rolls back the load → releases the reservation.
    reg.markUnloadedLocked(b);
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    a.refcount.store(0, .release);
}

test "planEvictions: the auto memory cap bounds co-residence; a model alone past it is the load preflight's call" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    _ = try makeReadyStub(reg, "a", 40);
    const big = try beginLoad(reg, "big", 120); // over the cap even alone
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    // Every other model goes first, then the sole load proceeds to its own preflight.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(big.id, &buf));
    try testing.expectEqualStrings("a", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
    // A pinned model stays resident, so the load would co-reside past the cap: refused.
    _ = buf[0].refcount.fetchAdd(1, .acq_rel);
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(big.id, &buf));
    _ = buf[0].refcount.fetchSub(1, .acq_rel);
    // An explicit cap binds a sole model too.
    reg.mem_cap_binds_alone = true;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(big.id, &buf));
    reg.markUnloadedLocked(big);
    reg.mutex.unlock(io);
}

test "planEvictions: under the auto cap a load is not alone while another load's reservation is in flight" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    const first = try beginLoad(reg, "first", 60); // reserved, not yet resident
    const second = try beginLoad(reg, "second", 120);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(second.id, &buf));
    reg.markUnloadedLocked(first);
    // With the other reservation gone, the same load is alone and passes to its preflight.
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(second.id, &buf));
    reg.markUnloadedLocked(second);
}

test "reservation: concurrent in-flight load is visible in the budget gate" {
    // The crash's core: load #2's gate must SEE load #1's pending bytes, even
    // though #1 hasn't reached markReady. With both reserved, the gate trips.
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try beginLoad(reg, "a", 60); // in-flight, not yet ready: reserved=60
    _ = try beginLoad(reg, "b", 60); // in-flight too: reserved=120
    try testing.expectEqual(@as(u64, 120), reg.reserved_bytes);
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
    // A third load sees reserved=120 (+its own) → over the 100 budget, and with
    // no `.ready` victim to evict, the plan fails (→ 503) instead of loading.
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf));
}

/// A resident model on the ledger as a Cooler load leaves it: its bill reserved, its budget the room beside it.
const LedgerStub = struct {
    entry: *LoadedModel,
    ledger: *@import("ledger.zig").Ledger,

    fn make(reg: *ModelRegistry, id: []const u8, bill: u64, budget: u64) !LedgerStub {
        const lm = try makeReadyStub(reg, id, bill);
        const config = try testing.allocator.create(ModelConfig);
        config.* = .{};
        const l = try testing.allocator.create(@import("ledger.zig").Ledger);
        l.* = .{};
        l.setBudget(budget);
        try l.reserve(.weights, bill, null);
        l.holdWhole(bill);
        config.static_ledger = l;
        lm.config = config;
        return .{ .entry = lm, .ledger = l };
    }

    /// The entry's config and ledger are the test's, not the registry's.
    fn release(self: LedgerStub) void {
        self.ledger.letGo();
        testing.allocator.destroy(self.ledger);
        testing.allocator.destroy(self.entry.config.?);
        self.entry.config = null;
    }
};

test "planEvictions: a resident ledger load counts at its budget, the number the fit reads, so a cap that holds both bills still evicts it" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    const resident = try LedgerStub.make(reg, "ledger", 50, 1000);
    defer resident.release();
    const c = try beginLoad(reg, "c", 60); // 50 + 60 fits the 200 cap on bills; the 1000 budget beside it does not
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(c.id, &buf));
    try testing.expectEqualStrings("ledger", buf[0].id);
}

test "planEvictions: a resident ledger load in use is no victim, so a load beside it is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    const resident = try LedgerStub.make(reg, "ledger", 50, 1000);
    defer resident.release();
    _ = resident.entry.refcount.fetchAdd(1, .acq_rel);
    defer _ = resident.entry.refcount.fetchSub(1, .acq_rel);
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf));
}

test "planEvictions: a resident model off the ledger plans as its bytes, beside a load of any kind" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 50);
    _ = try makeReadyStub(reg, "b", 50);
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(c.id, &buf));
}

test "planEvictions: auto 80% cap co-resides ledger pairs under static ceiling, evicts overflowing ledger/mixed pairs, and enforces loadsAlone across all models" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // 96-unit auto 80% working-set cap + 120-unit static ceiling (mirrors 128 GB Mac).
    var reg = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = 120;

    // 1. Co-residing ledger pair: Qwen (bill 50, budget 120, floor 60) + incoming Hy4 (58) = 118 <= 120 static ceiling
    //    (even though 118 > 96 auto cap) -> 0 evictions!
    const qwen = try LedgerStub.make(reg, "qwen", 50, 120);
    defer qwen.release();
    qwen.ledger.sealFloor(50, 262_144, 262_144, 60);

    const hy4 = try reg.registerStub("hy4", "/tmp/hy4", 58);
    reg.mutex.lockUncancelable(io);
    try testing.expect(reg.tryBeginLoadLocked(hy4));
    reg.reserveLoadWithLedgerLocked(hy4, 58, true);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(hy4.id, &buf));

    // Count cap (`max_resident_models = 1`) STILL applies to ledger loads and evicts LRU `qwen`.
    reg.max_resident_models = 1;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(hy4.id, &buf));
    try testing.expectEqualStrings("qwen", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
    reg.max_resident_models = 4;
    reg.markUnloadedLocked(hy4);
    reg.mutex.unlock(io);

    // 2. Overflowing ledger -> ledger switch: idle 100-unit floor DS4.1 + incoming 50-unit Qwen = 150 > 120 -> evicts DS4.1!
    {
        var reg2 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg2.deinit();
        reg2.mem_cap_binds_alone = false;
        reg2.static_ceiling_bytes = 120;
        const ds41 = try LedgerStub.make(reg2, "ds41", 90, 120);
        defer ds41.release();
        ds41.ledger.sealFloor(90, 131_072, 131_072, 100);
        const q_in = try reg2.registerStub("qwen_in", "/tmp/qwen_in", 50);
        reg2.mutex.lockUncancelable(io);
        defer reg2.mutex.unlock(io);
        try testing.expect(reg2.tryBeginLoadLocked(q_in));
        reg2.reserveLoadWithLedgerLocked(q_in, 50, true);
        try testing.expectEqual(@as(?usize, 1), reg2.planEvictionsLocked(q_in.id, &buf));
        try testing.expectEqualStrings("ds41", buf[0].id);
        reg2.unmarkEvictingLocked(buf[0]);
        reg2.markUnloadedLocked(q_in);
    }

    // 3. Mixed Ledger <-> MLX exceeding static ceiling: evicts idle resident model in both directions.
    {
        var reg3 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg3.deinit();
        reg3.mem_cap_binds_alone = false;
        reg3.static_ceiling_bytes = 120;
        const ds = try LedgerStub.make(reg3, "ds", 80, 120);
        defer ds.release();
        ds.ledger.sealFloor(80, 131_072, 131_072, 90);
        const mlx_in = try reg3.registerStub("mlx_in", "/tmp/mlx_in", 40);
        reg3.mutex.lockUncancelable(io);
        try testing.expect(reg3.tryBeginLoadLocked(mlx_in));
        reg3.reserveLoadWithLedgerLocked(mlx_in, 40, false); // 90 + 40 = 130 > 120
        try testing.expectEqual(@as(?usize, 1), reg3.planEvictionsLocked(mlx_in.id, &buf));
        try testing.expectEqualStrings("ds", buf[0].id);
        reg3.unmarkEvictingLocked(buf[0]);
        reg3.markUnloadedLocked(mlx_in);
        reg3.mutex.unlock(io);
    }
    {
        var reg3b = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg3b.deinit();
        reg3b.mem_cap_binds_alone = false;
        reg3b.static_ceiling_bytes = 120;
        _ = try makeReadyStub(reg3b, "mlx_idle", 70);
        const led_in = try reg3b.registerStub("led_in", "/tmp/led_in", 60);
        reg3b.mutex.lockUncancelable(io);
        defer reg3b.mutex.unlock(io);
        try testing.expect(reg3b.tryBeginLoadLocked(led_in));
        reg3b.reserveLoadWithLedgerLocked(led_in, 60, true); // 70 + 60 = 130 > 120
        try testing.expectEqual(@as(?usize, 1), reg3b.planEvictionsLocked(led_in.id, &buf));
        try testing.expectEqualStrings("mlx_idle", buf[0].id);
        reg3b.unmarkEvictingLocked(buf[0]);
        reg3b.markUnloadedLocked(led_in);
    }

    // 4. `loadsAloneLocked` with idle 50-unit ledger model + incoming 100-unit (>96 auto cap) MLX model:
    //    MUST evict idle ledger model first, then admit MLX alone; if ledger model is pinned, MUST refuse (null)!
    {
        var reg4 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg4.deinit();
        reg4.mem_cap_binds_alone = false;
        reg4.static_ceiling_bytes = 120;
        const led = try LedgerStub.make(reg4, "led50", 50, 120);
        defer led.release();
        led.ledger.sealFloor(50, 262_144, 262_144, 60);
        const big_mlx = try reg4.registerStub("big_mlx", "/tmp/big_mlx", 100);
        reg4.mutex.lockUncancelable(io);
        defer reg4.mutex.unlock(io);
        try testing.expect(reg4.tryBeginLoadLocked(big_mlx));
        reg4.reserveLoadWithLedgerLocked(big_mlx, 100, false);
        try testing.expectEqual(@as(?usize, 1), reg4.planEvictionsLocked(big_mlx.id, &buf));
        try testing.expectEqualStrings("led50", buf[0].id);
        reg4.unmarkEvictingLocked(buf[0]);
        // Pin `led50` -> `big_mlx` is NOT alone, so MUST return null (no silent bypass!).
        _ = led.entry.refcount.fetchAdd(1, .acq_rel);
        try testing.expectEqual(@as(?usize, null), reg4.planEvictionsLocked(big_mlx.id, &buf));
        _ = led.entry.refcount.fetchSub(1, .acq_rel);
        reg4.markUnloadedLocked(big_mlx);
    }

    // 5. `.evicting` off-ledger model still counts in `nonLedgerBytesLocked` until finalized.
    {
        var reg5 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg5.deinit();
        reg5.mem_cap_binds_alone = false;
        reg5.static_ceiling_bytes = 120;
        const evicting_mlx = try makeReadyStub(reg5, "evicting_mlx", 60);
        const incoming_mlx = try reg5.registerStub("incoming_mlx", "/tmp/incoming_mlx", 50);
        reg5.mutex.lockUncancelable(io);
        defer reg5.mutex.unlock(io);
        reg5.markEvictingLocked(evicting_mlx);
        try testing.expect(reg5.tryBeginLoadLocked(incoming_mlx));
        reg5.reserveLoadWithLedgerLocked(incoming_mlx, 50, false);
        // 60 (.evicting non-ledger) + 50 (incoming non-ledger) = 110 > 96 auto cap and not alone -> refused.
        try testing.expectEqual(@as(?usize, null), reg5.planEvictionsLocked(incoming_mlx.id, &buf));
        reg5.unmarkEvictingLocked(evicting_mlx);
        reg5.markUnloadedLocked(incoming_mlx);
    }
}

test "planEvictions: explicit --max-resident-mem (mem_cap_binds_alone=true) uses post-cede floor even when parked > 0" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Explicit 120-unit cap: donor Qwen has bill=50, budget=121, floor=60 (cedable=61); incoming Hy4 needs 58.
    // Post-cede projected = 50 + postCedeUnseen(10) + 58 = 118 <= 120 -> MUST NOT evict Qwen!
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 120, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;

    const qwen = try LedgerStub.make(reg, "qwen", 50, 121);
    defer qwen.release();
    qwen.ledger.sealFloor(50, 262_144, 262_144, 60);

    // Confirm cedable helper & donor collection.
    try testing.expectEqual(@as(u64, 61), reg.cedableLedgerBytes("hy4"));
    try testing.expectEqual(@as(u64, 0), reg.cedableLedgerBytes("qwen"));
    var donors_buf: [8]*LoadedModel = undefined;
    const donors = reg.collectLedgerDonors("hy4", &donors_buf);
    try testing.expectEqual(@as(usize, 1), donors.len);
    try testing.expectEqualStrings("qwen", donors[0].id);

    const hy4 = try reg.registerStub("hy4", "/tmp/hy4", 58);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    try testing.expect(reg.tryBeginLoadLocked(hy4));
    reg.reserveLoadWithLedgerLocked(hy4, 58, true);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(hy4.id, &buf));

    // Park 10 units on Qwen (`total = 60`, `parked = 10`): `postCedeUnseen` MUST stay 10 (NOT drop to 0!),
    // so under explicit `--max-resident-mem 110`, projected is 50 + 10 + 58 = 118 > 110 -> MUST evict Qwen!
    try qwen.ledger.reserve(.parked, 10, null);
    qwen.ledger.publish();
    try testing.expectEqual(@as(u64, 10), ledgerUnseenOf(qwen.entry));
    reg.max_resident_mem = 110;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(hy4.id, &buf));
    try testing.expectEqualStrings("qwen", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);

    // At explicit cap 118 (`== floor 60 + incoming 58`), Qwen fits with 0 evictions even with parked = 10.
    reg.max_resident_mem = 118;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(hy4.id, &buf));
    qwen.ledger.release(.parked, 10);
    qwen.ledger.publish();
    reg.markUnloadedLocked(hy4);
}

test "previewLoadLocked: dry-run predicts donor cede, parked flush, unload, and pinned refusal without mutating state" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 180, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = 220;

    // Donor A: bill 55, budget 215, floor 65, parked 15 -> committed 70, cedable_now 145, cedable_after_parked 150.
    const donor_a = try LedgerStub.make(reg, "model_a", 55, 215);
    defer donor_a.release();
    donor_a.ledger.sealFloor(55, 131_072, 131_072, 65);
    try donor_a.ledger.reserve(.parked, 15, null);
    donor_a.ledger.publish();

    const target_b = try reg.registerStub("model_b", "/preview/model_b", 80);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);

    var unload_buf: [8]*LoadedModel = undefined;
    var cede_buf: [8]ModelRegistry.PreviewDonor = undefined;
    var pinned_buf: [8]*LoadedModel = undefined;

    // 1. Already ready target reports already_loaded = true.
    const ready_p = reg.previewLoadLocked(donor_a.entry, 55, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(ready_p.already_loaded and ready_p.fits);
    try testing.expectEqual(@as(usize, 0), ready_p.unload_len);
    try testing.expectEqual(@as(usize, 0), ready_p.cede_len);

    // 2. Co-residence with idle-only cede (80 incoming -> 215 + 80 - 220 = 75 <= 145 idle room).
    const p_idle = reg.previewLoadLocked(target_b, 80, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_idle.fits and !p_idle.already_loaded);
    try testing.expectEqual(@as(usize, 0), p_idle.unload_len);
    try testing.expectEqual(@as(usize, 1), p_idle.cede_len);
    try testing.expectEqualStrings("model_a", cede_buf[0].entry.id);
    try testing.expectEqual(@as(u64, 75), cede_buf[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), cede_buf[0].parked_bytes);
    try testing.expectEqual(@as(u64, 140), cede_buf[0].budget_after);

    // 3. Co-residence requiring parked-state flush (152 incoming -> 215 + 152 - 220 = 147: 145 idle + 2 parked).
    const p_park = reg.previewLoadLocked(target_b, 152, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_park.fits);
    try testing.expectEqual(@as(usize, 0), p_park.unload_len);
    try testing.expectEqual(@as(usize, 1), p_park.cede_len);
    try testing.expectEqual(@as(u64, 145), p_park.idle_cede_bytes);
    try testing.expectEqual(@as(u64, 2), p_park.parked_cede_bytes);

    // 4. Overflowing floor requires unloading donor_a (160 incoming -> 65 + 160 = 225 > 220).
    const p_evict = reg.previewLoadLocked(target_b, 160, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_evict.fits);
    try testing.expectEqual(@as(usize, 1), p_evict.unload_len);
    try testing.expectEqualStrings("model_a", unload_buf[0].id);
    try testing.expectEqual(@as(usize, 0), p_evict.cede_len);

    // 5. Pinned donor_a blocks unloading -> refuses with memory_cap and lists donor_a in pinned.
    _ = donor_a.entry.refcount.fetchAdd(1, .acq_rel);
    defer _ = donor_a.entry.refcount.fetchSub(1, .acq_rel);
    const p_pin = reg.previewLoadLocked(target_b, 160, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(!p_pin.fits);
    try testing.expectEqual(@as(?residency_policy.RefusalReason, .memory_cap), p_pin.refusal_reason);
    try testing.expectEqual(@as(usize, 1), p_pin.pinned_len);
    try testing.expectEqualStrings("model_a", pinned_buf[0].id);

    // 6. Strict zero-mutation invariant: target stays unloaded, donor stays ready with untouched budget & parked.
    try testing.expectEqual(LoadState.unloaded, target_b.state);
    try testing.expectEqual(LoadState.ready, donor_a.entry.state);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    try testing.expectEqual(@as(u64, 215), donor_a.ledger.budget());
    try testing.expectEqual(@as(u64, 15), donor_a.ledger.of(.parked));
}

test "reservation: released back to zero on markReady / markUnloaded" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 0, null);
    defer reg.deinit();
    const a = try beginLoad(reg, "a", 500);
    try testing.expectEqual(@as(u64, 500), reg.reserved_bytes);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(a, 480); // actual differs from estimate
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes); // reservation cleared
    try testing.expectEqual(@as(u64, 480), reg.current_resident_bytes); // actual counted
    try testing.expectEqual(@as(u64, 0), a.load_estimate);
}

test "ModelRegistry: first chat-capable ready load becomes the default on a headless server" {
    // gen-first→chat-later hole (live 2026-07-05): a server started headless
    // (no --model) has no default, so requests addressing the "sushi"
    // alias 503 with no_model even after the user loads a chat model via
    // /v1/load-model. The FIRST chat-capable load is promoted; an existing default is never stolen.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();

    // The first chat-capable load IS promoted...
    const chat = try reg.registerStub("mimo", "/m/mimo", 64);
    var chat_cfg = model_mod.ModelConfig{};
    chat_cfg.model_type = "mimo_v2";
    chat.config = &chat_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("mimo", reg.default_id);

    // ...and the alias resolves to it now.
    const via_alias = try reg.ensureLoaded("sushi");
    try testing.expectEqual(chat, via_alias);
    reg.release(via_alias);

    // A promoted default follows the latest chat load...
    const chat2 = try reg.registerStub("qwen", "/m/qwen", 64);
    var chat2_cfg = model_mod.ModelConfig{};
    chat2_cfg.model_type = "glm5_next";
    chat2.config = &chat2_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("qwen", reg.default_id);

    // ...but an explicit default is never stolen.
    try reg.setDefault("mimo");
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("mimo", reg.default_id);

    // The configs are STACK-allocated test doubles — detach them before
    // registry deinit tries to free entry-owned configs.
    chat.config = null;
    chat2.config = null;
}

test "ModelRegistry: an explicit default whose model was unloaded no longer pins the alias: the next chat load takes it" {
    // Live 2026-11-26: sushibar's Load made one Hy4 pack the explicit default, it was unloaded for another pack's
    // load, and every "sushi" request then loaded the unloaded default beside the model the user had loaded.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    var cfg_a = model_mod.ModelConfig{};
    cfg_a.model_type = "mimo_v2";
    var cfg_b = model_mod.ModelConfig{};
    cfg_b.model_type = "mimo_v2";
    const a = try reg.registerStub("small", "/m/small", 64);
    a.config = &cfg_a;
    const b = try reg.registerStub("large", "/m/large", 64);
    b.config = &cfg_b;
    defer {
        a.config = null;
        b.config = null;
    }
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(a, 64);
    reg.mutex.unlock(reg.io);
    try reg.setDefault("small");

    // The explicit default holds while its model is loaded...
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("small", reg.default_id);

    // ...and once it is unloaded, the next chat-capable load is the default the alias resolves to.
    reg.mutex.lockUncancelable(reg.io);
    reg.finalizeEvictionLocked(a);
    reg.finalizeEvictionLocked(b);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("large", reg.default_id);
    const via_alias = try reg.ensureLoaded("sushi");
    try testing.expectEqual(b, via_alias);
    reg.release(via_alias);
}

test "ModelRegistry: an explicit default reloaded after an unload pins the alias again; a promoted one keeps following the latest load" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    var cfg_a = model_mod.ModelConfig{};
    cfg_a.model_type = "mimo_v2";
    var cfg_b = model_mod.ModelConfig{};
    cfg_b.model_type = "mimo_v2";
    const a = try reg.registerStub("small", "/m/small", 64);
    a.config = &cfg_a;
    const b = try reg.registerStub("large", "/m/large", 64);
    b.config = &cfg_b;
    defer {
        a.config = null;
        b.config = null;
    }
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(a, 64);
    reg.mutex.unlock(reg.io);
    try reg.setDefault("small");

    // Unloaded, then loaded again before any other load takes the alias: the explicit default pins it as it did before.
    reg.mutex.lockUncancelable(reg.io);
    reg.finalizeEvictionLocked(a);
    reg.markReadyLocked(a, 64);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("small", reg.default_id);

    // A default promoted from a load follows the latest load, also after it left and came back.
    var headless = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer headless.deinit();
    const c = try headless.registerStub("first", "/m/first", 64);
    c.config = &cfg_a;
    const d = try headless.registerStub("second", "/m/second", 64);
    d.config = &cfg_b;
    defer {
        c.config = null;
        d.config = null;
    }
    headless.mutex.lockUncancelable(headless.io);
    headless.markReadyLocked(c, 64);
    headless.finalizeEvictionLocked(c);
    headless.markReadyLocked(c, 64);
    headless.markReadyLocked(d, 64);
    headless.mutex.unlock(headless.io);
    try testing.expectEqualStrings("second", headless.default_id);
}

/// Rescan tests never read the user's own settings file, whose models folder would join the roots.
const no_settings = "/nonexistent/sushi-test/model-settings.json";

test "ModelRegistry: rescan roots: the settings file's models directory is walked even on a --model-only server" {
    var buf: [9][]const u8 = undefined;
    const only_file = rootsWithFileDir(&buf, &.{}, false, "/models");
    try testing.expectEqual(@as(usize, 1), only_file.len);
    try testing.expectEqualStrings("/models", only_file[0]);
    try testing.expectEqual(@as(usize, 0), rootsWithFileDir(&buf, &.{}, false, null).len);

    const boot = [_][]const u8{"/boot"};
    const both = rootsWithFileDir(&buf, &boot, false, "/models");
    try testing.expectEqual(@as(usize, 2), both.len);
    try testing.expectEqual(@as(usize, 1), rootsWithFileDir(&buf, &boot, true, "/models").len);
    try testing.expectEqual(@as(usize, 1), rootsWithFileDir(&buf, &boot, false, "/boot").len);
}

test "ModelRegistry: a rescan drops a model whose folder is gone, keeps one a load holds, and finds it again when it returns" {
    try test_note.needArchs(&.{"glm5"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    for ([_][]const u8{ "org/kept", "org/gone", "org/held", "org/unconfigured" }) |dir| {
        try tmp.dir.createDirPath(io, dir);
        var cb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/config.json", .{dir}), .data = "{\"model_type\":\"glm5_next\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    // A held entry (a request's reference) is never dropped under it, whatever its folder does.
    const held = reg.peek("org/held") orelse return error.TestExpectedResult;
    _ = held.refcount.fetchAdd(1, .seq_cst);
    defer _ = held.refcount.fetchSub(1, .seq_cst);

    try tmp.dir.deleteTree(io, "org/gone");
    try tmp.dir.deleteTree(io, "org/held");
    try tmp.dir.deleteFile(io, "org/unconfigured/config.json");
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 2 }, try reg.rescanWithSettings(no_settings));
    try testing.expect(reg.peek("org/gone") == null);
    try testing.expect(reg.peek("org/unconfigured") == null);
    try testing.expect(reg.peek("org/kept") != null);
    try testing.expect(reg.peek("org/held") != null);
    const listed = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(listed);
    for (listed) |m| try testing.expect(!std.mem.eql(u8, m.id, "org/gone"));
    try testing.expectError(error.UnknownModelId, reg.resolveEntry("org/gone"));

    // The folder comes back: the next rescan lists it again.
    try tmp.dir.createDirPath(io, "org/gone");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/gone/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/gone/model.safetensors", .data = "0123" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 1, .removed = 0 }, try reg.rescanWithSettings(no_settings));
    try testing.expect(reg.peek("org/gone") != null);
}

test "ModelRegistry: rescan absorbs newly downloaded dirs as stubs (add-only, idempotent)" {
    try test_note.needArchs(&.{ "mimo2", "glm5" });
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    // One model present at boot.
    try tmp.dir.createDirPath(io, "org/first");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    try testing.expect(reg.peek("org/first") != null);

    // A second model lands on disk AFTER boot (the Model Browser download).
    try tmp.dir.createDirPath(io, "org/second");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/config.json", .data = "{\"model_type\":\"mimo_v2\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/model.safetensors", .data = "0123" });

    try testing.expectEqual(@as(u32, 1), (try reg.rescanWithSettings(no_settings)).added);
    const stub = reg.peek("org/second") orelse return error.TestExpectedResult;
    try testing.expectEqualStrings("mimo_v2", stub.archHint());
    try testing.expectEqual(LoadState.unloaded, stub.state);
    // Idempotent: nothing new on disk, nothing added, the boot entry untouched.
    try testing.expectEqual(@as(u32, 0), (try reg.rescanWithSettings(no_settings)).added);
    try testing.expect(reg.peek("org/first") != null);
}

test "ModelRegistry: a --model-only server lists the pack it downloaded outside every root it walks, and nothing beside it" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    for ([_][]const u8{ "beamster/Got-Sushi-1bpw", "beamster/Other-Sushi-1bpw" }) |d| {
        try tmp.dir.createDirPath(io, d);
        var p: [256]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/config.json", .{d}), .data = "{\"model_type\":\"qwen4_exp\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/model.safetensors", .{d}), .data = "0123" });
    }
    const got = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Got-Sushi-1bpw", .{root});
    defer testing.allocator.free(got);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    try testing.expectEqual(@as(u32, 1), try reg.absorbDownloadWithSettings(no_settings, got));
    try testing.expectEqualStrings("qwen4_exp", (reg.peekByPath(got) orelse return error.TestExpectedResult).archHint());
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(@as(u32, 0), try reg.absorbDownloadWithSettings(no_settings, got));
}

test "ModelRegistry: rescan reads the settings file the registry names instead of the home one" {
    try test_note.needArchs(&.{"glm5"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "models/org/m");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/m/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/m/model.safetensors", .data = "0123" });
    const settings_json = try std.fmt.allocPrint(testing.allocator, "{{\"server\":{{\"models_dir\":\"{s}/models\"}}}}", .{root});
    defer testing.allocator.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = settings_json });
    const settings = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{root});
    defer testing.allocator.free(settings);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    reg.settings_path = settings;
    try testing.expectEqual(@as(u32, 1), (try reg.rescan()).added);
    try testing.expect(reg.peek("org/m") != null);
    reg.settings_path = no_settings;
    try testing.expectEqual(@as(u32, 0), (try reg.rescan()).added);
}

test "ModelRegistry: rescan under a models root never absorbs tiny-models, test-fixtures or dot folders" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "org/first");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/model.safetensors", .data = "x" });
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();

    try model_discovery.writeLoadablePackStub(io, tmp.dir, "tiny-models/x");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "test-fixtures/z");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, ".hidden/y");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "org/second");

    try testing.expectEqual(@as(u32, 1), (try reg.rescanWithSettings(no_settings)).added);
    try testing.expect(reg.peek("org/second") != null);
    try testing.expect(reg.peek("x") == null);
    try testing.expect(reg.peek("tiny-models/x") == null);
    try testing.expect(reg.peek("z") == null);
    try testing.expect(reg.peek("test-fixtures/z") == null);
    try testing.expect(reg.peek("y") == null);
}

test "ModelRegistry: a finished download that refreshes a failed entry ends its failure, and an attempt that read the old files stores none" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root});
    const e = reg.peek(try reg.registerByPath(io, path)) orelse return error.PartialPackNotListed;
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(e, "FileNotFound");
    reg.mutex.unlock(io);
    // A request's files read starts on the partial pack, then the pull finishes.
    var attempt = reg.beginAttempt(e);
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), path);
    try testing.expectEqual(LoadState.unloaded, e.state);
    try testing.expectEqual(attempt.settings_gen + 1, e.settings_gen);
    attempt.outcome = .{ .failed = error.FileNotFound };
    attempt.end();
    try testing.expectEqual(LoadState.unloaded, e.state);
    try testing.expectEqual(@as(?[]const u8, null), e.error_name);
}

test "upstream bugfix: ModelRegistry: rescan clears a failed load so the completed dir can load again" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "org/broken");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "0123" });
    try tmp.dir.createDirPath(io, "org/fine");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const broken = reg.peek("org/broken") orelse return error.TestExpectedResult;
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(broken, "FileNotFound");
    reg.mutex.unlock(io);

    const fine = reg.peek("org/fine") orelse return error.TestExpectedResult;
    // A concurrent load and a failed entry pointing elsewhere must not be reset.
    fine.state = .loading;
    defer fine.state = .unloaded;
    try tmp.dir.createDirPath(io, "org/moved");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/moved/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/moved/model.safetensors", .data = "0123" });
    const moved = try reg.registerStubWithArch("org/moved", "/missing/old-location", 4, "qwen4_exp");
    reg.markErrorLocked(moved, "FileNotFound");

    // The download finishes after the failed load.
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "01234567" });

    // The failed entry whose path is gone leaves the list (its folder is gone); the folder at its id's real place is
    // found as a new stub. The old entry is not reset, it is retired as it was.
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 1, .removed = 1 }, try reg.rescanWithSettings(no_settings));
    const found_moved = reg.peek("org/moved") orelse return error.TestExpectedResult;
    try testing.expect(found_moved != moved);
    try testing.expectEqual(LoadState.unloaded, found_moved.state);
    try testing.expectEqual(LoadState.unloaded, broken.state);
    try testing.expectEqual(@as(?[]const u8, null), broken.error_name);
    try testing.expectEqual(@as(?u64, 8), broken.bytes_on_disk);
    try testing.expectEqual(LoadState.loading, fine.state);
    try testing.expectEqual(LoadState.error_state, moved.state);
    try testing.expectEqual(@as(?u64, 4), fine.bytes_on_disk);
    try testing.expectEqual(@as(u64, 0), broken.bytes_linked);
}

test "discovered bytes_linked reaches the registry entry and its snapshot" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "elsewhere");
    try tmp.dir.writeFile(io, .{ .sub_path = "elsewhere/x.safetensors", .data = "01234567" });
    try tmp.dir.createDirPath(io, "org/linked");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/linked/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/linked/own.safetensors", .data = "0123" });
    try tmp.dir.symLink(io, "../../elsewhere/x.safetensors", "org/linked/x.safetensors", .{});

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const e = reg.peek("org/linked") orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 12), e.bytes_on_disk);
    try testing.expectEqual(@as(u64, 8), e.bytes_linked);
    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);
    try testing.expectEqual(@as(u64, 8), snap[0].bytes_linked);
}

test "Sushi quant memory load diagnostics survive refusal and clear on retry and success" {
    var reg = try ModelRegistry.init(testing.allocator, std.testing.io, null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("quant", "/path/to/quant", 1024);
    reg.mutex.lockUncancelable(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    stub.memory_context_refusal = .{ .requested = 500000, .maximum = 128000, .needed = 100, .available = 90, .kv_bits = 8, .chunk = 2048 };
    reg.markUnloadedLocked(stub);
    reg.mutex.unlock(reg.io);
    try testing.expectEqual(@as(u32, 128000), stub.memory_context_refusal.?.maximum);
    reg.mutex.lockUncancelable(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    try testing.expectEqual(@as(?MemoryContextRefusal, null), stub.memory_context_refusal);
    stub.memory_context_refusal = .{ .requested = 500000, .maximum = 128000, .needed = 100, .available = 90, .kv_bits = 8, .chunk = 2048 };
    reg.markReadyLocked(stub, 1024);
    reg.mutex.unlock(reg.io);
    try testing.expectEqual(@as(?MemoryContextRefusal, null), stub.memory_context_refusal);
}

test "DiskStats: each model keeps its own tier, and a reader never mixes two publishes" {
    var a: DiskStats = .{};
    var b: DiskStats = .{};
    a.publish(.{ .budget = 20, .used = 3, .entries = 2, .written = 90 });
    b.publish(.{ .budget = 6, .used = 1, .entries = 1, .written = 4 });
    try std.testing.expectEqual(@as(u64, 3), a.snapshot().used);
    try std.testing.expectEqual(@as(u64, 1), b.snapshot().used);
    try std.testing.expectEqual(@as(u64, 90), a.snapshot().written);
    try std.testing.expectEqual(@as(u64, 4), b.snapshot().written);
    b.publish(.{});
    try std.testing.expectEqual(@as(u64, 20), a.snapshot().budget);
    try std.testing.expectEqual(@as(u64, 0), b.snapshot().budget);

    // One writer republishes (n, 2n, 3n) while a reader checks the three numbers are one publish's.
    const Writer = struct {
        fn run(stats: *DiskStats, stop: *std.atomic.Value(bool)) void {
            var n: u64 = 1;
            while (!stop.load(.seq_cst)) : (n += 1) stats.publish(.{ .budget = n, .used = 2 * n, .entries = 3 * n, .written = 4 * n });
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    var shared: DiskStats = .{};
    const thread = try std.Thread.spawn(.{}, Writer.run, .{ &shared, &stop });
    var i: usize = 0;
    while (i < 20_000) : (i += 1) {
        const s = shared.snapshot();
        try std.testing.expectEqual(s.budget * 2, s.used);
        try std.testing.expectEqual(s.budget * 3, s.entries);
        try std.testing.expectEqual(s.budget * 4, s.written);
    }
    stop.store(true, .seq_cst);
    thread.join();
}

test "LoadedModel: an unload drops the kept tokenizer's segment cache, and the token gauge is back where it was" {
    const cache_stats = @import("cache_stats.zig");
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    try attachTestTokenizer(entry, &.{.{ 0, "a" }});
    const before = cache_stats.process.snapshot().token_bytes;
    try entry.tokenizer.?.enableSegmentCache(64 << 20);
    try entry.tokenizer.?.segment_cache.?.put("a segment long enough to be kept by the cache", &.{ 1, 2, 3 });
    try entry.tokenizer.?.enablePromptTokCache(4 << 20);
    try entry.tokenizer.?.prompt_tok_cache.?.put(1, .{ .bytes = "a cached prompt long enough to be stored" }, &.{ 1, 2, 3 }, &.{}, null);
    try testing.expect(entry.tokenizer.?.prompt_tok_cache.?.bytes() > 0);
    try testing.expect(cache_stats.process.snapshot().token_bytes > before);
    entry.unloadResident();
    // The tokenizer stays for listing and reload; what it remembered of prompts does not.
    try testing.expect(entry.tokenizer != null);
    try testing.expectEqual(@as(usize, 0), entry.tokenizer.?.segment_cache.?.bytes());
    try testing.expectEqual(@as(usize, 0), entry.tokenizer.?.prompt_tok_cache.?.bytes());
    try testing.expectEqual(before, cache_stats.process.snapshot().token_bytes);
}

test "LoadedModel: prompts encoded while the model unloads get the ids a quiet encode gives" {
    const cache_stats = @import("cache_stats.zig");
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const tok = try testing.allocator.create(Tokenizer);
    tok.* = try tokenizer_mod.byteTokenizerForTests(testing.allocator, arena.allocator(), &.{"<|im_end|>"});
    entry.tokenizer = tok;
    defer {
        entry.tokenizer = null;
        tokenizer_mod.deinitTestTokenizer(tok);
        testing.allocator.destroy(tok);
    }
    const before = cache_stats.process.snapshot().token_bytes;
    try tok.enableSegmentCache(1 << 20);
    const texts = [_][]const u8{
        "the quick brown fox jumps over the lazy dog, twice over",
        "a second prompt segment, long enough for the cache to keep<|im_end|>and a tail past the special token",
        "0123456789 0123456789 0123456789 0123456789 0123456789",
    };
    var want: [texts.len][]u32 = undefined;
    for (texts, &want) |text, *w| w.* = try tok.encode(testing.allocator, text);
    defer for (want) |w| testing.allocator.free(w);
    entry.unloadResident();

    const Reader = struct {
        tok: *const Tokenizer,
        texts: []const []const u8,
        want: []const []u32,
        stop: *std.atomic.Value(bool),
        wrong: std.atomic.Value(u32) = .init(0),
        rounds: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                for (self.texts, self.want) |text, w| {
                    const got = self.tok.encode(std.heap.page_allocator, text) catch {
                        _ = self.wrong.fetchAdd(1, .monotonic);
                        continue;
                    };
                    defer std.heap.page_allocator.free(got);
                    if (!std.mem.eql(u32, w, got)) _ = self.wrong.fetchAdd(1, .monotonic);
                }
                _ = self.rounds.fetchAdd(1, .monotonic);
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    var readers: [8]Reader = undefined;
    var threads: [8]std.Thread = undefined;
    for (&readers, &threads) |*r, *th| {
        r.* = .{ .tok = tok, .texts = &texts, .want = &want, .stop = &stop };
        th.* = try std.Thread.spawn(.{}, Reader.run, .{r});
    }
    // Every reader has filled and read the cache between unloads at least a few hundred times.
    var unloads: usize = 0;
    while (unloads < 2000 or readers[0].rounds.load(.monotonic) < 200) : (unloads += 1) entry.unloadResident();
    stop.store(true, .release);
    for (&threads) |th| th.join();
    for (&readers) |*r| try testing.expectEqual(@as(u32, 0), r.wrong.load(.monotonic));
    entry.unloadResident();
    try testing.expectEqual(before, cache_stats.process.snapshot().token_bytes);
}

test "a pack discovery skips while its pull is partial is listed with its full bytes once the pull finishes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // A pull stopped half way (or one running at boot): the config and one shard, and the pull's marker.
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const found = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    const reg = try ModelRegistry.init(testing.allocator, io, found, 2, 0, null);
    defer reg.deinit();
    try testing.expect(reg.peek("beamster/P") == null);
    // The pull resumes and finishes: the second shard lands and the marker goes.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}));
    const e = reg.peek("beamster/P") orelse return error.FinishedPackNotListed;
    // bytes_on_disk is the eviction gate's estimate and the resident bill.
    const config_bytes = (try tmp.dir.statFile(io, "beamster/P/config.json", .{})).size;
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
    try testing.expectEqual(@as(?u64, 1010 + config_bytes), e.bytes_total);
}

test "a pack a --model-only server listed while its pull was partial carries its full bytes once the pull finishes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root});
    const id = try reg.registerByPath(io, path);
    const e = reg.peek(id) orelse return error.PartialPackNotListed;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), path);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: a --model-only server lists a downloaded pack whose folder has the launch model's name" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "old/Pk");
    try model_discovery.writePackStub(io, tmp.dir, "models/beamster/Pk");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/Pk/model.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var ob: [std.fs.max_path_bytes]u8 = undefined;
    const old = try std.fmt.bufPrint(&ob, "{s}/old/Pk", .{root});
    const launch = try reg.registerLaunchFolder(old);
    try testing.expectEqualStrings("Pk", launch.id);
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const new = try std.fmt.bufPrint(&pb, "{s}/models/beamster/Pk", .{root});
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    const added = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), new);
    try testing.expectEqual(@as(u32, 1), added);
    try testing.expectEqualStrings(new, reg.peekByPath(new).?.path);
    try testing.expectEqualStrings(old, reg.peekByPath(old).?.path);
}

test "ModelRegistry: a path of no known folder resolves to no entry, whatever its folder is named" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("Pk", "/old/Pk", 1);
    try testing.expect(reg.peekByPath("/elsewhere/Pk") == null);
    try testing.expect(reg.peekByPath("/old/Pk/") != null);
}

test "ModelRegistry: the launch model attaches to the entry at its own folder, never to one of the same name" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const other = try reg.registerStub("Pk", "/models/other/Pk", 1);
    const launch = try reg.registerLaunchFolder("/old/Pk");
    try testing.expect(launch != other);
    try testing.expectEqualStrings("/old/Pk", launch.path);
    try testing.expectEqual(launch, try reg.registerLaunchFolder("/old/Pk/"));
    try testing.expectEqual(@as(usize, 2), reg.entries.count());
}

// ── The inventory against the disk ──────────────────────────────────────────────────────────────────────────────────

fn tmpRoot(io: std.Io, dir: std.Io.Dir, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return buf[0..try dir.realPath(io, buf)];
}

test "ModelRegistry: bytes_on_disk of one folder is the shards the loader reads, whichever path registered or refreshed it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    // The index names one shard; a stray shard (an older revision's, or one a re-shard left) sits beside it.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-00001-of-00001.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    // A download (an update) finishes in that folder: the rescan and then the folder's own refresh.
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(no_settings, try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}));
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
}

test "ModelRegistry: register-by-path bills the shards the loader reads, as discovery does" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-00001-of-00001.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
}

test "ModelRegistry: a pack folder renamed in case only is still one entry after a rescan" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "org/Pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/Pack/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // Finder: rename Pack -> pack. APFS folds case, so both spellings are one folder (FolderId's contract).
    try tmp.dir.rename("org/Pack", tmp.dir, "org/pack", io);
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

fn markerGate(_: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 {
    // downloads.loadGate's marker half, verbatim in shape: the marker is looked for in the folder the registry passes.
    var marker: [std.fs.max_path_bytes]u8 = undefined;
    const at = std.fmt.bufPrintSentinel(&marker, "{s}/.pull-incomplete", .{folder.bytes()}, 0) catch return null;
    if (std.c.access(at, 0) != 0) return null;
    return std.fmt.bufPrint(buf, "mixed", .{}) catch "mixed";
}

test "ModelRegistry: a symlinked models folder pointed elsewhere: the entry's identity is the folder its path loads" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "diskA/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskA/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "diskB/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    // diskB's copy is a stopped pull: its files are mixed and the load gate must refuse it.
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const real = try tmpRoot(io, tmp.dir, &rb);
    try tmp.dir.symLink(io, "diskA", "models", .{ .is_directory = true });
    var lb: [std.fs.max_path_bytes]u8 = undefined;
    const link_root = try std.fmt.bufPrint(&lb, "{s}/models", .{real});
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{link_root}), 2, 0, null);
    defer reg.deinit();
    reg.load_gate = &markerGate;
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The user points the models link at another disk (or swaps the external drive behind it).
    try tmp.dir.deleteFile(io, "models");
    try tmp.dir.symLink(io, "diskB", "models", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    var gb: [256]u8 = undefined;
    try testing.expect(reg.loadBlocked(&gb, e) != null);
    // The entry follows its path to the folder it opens now: still the one entry there, with that folder's bytes.
    try testing.expect(reg.peekByPath(e.path) == e);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: after a case-only rename the entry is still the one its own path names" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "org/Pack");
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("org/Pack") orelse return error.TestExpectedResult;
    try tmp.dir.rename("org/Pack", tmp.dir, "org/pack", io);
    tmp.dir.access(io, "org/Pack", .{}) catch return error.SkipZigTest;
    try testing.expect(reg.peekByPath(e.path) == e);
}

test "ModelRegistry: a link moved onto another entry's folder leaves one entry for it, the held one" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "org/a", "org/b" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var sb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const b = reg.peek("org/b") orelse return error.TestExpectedResult;
    _ = b.refcount.fetchAdd(1, .seq_cst);
    defer _ = b.refcount.fetchSub(1, .seq_cst);
    try tmp.dir.deleteTree(io, "org/b");
    try tmp.dir.symLink(io, "a", "org/b", .{ .is_directory = true });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 1 }, try reg.rescanWithSettings(no_settings));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(b, reg.peek("org/b").?);
}

test "ModelRegistry: a pack registered by path outside every root is dropped once its folder is deleted" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "dl/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(no_settings, try std.fmt.bufPrint(&pb, "{s}/dl/beamster/P", .{root}));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try tmp.dir.deleteTree(io, "dl/beamster/P");
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
}

test "ModelRegistry: a listed pack whose config.json is gone is no longer listed after a rescan" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    try tmp.dir.deleteFile(io, "beamster/P/config.json");
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expect(reg.peek("beamster/P") == null);
}

test "ModelRegistry: two roots hold one id; the first copy deleted, the second is the one listed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "r1/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "r1/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "r2/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "r2/beamster/P/model.safetensors", .data = "01234567" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    var b1: [std.fs.max_path_bytes]u8 = undefined;
    var b2: [std.fs.max_path_bytes]u8 = undefined;
    const r1 = try std.fmt.bufPrint(&b1, "{s}/r1", .{root});
    const r2 = try std.fmt.bufPrint(&b2, "{s}/r2", .{root});
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{ r1, r2 }), 2, 0, null);
    defer reg.deinit();
    try tmp.dir.deleteTree(io, "r1/beamster/P");
    _ = try reg.rescanWithSettings(no_settings);
    const e = reg.peek("beamster/P") orelse return error.SecondCopyNotListed;
    var want: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "{s}/beamster/P", .{r2}), e.path);
}

test "ModelRegistry: a rescan refreshes the facts of the entry at a walked folder, whatever id registered it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "models/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/P/model-00001.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const settings_json = try std.fmt.allocPrint(testing.allocator, "{{\"server\":{{\"models_dir\":\"{s}/models\"}}}}", .{root});
    defer testing.allocator.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = settings_json });
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    const settings = try std.fmt.bufPrint(&sb, "{s}/model-settings.json", .{root});
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    // The app loads the pack by path while `sushi pull` is still writing it: listed as "P" with its partial bytes.
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/models/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    // The pull finishes; the user presses Rescan (POST /v1/models/rescan) over the models folder that holds it.
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    _ = try reg.rescanWithSettings(settings);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: a folder replaced by a pack of another arch lists the new arch after a rescan" {
    const types = @import("arch/registry.zig").served_model_types;
    if (types.len < 2) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var cfg: [128]u8 = undefined;
    try tmp.dir.createDirPath(io, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = try std.fmt.bufPrint(&cfg, "{{\"model_type\":\"{s}\"}}", .{types[0]}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The folder now holds another pack (deleted in Finder, another one copied in under the same name).
    var other: []const u8 = types[1];
    for (types) |t| if (!std.mem.eql(u8, t, types[0])) {
        other = t;
        break;
    };
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = try std.fmt.bufPrint(&cfg, "{{\"model_type\":\"{s}\"}}", .{other}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "01234567" });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 8), e.bytes_on_disk);
    try testing.expectEqualStrings(other, e.archHint());
}

test "ModelRegistry: an arch string the registry holds is its own copy: a caller's buffer, and a hint read before a refresh, stay whole" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var name: [10]u8 = undefined;
    @memcpy(&name, "alpha_arch");
    const a = try reg.registerStubWithArch("a", "/a", 1, &name);
    const b = try reg.registerStubWithArch("b", "/b", 1, &name);
    @memset(&name, 'x');
    const before = a.archHint();
    try testing.expectEqualStrings("alpha_arch", before);
    try testing.expectEqual(before.ptr, b.archHint().ptr);
    reg.mutex.lockUncancelable(testing.io);
    try reg.refreshFactsLocked(a, reg.beginReadLocked(), "beta_arch", 1, 0, null, false);
    reg.mutex.unlock(testing.io);
    try testing.expectEqualStrings("beta_arch", a.archHint());
    try testing.expectEqualStrings("alpha_arch", before);
}

test "ModelRegistry: a rescan refreshes an entry registered by path outside every root when its folder is replaced by a bigger pack" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "dl/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/dl/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 4), e.bytes_on_disk);
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: a rescan refreshes an entry registered by path outside every root when its link is retargeted to a bigger pack" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "diskA/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskA/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "diskB/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.symLink(io, "diskA", "models", .{ .is_directory = true });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/models/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 4), e.bytes_on_disk);
    try tmp.dir.deleteFile(io, "models");
    try tmp.dir.symLink(io, "diskB", "models", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: a probe lands only on an entry that still has the path string it read and no load" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("a", "/a", 1, "alpha_arch");
    const read: ModelRegistry.Probed = .{ .model_type = "beta_arch", .bytes_on_disk = 99, .bytes_linked = 0, .bytes_total = null, .streaming_index_complete = false };
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    try reg.applyProbedLocked(e, "/old/a", reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 1), e.bytes_on_disk);
    try testing.expectEqualStrings("alpha_arch", e.archHint());
    e.state = .loading;
    try reg.applyProbedLocked(e, e.path, reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 1), e.bytes_on_disk);
    e.state = .unloaded;
    try reg.applyProbedLocked(e, e.path, reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 99), e.bytes_on_disk);
    try testing.expectEqualStrings("beta_arch", e.archHint());
}

test "a load claims only an entry the registry still lists: one a rescan retired since it was resolved is refused" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "org/a", "org/b" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var sb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // Scheduler.ensureLoaded's slow path resolves, then preloads outside the mutex.
    const b = try reg.resolveEntry("org/b");
    // Meanwhile org/b becomes a link onto org/a's folder and a rescan retires the unheld entry: one folder, one entry.
    try tmp.dir.deleteTree(io, "org/b");
    try tmp.dir.symLink(io, "a", "org/b", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    var attempt = reg.beginAttempt(b);
    defer attempt.end();
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expectError(error.EntryRetired, attempt.claimLocked());
    }
    try testing.expectEqual(LoadState.unloaded, b.state);
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "ModelRegistry: a rescan whose walk began before another rescan reconciled leaves the newer facts" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The page's Rescan walks while the pull is partial; then the pull ends and the download's own rescan walks.
    reg.mutex.lockUncancelable(io);
    const stale_read = reg.beginReadLocked();
    reg.mutex.unlock(io);
    var stale = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer stale.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    reg.mutex.lockUncancelable(io);
    const fresh_read = reg.beginReadLocked();
    reg.mutex.unlock(io);
    var fresh = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer fresh.deinit();
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    // The newer walk reconciles first, then the older one takes the mutex.
    try testing.expect(try reg.applyWalkLocked(fresh_read, fresh.models, &.{}) != null);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
    try testing.expect(try reg.applyWalkLocked(stale_read, stale.models, &.{}) == null);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: one folder's probe that began before a rescan reconciled leaves the rescan's facts" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("a", "/a", 1, "alpha_arch");
    const old: ModelRegistry.Probed = .{ .model_type = "alpha_arch", .bytes_on_disk = 10, .bytes_linked = 0, .bytes_total = null, .streaming_index_complete = false };
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    const probe_read = reg.beginReadLocked();
    const walk_read = reg.beginReadLocked();
    try reg.refreshFactsLocked(e, walk_read, "alpha_arch", 1010, 0, null, false);
    try reg.applyProbedLocked(e, e.path, probe_read, old);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

/// Every field a past load leaves on an entry that a reload or a retire frees: the CPU state, and what derives from it.
fn attachTestCpuState(lm: *LoadedModel) !void {
    try attachTestTokenizer(lm, &.{.{ 0, "a" }});
    _ = try lm.grammarTokenBytes(testing.allocator, testing.io);
    _ = try lm.reasoningMarker(testing.allocator, testing.io, "a");
    lm.config = try testing.allocator.create(model_mod.ModelConfig);
    lm.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    const cc = try testing.allocator.create(ChatConfig);
    cc.* = .{ .chat_template = try testing.allocator.dupe(u8, "x"), .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    lm.chat_config = cc;
    lm.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(testing.allocator, 4);
}

fn holdsCpuState(lm: *const LoadedModel) bool {
    return lm.tokenizer != null or lm.config != null or lm.chat_config != null or lm.tokenize_cache != null or
        lm.token_bytes != null or lm.reasoning_markers.items.len != 0;
}

test "ModelRegistry: a retired entry holds no CPU state of a past load, so retires do not pile up memory" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    var cycle: usize = 0;
    while (cycle < 8) : (cycle += 1) {
        // A past load left its CPU state (unloadResident keeps it for a reload); the user deletes the pack and
        // downloads it again, the page rescanning each time.
        try attachTestCpuState(reg.peek("beamster/P") orelse return error.TestExpectedResult);
        try tmp.dir.rename("beamster/P", tmp.dir, "beamster/.P-away", io);
        _ = try reg.rescanWithSettings(no_settings);
        try tmp.dir.rename("beamster/.P-away", tmp.dir, "beamster/P", io);
        _ = try reg.rescanWithSettings(no_settings);
    }
    var holding: usize = 0;
    for (reg.retired.items) |r| holding += @intFromBool(holdsCpuState(r));
    try testing.expectEqual(@as(usize, 8), reg.retired.items.len);
    try testing.expectEqual(@as(usize, 0), holding);
}

test "ModelRegistry: a rescan drops an unheld entry whose folder holds a config discovery skips" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const served = @import("arch/registry.zig").served_model_types[0];
    const Case = struct { dir: []const u8, config: []const u8 };
    const cases = [_]Case{
        .{ .dir = "beamster/Unsupported", .config = "{\"model_type\":\"llama\"}" },
        .{ .dir = "beamster/HalfWritten", .config = "{\"model_type\":\"" ++ served[0 .. served.len - 1] },
        .{ .dir = "beamster/Drafter", .config = "{\"model_type\":\"" ++ served ++ "\",\"block_size\":4,\"mask_token_id\":3,\"target_layer_ids\":[1]}" },
        .{ .dir = "beamster/Quant", .config = "{\"model_type\":\"" ++ served ++ "\",\"quantization\":{\"mode\":\"nope\"}}" },
    };
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    for (cases) |c| {
        try model_discovery.writePackStub(io, tmp.dir, c.dir);
        var wb: [128]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{c.dir}), .data = "0123" });
    }
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "beamster/Stays");
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // One more entry no root lists: registered by path, outside every walked folder.
    try model_discovery.writePackStub(io, tmp.dir, "dl/ByPath");
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const by_path = try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/dl/ByPath", .{root}));
    for (cases) |c| try testing.expect(reg.peek(c.dir) != null);
    // Each folder's config becomes one the discovery skips, and its weights grow.
    for (cases) |c| {
        var cb: [128]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/config.json", .{c.dir}), .data = c.config });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/model.safetensors", .{c.dir}), .data = &@as([1000]u8, @splat('x')) });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/ByPath/config.json", .data = "{\"model_type\":\"llama\"}" });
    const result = try reg.rescanWithSettings(no_settings);
    var still_listed: usize = 0;
    for (cases) |c| still_listed += @intFromBool(reg.peek(c.dir) != null);
    still_listed += @intFromBool(reg.peek(by_path) != null);
    try testing.expect(reg.peek("beamster/Stays") != null);
    try testing.expectEqual(@as(usize, 0), still_listed);
    try testing.expectEqual(@as(u32, cases.len + 1), result.removed);
}

test "ModelRegistry: an unloaded and loaded again model derives the reasoning markers its first load did" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    const vocab = [_]struct { u32, []const u8 }{ .{ 0, "a" }, .{ 1, "b" }, .{ 2, "ab" } };
    try attachTestTokenizer(entry, &vocab);
    const first = try entry.reasoningMarker(testing.allocator, testing.io, "ab");
    const open = try testing.allocator.dupe(u32, first.open_candidates);
    defer testing.allocator.free(open);
    const close = try testing.allocator.dupe(u32, first.close_candidates);
    defer testing.allocator.free(close);
    const tokens = try testing.allocator.dupe(u32, first.tokens);
    defer testing.allocator.free(tokens);
    const atomic = first.atomic;
    try testing.expect(close.len > 0);
    entry.unloadResident();
    // The reload claims `.loading`, frees the retained set and installs the new load's.
    entry.state = .loading;
    entry.releaseRetainedCpuState();
    try testing.expectEqual(@as(usize, 0), entry.reasoning_markers.items.len);
    try attachTestTokenizer(entry, &vocab);
    entry.state = .ready;
    const again = try entry.reasoningMarker(testing.allocator, testing.io, "ab");
    try testing.expectEqualSlices(u32, open, again.open_candidates);
    try testing.expectEqualSlices(u32, close, again.close_candidates);
    try testing.expectEqualSlices(u32, tokens, again.tokens);
    try testing.expectEqual(atomic, again.atomic);
}

test "ModelRegistry: a rescan never retires a held or loading entry whose folder vanished or turned invalid, and retires it once the hold ends" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "beamster/Gone", "beamster/Invalid" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var wb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 3, 0, null);
    defer reg.deinit();
    const gone = reg.peek("beamster/Gone") orelse return error.TestExpectedResult;
    const invalid = reg.peek("beamster/Invalid") orelse return error.TestExpectedResult;
    // One entry is held by a request, the other is mid-load.
    try attachTestCpuState(gone);
    try attachTestCpuState(invalid);
    gone.state = .ready;
    _ = gone.refcount.fetchAdd(1, .seq_cst);
    invalid.state = .loading;
    try tmp.dir.deleteTree(io, "beamster/Gone");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Invalid/config.json", .data = "{\"model_type\":\"llama\"}" });
    const held = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 0), held.removed);
    try testing.expect(reg.peek("beamster/Gone") == gone and reg.peek("beamster/Invalid") == invalid);
    try testing.expect(holdsCpuState(gone) and holdsCpuState(invalid));
    // The holds end: the next rescan retires both, and only then is their state freed.
    _ = gone.refcount.fetchSub(1, .seq_cst);
    gone.state = .unloaded;
    invalid.state = .unloaded;
    const after = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 2), after.removed);
    try testing.expect(reg.peek("beamster/Gone") == null and reg.peek("beamster/Invalid") == null);
    try testing.expect(!holdsCpuState(gone) and !holdsCpuState(invalid));
}

test "ModelRegistry: reconcile reads no config.json: the walk's result and the candidates' verdicts decide what is listed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "beamster/Dropped", "beamster/Listed" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var wb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    var walk = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer walk.deinit();
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const dropped = reg.peek("beamster/Dropped") orelse return error.TestExpectedResult;
    const listed = reg.peek("beamster/Listed") orelse return error.TestExpectedResult;
    // The disk now says the opposite of the walk: Dropped's config is fine, Listed's is one discovery skips.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Listed/config.json", .data = "{\"model_type\":\"llama\"}" });
    var found: std.ArrayList(model_discovery.DiscoveredModel) = .empty;
    defer found.deinit(testing.allocator);
    for (walk.models) |m| if (std.mem.eql(u8, m.id, "beamster/Listed")) try found.append(testing.allocator, m);
    var none: [0]u8 = .{};
    const candidates = [_]ModelRegistry.Candidate{.{ .entry = dropped, .at = dropped.path, .copy = &none, .verdict = .not_listable }};
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    const result = (try reg.applyWalkLocked(reg.beginReadLocked(), found.items, &candidates)) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(u32, 1), result.removed);
    try testing.expect(reg.peekLocked("beamster/Dropped") == null);
    try testing.expect(reg.peekLocked("beamster/Listed") == listed);
}

test "ModelRegistry: a folder a pull writes is never dropped for its config, and is once the pull ends" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    reg.load_gate = &markerGate;
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The pull rewrites the folder: its config.json is half written.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = "{\"model_ty" });
    const during = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 0), during.removed);
    try testing.expect(reg.peek("beamster/P") == e);
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    const after = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 1), after.removed);
    try testing.expect(reg.peek("beamster/P") == null);
}

test "ModelRegistry: waitForRefcountZeroLocked ends with error.Shutdown on beginShutdown" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/path/to/m", 1024);
    e.state = .evicting;
    e.refcount.store(1, .release);
    defer e.refcount.store(0, .release);

    const Waiter = struct {
        reg: *ModelRegistry,
        entry: *LoadedModel,
        entered: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        got: error{Shutdown}!void = {},
        fn run(w: *@This()) void {
            w.reg.mutex.lockUncancelable(w.reg.io);
            defer w.reg.mutex.unlock(w.reg.io);
            w.entered.set(w.reg.io);
            w.got = w.reg.waitForRefcountZeroLocked(w.entry);
            w.done.set(w.reg.io);
        }
    };
    var w: Waiter = .{ .reg = reg, .entry = e };
    const th = try std.Thread.spawn(.{}, Waiter.run, .{&w});
    w.entered.waitUncancelable(io);
    reg.beginShutdown();
    const woke = blk: {
        w.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        reg.mutex.lockUncancelable(io);
        e.refcount.store(0, .release);
        reg.state_cond.broadcast(io);
        reg.mutex.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("waitForRefcountZeroLocked waiting on beginShutdown did not wake within 10000 ms\n", .{});
        return error.WaitOutlivedShutdown;
    }
    try testing.expectError(error.Shutdown, w.got);
}

test "ModelRegistry: a load a memory budget refuses at its chunk or seal is a refusal, not the pack's stored failure, and a request answers it as insufficient memory" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("m", "/path/to/m", 1024);
    inline for (.{ "ContextDoesNotFit", "ModelBillPastBudget", "PrefillChunkDoesNotFit", "WarmChunkDoesNotFit" }) |name| {
        var attempt = reg.beginAttempt(stub);
        reg.mutex.lockUncancelable(reg.io);
        try attempt.claimLocked();
        reg.mutex.unlock(reg.io);
        attempt.outcome = .{ .failed = @field(anyerror, name) };
        attempt.end();
        try testing.expectEqual(LoadState.unloaded, stub.state);
        try testing.expectEqual(error.InsufficientMemory, ModelRegistry.loadErrorFromName(name));
    }
}

test "ModelRegistry: server.hf_cache toggles HF Hub cache discovery live without affecting held or regular models" {
    try test_note.needArchs(&.{"glm5"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    try tmp.dir.createDirPath(io, "models/org/regular");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/regular/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/regular/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-A/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-A/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/snapshots/rev1/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-Held/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/refs/main", .data = "rev2\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Explicit-Model/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/refs/main", .data = "rev3\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3/model.safetensors", .data = "0123" });

    const models_dir = try std.fmt.allocPrint(testing.allocator, "{s}/models", .{base});
    defer testing.allocator.free(models_dir);
    const hf_hub = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub", .{base});
    defer testing.allocator.free(hf_hub);
    const explicit_snap = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3", .{base});
    defer testing.allocator.free(explicit_snap);
    const settings_path = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{base});
    defer testing.allocator.free(settings_path);

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{models_dir});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    // An explicit `--model` inside the HF cache must never be demoted or retired when hf_cache toggles.
    const explicit = try reg.registerLaunchFolder(explicit_snap);
    try testing.expect(!explicit.from_hf_cache);

    // Default (no setting): HF cache is NOT scanned.
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 0 }, try reg.rescanWithSettingsAndHf(no_settings, hf_hub));
    try testing.expect(reg.peek("org/regular") != null);
    try testing.expect(reg.peek("mlx-community/Cached-A") == null);

    // Enable server.hf_cache: both HF models appear immediately; explicit entry keeps from_hf_cache = false.
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":true}}" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 2, .removed = 0 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));
    try testing.expect(reg.peek("mlx-community/Cached-A") != null);
    try testing.expect(!explicit.from_hf_cache);
    const held = reg.peek("mlx-community/Cached-Held") orelse return error.TestExpectedResult;
    _ = held.refcount.fetchAdd(1, .seq_cst);
    defer _ = held.refcount.fetchSub(1, .seq_cst);

    // Disable server.hf_cache: unheld HF stub is retired immediately, held HF entry, explicit --model, and regular model stay.
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":false}}" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 1 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));
    try testing.expect(reg.peek("mlx-community/Cached-A") == null);
    try testing.expect(reg.peek("mlx-community/Cached-Held") != null);
    try testing.expect(reg.peekByPath(explicit_snap) != null);
    try testing.expect(reg.peek("org/regular") != null);
}

test "ModelRegistry: rescan replaces superseded unheld HF cache stubs when shadowed by models_dir or updated snapshot" {
    try test_note.needArchs(&.{"glm5"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    try tmp.dir.createDirPath(io, "models");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Alpha/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Alpha/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/snapshots/rev1/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev1/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":true}}" });

    const models_dir = try std.fmt.allocPrint(testing.allocator, "{s}/models", .{base});
    defer testing.allocator.free(models_dir);
    const hf_hub = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub", .{base});
    defer testing.allocator.free(hf_hub);
    const settings_path = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{base});
    defer testing.allocator.free(settings_path);

    const discovery = try model_discovery.discoverModelsWithHf(io, testing.allocator, &.{models_dir}, hf_hub);
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();

    const alpha0 = reg.peek("org/Alpha") orelse return error.TestExpectedResult;
    try testing.expect(alpha0.from_hf_cache);
    const alpha_hf_path = try std.fmt.allocPrint(testing.allocator, "{s}/models--org--Alpha/snapshots/rev1", .{hf_hub});
    defer testing.allocator.free(alpha_hf_path);
    try testing.expectEqual(alpha0, reg.peekByPath(alpha_hf_path));

    // 1. User pulls/copies org/Alpha into models_dir while HF cache snapshot remains on disk.
    try tmp.dir.createDirPath(io, "models/org/Alpha");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/Alpha/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/Alpha/model.safetensors", .data = "01234567" });
    const alpha_models_path = try std.fmt.allocPrint(testing.allocator, "{s}/org/Alpha", .{models_dir});
    defer testing.allocator.free(alpha_models_path);

    // 2. HF cache updates refs/main for org/Beta from rev1 -> rev2 while rev1 remains on disk.
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/snapshots/rev2");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev2/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev2/model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/refs/main", .data = "rev2\n" });
    const beta_rev2_path = try std.fmt.allocPrint(testing.allocator, "{s}/models--org--Beta/snapshots/rev2", .{hf_hub});
    defer testing.allocator.free(beta_rev2_path);

    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 2, .removed = 2 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));

    const alpha1 = reg.peek("org/Alpha") orelse return error.TestExpectedResult;
    try testing.expect(!alpha1.from_hf_cache);
    try testing.expectEqual(alpha1, reg.peekByPath(alpha_models_path));

    const beta1 = reg.peek("org/Beta") orelse return error.TestExpectedResult;
    try testing.expect(beta1.from_hf_cache);
    try testing.expectEqual(beta1, reg.peekByPath(beta_rev2_path));
}

test "M-57: ensureLoadedNaming and resolveEntry read default_id under mutex without racing default flips" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "alpha");
    try tmp.dir.createDirPath(io, "beta");
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/model.safetensors", .data = "4567" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);

    const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    try reg.setDefault("alpha");

    const alpha = reg.peek("alpha").?;
    const beta = reg.peek("beta").?;
    alpha.state = .ready;
    beta.state = .ready;

    const Worker = struct {
        reg: *ModelRegistry,
        stop: *std.atomic.Value(bool),
        fn flip(self: @This()) void {
            var toggle = false;
            while (!self.stop.load(.acquire)) {
                self.reg.mutex.lockUncancelable(self.reg.io);
                self.reg.default_id = if (toggle) "alpha" else "beta";
                self.reg.mutex.unlock(self.reg.io);
                toggle = !toggle;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const th = try std.Thread.spawn(.{}, Worker.flip, .{Worker{ .reg = reg, .stop = &stop }});
    defer {
        stop.store(true, .release);
        th.join();
    }
    for (0..500) |_| {
        const lm = try reg.ensureLoadedNaming("", false, null);
        try testing.expect(lm == alpha or lm == beta);
        reg.release(lm);
        const resolved = try reg.resolveEntry("sushi");
        try testing.expect(resolved == alpha or resolved == beta);
    }
}

test "R4M-04: retireLocked clears retired explicit default and promotes live chat-capable model" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "alpha");
    try tmp.dir.createDirPath(io, "beta");
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/model.safetensors", .data = "4567" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Case 1: explicit default retired while remaining model is still unloaded -> clears default and allows later promotion.
    {
        const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
        var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
        defer reg.deinit();
        reg.settings_path = no_settings;
        try reg.setDefault("alpha");

        try tmp.dir.deleteTree(io, "alpha");
        const stats = try reg.rescan();
        try testing.expectEqual(@as(u32, 1), stats.removed);
        try testing.expectEqualStrings("", reg.default_id);
        try testing.expectEqual(DefaultSource.none, reg.default_source);
        try testing.expectError(error.NoDefaultModel, reg.resolveEntry("sushi"));

        const beta = reg.peek("beta") orelse return error.TestUnexpectedResult;
        const cfg = try testing.allocator.create(model_mod.ModelConfig);
        cfg.* = .{};
        beta.config = cfg;
        {
            reg.mutex.lockUncancelable(io);
            defer reg.mutex.unlock(io);
            reg.markReadyLocked(beta, 1024);
        }
        const resolved = try reg.resolveEntry("sushi");
        try testing.expectEqualStrings("beta", resolved.id);
    }

    // Case 2: explicit default retired while another chat-capable model is already ready -> immediate promotion.
    {
        try tmp.dir.createDirPath(io, "alpha");
        try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"glm5_next\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });

        const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
        var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
        defer reg.deinit();
        reg.settings_path = no_settings;
        try reg.setDefault("alpha");

        const beta = reg.peek("beta") orelse return error.TestUnexpectedResult;
        const cfg = try testing.allocator.create(model_mod.ModelConfig);
        cfg.* = .{};
        beta.config = cfg;
        {
            reg.mutex.lockUncancelable(io);
            defer reg.mutex.unlock(io);
            reg.markReadyLocked(beta, 1024);
        }
        try testing.expectEqualStrings("alpha", reg.default_id);

        try tmp.dir.deleteTree(io, "alpha");
        const stats = try reg.rescan();
        try testing.expectEqual(@as(u32, 1), stats.removed);
        try testing.expectEqualStrings("beta", reg.default_id);
        try testing.expectEqual(DefaultSource.promoted, reg.default_source);
        try testing.expectEqualStrings("beta", (try reg.resolveEntry("sushi")).id);
    }
}

test "R4M-10: newFolderIdLocked normalizes repeated slashes cleanly when basename collides" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "org1/model");
    try tmp.dir.createDirPath(io, "org2/model");
    try tmp.dir.writeFile(io, .{ .sub_path = "org1/model/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org2/model/config.json", .data = "{}" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/org1/model", .{root});
    defer testing.allocator.free(p1);
    const p2_dup_slash = try std.fmt.allocPrint(testing.allocator, "{s}/org2//model", .{root});
    defer testing.allocator.free(p2_dup_slash);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();

    const e1 = try reg.registerLaunchFolder(p1);
    try testing.expectEqualStrings("model", e1.id);

    const e2 = try reg.registerLaunchFolder(p2_dup_slash);
    try testing.expectEqualStrings("org2/model", e2.id);
}

test "R5B-03: planEvictionsLocked counts full static-ledger floor when l.seen exceeds bytes_resident" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Explicit 100-unit cap (`--max-resident-mem`).
    // Donor A has resident weight bytes = 50, l.seen = 60 (+10 D97 arena + static pool from holdWhole),
    // and sealed non-cedable floor = 65 (post_cede_limit = 65).
    // Incoming Model B needs 40. True post-cede need is 65 + 40 = 105 > 100, so Donor A must be evicted.
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;

    const donor_a = try LedgerStub.make(reg, "donor_a", 50, 95);
    defer donor_a.release();
    try donor_a.ledger.reserve(.weights, 10, null);
    donor_a.ledger.holdWhole(60);
    donor_a.ledger.sealFloor(60, 131_072, 131_072, 65);
    donor_a.ledger.publish();

    try testing.expectEqual(@as(u64, 65), donor_a.ledger.cedeSnapshot().post_cede_limit);
    try testing.expectEqual(@as(u64, 15), ledgerUnseenOf(donor_a.entry));

    const incoming_b = try reg.registerStub("incoming_b", "/tmp/incoming_b", 40);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    try testing.expect(reg.tryBeginLoadLocked(incoming_b));
    reg.reserveLoadWithLedgerLocked(incoming_b, 40, true);
    defer reg.markUnloadedLocked(incoming_b);

    var buf: [8]*LoadedModel = undefined;
    const evict_n = reg.planEvictionsLocked(incoming_b.id, &buf);
    try testing.expectEqual(@as(?usize, 1), evict_n);
    try testing.expectEqualStrings("donor_a", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
}
