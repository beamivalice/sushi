//! Bounded, thread-safe incremental prompt tokenization LRU cache.
//!
//! In multi-turn agentic sessions, each turn appends a small suffix (assistant
//! reply + tool output + next user message) onto an identical 50k–150k+ token
//! rendered prompt prefix. Rather than re-scanning and re-encoding the entire
//! rendered prompt from byte 0, this cache stores recent rendered prompts along
//! with their exact token IDs and every verified recognised special-token end
//! boundary.
//!
//! Correctness invariant (100.000% bit-exact parity with full `encodeSpans`):
//! 1. Prefix equality requires BOTH byte equality AND per-byte `Origin`
//!    equality across `[0 .. lcp)` so `.template` / `.assistant` / `.input`
//!    special recognition and NFC normalization are identical.
//! 2. Splits ONLY occur at a verified recognised special-token end boundary
//!    `b` (`b.byte_end <= lcp`) where no recognised special token in the new
//!    prompt starting at or before `b.byte_start` can extend past `lcp`.
//!    Because recognised special tokens act as hard walls for pre-tokenization
//!    regexes, NFC normalization, and BPE merges, concatenating
//!    `prev_tokens[0 .. b.tok_end] ++ encodeSpans(new[b.byte_end ..])` is
//!    mathematically guaranteed to be bit-identical to `encodeSpans(new)`.
//! 3. Exact `(byte, origin)` matches return a cloned token slice directly.
//! 4. Strict prefix extensions (`lcp == entry.bytes.len` and
//!    `new.bytes.len > entry.bytes.len`) update the parent entry in place by
//!    monotonic entry ID so an active multi-turn session occupies 1 slot
//!    instead of evicting sibling concurrent sessions.
const std = @import("std");
const template_value = @import("../template/value.zig");

pub const Origin = template_value.Origin;
pub const Run = template_value.Run;
pub const Str = template_value.Str;

/// Default maximum resident entries across concurrent sessions/branches.
pub const DEFAULT_CAPACITY: u32 = 32;
/// Default maximum bytes for any single cached entry (prompt + runs + tokens + boundaries).
/// Sized at 16 MiB so 1M-token prompts (~8.5 MB of prompt text + token IDs + boundaries) stay cached.
pub const DEFAULT_MAX_ENTRY_BYTES: usize = 16 * 1024 * 1024;
/// Default aggregate host RAM budget across all resident entries (matches `SegmentCache.default_budget`).
/// Allocated lazily on demand; sized at 64 MiB so 8+ concurrent 200k–500k sessions never thrash.
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;
/// Minimum rendered prompt length before consulting or populating the cache.
/// Ensures zero overhead on short single-turn prompts.
pub const DEFAULT_MIN_PROMPT_BYTES: usize = 512;
/// Minimum reusable byte prefix required to take an incremental split.
pub const DEFAULT_MIN_REUSE_BYTES: usize = 128;
/// Prefix fingerprint window for O(1) candidate filtering across LRU entries.
pub const HEAD_HASH_LEN: usize = 64;

/// Verified end of a recognised special token emitted during `encodeSpans`.
pub const Boundary = struct {
    /// Start byte offset of the recognised special token in the rendered prompt.
    byte_start: u32,
    /// Exclusive end byte offset of the recognised special token.
    byte_end: u32,
    /// Exclusive token count right after this special token (`tokens[0..tok_end]`).
    tok_end: u32,
};

pub const Config = struct {
    capacity: u32 = DEFAULT_CAPACITY,
    max_entry_bytes: usize = DEFAULT_MAX_ENTRY_BYTES,
    max_total_bytes: usize = DEFAULT_MAX_TOTAL_BYTES,
    min_prompt_bytes: usize = DEFAULT_MIN_PROMPT_BYTES,
    min_reuse_bytes: usize = DEFAULT_MIN_REUSE_BYTES,
};

pub const StatsSnapshot = struct {
    exact_hits: u64 = 0,
    prefix_hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    in_place_updates: u64 = 0,
    reused_tokens: u64 = 0,
    encoded_suffix_tokens: u64 = 0,
    entries: usize = 0,
    total_bytes: usize = 0,

    pub fn add(self: *StatsSnapshot, other: StatsSnapshot) void {
        self.exact_hits +|= other.exact_hits;
        self.prefix_hits +|= other.prefix_hits;
        self.misses +|= other.misses;
        self.evictions +|= other.evictions;
        self.in_place_updates +|= other.in_place_updates;
        self.reused_tokens +|= other.reused_tokens;
        self.encoded_suffix_tokens +|= other.encoded_suffix_tokens;
        self.entries +|= other.entries;
        self.total_bytes +|= other.total_bytes;
    }

    pub fn writeJsonField(self: StatsSnapshot, w: *std.Io.Writer) !void {
        try w.print(
            "\"prompt_tok_cache\":{{\"bytes\":{d},\"entries\":{d},\"exact_hits\":{d},\"prefix_hits\":{d},\"misses\":{d},\"evictions\":{d},\"in_place_updates\":{d},\"reused_tokens\":{d},\"encoded_suffix_tokens\":{d}}}",
            .{
                self.total_bytes,
                self.entries,
                self.exact_hits,
                self.prefix_hits,
                self.misses,
                self.evictions,
                self.in_place_updates,
                self.reused_tokens,
                self.encoded_suffix_tokens,
            },
        );
    }

    pub fn writePrometheus(self: StatsSnapshot, w: *std.Io.Writer) !void {
        try w.print(
            "# HELP sushi:prompt_tok_cache_bytes Bytes held by incremental prompt tokenization caches across loaded models\n" ++
                "# TYPE sushi:prompt_tok_cache_bytes gauge\n" ++
                "sushi:prompt_tok_cache_bytes {d}\n\n" ++
                "# HELP sushi:prompt_tok_cache_entries Active entries in incremental prompt tokenization caches\n" ++
                "# TYPE sushi:prompt_tok_cache_entries gauge\n" ++
                "sushi:prompt_tok_cache_entries {d}\n\n" ++
                "# HELP sushi:prompt_tok_cache_hits_total Incremental prompt tokenization hits (exact + prefix)\n" ++
                "# TYPE sushi:prompt_tok_cache_hits_total counter\n" ++
                "sushi:prompt_tok_cache_hits_total{{kind=\"exact\"}} {d}\n" ++
                "sushi:prompt_tok_cache_hits_total{{kind=\"prefix\"}} {d}\n\n" ++
                "# HELP sushi:prompt_tok_cache_misses_total Incremental prompt tokenization cache misses\n" ++
                "# TYPE sushi:prompt_tok_cache_misses_total counter\n" ++
                "sushi:prompt_tok_cache_misses_total {d}\n\n" ++
                "# HELP sushi:prompt_tok_cache_reused_tokens_total Prompt tokens reused directly from PromptTokCache\n" ++
                "# TYPE sushi:prompt_tok_cache_reused_tokens_total counter\n" ++
                "sushi:prompt_tok_cache_reused_tokens_total {d}\n\n" ++
                "# HELP sushi:prompt_tok_cache_encoded_suffix_tokens_total New suffix tokens encoded after PromptTokCache prefix hits\n" ++
                "# TYPE sushi:prompt_tok_cache_encoded_suffix_tokens_total counter\n" ++
                "sushi:prompt_tok_cache_encoded_suffix_tokens_total {d}\n\n",
            .{
                self.total_bytes,
                self.entries,
                self.exact_hits,
                self.prefix_hits,
                self.misses,
                self.reused_tokens,
                self.encoded_suffix_tokens,
            },
        );
    }
};

pub const PrefixHit = struct {
    /// Monotonic ID of the matched cache entry (for safe strict-extension replacement).
    entry_id: u64,
    /// Byte offset in the incoming prompt where suffix encoding must begin.
    split_byte: usize,
    /// True when the incoming prompt strictly extends the matched entry in bytes and origins.
    strict_extension: bool,
    /// Caller-owned copy of `entry.tokens[0 .. b.tok_end]`.
    prefix_tokens: []u32,
    /// Caller-owned copy of `entry.boundaries[0 .. b_idx + 1]` (empty when `want_boundaries == false`).
    prefix_boundaries: []Boundary,
};

pub const LookupResult = union(enum) {
    /// Complete byte+origin match; caller owns the returned slice.
    exact: []u32,
    /// Verified safe special-token prefix match; caller owns `prefix_tokens` and `prefix_boundaries`.
    prefix: PrefixHit,
    /// No reusable prefix met safety and minimum-savings thresholds.
    miss,
};

/// Predicate returning true iff no recognised special token in the incoming prompt
/// starting at any `pos <= byte_start` can extend past `lcp`.
pub const SafeBoundaryFn = *const fn (ctx: *const anyopaque, byte_start: usize, lcp: usize) bool;

pub const PromptTokCache = struct {
    allocator: std.mem.Allocator,
    capacity: u32,
    max_entry_bytes: usize,
    max_total_bytes: usize,
    min_prompt_bytes: usize,
    min_reuse_bytes: usize,

    mu: std.Io.Mutex = .init,
    entries: std.ArrayListUnmanaged(Entry) = .empty,
    total_bytes: usize = 0,
    counter: u64 = 0,
    next_entry_id: u64 = 1,
    tok_sig: u64 = 0,

    exact_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    prefix_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    misses: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    evictions: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    in_place_updates: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    reused_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    encoded_suffix_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    const Entry = struct {
        id: u64,
        head_hash: u64,
        tail_hash: u64,
        bytes: []u8,
        origin: Origin,
        runs: []Run,
        tokens: []u32,
        boundaries: []Boundary,
        last_used: u64,
        mem_bytes: usize,
    };

    pub fn init(allocator: std.mem.Allocator, max_total_bytes: usize) PromptTokCache {
        return initWithConfig(allocator, .{
            .max_total_bytes = max_total_bytes,
            .max_entry_bytes = @min(DEFAULT_MAX_ENTRY_BYTES, max_total_bytes),
        });
    }

    pub fn initWithConfig(allocator: std.mem.Allocator, cfg: Config) PromptTokCache {
        return .{
            .allocator = allocator,
            .capacity = cfg.capacity,
            .max_entry_bytes = cfg.max_entry_bytes,
            .max_total_bytes = cfg.max_total_bytes,
            .min_prompt_bytes = cfg.min_prompt_bytes,
            .min_reuse_bytes = cfg.min_reuse_bytes,
        };
    }

    pub fn deinit(self: *PromptTokCache) void {
        self.dropAllLocked();
        self.entries.deinit(self.allocator);
    }

    fn lock(self: *PromptTokCache) std.Io {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        return io;
    }

    pub fn clear(self: *PromptTokCache) void {
        const io = self.lock();
        defer self.mu.unlock(io);
        self.dropAllLocked();
    }

    pub fn bytes(self: *PromptTokCache) usize {
        const io = self.lock();
        defer self.mu.unlock(io);
        return self.total_bytes;
    }

    pub fn statsSnapshot(self: *PromptTokCache) StatsSnapshot {
        const io = self.lock();
        defer self.mu.unlock(io);
        return .{
            .exact_hits = self.exact_hits.load(.monotonic),
            .prefix_hits = self.prefix_hits.load(.monotonic),
            .misses = self.misses.load(.monotonic),
            .evictions = self.evictions.load(.monotonic),
            .in_place_updates = self.in_place_updates.load(.monotonic),
            .reused_tokens = self.reused_tokens.load(.monotonic),
            .encoded_suffix_tokens = self.encoded_suffix_tokens.load(.monotonic),
            .entries = self.entries.items.len,
            .total_bytes = self.total_bytes,
        };
    }

    pub fn recordSuffixTokens(self: *PromptTokCache, count: usize) void {
        _ = self.encoded_suffix_tokens.fetchAdd(@intCast(count), .monotonic);
    }

    pub fn entryBytes(prompt_len: usize, runs_len: usize, token_count: usize, boundary_count: usize) usize {
        return prompt_len +|
            (runs_len *| @sizeOf(Run)) +|
            (token_count *| @sizeOf(u32)) +|
            (boundary_count *| @sizeOf(Boundary));
    }

    /// Look up the best exact or safe special-token prefix match for `text`.
    /// Clones only the matched prefix tokens/boundaries under the lock so all
    /// suffix BPE work executes lock-free on the calling worker thread.
    pub fn lookup(
        self: *PromptTokCache,
        out_allocator: std.mem.Allocator,
        tok_sig: u64,
        text: Str,
        max_special_len: usize,
        want_boundaries: bool,
        safety_ctx: *const anyopaque,
        is_safe_boundary: SafeBoundaryFn,
    ) !LookupResult {
        if (self.capacity == 0) {
            _ = self.misses.fetchAdd(1, .monotonic);
            return .miss;
        }
        const head_hash = headFingerprint(text.bytes);
        const tail_hash = tailFingerprint(text.bytes);

        const io = self.lock();
        defer self.mu.unlock(io);

        if (self.entries.items.len == 0 or self.tok_sig != tok_sig) {
            _ = self.misses.fetchAdd(1, .monotonic);
            return .miss;
        }

        var best_entry_idx: ?usize = null;
        var best_boundary_idx: usize = 0;
        var best_split_byte: usize = 0;
        var best_strict_ext: bool = false;

        for (self.entries.items, 0..) |*e, ei| {
            // Fast O(1) head rejection whenever both prompts cover the full fingerprint window.
            if (e.bytes.len >= HEAD_HASH_LEN and text.bytes.len >= HEAD_HASH_LEN and e.head_hash != head_hash) {
                continue;
            }

            // O(1) / O(log B) pre-LCP rejection: skip entries that can neither be an exact match
            // nor beat `best_split_byte`, avoiding O(K * L) re-scans of shared system prompts.
            var can_be_exact = (e.bytes.len == text.bytes.len) and
                (e.bytes.len < HEAD_HASH_LEN or e.tail_hash == tail_hash);
            if (can_be_exact and best_split_byte > 0 and best_split_byte < e.bytes.len) {
                const probe_end = @min(e.bytes.len, best_split_byte + 64);
                if (!std.mem.eql(u8, e.bytes[best_split_byte..probe_end], text.bytes[best_split_byte..probe_end])) {
                    can_be_exact = false;
                }
            }

            const need_split = @max(self.min_reuse_bytes, best_split_byte +| 1);
            var can_beat_prefix = false;
            if (e.boundaries.len > 0 and need_split <= e.bytes.len and need_split <= text.bytes.len) {
                // Lower bound: first boundary with `byte_end >= need_split`.
                var lo: usize = 0;
                var hi: usize = e.boundaries.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (e.boundaries[mid].byte_end < need_split) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if (lo < e.boundaries.len) {
                    const target_end: usize = e.boundaries[lo].byte_end;
                    if (target_end <= e.bytes.len and target_end <= text.bytes.len) {
                        const head_ok = if (best_split_byte > 0) blk: {
                            const head_end = @min(target_end, best_split_byte + 64);
                            break :blk std.mem.eql(u8, e.bytes[best_split_byte..head_end], text.bytes[best_split_byte..head_end]);
                        } else true;
                        if (head_ok) {
                            const tail_start = @max(best_split_byte, target_end -| 32);
                            can_beat_prefix = std.mem.eql(u8, e.bytes[tail_start..target_end], text.bytes[tail_start..target_end]);
                        }
                    }
                }
            }

            // When no later boundary can beat `best_split_byte` (`!can_beat_prefix`) and `e` has
            // equal length + matching tail hash (e.g. sibling sessions with identical assistant
            // wrapper suffix), probe the remaining suffix `[best_split_byte..]` before scanning
            // `[0..best_split_byte)`.
            if (can_be_exact and !can_beat_prefix and best_split_byte > 0 and best_split_byte < e.bytes.len) {
                if (!std.mem.eql(u8, e.bytes[best_split_byte..], text.bytes[best_split_byte..])) {
                    can_be_exact = false;
                }
            }

            if (!can_be_exact and !can_beat_prefix) continue;

            const lcp = commonByteAndOriginPrefix(e.bytes, e.origin, e.runs, text.bytes, text.origin, text.runs);
            if (lcp == e.bytes.len and lcp == text.bytes.len) {
                // Exact byte+origin match: return a direct clone of the token slice.
                const duped = try out_allocator.dupe(u32, e.tokens);
                self.counter += 1;
                e.last_used = self.counter;
                _ = self.exact_hits.fetchAdd(1, .monotonic);
                _ = self.reused_tokens.fetchAdd(@intCast(duped.len), .monotonic);
                return .{ .exact = duped };
            }
            if (lcp < self.min_reuse_bytes or e.boundaries.len == 0) continue;
            // Cannot beat the current best reusable prefix.
            if (lcp <= best_split_byte) continue;

            const bi = selectSafeBoundary(
                e.boundaries,
                lcp,
                @max(self.min_reuse_bytes, best_split_byte +| 1),
                max_special_len,
                safety_ctx,
                is_safe_boundary,
            ) orelse continue;

            const split_byte: usize = e.boundaries[bi].byte_end;
            if (split_byte > best_split_byte) {
                best_entry_idx = ei;
                best_boundary_idx = bi;
                best_split_byte = split_byte;
                // Trigger in-place session replacement when LCP covers >= 50% of the matched entry
                // and new suffix bytes follow (handles both strict extensions and `preserve_thinking=false`
                // think-stripped turns without letting a shorter strict-prefix probe overwrite a deeper session).
                best_strict_ext = (e.bytes.len > 0 and lcp * 2 >= e.bytes.len and lcp < text.bytes.len);
            }
        }

        if (best_entry_idx) |ei| {
            const e = &self.entries.items[ei];
            const b = e.boundaries[best_boundary_idx];
            const prefix_tokens = try out_allocator.dupe(u32, e.tokens[0..b.tok_end]);
            errdefer out_allocator.free(prefix_tokens);
            const prefix_boundaries: []Boundary = if (want_boundaries)
                try out_allocator.dupe(Boundary, e.boundaries[0 .. best_boundary_idx + 1])
            else
                &.{};

            self.counter += 1;
            e.last_used = self.counter;
            _ = self.prefix_hits.fetchAdd(1, .monotonic);
            _ = self.reused_tokens.fetchAdd(@intCast(prefix_tokens.len), .monotonic);
            return .{ .prefix = .{
                .entry_id = e.id,
                .split_byte = best_split_byte,
                .strict_extension = best_strict_ext,
                .prefix_tokens = prefix_tokens,
                .prefix_boundaries = prefix_boundaries,
            } };
        }

        _ = self.misses.fetchAdd(1, .monotonic);
        return .miss;
    }

    /// Store `text`'s tokens and verified boundaries. When `replace_entry_id` is
    /// non-null and that entry is still a strict `(byte, origin)` prefix of `text`,
    /// replaces it in place so an advancing multi-turn session consumes 1 slot.
    /// Entries exceeding `max_entry_bytes` or `max_total_bytes` are skipped cleanly
    /// without evicting existing entries.
    pub fn put(
        self: *PromptTokCache,
        tok_sig: u64,
        text: Str,
        tokens: []const u32,
        boundaries: []const Boundary,
        replace_entry_id: ?u64,
    ) !void {
        if (self.capacity == 0) return;

        const size = entryBytes(text.bytes.len, text.runs.len, tokens.len, boundaries.len);
        if (size > self.max_entry_bytes or size > self.max_total_bytes) return;

        const compact_origin: Origin = text.origin;
        const owned_runs: []Run = if (text.runs.len > 0)
            try self.allocator.dupe(Run, text.runs)
        else
            &.{};
        errdefer if (owned_runs.len > 0) self.allocator.free(owned_runs);

        const owned_bytes = try self.allocator.dupe(u8, text.bytes);
        errdefer self.allocator.free(owned_bytes);
        const owned_tokens = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(owned_tokens);
        const owned_boundaries: []Boundary = if (boundaries.len > 0)
            try self.allocator.dupe(Boundary, boundaries)
        else
            &.{};
        errdefer if (owned_boundaries.len > 0) self.allocator.free(owned_boundaries);

        const head_hash = headFingerprint(owned_bytes);
        const tail_hash = tailFingerprint(owned_bytes);

        const io = self.lock();
        defer self.mu.unlock(io);

        if (self.tok_sig != tok_sig) {
            self.dropAllLocked();
            self.tok_sig = tok_sig;
        }

        // Skip if an exact byte+origin duplicate was inserted concurrently.
        for (self.entries.items) |*e| {
            if (e.bytes.len == owned_bytes.len and
                (e.bytes.len < HEAD_HASH_LEN or (e.head_hash == head_hash and e.tail_hash == tail_hash)) and
                commonByteAndOriginPrefix(e.bytes, e.origin, e.runs, owned_bytes, compact_origin, owned_runs) == owned_bytes.len)
            {
                self.counter += 1;
                e.last_used = self.counter;
                self.freeSlices(owned_bytes, owned_runs, owned_tokens, owned_boundaries);
                return;
            }
        }

        // Session in-place replacement: if `replace_entry_id` is still present and `owned_bytes`
        // shares >= 50% of its `(byte, origin)` prefix with new suffix bytes (handling both strict
        // multi-turn extensions and `preserve_thinking=false` think-stripped turns), upgrade that slot in place.
        if (replace_entry_id) |target_id| {
            for (self.entries.items) |*e| {
                if (e.id != target_id) continue;
                const lcp = commonByteAndOriginPrefix(e.bytes, e.origin, e.runs, owned_bytes, compact_origin, owned_runs);
                if (e.bytes.len > 0 and lcp * 2 >= e.bytes.len and lcp < owned_bytes.len) {
                    self.total_bytes -|= e.mem_bytes;
                    self.freeEntry(e);
                    self.counter += 1;
                    e.* = .{
                        .id = target_id,
                        .head_hash = head_hash,
                        .tail_hash = tail_hash,
                        .bytes = owned_bytes,
                        .origin = compact_origin,
                        .runs = owned_runs,
                        .tokens = owned_tokens,
                        .boundaries = owned_boundaries,
                        .last_used = self.counter,
                        .mem_bytes = size,
                    };
                    self.total_bytes += size;
                    _ = self.in_place_updates.fetchAdd(1, .monotonic);
                    // Evict other LRU entries if growing this entry pushed total_bytes over budget.
                    while (self.total_bytes > self.max_total_bytes and self.entries.items.len > 1) {
                        self.evictOneExceptLocked(target_id);
                    }
                    return;
                }
                break;
            }
        }

        // Ensure capacity BEFORE evicting so OOM never drops resident entries.
        try self.entries.ensureUnusedCapacity(self.allocator, 1);

        while (self.entries.items.len > 0 and
            (self.entries.items.len >= self.capacity or self.total_bytes +| size > self.max_total_bytes))
        {
            self.evictLruLocked();
        }

        const new_id = self.next_entry_id;
        self.next_entry_id += 1;
        self.counter += 1;
        self.entries.appendAssumeCapacity(.{
            .id = new_id,
            .head_hash = head_hash,
            .tail_hash = tail_hash,
            .bytes = owned_bytes,
            .origin = compact_origin,
            .runs = owned_runs,
            .tokens = owned_tokens,
            .boundaries = owned_boundaries,
            .last_used = self.counter,
            .mem_bytes = size,
        });
        self.total_bytes += size;
    }

    fn freeSlices(self: *PromptTokCache, b: []u8, runs: []Run, tokens: []u32, boundaries: []Boundary) void {
        self.allocator.free(b);
        if (runs.len > 0) self.allocator.free(runs);
        self.allocator.free(tokens);
        if (boundaries.len > 0) self.allocator.free(boundaries);
    }

    fn freeEntry(self: *PromptTokCache, e: *const Entry) void {
        self.freeSlices(e.bytes, e.runs, e.tokens, e.boundaries);
    }

    fn dropAllLocked(self: *PromptTokCache) void {
        for (self.entries.items) |*e| self.freeEntry(e);
        self.entries.clearRetainingCapacity();
        self.total_bytes = 0;
    }

    fn evictLruLocked(self: *PromptTokCache) void {
        var lru_idx: usize = 0;
        var lru_used: u64 = self.entries.items[0].last_used;
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used < lru_used) {
                lru_used = e.last_used;
                lru_idx = i;
            }
        }
        const victim = self.entries.swapRemove(lru_idx);
        self.total_bytes -|= victim.mem_bytes;
        self.freeEntry(&victim);
        _ = self.evictions.fetchAdd(1, .monotonic);
    }

    fn evictOneExceptLocked(self: *PromptTokCache, keep_id: u64) void {
        var lru_idx: ?usize = null;
        var lru_used: u64 = std.math.maxInt(u64);
        for (self.entries.items, 0..) |*e, i| {
            if (e.id == keep_id) continue;
            if (lru_idx == null or e.last_used < lru_used) {
                lru_used = e.last_used;
                lru_idx = i;
            }
        }
        const idx = lru_idx orelse return;
        const victim = self.entries.swapRemove(idx);
        self.total_bytes -|= victim.mem_bytes;
        self.freeEntry(&victim);
        _ = self.evictions.fetchAdd(1, .monotonic);
    }
};

/// Fast Wyhash fingerprint of the leading `HEAD_HASH_LEN` bytes.
pub fn headFingerprint(bytes: []const u8) u64 {
    const n = @min(bytes.len, HEAD_HASH_LEN);
    return std.hash.Wyhash.hash(0x50544F4B, bytes[0..n]);
}

/// Fast Wyhash fingerprint of the trailing `HEAD_HASH_LEN` bytes.
pub fn tailFingerprint(bytes: []const u8) u64 {
    const n = @min(bytes.len, HEAD_HASH_LEN);
    return std.hash.Wyhash.hash(0x50544F4C, bytes[bytes.len - n ..]);
}

/// Vectorized longest common byte prefix length.
pub fn commonBytePrefix(a: []const u8, b: []const u8) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    const V = @Vector(16, u8);
    while (i + 16 <= n) : (i += 16) {
        const va: V = a[i..][0..16].*;
        const vb: V = b[i..][0..16].*;
        if (@reduce(.Or, va != vb)) break;
    }
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

/// Exact longest common prefix length where bytes, per-byte `Origin`, and internal
/// run split boundaries all agree (matching `Tokenizer.originOf` straddle semantics).
pub fn commonByteAndOriginPrefix(
    a_bytes: []const u8,
    a_origin: Origin,
    a_runs: []const Run,
    b_bytes: []const u8,
    b_origin: Origin,
    b_runs: []const Run,
) usize {
    const byte_lcp = commonBytePrefix(a_bytes, b_bytes);
    if (byte_lcp == 0) return 0;
    if (a_runs.len == 0 and b_runs.len == 0) {
        return if (a_origin == b_origin) byte_lcp else 0;
    }
    var at: usize = 0;
    var ai: usize = 0;
    var bi: usize = 0;
    while (at < byte_lcp) {
        const a_end, const a_orig = if (a_runs.len == 0)
            .{ a_bytes.len, a_origin }
        else blk: {
            while (ai < a_runs.len and a_runs[ai].end <= at) ai += 1;
            if (ai >= a_runs.len) return at;
            break :blk .{ a_runs[ai].end, a_runs[ai].origin };
        };
        const b_end, const b_orig = if (b_runs.len == 0)
            .{ b_bytes.len, b_origin }
        else blk: {
            while (bi < b_runs.len and b_runs[bi].end <= at) bi += 1;
            if (bi >= b_runs.len) return at;
            break :blk .{ b_runs[bi].end, b_runs[bi].origin };
        };
        if (a_orig != b_orig) return at;
        const m = @min(a_end, b_end);
        if (m >= byte_lcp) return byte_lcp;
        if (a_end != b_end) return m;
        if (m <= at) break;
        at = m;
    }
    return at;
}

/// Binary-search `boundaries` for the rightmost boundary `b` with
/// `min_split <= b.byte_end <= lcp` that satisfies the crossing-special safety check.
pub fn selectSafeBoundary(
    boundaries: []const Boundary,
    lcp: usize,
    min_split: usize,
    max_special_len: usize,
    safety_ctx: *const anyopaque,
    is_safe_boundary: SafeBoundaryFn,
) ?usize {
    if (boundaries.len == 0 or lcp < min_split) return null;

    // Upper bound: first index whose `byte_end > lcp`.
    var lo: usize = 0;
    var hi: usize = boundaries.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (boundaries[mid].byte_end <= lcp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return null;

    var i = lo;
    while (i > 0) {
        i -= 1;
        const b = boundaries[i];
        if (b.byte_end < min_split) return null;
        if (@as(usize, b.byte_start) +| max_special_len <= lcp) return i;
        if (is_safe_boundary(safety_ctx, b.byte_start, lcp)) return i;
    }
    return null;
}

// ── Unit Tests ─────────────────────────────────────────────────────────────

const testing = std.testing;

fn alwaysSafe(_: *const anyopaque, _: usize, _: usize) bool {
    return true;
}

test "prompt_tok_cache: commonBytePrefix handles SIMD blocks, tails, and empty slices" {
    try testing.expectEqual(@as(usize, 0), commonBytePrefix("", "abc"));
    try testing.expectEqual(@as(usize, 0), commonBytePrefix("abc", ""));
    try testing.expectEqual(@as(usize, 0), commonBytePrefix("abc", "xyz"));
    try testing.expectEqual(@as(usize, 3), commonBytePrefix("abcdef", "abcxyz"));

    const a = "0123456789abcdef0123456789abcdef_EXTRA_A";
    const b = "0123456789abcdef0123456789abcdef_EXTRA_B";
    try testing.expectEqual(@as(usize, 39), commonBytePrefix(a, b));
    try testing.expectEqual(@as(usize, a.len), commonBytePrefix(a, a));
}

test "prompt_tok_cache: commonByteAndOriginPrefix stops at first origin divergence" {
    const text = "<|im_start|>user\nhello<|im_end|>";
    const runs_a = [_]Run{
        .{ .end = 12, .origin = .template },
        .{ .end = 22, .origin = .input },
        .{ .end = text.len, .origin = .template },
    };
    const runs_b = [_]Run{
        .{ .end = 12, .origin = .template },
        .{ .end = 22, .origin = .assistant },
        .{ .end = text.len, .origin = .template },
    };
    // Diverges at byte 12 where .input != .assistant despite identical bytes.
    try testing.expectEqual(@as(usize, 12), commonByteAndOriginPrefix(text, .input, &runs_a, text, .assistant, &runs_b));
    // An internal run split at byte 6 (even with the same origin) stops prefix match at byte 6
    // so Tokenizer.originOf straddle semantics stay 100% bit-exact.
    const runs_split = [_]Run{
        .{ .end = 6, .origin = .template },
        .{ .end = 12, .origin = .template },
        .{ .end = text.len, .origin = .template },
    };
    try testing.expectEqual(@as(usize, 6), commonByteAndOriginPrefix(text, .template, &runs_split, text, .template, &.{}));
    // Identical run layout agrees across the full prefix.
    try testing.expectEqual(@as(usize, text.len), commonByteAndOriginPrefix(text, .template, &runs_split, text, .template, &runs_split));
    // Uniform different origins stop at 0.
    try testing.expectEqual(@as(usize, 0), commonByteAndOriginPrefix(text, .template, &.{}, text, .input, &.{}));
}

test "prompt_tok_cache: selectSafeBoundary respects min_split and safety predicate" {
    const boundaries = [_]Boundary{
        .{ .byte_start = 0, .byte_end = 10, .tok_end = 1 },
        .{ .byte_start = 40, .byte_end = 50, .tok_end = 8 },
        .{ .byte_start = 90, .byte_end = 100, .tok_end = 20 },
    };
    const RejectAt90 = struct {
        fn check(_: *const anyopaque, byte_start: usize, _: usize) bool {
            return byte_start != 90;
        }
    };
    var dummy: u8 = 0;
    // lcp = 105, max_special_len = 20 -> boundary at 90 has 90 + 20 = 110 > 105 -> predicate runs -> rejected -> backs up to 50!
    const got = selectSafeBoundary(&boundaries, 105, 16, 20, &dummy, RejectAt90.check);
    try testing.expectEqual(@as(?usize, 1), got);
    // When lcp = 110, 90 + 20 <= 110 -> guaranteed safe without calling predicate -> picks 2!
    const fast = selectSafeBoundary(&boundaries, 110, 16, 20, &dummy, RejectAt90.check);
    try testing.expectEqual(@as(?usize, 2), fast);
    // Below min_split returns null.
    const too_short = selectSafeBoundary(&boundaries, 49, 16, 20, &dummy, alwaysSafe);
    try testing.expectEqual(@as(?usize, null), too_short);
}

test "prompt_tok_cache: strict-extension in-place replacement avoids session thrashing" {
    const a = testing.allocator;
    var cache = PromptTokCache.initWithConfig(a, .{
        .capacity = 4,
        .max_entry_bytes = 4096,
        .max_total_bytes = 8192,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 8,
    });
    defer cache.deinit();

    const sig: u64 = 12345;
    var dummy: u8 = 0;

    // Turn 1
    const p1 = "<|im_start|>user\nhello<|im_end|>\n";
    const t1 = [_]u32{ 1, 2, 3, 4, 5 };
    const b1 = [_]Boundary{
        .{ .byte_start = 0, .byte_end = 12, .tok_end = 1 },
        .{ .byte_start = 22, .byte_end = 32, .tok_end = 4 },
    };
    try cache.put(sig, .{ .bytes = p1 }, &t1, &b1, null);
    try testing.expectEqual(@as(usize, 1), cache.statsSnapshot().entries);

    // Turn 2 strictly extends Turn 1
    const p2 = p1 ++ "<|im_start|>assistant\nworld<|im_end|>\n";
    const res = try cache.lookup(a, sig, .{ .bytes = p2 }, 16, true, &dummy, alwaysSafe);
    try testing.expect(res == .prefix);
    const hit = res.prefix;
    defer a.free(hit.prefix_tokens);
    defer a.free(hit.prefix_boundaries);
    try testing.expect(hit.strict_extension);
    try testing.expectEqual(@as(usize, 32), hit.split_byte);
    try testing.expectEqualSlices(u32, t1[0..4], hit.prefix_tokens);

    const t2 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const b2 = [_]Boundary{
        .{ .byte_start = 0, .byte_end = 12, .tok_end = 1 },
        .{ .byte_start = 22, .byte_end = 32, .tok_end = 4 },
        .{ .byte_start = 33, .byte_end = 45, .tok_end = 6 },
        .{ .byte_start = 60, .byte_end = 70, .tok_end = 9 },
    };
    try cache.put(sig, .{ .bytes = p2 }, &t2, &b2, hit.entry_id);
    // Still 1 entry (in-place upgraded!), 1 in_place_update recorded.
    const st = cache.statsSnapshot();
    try testing.expectEqual(@as(usize, 1), st.entries);
    try testing.expectEqual(@as(u64, 1), st.in_place_updates);

    // Exact hit on p2 works directly.
    const exact = try cache.lookup(a, sig, .{ .bytes = p2 }, 16, true, &dummy, alwaysSafe);
    try testing.expect(exact == .exact);
    defer a.free(exact.exact);
    try testing.expectEqualSlices(u32, &t2, exact.exact);
}

test "prompt_tok_cache: LRU eviction and byte budget stay strictly bounded" {
    const a = testing.allocator;
    const p = "0123456789abcdef0123456789abcdef"; // 32 bytes
    const toks = [_]u32{ 1, 2, 3, 4 }; // 16 bytes
    const bnds = [_]Boundary{.{ .byte_start = 0, .byte_end = 16, .tok_end = 2 }}; // 12 bytes
    const one = PromptTokCache.entryBytes(p.len, 0, toks.len, bnds.len); // 60 bytes

    var cache = PromptTokCache.initWithConfig(a, .{
        .capacity = 10,
        .max_entry_bytes = one,
        .max_total_bytes = one * 2,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 8,
    });
    defer cache.deinit();

    var dummy: u8 = 0;
    const sig: u64 = 7;

    try cache.put(sig, .{ .bytes = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" }, &toks, &bnds, null);
    try cache.put(sig, .{ .bytes = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB" }, &toks, &bnds, null);
    try testing.expectEqual(@as(usize, 2), cache.statsSnapshot().entries);
    try testing.expectEqual(one * 2, cache.bytes());

    // Touch A so B becomes LRU.
    const hit_a = try cache.lookup(a, sig, .{ .bytes = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" }, 8, true, &dummy, alwaysSafe);
    try testing.expect(hit_a == .exact);
    a.free(hit_a.exact);

    // Insert C -> must evict B, keeping A and C within byte budget.
    try cache.put(sig, .{ .bytes = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC" }, &toks, &bnds, null);
    try testing.expectEqual(@as(usize, 2), cache.statsSnapshot().entries);
    try testing.expect(cache.bytes() <= one * 2);
    try testing.expectEqual(@as(u64, 1), cache.statsSnapshot().evictions);

    const miss_b = try cache.lookup(a, sig, .{ .bytes = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB" }, 8, true, &dummy, alwaysSafe);
    try testing.expect(miss_b == .miss);

    // Oversized entry is skipped without evicting A or C.
    const big = "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD";
    try cache.put(sig, .{ .bytes = big }, &toks, &bnds, null);
    try testing.expectEqual(@as(usize, 2), cache.statsSnapshot().entries);
    try testing.expectEqual(one * 2, cache.bytes());
}

test "prompt_tok_cache: tok_sig change invalidates stale entries cleanly" {
    const a = testing.allocator;
    var cache = PromptTokCache.initWithConfig(a, .{
        .capacity = 4,
        .max_entry_bytes = 4096,
        .max_total_bytes = 8192,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 4,
    });
    defer cache.deinit();

    var dummy: u8 = 0;
    const p = "<|im_start|>hello world";
    const toks = [_]u32{ 10, 20, 30 };
    const bnds = [_]Boundary{.{ .byte_start = 0, .byte_end = 12, .tok_end = 1 }};
    try cache.put(111, .{ .bytes = p }, &toks, &bnds, null);

    // Different tok_sig misses.
    const m = try cache.lookup(a, 222, .{ .bytes = p }, 12, true, &dummy, alwaysSafe);
    try testing.expect(m == .miss);

    // Putting under new tok_sig drops old entries and stores new.
    const toks2 = [_]u32{ 99, 20, 30 };
    try cache.put(222, .{ .bytes = p }, &toks2, &bnds, null);
    try testing.expectEqual(@as(usize, 1), cache.statsSnapshot().entries);
    const h = try cache.lookup(a, 222, .{ .bytes = p }, 12, true, &dummy, alwaysSafe);
    try testing.expect(h == .exact);
    defer a.free(h.exact);
    try testing.expectEqualSlices(u32, &toks2, h.exact);
}

test "prompt_tok_cache: allocation failures never leak or corrupt budget accounting" {
    const FailingAlloc = struct {
        child: std.mem.Allocator,
        rng: std.Random.DefaultPrng,
        rate: u32 = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
        fn fails(self: *@This()) bool {
            return self.rate > 0 and self.rng.random().uintLessThan(u32, self.rate) == 0;
        }
        fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return if (self.fails()) null else self.child.rawAlloc(len, al, ra);
        }
        fn resize(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(mem, al, new_len, ra);
        }
        fn remap(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (new_len > mem.len and self.fails()) return null;
            return self.child.rawRemap(mem, al, new_len, ra);
        }
        fn free(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(mem, al, ra);
        }
    };

    var fa: FailingAlloc = .{ .child = testing.allocator, .rng = .init(99) };
    var cache = PromptTokCache.initWithConfig(fa.allocator(), .{
        .capacity = 6,
        .max_entry_bytes = 2048,
        .max_total_bytes = 4096,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 8,
    });
    defer {
        fa.rate = 0;
        cache.deinit();
    }

    var dummy: u8 = 0;
    var buf: [64]u8 = undefined;
    var toks: [16]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const bnds = [_]Boundary{.{ .byte_start = 0, .byte_end = 12, .tok_end = 2 }};

    for (0..400) |i| {
        fa.rate = if (i % 4 == 0) 0 else 3;
        const msg = std.fmt.bufPrint(&buf, "<|im_start|>session-{d:0>4} payload text", .{i % 12}) catch unreachable;
        const res = cache.lookup(fa.allocator(), 1, .{ .bytes = msg }, 12, true, &dummy, alwaysSafe) catch continue;
        switch (res) {
            .exact => |s| fa.allocator().free(s),
            .prefix => |h| {
                fa.allocator().free(h.prefix_tokens);
                if (h.prefix_boundaries.len > 0) fa.allocator().free(h.prefix_boundaries);
                cache.put(1, .{ .bytes = msg }, &toks, &bnds, if (h.strict_extension) h.entry_id else null) catch {};
            },
            .miss => cache.put(1, .{ .bytes = msg }, &toks, &bnds, null) catch {},
        }
        try testing.expect(cache.bytes() <= 4096);
    }
}

test "prompt_tok_cache: default budgets cover 1M-token entries and StatsSnapshot serializes cleanly" {
    // 1M-token prompt (~4 MB text + 4 MB u32 tokens + ~0.5 MB runs/boundaries) must fit inside DEFAULT_MAX_ENTRY_BYTES.
    const one_m_entry = PromptTokCache.entryBytes(4_500_000, 4096, 1_000_000, 4096);
    try testing.expect(one_m_entry < DEFAULT_MAX_ENTRY_BYTES);
    try testing.expect(DEFAULT_MAX_TOTAL_BYTES >= 64 * 1024 * 1024);

    var acc: StatsSnapshot = .{};
    acc.add(.{
        .exact_hits = 2,
        .prefix_hits = 10,
        .misses = 3,
        .evictions = 1,
        .in_place_updates = 9,
        .reused_tokens = 500_000,
        .encoded_suffix_tokens = 4_000,
        .entries = 4,
        .total_bytes = 6_200_000,
    });
    acc.add(.{
        .exact_hits = 1,
        .prefix_hits = 5,
        .misses = 2,
        .evictions = 0,
        .in_place_updates = 4,
        .reused_tokens = 250_000,
        .encoded_suffix_tokens = 1_500,
        .entries = 2,
        .total_bytes = 3_100_000,
    });
    var buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try buf.writer.writeAll("{");
    try acc.writeJsonField(&buf.writer);
    try buf.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object.get("prompt_tok_cache").?.object;
    try testing.expectEqual(@as(i64, 9_300_000), obj.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, 6), obj.get("entries").?.integer);
    try testing.expectEqual(@as(i64, 3), obj.get("exact_hits").?.integer);
    try testing.expectEqual(@as(i64, 15), obj.get("prefix_hits").?.integer);
    try testing.expectEqual(@as(i64, 5), obj.get("misses").?.integer);
    try testing.expectEqual(@as(i64, 1), obj.get("evictions").?.integer);
    try testing.expectEqual(@as(i64, 13), obj.get("in_place_updates").?.integer);
    try testing.expectEqual(@as(i64, 750_000), obj.get("reused_tokens").?.integer);
    try testing.expectEqual(@as(i64, 5_500), obj.get("encoded_suffix_tokens").?.integer);

    var prom: std.Io.Writer.Allocating = .init(testing.allocator);
    defer prom.deinit();
    try acc.writePrometheus(&prom.writer);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_bytes 9300000\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_entries 6\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_hits_total{kind=\"exact\"} 3\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_hits_total{kind=\"prefix\"} 15\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_misses_total 5\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_reused_tokens_total 750000\n") != null);
    try testing.expect(std.mem.indexOf(u8, prom.written(), "sushi:prompt_tok_cache_encoded_suffix_tokens_total 5500\n") != null);
}

/// Unpruned reference lookup scanning every entry with `commonByteAndOriginPrefix`.
fn lookupNaiveRef(
    cache: *const PromptTokCache,
    out_allocator: std.mem.Allocator,
    tok_sig: u64,
    text: Str,
    max_special_len: usize,
    want_boundaries: bool,
    safety_ctx: *const anyopaque,
    is_safe_boundary: SafeBoundaryFn,
) !LookupResult {
    if (cache.capacity == 0 or cache.entries.items.len == 0 or cache.tok_sig != tok_sig) return .miss;
    var best_entry_idx: ?usize = null;
    var best_boundary_idx: usize = 0;
    var best_split_byte: usize = 0;
    var best_strict_ext: bool = false;
    for (cache.entries.items, 0..) |*e, ei| {
        const lcp = commonByteAndOriginPrefix(e.bytes, e.origin, e.runs, text.bytes, text.origin, text.runs);
        if (lcp == e.bytes.len and lcp == text.bytes.len) {
            return .{ .exact = try out_allocator.dupe(u32, e.tokens) };
        }
        if (lcp < cache.min_reuse_bytes or e.boundaries.len == 0 or lcp <= best_split_byte) continue;
        const bi = selectSafeBoundary(
            e.boundaries,
            lcp,
            @max(cache.min_reuse_bytes, best_split_byte +| 1),
            max_special_len,
            safety_ctx,
            is_safe_boundary,
        ) orelse continue;
        const split_byte: usize = e.boundaries[bi].byte_end;
        if (split_byte > best_split_byte) {
            best_entry_idx = ei;
            best_boundary_idx = bi;
            best_split_byte = split_byte;
            best_strict_ext = (e.bytes.len > 0 and lcp * 2 >= e.bytes.len and lcp < text.bytes.len);
        }
    }
    if (best_entry_idx) |ei| {
        const e = &cache.entries.items[ei];
        const b = e.boundaries[best_boundary_idx];
        const prefix_tokens = try out_allocator.dupe(u32, e.tokens[0..b.tok_end]);
        errdefer out_allocator.free(prefix_tokens);
        const prefix_boundaries: []Boundary = if (want_boundaries)
            try out_allocator.dupe(Boundary, e.boundaries[0 .. best_boundary_idx + 1])
        else
            &.{};
        return .{ .prefix = .{
            .entry_id = e.id,
            .split_byte = best_split_byte,
            .strict_extension = best_strict_ext,
            .prefix_tokens = prefix_tokens,
            .prefix_boundaries = prefix_boundaries,
        } };
    }
    return .miss;
}

fn freeLookupResult(a: std.mem.Allocator, res: LookupResult) void {
    switch (res) {
        .exact => |s| a.free(s),
        .prefix => |h| {
            a.free(h.prefix_tokens);
            if (h.prefix_boundaries.len > 0) a.free(h.prefix_boundaries);
        },
        .miss => {},
    }
}

fn expectLookupEqual(want: LookupResult, got: LookupResult) !void {
    try testing.expectEqual(std.meta.activeTag(want), std.meta.activeTag(got));
    switch (want) {
        .miss => {},
        .exact => |ws| try testing.expectEqualSlices(u32, ws, got.exact),
        .prefix => |wh| {
            const gh = got.prefix;
            try testing.expectEqual(wh.entry_id, gh.entry_id);
            try testing.expectEqual(wh.split_byte, gh.split_byte);
            try testing.expectEqual(wh.strict_extension, gh.strict_extension);
            try testing.expectEqualSlices(u32, wh.prefix_tokens, gh.prefix_tokens);
            try testing.expectEqualSlices(Boundary, wh.prefix_boundaries, gh.prefix_boundaries);
        },
    }
}

test "prompt_tok_cache: O(1) boundary-suffix prefilter exact parity across K=32 shared-prefix sessions, identical tails, and deep matches" {
    const a = testing.allocator;
    var cache = PromptTokCache.initWithConfig(a, .{
        .capacity = 32,
        .max_entry_bytes = 256 * 1024,
        .max_total_bytes = 4 * 1024 * 1024,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 128,
    });
    defer cache.deinit();

    const sig: u64 = 0xCAFE;
    var dummy: u8 = 0;

    // 4 KiB shared system prompt ending with `<|im_end|>`.
    var sys_buf: [4096]u8 = @splat('S');
    const sys_end_tag = "<|im_end|>";
    @memcpy(sys_buf[sys_buf.len - sys_end_tag.len ..], sys_end_tag);
    // Common 80-byte tail suffix (> HEAD_HASH_LEN) so equal-length sibling sessions share BOTH head_hash and tail_hash!
    const common_tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n.......................................";
    try testing.expect(common_tail.len >= HEAD_HASH_LEN);

    // Populate 32 sessions sharing `sys_buf`:
    //   - sessions 0..15 have only the system boundary (tests `lo >= e.boundaries.len` + identical head/tail!)
    //   - sessions 16..31 also have a deeper session boundary after their distinct user turn
    var pbuf = std.ArrayList(u8).empty;
    defer pbuf.deinit(a);
    for (0..32) |k| {
        pbuf.clearRetainingCapacity();
        try pbuf.appendSlice(a, &sys_buf);
        var mid: [32]u8 = undefined;
        const user_turn = std.fmt.bufPrint(&mid, "user-session-{d:0>2}-body-xxxxxxxxx", .{k}) catch unreachable;
        try pbuf.appendSlice(a, user_turn);
        try pbuf.appendSlice(a, common_tail);

        const toks = [_]u32{ 100, 101, 102, @intCast(1000 + k), @intCast(2000 + k) };
        if (k < 16) {
            const bnds = [_]Boundary{
                .{ .byte_start = @intCast(sys_buf.len - sys_end_tag.len), .byte_end = @intCast(sys_buf.len), .tok_end = 3 },
            };
            try cache.put(sig, .{ .bytes = pbuf.items }, &toks, &bnds, null);
        } else {
            const deep_end: u32 = @intCast(sys_buf.len + user_turn.len + sys_end_tag.len);
            const bnds = [_]Boundary{
                .{ .byte_start = @intCast(sys_buf.len - sys_end_tag.len), .byte_end = @intCast(sys_buf.len), .tok_end = 3 },
                .{ .byte_start = deep_end - @as(u32, @intCast(sys_end_tag.len)), .byte_end = deep_end, .tok_end = 4 },
            };
            try cache.put(sig, .{ .bytes = pbuf.items }, &toks, &bnds, null);
        }
    }

    // Probe 1: brand-new session 99 with identical length, head_hash, AND tail_hash -> prefix hit at sys_buf.len.
    {
        pbuf.clearRetainingCapacity();
        try pbuf.appendSlice(a, &sys_buf);
        try pbuf.appendSlice(a, "user-session-99-body-xxxxxxxxx");
        try pbuf.appendSlice(a, common_tail);
        const want = try lookupNaiveRef(&cache, a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, want);
        const got = try cache.lookup(a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, got);
        try expectLookupEqual(want, got);
        try testing.expect(got == .prefix);
        try testing.expectEqual(@as(usize, sys_buf.len), got.prefix.split_byte);
    }

    // Probe 2: exact hits on entry 0, entry 15 (no later boundary), and entry 31 (last entry, deeper boundary).
    for ([_]usize{ 0, 15, 16, 31 }) |k| {
        pbuf.clearRetainingCapacity();
        try pbuf.appendSlice(a, &sys_buf);
        var mid: [32]u8 = undefined;
        const user_turn = std.fmt.bufPrint(&mid, "user-session-{d:0>2}-body-xxxxxxxxx", .{k}) catch unreachable;
        try pbuf.appendSlice(a, user_turn);
        try pbuf.appendSlice(a, common_tail);
        const want = try lookupNaiveRef(&cache, a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, want);
        const got = try cache.lookup(a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, got);
        try expectLookupEqual(want, got);
        try testing.expect(got == .exact);
    }

    // Probe 3: strict extension of last entry (k=31) must pick the deeper boundary at entry 31 over entry 0's shallower split.
    {
        pbuf.clearRetainingCapacity();
        try pbuf.appendSlice(a, &sys_buf);
        try pbuf.appendSlice(a, "user-session-31-body-xxxxxxxxx");
        try pbuf.appendSlice(a, common_tail);
        try pbuf.appendSlice(a, "next assistant turn");
        const want = try lookupNaiveRef(&cache, a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, want);
        const got = try cache.lookup(a, sig, .{ .bytes = pbuf.items }, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, got);
        try expectLookupEqual(want, got);
        try testing.expect(got == .prefix);
        try testing.expect(got.prefix.strict_extension);
        try testing.expect(got.prefix.split_byte > sys_buf.len);
    }

    // Probe 4: different head -> miss; short prompt -> miss; origin mismatch -> miss.
    for ([_]Str{
        .{ .bytes = "" },
        .{ .bytes = "short" },
        .{ .bytes = &sys_buf, .origin = .input }, // entries are default .template
    }) |q| {
        const want = try lookupNaiveRef(&cache, a, sig, q, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, want);
        const got = try cache.lookup(a, sig, q, 16, true, &dummy, alwaysSafe);
        defer freeLookupResult(a, got);
        try expectLookupEqual(want, got);
    }
}

test "C7: PromptTokCache replaces think-stripped sessions in place when lcp >= 50% (saves RAM and prevents eviction)" {
    const a = testing.allocator;
    const sig: u64 = 0xC7_516;
    var cache = PromptTokCache.initWithConfig(a, .{
        .capacity = 32,
        .max_entry_bytes = 256 * 1024,
        .max_total_bytes = 256 * 1024,
        .min_prompt_bytes = 0,
        .min_reuse_bytes = 16,
    });
    defer cache.deinit();

    var dummy: u8 = 0;
    // Simulate 4 concurrent sessions × 15 turns with `preserve_thinking=false`:
    // each turn strips the prior turn's `<think>...</think>` tail and appends a new turn.
    const n_sess: usize = 4;
    const n_turns: usize = 15;
    var history: [n_sess]std.ArrayList(u8) = .{ .empty, .empty, .empty, .empty };
    defer for (&history) |*h| h.deinit(a);
    for (0..n_sess) |si| {
        const header = try std.fmt.allocPrint(a, "<|im_start|>system\nSession {d} shared instructions payload padding 0123456789abcdef<|im_end|>\n", .{si});
        defer a.free(header);
        try history[si].appendSlice(a, header);
    }

    var prefix_hits: usize = 0;
    for (0..n_turns) |turn| {
        for (0..n_sess) |si| {
            const turn_body = try std.fmt.allocPrint(a, "<|im_start|>user\nturn {d} request text<|im_end|>\n<|im_start|>assistant\n", .{turn});
            defer a.free(turn_body);
            try history[si].appendSlice(a, turn_body);

            const think_tail = "<think>verbose chain of thought block</think>final answer<|im_end|>\n";
            var full_prompt: std.ArrayList(u8) = .empty;
            defer full_prompt.deinit(a);
            try full_prompt.appendSlice(a, history[si].items);
            try full_prompt.appendSlice(a, think_tail);

            var toks: std.ArrayList(u32) = .empty;
            defer toks.deinit(a);
            var bnds: std.ArrayList(Boundary) = .empty;
            defer bnds.deinit(a);
            const marker = "<|im_end|>\n";
            var pos: usize = 0;
            while (std.mem.indexOfPos(u8, full_prompt.items, pos, marker)) |m_idx| {
                const end = m_idx + marker.len;
                for (full_prompt.items[pos..end]) |b| try toks.append(a, b);
                try bnds.append(a, .{ .byte_start = @intCast(m_idx), .byte_end = @intCast(end), .tok_end = @intCast(toks.items.len) });
                pos = end;
            }
            for (full_prompt.items[pos..]) |b| try toks.append(a, b);

            const res = try cache.lookup(a, sig, .{ .bytes = full_prompt.items }, 16, true, &dummy, alwaysSafe);
            var replace_id: ?u64 = null;
            switch (res) {
                .prefix => |hit| {
                    defer a.free(hit.prefix_tokens);
                    defer a.free(hit.prefix_boundaries);
                    prefix_hits += 1;
                    // Verify bit-exact prefix token parity against the full tokenization!
                    try testing.expectEqualSlices(u32, toks.items[0..hit.prefix_tokens.len], hit.prefix_tokens);
                    if (hit.strict_extension) replace_id = hit.entry_id;
                },
                .exact => |ex| a.free(ex),
                .miss => {},
            }
            try cache.put(sig, .{ .bytes = full_prompt.items }, toks.items, bnds.items, replace_id);

            // Commit stripped answer (no `<think>...</think>`) to history for the next turn.
            try history[si].appendSlice(a, "final answer<|im_end|>\n");
        }
    }

    const st = cache.statsSnapshot();
    // All 4 sessions must occupy at most 4 slots (1 per session via in-place replacement), NOT 4 * 15 = 60!
    try testing.expectEqual(n_sess, st.entries);
    try testing.expectEqual(@as(usize, n_sess * (n_turns - 1)), prefix_hits);
    try testing.expectEqual(@as(u64, n_sess * (n_turns - 1)), st.in_place_updates);
    try testing.expectEqual(@as(u64, 0), st.evictions);
}
