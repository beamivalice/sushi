const std = @import("std");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const unicode_props = @import("tokenizer_unicode.zig");
const arch_chat = @import("../arch/chat.zig");
const template_engine = @import("../template/template.zig");
const prefix_policy = @import("../prefix_policy.zig");
const pretok_json = @import("pretok_json.zig");
const segment_cache_mod = @import("segment_cache.zig");
const prompt_tok_cache_mod = @import("prompt_tok_cache.zig");
const utf8_seq = @import("utf8_seq.zig");
const nfc = @import("tokenizer_nfc.zig");

/// What a compiled chat template may print (`reservedOutputIds`).
pub const TemplateFacts = template_engine.Facts;

/// What a chat template prints and where, for `bindTemplate`: its facts, and its renders around assistant turns.
pub const TemplatePrinting = struct {
    facts: *const TemplateFacts,
    /// Renders of an assistant turn, each from the first byte of its generation prompt. An added token the turn starts
    /// with opens it; an added token after that is printed inside a turn.
    turns: []const []const u8,
    /// The same renders' text before those turns.
    outside: []const []const u8,
};

const WordRules = enum { legacy, letters, letters_marks };

/// An added token flagged `special: true` in tokenizer.json.
pub const FlaggedSpecial = struct { id: u32, content: []const u8 };

/// The ids a sampler must never draw: added tokens flagged `special: true`,
/// MINUS the ones that are legitimate output. Legitimacy is DERIVED, never a
/// hardcoded list (which would break thinking/tool-calling on the next arch):
///   - EOS/stop ids (`exempt_ids`) stay reachable, and
///   - any special the chat template may print (`printed`, its compiled facts)
///     stays reachable — thinking tags, tool markers and role markers all
///     ride their model's own template.
/// No template (`printed` null) disables suppression entirely (returns no ids):
/// with no template to consult, "what can this model legitimately emit" has
/// no honest answer, and fallback-formatted models keep pre-change behavior.
/// A reserved marker like `<|fim_hole|>` in chat output is always a bug
/// regardless of what produced it (a collapsed distribution can rank one top-5 at a
/// degenerate position); the facts err toward output, which can only ever keep
/// a token reachable. A special the template only pieces together
/// (`'<|im_' ~ 'end|>'`) is not seen as printed.
pub fn reservedOutputIds(
    allocator: std.mem.Allocator,
    flagged: []const FlaggedSpecial,
    printed: ?*const TemplateFacts,
    exempt_ids: []const u32,
) ![]u32 {
    const facts = printed orelse return allocator.alloc(u32, 0);
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(allocator);
    outer: for (flagged) |sp| {
        for (exempt_ids) |e| {
            if (sp.id == e) continue :outer;
        }
        if (facts.emits(sp.content)) continue;
        try out.append(allocator, sp.id);
    }
    return out.toOwnedSlice(allocator);
}

/// Pre-tokenizer grammar selected from tokenizer.json: `gpt2` here, or one an arch brings (`arch/chat.zig`).
pub const PretokStyle = arch_chat.PretokStyle;

/// Earliest-occurrence, longest-at-a-position matcher over the special tokens: bucketed by first
/// byte once per call, so a scan is O(text) however many specials the vocabulary has.
const SpecialScan = struct {
    const Cand = struct { bytes: []const u8, id: u32 };
    /// Maximum distinct first bytes handled by the `@Vector(16, u8)` fast-path.
    const max_vec_starts = 4;

    cands: []Cand,
    /// The length of the allocation `cands` is the front of.
    all_len: usize,
    /// Maximum byte length across all indexed special tokens (0 when empty).
    max_len: usize,
    bucket_start: [257]u32,
    /// Distinct first bytes across all non-empty buckets (valid when `start_count <= max_vec_starts`).
    start_bytes: [max_vec_starts]u8,
    /// Distinct first-byte count in `0..max_vec_starts`, or `max_vec_starts + 1` when more exist.
    start_count: u8,

    fn init(tok: *const Tokenizer, allocator: std.mem.Allocator) !SpecialScan {
        // An empty special would match everywhere and end every bucket at once: it has no place in the index.
        const all = try allocator.alloc(Cand, tok.special_tokens.count());
        errdefer allocator.free(all);
        var i: usize = 0;
        var max_len: usize = 0;
        var sit = tok.special_tokens.iterator();
        while (sit.next()) |entry| if (entry.key_ptr.len > 0) {
            all[i] = .{ .bytes = entry.key_ptr.*, .id = entry.value_ptr.* };
            max_len = @max(max_len, entry.key_ptr.len);
            i += 1;
        };
        const cands = all[0..i];
        std.mem.sort(Cand, cands, {}, struct {
            fn lessThan(_: void, a: Cand, b: Cand) bool {
                const ab: u8 = if (a.bytes.len > 0) a.bytes[0] else 0;
                const bb: u8 = if (b.bytes.len > 0) b.bytes[0] else 0;
                if (ab != bb) return ab < bb;
                return a.bytes.len > b.bytes.len;
            }
        }.lessThan);
        // bucket_start[b]..bucket_start[b+1] = candidates whose first byte is b.
        var bucket_start: [257]u32 = @splat(0);
        var start_bytes: [max_vec_starts]u8 = @splat(0);
        var start_count: u8 = 0;
        var ci: usize = 0;
        for (0..256) |b| {
            const start = ci;
            bucket_start[b] = @intCast(start);
            while (ci < cands.len and cands[ci].bytes.len > 0 and cands[ci].bytes[0] == b) ci += 1;
            if (ci > start) {
                if (start_count < max_vec_starts) {
                    start_bytes[start_count] = @intCast(b);
                    start_count += 1;
                } else {
                    start_count = max_vec_starts + 1;
                }
            }
        }
        bucket_start[256] = @intCast(cands.len);
        if (start_count >= 1 and start_count <= max_vec_starts) {
            for (start_count..max_vec_starts) |slot| start_bytes[slot] = start_bytes[0];
        }
        return .{
            .cands = cands,
            .all_len = all.len,
            .max_len = max_len,
            .bucket_start = bucket_start,
            .start_bytes = start_bytes,
            .start_count = start_count,
        };
    }

    fn deinit(self: *SpecialScan, allocator: std.mem.Allocator) void {
        allocator.free(self.cands.ptr[0..self.all_len]);
    }

    /// The specials that start with byte `b`, longest first.
    fn startingWith(self: *const SpecialScan, b: u8) []const Cand {
        return self.cands[self.bucket_start[b]..self.bucket_start[@as(usize, b) + 1]];
    }

    /// Returns the smallest index `pos >= from` in `bytes` where `bytes[pos]` begins at least one
    /// indexed special token, or `null` when no candidate start byte appears in `bytes[from..]`.
    fn findNextStart(self: *const SpecialScan, bytes: []const u8, from: usize) ?usize {
        if (self.cands.len == 0 or from >= bytes.len) return null;
        if (bytes.len - from >= 16) {
            return switch (self.start_count) {
                0 => null,
                1 => self.findNextStartVec(1, bytes, from),
                2 => self.findNextStartVec(2, bytes, from),
                3 => self.findNextStartVec(3, bytes, from),
                4 => self.findNextStartVec(4, bytes, from),
                else => self.findNextStartScalar(bytes, from),
            };
        }
        return self.findNextStartScalar(bytes, from);
    }

    fn findNextStartScalar(self: *const SpecialScan, bytes: []const u8, from: usize) ?usize {
        var pos = from;
        while (pos < bytes.len) : (pos += 1) {
            if (self.startingWith(bytes[pos]).len > 0) return pos;
        }
        return null;
    }

    fn findNextStartVec(self: *const SpecialScan, comptime n: usize, bytes: []const u8, from: usize) ?usize {
        const V16 = @Vector(16, u8);
        const B16 = @Vector(16, bool);
        const all_true: B16 = @splat(true);
        const starts = self.start_bytes;
        const s0: V16 = @splat(starts[0]);
        const s1: V16 = if (n >= 2) @splat(starts[1]) else undefined;
        const s2: V16 = if (n >= 3) @splat(starts[2]) else undefined;
        const s3: V16 = if (n >= 4) @splat(starts[3]) else undefined;

        var pos = from;
        while (pos + 16 <= bytes.len) : (pos += 16) {
            const v: V16 = bytes[pos..][0..16].*;
            var hit: B16 = v == s0;
            if (n >= 2) hit = @select(bool, hit, all_true, v == s1);
            if (n >= 3) hit = @select(bool, hit, all_true, v == s2);
            if (n >= 4) hit = @select(bool, hit, all_true, v == s3);
            if (@reduce(.Or, hit)) {
                return pos + @as(usize, std.simd.firstTrue(hit).?);
            }
        }
        return self.findNextStartScalar(bytes, pos);
    }
};

pub const Tokenizer = struct {
    /// The BPE model's own token string -> id (`model.vocab`): an added token is never in it, so client text that
    /// spells one is read as text.
    vocab: std.StringHashMap(u32),
    /// Id -> token string, added tokens included (decode)
    id_to_token: std.AutoHashMap(u32, []const u8),
    /// (left_str, right_str) -> merge rank (lower = higher priority)
    merge_ranks: std.HashMap(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage),
    allocator: std.mem.Allocator,
    /// Special tokens (string -> id)
    special_tokens: std.StringHashMap(u32),
    /// Ids of every added token (`added_tokens` in tokenizer.json), for single-lookup `isAddedId`.
    added_ids: std.AutoHashMapUnmanaged(u32, void) = .empty,
    /// Digits per pre-token for the byte-level path: 1 (`\p{N}`, Qwen/GPT-2)
    /// or 3 (`\p{N}{1,3}`, DeepSeek-V4/Llama-3) — parsed from tokenizer.json.
    digit_group: u8 = 1,
    /// Pre-tokenizer grammar, parsed from the tokenizer.json Split regex.
    pretok_style: PretokStyle = .gpt2,
    /// Exact supported Split grammar, selected from tokenizer.json, never model name.
    word_rules: WordRules = .legacy,
    /// HF BPE `ignore_merges`: a word the vocab holds whole is that one token, before any merge.
    ignore_merges: bool = false,
    /// tokenizer.json declares an NFC `normalizer`: request text is composed before it is encoded (`encodeSpans`);
    /// assistant and template text keep their bytes, so a reply's text re-encodes to the ids it was generated as.
    nfc_input: bool = false,
    /// Byte-to-unicode mapping for byte-level BPE (256 entries, index = byte value)
    byte_to_unicode: [256]u21,
    /// Unicode-to-byte reverse mapping
    unicode_to_byte: std.AutoHashMap(u21, u8),

    // Dynamic token IDs (populated from tokenizer.json added_tokens)
    bos_id: ?u32,
    eos_id: ?u32,

    /// Optional parsed JSON retained by legacy/test callers; `parseTokenizerContent` unmaps its temporary
    /// `page_allocator`-backed `std.json.Value` arena before returning and keeps all strings in `string_pool`.
    parsed_json: ?std.json.Parsed(std.json.Value) = null,
    /// Compact flat byte pool backing vocab, merge-half, and added-token strings loaded from `tokenizer.json`.
    /// Allocated with `allocator` (one allocation, freed in `deinit`).
    string_pool: []u8 = &.{},
    /// True when map keys/values borrow from `string_pool` or `parsed_json` rather than per-entry dupes.
    borrowed_strings: bool = false,

    /// Added tokens flagged `special: true` in tokenizer.json — the
    /// candidate set for reserved-output suppression. NOT the same as
    /// `special_tokens`, which deliberately holds ALL added tokens
    /// (`special: false` entries like `<think>` are atomic-encode units but
    /// perfectly legitimate output). Content slices borrow `string_pool` or
    /// `parsed_json`'s arena; the slice itself is owned and freed in deinit.
    flagged_specials: []const FlaggedSpecial = &.{},
    /// All added_tokens sorted by `id` (raw `content` overrides byte-level BPE string in `decodeTokenForLogprobs`).
    added_tokens: []const FlaggedSpecial = &.{},

    /// The special-token matcher, built once at load (`indexSpecials`). A tokenizer whose specials changed after
    /// (a test that adds one by hand) gets a matcher built for each encode instead.
    specials_index: ?SpecialScan = null,
    /// Sorted ids the sampler masks (`bindTemplate`); owned.
    reserved_ids: []const u32 = &.{},
    /// Sorted ids whose text in an assistant message is text, not the token (`bindTemplate`); owned.
    assistant_blocked: []const u32 = &.{},
    /// The ids of segments already encoded, shared by every thread that encodes with this tokenizer
    /// (`enableSegmentCache`); owned, dropped with the tokenizer at unload.
    segment_cache: ?*segment_cache_mod.SegmentCache = null,
    /// Incremental prefix tokenization LRU cache (`enablePromptTokCache`), reusing verified
    /// special-token boundaries across growing multi-turn prompts; owned, dropped at unload.
    prompt_tok_cache: ?*prompt_tok_cache_mod.PromptTokCache = null,

    const MergePair = struct {
        left: []const u8,
        right: []const u8,
    };

    const MergePairContext = struct {
        pub fn hash(_: MergePairContext, key: MergePair) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(key.left);
            h.update("\x00");
            h.update(key.right);
            return h.final();
        }
        pub fn eql(_: MergePairContext, a: MergePair, b: MergePair) bool {
            return std.mem.eql(u8, a.left, b.left) and std.mem.eql(u8, a.right, b.right);
        }
    };

    /// A tokenizer with EMPTY maps: the load fills it from tokenizer.json, and a test fills what it needs. The
    /// caller owns every map and must `deinit` them.
    pub fn initEmpty(allocator: std.mem.Allocator) Tokenizer {
        return .{
            .vocab = std.StringHashMap(u32).init(allocator),
            .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
            .merge_ranks = std.HashMap(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage).init(allocator),
            .allocator = allocator,
            .special_tokens = std.StringHashMap(u32).init(allocator),
            .byte_to_unicode = buildBytesToUnicode(),
            .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
            .bos_id = null,
            .eos_id = null,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        // Map keys/values either point into `string_pool` / `parsed_json` (no
        // per-entry free needed) or were duped explicitly when constructed by
        // hand (e.g., the test-only constructors).
        if (self.flagged_specials.len > 0) self.allocator.free(self.flagged_specials);
        self.flagged_specials = &.{};
        if (self.added_tokens.len > 0) self.allocator.free(self.added_tokens);
        self.added_tokens = &.{};
        self.freeLoadIndexes();
        self.added_ids.deinit(self.allocator);
        if (self.borrowed_strings or self.parsed_json != null) {
            self.vocab.deinit();
            self.id_to_token.deinit();
            self.merge_ranks.deinit();
            self.special_tokens.deinit();
            self.unicode_to_byte.deinit();
            if (self.string_pool.len > 0) self.allocator.free(self.string_pool);
            self.string_pool = &.{};
            if (self.parsed_json) |*p| p.deinit();
            self.parsed_json = null;
            return;
        }
        var vit = self.vocab.iterator();
        while (vit.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.vocab.deinit();
        self.id_to_token.deinit();

        var mit = self.merge_ranks.iterator();
        while (mit.next()) |entry| {
            self.allocator.free(entry.key_ptr.left);
            self.allocator.free(entry.key_ptr.right);
        }
        self.merge_ranks.deinit();

        var sit = self.special_tokens.iterator();
        while (sit.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.special_tokens.deinit();
        self.unicode_to_byte.deinit();
    }

    /// Encode engine/template text to token IDs (no BOS/EOS added). Recognises special-token spellings and
    /// preserves raw bytes without NFC normalization; use `encodeRequest` for client/request text.
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeSpans(allocator, .{ .bytes = text });
    }

    /// Encode client/request text to token IDs (no BOS/EOS added). Applies the tokenizer's declared NFC
    /// normalizer (`nfc_input`) and treats special-token spellings in user text as literal text.
    pub fn encodeRequest(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeSpans(allocator, .{ .bytes = text, .origin = .input });
    }

    fn freeLoadIndexes(self: *Tokenizer) void {
        if (self.specials_index) |*scan| scan.deinit(self.allocator);
        self.specials_index = null;
        if (self.reserved_ids.len > 0) self.allocator.free(self.reserved_ids);
        if (self.assistant_blocked.len > 0) self.allocator.free(self.assistant_blocked);
        self.reserved_ids = &.{};
        self.assistant_blocked = &.{};
        if (self.segment_cache) |c| {
            c.deinit();
            self.allocator.destroy(c);
        }
        self.segment_cache = null;
        if (self.prompt_tok_cache) |c| {
            c.deinit();
            self.allocator.destroy(c);
        }
        self.prompt_tok_cache = null;
    }

    /// Keeps the ids of every segment encoded from here on, up to `budget` bytes (`segment_cache.zig`).
    pub fn enableSegmentCache(self: *Tokenizer, budget: usize) !void {
        const c = try self.allocator.create(segment_cache_mod.SegmentCache);
        c.* = segment_cache_mod.SegmentCache.init(self.allocator, budget);
        if (self.segment_cache) |old| {
            old.deinit();
            self.allocator.destroy(old);
        }
        self.segment_cache = c;
    }

    /// Enables incremental prefix prompt tokenization up to `max_total_bytes` (`prompt_tok_cache.zig`).
    pub fn enablePromptTokCache(self: *Tokenizer, max_total_bytes: usize) !void {
        const c = try self.allocator.create(prompt_tok_cache_mod.PromptTokCache);
        c.* = prompt_tok_cache_mod.PromptTokCache.init(self.allocator, max_total_bytes);
        if (self.prompt_tok_cache) |old| {
            old.deinit();
            self.allocator.destroy(old);
        }
        self.prompt_tok_cache = c;
    }

    /// Enables incremental prefix prompt tokenization with explicit configuration (`prompt_tok_cache.zig`).
    pub fn enablePromptTokCacheWithConfig(self: *Tokenizer, cfg: prompt_tok_cache_mod.Config) !void {
        const c = try self.allocator.create(prompt_tok_cache_mod.PromptTokCache);
        c.* = prompt_tok_cache_mod.PromptTokCache.initWithConfig(self.allocator, cfg);
        if (self.prompt_tok_cache) |old| {
            old.deinit();
            self.allocator.destroy(old);
        }
        self.prompt_tok_cache = c;
    }

    /// Ids of `segment`, text with no recognised special in it: a function of its bytes alone, so the cache
    /// answers for any segment it has seen.
    fn appendSegment(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scratch: *BpeScratch,
        out: *std.ArrayList(u32),
        segment: []const u8,
    ) !void {
        const cache = if (segment.len >= segment_cache_mod.min_segment) self.segment_cache else null;
        if (cache) |c| if (try c.appendIds(allocator, out, segment)) return;
        const start = out.items.len;
        try self.encodeByteLevelWithScratch(allocator, scratch, segment, out);
        // A segment the cache could not keep (no memory) is encoded again next time; the prompt is right either way.
        if (cache) |c| c.put(segment, out.items[start..]) catch {};
    }

    /// Builds the special-token matcher every encode reads.
    pub fn indexSpecials(self: *Tokenizer) !void {
        const scan = try SpecialScan.init(self, self.allocator);
        if (self.specials_index) |*old| old.deinit(self.allocator);
        self.specials_index = scan;
        if (self.prompt_tok_cache) |c| c.clear();
    }

    /// The matcher built at load, or when the specials changed since, one built into `temp` for this call.
    fn specialScan(self: *const Tokenizer, allocator: std.mem.Allocator, temp: *?SpecialScan) !*const SpecialScan {
        if (self.specials_index) |*scan| if (scan.all_len == self.special_tokens.count()) return scan;
        temp.* = try SpecialScan.init(self, allocator);
        return &temp.*.?;
    }

    /// What the template and the stops say about the specials, once per load and in this one place: the ids the
    /// sampler masks (`reservedOutputIds`), and the ids whose text inside an assistant message is text: the masked
    /// ones and the stops, none of which the model writes inside a turn. No template: none of either. A media
    /// placeholder (`media_ids`, 0 for none) is placed by the media path alone: it is in both, template or not.
    pub fn bindTemplate(self: *Tokenizer, printed: ?TemplatePrinting, stop_ids: []const u32, media_ids: []const u32) !void {
        var reserved = std.ArrayList(u32).fromOwnedSlice(try reservedOutputIds(self.allocator, self.flagged_specials, if (printed) |p| p.facts else null, stop_ids));
        errdefer reserved.deinit(self.allocator);
        if (printed) |p| {
            const framing = try self.framingIds(self.allocator, p);
            defer self.allocator.free(framing);
            const before = reserved.items.len;
            for (framing) |id| if (std.mem.indexOfScalar(u32, stop_ids, id) == null) try reserved.append(self.allocator, id);
            try self.logFraming(reserved.items[before..]);
        }
        var blocked = std.ArrayList(u32).empty;
        errdefer blocked.deinit(self.allocator);
        if (printed != null) {
            try blocked.appendSlice(self.allocator, reserved.items);
            try blocked.appendSlice(self.allocator, stop_ids);
        }
        for (media_ids) |id| if (id != 0) {
            try reserved.append(self.allocator, id);
            try blocked.append(self.allocator, id);
        };
        sortUnique(&reserved);
        sortUnique(&blocked);
        const owned = try blocked.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned);
        const reserved_owned = try reserved.toOwnedSlice(self.allocator);
        if (self.reserved_ids.len > 0) self.allocator.free(self.reserved_ids);
        if (self.assistant_blocked.len > 0) self.allocator.free(self.assistant_blocked);
        self.reserved_ids = reserved_owned;
        self.assistant_blocked = owned;
        if (self.prompt_tok_cache) |c| c.clear();
    }

    /// The added tokens the template prints only outside an assistant turn (its framing, as `<|im_start|>`): a
    /// reply never writes one, so the sampler masks it and assistant text spells it as text. Keyed by where the
    /// template prints a token, whatever its `special` flag; a token no render shows keeps the facts' answer.
    fn framingIds(self: *const Tokenizer, allocator: std.mem.Allocator, p: TemplatePrinting) ![]u32 {
        var seen = std.AutoArrayHashMapUnmanaged(u32, void).empty;
        defer seen.deinit(allocator);
        var inside = std.AutoArrayHashMapUnmanaged(u32, void).empty;
        defer inside.deinit(allocator);
        for (p.turns) |turn| {
            const t = std.mem.trimStart(u8, turn, " \t\r\n");
            var body = t;
            var it = self.special_tokens.iterator();
            var opener: ?u32 = null;
            var opener_len: usize = 0;
            while (it.next()) |e| if (e.key_ptr.len > opener_len and std.mem.startsWith(u8, t, e.key_ptr.*)) {
                opener = e.value_ptr.*;
                opener_len = e.key_ptr.len;
            };
            if (opener) |id| {
                try seen.put(allocator, id, {});
                body = t[opener_len..];
            }
            it = self.special_tokens.iterator();
            while (it.next()) |e| if (e.key_ptr.len > 0 and std.mem.indexOf(u8, body, e.key_ptr.*) != null) try inside.put(allocator, e.value_ptr.*, {});
        }
        for (p.outside) |text| {
            var it = self.special_tokens.iterator();
            while (it.next()) |e| if (e.key_ptr.len > 0 and std.mem.indexOf(u8, text, e.key_ptr.*) != null) try seen.put(allocator, e.value_ptr.*, {});
        }
        var out = std.ArrayList(u32).empty;
        errdefer out.deinit(allocator);
        for (seen.keys()) |id| if (!inside.contains(id)) try out.append(allocator, id);
        std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
        return out.toOwnedSlice(allocator);
    }

    fn logFraming(self: *const Tokenizer, framing: []const u32) !void {
        if (framing.len == 0) return;
        var line = std.ArrayList(u8).empty;
        defer line.deinit(self.allocator);
        for (framing, 0..) |id, i| {
            if (i > 0) try line.appendSlice(self.allocator, " ");
            try line.appendSlice(self.allocator, self.id_to_token.get(id) orelse "?");
        }
        log.info("[load] chat template: tokens printed only outside an assistant turn (never sampled, text in a reply): {s}\n", .{line.items});
    }

    fn sortUnique(ids: *std.ArrayList(u32)) void {
        std.mem.sort(u32, ids.items, {}, std.sort.asc(u32));
        var n: usize = 0;
        for (ids.items) |id| if (n == 0 or ids.items[n - 1] != id) {
            ids.items[n] = id;
            n += 1;
        };
        ids.shrinkRetainingCapacity(n);
    }

    /// A rendered prompt encoded by origin. A special's text is its token where every byte of it is the template's,
    /// or an assistant message's and the model can write that special inside a turn (`bindTemplate`); in other
    /// input, or across two origins, it is text. Text is never split where its origin changes: BPE merges across.
    pub fn encodeSpans(self: *const Tokenizer, allocator: std.mem.Allocator, text: template_engine.Str) ![]u32 {
        var temp: ?SpecialScan = null;
        defer if (temp) |*t| t.deinit(allocator);
        const scan = try self.specialScan(allocator, &temp);
        if (self.prompt_tok_cache) |cache| {
            if (temp == null and text.bytes.len >= cache.min_prompt_bytes) {
                return self.encodeSpansIncremental(allocator, scan, cache, text);
            }
        }
        var result = std.ArrayList(u32).empty;
        errdefer result.deinit(allocator);
        try self.encodeSpansRange(allocator, scan, text, 0, &result, null);
        return result.toOwnedSlice(allocator);
    }

    const SpecialCrossCtx = struct {
        tok: *const Tokenizer,
        scan: *const SpecialScan,
        text: template_engine.Str,

        /// Returns true iff no recognised special token in `self.text` starting at any
        /// `pos <= byte_start` can extend past `lcp`.
        fn isSafeBoundary(raw_ctx: *const anyopaque, byte_start: usize, lcp: usize) bool {
            const self: *const SpecialCrossCtx = @ptrCast(@alignCast(raw_ctx));
            const max_len = self.scan.max_len;
            if (max_len == 0 or byte_start +| max_len <= lcp) return true;
            const check_from = lcp -| (max_len - 1);
            const bytes = self.text.bytes;
            if (check_from > byte_start or bytes.len == 0) return true;
            const limit = @min(byte_start +| 1, bytes.len);
            var run = findRunIndex(self.text.runs, check_from);
            var pos = check_from;
            while (self.scan.findNextStart(bytes[0..limit], pos)) |next_pos| {
                pos = next_pos;
                for (self.scan.startingWith(bytes[pos])) |c| {
                    const end = pos + c.bytes.len;
                    // Candidates in each first-byte bucket are sorted longest-first.
                    if (end <= lcp) break;
                    if (end <= bytes.len and std.mem.startsWith(u8, bytes[pos..], c.bytes) and
                        self.tok.recognised(originOf(self.text, &run, pos, end), c.id))
                    {
                        return false;
                    }
                }
                pos += 1;
            }
            return true;
        }
    };

    fn promptTokCacheSig(self: *const Tokenizer) u64 {
        var h = std.hash.Wyhash.init(0x50544348);
        const counts = [_]usize{ self.vocab.count(), self.merge_ranks.count(), self.special_tokens.count(), self.assistant_blocked.len };
        h.update(std.mem.sliceAsBytes(&counts));
        const flags = [_]u8{
            self.digit_group,
            @backingInt(self.pretok_style),
            @backingInt(self.word_rules),
            @intFromBool(self.ignore_merges),
            @intFromBool(self.nfc_input),
        };
        h.update(&flags);
        h.update(std.mem.sliceAsBytes(self.assistant_blocked));
        return h.final();
    }

    fn encodeSpansIncremental(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scan: *const SpecialScan,
        cache: *prompt_tok_cache_mod.PromptTokCache,
        text: template_engine.Str,
    ) ![]u32 {
        const tok_sig = self.promptTokCacheSig();
        const can_store = text.bytes.len <= std.math.maxInt(u32) and
            text.bytes.len < cache.max_entry_bytes and
            text.bytes.len < cache.max_total_bytes;
        const safety_ctx = SpecialCrossCtx{
            .tok = self,
            .scan = scan,
            .text = text,
        };
        const lookup = try cache.lookup(
            allocator,
            tok_sig,
            text,
            scan.max_len,
            can_store,
            &safety_ctx,
            SpecialCrossCtx.isSafeBoundary,
        );
        switch (lookup) {
            .exact => |tokens| {
                log.debug("[prompt-tok-cache] hit=exact reused_tokens={d} encoded_suffix_tokens=0 split_byte={d}/{d}\n", .{
                    tokens.len,
                    text.bytes.len,
                    text.bytes.len,
                });
                return tokens;
            },
            .prefix => |hit| {
                var result = std.ArrayList(u32).fromOwnedSlice(hit.prefix_tokens);
                errdefer result.deinit(allocator);
                var boundaries = std.ArrayList(prompt_tok_cache_mod.Boundary).fromOwnedSlice(hit.prefix_boundaries);
                defer boundaries.deinit(allocator);

                const reused_tokens = result.items.len;
                try self.encodeSpansRange(
                    allocator,
                    scan,
                    text,
                    hit.split_byte,
                    &result,
                    if (can_store) &boundaries else null,
                );
                const suffix_tokens = result.items.len - reused_tokens;
                cache.recordSuffixTokens(suffix_tokens);
                log.debug("[prompt-tok-cache] hit=prefix reused_tokens={d} encoded_suffix_tokens={d} split_byte={d}/{d}\n", .{
                    reused_tokens,
                    suffix_tokens,
                    hit.split_byte,
                    text.bytes.len,
                });
                if (can_store) {
                    cache.put(
                        tok_sig,
                        text,
                        result.items,
                        boundaries.items,
                        if (hit.strict_extension) hit.entry_id else null,
                    ) catch {};
                }
                return result.toOwnedSlice(allocator);
            },
            .miss => {
                var result = std.ArrayList(u32).empty;
                errdefer result.deinit(allocator);
                var boundaries = std.ArrayList(prompt_tok_cache_mod.Boundary).empty;
                defer boundaries.deinit(allocator);

                try self.encodeSpansRange(
                    allocator,
                    scan,
                    text,
                    0,
                    &result,
                    if (can_store) &boundaries else null,
                );
                if (can_store) {
                    cache.put(tok_sig, text, result.items, boundaries.items, null) catch {};
                }
                return result.toOwnedSlice(allocator);
            },
        }
    }

    fn findRunIndex(runs: []const template_engine.Run, pos: usize) usize {
        if (runs.len == 0 or pos == 0) return 0;
        var lo: usize = 0;
        var hi: usize = runs.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (runs[mid].end <= pos) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn encodeSpansRange(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scan: *const SpecialScan,
        text: template_engine.Str,
        start_pos: usize,
        result: *std.ArrayList(u32),
        boundaries: ?*std.ArrayList(prompt_tok_cache_mod.Boundary),
    ) !void {
        const bytes = text.bytes;
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        var run: usize = findRunIndex(text.runs, start_pos);
        var seg_run: usize = run;
        var pos: usize = start_pos;
        var seg_start: usize = start_pos;
        while (scan.findNextStart(bytes, pos)) |next_pos| {
            pos = next_pos;
            // The longest special at `pos` that is recognised there: a longer one that is not (it straddles an
            // origin) hides neither a shorter one at the same start nor one that starts inside it.
            const found: ?SpecialScan.Cand = for (scan.startingWith(bytes[pos])) |c| {
                const end = pos + c.bytes.len;
                if (end <= bytes.len and std.mem.startsWith(u8, bytes[pos..], c.bytes) and self.recognised(originOf(text, &run, pos, end), c.id)) break c;
            } else null;
            const m = found orelse {
                pos += 1;
                continue;
            };
            const end = pos + m.bytes.len;
            if (pos > seg_start) try self.appendSpanSegment(allocator, &scratch, result, text, &seg_run, seg_start, pos);
            try result.append(allocator, m.id);
            if (boundaries) |b_list| {
                if (end <= std.math.maxInt(u32) and result.items.len <= std.math.maxInt(u32)) {
                    try b_list.append(allocator, .{
                        .byte_start = @intCast(pos),
                        .byte_end = @intCast(end),
                        .tok_end = @intCast(result.items.len),
                    });
                }
            }
            pos = end;
            seg_start = pos;
        }
        if (seg_start < bytes.len) try self.appendSpanSegment(allocator, &scratch, result, text, &seg_run, seg_start, bytes.len);
    }

    /// `text`'s bytes `from..to` as one segment, each request-origin run of it in NFC when the tokenizer declares it.
    /// `seg_run` is a monotonic cursor into `text.runs` that advances with `from..to`.
    fn appendSpanSegment(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scratch: *BpeScratch,
        out: *std.ArrayList(u32),
        text: template_engine.Str,
        seg_run: *usize,
        from: usize,
        to: usize,
    ) !void {
        const segment = text.bytes[from..to];
        if (!self.nfc_input) return self.appendSegment(allocator, scratch, out, segment);
        var composed = std.ArrayList(u8).empty;
        defer composed.deinit(allocator);
        var changed = false;
        var at = from;
        if (text.runs.len > 0 and (seg_run.* >= text.runs.len or (seg_run.* > 0 and text.runs[seg_run.* - 1].end > at))) seg_run.* = 0;
        while (at < to) {
            var end = to;
            var origin = text.origin;
            if (text.runs.len > 0) {
                while (text.runs[seg_run.*].end <= at) seg_run.* += 1;
                end = @min(to, text.runs[seg_run.*].end);
                origin = text.runs[seg_run.*].origin;
            }
            const piece = text.bytes[at..end];
            const normal = if (origin == .input) try nfc.normalize(allocator, piece) else null;
            defer if (normal) |n| allocator.free(n);
            if (normal != null) changed = true;
            try composed.appendSlice(allocator, normal orelse piece);
            at = end;
        }
        try self.appendSegment(allocator, scratch, out, if (changed) composed.items else segment);
    }

    /// The one origin of `text`'s bytes `from..to`, null when they straddle two. `run` is a cursor that only moves
    /// forward, as the scan does.
    fn originOf(text: template_engine.Str, run: *usize, from: usize, to: usize) ?template_engine.Origin {
        if (text.runs.len == 0) return text.origin;
        while (text.runs[run.*].end <= from) run.* += 1;
        const r = text.runs[run.*];
        return if (to <= r.end) r.origin else null;
    }

    fn recognised(self: *const Tokenizer, origin: ?template_engine.Origin, id: u32) bool {
        return switch (origin orelse return false) {
            .template => true,
            .assistant => blk: {
                const blocked = self.assistant_blocked;
                var base: usize = 0;
                var n: usize = blocked.len;
                while (n > 1) {
                    const half = n >> 1;
                    const probe = base + half;
                    if (blocked[probe] < id) {
                        @branchHint(.unpredictable);
                        base = probe;
                    }
                    n -= half;
                }
                const idx = base + @intFromBool(n > 0 and blocked[base] < id);
                break :blk idx >= blocked.len or blocked[idx] != id;
            },
            .input => false,
        };
    }

    /// Does token `id` carry a line break? Byte-level vocabularies spell byte 0x0A as U+010A.
    pub fn tokenHasNewline(self: *const Tokenizer, id: u32) bool {
        const token = self.id_to_token.get(id) orelse return false;
        return std.mem.indexOf(u8, token, "\u{010A}") != null;
    }

    /// Look up a special token ID by its string representation.
    pub fn specialTokenId(self: *const Tokenizer, name: []const u8) ?u32 {
        return self.special_tokens.get(name);
    }

    /// Highest DEFINED id + 1 — the real vocabulary, which is not the config's
    /// `vocab_size`: checkpoints pad the embedding/lm_head rows out to a
    /// friendly multiple (qwen4_exp: 248044 base + 33 added = 248077 defined
    /// against a declared 248320, so 243 rows decode to nothing at all). Those
    /// rows carry whatever the initializer left and a collapsed distribution
    /// can rank one top-1; `installSuppressMask` masks them out of sampling.
    /// 0 when nothing is defined (an `initEmpty` tokenizer) — callers
    /// treat that as "no padding known", never as "suppress everything".
    pub fn definedVocabSize(self: *const Tokenizer) usize {
        var highest: ?u32 = null;
        var it = self.id_to_token.keyIterator();
        while (it.next()) |id| {
            if (highest == null or id.* > highest.?) highest = id.*;
        }
        return if (highest) |h| @as(usize, h) + 1 else 0;
    }

    fn encodeByteLevel(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var all_ids: std.ArrayList(u32) = .empty;
        errdefer all_ids.deinit(allocator);
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        try self.encodeByteLevelWithScratch(allocator, &scratch, text, &all_ids);
        return all_ids.toOwnedSlice(allocator);
    }

    fn encodeByteLevelWithScratch(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scratch: *BpeScratch,
        text: []const u8,
        all_ids: *std.ArrayList(u32),
    ) !void {
        if (text.len == 0) return;

        // Pre-tokenize using GPT-2 regex pattern (hand-coded state machine).
        // The words are slices of `text` and are cleared on return so `scratch.words`
        // never retains pointers past `text`'s lifetime.
        scratch.words.clearRetainingCapacity();
        defer scratch.words.clearRetainingCapacity();
        if (self.pretok_style == .gpt2) {
            try gpt2PreTokenizeRules(allocator, text, self.digit_group, self.word_rules, &scratch.words);
        } else try arch_chat.preTokenize(self.pretok_style, allocator, text, &scratch.words);

        // Pre-size output conservatively: each pre-token produces at least one token ID.
        try all_ids.ensureUnusedCapacity(allocator, scratch.words.items.len);

        // For each word: map bytes to unicode chars via comptime LUT, then BPE merge directly into `all_ids`.
        for (scratch.words.items) |word| {
            scratch.unicode_str.clearRetainingCapacity();
            try scratch.unicode_str.ensureTotalCapacity(allocator, word.len * 2);
            const out_len = expandByteLevelWord(scratch.unicode_str.allocatedSlice(), word);
            scratch.unicode_str.items.len = out_len;

            try self.bpeMergeInto(allocator, scratch, scratch.unicode_str.items, all_ids);
        }
    }

    /// Writes the GPT-2 byte-level expansion of `word` into `dst` (which must hold `word.len * 2`
    /// bytes: every entry of `byte_to_utf8` is 1 or 2 bytes) and returns the bytes written.
    fn expandByteLevelWord(dst: []u8, word: []const u8) usize {
        var out_len: usize = 0;
        var wi: usize = 0;
        // A 16-byte block of printable ASCII (0x21..0x7E) is its own UTF-8 encoding, so it is
        // copied whole; only a block holding a byte outside that range takes the LUT path.
        while (wi + 16 <= word.len) {
            const v: Vec16 = word[wi..][0..16].*;
            if (isPrintableBlock(v)) {
                dst[out_len..][0..16].* = word[wi..][0..16].*;
                out_len += 16;
                wi += 16;
                continue;
            }
            const block_end = wi + 16;
            while (wi < block_end) : (wi += 1) {
                const entry = byte_to_utf8[word[wi]];
                dst[out_len..][0..2].* = entry.buf;
                out_len += entry.len;
            }
        }
        while (wi < word.len) : (wi += 1) {
            const entry = byte_to_utf8[word[wi]];
            dst[out_len..][0..2].* = entry.buf;
            out_len += entry.len;
        }
        return out_len;
    }

    /// Whether `id` is an added token: one the encoder writes only for its own text, never inside a text segment.
    pub fn isAddedId(self: *const Tokenizer, id: u32) bool {
        if (self.added_ids.count() > 0) return self.added_ids.contains(id);
        if (self.special_tokens.count() == 0) return false;
        const text = self.id_to_token.get(id) orelse return false;
        return if (self.special_tokens.get(text)) |sid| sid == id else false;
    }

    /// The tokenizer as a prompt is respelled by (`prefix_policy.respellMatch`): an added token bounds a run of text.
    pub fn speller(self: *const Tokenizer) prefix_policy.Speller {
        const S = struct {
            fn special(ctx: *const anyopaque, id: u32) bool {
                const tok: *const Tokenizer = @ptrCast(@alignCast(ctx));
                return tok.isAddedId(id);
            }
            fn decodeInto(ctx: *const anyopaque, a: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
                const tok: *const Tokenizer = @ptrCast(@alignCast(ctx));
                // `decodeAppend` skips an id it has no text for: two runs of such ids would read as the same bytes.
                for (ids) |id| if (!tok.id_to_token.contains(id)) return error.TokenWithoutText;
                for (ids) |id| try tok.decodeAppend(a, id, out);
            }
        };
        return .{ .ctx = self, .is_special = S.special, .decode = S.decodeInto };
    }

    /// Appends the decoded bytes of a single token `id` directly into `out` without intermediate allocations.
    pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
        const token = self.id_to_token.get(id) orelse return;
        var i: usize = 0;
        while (i < token.len) {
            // A 16-byte block of printable ASCII is its own reverse-map decode: one append.
            if (i + 16 <= token.len) {
                const v: Vec16 = token[i..][0..16].*;
                if (isPrintableBlock(v)) {
                    try out.appendSlice(allocator, token[i..][0..16]);
                    i += 16;
                    continue;
                }
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(token[i]) catch 1;
            const end = @min(i + cp_len, token.len);
            const cp = utf8_seq.decode(token[i..end]) orelse {
                try out.append(allocator, token[i]);
                i += 1;
                continue;
            };
            if (self.unicode_to_byte.get(cp)) |byte| {
                try out.append(allocator, byte);
            } else {
                try out.appendSlice(allocator, token[i..end]);
            }
            i = end;
        }
    }

    /// Decode a single token ID for OpenAI `logprobs.top_logprobs` keys, matching Python `api-kld.py`:
    /// 1. `added_tokens` return their raw `content` verbatim (no byte-level reverse map).
    /// 2. Regular vocab entries map codepoints through `unicode_to_byte`, then decode UTF-8 with U+FFFD replacement
    ///    for maximal ill-formed subsequences; if any codepoint is absent from `unicode_to_byte`, returns raw token text.
    pub fn decodeTokenForLogprobs(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32) ![]u8 {
        if (findAddedToken(self.added_tokens, id)) |raw| {
            return allocator.dupe(u8, raw);
        }
        const tok_str = self.id_to_token.get(id) orelse return std.fmt.allocPrint(allocator, "<unk:{d}>", .{id});

        var raw_bytes = std.ArrayList(u8).empty;
        defer raw_bytes.deinit(allocator);
        var i: usize = 0;
        var all_mapped = true;
        while (i < tok_str.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(tok_str[i]) catch {
                all_mapped = false;
                break;
            };
            if (i + cp_len > tok_str.len) {
                all_mapped = false;
                break;
            }
            const cp = utf8_seq.decode(tok_str[i .. i + cp_len]) orelse {
                all_mapped = false;
                break;
            };
            if (self.unicode_to_byte.get(cp)) |byte| {
                try raw_bytes.append(allocator, byte);
            } else {
                all_mapped = false;
                break;
            }
            i += cp_len;
        }
        if (!all_mapped) return allocator.dupe(u8, tok_str);
        return utf8ReplaceAlloc(allocator, raw_bytes.items);
    }

    fn findAddedToken(added: []const FlaggedSpecial, id: u32) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = added.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const cur = added[mid].id;
            if (cur == id) return added[mid].content;
            if (cur < id) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// Decode arbitrary bytes to valid UTF-8, substituting U+FFFD (`\xef\xbf\xbd`) for each maximal ill-formed subpart
    /// (matches Python 3 `bytes.decode("utf-8", "replace")`).
    pub fn utf8ReplaceAlloc(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
        const fffd = "\xef\xbf\xbd";
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, bytes.len);
        const V16 = @Vector(16, u8);
        const hi_bit: V16 = @splat(0x80);
        var i: usize = 0;
        while (i < bytes.len) {
            const b0 = bytes[i];
            if (b0 < 0x80) {
                const run_start = i;
                while (i + 16 <= bytes.len) : (i += 16) {
                    const v: V16 = bytes[i..][0..16].*;
                    if (@reduce(.Max, v) >= 0x80) {
                        i += @as(usize, std.simd.firstTrue(v >= hi_bit).?);
                        break;
                    }
                } else {
                    while (i < bytes.len and bytes[i] < 0x80) : (i += 1) {}
                }
                try out.appendSlice(allocator, bytes[run_start..i]);
            } else if (b0 >= 0xC2 and b0 <= 0xDF) {
                if (i + 1 < bytes.len and bytes[i + 1] >= 0x80 and bytes[i + 1] <= 0xBF) {
                    try out.appendSlice(allocator, bytes[i .. i + 2]);
                    i += 2;
                } else {
                    try out.appendSlice(allocator, fffd);
                    i += 1;
                }
            } else if (b0 >= 0xE0 and b0 <= 0xEF) {
                const b1_lo: u8 = if (b0 == 0xE0) 0xA0 else 0x80;
                const b1_hi: u8 = if (b0 == 0xED) 0x9F else 0xBF;
                if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                    if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                        try out.appendSlice(allocator, bytes[i .. i + 3]);
                        i += 3;
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 2;
                    }
                } else {
                    try out.appendSlice(allocator, fffd);
                    i += 1;
                }
            } else if (b0 >= 0xF0 and b0 <= 0xF4) {
                const b1_lo: u8 = if (b0 == 0xF0) 0x90 else 0x80;
                const b1_hi: u8 = if (b0 == 0xF4) 0x8F else 0xBF;
                if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                    if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                        if (i + 3 < bytes.len and bytes[i + 3] >= 0x80 and bytes[i + 3] <= 0xBF) {
                            try out.appendSlice(allocator, bytes[i .. i + 4]);
                            i += 4;
                        } else {
                            try out.appendSlice(allocator, fffd);
                            i += 3;
                        }
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 2;
                    }
                } else {
                    try out.appendSlice(allocator, fffd);
                    i += 1;
                }
            } else {
                try out.appendSlice(allocator, fffd);
                i += 1;
            }
        }
        return out.toOwnedSlice(allocator);
    }

    /// Decode token IDs to text.
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        // Collect token strings
        var token_str = std.ArrayList(u8).empty;
        defer token_str.deinit(allocator);

        for (ids) |id| {
            if (self.id_to_token.get(id)) |token| {
                try token_str.appendSlice(allocator, token);
            }
        }

        // Reverse byte-to-unicode mapping: for each unicode char, map back to the original byte
        var output = std.ArrayList(u8).empty;
        defer output.deinit(allocator);

        var i: usize = 0;
        while (i < token_str.items.len) {
            // A 16-byte block of printable ASCII is its own reverse-map decode: one append.
            if (i + 16 <= token_str.items.len) {
                const v: Vec16 = token_str.items[i..][0..16].*;
                if (isPrintableBlock(v)) {
                    try output.appendSlice(allocator, token_str.items[i..][0..16]);
                    i += 16;
                    continue;
                }
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(token_str.items[i]) catch 1;
            const end = @min(i + cp_len, token_str.items.len);
            const cp = utf8_seq.decode(token_str.items[i..end]) orelse {
                try output.append(allocator, token_str.items[i]);
                i += 1;
                continue;
            };
            if (self.unicode_to_byte.get(cp)) |byte| {
                try output.append(allocator, byte);
            } else {
                // Not in mapping — output the raw UTF-8 bytes
                try output.appendSlice(allocator, token_str.items[i..end]);
            }
            i = end;
        }

        return output.toOwnedSlice(allocator);
    }

    /// One symbol in the BPE merge worklist. Symbols are always contiguous
    /// slices `input[start..end]` — merging adjacent symbols just extends the
    /// left node's range and unlinks the right, so no bytes are ever copied.
    /// `ver` invalidates stale heap candidates: any merge touching a node
    /// bumps its version, and a candidate is only applied when both stored
    /// versions still match.
    const BpeNode = struct {
        start: u32,
        end: u32,
        prev: i32,
        next: i32,
        ver: u32,
    };

    /// Candidate pair in the merge heap, ordered by (rank, left node index).
    /// Node indices are creation order = text order and merges never create
    /// nodes, so the secondary key reproduces the naive scan's leftmost-wins
    /// tie-break exactly.
    const BpeCand = struct {
        rank: u32,
        left: u32,
        right: u32,
        lver: u32,
        rver: u32,

        fn order(_: void, a: BpeCand, b: BpeCand) std.math.Order {
            if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
            return std.math.order(a.left, b.left);
        }
    };

    const BpeHeap = std.PriorityQueue(BpeCand, void, BpeCand.order);

    /// Reusable per-encode scratch buffers for byte-level pre-tokenization and BPE merging.
    /// Shared across words (and across segments in `encodeSpansRange`) so each encode pays
    /// O(1) steady-state allocations instead of per-word heap round-trips.
    const BpeScratch = struct {
        words: std.ArrayList([]const u8) = .empty,
        unicode_str: std.ArrayList(u8) = .empty,
        nodes: std.ArrayList(BpeNode) = .empty,
        heap: BpeHeap = .initContext({}),

        fn deinit(self: *BpeScratch, allocator: std.mem.Allocator) void {
            self.words.deinit(allocator);
            self.unicode_str.deinit(allocator);
            self.nodes.deinit(allocator);
            self.heap.deinit(allocator);
        }
    };

    fn bpePushCand(self: *const Tokenizer, allocator: std.mem.Allocator, heap: *BpeHeap, nodes: []const BpeNode, input: []const u8, l: u32, r: u32) !void {
        const pair = MergePair{
            .left = input[nodes[l].start..nodes[l].end],
            .right = input[nodes[r].start..nodes[r].end],
        };
        if (self.merge_ranks.get(pair)) |rank| {
            try heap.push(allocator, .{ .rank = rank, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver });
        }
    }

    /// Greedy BPE: repeatedly merge the lowest-ranked adjacent pair
    /// (leftmost on ties) until no pair has a rank. Heap + linked-list, O(n log n).
    /// Reuses `scratch.nodes` and `scratch.heap` across words (`input` may alias
    /// `scratch.unicode_str.items`) and appends merged token IDs directly into `out`.
    fn bpeMergeInto(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scratch: *BpeScratch,
        input: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        if (self.ignore_merges) if (self.vocab.get(input)) |id| {
            try out.append(allocator, id);
            return;
        };
        // Split into individual UTF-8 characters.
        scratch.nodes.clearRetainingCapacity();
        try scratch.nodes.ensureTotalCapacity(allocator, input.len);

        var idx: usize = 0;
        while (idx < input.len) {
            const char_len = std.unicode.utf8ByteSequenceLength(input[idx]) catch 1;
            const end = @min(idx + char_len, input.len);
            const i: i32 = @intCast(scratch.nodes.items.len);
            scratch.nodes.appendAssumeCapacity(.{
                .start = @intCast(idx),
                .end = @intCast(end),
                .prev = i - 1,
                .next = if (end < input.len) i + 1 else -1,
                .ver = 0,
            });
            idx = end;
        }

        if (scratch.nodes.items.len > 1) {
            scratch.heap.clearRetainingCapacity();
            for (0..scratch.nodes.items.len - 1) |j| {
                try self.bpePushCand(allocator, &scratch.heap, scratch.nodes.items, input, @intCast(j), @intCast(j + 1));
            }

            while (scratch.heap.pop()) |c| {
                const ns = scratch.nodes.items;
                if (ns[c.left].ver != c.lver or ns[c.right].ver != c.rver) continue;

                // Merge right into left: extend range, unlink right, invalidate
                // every candidate that referenced either node's old content.
                ns[c.left].end = ns[c.right].end;
                ns[c.left].ver += 1;
                ns[c.right].ver += 1;
                ns[c.left].next = ns[c.right].next;
                if (ns[c.right].next >= 0) ns[@intCast(ns[c.right].next)].prev = @intCast(c.left);

                if (ns[c.left].prev >= 0) try self.bpePushCand(allocator, &scratch.heap, ns, input, @intCast(ns[c.left].prev), c.left);
                if (ns[c.left].next >= 0) try self.bpePushCand(allocator, &scratch.heap, ns, input, c.left, @intCast(ns[c.left].next));
            }
        }

        // Map surviving symbols to vocab IDs.
        var cur: i32 = if (scratch.nodes.items.len > 0) 0 else -1;
        while (cur >= 0) : (cur = scratch.nodes.items[@intCast(cur)].next) {
            const n = scratch.nodes.items[@intCast(cur)];
            const sym = input[n.start..n.end];
            if (self.vocab.get(sym)) |id| {
                try out.append(allocator, id);
            } else {
                // Unknown token — try to encode individual bytes
                for (sym) |byte| {
                    const entry = byte_to_utf8[byte];
                    if (self.vocab.get(entry.slice())) |id| {
                        try out.append(allocator, id);
                    }
                }
            }
        }
    }

    /// Greedy BPE: repeatedly merge the lowest-ranked adjacent pair
    /// (leftmost on ties) until no pair has a rank. Heap + linked-list, O(n log n).
    fn bpeMerge(self: *const Tokenizer, allocator: std.mem.Allocator, input: []const u8) ![]u32 {
        var scratch: BpeScratch = .{};
        defer scratch.deinit(allocator);
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        try self.bpeMergeInto(allocator, &scratch, input, &ids);
        return ids.toOwnedSlice(allocator);
    }
};

/// GPT-2 pre-tokenization: splits text following the Qwen / Llama-3 / GPT-2
/// pre-tokenizer regex as a hand-rolled state machine. Each iteration picks
/// the FIRST matching pattern from the alternation, in declared order.
///
/// Reference (from `tokenizer.json` `pre_tokenizer.pretokenizers[0].pattern`):
///
///     (?i:'s|'t|'re|'ve|'m|'ll|'d)
///   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
///   | \p{N}
///   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
///   | \s*[\r\n]+
///   | \s+(?!\S)
///   | \s+
///
/// Critical priority rules vs. naïve "consume whitespace, then letters":
///   1. ` letter+` is one pre-token (pattern 2 with optional leading non-LN char).
///   2. ` punct+` is one pre-token (pattern 4 with optional leading space).
///   3. Multi-space `    word`: pattern 6 `\s+(?!\S)` matches all-but-last
///      whitespace (`   `), then pattern 2 picks up the last space + letters
///      as one combined ` word` pre-token. Getting this wrong adds extra
///      whitespace pre-tokens that the BPE stage cannot merge across, and
///      causes the model to see a perturbed prior on every subsequent word.
///   4. Digits are SINGLE-codepoint pre-tokens (pattern 3 = `\p{N}`, not
///      `\p{N}+`). `100` → three separate `1`, `0`, `0` pre-tokens.
/// `digit_group`: how many consecutive digits form one pre-token. 1 = the
/// Qwen/GPT-2 `\p{N}` rule; 3 = the DeepSeek-V4/Llama-3 `\p{N}{1,3}` rule
/// (greedy left-to-right groups). Parsed per model from tokenizer.json —
/// feeding a {1,3}-trained model per-digit pre-tokens puts every number
/// off-distribution (the echo-precision slip class: `1o` for `10`, split
/// digits, o-for-0 near-ties).
fn gpt2PreTokenize(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, words: *std.ArrayList([]const u8)) !void {
    return gpt2PreTokenizeRules(allocator, text, digit_group, .legacy, words);
}

fn gpt2PreTokenizeRules(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, rules: WordRules, words: *std.ArrayList([]const u8)) !void {
    var i: usize = 0;
    while (i < text.len) {
        const start = i;

        // ── Pattern 1: contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` ──
        if (text[i] == '\'' and i + 1 < text.len) {
            const next = std.ascii.toLower(text[i + 1]);
            if (next == 's' or next == 't' or next == 'm' or next == 'd') {
                i += 2;
                try words.append(allocator, text[start..i]);
                continue;
            }
            if (i + 2 < text.len) {
                const next2 = std.ascii.toLower(text[i + 2]);
                if ((next == 'r' and next2 == 'e') or
                    (next == 'v' and next2 == 'e') or
                    (next == 'l' and next2 == 'l'))
                {
                    i += 3;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
            }
        }

        // ── Pattern 2: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` ──
        // Optional 1 char that's NOT \r, NOT \n, NOT letter, NOT digit (so it
        // CAN be whitespace or punct), followed by 1+ letters/marks.
        if (matchOptionalNonLnnAndLetters(text, i, rules)) |new_i| {
            i = new_i;
            try words.append(allocator, text[start..i]);
            continue;
        }

        // ── Pattern 3: `\p{N}` or `\p{N}{1,3}` — up to digit_group digits ──
        if (numAt(text, i, rules)) {
            i += cpLenAt(text, i);
            var taken: u8 = 1;
            while (taken < digit_group) : (taken += 1) {
                if (i >= text.len or !numAt(text, i, rules)) break;
                i += cpLenAt(text, i);
            }
            try words.append(allocator, text[start..i]);
            continue;
        }

        // ── Pattern 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` ──
        // Optional 1 space + 1+ chars that are NOT whitespace, NOT letter,
        // NOT mark, NOT digit (i.e. punctuation/symbols), then optional \r\n.
        if (matchOptionalSpaceAndPunct(text, i, rules)) |new_i| {
            i = new_i;
            try words.append(allocator, text[start..i]);
            continue;
        }

        // ── Pattern 5: `\s*[\r\n]+` — whitespace ending in newline run ──
        if (matchRuleNewline(text, i, rules)) |new_i| {
            i = new_i;
            try words.append(allocator, text[start..i]);
            continue;
        }

        // ── Pattern 6: `\s+(?!\S)` — whitespace not followed by non-ws ──
        // Greedy match with backtrack: shortens by 1 if the next char is \S
        // so the trailing space gets handed to pattern 2/4 on the next pass.
        if (matchRuleTrailingWhitespace(text, i, rules)) |new_i| {
            i = new_i;
            try words.append(allocator, text[start..i]);
            continue;
        }

        // ── Pattern 7: `\s+` — fallback whitespace ──
        if (wsAt(text, i, rules)) {
            i = wsRunEnd(text, i, rules);
            try words.append(allocator, text[start..i]);
            continue;
        }

        // Fallback: single byte (unreachable in well-formed UTF-8 input).
        i += 1;
        try words.append(allocator, text[start..i]);
    }
}

/// Pattern 2: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`. Returns end position of
/// match, or null if no letters at the right place.
fn matchOptionalNonLnnAndLetters(text: []const u8, start: usize, rules: WordRules) ?usize {
    if (start >= text.len) return null;
    const b0 = text[start];

    // Try with the optional non-LNN char consumed: it must be neither letter nor digit nor CR/LF.
    if (!letterAt(text, start, rules) and !numAt(text, start, rules) and b0 != '\r' and b0 != '\n') {
        const after_opt = start + cpLenAt(text, start);
        if (after_opt < text.len and wordAt(text, after_opt, rules)) {
            return wordRunEnd(text, after_opt + cpLenAt(text, after_opt), rules);
        }
    }

    // Try with 0-length optional: text[start] must itself be a letter/mark.
    if (wordAt(text, start, rules)) return wordRunEnd(text, start + cpLenAt(text, start), rules);

    return null;
}

/// Pattern 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`. Optional ASCII space then
/// 1+ punct/symbol codepoints, then optional \r\n run. Returns end position
/// or null. The optional space MUST be exactly the byte ' ' (0x20), not
/// any other whitespace — matches Qwen's tokenizer.json regex literal.
fn matchOptionalSpaceAndPunct(text: []const u8, start: usize, rules: WordRules) ?usize {
    if (start >= text.len) return null;
    var p_start: usize = start;
    if (text[start] == ' ') p_start = start + 1;

    if (p_start >= text.len) return null;
    // Must be NOT whitespace, NOT letter, NOT mark, NOT digit.
    if (wsAt(text, p_start, rules) or wordAt(text, p_start, rules) or numAt(text, p_start, rules)) return null;

    var i: usize = punctRunEnd(text, p_start + cpLenAt(text, p_start), rules);
    // Optional trailing \r\n.
    while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
    return i;
}

/// Pattern 5: `\s*[\r\n]+`. Returns end position, or null if no \r\n found
/// after consuming \s*.
fn matchWhitespaceWithNewline(text: []const u8, start: usize) ?usize {
    var i: usize = start;
    const sp: Vec16 = @splat(' ');
    const tab: Vec16 = @splat('\t');
    const vt: Vec16 = @splat(0x0B);
    const ff: Vec16 = @splat(0x0C);
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        const non_nl_ws = maskOf(v == sp) | maskOf(v == tab) | maskOf(v == vt) | maskOf(v == ff);
        if (non_nl_ws == 0xFFFF) {
            i += 16;
            continue;
        }
        i += @ctz(~non_nl_ws);
        break;
    }
    while (i < text.len and isWhitespace(text[i]) and text[i] != '\r' and text[i] != '\n') i += 1;
    if (i >= text.len or (text[i] != '\r' and text[i] != '\n')) return null;
    const cr: Vec16 = @splat('\r');
    const lf: Vec16 = @splat('\n');
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        const nl = maskOf(v == cr) | maskOf(v == lf);
        if (nl == 0xFFFF) {
            i += 16;
            continue;
        }
        i += @ctz(~nl);
        break;
    }
    while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
    return i;
}

/// Pattern 6: `\s+(?!\S)`. Greedy match of all whitespace bytes, then
/// shortens by 1 if the next char is \S so the trailing space can be picked
/// up by pattern 2/4 on the next iteration. Returns null if there's only
/// one whitespace char and the next is \S (lookahead can't be satisfied).
fn matchTrailingWhitespace(text: []const u8, start: usize) ?usize {
    if (start >= text.len) return null;
    if (!isWhitespace(text[start])) return null;
    var end: usize = start;
    while (end + 16 <= text.len) {
        const v: Vec16 = text[end..][0..16].*;
        const ws = asciiWsMask(v);
        if (ws == 0xFFFF) {
            end += 16;
            continue;
        }
        end += @ctz(~ws);
        break;
    }
    while (end < text.len and isWhitespace(text[end])) end += 1;
    // text[start..end] is the maximal whitespace run starting at start.
    if (end == text.len) return end; // end of input — lookahead trivially OK
    // text[end] is non-whitespace (\S). Backtrack one whitespace char so
    // the position-after-match lands on a whitespace char (lookahead OK).
    if (end - start >= 2) return end - 1;
    return null;
}

fn isWhitespaceCp(cp: u21) bool {
    if (cp > 0xFF) return false;
    return isWhitespace(@intCast(cp));
}

/// Approximate `\p{M}` — combining marks. Coverage: common Latin/Greek/
/// Cyrillic combining marks (U+0300–U+036F), plus Hebrew/Arabic/Devanagari
/// combining ranges. Not exhaustive, but handles every codepoint our test
/// corpus encounters; expand if a non-ASCII model surfaces a false negative.
fn isMark(cp: u21) bool {
    if (cp >= 0x0300 and cp <= 0x036F) return true; // Combining diacritical marks
    if (cp >= 0x0483 and cp <= 0x0489) return true; // Cyrillic combining
    if (cp >= 0x0591 and cp <= 0x05BD) return true; // Hebrew points
    if (cp >= 0x064B and cp <= 0x065F) return true; // Arabic harakat
    if (cp >= 0x0670 and cp <= 0x0670) return true;
    if (cp >= 0x06D6 and cp <= 0x06DC) return true;
    if (cp >= 0x0900 and cp <= 0x097F) return true; // Devanagari (overlap with letters; harmless)
    if (cp >= 0x1AB0 and cp <= 0x1AFF) return true;
    if (cp >= 0x1DC0 and cp <= 0x1DFF) return true;
    if (cp >= 0x20D0 and cp <= 0x20FF) return true;
    if (cp >= 0xFE20 and cp <= 0xFE2F) return true;
    return false;
}

const CpInfo = struct { cp: u21, len: usize };

fn decodeCodepoint(text: []const u8, pos: usize) ?CpInfo {
    if (pos >= text.len) return null;
    const byte_len = std.unicode.utf8ByteSequenceLength(text[pos]) catch return CpInfo{ .cp = text[pos], .len = 1 };
    const end = @min(pos + byte_len, text.len);
    const cp = utf8_seq.decode(text[pos..end]) orelse return CpInfo{ .cp = text[pos], .len = 1 };
    return CpInfo{ .cp = cp, .len = end - pos };
}

fn isLetter(cp: u21) bool {
    // ASCII letters
    if (cp >= 'A' and cp <= 'Z') return true;
    if (cp >= 'a' and cp <= 'z') return true;
    // Common Unicode letter ranges
    if (cp >= 0xC0 and cp <= 0x024F) return true; // Latin Extended
    if (cp >= 0x0400 and cp <= 0x04FF) return true; // Cyrillic
    if (cp >= 0x4E00 and cp <= 0x9FFF) return true; // CJK
    if (cp >= 0x3040 and cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0xAC00 and cp <= 0xD7AF) return true; // Korean
    if (cp >= 0x0600 and cp <= 0x06FF) return true; // Arabic
    if (cp >= 0x0900 and cp <= 0x097F) return true; // Devanagari
    if (cp >= 0x0370 and cp <= 0x03FF) return true; // Greek
    return false;
}

fn isDigit(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isWhitespace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0B or c == 0x0C;
}

const Vec16 = @Vector(16, u8);
/// A 16-lane comparison result as a bitmask: lane `k` is bit `k`. Zig 0.17 has no bitwise
/// operators on `@Vector(16, bool)`, so every mask is folded into a `u16` first.
const Mask16 = u16;

inline fn maskOf(v: @Vector(16, bool)) Mask16 {
    return @bitCast(v);
}

/// Printable ASCII, 0x21..0x7E: the one range `byte_to_unicode` maps to itself, so a 16-byte
/// block of it is its own UTF-8 encoding and its own reverse-map decode.
inline fn printableMask(v: Vec16) Mask16 {
    return maskOf(v >= @as(Vec16, @splat('!'))) & maskOf(v <= @as(Vec16, @splat('~')));
}

inline fn isPrintableBlock(v: Vec16) bool {
    return printableMask(v) == 0xFFFF;
}

/// ASCII byte classes for the three predicates the pre-tokenizer asks per byte. For every
/// `cp < 0x80` all three rule sets agree: `ruleWord` is `a-z`/`A-Z`, `ruleWhitespace` is
/// `{09,0A,0B,0C,0D,20}` and `ruleNumber` is `0-9` (the test below proves it exhaustively),
/// so a block of 16 ASCII bytes is classified with vector compares alone.
const AsciiClass = packed struct(u8) {
    word: bool = false,
    ws: bool = false,
    num: bool = false,
    _pad: u5 = 0,
};

const ascii_class: [128]AsciiClass = blk: {
    @setEvalBranchQuota(20000);
    var t: [128]AsciiClass = @splat(.{});
    for (0..128) |b| t[b] = .{
        .word = (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z'),
        .ws = b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0B or b == 0x0C,
        .num = b >= '0' and b <= '9',
    };
    break :blk t;
};

inline fn wordAt(text: []const u8, pos: usize, rules: WordRules) bool {
    const b = text[pos];
    if (b < 0x80) return ascii_class[b].word;
    const c = decodeCodepoint(text, pos) orelse return false;
    return ruleWord(c.cp, rules);
}

inline fn wsAt(text: []const u8, pos: usize, rules: WordRules) bool {
    const b = text[pos];
    if (b < 0x80) return ascii_class[b].ws;
    const c = decodeCodepoint(text, pos) orelse return false;
    return ruleWhitespace(c.cp, rules);
}

inline fn numAt(text: []const u8, pos: usize, rules: WordRules) bool {
    const b = text[pos];
    if (b < 0x80) return ascii_class[b].num;
    const c = decodeCodepoint(text, pos) orelse return false;
    return ruleNumber(c.cp, rules);
}

/// `ruleLetter` only (a mark is not a letter), which is what pattern 2's optional char excludes.
inline fn letterAt(text: []const u8, pos: usize, rules: WordRules) bool {
    const b = text[pos];
    if (b < 0x80) return ascii_class[b].word;
    const c = decodeCodepoint(text, pos) orelse return false;
    return ruleLetter(c.cp, rules);
}

/// Length of the codepoint at `pos`, without decoding when it is ASCII.
inline fn cpLenAt(text: []const u8, pos: usize) usize {
    const b = text[pos];
    if (b < 0x80) return 1;
    return (decodeCodepoint(text, pos) orelse CpInfo{ .cp = b, .len = 1 }).len;
}

/// ASCII letters (`ruleWord` for `cp < 0x80`) as a mask.
inline fn asciiAlphaMask(v: Vec16) Mask16 {
    const lower = maskOf(v >= @as(Vec16, @splat('a'))) & maskOf(v <= @as(Vec16, @splat('z')));
    const upper = maskOf(v >= @as(Vec16, @splat('A'))) & maskOf(v <= @as(Vec16, @splat('Z')));
    return lower | upper;
}

/// ASCII whitespace (`ruleWhitespace` for `cp < 0x80`) as a mask.
inline fn asciiWsMask(v: Vec16) Mask16 {
    const sp = maskOf(v == @as(Vec16, @splat(' ')));
    const tab = maskOf(v == @as(Vec16, @splat('\t')));
    const nl = maskOf(v == @as(Vec16, @splat('\n')));
    const cr = maskOf(v == @as(Vec16, @splat('\r')));
    const vt = maskOf(v == @as(Vec16, @splat(0x0B)));
    const ff = maskOf(v == @as(Vec16, @splat(0x0C)));
    return sp | tab | nl | cr | vt | ff;
}

/// End of the `ruleWord` run starting at `start`. A 16-byte all-ASCII, all-letter block is a
/// whole run; the block that ends it is resolved with one `@ctz`.
fn wordRunEnd(text: []const u8, start: usize, rules: WordRules) usize {
    var i = start;
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        if (maskOf(v >= @as(Vec16, @splat(0x80))) != 0) break;
        const alpha = asciiAlphaMask(v);
        if (alpha == 0xFFFF) {
            i += 16;
            continue;
        }
        return i + @ctz(~alpha);
    }
    while (i < text.len and wordAt(text, i, rules)) i += cpLenAt(text, i);
    return i;
}

/// End of the `!ws && !word && !num` run starting at `start` (pattern 4's punct body).
fn punctRunEnd(text: []const u8, start: usize, rules: WordRules) usize {
    var i = start;
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        if (maskOf(v >= @as(Vec16, @splat(0x80))) != 0) break;
        const digit = maskOf(v >= @as(Vec16, @splat('0'))) & maskOf(v <= @as(Vec16, @splat('9')));
        const punct = ~(asciiWsMask(v) | digit | asciiAlphaMask(v));
        if (punct == 0xFFFF) {
            i += 16;
            continue;
        }
        return i + @ctz(~punct);
    }
    while (i < text.len) {
        if (wsAt(text, i, rules) or wordAt(text, i, rules) or numAt(text, i, rules)) break;
        i += cpLenAt(text, i);
    }
    return i;
}

/// End of the `ruleWhitespace` run starting at `start` (pattern 7's fallback).
fn wsRunEnd(text: []const u8, start: usize, rules: WordRules) usize {
    var i = start;
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        if (maskOf(v >= @as(Vec16, @splat(0x80))) != 0) break;
        const ws = asciiWsMask(v);
        if (ws == 0xFFFF) {
            i += 16;
            continue;
        }
        return i + @ctz(~ws);
    }
    while (i < text.len and wsAt(text, i, rules)) i += cpLenAt(text, i);
    return i;
}

/// Build the GPT-2 bytes_to_unicode mapping (256 entries).
fn buildBytesToUnicode() [256]u21 {
    var table: [256]u21 = undefined;
    var n: u21 = 256; // Next available unicode codepoint for unmapped bytes

    for (0..256) |b| {
        const byte: u8 = @intCast(b);
        // Printable ASCII range + some Latin-1 chars get identity mapping
        if ((byte >= '!' and byte <= '~') or
            (byte >= 0xA1 and byte <= 0xAC) or
            (byte >= 0xAE and byte <= 0xFF))
        {
            table[b] = @intCast(b);
        } else {
            // Non-printable bytes get mapped to codepoints starting at U+0100
            table[b] = n;
            n += 1;
        }
    }
    return table;
}

/// Pre-encoded UTF-8 sequence for one GPT-2 byte-to-unicode mapping entry.
/// Every codepoint from `buildBytesToUnicode()` is <= U+0143, so its UTF-8
/// encoding is always 1 or 2 bytes (`len` fits in `u2`).
const ByteUtf8 = struct {
    buf: [2]u8,
    len: u2,

    inline fn slice(self: *const ByteUtf8) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Comptime GPT-2 byte -> UTF-8 lookup table built directly from `buildBytesToUnicode()`.
const byte_to_utf8: [256]ByteUtf8 = blk: {
    @setEvalBranchQuota(4000);
    const cp_table = buildBytesToUnicode();
    var table: [256]ByteUtf8 = undefined;
    for (0..256) |b| {
        var tmp: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp_table[b], &tmp) catch unreachable;
        if (n != 1 and n != 2) @compileError("GPT-2 byte_to_unicode codepoint must encode to 1 or 2 UTF-8 bytes");
        table[b] = .{
            .buf = .{ tmp[0], if (n == 2) tmp[1] else 0 },
            .len = @intCast(n),
        };
    }
    break :blk table;
};

/// Parse tokenizer.json (falling back to tokenizer-compat/tokenizer.json for checkpoints such as Qwen4
/// that keep a fast BPE tokenizer in a compatibility subdirectory) and return a Tokenizer.
pub fn loadTokenizer(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
    defer allocator.free(path);

    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => blk: {
            const compat = try std.fmt.allocPrint(allocator, "{s}/tokenizer-compat/tokenizer.json", .{model_dir});
            defer allocator.free(compat);
            break :blk std.Io.Dir.openFileAbsolute(io, compat, .{}) catch |cerr| switch (cerr) {
                error.NotDir => return error.FileNotFound,
                else => return cerr,
            };
        },
        else => return err,
    };
    defer file.close(io);

    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    const content = try reader_state.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024));
    defer allocator.free(content);
    return parseTokenizerContent(io, allocator, content);
}

/// Load a byte-level BPE tokenizer from the SLOW HF format (`vocab.json` +
/// `merges.txt`), for checkpoints that ship no `tokenizer.json` (e.g.
/// Qwen3-TTS). Synthesizes the equivalent `tokenizer.json` content and reuses
/// `parseTokenizerContent` so arena lifetime is handled identically.
pub fn loadTokenizerSlow(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const vocab_path = try std.fmt.allocPrint(allocator, "{s}/vocab.json", .{model_dir});
    defer allocator.free(vocab_path);
    const vocab_json = try readFileAllocTok(io, allocator, vocab_path);
    defer allocator.free(vocab_json);

    const merges_path = try std.fmt.allocPrint(allocator, "{s}/merges.txt", .{model_dir});
    defer allocator.free(merges_path);
    const merges_txt = try readFileAllocTok(io, allocator, merges_path);
    defer allocator.free(merges_txt);

    // Read as one JSON value and written back, so its text cannot add keys of its own to the document built here.
    // Back the short-lived JSON AST with `page_allocator` and unmap it before `parseTokenizerContent` parses the
    // synthesized document so the two page-backed ASTs never overlap in RSS.
    const vocab_text = blk: {
        const vocab = std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, vocab_json, .{}) catch return badKey("vocab.json", "one JSON object");
        defer vocab.deinit();
        if (vocab.value != .object) return badKey("vocab.json", "one JSON object");
        break :blk try std.json.Stringify.valueAlloc(allocator, vocab.value, .{});
    };
    defer allocator.free(vocab_text);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator, "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":");
    try buf.appendSlice(allocator, vocab_text);
    try buf.appendSlice(allocator, ",\"merges\":[");
    var first = true;
    var lines = std.mem.splitScalar(u8, merges_txt, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!first) try buf.append(allocator, ',');
        first = false;
        try buf.append(allocator, '"');
        try appendJsonEscapedTok(allocator, &buf, line);
        try buf.append(allocator, '"');
    }
    try buf.appendSlice(allocator, "]}}");
    return parseTokenizerContent(io, allocator, buf.items);
}

fn readFileAllocTok(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var rb: [4096]u8 = undefined;
    var rs = file.reader(io, &rb);
    return rs.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024));
}

fn appendJsonEscapedTok(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |c| switch (c) {
        '"' => try buf.appendSlice(allocator, "\\\""),
        '\\' => try buf.appendSlice(allocator, "\\\\"),
        else => {
            if (c < 0x20) {
                var tmp: [8]u8 = undefined;
                try buf.appendSlice(allocator, std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c}) catch unreachable);
            } else try buf.append(allocator, c);
        },
    };
}

/// Try the fast `tokenizer.json` format, falling back to slow vocab.json+merges.txt.
pub fn loadTokenizerAny(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    return loadTokenizer(io, allocator, model_dir) catch |e| {
        if (e == error.FileNotFound) return loadTokenizerSlow(io, allocator, model_dir);
        return e;
    };
}

/// A key of `tokenizer.json` that the load cannot read: named in a `[load]` line, and the load fails.
fn badKey(key: []const u8, want: []const u8) error{InvalidTokenizerJson} {
    log.err("[load] tokenizer.json: {s} is missing or not {s}\n", .{ key, want });
    return error.InvalidTokenizerJson;
}

fn objectAt(v: ?std.json.Value, key: []const u8) error{InvalidTokenizerJson}!std.json.ObjectMap {
    const o = v orelse return badKey(key, "an object");
    return if (o == .object) o.object else badKey(key, "an object");
}

fn idAt(v: ?std.json.Value, key: []const u8) error{InvalidTokenizerJson}!u32 {
    const i = v orelse return badKey(key, "an id");
    if (i != .integer) return badKey(key, "an id");
    return std.math.cast(u32, i.integer) orelse badKey(key, "an id from 0 to 2^32-1");
}

fn copyPool(pool: []u8, cursor: *usize, src: []const u8) []const u8 {
    const dst = pool[cursor.*..][0..src.len];
    @memcpy(dst, src);
    cursor.* += src.len;
    return dst;
}

/// Parse a `tokenizer.json`-shaped JSON document into a `Tokenizer`. Split out
/// from `loadTokenizer` so the slow-format loader (`loadTokenizerSlow`) can feed
/// synthesized content. The temporary ~280 MB `std.json.Value` AST arena is backed
/// by `std.heap.page_allocator` and unmapped immediately before returning; all
/// retained string bytes live in a single compact `string_pool` owned by `allocator`.
/// The tokenizer owns every part from the start, so a failed load is its one `deinit`.
pub fn parseTokenizerContent(io: std.Io, allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
    var sw = io_util.Stopwatch.init(io);
    var tok = Tokenizer.initEmpty(allocator);
    errdefer tok.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, content, .{});
    defer parsed.deinit();
    log.info("  parsed tokenizer ({d} MB) in {d}ms\n", .{ content.len / (1024 * 1024), sw.read() / std.time.ns_per_ms });

    const root = try objectAt(parsed.value, "the root");
    const model_obj = try objectAt(root.get("model"), "model");
    const vocab_obj = try objectAt(model_obj.get("vocab"), "model.vocab");

    const merges_items: []const std.json.Value = if (model_obj.get("merges")) |merges_val| blk: {
        if (merges_val != .array) return badKey("model.merges", "an array");
        break :blk merges_val.array.items;
    } else &.{};
    const added_items: []const std.json.Value = if (root.get("added_tokens")) |at_val| blk: {
        if (at_val != .array) return badKey("added_tokens", "an array");
        break :blk at_val.array.items;
    } else &.{};

    // Pass 1: validate structure and compute exact byte size for the compact string pool.
    var pool_bytes: usize = 0;
    {
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            _ = try idAt(entry.value_ptr.*, "a model.vocab value");
            pool_bytes = std.math.add(usize, pool_bytes, entry.key_ptr.len) catch return error.OutOfMemory;
        }
    }
    for (merges_items) |merge_val| {
        const pair = parseMergePair(merge_val) orelse continue;
        if (!vocab_obj.contains(pair.left)) pool_bytes = std.math.add(usize, pool_bytes, pair.left.len) catch return error.OutOfMemory;
        if (!vocab_obj.contains(pair.right)) pool_bytes = std.math.add(usize, pool_bytes, pair.right.len) catch return error.OutOfMemory;
    }
    for (added_items) |token_val| {
        const obj = try objectAt(token_val, "an added_tokens item");
        const content_v = obj.get("content") orelse return badKey("an added_tokens content", "a string");
        if (content_v != .string) return badKey("an added_tokens content", "a string");
        // An empty special matches everywhere and nowhere: a pack that has one is malformed.
        if (content_v.string.len == 0) return badKey("an added_tokens content", "a non-empty string");
        _ = try idAt(obj.get("id"), "an added_tokens id");
        pool_bytes = std.math.add(usize, pool_bytes, content_v.string.len) catch return error.OutOfMemory;
    }

    tok.borrowed_strings = true;
    const pool: []u8 = if (pool_bytes > 0) try allocator.alloc(u8, pool_bytes) else &.{};
    tok.string_pool = pool;
    var cursor: usize = 0;

    // Vocab keys live in `tok.string_pool` (single allocation, no per-entry dupe). Pre-size to avoid rehashing.
    try tok.vocab.ensureTotalCapacity(@intCast(vocab_obj.count()));
    try tok.id_to_token.ensureTotalCapacity(@intCast(vocab_obj.count()));
    sw = io_util.Stopwatch.init(io);
    var vit = vocab_obj.iterator();
    while (vit.next()) |entry| {
        const key = copyPool(pool, &cursor, entry.key_ptr.*);
        const id = try idAt(entry.value_ptr.*, "a model.vocab value");
        try tok.vocab.put(key, id);
        try tok.id_to_token.put(id, key);
    }
    log.info("  loaded {d} vocab entries in {d}ms\n", .{ tok.vocab.count(), sw.read() / std.time.ns_per_ms });

    // Merges: reuse already-pooled vocab strings when present, otherwise pack into `tok.string_pool`.
    if (merges_items.len > 0) {
        try tok.merge_ranks.ensureTotalCapacity(@intCast(merges_items.len));
        sw = io_util.Stopwatch.init(io);
        for (merges_items, 0..) |merge_val, rank| {
            // Two on-disk formats: newer HF tokenizers store each merge as a
            // 2-element array `["a","b"]` (Qwen3, Gemma 4); older / GPT-2-style
            // exports store it as a single space-joined string `"a b"` (Qwen2.5,
            // many Llama/Mistral). `parseMergePair` handles both.
            const pair = parseMergePair(merge_val) orelse continue;
            const left = tok.vocab.getKey(pair.left) orelse copyPool(pool, &cursor, pair.left);
            const right = tok.vocab.getKey(pair.right) orelse copyPool(pool, &cursor, pair.right);
            try tok.merge_ranks.put(.{ .left = left, .right = right }, @intCast(rank));
        }
        log.info("  loaded {d} merges in {d}ms\n", .{ tok.merge_ranks.count(), sw.read() / std.time.ns_per_ms });
    }

    var flagged = std.ArrayList(FlaggedSpecial).empty;
    defer flagged.deinit(allocator);
    var added = std.ArrayList(FlaggedSpecial).empty;
    defer added.deinit(allocator);
    if (added_items.len > 0) try tok.added_ids.ensureTotalCapacity(allocator, @intCast(added_items.len));
    for (added_items) |token_val| {
        const obj = try objectAt(token_val, "an added_tokens item");
        const content_v = obj.get("content") orelse return badKey("an added_tokens content", "a string");
        if (content_v != .string or content_v.string.len == 0) return badKey("an added_tokens content", "a non-empty string");
        const content_str = copyPool(pool, &cursor, content_v.string);
        const id = try idAt(obj.get("id"), "an added_tokens id");
        // Include ALL added tokens (both special=true and special=false like <think>, <tool_call>)
        // so they are tokenized as single atomic units.
        try tok.special_tokens.put(content_str, id);
        try tok.added_ids.put(allocator, id, {});
        try added.append(allocator, .{ .id = id, .content = content_str });
        // `special: true` entries additionally feed reserved-output suppression (see `reservedOutputIds`).
        if (obj.get("special")) |sv| {
            if (sv == .bool and sv.bool) try flagged.append(allocator, .{ .id = id, .content = content_str });
        }
        if (!tok.id_to_token.contains(id)) try tok.id_to_token.put(id, content_str);
    }
    std.debug.assert(cursor == pool.len);
    tok.flagged_specials = try flagged.toOwnedSlice(allocator);
    std.mem.sort(FlaggedSpecial, added.items, {}, struct {
        fn lessThan(_: void, a: FlaggedSpecial, b: FlaggedSpecial) bool {
            return a.id < b.id;
        }
    }.lessThan);
    // Deduplicate sorted ids keeping latest entry if any id appeared twice (matches Python dict assignment).
    var write_idx: usize = 0;
    for (added.items) |item| {
        if (write_idx > 0 and added.items[write_idx - 1].id == item.id) {
            added.items[write_idx - 1] = item;
        } else {
            added.items[write_idx] = item;
            write_idx += 1;
        }
    }
    added.items.len = write_idx;
    tok.added_tokens = try added.toOwnedSlice(allocator);
    aliasOpensourceTags(&tok) catch return error.OutOfMemory;

    // Try to find BOS/EOS from common special token patterns
    const sp = &tok.special_tokens;
    tok.bos_id = sp.get("<bos>") orelse sp.get("<|startoftext|>") orelse sp.get("[CLS]");
    tok.eos_id = sp.get("<eos>") orelse sp.get("<|im_end|>") orelse sp.get("<|endoftext|>") orelse sp.get("[SEP]");

    for (0..256) |b| try tok.unicode_to_byte.put(tok.byte_to_unicode[b], @intCast(b));

    log.info("Tokenizer loaded: {d} vocab, {d} merges, {d} special tokens\n", .{
        tok.vocab.count(),
        tok.merge_ranks.count(),
        tok.special_tokens.count(),
    });

    if (root.get("pre_tokenizer")) |pt| {
        tok.digit_group = digitGroupFromPreTokenizer(pt);
        tok.pretok_style = arch_chat.pretokStyleOf(pt);
        tok.word_rules = wordRulesFromPreTokenizer(pt);
    }
    tok.ignore_merges = if (model_obj.get("ignore_merges")) |v| v == .bool and v.bool else false;
    tok.nfc_input = if (declaredNode(root, "normalizer")) |n| std.mem.eql(u8, componentType(n), "NFC") else false;
    if (tok.nfc_input) log.info("[load] tokenizer.json normalizer NFC: applied to request text, never to a reply\n", .{});
    const unapplied = try unappliedComponents(allocator, root, &tok);
    defer allocator.free(unapplied);
    if (unapplied.len > 0) log.info("[load] tokenizer.json components the engine does not apply: {s}\n", .{unapplied});
    try tok.indexSpecials();
    return tok;
}

fn declaredNode(root: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = root.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn componentType(node: std.json.Value) []const u8 {
    if (node != .object) return "unnamed";
    const ty = node.object.get("type") orelse return "unnamed";
    return if (ty == .string) ty.string else "unnamed";
}

/// A `Sequence` normalizer of no steps: it changes no text, so there is nothing to apply.
fn emptySequence(node: std.json.Value) bool {
    if (!std.mem.eql(u8, componentType(node), "Sequence")) return false;
    const steps = node.object.get("normalizers") orelse return false;
    return steps == .array and steps.array.items.len == 0;
}

/// The pipeline parts a tokenizer.json declares that this reader does not honour: it encodes byte-level BPE with
/// the word rules it recognised and decodes byte-level, whatever the file says.
fn unappliedComponents(allocator: std.mem.Allocator, root: std.json.ObjectMap, tok: *const Tokenizer) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    if (declaredNode(root, "normalizer")) |n| if (!tok.nfc_input and !emptySequence(n)) try appendComponent(allocator, &out, "normalizer", componentType(n));
    if (tok.word_rules == .legacy and tok.pretok_style == .gpt2) {
        const ty = if (declaredNode(root, "pre_tokenizer")) |pt| componentType(pt) else "absent";
        try appendComponent(allocator, &out, "pre_tokenizer (read with the legacy word rules)", ty);
    }
    for ([_][]const u8{ "decoder", "post_processor" }) |key| {
        if (declaredNode(root, key)) |c| {
            if (!std.mem.eql(u8, componentType(c), "ByteLevel")) try appendComponent(allocator, &out, key, componentType(c));
        }
    }
    return out.toOwnedSlice(allocator);
}

fn appendComponent(allocator: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, ty: []const u8) !void {
    if (out.items.len > 0) try out.appendSlice(allocator, "; ");
    try out.print(allocator, "{s} {s}", .{ key, ty });
}

/// Digits per pre-token from the tokenizer.json `pre_tokenizer` spec: a
/// `Split` rule (top-level or inside a `Sequence`) whose regex is exactly
/// `\p{N}{1,3}` selects 3-digit grouping; anything else keeps the GPT-2
/// single-digit rule. Deliberately exact-match — an unrecognized digit rule
/// keeps the conservative behavior rather than guessing.
fn digitGroupFromPreTokenizer(pt: std.json.Value) u8 {
    if (pt != .object) return 1;
    if (splitRegexIsDigits13(pt)) return 3;
    var group: u8 = 1;
    if (pt.object.get("pretokenizers")) |list| {
        if (list == .array) {
            for (list.array.items) |sub| {
                if (sub != .object) continue;
                if (splitRegexIsDigits13(sub)) group = 3;
                // A later `Digits(individual_digits)` rule re-splits every
                // group the {1,3} rule formed (Spark-X2.5).
                if (isIndividualDigitsRule(sub)) group = 1;
            }
        }
    }
    return group;
}

fn isIndividualDigitsRule(node: std.json.Value) bool {
    const t = node.object.get("type") orelse return false;
    if (t != .string or !std.mem.eql(u8, t.string, "Digits")) return false;
    const ind = node.object.get("individual_digits") orelse return false;
    return ind == .bool and ind.bool;
}

/// The digit rule is a BRANCH, not necessarily the whole pattern: DeepSeek-V4
/// gives `\p{N}{1,3}` its own Split entry, while GLM buries it in one combined
/// alternation. An exact-match test reads the combined spelling as per-digit,
/// which puts every number in the prompt off-distribution.
fn splitRegexIsDigits13(node: std.json.Value) bool {
    const rx = pretok_json.splitRegexOf(node) orelse return false;
    return std.mem.indexOf(u8, rx, "\\p{N}{1,3}") != null;
}

/// Parse one BPE merge entry, accepting both on-disk formats:
///   - 2-element array `["left","right"]` (newer HF: Qwen3, Gemma 4)
///   - space-joined string `"left right"` (GPT-2-style: Qwen2.5, many Llama/Mistral)
/// Returns null for malformed entries (skip). The returned slices borrow from
/// `merge_val`'s backing arena, same lifetime as the array-format halves.
fn parseMergePair(merge_val: std.json.Value) ?Tokenizer.MergePair {
    switch (merge_val) {
        .array => |pair| {
            if (pair.items.len < 2) return null;
            if (pair.items[0] != .string or pair.items[1] != .string) return null;
            return .{ .left = pair.items[0].string, .right = pair.items[1].string };
        },
        .string => |s| {
            // Split on the FIRST space: byte-level BPE encodes spaces as 'Ġ',
            // so neither half contains a literal space separator.
            const sp = std.mem.indexOfScalar(u8, s, ' ') orelse return null;
            return .{ .left = s[0..sp], .right = s[sp + 1 ..] };
        },
        else => return null,
    }
}

// ── Tests ──

/// A byte-level tokenizer spelling every byte as its own token, plus `specials`
/// as atomic ids from 256 up. Strings live in `arena`.
/// Test builds: a byte tokenizer holding a served pack's added tokens (`fixtures/chat_added_tokens.json`), each at its
/// pack id plus 256 (past the byte ids) and flagged as the pack flags it, with the ids of the pack's stops.
pub const PackTokenizer = struct { tok: Tokenizer, stops: []const u32 };

pub fn packTokenizerForTests(a: std.mem.Allocator, arena: std.mem.Allocator, pack: []const u8) !PackTokenizer {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, @embedFile("../fixtures/chat_added_tokens.json"), .{});
    const entry = (parsed.object.get(pack) orelse return error.UnknownPack).object;
    const added = entry.get("added").?.array.items;
    var tok = try byteTokenizerForTests(a, arena, &.{});
    errdefer deinitTestTokenizer(&tok);
    var flagged = std.ArrayList(FlaggedSpecial).empty;
    for (added) |row| {
        const content = row.array.items[0].string;
        const id: u32 = @intCast(row.array.items[1].integer + 256);
        try tok.special_tokens.put(content, id);
        try tok.added_ids.put(a, id, {});
        try tok.id_to_token.put(id, content);
        if (row.array.items[2].bool) try flagged.append(arena, .{ .id = id, .content = content });
    }
    tok.flagged_specials = flagged.items;
    try tok.indexSpecials();
    var stops = std.ArrayList(u32).empty;
    for (entry.get("stops").?.array.items) |s| try stops.append(arena, tok.special_tokens.get(s.string).?);
    return .{ .tok = tok, .stops = stops.items };
}

pub fn byteTokenizerForTests(a: std.mem.Allocator, arena: std.mem.Allocator, specials: []const []const u8) !Tokenizer {
    var tok = Tokenizer.initEmpty(a);
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
        const s = try arena.dupe(u8, buf[0..n]);
        try tok.vocab.put(s, @intCast(b));
        try tok.id_to_token.put(@intCast(b), s);
        try tok.unicode_to_byte.put(tok.byte_to_unicode[b], @intCast(b));
    }
    for (specials, 0..) |sp, i| {
        const id: u32 = @intCast(256 + i);
        try tok.special_tokens.put(sp, id);
        try tok.added_ids.put(a, id, {});
        try tok.id_to_token.put(id, sp);
    }
    try tok.indexSpecials();
    return tok;
}

pub fn deinitTestTokenizer(tok: *Tokenizer) void {
    // A pack tokenizer's flagged list lives in the caller's arena.
    tok.flagged_specials = &.{};
    tok.freeLoadIndexes();
    tok.added_ids.deinit(tok.allocator);
    tok.vocab.deinit();
    tok.id_to_token.deinit();
    tok.merge_ranks.deinit();
    tok.special_tokens.deinit();
    tok.unicode_to_byte.deinit();
}

const testing = std.testing;

test "speller: a run decodes to its bytes, an added token bounds it, and an id with no text is refused, never read as nothing" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(std.testing.allocator, arena_state.allocator(), &.{"<|im_end|>"});
    defer deinitTestTokenizer(&tok);
    const sp = tok.speller();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try sp.decode(sp.ctx, std.testing.allocator, &.{ 'o', 'k', '\n' }, &out);
    try std.testing.expectEqualStrings("ok\n", out.items);
    try std.testing.expect(sp.is_special(sp.ctx, 256) and !sp.is_special(sp.ctx, 'o') and !sp.is_special(sp.ctx, 9999));
    try std.testing.expectError(error.TokenWithoutText, sp.decode(sp.ctx, std.testing.allocator, &.{ 'o', 9999 }, &out));
    // Decoding into a pre-reserved buffer allocates zero intermediate heap slices.
    try out.ensureTotalCapacity(std.testing.allocator, 64);
    out.clearRetainingCapacity();
    try sp.decode(sp.ctx, std.testing.failing_allocator, &.{ 'o', 'k', '\n' }, &out);
    try std.testing.expectEqualStrings("ok\n", out.items);
}

test "isAddedId: tracks every added token id directly, even with duplicate content strings" {
    const a = testing.allocator;
    const raw =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        \\ "added_tokens": [
        \\   {"id": 100, "content": "<dup>", "special": true},
        \\   {"id": 101, "content": "<dup>", "special": true},
        \\   {"id": 102, "content": "<think>", "special": false}
        \\ ],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, raw);
    defer tok.deinit();
    try testing.expect(!tok.isAddedId(0));
    try testing.expect(!tok.isAddedId(1));
    try testing.expect(tok.isAddedId(100));
    try testing.expect(tok.isAddedId(101));
    try testing.expect(tok.isAddedId(102));
}

test "tokenHasNewline: byte-level spells the line break as U+010A" {
    var bl = Tokenizer.initEmpty(std.testing.allocator);
    defer bl.deinit();
    try bl.id_to_token.put(1, "\u{010A}\u{0120}\u{0120}return");
    try bl.id_to_token.put(2, "\u{0120}return");
    try std.testing.expect(bl.tokenHasNewline(1));
    try std.testing.expect(!bl.tokenHasNewline(2));
    try std.testing.expect(!bl.tokenHasNewline(3));
}

test "encode special-token scan: earliest match, longest tie-break, adjacency" {
    // Characterization for the special-token splitter in `encode` — pins the
    // exact semantics (earliest occurrence wins; at the same position the
    // LONGEST special wins; adjacent specials produce no empty segments) so
    // the O(text) bucketed scan that replaced the per-special re-search
    // (12 s per 66 KB prompt on gemma-3's 6415-special vocab) can't drift.
    const allocator = testing.allocator;

    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("b", 2);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    try id_to_token.put(1, "a");
    try id_to_token.put(2, "b");

    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();
    try special_tokens.put("<tok>", 90);
    try special_tokens.put("<tok>x", 91);
    try special_tokens.put("<s>", 92);
    try special_tokens.put("<u>", 93);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();

    var tok = Tokenizer{
        .vocab = vocab,
        .id_to_token = id_to_token,
        .merge_ranks = merge_ranks,
        .allocator = allocator,
        .special_tokens = special_tokens,
        .byte_to_unicode = buildBytesToUnicode(),
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
    };
    defer tok.unicode_to_byte.deinit();

    // Longest tie-break: "<tok>x" and "<tok>" both match at position 1 —
    // the longer one must win.
    {
        const ids = try tok.encode(allocator, "a<tok>xb");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 91, 2 }, ids);
    }
    // Adjacent specials, special at start, trailing text.
    {
        const ids = try tok.encode(allocator, "<s><s>a");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 92, 92, 1 }, ids);
    }
    // Earliest occurrence wins regardless of hashmap iteration order.
    {
        const ids = try tok.encode(allocator, "b<u>a<s>");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 2, 93, 1, 92 }, ids);
    }
    // No specials present at all: whole text is one segment.
    {
        const ids = try tok.encode(allocator, "ab");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 2 }, ids);
    }
    // Special token at the very end, nothing after it.
    {
        const ids = try tok.encode(allocator, "a<s>");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 92 }, ids);
    }
}

// Helper for pre-tokenizer tests: run gpt2PreTokenize and compare the
// emitted word strings to an expected slice. Owns the dupe'd word memory.
fn expectPreTokens(allocator: std.mem.Allocator, input: []const u8, expected: []const []const u8) !void {
    return expectPreTokensG(allocator, input, 1, expected);
}

fn expectPreTokensG(allocator: std.mem.Allocator, input: []const u8, digit_group: u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(allocator);
    try gpt2PreTokenize(allocator, input, digit_group, &words);
    if (words.items.len != expected.len) {
        std.debug.print("\n  pre-tokenize on {s}: got {d} words, expected {d}\n", .{
            input, words.items.len, expected.len,
        });
        for (words.items, 0..) |w, i| std.debug.print("    [{d}] {s}\n", .{ i, w });
        return error.WordCountMismatch;
    }
    for (words.items, expected, 0..) |got, want, idx| {
        if (!std.mem.eql(u8, got, want)) {
            std.debug.print("\n  pre-tokenize {s}: word[{d}] got `{s}` want `{s}`\n", .{
                input, idx, got, want,
            });
            return error.WordContentMismatch;
        }
    }
}

test "gpt2PreTokenize: multi-space + identifier" {
    // Regression: HF tokenizes `    total = 0` as
    //   ['   ', ' total', ' =', ' ', '0']
    // — the trailing space of the leading run joins with the next word, and
    // single-digit pre-tokens are emitted one at a time. The previous impl
    // emitted 4-space, identifier, single-space, =, single-space, 0 — six
    // words instead of five, with the model receiving a perturbed prior on
    // every subsequent word. Found via byte-diff against a reference tokenizer.
    try expectPreTokens(testing.allocator, "    total = 0", &.{
        "   ", " total", " =", " ", "0",
    });
}

test "gpt2PreTokenize: leading space combines with letters" {
    // Pattern 2 absorbs the optional leading non-LN char.
    try expectPreTokens(testing.allocator, " total", &.{" total"});
    try expectPreTokens(testing.allocator, "def total", &.{ "def", " total" });
}

test "ignore_merges: a word the vocab holds whole is one token, whatever the merges reach" {
    // HF BPE `ignore_merges` (Llama-3 / GLM): the vocab entry wins over the merge chain.
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    for ([_][]const u8{ "_", "t", "o", "k", "e", "n", "s", "_t", "ok", "ens", "_tokens" }, 0..) |w, i| try vocab.put(w, @intCast(i));
    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "_", .right = "t" }, 0);
    try merge_ranks.put(.{ .left = "o", .right = "k" }, 1);
    try merge_ranks.put(.{ .left = "e", .right = "n" }, 2);
    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();
    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    tok.ignore_merges = true;
    const whole = try tok.bpeMerge(allocator, "_tokens");
    defer allocator.free(whole);
    try testing.expectEqualSlices(u32, &[_]u32{10}, whole);

    tok.ignore_merges = false;
    const merged = try tok.bpeMerge(allocator, "_tokens");
    defer allocator.free(merged);
    try testing.expect(merged.len > 1);
}

test "gpt2PreTokenize: leading space combines with punctuation" {
    // Pattern 4 is ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`.
    try expectPreTokens(testing.allocator, " =", &.{" ="});
    try expectPreTokens(testing.allocator, " += foo", &.{ " +=", " foo" });
    // Multi-punct with leading space.
    try expectPreTokens(testing.allocator, " *=", &.{" *="});
}

test "gpt2PreTokenize: digits are single-codepoint pre-tokens" {
    // Pattern 3 is `\p{N}` (no `+`), so each digit is its own pre-token.
    // BPE will not merge across pre-tokens, so this drives final token IDs.
    try expectPreTokens(testing.allocator, "100", &.{ "1", "0", "0" });
    try expectPreTokens(testing.allocator, " 100", &.{ " ", "1", "0", "0" });
}

test "gpt2PreTokenize: {1,3} digit groups when the spec declares them (DSV4 class)" {
    // DeepSeek-V4's tokenizer.json isolates digit runs with `\p{N}{1,3}` —
    // greedy left-to-right groups of up to three. Our per-digit splitting fed
    // the model an alien segmentation of every number: the ROOT CAUSE of the
    // echo-precision slip class (`1o` for `10`, o-for-0, split digits) that
    // was chased through expert quantization for days. Reference HF ids for
    // "1048576": [104][857][6]; our per-digit split can never produce them.
    try expectPreTokensG(testing.allocator, "1048576", 3, &.{ "104", "857", "6" });
    try expectPreTokensG(testing.allocator, "100", 3, &.{"100"});
    try expectPreTokensG(testing.allocator, " 100 units", 3, &.{ " ", "100", " units" });
    try expectPreTokensG(testing.allocator, "26.7.12", 3, &.{ "26", ".", "7", ".", "12" });
    try expectPreTokensG(testing.allocator, "v2", 3, &.{ "v", "2" });
    // group 1 keeps the Qwen behavior byte-identical
    try expectPreTokensG(testing.allocator, "1048576", 1, &.{ "1", "0", "4", "8", "5", "7", "6" });
}

test "tokenizer.json digit-group parse: a trailing Digits(individual) rule overrides {1,3} back to 1" {
    // Spark-X2.5: DeepSeek's {1,3} Split followed by a `Digits` pretokenizer
    // with individual_digits — the later rule re-splits every group.
    const json =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\  {"type":"Digits","individual_digits":true},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(parsed.value));
}

test "tokenizer.json digit-group parse: {1,3} Split rule sets digit_group 3" {
    const json_13 =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var p1 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_13, .{});
    defer p1.deinit();
    try testing.expectEqual(@as(u8, 3), digitGroupFromPreTokenizer(p1.value));

    const json_single =
        \\{"type":"ByteLevel"}
    ;
    var p2 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_single, .{});
    defer p2.deinit();
    try testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(p2.value));
}

test "tokenizer.json digit-group parse: {1,3} inside a COMBINED Split regex" {
    // One alternation carries the digit rule as a branch, so an exact-match
    // detector reads it as per-digit and every number in the prompt goes
    // off-distribution ("973, 162" served as '9','7','3' / '1','6','2' against
    // HF's '973' / '162').
    const json_combined =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var p3 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_combined, .{});
    defer p3.deinit();
    try testing.expectEqual(@as(u8, 3), digitGroupFromPreTokenizer(p3.value));

    // A tokenizer with no digit rule at all still groups per digit.
    const json_no_digits =
        \\{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"},"behavior":"Isolated","invert":false}
    ;
    var p4 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_no_digits, .{});
    defer p4.deinit();
    try testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(p4.value));
}

test "gpt2PreTokenize: newline run after whitespace" {
    // Pattern 5 `\s*[\r\n]+` consumes leading spaces along with the newline.
    try expectPreTokens(testing.allocator, "x\n", &.{ "x", "\n" });
    try expectPreTokens(testing.allocator, "x   \n", &.{ "x", "   \n" });
    try expectPreTokens(testing.allocator, "x\n\n", &.{ "x", "\n\n" });
}

test "gpt2PreTokenize: trailing whitespace at end of input" {
    // Pattern 6 trivially matches when end-of-input satisfies the lookahead.
    try expectPreTokens(testing.allocator, "x   ", &.{ "x", "   " });
}

test "gpt2PreTokenize: full Python snippet matches HF reference" {
    // Reference output produced by the HuggingFace `tokenizers` library on a
    // Qwen3.5 tokenizer.json (any Qwen3.5/3.6 checkpoint reproduces this):
    //   ['def', ' total', '(items', '):\n', '   ', ' total', ' =', ' ', '0']
    // Note: `):\n` joins because pattern 4 allows trailing `[\r\n]*` after
    // the punct run. The byte-level encode + BPE merge stage downstream
    // turns this into exactly the same token-ids HF produces.
    try expectPreTokens(
        testing.allocator,
        "def total(items):\n    total = 0",
        &.{ "def", " total", "(items", "):\n", "   ", " total", " =", " ", "0" },
    );
}

test "gpt2PreTokenize: contractions still work after rewrite" {
    try expectPreTokens(testing.allocator, "don't", &.{ "don", "'t" });
    try expectPreTokens(testing.allocator, "they're", &.{ "they", "'re" });
    try expectPreTokens(testing.allocator, "we'll", &.{ "we", "'ll" });
}

test "gpt2PreTokenize: punct + letter joins via pattern 2 optional non-LN" {
    // `_start` matches pattern 2 with `_` as the optional non-LN char;
    // pattern 4 would also match `_` alone, but pattern 2 wins by priority.
    // HF reference: ['<|', 'im', '_start', '|>'].
    try expectPreTokens(testing.allocator, "<|im_start|>", &.{
        "<|", "im", "_start", "|>",
    });
}

// ── BPE merge characterization tests ──
// Pin the exact greedy semantics of `bpeMerge` (lowest rank first across the
// whole sequence; leftmost wins rank ties; unknown symbols fall back to
// byte-level pieces) so the merge algorithm can be swapped for a faster one
// without changing a single output id.

fn makeBpeTestTokenizer(
    allocator: std.mem.Allocator,
    vocab: *std.StringHashMap(u32),
    merge_ranks: *std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage),
    id_to_token: *std.AutoHashMap(u32, []const u8),
    special_tokens: *std.StringHashMap(u32),
) Tokenizer {
    return Tokenizer{
        .vocab = vocab.*,
        .id_to_token = id_to_token.*,
        .merge_ranks = merge_ranks.*,
        .allocator = allocator,
        .special_tokens = special_tokens.*,
        .byte_to_unicode = buildBytesToUnicode(),
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
    };
}

test "bpeMerge: lowest rank merges first regardless of position" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("b", 2);
    try vocab.put("c", 3);
    try vocab.put("d", 4);
    try vocab.put("ab", 5);
    try vocab.put("cd", 6);
    try vocab.put("abcd", 7);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "c", .right = "d" }, 0);
    try merge_ranks.put(.{ .left = "a", .right = "b" }, 1);
    try merge_ranks.put(.{ .left = "ab", .right = "cd" }, 2);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "abcd");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{7}, ids);
}

test "bpeMerge: leftmost pair wins rank ties" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("aa", 2);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "a", .right = "a" }, 0);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    // "aaa": leftmost (a,a) merges first -> [aa, a]; (aa,a) has no rank.
    const ids = try tok.bpeMerge(allocator, "aaa");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 2, 1 }, ids);
}

test "bpeMerge: cascading merges across merge sites" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("h", 1);
    try vocab.put("e", 2);
    try vocab.put("l", 3);
    try vocab.put("o", 4);
    try vocab.put("he", 5);
    try vocab.put("ll", 6);
    try vocab.put("hell", 7);
    try vocab.put("hello", 8);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "h", .right = "e" }, 0);
    try merge_ranks.put(.{ .left = "l", .right = "l" }, 1);
    try merge_ranks.put(.{ .left = "he", .right = "ll" }, 2);
    try merge_ranks.put(.{ .left = "hell", .right = "o" }, 3);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "hellohello");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 8, 8 }, ids);
}

test "bpeMerge: symbols missing from vocab fall back to byte pieces" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    // 'z' itself is NOT in vocab; its byte-to-unicode form is.
    const z_cp = buildBytesToUnicode()['z'];
    var z_buf: [4]u8 = undefined;
    const z_len = try std.unicode.utf8Encode(z_cp, &z_buf);
    try vocab.put(z_buf[0..z_len], 99);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "az");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 1, 99 }, ids);
}

test "parseMergePair handles both array and space-joined-string formats" {
    const alloc = testing.allocator;
    // Array format (Qwen3 / Gemma 4): ["left","right"].
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "[\"AB\",\"cd\"]", .{});
        defer p.deinit();
        const mp = parseMergePair(p.value).?;
        try testing.expectEqualStrings("AB", mp.left);
        try testing.expectEqualStrings("cd", mp.right);
    }
    // String format (Qwen2.5 / GPT-2-style): "left right" split on first space.
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"AB cd\"", .{});
        defer p.deinit();
        const mp = parseMergePair(p.value).?;
        try testing.expectEqualStrings("AB", mp.left);
        try testing.expectEqualStrings("cd", mp.right);
    }
    // Malformed → null (no crash): string without a space, short array.
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"nospace\"", .{});
        defer p.deinit();
        try testing.expect(parseMergePair(p.value) == null);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "[\"only\"]", .{});
        defer p.deinit();
        try testing.expect(parseMergePair(p.value) == null);
    }
}

test "reservedOutputIds: specials minus template markers minus eos" {
    // A reserved marker (`<|fim_hole|>` at a collapsed position) in
    // chat output is always a bug; the suppression set is every `special:
    // true` added token MINUS legitimate output. Legitimacy is DERIVED, never
    // hardcoded: EOS/stop ids stay, and so does any special the chat template
    // may print (thinking tags, tool markers, role markers) — a hardcoded list
    // breaks thinking/tool-calling on the next arch.
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|fim_hole|>" },
        .{ .id = 11, .content = "<|fim_begin|>" },
        .{ .id = 20, .content = "<think>" },
        .{ .id = 21, .content = "</think>" },
        .{ .id = 22, .content = "<tool_call>" },
        .{ .id = 30, .content = "<|endoftext|>" },
        .{ .id = 31, .content = "<|role_end|>" },
    };
    const template = "<role>HUMAN</role>{{ content }}<|role_end|>" ++
        "<role>ASSISTANT</role>\n<think></think>{% if tools %}<tool_call>{% endif %}";
    const eos = [_]u32{30};

    const ids = try reservedOf(alloc, &flagged, template, &eos);
    defer alloc.free(ids);
    // Only the FIM markers survive: think/tool/role markers appear in the
    // template, <|endoftext|> is EOS.
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 11 }, ids);

    // No template at all => suppression disabled entirely (fallback-formatted
    // models keep pre-change behavior; ChatML markers are not in any template
    // source we could consult).
    const none = try reservedOutputIds(alloc, &flagged, null, &eos);
    defer alloc.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
}

test "reservedOutputIds: every flagged special exempt yields empty set" {
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 5, .content = "<eos>" },
        .{ .id = 6, .content = "<think>" },
    };
    const ids = try reservedOf(alloc, &flagged, "x<think>y", &[_]u32{5});
    defer alloc.free(ids);
    try testing.expectEqual(@as(usize, 0), ids.len);
}

/// Cross-model fixture runner also used by the format corpus. Tokenizers have
/// deliberately different Split regexes; identical Unicode text must follow
/// the selected model's grammar, not a language-wide heuristic.
pub fn checkTokenizerRuleFixtures() !void {
    const a = testing.allocator;
    const fixture = try std.json.parseFromSlice(std.json.Value, a, @embedFile("../fixtures/tokenizer-rules.json"), .{});
    defer fixture.deinit();
    for (fixture.value.array.items) |entry| {
        const content = try std.json.Stringify.valueAlloc(a, entry.object.get("tokenizer").?, .{});
        defer a.free(content);
        var tok = try parseTokenizerContent(testing.io, a, content);
        defer tok.deinit();
        for (entry.object.get("cases").?.array.items) |tc| {
            const input = tc.object.get("text").?.string;
            const actual = try tok.encode(a, input);
            defer a.free(actual);
            const expected_json = tc.object.get("ids").?.array.items;
            const expected = try a.alloc(u32, expected_json.len);
            defer a.free(expected);
            for (expected_json, 0..) |v, i| expected[i] = @intCast(v.integer);
            testing.expectEqualSlices(u32, expected, actual) catch |err| {
                std.debug.print("rule={s}, input={s}\n", .{ entry.object.get("rule").?.string, input });
                return err;
            };
        }
    }
}

test "tokenizer per-model Unicode rules preserve reference token IDs" {
    try checkTokenizerRuleFixtures();
}

const splitPrefix = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?";
const splitTail = "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const lettersSplit = splitPrefix ++ "\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*" ++ splitTail;
const letters3Split = splitPrefix ++ "\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*" ++ splitTail;
const marksSplit = splitPrefix ++ "[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" ++ splitTail;

fn wordRulesFromPreTokenizer(pt: std.json.Value) WordRules {
    if (pt != .object) return .legacy;
    const kind = pt.object.get("type") orelse return .legacy;
    if (kind != .string) return .legacy;
    if (std.mem.eql(u8, kind.string, "Split")) return wordRulesFromSplit(pt);
    if (!std.mem.eql(u8, kind.string, "Sequence")) return .legacy;
    const list = pt.object.get("pretokenizers") orelse return .legacy;
    // Only claim a grammar we implement in full. Extra/reordered transforms
    // retain the old path, rather than guessing from a language or substring.
    if (list != .array or list.array.items.len != 2) return .legacy;
    const byte_level = list.array.items[1];
    if (byte_level != .object) return .legacy;
    const ty = byte_level.object.get("type") orelse return .legacy;
    if (ty != .string or !std.mem.eql(u8, ty.string, "ByteLevel")) return .legacy;
    for ([_][]const u8{ "use_regex", "add_prefix_space" }) |key| {
        const value = byte_level.object.get(key) orelse return .legacy;
        if (value != .bool or value.bool) return .legacy;
    }
    return wordRulesFromSplit(list.array.items[0]);
}

fn wordRulesFromSplit(node: std.json.Value) WordRules {
    if (node != .object) return .legacy;
    const behavior = node.object.get("behavior") orelse return .legacy;
    const invert = node.object.get("invert") orelse return .legacy;
    if (behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated") or invert != .bool or invert.bool) return .legacy;
    const rx = pretok_json.splitRegexOf(node) orelse return .legacy;
    if (std.mem.eql(u8, rx, lettersSplit) or std.mem.eql(u8, rx, letters3Split)) return .letters;
    if (std.mem.eql(u8, rx, marksSplit)) return .letters_marks;
    return .legacy;
}

fn ruleLetter(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isLetter(cp) else unicode_props.category(cp) == .letter;
}
fn ruleNumber(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isDigit(cp) else unicode_props.category(cp) == .number;
}
fn ruleMarkInWord(cp: u21, rules: WordRules) bool {
    return switch (rules) {
        .legacy => isMark(cp),
        .letters => false,
        .letters_marks => unicode_props.category(cp) == .mark,
    };
}
fn ruleWord(cp: u21, rules: WordRules) bool {
    return ruleLetter(cp, rules) or ruleMarkInWord(cp, rules);
}
fn ruleWhitespace(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isWhitespaceCp(cp) else unicode_props.whitespace(cp);
}
fn matchRuleNewline(text: []const u8, start: usize, rules: WordRules) ?usize {
    if (rules == .legacy) return matchWhitespaceWithNewline(text, start);
    var i = start;
    var last_newline: ?usize = null;
    const cr: Vec16 = @splat('\r');
    const lf: Vec16 = @splat('\n');
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        const ws = asciiWsMask(v);
        const nl = maskOf(v == cr) | maskOf(v == lf);
        if (ws == 0xFFFF) {
            if (nl != 0) last_newline = i + (16 - @as(usize, @clz(nl)));
            i += 16;
            continue;
        }
        const run_len: usize = @ctz(~ws);
        if (run_len > 0) {
            const prefix_nl = nl & ((@as(u16, 1) << @intCast(run_len)) - 1);
            if (prefix_nl != 0) last_newline = i + (16 - @as(usize, @clz(prefix_nl)));
            i += run_len;
        }
        if (text[i] < 0x80) return last_newline;
        break;
    }
    while (i < text.len and wsAt(text, i, rules)) {
        const b = text[i];
        i += cpLenAt(text, i);
        if (b == '\r' or b == '\n') last_newline = i;
    }
    return last_newline;
}
fn matchRuleTrailingWhitespace(text: []const u8, start: usize, rules: WordRules) ?usize {
    if (rules == .legacy) return matchTrailingWhitespace(text, start);
    var i = start;
    var previous = start;
    while (i + 16 <= text.len) {
        const v: Vec16 = text[i..][0..16].*;
        const ws = asciiWsMask(v);
        if (ws == 0xFFFF) {
            previous = i + 15;
            i += 16;
            continue;
        }
        const run_len: usize = @ctz(~ws);
        if (run_len > 0) {
            previous = i + run_len - 1;
            i += run_len;
        }
        if (text[i] < 0x80) {
            if (i == start) return null;
            return if (previous > start) previous else null;
        }
        break;
    }
    while (i < text.len and wsAt(text, i, rules)) {
        previous = i;
        i += cpLenAt(text, i);
    }
    if (i == start) return null;
    if (i == text.len) return i;
    return if (previous > start) previous else null;
}

test "tokenizer per-model selection requires exact supported pipeline" {
    const a = testing.allocator;
    const fixture = try std.json.parseFromSlice(std.json.Value, a, @embedFile("../fixtures/tokenizer-rules.json"), .{});
    defer fixture.deinit();
    for (fixture.value.array.items) |entry| {
        const rule = entry.object.get("rule").?.string;
        const pt = entry.object.get("tokenizer").?.object.get("pre_tokenizer").?;
        const expected: WordRules = if (std.mem.eql(u8, rule, "letters_marks")) .letters_marks else .letters;
        try testing.expectEqual(expected, wordRulesFromPreTokenizer(pt));
        const list = pt.object.get("pretokenizers").?.array.items;
        const split = &list[0].object;
        try split.put(a, "invert", .{ .bool = true });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try split.put(a, "invert", .{ .bool = false });
        try split.put(a, "behavior", .{ .string = "Removed" });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try split.put(a, "behavior", .{ .string = "Isolated" });
        const byte_level = &list[1].object;
        try byte_level.put(a, "use_regex", .{ .bool = true });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try byte_level.put(a, "use_regex", .{ .bool = false });
        const pattern = &split.getPtr("pattern").?.object;
        try pattern.put(a, "Regex", .{ .string = "\\p{L}+" });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
    }
}

test "real tokenizer reference parity (CPU only, gated)" {
    const path_ptr = std.c.getenv("SUSHI_TOKENIZER_PARITY_FIXTURE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const file = try std.Io.Dir.openFileAbsolute(testing.io, std.mem.span(path_ptr), .{});
    defer file.close(testing.io);
    var buf: [4096]u8 = undefined;
    var reader = file.reader(testing.io, &buf);
    const data = try reader.interface.allocRemaining(a, .limited(16 * 1024 * 1024));
    defer a.free(data);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, data, .{});
    defer parsed.deinit();
    for (parsed.value.array.items) |model| {
        const dir = model.object.get("model_dir").?.string;
        var tok = try loadTokenizer(testing.io, a, dir);
        defer tok.deinit();
        for (model.object.get("cases").?.array.items) |tc| {
            const input = tc.object.get("text").?.string;
            const actual = try tok.encode(a, input);
            defer a.free(actual);
            const values = tc.object.get("ids").?.array.items;
            const expected = try a.alloc(u32, values.len);
            defer a.free(expected);
            for (values, 0..) |v, i| expected[i] = @intCast(v.integer);
            testing.expectEqualSlices(u32, expected, actual) catch |err| {
                std.debug.print("reference mismatch: model={s}, input={s}\n", .{ dir, input });
                return err;
            };
        }
    }
}

test "pre-tokenizer style: a spelling no arch claims stays gpt2" {
    const a = testing.allocator;
    const qwen =
        \\{"type":"Sequence","pretokenizers":[
        \\{"type":"Split","pattern":{"Regex":"\\p{N}"},"behavior":"Isolated","invert":false},
        \\{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var q = try std.json.parseFromSlice(std.json.Value, a, qwen, .{});
    defer q.deinit();
    try testing.expectEqual(PretokStyle.gpt2, arch_chat.pretokStyleOf(q.value));
    var plain = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"ByteLevel\"}", .{});
    defer plain.deinit();
    try testing.expectEqual(PretokStyle.gpt2, arch_chat.pretokStyleOf(plain.value));
}

test "reservedOutputIds: a special named only in a comment or a comparison stays reserved" {
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|fim_hole|>" },
        .{ .id = 11, .content = "<|fim_begin|>" },
        .{ .id = 20, .content = "<think>" },
    };
    const ids = try reservedOf(alloc, &flagged, "{# <|fim_hole|> #}{% if m == '<|fim_begin|>' %}{% endif %}<think>", &.{});
    defer alloc.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 11 }, ids);
}

fn reservedOf(alloc: std.mem.Allocator, flagged: []const FlaggedSpecial, source: []const u8, exempt_ids: []const u32) ![]u32 {
    @setRuntimeSafety(true);
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(alloc, source, &diag);
    defer t.deinit();
    return reservedOutputIds(alloc, flagged, &t.facts, exempt_ids);
}

/// Hy4-Flash spells its reasoning and call markers `<tag:opensource>`. Where the pack has no plain `<tag>`, the token
/// also answers to it (`specialTokenId`, a template-side encode) and decodes as it, so the reasoning split, the
/// budget's closer and GLM's arg_key parser read Hy4's output as their own. The calls' wrapper `<tool_calls:opensource>`
/// keeps its spelling (`tool_calls` strips it); prompt-side tags are left alone.
const opensource_tags = [_][2][]const u8{
    .{ "<think:opensource>", "<think>" },         .{ "</think:opensource>", "</think>" },
    .{ "<tool_call:opensource>", "<tool_call>" }, .{ "</tool_call:opensource>", "</tool_call>" },
    .{ "<arg_key:opensource>", "<arg_key>" },     .{ "</arg_key:opensource>", "</arg_key>" },
    .{ "<arg_value:opensource>", "<arg_value>" }, .{ "</arg_value:opensource>", "</arg_value>" },
};

pub fn aliasOpensourceTags(tok: *Tokenizer) !void {
    for (opensource_tags) |pair| {
        const id = tok.special_tokens.get(pair[0]) orelse continue;
        if (tok.special_tokens.contains(pair[1])) continue;
        try tok.special_tokens.put(pair[1], id);
        try tok.id_to_token.put(id, pair[1]);
    }
}

/// A BPE tokenizer read the way a load reads one: bytes `a b < > s t u x`, the merge `a b`, and three added tokens,
/// `<s>` and `<t>` flagged special, `<u>` not.
fn spanTestTokenizer(a: std.mem.Allocator) !Tokenizer {
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "<": 3, ">": 4, "s": 5, "t": 6, "u": 7, "x": 8},
        \\  "merges": [["a", "b"]]},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 10, "content": "<t>", "special": true},
        \\  {"id": 11, "content": "<u>", "special": false}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    return parseTokenizerContent(testing.io, a, content);
}

test "tokenizer: a tokenizer.json of valid JSON but the wrong shape fails by name" {
    const bodies = [_][]const u8{
        "[]",                                                                                      "7",                                                                                    "\"t\"",
        "null",                                                                                    "{}",                                                                                   "{\"model\": 7}",
        "{\"model\": {}}",                                                                         "{\"model\": {\"vocab\": []}}",                                                         "{\"model\": {\"vocab\": {\"a\": \"x\"}}}",
        "{\"model\": {\"vocab\": {\"a\": -1}}}",                                                   "{\"model\": {\"vocab\": {\"a\": 4294967296}}}",                                        "{\"model\": {\"vocab\": {}, \"merges\": 7}}",
        "{\"model\": {\"vocab\": {}}, \"added_tokens\": {}}",                                      "{\"model\": {\"vocab\": {}}, \"added_tokens\": [7]}",                                  "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": 1}]}",
        "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": \"1\", \"content\": \"<s>\"}]}", "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": -2, \"content\": \"<s>\"}]}",
    };
    for (bodies) |body| try testing.expectError(error.InvalidTokenizerJson, parseTokenizerContent(testing.io, testing.allocator, body));
}

test "tokenizer: the special-token matcher is built once, at load" {
    var tok = try spanTestTokenizer(testing.allocator);
    defer tok.deinit();
    try testing.expectEqual(tok.special_tokens.count(), tok.specials_index.?.cands.len);
}

test "encodeSpans: a special's text is its token only where every byte of it is from an origin that allows it" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    // The template prints `<s>`; `<t>` is flagged and never printed, so the sampler masks it.
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{}, &.{});
    const Run = template_engine.Run;
    const Case = struct { bytes: []const u8, runs: []const Run, want: []const u32 };
    const cases = [_]Case{
        // Template text: every special.
        .{ .bytes = "<s><t><u>", .runs = &.{.{ .end = 9, .origin = .template }}, .want = &.{ 9, 10, 11 } },
        // Other input: none, and the bytes around them merge as plain text.
        .{ .bytes = "a<s>b", .runs = &.{.{ .end = 5, .origin = .input }}, .want = &.{ 0, 3, 5, 4, 1 } },
        // An assistant turn: what the model writes in a turn (`<s>` printed, `<u>` unflagged), not what it cannot (`<t>`).
        .{ .bytes = "<s><t><u>", .runs = &.{.{ .end = 9, .origin = .assistant }}, .want = &.{ 9, 3, 6, 4, 11 } },
        // A special put together from two origins is text.
        .{ .bytes = "<s>", .runs = &.{ .{ .end = 1, .origin = .template }, .{ .end = 3, .origin = .input } }, .want = &.{ 3, 5, 4 } },
        .{ .bytes = "<s>", .runs = &.{ .{ .end = 2, .origin = .template }, .{ .end = 3, .origin = .assistant } }, .want = &.{ 3, 5, 4 } },
        // Text is one segment across an origin change: `a` from the template and `b` from input merge to `ab`.
        .{ .bytes = "<s>ab<s>", .runs = &.{ .{ .end = 4, .origin = .template }, .{ .end = 5, .origin = .input }, .{ .end = 8, .origin = .template } }, .want = &.{ 9, 2, 9 } },
    };
    for (cases) |c| {
        const ids = try tok.encodeSpans(a, .{ .bytes = c.bytes, .origin = .input, .runs = c.runs });
        defer a.free(ids);
        try testing.expectEqualSlices(u32, c.want, ids);
    }
}

test "bindTemplate: the sampler masks the flagged specials the template never prints; an assistant turn reads those and the stops as text" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{9}, &.{});
    try testing.expectEqualSlices(u32, &.{10}, tok.reserved_ids);
    try testing.expectEqualSlices(u32, &.{ 9, 10 }, tok.assistant_blocked);
    // No template: nothing masked, and assistant text keeps every special, as before templates were read.
    try tok.bindTemplate(null, &.{9}, &.{});
    try testing.expectEqual(@as(usize, 0), tok.reserved_ids.len);
    try testing.expectEqual(@as(usize, 0), tok.assistant_blocked.len);
}

test "bindTemplate: a token the template prints only outside an assistant turn is masked and is text in a reply, flagged or not" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}{{ '<t>' }}{{ '<u>' }}", &diag);
    defer t.deinit();
    // `<s>` opens every turn and frames the user's; `<t>` (flagged) and `<u>` (not) are printed inside a turn.
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{ "<s>a\n", "\n<s>a\n<t>x<u>" }, .outside = &.{"<s>user\nhi<u>"} }, &.{}, &.{});
    try testing.expectEqualSlices(u32, &.{9}, tok.reserved_ids);
    try testing.expectEqualSlices(u32, &.{9}, tok.assistant_blocked);
    // A turn that starts with no added token has no opener: every token in it is printed inside a turn.
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{"A: <s>"}, .outside = &.{"<s>"} }, &.{}, &.{});
    try testing.expectEqual(@as(usize, 0), tok.reserved_ids.len);
}

/// How a forked child that ran `f(arg)` ended: a crash (a panic, a fault or the alarm on a hang) is the failure the
/// shape tests look for, which an in-process test could not survive.
const ChildEnd = enum { ok, failed, crashed };

fn inChild(comptime f: anytype, arg: anytype) ChildEnd {
    const pid = std.c.fork();
    if (pid == 0) {
        _ = std.c.alarm(20);
        std.c._exit(if (f(arg)) |_| 0 else |_| 3);
    }
    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    const s: u32 = @bitCast(status);
    if (s & 0x7f != 0) return .crashed;
    return switch ((s >> 8) & 0xff) {
        0 => .ok,
        3 => .failed,
        else => .crashed,
    };
}

fn loadTokenizerDir(dir: []const u8) !void {
    var tok = try loadTokenizer(testing.io, std.heap.page_allocator, dir);
    tok.deinit();
}

test "tokenizer: a tokenizer.json of every wrong shape is a named load error, never a crash" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const vocab = "\"vocab\": {\"a\": 0, \"b\": 1}";
    const Case = struct { body: ?[]const u8, loads: bool };
    const cases = [_]Case{
        .{ .body = "[]", .loads = false },                                                                                                                                                                                                  .{ .body = "7", .loads = false },
        .{ .body = "null", .loads = false },                                                                                                                                                                                                .{ .body = "\"x\"", .loads = false },
        .{ .body = "{}", .loads = false },                                                                                                                                                                                                  .{ .body = "{\"model\": []}", .loads = false },
        .{ .body = "{\"model\": null}", .loads = false },                                                                                                                                                                                   .{ .body = "{\"model\": {}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": []}}", .loads = false },                                                                                                                                                                        .{ .body = "{\"model\": {\"vocab\": {\"a\": \"x\"}}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"a\": -1}}}", .loads = false },                                                                                                                                                               .{ .body = "{\"model\": {\"vocab\": {\"a\": 99999999999}}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"a\": 1.5}}}", .loads = false },                                                                                                                                                              .{ .body = "{\"model\": {\"vocab\": {\"a\": 0, \"a\": 1}}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": {}}}", .loads = false },                                                                                                                                                      .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": null}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": [5, [\"a\"], [\"a\", 5], null, \"ab\"]}}", .loads = true },                                                                                                                   .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": {}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [1]}", .loads = false },                                                                                                                                               .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5, \"content\": 5}]}", .loads = false },                                                                                                                     .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5, \"content\": \"\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"content\": \"<x>\"}]}", .loads = false },                                                                                                                          .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": \"5\", \"content\": \"<x>\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": -5, \"content\": \"<x>\"}]}", .loads = false },                                                                                                              .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 99999999999, \"content\": \"<x>\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": 5}", .loads = true },                                                                                                                                                 .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": 5}}", .loads = true },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [5, null, {\"type\": \"Split\", \"pattern\": 5}, {\"type\": \"Split\", \"pattern\": {\"Regex\": 5}}]}}", .loads = true }, .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Split\", \"pattern\": 5}}", .loads = true },
        .{ .body = "", .loads = false },                                                                                                                                                                                                    .{ .body = "{\"model\": {\"vocab\": {\"a\"", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"\xff\xfe\": 0}}}", .loads = false },                                                                                                                                                         .{ .body = null, .loads = false },
    };
    var wrong: usize = 0;
    for (cases, 0..) |c, i| {
        var name_buf: [16]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{d}", .{i});
        var sub = try tmp.dir.createDirPathOpen(io, name, .{});
        defer sub.close(io);
        if (c.body) |b| try sub.writeFile(io, .{ .sub_path = "tokenizer.json", .data = b }) else try sub.createDirPath(io, "tokenizer.json");
        const dir = try sub.realPathFileAlloc(io, ".", testing.allocator);
        defer testing.allocator.free(dir);
        const end = inChild(loadTokenizerDir, dir);
        if (end != (if (c.loads) ChildEnd.ok else ChildEnd.failed)) {
            std.debug.print("\ntokenizer.json case {d} ({?s}): {t}\n", .{ i, c.body, end });
            wrong += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

const shape_test_tokenizer =
    \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "<": 3, ">": 4, "s": 5, "t": 6, "u": 7, "x": 8},
    \\  "merges": [["a", "b"]]},
    \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 10, "content": "<t>", "special": true},
    \\  {"id": 11, "content": "<u>", "special": false}],
    \\ "pre_tokenizer": {"type": "ByteLevel"}}
;

fn parseAndFree(a: std.mem.Allocator, content: []const u8) !void {
    var tok = try parseTokenizerContent(testing.io, a, content);
    tok.deinit();
}

test "tokenizer: a tokenizer.json read that runs out of memory at any allocation frees all it made" {
    try testing.checkAllAllocationFailures(testing.allocator, parseAndFree, .{shape_test_tokenizer});
}

test "tokenizer: an added token with empty content is a named load error" {
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 12, "content": "", "special": true}]}
    ;
    try testing.expectError(error.InvalidTokenizerJson, parseTokenizerContent(testing.io, testing.allocator, content));
}

test "tokenizer: a longer special that is not recognised hides neither a shorter one at its start nor one in its tail" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    // `<s>` and `<s>x` share a start; `<s>` also sits in the tail of `y<s>`.
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<s>", "<s>x", "y<s>" });
    defer deinitTestTokenizer(&tok);
    const Run = template_engine.Run;
    const s_id: u32 = 256;
    // The template's `<s>` then a client's `x`: `<s>x` straddles, so it is text, but `<s>` is all the template's.
    const one = try tok.encodeSpans(a, .{ .bytes = "<s>x", .origin = .input, .runs = &[_]Run{ .{ .end = 3, .origin = .template }, .{ .end = 4, .origin = .input } } });
    defer a.free(one);
    try testing.expectEqual(s_id, one[0]);
    // A client's `y` then the template's `<s>`: `y<s>` straddles; the `<s>` inside it is all the template's.
    const two = try tok.encodeSpans(a, .{ .bytes = "y<s>", .origin = .input, .runs = &[_]Run{ .{ .end = 1, .origin = .input }, .{ .end = 4, .origin = .template } } });
    defer a.free(two);
    try testing.expectEqual(s_id, two[two.len - 1]);
}

fn encodeByteFF(tok: *const Tokenizer) !void {
    const ids = try tok.encodeSpans(std.heap.page_allocator, .{ .bytes = "a\xffb<s>", .origin = .template });
    defer std.heap.page_allocator.free(ids);
    if (ids[ids.len - 1] != 256) return error.TestUnexpectedResult;
}

test "tokenizer: an empty special made by hand never enters the matcher, so an encode neither spins nor loses the others" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<s>", "" });
    defer deinitTestTokenizer(&tok);
    try testing.expectEqual(ChildEnd.ok, inChild(encodeByteFF, @as(*const Tokenizer, &tok)));
}

test "tokenizer: the vocab.json and merges.txt load takes only a vocab.json that is one JSON object" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "merges.txt", .data = "#version: 0.2\na b\n" });
    // The last one is not one JSON value: pasted into the document as text, it would add a key of its own.
    for ([_][]const u8{ "[]", "7", "{\"a\": \"x\"}", "{\"a\": 0, \"b\": 1}, \"ignore_merges\": true" }) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "vocab.json", .data = body });
        try testing.expectError(error.InvalidTokenizerJson, loadTokenizerSlow(io, testing.allocator, dir));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "vocab.json", .data = "{\"a\": 0, \"b\": 1, \"ab\": 2}" });
    var tok = try loadTokenizerSlow(io, testing.allocator, dir);
    defer tok.deinit();
    const ids = try tok.encode(testing.allocator, "ab");
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);
}

fn encodeAndFree(a: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) !void {
    a.free(try tok.encode(a, text));
}

test "tokenizer: an encode that runs out of memory at any allocation frees all it made" {
    var tok = try spanTestTokenizer(testing.allocator);
    defer tok.deinit();
    const text = "ab ab abab  a\n\nb 123 4567 <s>ab<t>x<u> tail words here and there, again and again.";
    try testing.checkAllAllocationFailures(testing.allocator, encodeAndFree, .{ @as(*const Tokenizer, &tok), text });
}

test "bindTemplate: a media placeholder is never sampled, and its text in an assistant turn is text" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    // The template prints `<u>`, the media placeholder, where a request's image sits.
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}{{ '<u>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{9}, &.{ 0, 11 });
    try testing.expectEqualSlices(u32, &.{ 10, 11 }, tok.reserved_ids);
    const in_turn = try tok.encodeSpans(a, .{ .bytes = "<u>", .origin = .assistant });
    defer a.free(in_turn);
    try testing.expectEqualSlices(u32, &.{ 3, 7, 4 }, in_turn);
    const placed = try tok.encodeSpans(a, .{ .bytes = "<u>", .origin = .template });
    defer a.free(placed);
    try testing.expectEqualSlices(u32, &.{11}, placed);
}

const ignore_merges_json =
    \\{"model": {"type": "BPE", "ignore_merges": true, "vocab": {"/": 0, "x": 1, "a": 2}, "merges": []},
    \\ "added_tokens": [{"id": 9, "content": "/x", "special": false}],
    \\ "pre_tokenizer": {"type": "ByteLevel"}}
;

test "ignore_merges: an added token's text in client input is text, and the template's is the token" {
    const a = testing.allocator;
    var tok = try parseTokenizerContent(testing.io, a, ignore_merges_json);
    defer tok.deinit();
    for ([_][]const u8{ "/x", "a/x" }) |text| {
        const ids = try tok.encodeSpans(a, .{ .bytes = text, .origin = .input });
        defer a.free(ids);
        try testing.expect(std.mem.indexOfScalar(u32, ids, 9) == null);
    }
    const typed = try tok.encodeSpans(a, .{ .bytes = "/x", .origin = .input });
    defer a.free(typed);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, typed);
    const placed = try tok.encodeSpans(a, .{ .bytes = "/x", .origin = .template });
    defer a.free(placed);
    try testing.expectEqualSlices(u32, &.{9}, placed);
    const decoded = try tok.decode(a, &.{9});
    defer a.free(decoded);
    try testing.expectEqualStrings("/x", decoded);
}

test "an added token spelled <tag:opensource> (Hy4) answers to and decodes as <tag> where the pack has no <tag>" {
    const a = testing.allocator;
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "<": 1, ">": 2}, "merges": []},
        \\ "added_tokens": [{"id": 9, "content": "<think:opensource>", "special": false},
        \\  {"id": 10, "content": "</think:opensource>", "special": false},
        \\  {"id": 11, "content": "<tool_call:opensource>", "special": false},
        \\  {"id": 12, "content": "<arg_key:opensource>", "special": false},
        \\  {"id": 13, "content": "<tool_calls:opensource>", "special": false},
        \\  {"id": 14, "content": "<tool_response:opensource>", "special": true}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, content);
    defer tok.deinit();
    // The server finds the reasoning markers by their plain text (the budget's closer, the prompt's opener).
    try testing.expectEqual(@as(?u32, 9), tok.specialTokenId("<think>"));
    try testing.expectEqual(@as(?u32, 10), tok.specialTokenId("</think>"));
    const closer = try tok.encode(a, "</think>");
    defer a.free(closer);
    try testing.expectEqualSlices(u32, &.{10}, closer);
    // The template's own spelling still encodes to its token.
    const own = try tok.encode(a, "<think:opensource>");
    defer a.free(own);
    try testing.expectEqualSlices(u32, &.{9}, own);
    // Decoded output reads in the plain spelling every splitter and parser takes; the calls' outer wrapper and the
    // tool-result tags (a prompt-side special) keep theirs.
    const text = try tok.decode(a, &.{ 9, 0, 10, 11, 12, 13, 14 });
    defer a.free(text);
    try testing.expectEqualStrings("<think>a</think><tool_call><arg_key><tool_calls:opensource><tool_response:opensource>", text);
}

test "a load names the tokenizer.json components it does not apply in one [load] line, and the NFC it applies" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const log_path = try std.fmt.allocPrint(a, "{s}/t.log", .{root});
    defer a.free(log_path);
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "normalizer": {"type": "NFC"},
        \\ "decoder": {"type": "Metaspace"}, "post_processor": {"type": "ByteLevel"},
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    try log.openFile(log_path, 0);
    var tok = parseTokenizerContent(io, a, content) catch |e| {
        log.closeFile();
        return e;
    };
    defer tok.deinit();
    log.closeFile();
    const logged = try tmp.dir.readFileAlloc(io, "t.log", a, .limited(1 << 20));
    defer a.free(logged);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "[load] tokenizer.json components the engine does not apply: "));
    try testing.expect(std.mem.indexOf(u8, logged, ": pre_tokenizer (read with the legacy word rules) ByteLevel; decoder Metaspace\n") != null);
    // An NFC normalizer is applied, to request text only, and the load says so.
    try testing.expect(std.mem.indexOf(u8, logged, "[load] tokenizer.json normalizer NFC: applied to request text, never to a reply\n") != null);
    try testing.expect(tok.nfc_input);
}

test "a tokenizer.json whose pipeline the engine applies in full names nothing" {
    const a = testing.allocator;
    const json =
        \\{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "normalizer": null,
        \\ "decoder": {"type": "ByteLevel"}, "post_processor": {"type": "ByteLevel"}, "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.parsed_json == null);
    tok.word_rules = .letters;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const unapplied = try unappliedComponents(a, parsed.value.object, &tok);
    defer a.free(unapplied);
    try testing.expectEqualStrings("", unapplied);
}

test "a normalizer that is an empty Sequence normalizes nothing, so the load names no unapplied normalizer; one with a step is named" {
    const a = testing.allocator;
    for ([_]struct { normalizer: []const u8, want: []const u8 }{
        .{ .normalizer = "{\"type\": \"Sequence\", \"normalizers\": []}", .want = "" },
        .{ .normalizer = "{\"type\": \"Sequence\", \"normalizers\": [{\"type\": \"Lowercase\"}]}", .want = "normalizer Sequence" },
        .{ .normalizer = "{\"type\": \"Sequence\"}", .want = "normalizer Sequence" },
    }) |case| {
        const json = try std.fmt.allocPrint(a,
            \\{{"model": {{"type": "BPE", "vocab": {{"a": 0}}, "merges": []}}, "normalizer": {s},
            \\ "decoder": {{"type": "ByteLevel"}}, "post_processor": {{"type": "ByteLevel"}}, "pre_tokenizer": {{"type": "ByteLevel"}}}}
        , .{case.normalizer});
        defer a.free(json);
        var tok = try parseTokenizerContent(testing.io, a, json);
        defer tok.deinit();
        tok.word_rules = .letters;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const unapplied = try unappliedComponents(a, parsed.value.object, &tok);
        defer a.free(unapplied);
        try testing.expectEqualStrings(case.want, unapplied);
    }
}

test "tokenizer: parseTokenizerContent releases its page_allocator JSON AST and keeps compact pooled strings owned by caller allocator" {
    const a = testing.allocator;
    const raw = try a.dupe(u8,
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2},
        \\  "merges": [["a", "b"], "x y"]},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    );
    var tok = try parseTokenizerContent(testing.io, a, raw);
    defer tok.deinit();
    // Overwrite and free input buffer: tokenizer must hold no slices into it or the unmapped JSON AST.
    @memset(raw, 'Z');
    a.free(raw);
    try testing.expect(tok.parsed_json == null);
    try testing.expect(tok.borrowed_strings);
    // "a" + "b" + "ab" (4) + non-vocab merge halves "x" + "y" (2) + "<s>" (3) = 9 bytes (dedups vocab merge halves "a","b").
    try testing.expectEqual(@as(usize, 9), tok.string_pool.len);
    const ids = try tok.encode(a, "ab<s>");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 2, 9 }, ids);
    const text = try tok.decode(a, ids);
    defer a.free(text);
    try testing.expectEqualStrings("ab<s>", text);
}

test "tokenizer: empty pool, empty-key vocab, duplicate non-vocab merges, and loadTokenizerSlow clean up with zero leaks" {
    const a = testing.allocator;
    // Empty vocab/merges/added_tokens -> 0-byte pool.
    {
        var empty_tok = try parseTokenizerContent(testing.io, a, "{\"model\": {\"type\": \"BPE\", \"vocab\": {}}}");
        defer empty_tok.deinit();
        try testing.expect(empty_tok.parsed_json == null);
        try testing.expectEqual(@as(usize, 0), empty_tok.string_pool.len);
    }
    // Empty-string vocab key + duplicate non-vocab merge halves.
    {
        var tok = try parseTokenizerContent(testing.io, a, "{\"model\": {\"type\": \"BPE\", \"vocab\": {\"\": 0}, \"merges\": [\"u v\", \"u v\"]}}");
        defer tok.deinit();
        try testing.expectEqual(@as(usize, 4), tok.string_pool.len);
        try testing.expectEqual(@as(?u32, 0), tok.vocab.get(""));
    }
    // Slow loader (`vocab.json` + `merges.txt`): unmaps page_allocator ASTs and encodes/decodes cleanly.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "vocab.json", .data = "{\"a\": 0, \"b\": 1, \"ab\": 2}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "merges.txt", .data = "#version: 0.2\na b\n" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    var slow = try loadTokenizerSlow(testing.io, a, dir_path);
    defer slow.deinit();
    try testing.expect(slow.parsed_json == null);
    try testing.expect(slow.borrowed_strings);
    const ids = try slow.encode(a, "ab");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);
    const decoded = try slow.decode(a, ids);
    defer a.free(decoded);
    try testing.expectEqualStrings("ab", decoded);
}

test "encode: a lead byte cut off at the end of a segment is read as one byte, whatever follows" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    for ([_][]const u8{ "ab\xe4\xb8", "ab\xf0\x9f\x98", "ab\xc3", "\xe4" }) |text| {
        const alone = try tok.encode(a, text);
        defer a.free(alone);
        const spelled = try std.mem.concat(a, u8, &.{ text, "<s>" });
        defer a.free(spelled);
        const closed = try tok.encode(a, spelled);
        defer a.free(closed);
        try testing.expectEqualSlices(u32, alone, closed[0 .. closed.len - 1]);
        try testing.expectEqual(@as(u32, 9), closed[closed.len - 1]);
    }
}

test "Qwen pack: request text in NFD encodes as transformers encodes it, and an NFD reply keeps the ids it was generated as" {
    const a = testing.allocator;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try @import("../test_models.zig").packPath(&buf, "Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw");
    var tok = loadTokenizer(testing.io, a, dir) catch return error.SkipZigTest;
    defer tok.deinit();
    try testing.expect(tok.nfc_input);
    // transformers 5.22.2, AutoTokenizer.encode on the pack's tokenizer.json.
    const cases = [_]struct { text: []const u8, ids: []const u32 }{
        .{ .text = "e\u{301}", .ids = &.{933} },
        .{ .text = "caf\u{e9} cafe\u{301}", .ids = &.{ 895, 56868, 50203 } },
        .{ .text = "\u{c5}ngstr\u{f6}m A\u{30a}ngstro\u{308}m", .ids = &.{ 169111, 938, 485, 82628, 76533, 938, 485, 82628 } },
        .{ .text = "\u{1100}\u{1161}\u{11a8}", .ids = &.{149252} },
    };
    for (cases) |c| {
        const ids = try tok.encodeSpans(a, .{ .bytes = c.text, .origin = .input });
        defer a.free(ids);
        try testing.expectEqualSlices(u32, c.ids, ids);
        const reply = try tok.encodeSpans(a, .{ .bytes = c.text, .origin = .assistant });
        defer a.free(reply);
        const back = try tok.decode(a, reply);
        defer a.free(back);
        try testing.expectEqualStrings(c.text, back);
    }
    const nfd_reply = try tok.encodeSpans(a, .{ .bytes = "e\u{301}", .origin = .assistant });
    defer a.free(nfd_reply);
    try testing.expect(!std.mem.eql(u32, &.{933}, nfd_reply));
}

test "loadTokenizer falls back to tokenizer-compat/tokenizer.json when root tokenizer.json is absent" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    const compat_json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "model":{"type":"BPE","ignore_merges":true,
        \\   "vocab":{"a":0,"b":1,"ab":2},"merges":[]}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = compat_json });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var tok = try loadTokenizer(io, a, dir);
    defer tok.deinit();
    try testing.expect(tok.ignore_merges);
    const ids = try tok.encode(a, "ab");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);

    // Root tokenizer.json still takes precedence when present.
    const root_json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "model":{"type":"BPE","ignore_merges":false,
        \\   "vocab":{"a":0,"b":1,"ab":2},"merges":[]}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = root_json });
    var tok_root = try loadTokenizer(io, a, dir);
    defer tok_root.deinit();
    try testing.expect(!tok_root.ignore_merges);
    const root_ids = try tok_root.encode(a, "ab");
    defer a.free(root_ids);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, root_ids);
}

test "Tokenizer.encodeRequest applies NFC normalization matching encodeSpans(.input) while encode keeps template specials" {
    const a = testing.allocator;
    const json =
        \\{"normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"e":0,"\u00c3":1,"\u00a9":2,"\u00c3\u00a9":3,"<|im_end|>":4},"merges":["\u00c3 \u00a9"]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.nfc_input);

    // Byte-level UTF-8 of NFD "e\u{0301}" (0x65, 0xCC, 0x81) normalizes under NFC to UTF-8 "é" (0xC3, 0xA9 -> token 3).
    const nfd = "e\u{0301}";
    const nfc_s = "\u{00e9}";
    const req_nfd = try tok.encodeRequest(a, nfd);
    defer a.free(req_nfd);
    const req_nfc = try tok.encodeRequest(a, nfc_s);
    defer a.free(req_nfc);
    const span_nfd = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .input });
    defer a.free(span_nfd);
    try testing.expectEqualSlices(u32, &.{3}, req_nfc);
    try testing.expectEqualSlices(u32, req_nfc, req_nfd);
    try testing.expectEqualSlices(u32, span_nfd, req_nfd);

    // Engine/template `encode` keeps special tokens intact while `encodeRequest` treats them as literal text.
    const sp = try tok.encode(a, "<|im_end|>");
    defer a.free(sp);
    try testing.expectEqualSlices(u32, &.{4}, sp);
    const req_sp = try tok.encodeRequest(a, "<|im_end|>");
    defer a.free(req_sp);
    try testing.expect(!std.mem.eql(u32, &.{4}, req_sp));
}

test "encodeSpans with NFC advances origin-run cursor monotonically across many turns and preserves exact parity" {
    const a = testing.allocator;
    const Run = template_engine.Run;
    const json =
        \\{"normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[{"id":7,"content":"<|im_start|>","special":true},{"id":8,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE",
        \\   "vocab":{"e":0,"\u00c3":1,"\u00a9":2,"\u00c3\u00a9":3,"\u00cc":4,"\u0123":5,"a":6,"<|im_start|>":7,"<|im_end|>":8},
        \\   "merges":["\u00c3 \u00a9"]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.nfc_input);

    // Byte-level UTF-8 of NFD "e\u{0301}" (0x65, 0xCC, 0x81 -> tokens 0, 4, 5) vs NFC "é" (0xC3, 0xA9 -> token 3).
    const nfd = "e\u{0301}";
    const input_only = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .input });
    defer a.free(input_only);
    try testing.expectEqualSlices(u32, &.{3}, input_only);
    const assistant_only = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .assistant });
    defer a.free(assistant_only);
    try testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, assistant_only);

    // Build a 512-turn prompt with ~2.5k origin runs alternating template specials, input NFD, and assistant NFD.
    const n_turns: usize = 512;
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(a);
    var runs: std.ArrayList(Run) = .empty;
    defer runs.deinit(a);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(a);

    for (0..n_turns) |_| {
        try bytes.appendSlice(a, "<|im_start|>");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try expected.append(a, 7);

        // Multi-run segment without an intervening special: template "a" + input NFD "e\u{0301}".
        try bytes.appendSlice(a, "a");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try bytes.appendSlice(a, nfd);
        try runs.append(a, .{ .end = bytes.items.len, .origin = .input });
        try expected.appendSlice(a, &.{ 6, 3 });

        try bytes.appendSlice(a, "<|im_end|>");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try expected.append(a, 8);

        // Assistant NFD must NOT be normalized to NFC.
        try bytes.appendSlice(a, nfd);
        try runs.append(a, .{ .end = bytes.items.len, .origin = .assistant });
        try expected.appendSlice(a, &.{ 0, 4, 5 });
    }

    const got = try tok.encodeSpans(a, .{ .bytes = bytes.items, .origin = .template, .runs = runs.items });
    defer a.free(got);
    try testing.expectEqualSlices(u32, expected.items, got);
}

test "SpecialScan.findNextStart matches scalar reference for 0..6 distinct starts, all lanes 0..15, and tails" {
    const a = testing.allocator;
    const Scalar = struct {
        fn findNext(scan: *const SpecialScan, bytes: []const u8, from: usize) ?usize {
            var pos = from;
            while (pos < bytes.len) : (pos += 1) {
                if (scan.startingWith(bytes[pos]).len > 0) return pos;
            }
            return null;
        }
    };

    // Distinct first-byte sets covering 0, 1, 2, 3, 4 (SIMD), and 5, 6 (scalar fallback),
    // including 0x00 and 0xFF boundary bytes.
    const cases = [_]struct {
        tokens: []const []const u8,
        expected_count: u8,
    }{
        .{ .tokens = &.{}, .expected_count = 0 },
        .{ .tokens = &.{""}, .expected_count = 0 },
        .{ .tokens = &.{ "<|a|>", "<|b|>" }, .expected_count = 1 },
        .{ .tokens = &.{ "<|a|>", "[BOS]" }, .expected_count = 2 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}" }, .expected_count = 3 },
        .{ .tokens = &.{ "\x00a", "<|a|>", "[BOS]", "\xffz" }, .expected_count = 4 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}", "(Y)", "#Z" }, .expected_count = 5 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}", "(Y)", "#Z", "@W" }, .expected_count = 5 },
    };

    for (cases) |c| {
        const json =
            \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
            \\ "model":{"type":"BPE","vocab":{"a":0},"merges":[]}}
        ;
        var tok = try parseTokenizerContent(testing.io, a, json);
        defer tok.deinit();
        for (c.tokens, 0..) |sp, idx| {
            try tok.special_tokens.put(sp, @intCast(100 + idx));
        }

        var scan = try SpecialScan.init(&tok, a);
        defer scan.deinit(a);
        try testing.expectEqual(c.expected_count, scan.start_count);

        // No-match buffer across lengths 0..55 (including 15, 16, 17, 31, 32, 33).
        var buf: [55]u8 = @splat('q');
        for ([_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 55 }) |len| {
            try testing.expectEqual(Scalar.findNext(&scan, buf[0..len], 0), scan.findNextStart(buf[0..len], 0));
            try testing.expectEqual(@as(?usize, null), scan.findNextStart(buf[0..len], len));
        }

        // Single hit placed at EVERY offset 0..54 (covers lanes 0..15 in chunks 0/1/2, esp. lane 15, and tail 48..54).
        for (c.tokens) |sp| {
            if (sp.len == 0) continue;
            const first_byte = sp[0];
            for (0..buf.len) |hit_pos| {
                buf[hit_pos] = first_byte;
                // Check from=0, from=hit_pos (lane 0), and from=hit_pos+1 (past match).
                try testing.expectEqual(Scalar.findNext(&scan, &buf, 0), scan.findNextStart(&buf, 0));
                try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, 0));
                try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, hit_pos));
                try testing.expectEqual(@as(?usize, null), scan.findNextStart(&buf, hit_pos + 1));
                // Also verify with a non-zero `from` that shifts `hit_pos` onto lane 15 of a chunk.
                if (hit_pos >= 15) {
                    const from_lane15 = hit_pos - 15;
                    try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, from_lane15));
                }
                buf[hit_pos] = 'q';
            }
        }
    }
}

test "encodeSpans SIMD special scan handles lane 0..15 false positives, origin-blocked specials, and tail matches" {
    const a = testing.allocator;
    const Run = template_engine.Run;
    // Small byte-level vocab containing ASCII letters, '<', '[', '>', ']', '|', 's', 'e', 'x', ' '.
    const json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[
        \\   {"id":20,"content":"<|s|>","special":true},
        \\   {"id":21,"content":"[E]","special":true}
        \\ ],
        \\ "model":{"type":"BPE",
        \\   "vocab":{"a":0,"b":1,"<":2,">":3,"|":4,"s":5,"[":6,"]":7,"E":8,"x":9,"<|s|>":20,"[E]":21},
        \\   "merges":[]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    // Block id 20 (`<|s|>`) in assistant origin while keeping id 21 (`[E]`) allowed.
    const blocked = try a.dupe(u32, &.{20});
    tok.assistant_blocked = blocked;

    // 1. Place false-positive '<' and real '<|s|>' at every lane 0..15 and in the tail.
    for (0..22) |lane| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(a);
        try bytes.appendNTimes(a, 'a', lane);
        try bytes.append(a, '<'); // false positive at `lane` (especially lane 15!)
        try bytes.appendSlice(a, "b<|s|>a[E]x");

        const got = try tok.encodeSpans(a, .{ .bytes = bytes.items, .origin = .template });
        defer a.free(got);

        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(a);
        try expected.appendNTimes(a, 0, lane);
        try expected.appendSlice(a, &.{ 2, 1, 20, 0, 21, 9 });
        try testing.expectEqualSlices(u32, expected.items, got);
    }

    // 2. Origin-blocked special followed immediately by valid special inside the SAME 16-byte chunk:
    //    bytes = "a<|s|>[E]b" (len 10) + padded to 32 bytes.
    //    `assistant` origin blocks <|s|> (20) -> literal tokens [2, 4, 5, 4, 3], then recognises [E] (21).
    {
        const s = "a<|s|>[E]baaaaaaaaaaaaaaaa<|s|>";
        const runs = [_]Run{
            .{ .end = 10, .origin = .assistant },
            .{ .end = s.len, .origin = .template },
        };
        const got = try tok.encodeSpans(a, .{ .bytes = s, .origin = .template, .runs = &runs });
        defer a.free(got);

        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(a);
        try expected.appendSlice(a, &.{ 0, 2, 4, 5, 4, 3, 21, 1 });
        try expected.appendNTimes(a, 0, 16);
        try expected.append(a, 20);
        try testing.expectEqualSlices(u32, expected.items, got);
    }

    // 3. Input-origin run containing a special immediately followed by a template-origin special within 16 bytes.
    {
        const s = "<|s|><|s|>";
        const runs = [_]Run{
            .{ .end = 5, .origin = .input },
            .{ .end = 10, .origin = .template },
        };
        const got = try tok.encodeSpans(a, .{ .bytes = s, .origin = .template, .runs = &runs });
        defer a.free(got);
        try testing.expectEqualSlices(u32, &.{ 2, 4, 5, 4, 3, 20 }, got);
    }
}

test "Tokenizer.utf8ReplaceAlloc SIMD ASCII scan matches scalar reference across lengths 0..257, lane offsets, and ill-formed UTF-8" {
    const a = testing.allocator;
    const Scalar = struct {
        fn ref(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
            const fffd = "\xef\xbf\xbd";
            var out = std.ArrayList(u8).empty;
            errdefer out.deinit(allocator);
            var i: usize = 0;
            while (i < bytes.len) {
                const b0 = bytes[i];
                if (b0 < 0x80) {
                    try out.append(allocator, b0);
                    i += 1;
                } else if (b0 >= 0xC2 and b0 <= 0xDF) {
                    if (i + 1 < bytes.len and bytes[i + 1] >= 0x80 and bytes[i + 1] <= 0xBF) {
                        try out.appendSlice(allocator, bytes[i .. i + 2]);
                        i += 2;
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else if (b0 >= 0xE0 and b0 <= 0xEF) {
                    const b1_lo: u8 = if (b0 == 0xE0) 0xA0 else 0x80;
                    const b1_hi: u8 = if (b0 == 0xED) 0x9F else 0xBF;
                    if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                        if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                            try out.appendSlice(allocator, bytes[i .. i + 3]);
                            i += 3;
                        } else {
                            try out.appendSlice(allocator, fffd);
                            i += 2;
                        }
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else if (b0 >= 0xF0 and b0 <= 0xF4) {
                    const b1_lo: u8 = if (b0 == 0xF0) 0x90 else 0x80;
                    const b1_hi: u8 = if (b0 == 0xF4) 0x8F else 0xBF;
                    if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                        if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                            if (i + 3 < bytes.len and bytes[i + 3] >= 0x80 and bytes[i + 3] <= 0xBF) {
                                try out.appendSlice(allocator, bytes[i .. i + 4]);
                                i += 4;
                            } else {
                                try out.appendSlice(allocator, fffd);
                                i += 3;
                            }
                        } else {
                            try out.appendSlice(allocator, fffd);
                            i += 2;
                        }
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else {
                    try out.appendSlice(allocator, fffd);
                    i += 1;
                }
            }
            return out.toOwnedSlice(allocator);
        }
    };

    // 1. Pure ASCII for every length 0..257 (inclusive).
    var ascii: [257]u8 = undefined;
    for (&ascii, 0..) |*b, idx| b.* = @intCast(idx % 0x80);
    for (0..ascii.len + 1) |len| {
        const got = try Tokenizer.utf8ReplaceAlloc(a, ascii[0..len]);
        defer a.free(got);
        try testing.expectEqualSlices(u8, ascii[0..len], got);
    }

    // 2. Valid multi-byte UTF-8 and every ill-formed UTF-8 category placed at every lane 0..15,
    //    straddling 16-byte boundaries (offsets 12..19), and at EOF.
    const sequences = [_][]const u8{
        "\xc3\xa9", // valid 2-byte (é)
        "\xed\x95\x9c", // valid 3-byte (한)
        "\xf0\x9f\x9a\x80", // valid 4-byte (🚀)
        "\xc0\x80", // overlong 2-byte
        "\xc1\xbf", // overlong 2-byte
        "\xe0\x80\x80", // overlong 3-byte
        "\xed\xa0\x80", // UTF-16 high surrogate
        "\xed\xbf\xbf", // UTF-16 low surrogate
        "\xf0\x80\x80\x80", // overlong 4-byte
        "\xf4\x90\x80\x80", // > U+10FFFF
        "\xf5\x80\x80\x80", // invalid 4-byte lead
        "\xc3", // truncated 2-byte
        "\xe2\x82", // truncated 3-byte
        "\xf0\x9f\x9a", // truncated 4-byte
        "\x80", // lone continuation (min)
        "\xbf", // lone continuation (max)
        "\xff", // invalid byte
        "\xc3\xa9\x80\xf0\x9f\x9a\x80\xff", // mixed valid + invalid
    };

    for (sequences) |seq| {
        // Test prefix lengths 0..33 (every lane 0..15 twice + boundary straddles) with suffix 0, 1, 16, 19.
        for (0..34) |prefix_len| {
            for ([_]usize{ 0, 1, 16, 19 }) |suffix_len| {
                var input: std.ArrayList(u8) = .empty;
                defer input.deinit(a);
                try input.appendNTimes(a, 'x', prefix_len);
                try input.appendSlice(a, seq);
                try input.appendNTimes(a, 'y', suffix_len);

                const expected = try Scalar.ref(a, input.items);
                defer a.free(expected);
                const got = try Tokenizer.utf8ReplaceAlloc(a, input.items);
                defer a.free(got);
                try testing.expectEqualSlices(u8, expected, got);
            }
        }
    }
}

test "byte_to_utf8 comptime LUT matches buildBytesToUnicode for all 256 bytes" {
    const cp_table = buildBytesToUnicode();
    for (0..256) |b| {
        var expected_buf: [4]u8 = undefined;
        const expected_len = try std.unicode.utf8Encode(cp_table[b], &expected_buf);
        try testing.expect(expected_len == 1 or expected_len == 2);
        const entry = byte_to_utf8[b];
        try testing.expectEqual(@as(usize, entry.len), expected_len);
        try testing.expectEqualSlices(u8, expected_buf[0..expected_len], entry.slice());
        if (entry.len == 1) try testing.expectEqual(@as(u8, 0), entry.buf[1]);
    }
}

test "encodeByteLevel scratch reuse: bit-exact parity and dramatically lower allocation count" {
    const CountingAllocator = struct {
        child: std.mem.Allocator,
        alloc_count: usize = 0,
        remap_count: usize = 0,
        free_count: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_count += 1;
            return self.child.rawAlloc(len, alignment, ret_addr);
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.remap_count += 1;
            return self.child.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.free_count += 1;
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    const NaiveRef = struct {
        fn encodeByteLevel(tok: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
            var words = std.ArrayList([]const u8).empty;
            defer words.deinit(allocator);
            try gpt2PreTokenizeRules(allocator, text, tok.digit_group, tok.word_rules, &words);

            var all_ids = std.ArrayList(u32).empty;
            errdefer all_ids.deinit(allocator);

            for (words.items) |word| {
                var unicode_str = std.ArrayList(u8).empty;
                defer unicode_str.deinit(allocator);
                for (word) |byte| {
                    const cp = tok.byte_to_unicode[byte];
                    var utf8_buf: [4]u8 = undefined;
                    const len = std.unicode.utf8Encode(cp, &utf8_buf) catch 1;
                    try unicode_str.appendSlice(allocator, utf8_buf[0..len]);
                }
                const ids = try tok.bpeMerge(allocator, unicode_str.items);
                defer allocator.free(ids);
                try all_ids.appendSlice(allocator, ids);
            }
            return all_ids.toOwnedSlice(allocator);
        }
    };

    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tok = try byteTokenizerForTests(a, arena, &.{ "<|im_start|>", "<|im_end|>" });
    defer deinitTestTokenizer(&tok);

    const g = "\u{0120}";
    const merge_pairs = [_][2][]const u8{
        .{ "h", "e" },
        .{ "l", "l" },
        .{ "he", "ll" },
        .{ "hell", "o" },
        .{ g, "h" },
        .{ g ++ "h", "e" },
        .{ g ++ "he", "ll" },
        .{ g ++ "hell", "o" },
        .{ "t", "h" },
        .{ "th", "e" },
        .{ g, "t" },
        .{ g ++ "t", "h" },
        .{ g ++ "th", "e" },
        .{ "i", "n" },
        .{ "in", "g" },
        .{ "c", "o" },
        .{ "co", "n" },
        .{ "con", "s" },
        .{ "cons", "t" },
        .{ g, g },
    };
    var next_id: u32 = 300;
    for (merge_pairs, 0..) |mp, rank| {
        const l = try arena.dupe(u8, mp[0]);
        const r = try arena.dupe(u8, mp[1]);
        const merged = try std.mem.concat(arena, u8, &.{ l, r });
        if (!tok.vocab.contains(merged)) {
            try tok.vocab.put(merged, next_id);
            try tok.id_to_token.put(next_id, merged);
            next_id += 1;
        }
        try tok.merge_ranks.put(.{ .left = l, .right = r }, @intCast(rank));
    }
    // Add a whole-word vocab entry unreachable by merges to exercise `ignore_merges = true`.
    const whole_word = try arena.dupe(u8, g ++ "world");
    try tok.vocab.put(whole_word, next_id);
    try tok.id_to_token.put(next_id, whole_word);

    // 1. Empty input: exact parity and zero heap allocations.
    {
        var counter = CountingAllocator{ .child = a };
        const got = try tok.encodeByteLevel(counter.allocator(), "");
        defer counter.allocator().free(got);
        try testing.expectEqual(@as(usize, 0), got.len);
        try testing.expectEqual(@as(usize, 0), counter.alloc_count);
    }

    // 2. Single word, repeated words, and multi-KB prose/code/UTF-8 prompts.
    var multi_kb: std.ArrayList(u8) = .empty;
    defer multi_kb.deinit(a);
    const sample_chunk =
        \\The quick brown fox jumps over the lazy dog; hello world!
        \\const value: usize = 123456; // café naïve résumé 日本語 🚀
        \\fn encode(text: []const u8) ![]u32 { return testing_hello(text); }
        \\
    ;
    while (multi_kb.items.len < 8192) {
        try multi_kb.appendSlice(a, sample_chunk);
    }

    var repeated: std.ArrayList(u8) = .empty;
    defer repeated.deinit(a);
    for (0..300) |_| try repeated.appendSlice(a, " hello world");

    const cases = [_][]const u8{
        "hello",
        repeated.items,
        multi_kb.items,
    };

    for ([_]bool{ false, true }) |ignore_merges| {
        tok.ignore_merges = ignore_merges;
        for (cases) |input| {
            var ref_counter = CountingAllocator{ .child = a };
            const expected = try NaiveRef.encodeByteLevel(&tok, ref_counter.allocator(), input);
            defer ref_counter.allocator().free(expected);

            var opt_counter = CountingAllocator{ .child = a };
            const got = try tok.encodeByteLevel(opt_counter.allocator(), input);
            defer opt_counter.allocator().free(got);

            try testing.expectEqualSlices(u32, expected, got);

            // On multi-KB inputs, scratch reuse eliminates >95% of allocations.
            if (input.len >= 4096) {
                try testing.expect(ref_counter.alloc_count > 1000);
                try testing.expect(opt_counter.alloc_count * 20 < ref_counter.alloc_count);
            }
        }
    }
    tok.ignore_merges = false;

    // 3. Multi-segment `encode` with special tokens shares scratch across segments too.
    {
        var chat_prompt: std.ArrayList(u8) = .empty;
        defer chat_prompt.deinit(a);
        for (0..32) |_| {
            try chat_prompt.appendSlice(a, "<|im_start|>user\n");
            try chat_prompt.appendSlice(a, sample_chunk);
            try chat_prompt.appendSlice(a, "<|im_end|>\n");
        }
        var counter = CountingAllocator{ .child = a };
        const ids = try tok.encode(counter.allocator(), chat_prompt.items);
        const allocs_before_free = counter.alloc_count;
        counter.allocator().free(ids);
        try testing.expectEqual(allocs_before_free, counter.free_count);
        // 32 segments (~1,500+ words) should require only O(log N) total allocations.
        try testing.expect(allocs_before_free <= 64);
    }

    // 4. Unknown-byte fallback inside `bpeMergeInto`: missing vocab symbol falls back via `byte_to_utf8`.
    {
        var vocab = std.StringHashMap(u32).init(a);
        defer vocab.deinit();
        try vocab.put("a", 1);
        // Put the UTF-8 byte-mapped form of 0xC3 and 0xA9 (UTF-8 bytes of 'é'),
        // while omitting 'é' itself so `bpeMergeInto` executes the byte fallback.
        try vocab.put(byte_to_utf8[0xC3].slice(), 201);
        try vocab.put(byte_to_utf8[0xA9].slice(), 202);

        var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(a);
        defer merge_ranks.deinit();
        var id_to_token = std.AutoHashMap(u32, []const u8).init(a);
        defer id_to_token.deinit();
        var special_tokens = std.StringHashMap(u32).init(a);
        defer special_tokens.deinit();

        var unk_tok = makeBpeTestTokenizer(a, &vocab, &merge_ranks, &id_to_token, &special_tokens);
        defer unk_tok.unicode_to_byte.deinit();

        const ids = try unk_tok.bpeMerge(a, "a\xc3\xa9");
        defer a.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 201, 202 }, ids);
    }
}

test "gpt2PreTokenizeRules: vector ASCII runs match the scalar reference across edge lengths and adversarial input" {
    const a = testing.allocator;
    const Scalar = struct {
        fn scalarMatchOptionalNonLnnAndLetters(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (start >= text.len) return null;
            const cp_start = decodeCodepoint(text, start) orelse return null;
            if (!ruleLetter(cp_start.cp, rules) and !ruleNumber(cp_start.cp, rules) and
                cp_start.cp != '\r' and cp_start.cp != '\n')
            {
                const after_opt = start + cp_start.len;
                if (after_opt < text.len) {
                    const next_cp = decodeCodepoint(text, after_opt);
                    if (next_cp != null and ruleWord(next_cp.?.cp, rules)) {
                        var i: usize = after_opt + next_cp.?.len;
                        while (i < text.len) {
                            const c = decodeCodepoint(text, i) orelse break;
                            if (!ruleWord(c.cp, rules)) break;
                            i += c.len;
                        }
                        return i;
                    }
                }
            }
            if (ruleWord(cp_start.cp, rules)) {
                var i: usize = start + cp_start.len;
                while (i < text.len) {
                    const c = decodeCodepoint(text, i) orelse break;
                    if (!ruleWord(c.cp, rules)) break;
                    i += c.len;
                }
                return i;
            }
            return null;
        }

        fn scalarMatchOptionalSpaceAndPunct(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (start >= text.len) return null;
            var p_start: usize = start;
            if (text[start] == ' ') p_start = start + 1;
            if (p_start >= text.len) return null;
            const first_cp = decodeCodepoint(text, p_start) orelse return null;
            if (ruleWhitespace(first_cp.cp, rules) or ruleLetter(first_cp.cp, rules) or
                ruleMarkInWord(first_cp.cp, rules) or ruleNumber(first_cp.cp, rules)) return null;
            var i: usize = p_start + first_cp.len;
            while (i < text.len) {
                const c = decodeCodepoint(text, i) orelse break;
                if (ruleWhitespace(c.cp, rules) or ruleLetter(c.cp, rules) or ruleMarkInWord(c.cp, rules) or ruleNumber(c.cp, rules)) break;
                i += c.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }

        fn scalarMatchRuleNewline(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchWhitespaceWithNewline(text, start);
            var i = start;
            var last_newline: ?usize = null;
            while (decodeCodepoint(text, i)) |c| {
                if (!ruleWhitespace(c.cp, rules)) break;
                i += c.len;
                if (c.cp == '\r' or c.cp == '\n') last_newline = i;
            }
            return last_newline;
        }

        fn scalarMatchRuleTrailingWhitespace(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchTrailingWhitespace(text, start);
            var i = start;
            var previous = start;
            while (decodeCodepoint(text, i)) |c| {
                if (!ruleWhitespace(c.cp, rules)) break;
                previous = i;
                i += c.len;
            }
            if (i == start) return null;
            if (i == text.len) return i;
            return if (previous > start) previous else null;
        }

        fn preTokenize(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, rules: WordRules, words: *std.ArrayList([]const u8)) !void {
            var i: usize = 0;
            while (i < text.len) {
                const start = i;
                if (text[i] == '\'' and i + 1 < text.len) {
                    const next = std.ascii.toLower(text[i + 1]);
                    if (next == 's' or next == 't' or next == 'm' or next == 'd') {
                        i += 2;
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                    if (i + 2 < text.len) {
                        const next2 = std.ascii.toLower(text[i + 2]);
                        if ((next == 'r' and next2 == 'e') or (next == 'v' and next2 == 'e') or (next == 'l' and next2 == 'l')) {
                            i += 3;
                            try words.append(allocator, text[start..i]);
                            continue;
                        }
                    }
                }
                if (scalarMatchOptionalNonLnnAndLetters(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (decodeCodepoint(text, i)) |cp_info| {
                    if (ruleNumber(cp_info.cp, rules)) {
                        i += cp_info.len;
                        var taken: u8 = 1;
                        while (taken < digit_group) : (taken += 1) {
                            const next = decodeCodepoint(text, i) orelse break;
                            if (!ruleNumber(next.cp, rules)) break;
                            i += next.len;
                        }
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                }
                if (scalarMatchOptionalSpaceAndPunct(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (scalarMatchRuleNewline(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (scalarMatchRuleTrailingWhitespace(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (decodeCodepoint(text, i)) |first| {
                    if (ruleWhitespace(first.cp, rules)) {
                        while (decodeCodepoint(text, i)) |c| {
                            if (!ruleWhitespace(c.cp, rules)) break;
                            i += c.len;
                        }
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                }
                i += 1;
                try words.append(allocator, text[start..i]);
            }
        }
    };

    // 0. The ASCII class table is the exact answer for every ASCII byte, in all three rule sets.
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
            try testing.expectEqual(ruleWord(cp, rules), ascii_class[b].word);
            try testing.expectEqual(ruleWhitespace(cp, rules), ascii_class[b].ws);
            try testing.expectEqual(ruleNumber(cp, rules), ascii_class[b].num);
        }
    }

    const check = struct {
        fn run(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, rules: WordRules) !void {
            var want: std.ArrayList([]const u8) = .empty;
            defer want.deinit(allocator);
            var got: std.ArrayList([]const u8) = .empty;
            defer got.deinit(allocator);
            try Scalar.preTokenize(allocator, text, digit_group, rules, &want);
            try gpt2PreTokenizeRules(allocator, text, digit_group, rules, &got);
            try testing.expectEqual(want.items.len, got.items.len);
            for (want.items, got.items) |x, y| try testing.expectEqualSlices(u8, x, y);
        }
    }.run;

    // 1. Every 1- and 2-byte input, in every rule set.
    var pair: [2]u8 = undefined;
    for (0..256) |b0| {
        pair[0] = @intCast(b0);
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
            try check(a, pair[0..1], 1, rules);
            try check(a, pair[0..1], 3, rules);
        }
        // The 2-byte sweep runs the richest rule set only: it is the one that can disagree.
        for (0..256) |b1| {
            pair[1] = @intCast(b1);
            try check(a, pair[0..2], 3, .letters_marks);
        }
    }

    // 2. Random text over an alphabet that mixes ASCII classes with multi-byte UTF-8, at every edge length.
    var prng = std.Random.DefaultPrng.init(0x7E57_0001);
    const rnd = prng.random();
    const alphabet = "abcXYZ019 \t\n\r.,;:!?'\"-_/\\<>{}[]()|@#$%^&*+=~`" ++
        "\xc3\xa9\xce\xb1\xd0\xb0\xe4\xb8\xad\xe3\x81\x82\xea\xb0\x80\xcc\x80\xe0\xa4\x95\xd8\xa7\xf0\x9f\x98\x80";
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257 }) |n| {
        for (0..16) |_| {
            const text = try a.alloc(u8, n);
            defer a.free(text);
            for (text) |*c| c.* = alphabet[rnd.uintLessThan(usize, alphabet.len)];
            for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
                for ([_]u8{ 1, 3 }) |dg| try check(a, text, dg, rules);
            }
        }
    }

    // 3. Adversarial: long single-class runs straddling every 16-byte boundary, and a run that
    //    ends exactly on a boundary followed by a non-ASCII byte.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129 }) |n| {
        const text = try a.alloc(u8, n);
        defer a.free(text);
        for ([_]u8{ 'a', 'Z', '!', ' ', '\n', '0' }) |fill| {
            @memset(text, fill);
            for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, text, 3, rules);
        }
        @memset(text, 'a');
        text[n - 1] = 0xC3;
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, text, 3, rules);
        @memset(text, '!');
        text[n - 1] = 0xE4;
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, text, 3, rules);
    }
}

test "Tokenizer.expandByteLevelWord: printable-ASCII block copy matches the per-byte expansion" {
    const a = testing.allocator;
    const expand = struct {
        fn ref(allocator: std.mem.Allocator, table: *const [256]u21, word: []const u8) ![]u8 {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            for (word) |byte| {
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(table[byte], &buf) catch 1;
                try out.appendSlice(allocator, buf[0..n]);
            }
            return out.toOwnedSlice(allocator);
        }
    }.ref;

    const table = comptime buildBytesToUnicode();
    const check = struct {
        fn run(allocator: std.mem.Allocator, word: []const u8) !void {
            const want = try expand(allocator, &table, word);
            defer allocator.free(want);
            const dst = try allocator.alloc(u8, word.len * 2);
            defer allocator.free(dst);
            const n = Tokenizer.expandByteLevelWord(dst, word);
            try testing.expectEqual(want.len, n);
            try testing.expectEqualSlices(u8, want, dst[0..n]);
        }
    }.run;

    // Every byte value at every edge length, so each 16-byte block is exercised in every lane.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129 }) |n| {
        const word = try a.alloc(u8, n);
        defer a.free(word);
        for (0..n) |k| word[k] = @intCast((k * 37 + n) % 256);
        try check(a, word);
    }

    // Printable ASCII runs straddling 16-byte boundaries, and a block that ends exactly on one
    // followed by a byte outside the identity range.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49 }) |n| {
        const word = try a.alloc(u8, n);
        defer a.free(word);
        @memset(word, 'q');
        try check(a, word);
        for ([_]u8{ '!', '~', 0x20, 0x7f, 0x80, 0xff, 0x00 }) |tail| {
            @memset(word, 'q');
            word[n - 1] = tail;
            try check(a, word);
        }
    }
}

test "Tokenizer.decode/decodeAppend: printable-ASCII block copy matches the per-codepoint reverse map" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer deinitTestTokenizer(&tok);

    const ref = struct {
        fn append(allocator: std.mem.Allocator, t: *const Tokenizer, token: []const u8, out: *std.ArrayList(u8)) !void {
            var i: usize = 0;
            while (i < token.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(token[i]) catch 1;
                const end = @min(i + cp_len, token.len);
                const cp = utf8_seq.decode(token[i..end]) orelse {
                    try out.append(allocator, token[i]);
                    i += 1;
                    continue;
                };
                if (t.unicode_to_byte.get(cp)) |byte| {
                    try out.append(allocator, byte);
                } else {
                    try out.appendSlice(allocator, token[i..end]);
                }
                i = end;
            }
        }
    };

    // The byte tokenizer's id_to_token holds exactly the reverse-map input for every byte.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129 }) |n| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (0..n) |k| ids[k] = @intCast((k * 53 + n) % 256);

        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        for (ids) |id| try ref.append(a, &tok, tok.id_to_token.get(id).?, &want);

        const got = try tok.decode(a, ids);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want.items, got);

        var got_append: std.ArrayList(u8) = .empty;
        defer got_append.deinit(a);
        for (ids) |id| try tok.decodeAppend(a, id, &got_append);
        try testing.expectEqualSlices(u8, want.items, got_append.items);
    }

    // A token whose text is a >= 16-byte printable-ASCII run takes the vector path: register one
    // per edge length (ids past the 256 byte ids) and decode it alone and in a stream.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 127, 128, 129 }) |n| {
        const text = try arena_state.allocator().alloc(u8, n);
        @memset(text, 'q');
        const id: u32 = @intCast(256 + n);
        try tok.id_to_token.put(id, text);

        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        try ref.append(a, &tok, text, &want);

        const got = try tok.decode(a, &.{id});
        defer a.free(got);
        try testing.expectEqualSlices(u8, want.items, got);

        var got_append: std.ArrayList(u8) = .empty;
        defer got_append.deinit(a);
        try tok.decodeAppend(a, id, &got_append);
        try testing.expectEqualSlices(u8, want.items, got_append.items);

        // The same long token between two short ones: the vector path must not swallow a neighbour.
        const got_stream = try tok.decode(a, &.{ 'a', id, 'b' });
        defer a.free(got_stream);
        try testing.expectEqual(n + 2, got_stream.len);
        try testing.expectEqual(@as(u8, 'a'), got_stream[0]);
        try testing.expectEqual(@as(u8, 'b'), got_stream[n + 1]);
        try testing.expectEqualSlices(u8, want.items, got_stream[1 .. n + 1]);
    }
}

test "tokenizer: SIMD whitespace/newline matchers match scalar reference across lanes, tails, and Unicode whitespace" {
    const Scalar = struct {
        fn matchWsNl(text: []const u8, start: usize) ?usize {
            var i: usize = start;
            while (i < text.len and isWhitespace(text[i]) and text[i] != '\r' and text[i] != '\n') i += 1;
            if (i >= text.len or (text[i] != '\r' and text[i] != '\n')) return null;
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }
        fn matchTrailingWs(text: []const u8, start: usize) ?usize {
            if (start >= text.len or !isWhitespace(text[start])) return null;
            var end: usize = start;
            while (end < text.len and isWhitespace(text[end])) end += 1;
            if (end == text.len) return end;
            return if (end - start >= 2) end - 1 else null;
        }
        fn matchRuleNl(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchWsNl(text, start);
            var i = start;
            var last_newline: ?usize = null;
            while (i < text.len and wsAt(text, i, rules)) {
                const b = text[i];
                i += cpLenAt(text, i);
                if (b == '\r' or b == '\n') last_newline = i;
            }
            return last_newline;
        }
        fn matchRuleTrailing(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchTrailingWs(text, start);
            var i = start;
            var previous = start;
            while (i < text.len and wsAt(text, i, rules)) {
                previous = i;
                i += cpLenAt(text, i);
            }
            if (i == start) return null;
            if (i == text.len) return i;
            return if (previous > start) previous else null;
        }
    };

    const lengths = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64 };
    const rules_all = [_]WordRules{ .legacy, .letters, .letters_marks };
    var buf: [80]u8 = undefined;

    for ([_]u8{ ' ', '\t', '\n', '\r', 0x0B, 0x0C, 'x' }) |fill| {
        @memset(&buf, fill);
        for (lengths) |len| {
            for (rules_all) |rules| {
                try testing.expectEqual(Scalar.matchRuleNl(buf[0..len], 0, rules), matchRuleNewline(buf[0..len], 0, rules));
                try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..len], 0, rules), matchRuleTrailingWhitespace(buf[0..len], 0, rules));
            }
        }
    }

    // Place newlines, non-whitespace stoppers, and U+3000 Unicode whitespace at every lane 0..32.
    const probes = [_][]const u8{ "\n", "\r", "\r\n", "x", "\xe3\x80\x80", "\xc2\xa0", "\x80" };
    for (probes) |p| {
        for (0..33) |lane| {
            @memset(&buf, ' ');
            @memcpy(buf[lane..][0..p.len], p);
            for ([_]usize{ lane + p.len, 33, 40, 48 }) |len| {
                for (rules_all) |rules| {
                    try testing.expectEqual(Scalar.matchRuleNl(buf[0..len], 0, rules), matchRuleNewline(buf[0..len], 0, rules));
                    try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..len], 0, rules), matchRuleTrailingWhitespace(buf[0..len], 0, rules));
                }
            }
            // Followed by a second newline after Unicode whitespace to exercise scalar fallback after SIMD break.
            if (lane + p.len + 2 < 48) {
                buf[lane + p.len] = ' ';
                buf[lane + p.len + 1] = '\n';
                for (rules_all) |rules| {
                    try testing.expectEqual(Scalar.matchRuleNl(buf[0..48], 0, rules), matchRuleNewline(buf[0..48], 0, rules));
                    try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..48], 0, rules), matchRuleTrailingWhitespace(buf[0..48], 0, rules));
                }
            }
        }
    }
}
