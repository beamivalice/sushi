const std = @import("std");
const build_options = @import("build_options");
const testing = std.testing;
const unicode_props = @import("tokenizer_unicode.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const arch_chat = @import("../arch/chat.zig");
const template_engine = @import("../template/template.zig");
const prefix_policy = @import("../prefix_policy.zig");
const pretok_json = @import("pretok_json.zig");
const segment_cache_mod = @import("segment_cache.zig");
const prompt_tok_cache_mod = @import("prompt_tok_cache.zig");
const utf8_seq = @import("utf8_seq.zig");
const nfc = @import("tokenizer_nfc.zig");
const tekken_mod = @import("tokenizer_tekken.zig");
const tokenizer_types = @import("tokenizer_types.zig");
pub const TokenizerOpaque = tokenizer_types.TokenizerOpaque;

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

pub const WordRules = tokenizer_types.WordRules;
pub const FlaggedSpecial = tokenizer_types.FlaggedSpecial;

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
/// byte and 2-byte radix sub-tables once per load, so scanning rejects non-matching `<` / `[`
/// occurrences in O(1) however many specials share a first byte.
pub const SpecialScan = struct {
    const Cand = struct { bytes: []const u8, id: u32 };
    /// Maximum distinct first bytes handled by the `@Vector(16, u8)` fast-path.
    const max_vec_starts = 4;
    const no_sub: u16 = std.math.maxInt(u16);

    cands: []Cand,
    /// The length of the allocation `cands` is the front of.
    all_len: usize,
    /// Maximum byte length across all indexed special tokens (0 when empty).
    max_len: usize,
    bucket_start: [257]u32,
    /// Dense 2-byte radix sub-table index per first byte (`no_sub` if no `len >= 2` special starts with `b0`).
    b0_to_sub: [256]u16,
    /// Per-first-byte 2-byte radix offsets into `cands`: `sub[b1]..sub[b1 + 1]` are candidates starting
    /// with `(b0, b1)` sorted longest-first; `sub[256]..bucket_start[b0 + 1]` holds any 1-byte special `b0`.
    sub_tables: [][257]u32,
    /// Distinct first bytes across all non-empty buckets (valid when `start_count <= max_vec_starts`).
    start_bytes: [max_vec_starts]u8,
    /// Distinct first-byte count in `0..max_vec_starts`, or `max_vec_starts + 1` when more exist.
    start_count: u8,

    pub fn init(tok: *const Tokenizer, allocator: std.mem.Allocator) !SpecialScan {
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
        std.mem.sortUnstable(Cand, cands, {}, struct {
            fn lessThan(_: void, a: Cand, b: Cand) bool {
                const a0: u8 = if (a.bytes.len > 0) a.bytes[0] else 0;
                const b0: u8 = if (b.bytes.len > 0) b.bytes[0] else 0;
                if (a0 != b0) return a0 < b0;
                // Group `len >= 2` by second byte `0..255`, placing any 1-byte special (`256`) at the tail.
                const a1: u16 = if (a.bytes.len >= 2) a.bytes[1] else 256;
                const b1: u16 = if (b.bytes.len >= 2) b.bytes[1] else 256;
                if (a1 != b1) return a1 < b1;
                if (a.bytes.len != b.bytes.len) return a.bytes.len > b.bytes.len;
                const ord = std.mem.order(u8, a.bytes, b.bytes);
                if (ord != .eq) return ord == .lt;
                return a.id < b.id;
            }
        }.lessThan);
        // bucket_start[b]..bucket_start[b+1] = candidates whose first byte is b.
        var bucket_start: [257]u32 = @splat(0);
        var start_bytes: [max_vec_starts]u8 = @splat(0);
        var start_count: u8 = 0;
        var n_sub: usize = 0;
        var ci: usize = 0;
        for (0..256) |b| {
            const start = ci;
            bucket_start[b] = @intCast(start);
            while (ci < cands.len and cands[ci].bytes.len > 0 and cands[ci].bytes[0] == b) ci += 1;
            if (ci > start) {
                if (cands[start].bytes.len >= 2) n_sub += 1;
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

        var b0_to_sub: [256]u16 = @splat(no_sub);
        const sub_tables: [][257]u32 = if (n_sub > 0) try allocator.alloc([257]u32, n_sub) else &.{};
        var sub_idx: usize = 0;
        for (0..256) |b0| {
            const b_start: usize = bucket_start[b0];
            const b_end: usize = bucket_start[b0 + 1];
            if (b_start == b_end or cands[b_start].bytes.len < 2) continue;
            b0_to_sub[b0] = @intCast(sub_idx);
            const sub = &sub_tables[sub_idx];
            var k: usize = b_start;
            for (0..256) |b1| {
                sub[b1] = @intCast(k);
                while (k < b_end and cands[k].bytes.len >= 2 and cands[k].bytes[1] == b1) k += 1;
            }
            sub[256] = @intCast(k);
            sub_idx += 1;
        }
        std.debug.assert(sub_idx == n_sub);

        return .{
            .cands = cands,
            .all_len = all.len,
            .max_len = max_len,
            .bucket_start = bucket_start,
            .b0_to_sub = b0_to_sub,
            .sub_tables = sub_tables,
            .start_bytes = start_bytes,
            .start_count = start_count,
        };
    }

    pub fn deinit(self: *SpecialScan, allocator: std.mem.Allocator) void {
        allocator.free(self.cands.ptr[0..self.all_len]);
        if (self.sub_tables.len > 0) allocator.free(self.sub_tables);
    }

    /// All specials that start with byte `b`.
    pub fn startingWith(self: *const SpecialScan, b: u8) []const Cand {
        return self.cands[self.bucket_start[b]..self.bucket_start[@as(usize, b) + 1]];
    }

    /// Specials of length >= 2 that start with `(b0, b1)`, longest first.
    pub fn startingAt2(self: *const SpecialScan, b0: u8, b1: u8) []const Cand {
        const sub_idx = self.b0_to_sub[b0];
        if (sub_idx == no_sub) return &.{};
        const sub = &self.sub_tables[sub_idx];
        return self.cands[sub[b1]..sub[@as(usize, b1) + 1]];
    }

    /// Optional 1-byte special equal to `b0` (checked only after all `len >= 2` specials fail).
    pub fn singleFor(self: *const SpecialScan, b0: u8) ?Cand {
        const sub_idx = self.b0_to_sub[b0];
        const end = self.bucket_start[@as(usize, b0) + 1];
        const start = if (sub_idx == no_sub) self.bucket_start[b0] else self.sub_tables[sub_idx][256];
        return if (start < end) self.cands[start] else null;
    }

    /// Returns the smallest index `pos >= from` in `bytes` where `bytes[pos]` begins at least one
    /// indexed special token, or `null` when no candidate start byte appears in `bytes[from..]`.
    pub fn findNextStart(self: *const SpecialScan, bytes: []const u8, from: usize) ?usize {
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
    pub inline fn toOpaque(self: *Tokenizer) *TokenizerOpaque {
        return @ptrCast(self);
    }
    pub inline fn toOpaqueConst(self: *const Tokenizer) *const TokenizerOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *TokenizerOpaque) *Tokenizer {
        return @ptrCast(@alignCast(p));
    }
    pub inline fn fromOpaqueConst(p: *const TokenizerOpaque) *const Tokenizer {
        return @ptrCast(@alignCast(p));
    }
    pub inline fn toOpaqueConstOpt(self: ?*const Tokenizer) ?*const TokenizerOpaque {
        return if (self) |p| p.toOpaqueConst() else null;
    }
    pub inline fn fromOpaqueConstOpt(p: ?*const TokenizerOpaque) ?*const Tokenizer {
        return if (p) |q| fromOpaqueConst(q) else null;
    }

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
    /// True when `unicode_to_byte` holds the standard 256-entry GPT-2 bijection (`unicode_to_byte_lut`),
    /// allowing O(1) LUT decode without HashMap lookups (custom test overrides stay on `unicode_to_byte`).
    uses_std_byte_map: bool = false,
    /// Cached `definedVocabSize()`, valid when `defined_vocab_count == id_to_token.count()`.
    defined_vocab_size: usize = 0,
    defined_vocab_count: usize = 0,
    /// Load-time flat bitset of vocab IDs carrying byte 0x0A (`\u{010A}` in byte-level BPE):
    /// `(defined_vocab + 63) / 64` words (~31 KB for 248k vocab, L1D-resident).
    /// Valid when `newline_vocab > 0 and newline_token_count == id_to_token.count()`.
    newline_bits: []u64 = &.{},
    newline_vocab: usize = 0,
    newline_token_count: usize = 0,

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
    /// Native Mistral Tekken v15 tokenizer (`tekken.json`), active when loaded instead of HF `tokenizer.json`.
    tekken: ?tekken_mod.TekkenTokenizer = null,

    // Loaded merges are immutable. Hand-built tokenizers populate merge_ranks
    // directly and leave this index empty.
    short_merges: std.HashMapUnmanaged(u64, u32, ShortContext, std.hash_map.default_max_load_percentage) = .empty,
    /// Compiled integer-ID BPE tables and persistent lock-free `<= 8B` piece memo, built by `indexSpecials`.
    id_bpe: ?IdBpeIndex = null,
    piece_memo: []PieceMemoSlot = &.{},

    const ShortContext = struct {
        pub fn hash(_: ShortContext, key: u64) u64 {
            return std.hash.int(key);
        }
        pub fn eql(_: ShortContext, a: u64, b: u64) bool {
            return a == b;
        }
    };

    pub const MergePair = struct {
        left: []const u8,
        right: []const u8,

        // Each half carries its own length, preserving split points and NULs.
        // Symbols need not have vocab IDs, even after a successful merge.
        inline fn pack(bytes: []const u8) u32 {
            return switch (bytes.len) {
                0 => 0,
                1 => 0x01000000 | @as(u32, bytes[0]),
                2 => 0x02000000 | @as(u32, std.mem.readInt(u16, bytes[0..2], .little)),
                3 => 0x03000000 | @as(u32, std.mem.readInt(u24, bytes[0..3], .little)),
                else => unreachable,
            };
        }

        inline fn shortKey(pair: MergePair) ?u64 {
            if (pair.left.len > 3 or pair.right.len > 3) return null;
            return (@as(u64, pack(pair.left)) << 32) | pack(pair.right);
        }
    };

    pub const MergePairContext = struct {
        pub fn hash(_: MergePairContext, key: MergePair) u64 {
            return std.hash.Wyhash.hash(std.hash.Wyhash.hash(0, key.left), key.right);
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
        // Map keys/values either point into `string_pool` / `parsed_json` / `tekken` (no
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
            if (self.tekken) |*tk| {
                tk.deinit();
                self.tekken = null;
            }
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
        if (self.tekken) |*tk| {
            tk.deinit();
            self.tekken = null;
        }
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
        self.short_merges.deinit(self.allocator);
        self.short_merges = .empty;
        if (self.id_bpe) |*idx| idx.deinit(self.allocator);
        self.id_bpe = null;
        if (self.piece_memo.len > 0) self.allocator.free(self.piece_memo);
        self.piece_memo = &.{};
        if (self.specials_index) |*scan| scan.deinit(self.allocator);
        self.specials_index = null;
        if (self.newline_bits.len > 0) self.allocator.free(self.newline_bits);
        self.newline_bits = &.{};
        self.newline_vocab = 0;
        self.newline_token_count = 0;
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

    /// Builds the special-token matcher every encode reads, caches `definedVocabSize`,
    /// precomputes the L1-resident `newline_bits` bitset, and compiles integer-ID BPE + lock-free piece memo.
    pub fn indexSpecials(self: *Tokenizer) !void {
        const scan = try SpecialScan.init(self, self.allocator);
        if (self.specials_index) |*old| old.deinit(self.allocator);
        self.specials_index = scan;
        self.refreshDefinedVocabSize();
        try self.buildNewlineBitset();
        try self.rebuildIdBpe();
        if (self.prompt_tok_cache) |c| c.clear();
    }

    pub fn hasCompiledIdBpe(self: *const Tokenizer) bool {
        return self.activeIdBpe() != null;
    }

    inline fn activeIdBpe(self: *const Tokenizer) ?*const IdBpeIndex {
        const idx = &(self.id_bpe orelse return null);
        if (!self.useStdByteMap()) return null;
        if (idx.vocab_count != self.vocab.count() or idx.merge_count != self.merge_ranks.count() or idx.ignore_merges != self.ignore_merges) {
            return null;
        }
        return idx;
    }

    fn rebuildIdBpe(self: *Tokenizer) !void {
        if (self.id_bpe) |*old| old.deinit(self.allocator);
        self.id_bpe = null;
        if (self.piece_memo.len > 0) self.allocator.free(self.piece_memo);
        self.piece_memo = &.{};

        if (!self.useStdByteMap()) return;
        var built = try IdBpeIndex.init(self, self.allocator);
        errdefer if (built) |*b| b.deinit(self.allocator);
        var memo: []PieceMemoSlot = &.{};
        if (built != null and (self.merge_ranks.count() > 0 or self.ignore_merges)) {
            const memo_slots: usize = if (self.vocab.count() >= 4096) 16384 else 256;
            memo = try self.allocator.alloc(PieceMemoSlot, memo_slots);
            for (memo) |*slot| slot.* = .{};
        }
        self.id_bpe = built;
        self.piece_memo = memo;
    }

    /// Precomputes a flat bitset (`(defined_vocab_size + 63) / 64` words) marking every token
    /// carrying `\u{010A}` so `tokenHasNewline` runs in O(1) L1 cache without HashMap lookups.
    pub fn buildNewlineBitset(self: *Tokenizer) !void {
        if (self.newline_bits.len > 0) {
            self.allocator.free(self.newline_bits);
            self.newline_bits = &.{};
        }
        self.newline_vocab = 0;
        self.newline_token_count = 0;
        if (self.defined_vocab_count != self.id_to_token.count()) self.refreshDefinedVocabSize();
        const vocab = self.defined_vocab_size;
        const count = self.id_to_token.count();
        if (vocab == 0 or count == 0 or vocab > (1 << 24)) return;
        const nwords = (vocab + 63) / 64;
        const bits = try self.allocator.alloc(u64, nwords);
        @memset(bits, 0);
        var it = self.id_to_token.iterator();
        while (it.next()) |entry| {
            const id = entry.key_ptr.*;
            if (id < vocab and std.mem.indexOf(u8, entry.value_ptr.*, "\u{010A}") != null) {
                bits[id >> 6] |= @as(u64, 1) << @intCast(id & 63);
            }
        }
        self.newline_bits = bits;
        self.newline_vocab = vocab;
        self.newline_token_count = count;
    }

    /// Recomputes and caches `definedVocabSize()` for O(1) reads during decode/prefill logprobs.
    pub fn refreshDefinedVocabSize(self: *Tokenizer) void {
        const n = self.id_to_token.count();
        if (n == 0) {
            self.defined_vocab_size = 0;
            self.defined_vocab_count = 0;
            return;
        }
        var highest: u32 = 0;
        var it = self.id_to_token.keyIterator();
        while (it.next()) |id| {
            if (id.* > highest) highest = id.*;
        }
        self.defined_vocab_size = @as(usize, highest) + 1;
        self.defined_vocab_count = n;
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
            var opener_str: []const u8 = "";
            while (it.next()) |e| if (e.key_ptr.len > opener_str.len and std.mem.startsWith(u8, t, e.key_ptr.*)) {
                opener = e.value_ptr.*;
                opener_str = e.key_ptr.*;
            };
            // A turn with no role header (Mistral 5) begins directly with its reply body (`[THINK]`, `[TOOL_CALLS]`):
            // those are model-written reply markers, never turn-framing headers to mask.
            const is_reply_opener = std.mem.eql(u8, opener_str, "<think>") or
                std.mem.eql(u8, opener_str, "[THINK]") or
                std.mem.eql(u8, opener_str, "<tool_call>") or
                std.mem.eql(u8, opener_str, "[TOOL_CALLS]");
            if (opener) |id| if (!is_reply_opener) {
                try seen.put(allocator, id, {});
                body = t[opener_str.len..];
            };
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
        std.mem.sortUnstable(u32, out.items, {}, std.sort.asc(u32));
        return out.toOwnedSlice(allocator);
    }

    fn logFraming(self: *const Tokenizer, framing: []const u32) !void {
        if (framing.len == 0) return;
        var line = std.ArrayList(u8).empty;
        defer line.deinit(self.allocator);
        for (framing, 0..) |id, i| {
            if (i > 0) try line.appendSlice(self.allocator, " ");
            const tok_bytes = self.id_to_token.get(id) orelse (if (self.tekken) |*tk| tk.idToBytes(id) else null) orelse "?";
            try line.appendSlice(self.allocator, tok_bytes);
        }
        log.info("[load] chat template: tokens printed only outside an assistant turn (never sampled, text in a reply): {s}\n", .{line.items});
    }

    fn sortUnique(ids: *std.ArrayList(u32)) void {
        std.mem.sortUnstable(u32, ids.items, {}, std.sort.asc(u32));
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
        if (self.tekken) |*tk| {
            if (self.prompt_tok_cache) |cache| {
                if (text.bytes.len >= cache.min_prompt_bytes) {
                    if (self.specials_index) |*scan| {
                        if (scan.all_len == self.special_tokens.count() and scan.all_len == tk.specials.count()) {
                            return self.encodeSpansIncrementalTekken(allocator, tk, scan, cache, text);
                        }
                    }
                }
            }
            return tk.encodeSpans(allocator, text);
        }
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
        /// Tekken recognises specials only in template-origin runs (never assistant/input).
        template_only: bool = false,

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
                if (pos + 1 < bytes.len) {
                    for (self.scan.startingAt2(bytes[pos], bytes[pos + 1])) |c| {
                        const end = pos + c.bytes.len;
                        // Candidates in each 2-byte bucket are sorted longest-first.
                        if (end <= lcp) break;
                        const origin = originOf(self.text, &run, pos, end);
                        const recognized = if (self.template_only)
                            origin != null and origin.? == .template
                        else
                            self.tok.recognised(origin, c.id);
                        if (end <= bytes.len and std.mem.startsWith(u8, bytes[pos..], c.bytes) and recognized) {
                            return false;
                        }
                    }
                }
                if (self.scan.singleFor(bytes[pos])) |c| {
                    const end = pos + 1;
                    if (end > lcp) {
                        const origin = originOf(self.text, &run, pos, end);
                        const recognized = if (self.template_only)
                            origin != null and origin.? == .template
                        else
                            self.tok.recognised(origin, c.id);
                        if (recognized) return false;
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
        if (self.tekken) |*tk| {
            const tk_counts = [_]usize{ tk.tokens.len, tk.control.len, tk.ranks.count(), tk.specials.count() };
            h.update(std.mem.sliceAsBytes(&tk_counts));
        }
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

    fn encodeSpansIncrementalTekken(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        tk: *const tekken_mod.TekkenTokenizer,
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
            .template_only = true,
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
                var raw_bounds = std.ArrayList([3]u32).empty;
                defer raw_bounds.deinit(allocator);
                const reused_tokens = result.items.len;
                try tk.encodeSpansInto(allocator, text, hit.split_byte, &result, if (can_store) &raw_bounds else null);
                if (can_store) {
                    try boundaries.ensureUnusedCapacity(allocator, raw_bounds.items.len);
                    for (raw_bounds.items) |b| boundaries.appendAssumeCapacity(.{ .byte_start = b[0], .byte_end = b[1], .tok_end = b[2] });
                }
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
                var raw_bounds = std.ArrayList([3]u32).empty;
                defer raw_bounds.deinit(allocator);
                try tk.encodeSpansInto(allocator, text, 0, &result, if (can_store) &raw_bounds else null);
                if (can_store) {
                    var boundaries = std.ArrayList(prompt_tok_cache_mod.Boundary).empty;
                    defer boundaries.deinit(allocator);
                    try boundaries.ensureTotalCapacity(allocator, raw_bounds.items.len);
                    for (raw_bounds.items) |b| boundaries.appendAssumeCapacity(.{ .byte_start = b[0], .byte_end = b[1], .tok_end = b[2] });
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
        // Uniform `.input` text never recognises any special token: skip scanning entirely.
        if (text.runs.len == 0 and text.origin == .input) {
            if (seg_start < bytes.len) try self.appendSpanSegment(allocator, &scratch, result, text, &seg_run, seg_start, bytes.len);
            return;
        }
        while (pos < bytes.len) {
            if (text.runs.len > 0) {
                while (run < text.runs.len and text.runs[run].end <= pos) run += 1;
                // No special token is ever recognised inside or starting in an `.input` run.
                if (run < text.runs.len and text.runs[run].origin == .input) {
                    pos = @min(bytes.len, text.runs[run].end);
                    continue;
                }
            }
            const scan_limit = if (text.runs.len > 0 and run < text.runs.len) @min(bytes.len, text.runs[run].end) else bytes.len;
            const next_pos = scan.findNextStart(bytes[0..scan_limit], pos) orelse {
                pos = scan_limit;
                continue;
            };
            pos = next_pos;
            // The longest special at `pos` that is recognised there: a longer one that is not (it straddles an
            // origin) hides neither a shorter one at the same start nor one that starts inside it.
            var found: ?SpecialScan.Cand = null;
            if (pos + 1 < bytes.len) {
                for (scan.startingAt2(bytes[pos], bytes[pos + 1])) |c| {
                    const end = pos + c.bytes.len;
                    if (end <= bytes.len and std.mem.startsWith(u8, bytes[pos..], c.bytes) and self.recognised(originOf(text, &run, pos, end), c.id)) {
                        found = c;
                        break;
                    }
                }
            }
            if (found == null) {
                if (scan.singleFor(bytes[pos])) |c| {
                    if (self.recognised(originOf(text, &run, pos, pos + 1), c.id)) found = c;
                }
            }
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
    /// Uses the load-time L1D bitset when `indexSpecials` built it and `id_to_token` is unchanged;
    /// falls back to the map scan for unindexed/mutated test tokenizers.
    pub inline fn tokenHasNewline(self: *const Tokenizer, id: u32) bool {
        if (self.tekken) |*tk| return tk.tokenHasNewline(id);
        if (self.newline_vocab > 0 and self.newline_token_count == self.id_to_token.count()) {
            if (id >= self.newline_vocab) return false;
            return ((self.newline_bits[id >> 6] >> @intCast(id & 63)) & 1) != 0;
        }
        const token = self.id_to_token.get(id) orelse return false;
        return std.mem.indexOf(u8, token, "\u{010A}") != null;
    }

    /// Look up a special token ID by its string representation.
    pub fn specialTokenId(self: *const Tokenizer, name: []const u8) ?u32 {
        if (self.tekken) |*tk| return tk.specialTokenId(name);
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
        if (self.tekken) |*tk| return tk.definedVocabSize();
        const n = self.id_to_token.count();
        if (n == 0) return 0;
        if (self.defined_vocab_count == n) return self.defined_vocab_size;
        var highest: u32 = 0;
        var it = self.id_to_token.keyIterator();
        while (it.next()) |id| {
            if (id.* > highest) highest = id.*;
        }
        return @as(usize, highest) + 1;
    }

    pub fn encodeByteLevel(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        if (self.tekken) |*tk| return tk.encodeByteLevel(allocator, text);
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

        if (self.activeIdBpe()) |id_bpe| {
            return self.encodeWordsIdBpe(allocator, scratch, id_bpe, all_ids);
        }

        // Cache only within this segment. Word indices refer to the current
        // pre-tokenization and output offsets survive ArrayList relocation.
        const words = scratch.words.items;
        const cache = if (words.len >= 128) blk: {
            if (scratch.memo.len == 0) scratch.memo = try allocator.alloc(WordMemo, 2048);
            @memset(scratch.memo, .{});
            break :blk scratch.memo;
        } else scratch.memo[0..0];
        for (words, 0..) |word, i| {
            const slot = if (cache.len != 0)
                &cache[std.hash.Wyhash.hash(0, word) & (cache.len - 1)]
            else
                null;
            if (slot) |entry| {
                if (entry.word_plus_one != 0 and std.mem.eql(u8, words[entry.word_plus_one - 1], word)) {
                    try all_ids.ensureUnusedCapacity(allocator, entry.count);
                    all_ids.appendSliceAssumeCapacity(all_ids.items[entry.start..][0..entry.count]);
                    continue;
                }
            }
            const start = all_ids.items.len;
            const input = if (isPrintableWord(word)) word else blk: {
                scratch.unicode_str.clearRetainingCapacity();
                try scratch.unicode_str.ensureTotalCapacity(allocator, word.len * 2);
                scratch.unicode_str.items.len = expandByteLevelWord(scratch.unicode_str.allocatedSlice(), word);
                break :blk scratch.unicode_str.items;
            };
            try self.bpeMergeInto(allocator, scratch, input, all_ids);
            if (slot) |entry| entry.* = .{ .word_plus_one = i + 1, .start = start, .count = all_ids.items.len - start };
        }
    }

    const WordMemo = struct {
        word_plus_one: usize = 0,
        start: usize = 0,
        count: usize = 0,
    };

    fn isPrintableWord(word: []const u8) bool {
        var i: usize = 0;
        while (i + 16 <= word.len) : (i += 16) {
            if (!isPrintableBlock(word[i..][0..16].*)) return false;
        }
        for (word[i..]) |b| if (b < 0x21 or b > 0x7e) return false;
        return true;
    }

    /// Writes the GPT-2 byte-level expansion of `word` into `dst` (which must hold `word.len * 2`
    /// bytes: every entry of `byte_to_utf8` is 1 or 2 bytes) and returns the bytes written.
    pub fn expandByteLevelWord(dst: []u8, word: []const u8) usize {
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
        if (self.tekken) |*tk| return tk.isAddedId(id);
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
                if (tok.tekken) |*tk| {
                    for (ids) |id| if (tk.idToBytes(id) == null) return error.TokenWithoutText;
                    for (ids) |id| try tk.decodeAppend(a, id, out);
                    return;
                }
                // `decodeAppend` skips an id it has no text for: two runs of such ids would read as the same bytes.
                for (ids) |id| if (!tok.id_to_token.contains(id)) return error.TokenWithoutText;
                for (ids) |id| try tok.decodeAppend(a, id, out);
            }
        };
        return .{ .ctx = self, .is_special = S.special, .decode = S.decodeInto };
    }

    inline fn useStdByteMap(self: *const Tokenizer) bool {
        return self.uses_std_byte_map and self.unicode_to_byte.count() == 256;
    }

    /// Appends the decoded bytes of a single token string using the comptime GPT-2 inverse LUT
    /// (`unicode_to_byte_lut`), with `@Vector(16, u8)` `@ctz(~printableMask)` run copies and
    /// inline 1-byte ASCII / 2-byte `0xC2..0xC5` decoding (zero HashMap lookups).
    fn decodeTokenStdInto(out: *std.ArrayList(u8), allocator: std.mem.Allocator, token: []const u8) !void {
        if (token.len == 0) return;
        try out.ensureUnusedCapacity(allocator, token.len);
        const dst_all = out.allocatedSlice();
        var w: usize = out.items.len;
        var i: usize = 0;

        while (i + 16 <= token.len) {
            const v: Vec16 = token[i..][0..16].*;
            const pm = printableMask(v);
            if (pm == 0xFFFF) {
                dst_all[w..][0..16].* = token[i..][0..16].*;
                w += 16;
                i += 16;
                continue;
            }
            const run_len: usize = @ctz(~pm);
            if (run_len > 0) {
                @memcpy(dst_all[w..][0..run_len], token[i..][0..run_len]);
                w += run_len;
                i += run_len;
            }
            const b0 = token[i];
            if (b0 >= 0xC2 and b0 <= 0xC5 and i + 1 < token.len) {
                const b1 = token[i + 1];
                if ((b1 & 0xC0) == 0x80) {
                    const cp: u32 = (@as(u32, b0 & 0x1F) << 6) | @as(u32, b1 & 0x3F);
                    if (cp < unicode_to_byte_lut.len) {
                        const mapped = unicode_to_byte_lut[cp];
                        if (mapped != 0xFFFF) {
                            dst_all[w] = @intCast(mapped);
                            w += 1;
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            if (b0 < 0x80) {
                dst_all[w] = b0;
                w += 1;
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(b0) catch 1;
            const end = @min(i + cp_len, token.len);
            if (utf8_seq.decode(token[i..end])) |_| {
                @memcpy(dst_all[w..][0 .. end - i], token[i..end]);
                w += end - i;
                i = end;
            } else {
                dst_all[w] = b0;
                w += 1;
                i += 1;
            }
        }

        while (i < token.len) {
            const b0 = token[i];
            if (b0 >= '!' and b0 <= '~') {
                dst_all[w] = b0;
                w += 1;
                i += 1;
                continue;
            }
            if (b0 >= 0xC2 and b0 <= 0xC5 and i + 1 < token.len) {
                const b1 = token[i + 1];
                if ((b1 & 0xC0) == 0x80) {
                    const cp: u32 = (@as(u32, b0 & 0x1F) << 6) | @as(u32, b1 & 0x3F);
                    if (cp < unicode_to_byte_lut.len) {
                        const mapped = unicode_to_byte_lut[cp];
                        if (mapped != 0xFFFF) {
                            dst_all[w] = @intCast(mapped);
                            w += 1;
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            if (b0 < 0x80) {
                dst_all[w] = b0;
                w += 1;
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(b0) catch 1;
            const end = @min(i + cp_len, token.len);
            if (utf8_seq.decode(token[i..end])) |_| {
                @memcpy(dst_all[w..][0 .. end - i], token[i..end]);
                w += end - i;
                i = end;
            } else {
                dst_all[w] = b0;
                w += 1;
                i += 1;
            }
        }
        out.items.len = w;
    }

    fn decodeTokenCustomInto(self: *const Tokenizer, out: *std.ArrayList(u8), allocator: std.mem.Allocator, token: []const u8) !void {
        var i: usize = 0;
        while (i < token.len) {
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

    /// Appends the decoded bytes of a single token `id` directly into `out` without intermediate allocations.
    pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
        if (self.tekken) |*tk| {
            const bytes = tk.idToBytes(id) orelse return;
            try out.appendSlice(allocator, bytes);
            return;
        }
        const token = self.id_to_token.get(id) orelse return;
        if (self.useStdByteMap()) {
            return decodeTokenStdInto(out, allocator, token);
        }
        return self.decodeTokenCustomInto(out, allocator, token);
    }

    /// Decode a single token ID for OpenAI `logprobs.top_logprobs` keys, matching Python `api-kld.py`:
    /// 1. `added_tokens` return their raw `content` verbatim (no byte-level reverse map).
    /// 2. Regular vocab entries map codepoints through `unicode_to_byte`, then decode UTF-8 with U+FFFD replacement
    ///    for maximal ill-formed subsequences; if any codepoint is absent from `unicode_to_byte`, returns raw token text.
    pub fn decodeTokenForLogprobs(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32) ![]u8 {
        if (self.tekken) |*tk| {
            const raw = tk.idToBytes(id) orelse return std.fmt.allocPrint(allocator, "<unk:{d}>", .{id});
            if (tk.isAddedId(id)) return allocator.dupe(u8, raw);
            return utf8ReplaceAlloc(allocator, raw);
        }
        if (findAddedToken(self.added_tokens, id)) |raw| {
            return allocator.dupe(u8, raw);
        }
        const tok_str = self.id_to_token.get(id) orelse return std.fmt.allocPrint(allocator, "<unk:{d}>", .{id});

        var stack_buf: [128]u8 = undefined;
        var heap_buf: std.ArrayList(u8) = .empty;
        defer heap_buf.deinit(allocator);

        const use_stack = tok_str.len <= stack_buf.len;
        const dst: []u8 = if (use_stack) &stack_buf else blk: {
            try heap_buf.resize(allocator, tok_str.len);
            break :blk heap_buf.items;
        };

        var w: usize = 0;
        var or_bits: u8 = 0;
        var i: usize = 0;
        var all_mapped = true;

        if (self.useStdByteMap()) {
            while (i < tok_str.len) {
                const b0 = tok_str[i];
                if (b0 >= '!' and b0 <= '~') {
                    dst[w] = b0;
                    w += 1;
                    or_bits |= b0;
                    i += 1;
                    continue;
                }
                if (b0 >= 0xC2 and b0 <= 0xC5 and i + 1 < tok_str.len) {
                    const b1 = tok_str[i + 1];
                    if ((b1 & 0xC0) == 0x80) {
                        const cp: u32 = (@as(u32, b0 & 0x1F) << 6) | @as(u32, b1 & 0x3F);
                        if (cp < unicode_to_byte_lut.len) {
                            const mapped = unicode_to_byte_lut[cp];
                            if (mapped != 0xFFFF) {
                                const byte: u8 = @intCast(mapped);
                                dst[w] = byte;
                                w += 1;
                                or_bits |= byte;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                all_mapped = false;
                break;
            }
        } else {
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
                    dst[w] = byte;
                    w += 1;
                    or_bits |= byte;
                } else {
                    all_mapped = false;
                    break;
                }
                i += cp_len;
            }
        }

        if (!all_mapped) return allocator.dupe(u8, tok_str);
        const raw = dst[0..w];
        if (or_bits < 0x80 or std.unicode.utf8ValidateSlice(raw)) {
            return allocator.dupe(u8, raw);
        }
        return utf8ReplaceAlloc(allocator, raw);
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

    /// Decode token IDs to text in a single pass directly into `output` (no intermediate `token_str`).
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        if (self.tekken) |*tk| return tk.decode(allocator, ids);
        var output = std.ArrayList(u8).empty;
        errdefer output.deinit(allocator);
        if (ids.len == 0) return output.toOwnedSlice(allocator);

        if (self.useStdByteMap()) {
            try output.ensureTotalCapacity(allocator, ids.len *| 4);
            for (ids) |id| {
                if (self.id_to_token.get(id)) |token| {
                    try decodeTokenStdInto(&output, allocator, token);
                }
            }
            return output.toOwnedSlice(allocator);
        }

        // Custom `unicode_to_byte` override path (preserves exact multi-token straddle semantics).
        var token_str = std.ArrayList(u8).empty;
        defer token_str.deinit(allocator);
        for (ids) |id| {
            if (self.id_to_token.get(id)) |token| {
                try token_str.appendSlice(allocator, token);
            }
        }
        try self.decodeTokenCustomInto(&output, allocator, token_str.items);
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
        memo: []WordMemo = &.{},
        memo_dirty: bool = false,
        words: std.ArrayList([]const u8) = .empty,
        unicode_str: std.ArrayList(u8) = .empty,
        nodes: std.ArrayList(BpeNode) = .empty,
        heap: BpeHeap = .initContext({}),
        id_heap: IdBpeHeap = .initContext({}),

        fn deinit(self: *BpeScratch, allocator: std.mem.Allocator) void {
            self.words.deinit(allocator);
            self.unicode_str.deinit(allocator);
            allocator.free(self.memo);
            self.nodes.deinit(allocator);
            self.heap.deinit(allocator);
            self.id_heap.deinit(allocator);
        }
    };

    const no_sym_id: u32 = std.math.maxInt(u32);
    const empty_pair_key: u64 = std.math.maxInt(u64);
    const hot_grid_dim: usize = 512;

    const MergeVal = extern struct {
        rank: u32 = 0,
        merged_id: u32 = no_sym_id,
    };

    const PairSlot = extern struct {
        key: u64 = empty_pair_key,
        rank: u32 = 0,
        merged_id: u32 = no_sym_id,
    };

    const IdCand = struct {
        rank: u32,
        merged_id: u32,
        left: u32,
        right: u32,
        lver: u32,
        rver: u32,

        fn order(_: void, a: IdCand, b: IdCand) std.math.Order {
            if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
            return std.math.order(a.left, b.left);
        }
    };

    const IdBpeHeap = std.PriorityQueue(IdCand, void, IdCand.order);

    /// Lock-free C11 fence-free seqlock slot caching `2..8` raw-byte pre-tokens -> `1..4` `u32` output token IDs (32-byte aligned, 2 per cache line).
    const PieceMemoSlot = struct {
        key: std.atomic.Value(u64) align(32) = .init(0),
        ids01: std.atomic.Value(u64) = .init(0),
        ids23: std.atomic.Value(u64) = .init(0),
        seq: std.atomic.Value(u32) = .init(0),
        meta: std.atomic.Value(u32) = .init(0),

        comptime {
            std.debug.assert(@sizeOf(@This()) == 32 and @alignOf(@This()) == 32);
        }
    };

    inline fn packWord8(word: []const u8) u64 {
        return switch (word.len) {
            1 => word[0],
            2 => std.mem.readInt(u16, word[0..2], .little),
            3 => @as(u64, std.mem.readInt(u16, word[0..2], .little)) | (@as(u64, word[2]) << 16),
            4 => std.mem.readInt(u32, word[0..4], .little),
            5 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, word[4]) << 32),
            6 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, std.mem.readInt(u16, word[4..6], .little)) << 32),
            7 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, std.mem.readInt(u16, word[4..6], .little)) << 32) | (@as(u64, word[6]) << 48),
            8 => std.mem.readInt(u64, word[0..8], .little),
            else => unreachable,
        };
    }

    inline fn pieceMemoIndex(key: u64, word_len: usize, mask: usize) usize {
        const h = (key ^ (@as(u64, word_len) *% 0x9E3779B97F4A7C15)) *% 0xBF58476D1CE4E5B9;
        return @as(usize, @intCast(h ^ (h >> 31))) & mask;
    }

    inline fn fastLongWordHash(word: []const u8) u64 {
        const head = std.mem.readInt(u64, word[0..8], .little);
        const tail = std.mem.readInt(u64, word[word.len - 8 ..][0..8], .little);
        const mid = std.mem.readInt(u64, word[(word.len >> 1) - 4 ..][0..8], .little);
        const h = (head ^ (tail *% 0x9E3779B97F4A7C15) ^ (mid *% 0xBF58476D1CE4E5B9)) +% (@as(u64, word.len) *% 0x94D049BB133111EB);
        return h ^ (h >> 30);
    }

    const RawVocab7Slot = extern struct {
        key: u64 = 0,
        id: u32 = 0,
        _pad: u32 = 0,
    };

    const IdBpeIndex = struct {
        byte_sym: [256]u32,
        synthetic_base: u32,
        vocab_count: usize,
        merge_count: usize,
        ignore_merges: bool,
        pair_mask: usize,
        pairs: []PairSlot,
        hot_grid: []MergeVal,
        raw_vocab7_mask: usize,
        raw_vocab7: []RawVocab7Slot,
        ignore_long_max_len: usize,
        ignore_bloom: []u64,
        phantoms: [][]const u8,
        phantom_pool: []u8,

        fn deinit(self: *IdBpeIndex, allocator: std.mem.Allocator) void {
            if (self.pairs.len > 0) allocator.free(self.pairs);
            self.pairs = &.{};
            if (self.hot_grid.len > 0) allocator.free(self.hot_grid);
            self.hot_grid = &.{};
            if (self.raw_vocab7.len > 0) allocator.free(self.raw_vocab7);
            self.raw_vocab7 = &.{};
            if (self.ignore_bloom.len > 0) allocator.free(self.ignore_bloom);
            self.ignore_bloom = &.{};
            if (self.phantoms.len > 0) allocator.free(self.phantoms);
            self.phantoms = &.{};
            if (self.phantom_pool.len > 0) allocator.free(self.phantom_pool);
            self.phantom_pool = &.{};
        }

        fn internSym(
            tok: *const Tokenizer,
            ta: std.mem.Allocator,
            phantom_map: *std.StringHashMapUnmanaged(u32),
            phantom_list: *std.ArrayList([]const u8),
            synthetic_base: u32,
            bytes: []const u8,
        ) !u32 {
            if (tok.vocab.get(bytes)) |id| return id;
            if (phantom_map.get(bytes)) |pid| return pid;
            const pid_u64 = @as(u64, synthetic_base) + phantom_list.items.len;
            if (pid_u64 >= no_sym_id) return error.SymbolOverflow;
            const pid: u32 = @intCast(pid_u64);
            const duped = try ta.dupe(u8, bytes);
            try phantom_list.append(ta, duped);
            try phantom_map.put(ta, duped, pid);
            return pid;
        }

        /// Exact inverse of `expandByteLevelWord`: decodes `tok_str` to raw bytes into `dst` (capacity `>= tok_str.len`)
        /// iff every codepoint belongs to the standard 256-entry GPT-2 byte bijection (`unicode_to_byte_lut`).
        fn decodeStdByteLevelExact(dst: []u8, tok_str: []const u8) ?[]const u8 {
            var w: usize = 0;
            var i: usize = 0;
            while (i < tok_str.len) {
                const b0 = tok_str[i];
                if (b0 >= '!' and b0 <= '~') {
                    dst[w] = b0;
                    w += 1;
                    i += 1;
                    continue;
                }
                if (b0 >= 0xC2 and b0 <= 0xC5 and i + 1 < tok_str.len) {
                    const b1 = tok_str[i + 1];
                    if ((b1 & 0xC0) == 0x80) {
                        const cp: u32 = (@as(u32, b0 & 0x1F) << 6) | @as(u32, b1 & 0x3F);
                        if (cp < unicode_to_byte_lut.len) {
                            const mapped = unicode_to_byte_lut[cp];
                            if (mapped != 0xFFFF) {
                                dst[w] = @intCast(mapped);
                                w += 1;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                return null;
            }
            return dst[0..w];
        }

        inline fn pairSlotIndex(key: u64, mask: usize) usize {
            const h = (key ^ (key >> 31)) *% 0x9E3779B97F4A7C15;
            return @as(usize, @intCast(h ^ (h >> 32))) & mask;
        }

        fn init(tok: *const Tokenizer, allocator: std.mem.Allocator) !?IdBpeIndex {
            if (!tok.useStdByteMap()) return null;
            var highest: u32 = 0;
            var has_vocab = false;
            var raw7_count: usize = 0;
            var ignore_long_count: usize = 0;
            var ignore_long_max_len: usize = 0;
            var stack_raw: [256]u8 = undefined;
            var heap_raw: std.ArrayList(u8) = .empty;
            defer heap_raw.deinit(allocator);

            var vit = tok.vocab.iterator();
            while (vit.next()) |entry| {
                has_vocab = true;
                if (entry.value_ptr.* > highest) highest = entry.value_ptr.*;
                if (tok.ignore_merges) {
                    const k = entry.key_ptr.*;
                    if (k.len >= 2) {
                        const dst = if (k.len <= stack_raw.len) stack_raw[0..k.len] else blk: {
                            if (k.len > heap_raw.items.len) try heap_raw.resize(allocator, k.len);
                            break :blk heap_raw.items[0..k.len];
                        };
                        if (decodeStdByteLevelExact(dst, k)) |raw| {
                            if (raw.len >= 2 and raw.len <= 7) {
                                raw7_count += 1;
                            } else if (raw.len >= 8) {
                                ignore_long_count += 1;
                                if (raw.len > ignore_long_max_len) ignore_long_max_len = raw.len;
                            }
                        }
                    }
                }
            }
            const base_u64: u64 = if (has_vocab) @as(u64, highest) + 1 else 0;
            if (base_u64 >= no_sym_id - 1_048_576) return null;
            const synthetic_base: u32 = @intCast(base_u64);

            var tmp_arena = std.heap.ArenaAllocator.init(allocator);
            defer tmp_arena.deinit();
            const ta = tmp_arena.allocator();

            // `IdBpeIndex` identifies each symbol by its `u32` vocab ID; if two distinct `model.vocab` strings
            // share the same ID, fall back cleanly to string BPE so merges never conflate distinct spellings.
            if (has_vocab) {
                if (base_u64 <= 4_194_304) {
                    const seen_words = try ta.alloc(u64, @intCast((base_u64 + 63) >> 6));
                    @memset(seen_words, 0);
                    var vit_dup = tok.vocab.valueIterator();
                    while (vit_dup.next()) |id_ptr| {
                        const id = id_ptr.*;
                        const mask = @as(u64, 1) << @intCast(id & 63);
                        if ((seen_words[id >> 6] & mask) != 0) return null;
                        seen_words[id >> 6] |= mask;
                    }
                } else {
                    var seen_sparse: std.AutoHashMapUnmanaged(u32, void) = .empty;
                    try seen_sparse.ensureTotalCapacity(ta, @intCast(tok.vocab.count()));
                    var vit_dup = tok.vocab.valueIterator();
                    while (vit_dup.next()) |id_ptr| {
                        const gop = seen_sparse.getOrPutAssumeCapacity(id_ptr.*);
                        if (gop.found_existing) return null;
                    }
                }
            }

            const merge_count = tok.merge_ranks.count();
            var phantom_map: std.StringHashMapUnmanaged(u32) = .empty;
            var phantom_list: std.ArrayList([]const u8) = .empty;

            var byte_sym: [256]u32 = undefined;
            for (0..256) |b| {
                byte_sym[b] = internSym(tok, ta, &phantom_map, &phantom_list, synthetic_base, byte_to_utf8[b].slice()) catch |err| switch (err) {
                    error.SymbolOverflow => return null,
                    else => |e| return e,
                };
            }

            var pairs: []PairSlot = &.{};
            var hot_grid: []MergeVal = &.{};
            var raw_vocab7: []RawVocab7Slot = &.{};
            var ignore_bloom: []u64 = &.{};
            var phantoms: [][]const u8 = &.{};
            var phantom_pool: []u8 = &.{};
            var ok = false;
            defer if (!ok) {
                if (pairs.len > 0) allocator.free(pairs);
                if (hot_grid.len > 0) allocator.free(hot_grid);
                if (raw_vocab7.len > 0) allocator.free(raw_vocab7);
                if (ignore_bloom.len > 0) allocator.free(ignore_bloom);
                if (phantoms.len > 0) allocator.free(phantoms);
                if (phantom_pool.len > 0) allocator.free(phantom_pool);
            };
            var pair_mask: usize = 0;

            if (merge_count > 0) {
                const cap = try std.math.ceilPowerOfTwo(usize, @max(16, merge_count * 2));
                pair_mask = cap - 1;
                pairs = try allocator.alloc(PairSlot, cap);
                @memset(pairs, .{});

                if (merge_count >= 4096) {
                    hot_grid = try allocator.alloc(MergeVal, hot_grid_dim * hot_grid_dim);
                    @memset(hot_grid, .{});
                }

                var stack_concat: [256]u8 = undefined;
                var concat_buf: std.ArrayList(u8) = .empty;
                var mit = tok.merge_ranks.iterator();
                while (mit.next()) |entry| {
                    const pair = entry.key_ptr.*;
                    const rank = entry.value_ptr.*;
                    const l_id = internSym(tok, ta, &phantom_map, &phantom_list, synthetic_base, pair.left) catch |err| switch (err) {
                        error.SymbolOverflow => return null,
                        else => |e| return e,
                    };
                    const r_id = internSym(tok, ta, &phantom_map, &phantom_list, synthetic_base, pair.right) catch |err| switch (err) {
                        error.SymbolOverflow => return null,
                        else => |e| return e,
                    };
                    const joined_len = pair.left.len + pair.right.len;
                    const joined: []const u8 = if (joined_len <= stack_concat.len) blk: {
                        @memcpy(stack_concat[0..pair.left.len], pair.left);
                        @memcpy(stack_concat[pair.left.len..joined_len], pair.right);
                        break :blk stack_concat[0..joined_len];
                    } else blk: {
                        concat_buf.clearRetainingCapacity();
                        try concat_buf.appendSlice(ta, pair.left);
                        try concat_buf.appendSlice(ta, pair.right);
                        break :blk concat_buf.items;
                    };
                    const m_id = internSym(tok, ta, &phantom_map, &phantom_list, synthetic_base, joined) catch |err| switch (err) {
                        error.SymbolOverflow => return null,
                        else => |e| return e,
                    };

                    const key: u64 = (@as(u64, l_id) << 32) | r_id;
                    var s_idx = pairSlotIndex(key, pair_mask);
                    while (pairs[s_idx].key != empty_pair_key and pairs[s_idx].key != key) {
                        s_idx = (s_idx + 1) & pair_mask;
                    }
                    pairs[s_idx] = .{ .key = key, .rank = rank, .merged_id = m_id };
                    if (hot_grid.len != 0 and (l_id | r_id) < hot_grid_dim) {
                        hot_grid[(@as(usize, l_id) << 9) | r_id] = .{ .rank = rank, .merged_id = m_id };
                    }
                }
            }

            var raw_vocab7_mask: usize = 0;

            if (tok.ignore_merges and (raw7_count > 0 or ignore_long_count > 0)) {
                if (raw7_count > 0) {
                    const rcap = try std.math.ceilPowerOfTwo(usize, @max(16, raw7_count * 2));
                    raw_vocab7_mask = rcap - 1;
                    raw_vocab7 = try allocator.alloc(RawVocab7Slot, rcap);
                    @memset(raw_vocab7, .{});
                }
                if (ignore_long_count > 0) {
                    const bloom_words: usize = if (ignore_long_count >= 1024) 8192 else 64;
                    ignore_bloom = try allocator.alloc(u64, bloom_words);
                    @memset(ignore_bloom, 0);
                }
                const bloom_bit_mask: usize = if (ignore_bloom.len > 0) (ignore_bloom.len << 6) - 1 else 0;
                var vit_ig = tok.vocab.iterator();
                while (vit_ig.next()) |entry| {
                    const k = entry.key_ptr.*;
                    if (k.len < 2) continue;
                    const dst = if (k.len <= stack_raw.len) stack_raw[0..k.len] else heap_raw.items[0..k.len];
                    const raw = decodeStdByteLevelExact(dst, k) orelse continue;
                    if (raw.len >= 2 and raw.len <= 7) {
                        const rkey: u64 = (@as(u64, raw.len) << 56) | packWord8(raw);
                        var r_idx = pairSlotIndex(rkey, raw_vocab7_mask);
                        while (raw_vocab7[r_idx].key != 0 and raw_vocab7[r_idx].key != rkey) {
                            r_idx = (r_idx + 1) & raw_vocab7_mask;
                        }
                        raw_vocab7[r_idx] = .{ .key = rkey, .id = entry.value_ptr.* };
                    } else if (raw.len >= 8) {
                        const h = fastLongWordHash(raw);
                        const b1 = @as(usize, @intCast(h)) & bloom_bit_mask;
                        const b2 = @as(usize, @intCast(h >> 21)) & bloom_bit_mask;
                        const b3 = @as(usize, @intCast(h >> 42)) & bloom_bit_mask;
                        ignore_bloom[b1 >> 6] |= @as(u64, 1) << @intCast(b1 & 63);
                        ignore_bloom[b2 >> 6] |= @as(u64, 1) << @intCast(b2 & 63);
                        ignore_bloom[b3 >> 6] |= @as(u64, 1) << @intCast(b3 & 63);
                    }
                }
            }

            if (phantom_list.items.len > 0) {
                var total_bytes: usize = 0;
                for (phantom_list.items) |p| total_bytes += p.len;
                phantom_pool = if (total_bytes > 0) try allocator.alloc(u8, total_bytes) else &.{};
                phantoms = try allocator.alloc([]const u8, phantom_list.items.len);
                var cur: usize = 0;
                for (phantom_list.items, 0..) |p, pi| {
                    @memcpy(phantom_pool[cur..][0..p.len], p);
                    phantoms[pi] = phantom_pool[cur..][0..p.len];
                    cur += p.len;
                }
            }

            ok = true;
            return .{
                .byte_sym = byte_sym,
                .synthetic_base = synthetic_base,
                .vocab_count = tok.vocab.count(),
                .merge_count = merge_count,
                .ignore_merges = tok.ignore_merges,
                .pair_mask = pair_mask,
                .pairs = pairs,
                .hot_grid = hot_grid,
                .raw_vocab7_mask = raw_vocab7_mask,
                .raw_vocab7 = raw_vocab7,
                .ignore_long_max_len = ignore_long_max_len,
                .ignore_bloom = ignore_bloom,
                .phantoms = phantoms,
                .phantom_pool = phantom_pool,
            };
        }

        inline fn lookupIgnore7(self: *const IdBpeIndex, packed_word: u64, word_len: usize) ?u32 {
            if (self.raw_vocab7.len == 0) return null;
            const rkey: u64 = (@as(u64, word_len) << 56) | packed_word;
            var idx = pairSlotIndex(rkey, self.raw_vocab7_mask);
            while (true) : (idx = (idx + 1) & self.raw_vocab7_mask) {
                const slot = self.raw_vocab7[idx];
                if (slot.key == rkey) return slot.id;
                if (slot.key == 0) return null;
            }
        }

        inline fn mayMatchIgnoreLong(self: *const IdBpeIndex, word: []const u8) bool {
            if (word.len > self.ignore_long_max_len or self.ignore_bloom.len == 0) return false;
            const h = fastLongWordHash(word);
            const bit_mask = (self.ignore_bloom.len << 6) - 1;
            const b1 = @as(usize, @intCast(h)) & bit_mask;
            if (((self.ignore_bloom[b1 >> 6] >> @intCast(b1 & 63)) & 1) == 0) return false;
            const b2 = @as(usize, @intCast(h >> 21)) & bit_mask;
            if (((self.ignore_bloom[b2 >> 6] >> @intCast(b2 & 63)) & 1) == 0) return false;
            const b3 = @as(usize, @intCast(h >> 42)) & bit_mask;
            return ((self.ignore_bloom[b3 >> 6] >> @intCast(b3 & 63)) & 1) != 0;
        }

        inline fn lookupPair(self: *const IdBpeIndex, left: u32, right: u32) MergeVal {
            if (self.hot_grid.len != 0 and (left | right) < hot_grid_dim) {
                return self.hot_grid[(@as(usize, left) << 9) | right];
            }
            if (self.pairs.len == 0) return .{};
            const key: u64 = (@as(u64, left) << 32) | right;
            var idx = pairSlotIndex(key, self.pair_mask);
            while (true) : (idx = (idx + 1) & self.pair_mask) {
                const slot = self.pairs[idx];
                if (slot.key == key) return .{ .rank = slot.rank, .merged_id = slot.merged_id };
                if (slot.key == empty_pair_key) return .{};
            }
        }

        inline fn emitSym(self: *const IdBpeIndex, tok: *const Tokenizer, allocator: std.mem.Allocator, sym: u32, out: *std.ArrayList(u32)) !void {
            if (sym < self.synthetic_base) {
                try out.append(allocator, sym);
            } else {
                const p_idx = sym - self.synthetic_base;
                try tok.emitSymbol(allocator, self.phantoms[p_idx], out);
            }
        }

        inline fn mergeWord3(
            self: *const IdBpeIndex,
            tok: *const Tokenizer,
            allocator: std.mem.Allocator,
            word: []const u8,
            out: *std.ArrayList(u32),
        ) !void {
            const s0 = self.byte_sym[word[0]];
            const s1 = self.byte_sym[word[1]];
            const s2 = self.byte_sym[word[2]];
            const mv01 = self.lookupPair(s0, s1);
            const mv12 = self.lookupPair(s1, s2);
            if (mv01.merged_id == no_sym_id and mv12.merged_id == no_sym_id) {
                try self.emitSym(tok, allocator, s0, out);
                try self.emitSym(tok, allocator, s1, out);
                try self.emitSym(tok, allocator, s2, out);
                return;
            }
            if (mv01.merged_id != no_sym_id and (mv12.merged_id == no_sym_id or mv01.rank <= mv12.rank)) {
                const mv_all = self.lookupPair(mv01.merged_id, s2);
                if (mv_all.merged_id != no_sym_id) {
                    try self.emitSym(tok, allocator, mv_all.merged_id, out);
                } else {
                    try self.emitSym(tok, allocator, mv01.merged_id, out);
                    try self.emitSym(tok, allocator, s2, out);
                }
            } else {
                const mv_all = self.lookupPair(s0, mv12.merged_id);
                if (mv_all.merged_id != no_sym_id) {
                    try self.emitSym(tok, allocator, mv_all.merged_id, out);
                } else {
                    try self.emitSym(tok, allocator, s0, out);
                    try self.emitSym(tok, allocator, mv12.merged_id, out);
                }
            }
        }

        fn mergeShortWord(
            self: *const IdBpeIndex,
            tok: *const Tokenizer,
            allocator: std.mem.Allocator,
            word: []const u8,
            out: *std.ArrayList(u32),
        ) !void {
            if (word.len == 3) return self.mergeWord3(tok, allocator, word, out);
            std.debug.assert(word.len >= 4 and word.len <= 32);
            var syms: [32]u32 = undefined;
            for (word, 0..) |b, k| syms[k] = self.byte_sym[b];

            if (self.merge_count == 0) {
                try out.ensureUnusedCapacity(allocator, word.len);
                for (syms[0..word.len]) |s| try self.emitSym(tok, allocator, s, out);
                return;
            }

            var ranks: [32]u64 = undefined;
            var merged: [32]u32 = undefined;
            var best: u64 = no_rank;
            var winner: u5 = 0;
            for (1..word.len) |split| {
                const mv = self.lookupPair(syms[split - 1], syms[split]);
                if (mv.merged_id != no_sym_id) {
                    ranks[split] = mv.rank;
                    merged[split] = mv.merged_id;
                    if (mv.rank < best) {
                        best = mv.rank;
                        winner = @intCast(split);
                    }
                } else {
                    ranks[split] = no_rank;
                }
            }
            if (best == no_rank) {
                try out.ensureUnusedCapacity(allocator, word.len);
                for (syms[0..word.len]) |s| try self.emitSym(tok, allocator, s, out);
                return;
            }

            var live: u32 = (@as(u32, std.math.maxInt(u32)) >> @intCast(32 - word.len)) & ~@as(u32, 1);
            var dirty: u32 = 0;

            while (true) {
                const bit = @as(u32, 1) << winner;
                const before = live & (bit - 1);
                const left: u5 = @intCast(31 - @clz(before | 1));
                syms[left] = merged[winner];
                live ^= bit;
                if (live == 0) break;
                const after = live ^ before;
                dirty = after & (0 -% after);
                if (before != 0) dirty |= @as(u32, 1) << @intCast(31 - @clz(before));

                while (dirty != 0) : (dirty &= dirty - 1) {
                    const split: u5 = @intCast(@ctz(dirty));
                    const sbit = @as(u32, 1) << split;
                    const sleft: u5 = @intCast(31 - @clz((live & (sbit - 1)) | 1));
                    const mv = self.lookupPair(syms[sleft], syms[split]);
                    if (mv.merged_id != no_sym_id) {
                        ranks[split] = mv.rank;
                        merged[split] = mv.merged_id;
                    } else {
                        ranks[split] = no_rank;
                    }
                }
                best = no_rank;
                winner = 0;
                var pending = live;
                while (pending != 0) : (pending &= pending - 1) {
                    const split: u5 = @intCast(@ctz(pending));
                    if (ranks[split] < best) {
                        best = ranks[split];
                        winner = split;
                    }
                }
                if (best == no_rank) break;
            }

            try self.emitSym(tok, allocator, syms[0], out);
            while (live != 0) : (live &= live - 1) {
                const pos: u5 = @intCast(@ctz(live));
                try self.emitSym(tok, allocator, syms[pos], out);
            }
        }

        inline fn pushIdCand(self: *const IdBpeIndex, allocator: std.mem.Allocator, heap: *IdBpeHeap, nodes: []const BpeNode, l: u32, r: u32) !void {
            const mv = self.lookupPair(nodes[l].start, nodes[r].start);
            if (mv.merged_id != no_sym_id) {
                try heap.push(allocator, .{
                    .rank = mv.rank,
                    .merged_id = mv.merged_id,
                    .left = l,
                    .right = r,
                    .lver = nodes[l].ver,
                    .rver = nodes[r].ver,
                });
            }
        }

        fn mergeLongWord(
            self: *const IdBpeIndex,
            tok: *const Tokenizer,
            allocator: std.mem.Allocator,
            scratch: *BpeScratch,
            word: []const u8,
            out: *std.ArrayList(u32),
        ) !void {
            if (self.merge_count == 0) {
                try out.ensureUnusedCapacity(allocator, word.len);
                for (word) |b| try self.emitSym(tok, allocator, self.byte_sym[b], out);
                return;
            }
            scratch.nodes.clearRetainingCapacity();
            try scratch.nodes.ensureTotalCapacity(allocator, word.len);
            for (word, 0..) |b, idx| {
                const i: i32 = @intCast(idx);
                scratch.nodes.appendAssumeCapacity(.{
                    .start = self.byte_sym[b],
                    .end = 0,
                    .prev = i - 1,
                    .next = if (idx + 1 < word.len) i + 1 else -1,
                    .ver = 0,
                });
            }
            scratch.id_heap.clearRetainingCapacity();
            for (0..word.len - 1) |j| {
                try self.pushIdCand(allocator, &scratch.id_heap, scratch.nodes.items, @intCast(j), @intCast(j + 1));
            }
            while (scratch.id_heap.pop()) |c| {
                const ns = scratch.nodes.items;
                if (ns[c.left].ver != c.lver or ns[c.right].ver != c.rver) continue;
                ns[c.left].start = c.merged_id;
                ns[c.left].ver += 1;
                ns[c.right].ver += 1;
                ns[c.left].next = ns[c.right].next;
                if (ns[c.right].next >= 0) ns[@intCast(ns[c.right].next)].prev = @intCast(c.left);

                if (ns[c.left].prev >= 0) try self.pushIdCand(allocator, &scratch.id_heap, ns, @intCast(ns[c.left].prev), c.left);
                if (ns[c.left].next >= 0) try self.pushIdCand(allocator, &scratch.id_heap, ns, c.left, @intCast(ns[c.left].next));
            }
            var cur: i32 = 0;
            while (cur >= 0) : (cur = scratch.nodes.items[@intCast(cur)].next) {
                try self.emitSym(tok, allocator, scratch.nodes.items[@intCast(cur)].start, out);
            }
        }
    };

    fn checkIgnoreMergesWord(self: *const Tokenizer, allocator: std.mem.Allocator, scratch: *BpeScratch, word: []const u8) !?u32 {
        const expanded = if (isPrintableWord(word)) word else blk: {
            scratch.unicode_str.clearRetainingCapacity();
            try scratch.unicode_str.ensureTotalCapacity(allocator, word.len * 2);
            scratch.unicode_str.items.len = expandByteLevelWord(scratch.unicode_str.allocatedSlice(), word);
            break :blk scratch.unicode_str.items;
        };
        return self.vocab.get(expanded);
    }

    fn encodeWordsIdBpe(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        scratch: *BpeScratch,
        id_bpe: *const IdBpeIndex,
        all_ids: *std.ArrayList(u32),
    ) !void {
        const words = scratch.words.items;
        const memo = self.piece_memo;
        const memo_mask = if (memo.len != 0) memo.len - 1 else 0;
        scratch.memo_dirty = false;

        for (words, 0..) |word, i| {
            if (word.len == 0) continue;

            // 1-byte pre-token fast-path: single LUT read + append, zero hashing or memo probes.
            if (word.len == 1) {
                const sym = id_bpe.byte_sym[word[0]];
                if (sym < id_bpe.synthetic_base) {
                    try all_ids.append(allocator, sym);
                } else {
                    try id_bpe.emitSym(self, allocator, sym, all_ids);
                }
                continue;
            }

            // 2..8 byte pre-token fast-path: single-u64 register key + lock-free shared piece memo.
            if (word.len <= 8) {
                const key = packWord8(word);
                const slot = if (memo.len != 0) &memo[pieceMemoIndex(key, word.len, memo_mask)] else null;
                if (slot) |st| {
                    const s1 = st.seq.load(.acquire);
                    if (s1 != 0 and (s1 & 1) == 0) {
                        const k = st.key.load(.acquire);
                        const m = st.meta.load(.acquire);
                        if (k == key and (m & 0xFF) == word.len) {
                            const p01 = st.ids01.load(.acquire);
                            const p23 = st.ids23.load(.acquire);
                            if (st.seq.load(.monotonic) == s1) {
                                const cnt: usize = (m >> 8) & 0xFF;
                                if (cnt >= 1 and cnt <= 4) {
                                    try all_ids.ensureUnusedCapacity(allocator, cnt);
                                    const dst = all_ids.unusedCapacitySlice();
                                    dst[0] = @truncate(p01);
                                    if (cnt >= 2) dst[1] = @truncate(p01 >> 32);
                                    if (cnt >= 3) dst[2] = @truncate(p23);
                                    if (cnt >= 4) dst[3] = @truncate(p23 >> 32);
                                    all_ids.items.len += cnt;
                                    continue;
                                }
                            }
                        }
                    }
                }

                const start = all_ids.items.len;
                const matched_short: ?u32 = if (self.ignore_merges) (if (word.len <= 7)
                    id_bpe.lookupIgnore7(key, word.len)
                else if (id_bpe.mayMatchIgnoreLong(word))
                    try self.checkIgnoreMergesWord(allocator, scratch, word)
                else
                    null) else null;

                if (matched_short) |wid| {
                    try all_ids.append(allocator, wid);
                } else if (word.len == 2) {
                    const s0 = id_bpe.byte_sym[word[0]];
                    const s1 = id_bpe.byte_sym[word[1]];
                    const mv = id_bpe.lookupPair(s0, s1);
                    if (mv.merged_id != no_sym_id) {
                        try id_bpe.emitSym(self, allocator, mv.merged_id, all_ids);
                    } else {
                        try id_bpe.emitSym(self, allocator, s0, all_ids);
                        try id_bpe.emitSym(self, allocator, s1, all_ids);
                    }
                } else {
                    try id_bpe.mergeShortWord(self, allocator, word, all_ids);
                }

                const emitted = all_ids.items[start..];
                if (slot) |st| if (emitted.len >= 1 and emitted.len <= 4) {
                    const s0 = st.seq.load(.monotonic);
                    if ((s0 & 1) == 0 and s0 < std.math.maxInt(u32) - 4) {
                        if (st.seq.cmpxchgWeak(s0, s0 + 1, .acq_rel, .monotonic) == null) {
                            const p01: u64 = @as(u64, emitted[0]) | (if (emitted.len >= 2) @as(u64, emitted[1]) << 32 else 0);
                            const p23: u64 = (if (emitted.len >= 3) @as(u64, emitted[2]) else 0) | (if (emitted.len >= 4) @as(u64, emitted[3]) << 32 else 0);
                            st.key.store(key, .release);
                            st.meta.store(@as(u32, @intCast(word.len)) | (@as(u32, @intCast(emitted.len)) << 8), .release);
                            st.ids01.store(p01, .release);
                            st.ids23.store(p23, .release);
                            st.seq.store(s0 + 2, .release);
                        }
                    }
                };
                continue;
            }

            // > 8B words: lazy per-segment long-word memo (3 x u64 O(1) hash) + <=32B bitmask or >32B heap ID BPE.
            var long_slot: ?*WordMemo = null;
            if (words.len >= 32) {
                if (!scratch.memo_dirty) {
                    if (scratch.memo.len == 0) scratch.memo = try allocator.alloc(WordMemo, 1024);
                    @memset(scratch.memo, .{});
                    scratch.memo_dirty = true;
                }
                const l_idx = @as(usize, @intCast(fastLongWordHash(word))) & (scratch.memo.len - 1);
                const entry = &scratch.memo[l_idx];
                if (entry.word_plus_one != 0 and std.mem.eql(u8, words[entry.word_plus_one - 1], word)) {
                    try all_ids.ensureUnusedCapacity(allocator, entry.count);
                    all_ids.appendSliceAssumeCapacity(all_ids.items[entry.start..][0..entry.count]);
                    continue;
                }
                long_slot = entry;
            }

            const start = all_ids.items.len;
            const matched_whole = if (self.ignore_merges and id_bpe.mayMatchIgnoreLong(word))
                try self.checkIgnoreMergesWord(allocator, scratch, word)
            else
                null;
            if (matched_whole) |wid| {
                try all_ids.append(allocator, wid);
            } else if (word.len <= 32) {
                try id_bpe.mergeShortWord(self, allocator, word, all_ids);
            } else {
                try id_bpe.mergeLongWord(self, allocator, scratch, word, all_ids);
            }
            if (long_slot) |entry| entry.* = .{ .word_plus_one = i + 1, .start = start, .count = all_ids.items.len - start };
        }
    }

    inline fn mergeRank(self: *const Tokenizer, pair: MergePair) ?u32 {
        if (self.short_merges.count() != 0) {
            if (pair.shortKey()) |key| return self.short_merges.get(key);
        }
        return self.merge_ranks.get(pair);
    }

    fn bpePushCand(self: *const Tokenizer, allocator: std.mem.Allocator, heap: *BpeHeap, nodes: []const BpeNode, input: []const u8, l: u32, r: u32) !void {
        const pair = MergePair{
            .left = input[nodes[l].start..nodes[l].end],
            .right = input[nodes[r].start..nodes[r].end],
        };
        if (self.mergeRank(pair)) |rank| {
            try heap.push(allocator, .{ .rank = rank, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver });
        }
    }

    // Each live bit marks a split between two symbols, indexed by byte
    // offset. Removing a split changes only the two neighboring ranks.
    const short_limit = 12;
    const no_rank = std.math.maxInt(u64);

    inline fn splitRank(self: *const Tokenizer, input: []const u8, live: u16, split: u4) u64 {
        const bit = @as(u16, 1) << split;
        const before = live & (bit - 1);
        const after = live & ~(bit | (bit - 1));
        const left = 15 - @clz(before | 1);
        const right = if (after == 0) input.len else @ctz(after);
        return self.mergeRank(.{ .left = input[left..split], .right = input[split..right] }) orelse no_rank;
    }

    fn mergeShort(self: *const Tokenizer, allocator: std.mem.Allocator, input: []const u8, out: *std.ArrayList(u32)) !void {
        var live: u16 = 0;
        var pos: usize = 0;
        while (pos < input.len) {
            pos += std.unicode.utf8ByteSequenceLength(input[pos]) catch 1;
            if (pos < input.len) live |= @as(u16, 1) << @intCast(pos);
        }
        var ranks: [short_limit]u64 = undefined;
        var dirty = live;
        while (live != 0) {
            while (dirty != 0) : (dirty &= dirty - 1) {
                const split: u4 = @intCast(@ctz(dirty));
                ranks[split] = self.splitRank(input, live, split);
            }
            var best: u64 = no_rank;
            var winner: u4 = 0;
            var pending = live;
            while (pending != 0) : (pending &= pending - 1) {
                const split: u4 = @intCast(@ctz(pending));
                if (ranks[split] < best) {
                    best = ranks[split];
                    winner = split;
                }
            }
            if (best == no_rank) break;
            const bit = @as(u16, 1) << winner;
            live ^= bit;
            const before = live & (bit - 1);
            const after = live ^ before;
            dirty = after & (0 -% after);
            if (before != 0) dirty |= @as(u16, 1) << @intCast(15 - @clz(before));
        }
        pos = 0;
        while (live != 0) : (live &= live - 1) {
            const end = @ctz(live);
            try self.emitSymbol(allocator, input[pos..end], out);
            pos = end;
        }
        if (pos < input.len) try self.emitSymbol(allocator, input[pos..], out);
    }

    /// Greedy BPE: repeatedly merge the lowest-ranked adjacent pair
    /// (leftmost on ties) until no pair has a rank. Short inputs scan splits, longer inputs use an O(n log n) heap.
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
        if (input.len <= short_limit) return self.mergeShort(allocator, input, out);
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
            try self.emitSymbol(allocator, sym, out);
        }
    }

    fn emitSymbol(self: *const Tokenizer, allocator: std.mem.Allocator, sym: []const u8, out: *std.ArrayList(u32)) !void {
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

    /// Greedy BPE: repeatedly merge the lowest-ranked adjacent pair
    /// (leftmost on ties) until no pair has a rank. Short inputs scan splits, longer inputs use an O(n log n) heap.
    pub fn bpeMerge(self: *const Tokenizer, allocator: std.mem.Allocator, input: []const u8) ![]u32 {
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
pub fn gpt2PreTokenize(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, words: *std.ArrayList([]const u8)) !void {
    return gpt2PreTokenizeRules(allocator, text, digit_group, .legacy, words);
}

pub fn gpt2PreTokenizeRules(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, rules: WordRules, words: *std.ArrayList([]const u8)) !void {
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
pub fn matchWhitespaceWithNewline(text: []const u8, start: usize) ?usize {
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
pub fn matchTrailingWhitespace(text: []const u8, start: usize) ?usize {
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

pub fn decodeCodepoint(text: []const u8, pos: usize) ?CpInfo {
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

pub fn isWhitespace(c: u8) bool {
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

pub const ascii_class: [128]AsciiClass = blk: {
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

pub inline fn wsAt(text: []const u8, pos: usize, rules: WordRules) bool {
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
pub inline fn cpLenAt(text: []const u8, pos: usize) usize {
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
pub fn buildBytesToUnicode() [256]u21 {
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

    pub inline fn slice(self: *const ByteUtf8) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Comptime inverse LUT of `buildBytesToUnicode()`: maps codepoints `0..323` to their byte `0..255`,
/// or `0xFFFF` when unmapped (used by `decodeTokenStdInto` and `decodeTokenForLogprobs`).
pub const unicode_to_byte_lut: [324]u16 = blk: {
    @setEvalBranchQuota(4000);
    const cp_table = buildBytesToUnicode();
    var lut: [324]u16 = @splat(0xFFFF);
    for (0..256) |b| {
        const cp = cp_table[b];
        if (cp >= lut.len) @compileError("GPT-2 byte_to_unicode codepoint exceeds LUT bound");
        lut[cp] = @intCast(b);
    }
    break :blk lut;
};

/// Comptime GPT-2 byte -> UTF-8 lookup table built directly from `buildBytesToUnicode()`.
pub const byte_to_utf8: [256]ByteUtf8 = blk: {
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
/// that keep a fast BPE tokenizer in a compatibility subdirectory, or tekken.json for Mistral Tekken v15)
/// and return a Tokenizer.
pub fn loadTokenizer(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
    defer allocator.free(path);

    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => blk: {
            const compat = try std.fmt.allocPrint(allocator, "{s}/tokenizer-compat/tokenizer.json", .{model_dir});
            defer allocator.free(compat);
            break :blk std.Io.Dir.openFileAbsolute(io, compat, .{}) catch |cerr| switch (cerr) {
                error.FileNotFound, error.NotDir => {
                    const tekken_path = try std.fmt.allocPrint(allocator, "{s}/tekken.json", .{model_dir});
                    defer allocator.free(tekken_path);
                    return loadTokenizerTekken(io, allocator, tekken_path);
                },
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

/// Try the fast `tokenizer.json` / `tekken.json` formats, falling back to slow vocab.json+merges.txt.
pub fn loadTokenizerAny(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    return loadTokenizer(io, allocator, model_dir) catch |e| {
        if (e == error.FileNotFound) return loadTokenizerSlow(io, allocator, model_dir);
        return e;
    };
}

pub fn loadTokenizerTekken(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Tokenizer {
    var tk = try tekken_mod.loadIntoTokenizer(io, allocator, path);
    var tk_moved = false;
    errdefer if (!tk_moved) tk.deinit();
    var tok = Tokenizer.initEmpty(allocator);
    tok.borrowed_strings = true;
    errdefer tok.deinit();
    tok.bos_id = tk.specialTokenId("<s>");
    tok.eos_id = tk.specialTokenId("</s>");
    var flagged: std.ArrayList(FlaggedSpecial) = .empty;
    errdefer flagged.deinit(allocator);
    var added: std.ArrayList(FlaggedSpecial) = .empty;
    errdefer added.deinit(allocator);
    try tok.special_tokens.ensureTotalCapacity(@intCast(tk.control.len));
    try tok.id_to_token.ensureTotalCapacity(@intCast(tk.control.len));
    try tok.added_ids.ensureTotalCapacity(allocator, @intCast(tk.control.len));
    for (0..tk.control.len) |i| {
        const id: u32 = @intCast(i);
        const content = tk.tokens[i];
        if (content.len == 0) continue;
        try tok.special_tokens.put(content, id);
        try tok.id_to_token.put(id, content);
        try tok.added_ids.put(allocator, id, {});
        try added.append(allocator, .{ .id = id, .content = content });
        if (tk.control[i]) try flagged.append(allocator, .{ .id = id, .content = content });
    }
    tok.flagged_specials = try flagged.toOwnedSlice(allocator);
    tok.added_tokens = try added.toOwnedSlice(allocator);
    tok.tekken = tk;
    tk_moved = true;
    tok.specials_index = try SpecialScan.init(&tok, allocator);
    return tok;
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
            if (pair.shortKey()) |key| try tok.short_merges.put(allocator, key, @intCast(rank));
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
    tok.uses_std_byte_map = true;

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
pub fn unappliedComponents(allocator: std.mem.Allocator, root: std.json.ObjectMap, tok: *const Tokenizer) ![]u8 {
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
pub fn digitGroupFromPreTokenizer(pt: std.json.Value) u8 {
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
pub fn parseMergePair(merge_val: std.json.Value) ?Tokenizer.MergePair {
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
    if (!build_options.test_seams) return error.UnsupportedFormat;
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
    errdefer deinitTestTokenizer(&tok);
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
        const s = try arena.dupe(u8, buf[0..n]);
        try tok.vocab.put(s, @intCast(b));
        try tok.id_to_token.put(@intCast(b), s);
        try tok.unicode_to_byte.put(tok.byte_to_unicode[b], @intCast(b));
    }
    tok.uses_std_byte_map = true;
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

/// Alias reasoning and call markers spelled `<tag:opensource>` to `<tag>` where the pack has no plain `<tag>`,
/// so the token also answers to `<tag>` (`specialTokenId`, template-side encode) and decodes as it, and the reasoning
/// split, budget closer, and `arg_key` parser read them uniformly. The calls' wrapper `<tool_calls:opensource>`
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

const splitPrefix = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?";
const splitTail = "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const lettersSplit = splitPrefix ++ "\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*" ++ splitTail;
const letters3Split = splitPrefix ++ "\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*" ++ splitTail;
const marksSplit = splitPrefix ++ "[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" ++ splitTail;

pub fn wordRulesFromPreTokenizer(pt: std.json.Value) WordRules {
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

pub fn ruleLetter(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isLetter(cp) else unicode_props.category(cp) == .letter;
}
pub fn ruleNumber(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isDigit(cp) else unicode_props.category(cp) == .number;
}
pub fn ruleMarkInWord(cp: u21, rules: WordRules) bool {
    return switch (rules) {
        .legacy => isMark(cp),
        .letters => false,
        .letters_marks => unicode_props.category(cp) == .mark,
    };
}
pub fn ruleWord(cp: u21, rules: WordRules) bool {
    return switch (rules) {
        .legacy => isLetter(cp) or isMark(cp),
        .letters => unicode_props.category(cp) == .letter,
        .letters_marks => switch (unicode_props.category(cp)) {
            .letter, .mark => true,
            else => false,
        },
    };
}
pub fn ruleWhitespace(cp: u21, rules: WordRules) bool {
    return if (rules == .legacy) isWhitespaceCp(cp) else unicode_props.whitespace(cp);
}
pub fn matchRuleNewline(text: []const u8, start: usize, rules: WordRules) ?usize {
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
pub fn matchRuleTrailingWhitespace(text: []const u8, start: usize, rules: WordRules) ?usize {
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
