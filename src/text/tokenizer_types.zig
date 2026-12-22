//! Pure std-only tokenizer/grammar/schema ABI and type leaf.
//!
//! Rank 0 (`std_only`) in `scripts/lint/text_layer_import.zig`: imports ONLY `std` so
//! `arch/vtable.zig`, `arch/chat_vtable.zig`, `arch/traits.zig`, `arch/sched_types.zig`,
//! `model_settings.zig`, `runtime_state.zig`, `text_chat_abi.zig`, and `text_chat_call.zig`
//! can carry handles and pure value types without pulling `src/text/tokenizer.zig`,
//! `src/text/json_grammar.zig`, `src/text/json_schema.zig`, or `src/template/*`.
const std = @import("std");

/// Type-erased handle to `text/tokenizer.zig`'s `Tokenizer` across unit and vtable boundaries.
pub const TokenizerOpaque = opaque {};
/// Type-erased handle to `text/tokenize_cache.zig`'s `TokenizeCache`.
pub const TokenizeCacheOpaque = opaque {};
/// Type-erased handle to `text/json_grammar.zig`'s `Grammar`.
pub const GrammarOpaque = opaque {};
/// Type-erased handle to `text/json_schema.zig`'s `Schema`.
pub const SchemaOpaque = opaque {};
/// Type-erased handle to `text/token_mask.zig`'s `TokenBytes`.
pub const TokenBytesOpaque = opaque {};
/// Type-erased handle to `text/regex.zig`'s `Nfa`.
pub const RegexNfaOpaque = opaque {};
/// Type-erased handle to `reply_tags.zig`'s `ReplyDecoder`.
pub const ReplyDecoderOpaque = opaque {};
/// Type-erased handle to `reply_stream.zig`'s `ReplyStream`.
pub const ReplyStreamOpaque = opaque {};

pub const WordRules = enum { legacy, letters, letters_marks };

/// An added token flagged `special: true` in tokenizer.json.
pub const FlaggedSpecial = struct { id: u32, content: []const u8 };

/// Default `PromptTokCache` aggregate host RAM budget (`prompt_tok_cache.DEFAULT_MAX_TOTAL_BYTES`).
pub const DEFAULT_PROMPT_TOK_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Default `SegmentCache` budget (`segment_cache.default_budget`).
pub const DEFAULT_SEGMENT_CACHE_BUDGET: usize = 64 << 20;

/// Tekken v15 default pre-tokenizer pattern (`tokenizer_tekken.pattern`).
pub const tekken_pattern =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

/// Incremental prompt tokenization cache counters (`prompt_tok_cache.StatsSnapshot`).
pub const PromptTokStats = struct {
    exact_hits: u64 = 0,
    prefix_hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    in_place_updates: u64 = 0,
    reused_tokens: u64 = 0,
    encoded_suffix_tokens: u64 = 0,
    entries: usize = 0,
    total_bytes: usize = 0,

    pub fn add(self: *PromptTokStats, other: PromptTokStats) void {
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

    pub fn writeJsonField(self: PromptTokStats, w: *std.Io.Writer) !void {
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

    pub fn writePrometheus(self: PromptTokStats, w: *std.Io.Writer) !void {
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

/// Configurable output script suppression mode (`script_ban.Script`).
pub const Script = enum(u8) {
    off = 0,
    cjk = 1,

    pub const choices = [_][]const u8{ "off", "cjk" };

    pub fn parse(raw: []const u8) ?Script {
        if (std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "cjk")) return .cjk;
        return null;
    }

    pub fn wireName(self: Script) []const u8 {
        return @tagName(self);
    }

    pub fn active(self: Script) bool {
        return self != .off;
    }
};

/// Deepest schema-within-schema nesting `json_schema.parse` accepts.
pub const max_schema_depth: usize = 64;
/// Maximum total schema nodes visited in one parse or tool-schema traversal.
pub const max_schema_visits: usize = 4096;
/// Maximum raw entries accepted in a `"type": [...]` list before deduplication.
pub const max_type_list_len: usize = 16;

/// Shared global node-visit budget for JSON Schema traversal (`json_schema.zig` and `tool_schema.zig`).
pub const SchemaVisitBudget = struct {
    visited: usize = 0,
    limit: usize = max_schema_visits,

    pub fn consume(self: *SchemaVisitBudget) bool {
        if (self.visited >= self.limit) return false;
        self.visited += 1;
        return true;
    }

    pub fn exhausted(self: *const SchemaVisitBudget) bool {
        return self.visited >= self.limit;
    }
};

/// What `json_schema.parseExplained` could not enforce, in words a client can act on.
pub const SchemaDetail = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

    pub fn text(self: *const SchemaDetail) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *SchemaDetail, comptime fmt: []const u8, args: anytype) void {
        self.len = if (std.fmt.bufPrint(&self.buf, fmt, args)) |written| written.len else |_| self.buf.len;
    }
};

/// Result of `token_mask.buildMask`.
pub const MaskResult = struct { allowed: u32, probed: u32 };
