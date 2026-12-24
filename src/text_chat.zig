//! Type-only client facade for `text_chat.o` (`src/text_chat_unit.zig`).
//!
//! Imports ONLY pure leaves (`std`, `module_root`, `unit_split.zig`, `text/tokenizer_types.zig`,
//! `text/tag_lead.zig`, `arch/chat.zig`, `prefix_policy.zig`, `text_chat_abi.zig`, `text_chat_call.zig`).
//! NEVER imports `template/*`, `text/tokenizer.zig`, `text/json_grammar.zig`, `text/token_mask.zig`,
//! `chat.zig`, `tool_calls/*`, `reply*.zig`, or `<arch>_chat.zig`!
//!
//! Under `-Dunits=true` (outside `text_chat.o`), dispatches through `text_chat_call` (`sushi_text_chat_*`
//! hidden C-ABI trampolines). Under `-Dunits=false` / tests, calls `module_root.text_chat_backend`
//! directly with zero extern overhead.
const std = @import("std");
const root = @import("module_root");
const split = @import("unit_split.zig");
const tokenizer_types = @import("text/tokenizer_types.zig");
const reply_lead = @import("text/tag_lead.zig");
const arch_chat = @import("arch/chat.zig");
const prefix_policy = @import("prefix_policy.zig");
const abi = @import("text_chat_abi.zig");
const tc_call = @import("text_chat_call.zig");

inline fn dispatch(comptime name: []const u8, args: std.meta.ArgsTuple(@field(tc_call.Sigs, name))) @typeInfo(@field(tc_call.Sigs, name)).@"fn".return_type.? {
    if (comptime split.call_text_chat_extern) {
        return tc_call.call(name, args);
    } else {
        return @call(.auto, @field(root.text_chat_backend.fns, name), args);
    }
}

// ── Tokenizer ──────────────────────────────────────────────────────────────────

pub const tokenizer = struct {
    pub const TokenizerOpaque = abi.TokenizerOpaque;
    pub const WordRules = abi.WordRules;
    pub const FlaggedSpecial = abi.FlaggedSpecial;
    pub const PromptTokStats = abi.PromptTokStats;

    pub const Tokenizer = struct {
        ptr: *TokenizerOpaque,

        pub inline fn toOpaque(self: *Tokenizer) *TokenizerOpaque {
            return self.ptr;
        }
        pub inline fn toOpaqueConst(self: *const Tokenizer) *const TokenizerOpaque {
            return self.ptr;
        }
        pub inline fn toOpaqueConstOpt(self: ?*const Tokenizer) ?*const TokenizerOpaque {
            return if (self) |p| p.ptr else null;
        }
        pub inline fn fromOpaqueHandle(p: *TokenizerOpaque) Tokenizer {
            return .{ .ptr = p };
        }

        pub fn initEmpty(allocator: std.mem.Allocator) Tokenizer {
            return .{ .ptr = dispatch("tokenizer_initEmpty", .{allocator}) catch @panic("text_chat.Tokenizer.initEmpty OOM") };
        }

        pub fn deinit(self: *Tokenizer) void {
            dispatch("tokenizer_deinit", .{self.ptr});
        }

        pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
            return dispatch("tokenizer_encode", .{ self.ptr, allocator, text });
        }

        pub fn encodeRequest(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
            return dispatch("tokenizer_encodeRequest", .{ self.ptr, allocator, text });
        }

        pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
            return dispatch("tokenizer_decode", .{ self.ptr, allocator, ids });
        }

        pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
            return dispatch("tokenizer_decodeAppend", .{ self.ptr, allocator, id, out });
        }

        pub fn decodeTokenForLogprobs(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32) ![]u8 {
            return dispatch("tokenizer_decodeTokenForLogprobs", .{ self.ptr, allocator, id });
        }

        pub fn utf8ReplaceAlloc(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
            return dispatch("tokenizer_utf8ReplaceAlloc", .{ allocator, bytes });
        }

        pub fn specialTokenId(self: *const Tokenizer, name: []const u8) ?u32 {
            return dispatch("tokenizer_specialTokenId", .{ self.ptr, name });
        }

        pub fn definedVocabSize(self: *const Tokenizer) usize {
            return dispatch("tokenizer_definedVocabSize", .{self.ptr});
        }

        pub fn isAddedId(self: *const Tokenizer, id: u32) bool {
            return dispatch("tokenizer_isAddedId", .{ self.ptr, id });
        }

        pub fn tokenHasNewline(self: *const Tokenizer, id: u32) bool {
            return dispatch("tokenizer_tokenHasNewline", .{ self.ptr, id });
        }

        pub fn flaggedSpecials(self: *const Tokenizer) []const FlaggedSpecial {
            return dispatch("tokenizer_flaggedSpecials", .{self.ptr});
        }

        pub fn reservedIds(self: *const Tokenizer) []const u32 {
            return dispatch("tokenizer_reservedIds", .{self.ptr});
        }

        pub fn speller(self: *const Tokenizer) prefix_policy.Speller {
            const S = struct {
                fn special(ctx: *const anyopaque, id: u32) bool {
                    const ptr: *const TokenizerOpaque = @ptrCast(@alignCast(ctx));
                    return dispatch("tokenizer_isAddedId", .{ ptr, id });
                }
                fn decodeInto(ctx: *const anyopaque, allocator: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
                    const ptr: *const TokenizerOpaque = @ptrCast(@alignCast(ctx));
                    return dispatch("tokenizer_spellDecodeInto", .{ ptr, allocator, ids, out });
                }
            };
            return .{ .ctx = self.ptr, .is_special = S.special, .decode = S.decodeInto };
        }

        pub fn clearCaches(self: *Tokenizer) void {
            dispatch("tokenizer_clearCaches", .{self.ptr});
        }

        pub fn promptTokCacheStats(self: *const Tokenizer) ?PromptTokStats {
            return dispatch("tokenizer_promptTokCacheStats", .{self.ptr});
        }

        pub fn enableSegmentCache(self: *Tokenizer, budget: usize) !void {
            return dispatch("tokenizer_enableSegmentCache", .{ self.ptr, budget });
        }

        pub fn enablePromptTokCache(self: *Tokenizer, max_total_bytes: usize) !void {
            return dispatch("tokenizer_enablePromptTokCache", .{ self.ptr, max_total_bytes });
        }

        pub fn segmentCachePut(self: *Tokenizer, text: []const u8, ids: []const u32) !void {
            return dispatch("tokenizer_segmentCachePut", .{ self.ptr, text, ids });
        }

        pub fn segmentCacheBytes(self: *const Tokenizer) usize {
            return dispatch("tokenizer_segmentCacheBytes", .{self.ptr});
        }

        pub fn promptTokCachePut(self: *Tokenizer, key_hash: u64, bytes: []const u8, ids: []const u32) !void {
            return dispatch("tokenizer_promptTokCachePut", .{ self.ptr, key_hash, bytes, ids });
        }

        pub fn promptTokCacheBytes(self: *const Tokenizer) usize {
            return dispatch("tokenizer_promptTokCacheBytes", .{self.ptr});
        }

        pub fn vocabCount(self: *const Tokenizer) usize {
            return dispatch("tokenizer_vocabCount", .{self.ptr});
        }

        pub fn specialCount(self: *const Tokenizer) usize {
            return dispatch("tokenizer_specialCount", .{self.ptr});
        }

        pub fn byteToUnicode(self: *const Tokenizer, b: u8) u21 {
            return dispatch("tokenizer_byteToUnicode", .{ self.ptr, b });
        }

        pub fn bindChatConfig(self: *Tokenizer, cfg: *const chat.ChatConfig, stop_ids: []const u32, media_ids: []const u32) !void {
            return dispatch("tokenizer_bindChatConfig", .{ self.ptr, @as(*const abi.ChatConfigData, @ptrCast(cfg)), stop_ids, media_ids });
        }

        pub fn addTestToken(self: *Tokenizer, id: u32, text: []const u8) !void {
            return dispatch("tokenizer_addTestToken", .{ self.ptr, id, text });
        }

        pub fn addTestIdToToken(self: *Tokenizer, id: u32, text: []const u8) !void {
            return dispatch("tokenizer_addTestIdToToken", .{ self.ptr, id, text });
        }

        pub fn addTestSpecial(self: *Tokenizer, name: []const u8, id: u32) !void {
            return dispatch("tokenizer_addTestSpecial", .{ self.ptr, name, id });
        }

        pub fn addTestMerge(self: *Tokenizer, left: []const u8, right: []const u8, rank: u32) !void {
            return dispatch("tokenizer_addTestMerge", .{ self.ptr, left, right, rank });
        }

        pub fn setTestFlaggedSpecials(self: *Tokenizer, specials: []const FlaggedSpecial) void {
            dispatch("tokenizer_setTestFlaggedSpecials", .{ self.ptr, specials });
        }

        pub fn indexSpecials(self: *Tokenizer) !void {
            return dispatch("tokenizer_indexSpecials", .{self.ptr});
        }
    };

    pub const PackTokenizer = struct { tok: Tokenizer, stops: []const u32 };

    pub fn loadTokenizer(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        return .{ .ptr = try dispatch("tokenizer_load", .{ io, allocator, model_dir }) };
    }

    pub fn loadTokenizerAny(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        return .{ .ptr = try dispatch("tokenizer_loadAny", .{ io, allocator, model_dir }) };
    }

    pub fn parseTokenizerContent(io: std.Io, allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
        return .{ .ptr = try dispatch("tokenizer_parseContent", .{ io, allocator, content }) };
    }

    pub fn byteTokenizerForTests(a: std.mem.Allocator, arena: std.mem.Allocator, specials: []const []const u8) !Tokenizer {
        return .{ .ptr = try dispatch("tokenizer_byteForTests", .{ a, arena, specials }) };
    }

    pub fn packTokenizerForTests(a: std.mem.Allocator, arena: std.mem.Allocator, pack: []const u8) !PackTokenizer {
        const raw = try dispatch("tokenizer_packForTests", .{ a, arena, pack });
        return .{ .tok = .{ .ptr = raw.tok }, .stops = raw.stops };
    }

    pub fn deinitTestTokenizer(tok: *Tokenizer) void {
        dispatch("tokenizer_deinitTest", .{tok.ptr});
    }

    pub fn aliasOpensourceTags(tok: *Tokenizer) !void {
        return dispatch("tokenizer_aliasOpensourceTags", .{tok.ptr});
    }
};

// ── TokenizeCache, PromptTokCache, SegmentCache ────────────────────────────────

pub const tokenize_cache = struct {
    pub const TokenizeCache = struct {
        pub const Key = abi.TokenizeCacheKey;
        pub const DEFAULT_MAX_ENTRY_BYTES: usize = 8 * 1024 * 1024;
        pub const DEFAULT_MAX_KEY_BYTES: usize = 512 * 1024;
        pub const DEFAULT_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;

        ptr: *abi.TokenizeCacheOpaque,

        pub fn init(allocator: std.mem.Allocator, capacity: u32) TokenizeCache {
            return .{ .ptr = dispatch("tokenizeCache_create", .{ allocator, capacity }) catch @panic("TokenizeCache.init OOM") };
        }

        pub fn initWithBudget(allocator: std.mem.Allocator, capacity: u32, max_entry_bytes: usize, max_total_bytes: usize) TokenizeCache {
            return .{ .ptr = dispatch("tokenizeCache_createWithBudget", .{ allocator, capacity, max_entry_bytes, max_total_bytes }) catch @panic("TokenizeCache.initWithBudget OOM") };
        }

        pub fn deinit(self: *TokenizeCache) void {
            dispatch("tokenizeCache_destroy", .{self.ptr});
        }

        pub fn get(self: *TokenizeCache, io: std.Io, key: Key, allocator: std.mem.Allocator) !?[]u32 {
            return dispatch("tokenizeCache_get", .{ self.ptr, io, key, allocator });
        }

        pub fn put(self: *TokenizeCache, io: std.Io, key: Key, tokens: []const u32) !void {
            return dispatch("tokenizeCache_put", .{ self.ptr, io, key, tokens });
        }

        pub fn entryCount(self: *const TokenizeCache) usize {
            return dispatch("tokenizeCache_entryCount", .{self.ptr});
        }

        pub fn counter(self: *const TokenizeCache) u64 {
            return dispatch("tokenizeCache_counter", .{self.ptr});
        }

        pub fn entryMeta(self: *const TokenizeCache, idx: usize) abi.TokenizeCacheEntryMeta {
            return dispatch("tokenizeCache_entryMeta", .{ self.ptr, idx });
        }

        pub fn maxKeyBytes(self: *const TokenizeCache) usize {
            return dispatch("tokenizeCache_maxKeyBytes", .{self.ptr});
        }

        pub fn keyFor(
            allocator: std.mem.Allocator,
            messages: []const abi.Message,
            tools_json: ?[]const u8,
            tool_choice_instruction: ?[]const u8,
            enable_thinking: bool,
            reasoning_effort: ?[]const u8,
            continue_final: bool,
            preserve_thinking: ?bool,
        ) !Key {
            return dispatch("tokenizeCache_keyFor", .{ allocator, messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking });
        }

        pub fn keyForCapped(
            allocator: std.mem.Allocator,
            messages: []const abi.Message,
            tools_json: ?[]const u8,
            tool_choice_instruction: ?[]const u8,
            enable_thinking: bool,
            reasoning_effort: ?[]const u8,
            continue_final: bool,
            preserve_thinking: ?bool,
            max_bytes: usize,
        ) !?Key {
            return dispatch("tokenizeCache_keyForCapped", .{ allocator, messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking, max_bytes });
        }
    };

    pub fn testKey(
        messages: []const abi.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
    ) !u64 {
        const key = try TokenizeCache.keyFor(std.testing.allocator, messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, preserve_thinking);
        defer std.testing.allocator.free(key.bytes);
        return key.hash;
    }
};

pub const prompt_tok_cache = struct {
    pub const StatsSnapshot = tokenizer_types.PromptTokStats;
    pub const DEFAULT_MAX_TOTAL_BYTES = tokenizer_types.DEFAULT_PROMPT_TOK_CACHE_BYTES;
};

pub const segment_cache = struct {
    pub const default_budget = tokenizer_types.DEFAULT_SEGMENT_CACHE_BUDGET;
};

// ── TokenMask, JsonSchema, JsonGrammar, DecodeConstraints, RowGrammar ──────────

pub const token_mask = struct {
    pub const MaskResult = abi.MaskResult;

    pub const TokenBytes = struct {
        ptr: *abi.TokenBytesOpaque,

        pub fn init(gpa: std.mem.Allocator, bytes: []const ?[]const u8, eos_id: ?u32) !TokenBytes {
            return .{ .ptr = try dispatch("tokenBytes_init", .{ gpa, bytes, eos_id }) };
        }

        pub fn deinit(self: *TokenBytes) void {
            dispatch("tokenBytes_destroy", .{self.ptr});
        }

        pub fn bytesSlice(self: *const TokenBytes) []const ?[]const u8 {
            return dispatch("tokenBytes_bytesSlice", .{self.ptr});
        }

        pub fn eosId(self: *const TokenBytes) ?u32 {
            return dispatch("tokenBytes_eosId", .{self.ptr});
        }
    };

    pub fn bytesSliceOf(ptr: *const abi.TokenBytesOpaque) []const ?[]const u8 {
        return dispatch("tokenBytes_bytesSlice", .{ptr});
    }

    pub fn eosIdOf(ptr: *const abi.TokenBytesOpaque) ?u32 {
        return dispatch("tokenBytes_eosId", .{ptr});
    }

    pub fn build(gpa: std.mem.Allocator, tok: *const tokenizer.Tokenizer) !TokenBytes {
        return .{ .ptr = try dispatch("tokenBytes_build", .{ gpa, tok.ptr }) };
    }

    pub fn buildMask(grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) MaskResult {
        return dispatch("tokenMask_buildMask", .{ grammar, tb, mask });
    }
};

pub const json_grammar = struct {
    pub const Grammar = abi.GrammarOpaque;

    pub fn acceptByte(g: *abi.GrammarOpaque, b: u8) bool {
        return dispatch("grammar_acceptByte", .{ g, b });
    }

    pub fn isComplete(g: *const abi.GrammarOpaque) bool {
        return dispatch("grammar_isComplete", .{g});
    }

    pub fn isDead(g: *const abi.GrammarOpaque) bool {
        return dispatch("grammar_isDead", .{g});
    }

    pub fn setDead(g: *abi.GrammarOpaque) void {
        dispatch("grammar_setDead", .{g});
    }

    pub fn allowedByteCount(g: *const abi.GrammarOpaque) u32 {
        return dispatch("grammar_allowedByteCount", .{g});
    }
};

pub const json_schema = struct {
    pub const max_schema_depth = tokenizer_types.max_schema_depth;
    pub const max_schema_visits = tokenizer_types.max_schema_visits;
    pub const max_type_list_len = tokenizer_types.max_type_list_len;
    pub const SchemaVisitBudget = tokenizer_types.SchemaVisitBudget;
    pub const Detail = tokenizer_types.SchemaDetail;

    pub fn validateExplained(gpa: std.mem.Allocator, value: std.json.Value, detail: ?*Detail) !?[]u8 {
        return dispatch("jsonSchema_validateExplained", .{ gpa, value, detail });
    }
};

pub const decode_constraints = struct {
    pub const Constraint = abi.Constraint;
    pub const CallForce = abi.CallForce;
    pub const ThinkBound = abi.ThinkBound;
    pub const payloadRouted = abi.payloadRouted;
    pub const forcedBoundaryCanContinue = abi.forcedBoundaryCanContinue;

    pub const SchemaConstraint = struct {
        handle: *abi.SchemaConstraintOpaque,
        mask_buf: []bool,
        constraint: Constraint,

        pub fn initFromValue(
            self: *SchemaConstraint,
            allocator: std.mem.Allocator,
            schema_value: std.json.Value,
            tb: *const token_mask.TokenBytes,
        ) !void {
            return self.initFromValueWithVocab(allocator, schema_value, tb, tb.bytesSlice().len);
        }

        pub fn initFromValueWithVocab(
            self: *SchemaConstraint,
            allocator: std.mem.Allocator,
            schema_value: std.json.Value,
            tb: *const token_mask.TokenBytes,
            logits_vocab_size: usize,
        ) !void {
            const out = try dispatch("schemaConstraint_initWithVocab", .{ allocator, schema_value, tb.ptr, logits_vocab_size });
            self.* = .{
                .handle = out.handle,
                .mask_buf = out.mask_buf,
                .constraint = .{
                    .grammar = out.grammar,
                    .token_bytes = tb.ptr,
                    .mask_buf = out.mask_buf,
                    .token_bytes_len = out.token_bytes_len,
                },
            };
        }

        pub fn deinit(self: *SchemaConstraint) void {
            dispatch("schemaConstraint_deinit", .{self.handle});
        }

        pub fn deferWithProtocol(self: *SchemaConstraint, proto: *const abi.Protocol) void {
            self.constraint.proto = proto;
            self.constraint.pstate = proto.startState();
            if (self.constraint.pstate.phase == .json_body) self.constraint.pending_span = .{ .token_index = 0, .byte_offset = 0 };
        }
    };
};

pub const row_grammar = struct {
    pub const Advance = abi.RowGrammarAdvance;
    pub const Error = abi.RowGrammarError;
    pub const Mask = abi.RowGrammarMask;
    pub const Planned = abi.RowGrammarPlanned;
    pub const View = abi.RowGrammarView;

    pub fn advance(v: View, token: u32) Error!Advance {
        return dispatch("rowGrammar_advance", .{ v, token });
    }

    pub fn maskFor(v: View, out: []bool) Error!Mask {
        return dispatch("rowGrammar_maskFor", .{ v, out });
    }

    pub fn plan(v: View, t1: u32, drafts: []const u32, masks: []bool, stride: usize) Error!Planned {
        return dispatch("rowGrammar_plan", .{ v, t1, drafts, masks, stride });
    }
};

// ── ScriptBan & Regex ──────────────────────────────────────────────────────────

pub const script_ban = struct {
    pub const Script = abi.Script;

    pub fn collectIds(allocator: std.mem.Allocator, tok: *const tokenizer.Tokenizer, script: Script, exempt_ids: []const u32) ![]u32 {
        return dispatch("scriptBan_collectIds", .{ allocator, tok.ptr, script, exempt_ids });
    }
};

pub const regex = struct {
    pub const Error = abi.RegexError;
    pub const Nfa = abi.RegexNfaOpaque;

    pub fn compile(arena: std.mem.Allocator, pattern: []const u8) Error!*const Nfa {
        return dispatch("regex_compile", .{ arena, pattern });
    }

    pub fn search(arena: std.mem.Allocator, nfa: *const Nfa, input: []const u8) Error!bool {
        return dispatch("regex_search", .{ arena, nfa, input });
    }
};

// ── Reasoning protocol ─────────────────────────────────────────────────────────

pub const reasoning_protocol = struct {
    pub const BARE_THINK_OPENER = abi.BARE_THINK_OPENER;
    pub const BARE_THINK_CLOSER = abi.BARE_THINK_CLOSER;
    pub const MAX_MARKER_BYTES = abi.MAX_MARKER_BYTES;
    pub const MAX_FORCED_TOKENS = abi.MAX_FORCED_TOKENS;
    pub const MAX_TRANSITION_TOKENS = abi.MAX_TRANSITION_TOKENS;
    pub const SuffixRun = abi.SuffixRun;
    pub const empty_suffix = abi.empty_suffix;
    pub const ConstraintSpan = abi.ConstraintSpan;
    pub const payloadByteOffset = abi.payloadByteOffset;
    pub const openerCandidateBytesMatch = abi.openerCandidateBytesMatch;
    pub const Phase = abi.Phase;
    pub const Header = abi.Header;
    pub const Special = abi.Special;
    pub const Protocol = abi.Protocol;
    pub const State = abi.ProtocolState;
    pub const ChoiceOutcome = abi.ChoiceOutcome;

    pub const Delivery = struct {
        proto: *const Protocol,
        header_state: State,
        token_index: u32 = 0,
        raw_bytes: usize = 0,
        consumed_bytes: usize = 0,
        payload_byte: ?usize = null,
        opener_cursor: usize = 0,
        opened: bool,
        pending: [MAX_MARKER_BYTES]u8 = undefined,
        pending_len: usize = 0,
        lead_pending: [reply_lead.leadBytes().len]u8 = undefined,
        lead_len: u8 = 0,
        reasoning_started: bool = false,
        content_started: bool = false,
        held_ws: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,

        pub fn init(proto: *const Protocol) Delivery {
            return abi.bitReinterpret(Delivery, abi.DeliveryData.init(proto));
        }
        pub fn deinit(self: *Delivery, allocator: std.mem.Allocator) void {
            @as(*abi.DeliveryData, @ptrCast(self)).deinit(allocator);
        }
        pub fn noteToken(self: *Delivery, len: usize, span: ?ConstraintSpan) void {
            @as(*abi.DeliveryData, @ptrCast(self)).noteToken(len, span);
        }
        pub fn clearOutput(self: *Delivery) void {
            @as(*abi.DeliveryData, @ptrCast(self)).clearOutput();
        }
        pub fn feed(self: *Delivery, allocator: std.mem.Allocator, bytes: []const u8) !void {
            return dispatch("rp_deliveryFeed", .{ @as(*abi.DeliveryData, @ptrCast(self)), allocator, bytes });
        }
        pub fn finish(self: *Delivery, allocator: std.mem.Allocator) !void {
            return dispatch("rp_deliveryFinish", .{ @as(*abi.DeliveryData, @ptrCast(self)), allocator });
        }
    };

    comptime {
        abi.assertIdenticalLayout(Delivery, abi.DeliveryData);
    }

    pub fn observeChoice(p: *const Protocol, state: *State, token_id: u32, bytes: ?[]const u8) ChoiceOutcome {
        return dispatch("rp_observeChoice", .{ p, state, token_id, bytes });
    }

    pub fn observeProtocolToken(p: *const Protocol, state: *State, id: u32, ordinary: ?[]const u8) ?[]const u8 {
        return dispatch("rp_observeProtocolToken", .{ p, state, id, ordinary });
    }

    pub fn applyChoiceMask(p: *const Protocol, state: *State, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) std.mem.Allocator.Error!u32 {
        return dispatch("rp_applyChoiceMask", .{ p, state, grammar, tb, mask });
    }

    pub fn applyHeaderMask(p: *const Protocol, state: *const State, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) !u32 {
        return dispatch("rp_applyHeaderMask", .{ p, state, grammar, tb, mask });
    }

    pub fn applyReasoningMask(p: *const Protocol, state: *State, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) std.mem.Allocator.Error!usize {
        return dispatch("rp_applyReasoningMask", .{ p, state, grammar, tb, mask });
    }
};

// ── Chat config & templates ────────────────────────────────────────────────────

pub const chat = struct {
    pub const ToolCall = abi.ToolCall;
    pub const ImageDetail = abi.ImageDetail;
    pub const ImageData = abi.ImageData;
    pub const VisionPreproc = abi.VisionPreproc;
    pub const AudioData = abi.AudioData;
    pub const VideoData = abi.VideoData;
    pub const MediaPart = abi.MediaPart;
    pub const PlacedMedia = abi.PlacedMedia;
    pub const Message = abi.Message;
    pub const JoinedText = abi.JoinedText;
    pub const TextJoin = abi.TextJoin;
    pub const ForcedCall = abi.ForcedCall;
    pub const MAX_REQUEST_IMAGES = abi.MAX_REQUEST_IMAGES;
    pub const max_json_nesting = abi.max_json_nesting;
    pub const request_roles = abi.request_roles;
    pub const chat_roles = abi.chat_roles;
    pub const template_roles = abi.template_roles;
    pub const task_names = arch_chat.task_names;
    pub const isTemplateRole = abi.isTemplateRole;
    pub const canonicalRole = abi.canonicalRole;

    pub const ChatConfig = struct {
        chat_template: []const u8,
        bos_token: ?[]const u8,
        eos_token: ?[]const u8,
        add_bos_token: bool,
        allocator: std.mem.Allocator,
        preserve_thinking: ?bool = null,
        image_placeholder: ?[]const u8 = null,
        model_type: ?[]const u8 = null,
        compiled: ?*abi.CompiledOpaque = null,

        pub fn compile(self: *ChatConfig) !void {
            return dispatch("chat_configCompile", .{@as(*abi.ChatConfigData, @ptrCast(self))});
        }

        pub fn dropCompiled(self: *ChatConfig) void {
            dispatch("chat_configDropCompiled", .{@as(*abi.ChatConfigData, @ptrCast(self))});
        }

        pub fn deinit(self: *ChatConfig) void {
            dispatch("chat_configDeinit", .{@as(*abi.ChatConfigData, @ptrCast(self))});
        }
    };

    comptime {
        abi.assertIdenticalLayout(ChatConfig, abi.ChatConfigData);
    }

    pub fn loadChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) !ChatConfig {
        return abi.bitReinterpret(ChatConfig, try dispatch("chat_loadChatConfig", .{ io, allocator, model_dir, model_type }));
    }

    pub fn peekChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) !ChatConfig {
        return abi.bitReinterpret(ChatConfig, try dispatch("chat_peekChatConfig", .{ io, allocator, model_dir, model_type }));
    }

    pub fn formatChat(
        allocator: std.mem.Allocator,
        tok: *const tokenizer.Tokenizer,
        messages: []const Message,
        chat_config: *const ChatConfig,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        effort: ?[]const u8,
        continue_final: bool,
    ) ![]u32 {
        return dispatch("chat_formatChat", .{
            allocator,
            tok.ptr,
            messages,
            @as(*const abi.ChatConfigData, @ptrCast(chat_config)),
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            effort,
            continue_final,
        });
    }

    pub fn renderChatTemplate(
        allocator: std.mem.Allocator,
        messages: []const Message,
        chat_config: *const ChatConfig,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        effort: ?[]const u8,
        continue_final: bool,
    ) ![]const u8 {
        return dispatch("chat_renderChatTemplate", .{
            allocator,
            messages,
            @as(*const abi.ChatConfigData, @ptrCast(chat_config)),
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            effort,
            continue_final,
        });
    }

    pub fn continuationRequested(messages: []const Message) bool {
        return dispatch("chat_continuationRequested", .{messages});
    }

    pub fn answerSeparator(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?[]u8 {
        return dispatch("chat_answerSeparator", .{ allocator, @as(*const abi.ChatConfigData, @ptrCast(chat_config)) });
    }

    pub fn callOpener(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?[]u8 {
        return dispatch("chat_callOpener", .{ allocator, @as(*const abi.ChatConfigData, @ptrCast(chat_config)) });
    }

    pub fn callDialect(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?abi.Dialect {
        return dispatch("chat_callDialect", .{ allocator, @as(*const abi.ChatConfigData, @ptrCast(chat_config)) });
    }

    pub fn forcedCallText(allocator: std.mem.Allocator, chat_config: *const ChatConfig, name: ?[]const u8) !?ForcedCall {
        return dispatch("chat_forcedCallText", .{ allocator, @as(*const abi.ChatConfigData, @ptrCast(chat_config)), name });
    }

    pub fn encodeCallText(allocator: std.mem.Allocator, tok: *const tokenizer.Tokenizer, head: []const u8, name: []const u8, tail: []const u8) ![]u32 {
        return dispatch("chat_encodeCallText", .{ allocator, tok.ptr, head, name, tail });
    }

    pub fn jsonNestingExceeds(body: []const u8, limit: usize) bool {
        return dispatch("chat_jsonNestingExceeds", .{ body, limit });
    }

    pub fn templateConsumesEffort(chat_config: *const ChatConfig) bool {
        return dispatch("chat_templateConsumesEffort", .{@as(*const abi.ChatConfigData, @ptrCast(chat_config))});
    }

    pub fn templateSupportsThinking(chat_config: *const ChatConfig) bool {
        return dispatch("chat_templateSupportsThinking", .{@as(*const abi.ChatConfigData, @ptrCast(chat_config))});
    }

    pub fn templateTakesPreserveThinking(chat_config: *const ChatConfig) bool {
        return dispatch("chat_templateTakesPreserveThinking", .{@as(*const abi.ChatConfigData, @ptrCast(chat_config))});
    }

    pub fn templateThinkOpener(chat_config: *const ChatConfig) ?[]const u8 {
        return dispatch("chat_templateThinkOpener", .{@as(*const abi.ChatConfigData, @ptrCast(chat_config))});
    }

    pub fn orderMessages(model_type: []const u8, messages: []Message) void {
        dispatch("chat_orderMessages", .{ model_type, messages });
    }

    pub fn templateRefusal() []const u8 {
        return dispatch("chat_templateRefusal", .{});
    }

    pub fn roleRefusal() []const u8 {
        return dispatch("chat_roleRefusal", .{});
    }

    pub fn taskRefusal() []const u8 {
        return dispatch("chat_taskRefusal", .{});
    }

    pub fn templateFallbacks() usize {
        return dispatch("chat_templateFallbacks", .{});
    }
};

// ── Reply tags ─────────────────────────────────────────────────────────────────

pub const reply_tags = struct {
    pub const TagAt = abi.TagAt;
    pub const Reading = abi.Reading;
    pub const ThinkTokens = abi.ThinkTokens;
    pub const bracket_open = abi.bracket_open;
    pub const bracket_close = abi.bracket_close;
    pub const withoutLead = reply_lead.withoutLead;

    pub const ReplyDecoder = struct {
        reading: Reading,
        carry: [reply_lead.leadBytes().len - 1]u8 = undefined,
        carry_len: u8 = 0,

        pub fn hasHeld(self: *const ReplyDecoder) bool {
            return self.carry_len > 0;
        }

        pub fn flush(self: *ReplyDecoder) []const u8 {
            const n = self.carry_len;
            self.carry_len = 0;
            return self.carry[0..n];
        }

        pub fn decodeAppend(
            self: *ReplyDecoder,
            allocator: std.mem.Allocator,
            tok: *const tokenizer.Tokenizer,
            id: u32,
            out: *std.ArrayList(u8),
            scratch: *std.ArrayList(u8),
        ) !abi.DecodeAppendSpan {
            return dispatch("replyTags_decoderDecodeAppend", .{ @as(*abi.ReplyDecoderData, @ptrCast(self)), allocator, tok.ptr, id, out, scratch });
        }

        pub fn decodeInto(
            self: *ReplyDecoder,
            allocator: std.mem.Allocator,
            tok: *const tokenizer.Tokenizer,
            token_id: u32,
            out: *std.ArrayList(u8),
        ) ![]const u8 {
            return dispatch("replyTags_decoderDecodeInto", .{ @as(*abi.ReplyDecoderData, @ptrCast(self)), allocator, tok.ptr, token_id, out });
        }

        pub fn decode(self: *ReplyDecoder, allocator: std.mem.Allocator, tok: *const tokenizer.Tokenizer, id: u32) ![]u8 {
            return dispatch("replyTags_decoderDecode", .{ @as(*abi.ReplyDecoderData, @ptrCast(self)), allocator, tok.ptr, id });
        }
    };

    comptime {
        abi.assertIdenticalLayout(ReplyDecoder, abi.ReplyDecoderData);
    }

    pub fn readingOf(tok: *const tokenizer.Tokenizer) Reading {
        return dispatch("replyTags_readingOf", .{tok.ptr});
    }

    pub fn thinkTokens(tok: *const tokenizer.Tokenizer) ?ThinkTokens {
        return dispatch("replyTags_thinkTokens", .{tok.ptr});
    }

    pub fn decodeReply(allocator: std.mem.Allocator, tok: *const tokenizer.Tokenizer, reading: Reading, ids: []const u32) ![]u8 {
        return dispatch("replyTags_decodeReply", .{ allocator, tok.ptr, reading, ids });
    }
};

// ── Think tags ─────────────────────────────────────────────────────────────────

pub const think_tags = struct {
    pub const BARE_THINK_OPENER = abi.BARE_THINK_OPENER;
    pub const BARE_THINK_CLOSER = abi.BARE_THINK_CLOSER;
    pub const opener_followers = abi.opener_followers;
    pub const turn_boundaries = abi.turn_boundaries;
    pub const ThinkTailClass = abi.ThinkTailClass;
    pub const BudgetedReasoning = abi.BudgetedReasoning;

    pub const ThinkSplit = struct {
        reasoning_content: ?[]const u8,
        content: []const u8,
        closed: bool = false,
        reasoning_trimmed: bool = false,

        pub fn reasoningWithoutMarkup(self: ThinkSplit, reading: abi.Reading) ?[]const u8 {
            return dispatch("thinkTags_reasoningWithoutMarkup", .{ abi.bitReinterpret(abi.ThinkSplitData, self), reading });
        }
    };

    comptime {
        abi.assertIdenticalLayout(ThinkSplit, abi.ThinkSplitData);
    }

    pub fn indexOfThinkCloseTag(reading: abi.Reading, text: []const u8, from: usize) ?abi.TagAt {
        return dispatch("thinkTags_indexOfThinkCloseTag", .{ reading, text, from });
    }

    pub fn trimLeakedToolMarkup(reading: abi.Reading, text: []const u8) []const u8 {
        return dispatch("thinkTags_trimLeakedToolMarkup", .{ reading, text });
    }

    pub fn visibleToolPreamble(content: []const u8) []const u8 {
        return dispatch("thinkTags_visibleToolPreamble", .{content});
    }

    pub fn promptTailOpensThink(tail: []const u8) bool {
        return dispatch("thinkTags_promptTailOpensThink", .{tail});
    }

    pub fn promptThinkTailClass(tail: []const u8) ThinkTailClass {
        return dispatch("thinkTags_promptThinkTailClass", .{tail});
    }

    pub fn noThinkTailSuffix(rendered: []const u8, enable_thinking: bool) ?[]const u8 {
        return dispatch("thinkTags_noThinkTailSuffix", .{ rendered, enable_thinking });
    }

    pub fn splitThinkBlock(reading: abi.Reading, text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
        return abi.bitReinterpret(ThinkSplit, dispatch("thinkTags_splitThinkBlock", .{ reading, text, thinking, opened_by_template }));
    }

    pub fn splitThinkBlockKeepingMarkup(reading: abi.Reading, text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
        return abi.bitReinterpret(ThinkSplit, dispatch("thinkTags_splitThinkBlockKeepingMarkup", .{ reading, text, thinking, opened_by_template }));
    }

    pub fn reasoningTokenCount(
        allocator: std.mem.Allocator,
        tok: *const tokenizer.Tokenizer,
        reading: abi.Reading,
        opens_think: bool,
        generated: []const u32,
        delivered_text: []const u8,
    ) !usize {
        return dispatch("thinkTags_reasoningTokenCount", .{ allocator, tok.ptr, reading, opens_think, generated, delivered_text });
    }

    pub fn reasoningWithinBudget(allocator: std.mem.Allocator, tok: *const tokenizer.Tokenizer, reasoning: []const u8, budget: i32) !BudgetedReasoning {
        return dispatch("thinkTags_reasoningWithinBudget", .{ allocator, tok.ptr, reasoning, budget });
    }
};

// ── Tool syntax, calls, progress ───────────────────────────────────────────────

pub const tool_syntax = struct {
    pub const Dialect = abi.Dialect;
    pub const ParsedToolCall = abi.ParsedToolCall;

    pub fn isJsonNumber(s: []const u8) bool {
        return dispatch("toolSyntax_isJsonNumber", .{s});
    }
};

pub const tool_calls = struct {
    pub const ToolChoice = abi.ToolChoice;
    pub const ToolChoiceFault = abi.ToolChoiceFault;

    pub fn parseToolChoice(value: ?std.json.Value) ToolChoice {
        return dispatch("toolCalls_parseToolChoice", .{value});
    }

    pub fn declaredToolNames(arena: std.mem.Allocator, tools_json: []const u8) ![]const []const u8 {
        return dispatch("toolCalls_declaredToolNames", .{ arena, tools_json });
    }

    pub fn validateToolChoice(allocator: std.mem.Allocator, choice: ToolChoice, has_tools: bool, tools_json: ?[]const u8) ToolChoiceFault {
        return dispatch("toolCalls_validateToolChoice", .{ allocator, choice, has_tools, tools_json });
    }
};

pub const tool_progress = struct {
    pub const Opened = abi.ProgressOpened;
    pub const Beat = abi.ProgressBeat;
    pub const BeatAt = abi.ProgressBeatAt;
    pub const Owed = abi.ProgressOwed;
    pub const Policy = abi.ProgressPolicy;
    pub const write_file_heads = abi.write_file_heads;

    pub const Progress = struct {
        opened: ?Opened = null,
        detached: bool = false,

        pub fn deinit(self: *Progress, allocator: std.mem.Allocator) void {
            if (self.opened) |o| {
                allocator.free(o.id);
                allocator.free(o.name);
            }
            self.opened = null;
        }

        pub fn beatAt(self: *Progress, allocator: std.mem.Allocator, io: std.Io, text: []const u8, origin: abi.ReplyOrigin, tools_json: ?[]const u8, policy: Policy) !?BeatAt {
            return dispatch("toolProgress_beatAt", .{ @as(*abi.Progress, @ptrCast(self)), allocator, io, text, origin, tools_json, policy });
        }

        pub fn beat(self: *Progress, allocator: std.mem.Allocator, io: std.Io, text: []const u8, origin: abi.ReplyOrigin, tools_json: ?[]const u8, policy: Policy) !?Beat {
            return dispatch("toolProgress_beat", .{ @as(*abi.Progress, @ptrCast(self)), allocator, io, text, origin, tools_json, policy });
        }

        pub fn settle(self: *Progress, first: ?abi.ParsedToolCall) void {
            const o = self.opened orelse return;
            self.detached = if (first) |f| !std.mem.eql(u8, o.name, f.name) else true;
        }

        pub fn at(self: *const Progress, index: usize) usize {
            return index + @intFromBool(self.detached);
        }

        pub fn owed(self: *const Progress, index: usize) Owed {
            return if (self.opened != null and !self.detached and index == 0) .arguments else .whole;
        }

        pub fn cut(self: *const Progress) ?Opened {
            const o = self.opened orelse return null;
            return if (self.detached) o else null;
        }

        pub fn cutEnding(self: *const Progress) ?[]const u8 {
            _ = self;
            return null;
        }
    };

    comptime {
        abi.assertIdenticalLayout(Progress, abi.Progress);
    }

    pub fn chatBeat(allocator: std.mem.Allocator, progress: *const Progress, b: Beat) ![]u8 {
        return dispatch("toolProgress_chatBeat", .{ allocator, @as(*const abi.Progress, @ptrCast(progress)), b });
    }

    pub fn chatEnd(allocator: std.mem.Allocator, io: std.Io, progress: *const Progress, index: usize, call_item: abi.ParsedToolCall) ![]u8 {
        return dispatch("toolProgress_chatEnd", .{ allocator, io, @as(*const abi.Progress, @ptrCast(progress)), index, call_item });
    }
};

// ── Reply & ReplyStream ────────────────────────────────────────────────────────

pub const reply = struct {
    pub const thought_continued = abi.thought_continued;
    pub const thought_loop = abi.thought_loop;
    pub const timeout_details = abi.timeout_details;
    pub const thought_timeout = abi.thought_timeout;
    pub const tool_call_cut = abi.tool_call_cut;
    pub const ThoughtKept = abi.ThoughtKept;
    pub const Origin = abi.ReplyOrigin;
    pub const Declined = abi.ReplyDeclined;
    pub const ToolReply = abi.ToolReply;
    pub const Generated = abi.ReplyGenerated;
    pub const Ask = abi.ReplyAsk;
    pub const Settled = abi.ReplySettled;
    pub const toolCallFinishReason = abi.toolCallFinishReason;
    pub const shouldParseToolCalls = abi.shouldParseToolCalls;
    pub const thoughtDetailsJson = abi.thoughtDetailsJson;
    pub const thoughtDetailsField = abi.thoughtDetailsField;

    pub fn setToolAutocorrect(enabled: bool) void {
        dispatch("reply_setToolAutocorrect", .{enabled});
    }

    pub fn getToolAutocorrect() bool {
        return dispatch("reply_getToolAutocorrect", .{});
    }

    pub fn soleThought(allocator: std.mem.Allocator, text: []const u8, ask: Ask) !?[]u8 {
        return dispatch("reply_soleThought", .{ allocator, text, ask });
    }

    pub fn malformedToolOnly(allocator: std.mem.Allocator, text: []const u8, ask: Ask) !bool {
        return dispatch("reply_malformedToolOnly", .{ allocator, text, ask });
    }

    pub fn declinedObject(allocator: std.mem.Allocator, d: Declined) ![]u8 {
        return dispatch("reply_declinedObject", .{ allocator, d });
    }

    pub fn detailsField(allocator: std.mem.Allocator, comptime key: []const u8, declined: ?Declined, otherwise: []const u8) ![]u8 {
        const d = declined orelse return allocator.dupe(u8, otherwise);
        const object = try declinedObject(allocator, d);
        defer allocator.free(object);
        return std.fmt.allocPrint(allocator, ",\"" ++ key ++ "\":{s}", .{object});
    }

    pub fn toolReply(allocator: std.mem.Allocator, text: []const u8, tools_json: ?[]const u8, allow_parallel: bool, origin: Origin) !?ToolReply {
        return dispatch("reply_toolReply", .{ allocator, text, tools_json, allow_parallel, origin });
    }

    pub fn preambleOf(origin: Origin, text: []const u8, content: []const u8, calls: []const abi.ParsedToolCall) []const u8 {
        return dispatch("reply_preambleOf", .{ origin, text, content, calls });
    }

    pub fn settle(allocator: std.mem.Allocator, gen: Generated, ask: Ask) !Settled {
        return dispatch("reply_settle", .{ allocator, gen, ask });
    }

    pub fn parseToolCallsForRequest(allocator: std.mem.Allocator, text: []const u8, tools_json: ?[]const u8, allow_parallel: bool, origin: Origin) !?[]abi.ParsedToolCall {
        return dispatch("reply_parseToolCallsForRequest", .{ allocator, text, tools_json, allow_parallel, origin });
    }
};

pub const reply_stream = struct {
    pub const ToolBeat = abi.StreamToolBeat;
    pub const Event = abi.StreamEvent;
    pub const Config = abi.StreamConfig;
    pub const GatedSettlement = abi.GatedSettlement;

    pub const ReplyStream = struct {
        ptr: *abi.ReplyStreamOpaque,

        pub fn init(allocator: std.mem.Allocator, config: Config) !ReplyStream {
            return .{ .ptr = try dispatch("replyStream_create", .{ allocator, config }) };
        }

        pub fn deinit(self: *ReplyStream, allocator: std.mem.Allocator) void {
            dispatch("replyStream_destroy", .{ self.ptr, allocator });
        }

        pub fn armsWait(self: *const ReplyStream) bool {
            return dispatch("replyStream_armsWait", .{self.ptr});
        }

        pub fn noteToken(self: *ReplyStream, raw_len: usize, span: ?abi.ConstraintSpan) void {
            dispatch("replyStream_noteToken", .{ self.ptr, raw_len, span });
        }

        pub fn pushChunk(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const tokenizer.Tokenizer, token_text: []const u8, reply_over: bool) ![]const Event {
            return dispatch("replyStream_pushChunk", .{ self.ptr, allocator, tokenizer.Tokenizer.toOpaqueConstOpt(tok), token_text, reply_over });
        }

        pub fn onKeepalive(self: *ReplyStream, allocator: std.mem.Allocator, io: std.Io, tok: ?*const tokenizer.Tokenizer) ![]const Event {
            return dispatch("replyStream_onKeepalive", .{ self.ptr, allocator, io, tokenizer.Tokenizer.toOpaqueConstOpt(tok) });
        }

        pub fn drainTail(self: *ReplyStream, allocator: std.mem.Allocator, tok: ?*const tokenizer.Tokenizer) ![]const Event {
            return dispatch("replyStream_drainTail", .{ self.ptr, allocator, tokenizer.Tokenizer.toOpaqueConstOpt(tok) });
        }

        pub fn settleGated(
            self: *ReplyStream,
            allocator: std.mem.Allocator,
            tok: ?*const tokenizer.Tokenizer,
            stop_matched: ?[]const u8,
            finish_reason: []const u8,
            finish_details: ?[]const u8,
        ) !GatedSettlement {
            return dispatch("replyStream_settleGated", .{ self.ptr, allocator, tokenizer.Tokenizer.toOpaqueConstOpt(tok), stop_matched, finish_reason, finish_details });
        }

        pub fn toolStream(self: *ReplyStream) *tool_progress.Progress {
            return @ptrCast(dispatch("replyStream_toolStream", .{self.ptr}));
        }

        pub fn toolStreamConst(self: *const ReplyStream) *const tool_progress.Progress {
            return @ptrCast(dispatch("replyStream_toolStreamConst", .{self.ptr}));
        }

        pub fn rawText(self: *const ReplyStream) []const u8 {
            return dispatch("replyStream_rawText", .{self.ptr});
        }

        pub fn deliveredReasoning(self: *const ReplyStream) []const u8 {
            return dispatch("replyStream_deliveredReasoning", .{self.ptr});
        }

        pub fn gatedStream(self: *const ReplyStream) bool {
            return dispatch("replyStream_gatedStream", .{self.ptr});
        }

        pub fn deliveryPayloadByte(self: *const ReplyStream) ?usize {
            return dispatch("replyStream_deliveryPayloadByte", .{self.ptr});
        }

        pub fn cfg(self: *const ReplyStream) Config {
            return dispatch("replyStream_cfg", .{self.ptr});
        }
    };
};

// ── Stop sequences ─────────────────────────────────────────────────────────────

pub const stop_sequences = struct {
    pub const max_stops = abi.max_stops;
    pub const Hit = abi.StopHit;
    pub const Source = abi.StopSource;
    pub const Cut = abi.StopCut;

    pub const Gate = struct {
        stops: []const []const u8,
        held: std.ArrayList(u8) = .empty,
        carry: [3]u8 = undefined,
        carry_len: u8 = 0,
        matched: ?[]const u8 = null,
        released: usize = 0,

        pub fn deinit(self: *Gate, allocator: std.mem.Allocator) void {
            self.held.deinit(allocator);
        }

        pub fn hasHeld(self: *const Gate) bool {
            return self.held.items.len > 0 or self.carry_len > 0;
        }

        pub fn pushInto(self: *Gate, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
            return dispatch("stopSeq_gatePushInto", .{ @as(*abi.StopGateData, @ptrCast(self)), allocator, text, out });
        }

        pub fn push(self: *Gate, allocator: std.mem.Allocator, text: []const u8) ![]u8 {
            return dispatch("stopSeq_gatePush", .{ @as(*abi.StopGateData, @ptrCast(self)), allocator, text });
        }

        pub fn finish(self: *Gate, allocator: std.mem.Allocator) ![]u8 {
            return dispatch("stopSeq_gateFinish", .{ @as(*abi.StopGateData, @ptrCast(self)), allocator });
        }

        pub fn finishWithInto(self: *Gate, allocator: std.mem.Allocator, extra: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
            return dispatch("stopSeq_gateFinishWithInto", .{ @as(*abi.StopGateData, @ptrCast(self)), allocator, extra, out });
        }

        pub fn finishWith(self: *Gate, allocator: std.mem.Allocator, extra: []const u8) ![]u8 {
            return dispatch("stopSeq_gateFinishWith", .{ @as(*abi.StopGateData, @ptrCast(self)), allocator, extra });
        }
    };

    comptime {
        abi.assertIdenticalLayout(Gate, abi.StopGateData);
    }

    pub fn valid(v: std.json.Value) bool {
        return dispatch("stopSeq_valid", .{v});
    }

    pub fn append(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8), v: ?std.json.Value) !void {
        return dispatch("stopSeq_append", .{ allocator, list, v });
    }

    pub fn earliest(text: []const u8, stops: []const []const u8) ?Hit {
        return dispatch("stopSeq_earliest", .{ text, stops });
    }
};
