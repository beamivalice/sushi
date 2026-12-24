//! Cross-unit C-ABI client for `text_chat.o` (`src/text_chat_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY pure type-only leaves (`std`, `text/tokenizer_types.zig`,
//! `text_chat_abi.zig`, `prefix_policy.zig`, `unit_call.zig`) — NEVER any `template/*`,
//! `text/tokenizer.zig`, `text/json_grammar.zig`, `text/token_mask.zig`, `chat.zig`,
//! `tool_calls/*`, `reply*.zig`, or `<arch>_chat.zig`.
//! Every signature in `Sigs` is comptime-checked against `text_chat_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const tokenizer_types = @import("text/tokenizer_types.zig");
const abi = @import("text_chat_abi.zig");
const unit_call = @import("unit_call.zig");

pub const Sigs = struct {
    // ── Tokenizer lifecycle & methods ──────────────────────────────────────────
    pub const tokenizer_load = fn (std.Io, std.mem.Allocator, []const u8) anyerror!*abi.TokenizerOpaque;
    pub const tokenizer_loadAny = fn (std.Io, std.mem.Allocator, []const u8) anyerror!*abi.TokenizerOpaque;
    pub const tokenizer_parseContent = fn (std.Io, std.mem.Allocator, []const u8) anyerror!*abi.TokenizerOpaque;
    pub const tokenizer_initEmpty = fn (std.mem.Allocator) anyerror!*abi.TokenizerOpaque;
    pub const tokenizer_byteForTests = fn (std.mem.Allocator, std.mem.Allocator, []const []const u8) anyerror!*abi.TokenizerOpaque;
    pub const tokenizer_packForTests = fn (std.mem.Allocator, std.mem.Allocator, []const u8) anyerror!abi.PackTokenizerRaw;
    pub const tokenizer_deinit = fn (*abi.TokenizerOpaque) void;
    pub const tokenizer_deinitTest = fn (*abi.TokenizerOpaque) void;
    pub const tokenizer_aliasOpensourceTags = fn (*abi.TokenizerOpaque) anyerror!void;
    pub const tokenizer_encode = fn (*const abi.TokenizerOpaque, std.mem.Allocator, []const u8) anyerror![]u32;
    pub const tokenizer_encodeRequest = fn (*const abi.TokenizerOpaque, std.mem.Allocator, []const u8) anyerror![]u32;
    pub const tokenizer_decode = fn (*const abi.TokenizerOpaque, std.mem.Allocator, []const u32) anyerror![]u8;
    pub const tokenizer_decodeAppend = fn (*const abi.TokenizerOpaque, std.mem.Allocator, u32, *std.ArrayList(u8)) anyerror!void;
    pub const tokenizer_decodeTokenForLogprobs = fn (*const abi.TokenizerOpaque, std.mem.Allocator, u32) anyerror![]u8;
    pub const tokenizer_utf8ReplaceAlloc = fn (std.mem.Allocator, []const u8) anyerror![]u8;
    pub const tokenizer_specialTokenId = fn (*const abi.TokenizerOpaque, []const u8) ?u32;
    pub const tokenizer_definedVocabSize = fn (*const abi.TokenizerOpaque) usize;
    pub const tokenizer_isAddedId = fn (*const abi.TokenizerOpaque, u32) bool;
    pub const tokenizer_tokenHasNewline = fn (*const abi.TokenizerOpaque, u32) bool;
    pub const tokenizer_flaggedSpecials = fn (*const abi.TokenizerOpaque) []const abi.FlaggedSpecial;
    pub const tokenizer_reservedIds = fn (*const abi.TokenizerOpaque) []const u32;
    pub const tokenizer_spellDecodeInto = fn (*const abi.TokenizerOpaque, std.mem.Allocator, []const u32, *std.ArrayList(u8)) anyerror!void;
    pub const tokenizer_clearCaches = fn (*abi.TokenizerOpaque) void;
    pub const tokenizer_promptTokCacheStats = fn (*const abi.TokenizerOpaque) ?abi.PromptTokStats;
    pub const tokenizer_enableSegmentCache = fn (*abi.TokenizerOpaque, usize) anyerror!void;
    pub const tokenizer_enablePromptTokCache = fn (*abi.TokenizerOpaque, usize) anyerror!void;
    pub const tokenizer_segmentCachePut = fn (*abi.TokenizerOpaque, []const u8, []const u32) anyerror!void;
    pub const tokenizer_segmentCacheBytes = fn (*const abi.TokenizerOpaque) usize;
    pub const tokenizer_promptTokCachePut = fn (*abi.TokenizerOpaque, u64, []const u8, []const u32) anyerror!void;
    pub const tokenizer_promptTokCacheBytes = fn (*const abi.TokenizerOpaque) usize;
    pub const tokenizer_vocabCount = fn (*const abi.TokenizerOpaque) usize;
    pub const tokenizer_specialCount = fn (*const abi.TokenizerOpaque) usize;
    pub const tokenizer_byteToUnicode = fn (*const abi.TokenizerOpaque, u8) u21;
    pub const tokenizer_bindChatConfig = fn (*abi.TokenizerOpaque, *const abi.ChatConfigData, []const u32, []const u32) anyerror!void;
    pub const tokenizer_addTestToken = fn (*abi.TokenizerOpaque, u32, []const u8) anyerror!void;
    pub const tokenizer_addTestIdToToken = fn (*abi.TokenizerOpaque, u32, []const u8) anyerror!void;
    pub const tokenizer_addTestSpecial = fn (*abi.TokenizerOpaque, []const u8, u32) anyerror!void;
    pub const tokenizer_addTestMerge = fn (*abi.TokenizerOpaque, []const u8, []const u8, u32) anyerror!void;
    pub const tokenizer_setTestFlaggedSpecials = fn (*abi.TokenizerOpaque, []const abi.FlaggedSpecial) void;
    pub const tokenizer_indexSpecials = fn (*abi.TokenizerOpaque) anyerror!void;

    // ── TokenizeCache ──────────────────────────────────────────────────────────
    pub const tokenizeCache_create = fn (std.mem.Allocator, u32) anyerror!*abi.TokenizeCacheOpaque;
    pub const tokenizeCache_createWithBudget = fn (std.mem.Allocator, u32, usize, usize) anyerror!*abi.TokenizeCacheOpaque;
    pub const tokenizeCache_destroy = fn (*abi.TokenizeCacheOpaque) void;
    pub const tokenizeCache_get = fn (*abi.TokenizeCacheOpaque, std.Io, abi.TokenizeCacheKey, std.mem.Allocator) anyerror!?[]u32;
    pub const tokenizeCache_put = fn (*abi.TokenizeCacheOpaque, std.Io, abi.TokenizeCacheKey, []const u32) anyerror!void;
    pub const tokenizeCache_entryCount = fn (*const abi.TokenizeCacheOpaque) usize;
    pub const tokenizeCache_counter = fn (*const abi.TokenizeCacheOpaque) u64;
    pub const tokenizeCache_entryMeta = fn (*const abi.TokenizeCacheOpaque, usize) abi.TokenizeCacheEntryMeta;
    pub const tokenizeCache_maxKeyBytes = fn (*const abi.TokenizeCacheOpaque) usize;
    pub const tokenizeCache_keyFor = fn (std.mem.Allocator, []const abi.Message, ?[]const u8, ?[]const u8, bool, ?[]const u8, bool, ?bool) anyerror!abi.TokenizeCacheKey;
    pub const tokenizeCache_keyForCapped = fn (std.mem.Allocator, []const abi.Message, ?[]const u8, ?[]const u8, bool, ?[]const u8, bool, ?bool, usize) anyerror!?abi.TokenizeCacheKey;

    // ── TokenBytes, JsonSchema, JsonGrammar, SchemaConstraint, RowGrammar ──────
    pub const tokenBytes_build = fn (std.mem.Allocator, *const abi.TokenizerOpaque) anyerror!*abi.TokenBytesOpaque;
    pub const tokenBytes_init = fn (std.mem.Allocator, []const ?[]const u8, ?u32) anyerror!*abi.TokenBytesOpaque;
    pub const tokenBytes_destroy = fn (*abi.TokenBytesOpaque) void;
    pub const tokenBytes_bytesSlice = fn (*const abi.TokenBytesOpaque) []const ?[]const u8;
    pub const tokenBytes_eosId = fn (*const abi.TokenBytesOpaque) ?u32;
    pub const tokenMask_buildMask = fn (*abi.GrammarOpaque, *const abi.TokenBytesOpaque, []bool) abi.MaskResult;
    pub const jsonSchema_validateExplained = fn (std.mem.Allocator, std.json.Value, ?*abi.SchemaDetail) anyerror!?[]u8;
    pub const schemaConstraint_initWithVocab = fn (std.mem.Allocator, std.json.Value, *const abi.TokenBytesOpaque, usize) anyerror!abi.SchemaConstraintInitOut;
    pub const schemaConstraint_deinit = fn (*abi.SchemaConstraintOpaque) void;
    pub const grammar_acceptByte = fn (*abi.GrammarOpaque, u8) bool;
    pub const grammar_isComplete = fn (*const abi.GrammarOpaque) bool;
    pub const grammar_isDead = fn (*const abi.GrammarOpaque) bool;
    pub const grammar_setDead = fn (*abi.GrammarOpaque) void;
    pub const grammar_allowedByteCount = fn (*const abi.GrammarOpaque) u32;
    pub const rowGrammar_advance = fn (abi.RowGrammarView, u32) abi.RowGrammarError!abi.RowGrammarAdvance;
    pub const rowGrammar_maskFor = fn (abi.RowGrammarView, []bool) abi.RowGrammarError!abi.RowGrammarMask;
    pub const rowGrammar_plan = fn (abi.RowGrammarView, u32, []const u32, []bool, usize) abi.RowGrammarError!abi.RowGrammarPlanned;

    // ── ScriptBan & Regex ──────────────────────────────────────────────────────
    pub const scriptBan_collectIds = fn (std.mem.Allocator, *const abi.TokenizerOpaque, abi.Script, []const u32) anyerror![]u32;
    pub const regex_compile = fn (std.mem.Allocator, []const u8) abi.RegexError!*const abi.RegexNfaOpaque;
    pub const regex_search = fn (std.mem.Allocator, *const abi.RegexNfaOpaque, []const u8) abi.RegexError!bool;

    // ── Reasoning protocol ─────────────────────────────────────────────────────
    pub const rp_observeChoice = fn (*const abi.Protocol, *abi.ProtocolState, u32, ?[]const u8) abi.ChoiceOutcome;
    pub const rp_observeProtocolToken = fn (*const abi.Protocol, *abi.ProtocolState, u32, ?[]const u8) ?[]const u8;
    pub const rp_applyChoiceMask = fn (*const abi.Protocol, *abi.ProtocolState, *abi.GrammarOpaque, *const abi.TokenBytesOpaque, []bool) std.mem.Allocator.Error!u32;
    pub const rp_applyHeaderMask = fn (*const abi.Protocol, *const abi.ProtocolState, *abi.GrammarOpaque, *const abi.TokenBytesOpaque, []bool) anyerror!u32;
    pub const rp_applyReasoningMask = fn (*const abi.Protocol, *abi.ProtocolState, *abi.GrammarOpaque, *const abi.TokenBytesOpaque, []bool) std.mem.Allocator.Error!usize;
    pub const rp_deliveryFeed = fn (*abi.DeliveryData, std.mem.Allocator, []const u8) anyerror!void;
    pub const rp_deliveryFinish = fn (*abi.DeliveryData, std.mem.Allocator) anyerror!void;

    // ── Chat config & templates ────────────────────────────────────────────────
    pub const chat_loadChatConfig = fn (std.Io, std.mem.Allocator, []const u8, ?[]const u8) anyerror!abi.ChatConfigData;
    pub const chat_peekChatConfig = fn (std.Io, std.mem.Allocator, []const u8, ?[]const u8) anyerror!abi.ChatConfigData;
    pub const chat_configCompile = fn (*abi.ChatConfigData) anyerror!void;
    pub const chat_configDropCompiled = fn (*abi.ChatConfigData) void;
    pub const chat_configDeinit = fn (*abi.ChatConfigData) void;
    pub const chat_formatChat = fn (std.mem.Allocator, *const abi.TokenizerOpaque, []const abi.Message, *const abi.ChatConfigData, ?[]const u8, ?[]const u8, bool, ?[]const u8, bool) anyerror![]u32;
    pub const chat_renderChatTemplate = fn (std.mem.Allocator, []const abi.Message, *const abi.ChatConfigData, ?[]const u8, ?[]const u8, bool, ?[]const u8, bool) anyerror![]const u8;
    pub const chat_continuationRequested = fn ([]const abi.Message) bool;
    pub const chat_answerSeparator = fn (std.mem.Allocator, *const abi.ChatConfigData) anyerror!?[]u8;
    pub const chat_callOpener = fn (std.mem.Allocator, *const abi.ChatConfigData) anyerror!?[]u8;
    pub const chat_callDialect = fn (std.mem.Allocator, *const abi.ChatConfigData) anyerror!?abi.Dialect;
    pub const chat_forcedCallText = fn (std.mem.Allocator, *const abi.ChatConfigData, ?[]const u8) anyerror!?abi.ForcedCall;
    pub const chat_encodeCallText = fn (std.mem.Allocator, *const abi.TokenizerOpaque, []const u8, []const u8, []const u8) anyerror![]u32;
    pub const chat_jsonNestingExceeds = fn ([]const u8, usize) bool;
    pub const chat_templateConsumesEffort = fn (*const abi.ChatConfigData) bool;
    pub const chat_templateSupportsThinking = fn (*const abi.ChatConfigData) bool;
    pub const chat_templateTakesPreserveThinking = fn (*const abi.ChatConfigData) bool;
    pub const chat_templateThinkOpener = fn (*const abi.ChatConfigData) ?[]const u8;
    pub const chat_orderMessages = fn ([]const u8, []abi.Message) void;
    pub const chat_templateRefusal = fn () []const u8;
    pub const chat_roleRefusal = fn () []const u8;
    pub const chat_taskRefusal = fn () []const u8;
    pub const chat_templateFallbacks = fn () usize;

    // ── Reply tags ─────────────────────────────────────────────────────────────
    pub const replyTags_readingOf = fn (*const abi.TokenizerOpaque) abi.Reading;
    pub const replyTags_thinkTokens = fn (*const abi.TokenizerOpaque) ?abi.ThinkTokens;
    pub const replyTags_decodeReply = fn (std.mem.Allocator, *const abi.TokenizerOpaque, abi.Reading, []const u32) anyerror![]u8;
    pub const replyTags_decoderDecodeAppend = fn (*abi.ReplyDecoderData, std.mem.Allocator, *const abi.TokenizerOpaque, u32, *std.ArrayList(u8), *std.ArrayList(u8)) anyerror!abi.DecodeAppendSpan;
    pub const replyTags_decoderDecodeInto = fn (*abi.ReplyDecoderData, std.mem.Allocator, *const abi.TokenizerOpaque, u32, *std.ArrayList(u8)) anyerror![]const u8;
    pub const replyTags_decoderDecode = fn (*abi.ReplyDecoderData, std.mem.Allocator, *const abi.TokenizerOpaque, u32) anyerror![]u8;

    // ── Think tags ─────────────────────────────────────────────────────────────
    pub const thinkTags_indexOfThinkCloseTag = fn (abi.Reading, []const u8, usize) ?abi.TagAt;
    pub const thinkTags_trimLeakedToolMarkup = fn (abi.Reading, []const u8) []const u8;
    pub const thinkTags_visibleToolPreamble = fn ([]const u8) []const u8;
    pub const thinkTags_promptTailOpensThink = fn ([]const u8) bool;
    pub const thinkTags_promptThinkTailClass = fn ([]const u8) abi.ThinkTailClass;
    pub const thinkTags_noThinkTailSuffix = fn ([]const u8, bool) ?[]const u8;
    pub const thinkTags_splitThinkBlock = fn (abi.Reading, []const u8, bool, bool) abi.ThinkSplitData;
    pub const thinkTags_splitThinkBlockKeepingMarkup = fn (abi.Reading, []const u8, bool, bool) abi.ThinkSplitData;
    pub const thinkTags_reasoningTokenCount = fn (std.mem.Allocator, *const abi.TokenizerOpaque, abi.Reading, bool, []const u32, []const u8) anyerror!usize;
    pub const thinkTags_reasoningWithinBudget = fn (std.mem.Allocator, *const abi.TokenizerOpaque, []const u8, i32) anyerror!abi.BudgetedReasoning;
    pub const thinkTags_reasoningWithoutMarkup = fn (abi.ThinkSplitData, abi.Reading) ?[]const u8;

    // ── Tool syntax, calls, progress ───────────────────────────────────────────
    pub const toolSyntax_isJsonNumber = fn ([]const u8) bool;
    pub const toolCalls_parseToolChoice = fn (?std.json.Value) abi.ToolChoice;
    pub const toolCalls_declaredToolNames = fn (std.mem.Allocator, []const u8) anyerror![]const []const u8;
    pub const toolCalls_validateToolChoice = fn (std.mem.Allocator, abi.ToolChoice, bool, ?[]const u8) abi.ToolChoiceFault;
    pub const toolProgress_beatAt = fn (*abi.Progress, std.mem.Allocator, std.Io, []const u8, abi.ReplyOrigin, ?[]const u8, abi.ProgressPolicy) anyerror!?abi.ProgressBeatAt;
    pub const toolProgress_beat = fn (*abi.Progress, std.mem.Allocator, std.Io, []const u8, abi.ReplyOrigin, ?[]const u8, abi.ProgressPolicy) anyerror!?abi.ProgressBeat;
    pub const toolProgress_chatBeat = fn (std.mem.Allocator, *const abi.Progress, abi.ProgressBeat) anyerror![]u8;
    pub const toolProgress_chatEnd = fn (std.mem.Allocator, std.Io, *const abi.Progress, usize, abi.ParsedToolCall) anyerror![]u8;

    // ── Reply & ReplyStream ────────────────────────────────────────────────────
    pub const reply_setToolAutocorrect = fn (bool) void;
    pub const reply_getToolAutocorrect = fn () bool;
    pub const reply_soleThought = fn (std.mem.Allocator, []const u8, abi.ReplyAsk) anyerror!?[]u8;
    pub const reply_malformedToolOnly = fn (std.mem.Allocator, []const u8, abi.ReplyAsk) anyerror!bool;
    pub const reply_declinedObject = fn (std.mem.Allocator, abi.ReplyDeclined) anyerror![]u8;
    pub const reply_toolReply = fn (std.mem.Allocator, []const u8, ?[]const u8, bool, abi.ReplyOrigin) anyerror!?abi.ToolReply;
    pub const reply_preambleOf = fn (abi.ReplyOrigin, []const u8, []const u8, []const abi.ParsedToolCall) []const u8;
    pub const reply_settle = fn (std.mem.Allocator, abi.ReplyGenerated, abi.ReplyAsk) anyerror!abi.ReplySettled;
    pub const reply_parseToolCallsForRequest = fn (std.mem.Allocator, []const u8, ?[]const u8, bool, abi.ReplyOrigin) anyerror!?[]abi.ParsedToolCall;

    pub const replyStream_create = fn (std.mem.Allocator, abi.StreamConfig) anyerror!*abi.ReplyStreamOpaque;
    pub const replyStream_destroy = fn (*abi.ReplyStreamOpaque, std.mem.Allocator) void;
    pub const replyStream_armsWait = fn (*const abi.ReplyStreamOpaque) bool;
    pub const replyStream_noteToken = fn (*abi.ReplyStreamOpaque, usize, ?abi.ConstraintSpan) void;
    pub const replyStream_pushChunk = fn (*abi.ReplyStreamOpaque, std.mem.Allocator, ?*const abi.TokenizerOpaque, []const u8, bool) anyerror![]const abi.StreamEvent;
    pub const replyStream_onKeepalive = fn (*abi.ReplyStreamOpaque, std.mem.Allocator, std.Io, ?*const abi.TokenizerOpaque) anyerror![]const abi.StreamEvent;
    pub const replyStream_drainTail = fn (*abi.ReplyStreamOpaque, std.mem.Allocator, ?*const abi.TokenizerOpaque) anyerror![]const abi.StreamEvent;
    pub const replyStream_settleGated = fn (*abi.ReplyStreamOpaque, std.mem.Allocator, ?*const abi.TokenizerOpaque, ?[]const u8, []const u8, ?[]const u8) anyerror!abi.GatedSettlement;
    pub const replyStream_toolStream = fn (*abi.ReplyStreamOpaque) *abi.Progress;
    pub const replyStream_toolStreamConst = fn (*const abi.ReplyStreamOpaque) *const abi.Progress;
    pub const replyStream_rawText = fn (*const abi.ReplyStreamOpaque) []const u8;
    pub const replyStream_deliveredReasoning = fn (*const abi.ReplyStreamOpaque) []const u8;
    pub const replyStream_gatedStream = fn (*const abi.ReplyStreamOpaque) bool;
    pub const replyStream_deliveryPayloadByte = fn (*const abi.ReplyStreamOpaque) ?usize;
    pub const replyStream_cfg = fn (*const abi.ReplyStreamOpaque) abi.StreamConfig;

    // ── Stop sequences ─────────────────────────────────────────────────────────
    pub const stopSeq_valid = fn (std.json.Value) bool;
    pub const stopSeq_append = fn (std.mem.Allocator, *std.ArrayList([]const u8), ?std.json.Value) anyerror!void;
    pub const stopSeq_earliest = fn ([]const u8, []const []const u8) ?abi.StopHit;
    pub const stopSeq_gatePushInto = fn (*abi.StopGateData, std.mem.Allocator, []const u8, *std.ArrayList(u8)) anyerror![]const u8;
    pub const stopSeq_gatePush = fn (*abi.StopGateData, std.mem.Allocator, []const u8) anyerror![]u8;
    pub const stopSeq_gateFinish = fn (*abi.StopGateData, std.mem.Allocator) anyerror![]u8;
    pub const stopSeq_gateFinishWithInto = fn (*abi.StopGateData, std.mem.Allocator, []const u8, *std.ArrayList(u8)) anyerror![]const u8;
    pub const stopSeq_gateFinishWith = fn (*abi.StopGateData, std.mem.Allocator, []const u8) anyerror![]u8;
};

pub inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_text_chat_" ++ name, @field(Sigs, name), args);
}

comptime {
    _ = tokenizer_types;
}
