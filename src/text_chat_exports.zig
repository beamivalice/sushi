//! Pure-CPU Text, Template, Tokenizer, Grammar, Tool-Call, and Chat C-ABI exports
//! (`sushi_text_chat_*`) compiled exclusively inside `text_chat.o` (`src/text_chat_unit.zig`)
//! (and monolithic/test roots via `text_chat_backend.zig`).
//!
//! Every exported signature is comptime-checked against `text_chat_call.Sigs`, and every shared
//! value-type layout is comptime-checked field-for-field via `text_chat_abi.assertIdenticalLayout`.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const tokenizer_types = @import("text/tokenizer_types.zig");
const abi = @import("text_chat_abi.zig");
const tc_call = @import("text_chat_call.zig");

const real_tok = @import("text/tokenizer.zig");
const real_tcache = @import("text/tokenize_cache.zig");
const real_seg_cache = @import("text/segment_cache.zig");
const real_pt_cache = @import("text/prompt_tok_cache.zig");
const real_tmask = @import("text/token_mask.zig");
const real_jschema = @import("text/json_schema.zig");
const real_jgram = @import("text/json_grammar.zig");
const real_dc = @import("text/decode_constraints.zig");
const real_rg = @import("text/row_grammar.zig");
const real_sban = @import("text/script_ban.zig");
const real_regex = @import("text/regex.zig");
const real_rp = @import("reasoning_protocol.zig");
const real_chat = @import("chat.zig");
const real_rtags = @import("reply_tags.zig");
const real_ttags = @import("think_tags.zig");
const real_tsyn = @import("tool_syntax.zig");
const real_tcalls = @import("tool_calls.zig");
const real_tprog = @import("tool_progress.zig");
const real_reply = @import("reply.zig");
const real_rstream = @import("reply_stream.zig");
const real_stops = @import("stop_sequences.zig");

comptime {
    abi.assertIdenticalLayout(abi.ChatConfigData, real_chat.ChatConfig);
    abi.assertIdenticalLayout(abi.ReplyDecoderData, real_rtags.ReplyDecoder);
    abi.assertIdenticalLayout(abi.ThinkSplitData, real_ttags.ThinkSplit);
    abi.assertIdenticalLayout(abi.StopGateData, real_stops.Gate);
    abi.assertIdenticalLayout(abi.DeliveryData, real_rp.Delivery);
    abi.assertIdenticalLayout(abi.Progress, real_tprog.Progress);
    abi.assertIdenticalLayout(abi.TokenizeCacheKey, real_tcache.TokenizeCache.Key);
    if (real_seg_cache.default_budget != tokenizer_types.DEFAULT_SEGMENT_CACHE_BUDGET) {
        @compileError("DEFAULT_SEGMENT_CACHE_BUDGET mismatch");
    }
    if (real_pt_cache.DEFAULT_MAX_TOTAL_BYTES != tokenizer_types.DEFAULT_PROMPT_TOK_CACHE_BYTES) {
        @compileError("DEFAULT_PROMPT_TOK_CACHE_BYTES mismatch");
    }
}

const BoxedTokenBytes = struct {
    gpa: std.mem.Allocator,
    tb: real_tmask.TokenBytes,
};

const BoxedReplyStream = struct {
    box_gpa: std.mem.Allocator,
    stream: real_rstream.ReplyStream,
};

inline fn tbFromOpaque(p: *abi.TokenBytesOpaque) *BoxedTokenBytes {
    return @ptrCast(@alignCast(p));
}
inline fn tbFromOpaqueConst(p: *const abi.TokenBytesOpaque) *const BoxedTokenBytes {
    return @ptrCast(@alignCast(p));
}

inline fn gramFromOpaque(p: *abi.GrammarOpaque) *real_jgram.Grammar {
    return @ptrCast(@alignCast(p));
}
inline fn gramFromOpaqueConst(p: *const abi.GrammarOpaque) *const real_jgram.Grammar {
    return @ptrCast(@alignCast(p));
}

inline fn tcacheFromOpaque(p: *abi.TokenizeCacheOpaque) *real_tcache.TokenizeCache {
    return @ptrCast(@alignCast(p));
}
inline fn tcacheFromOpaqueConst(p: *const abi.TokenizeCacheOpaque) *const real_tcache.TokenizeCache {
    return @ptrCast(@alignCast(p));
}

inline fn scFromOpaque(p: *abi.SchemaConstraintOpaque) *real_dc.SchemaConstraint {
    return @ptrCast(@alignCast(p));
}

inline fn rsBoxFromOpaque(p: *abi.ReplyStreamOpaque) *BoxedReplyStream {
    return @ptrCast(@alignCast(p));
}
inline fn rsFromOpaque(p: *abi.ReplyStreamOpaque) *real_rstream.ReplyStream {
    return &rsBoxFromOpaque(p).stream;
}
inline fn rsFromOpaqueConst(p: *const abi.ReplyStreamOpaque) *const real_rstream.ReplyStream {
    const box: *const BoxedReplyStream = @ptrCast(@alignCast(p));
    return &box.stream;
}

inline fn nfaFromOpaqueConst(p: *const abi.RegexNfaOpaque) *const real_regex.Nfa {
    return @ptrCast(@alignCast(p));
}

inline fn rgViewToReal(v: abi.RowGrammarView) real_rg.View {
    return .{
        .grammar = gramFromOpaque(v.grammar),
        .token_bytes = &tbFromOpaqueConst(v.token_bytes).tb,
        .proto = v.proto,
        .pstate = v.pstate,
        .eos_ids = v.eos_ids,
    };
}

pub const fns = struct {
    // ── Tokenizer ──────────────────────────────────────────────────────────────

    pub fn tokenizer_load(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) anyerror!*abi.TokenizerOpaque {
        const box = try allocator.create(real_tok.Tokenizer);
        errdefer allocator.destroy(box);
        box.* = try real_tok.loadTokenizer(io_util.local(io), allocator, model_dir);
        return box.toOpaque();
    }

    pub fn tokenizer_loadAny(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) anyerror!*abi.TokenizerOpaque {
        const box = try allocator.create(real_tok.Tokenizer);
        errdefer allocator.destroy(box);
        box.* = try real_tok.loadTokenizerAny(io_util.local(io), allocator, model_dir);
        return box.toOpaque();
    }

    pub fn tokenizer_parseContent(io: std.Io, allocator: std.mem.Allocator, content: []const u8) anyerror!*abi.TokenizerOpaque {
        const box = try allocator.create(real_tok.Tokenizer);
        errdefer allocator.destroy(box);
        box.* = try real_tok.parseTokenizerContent(io_util.local(io), allocator, content);
        return box.toOpaque();
    }

    pub fn tokenizer_initEmpty(allocator: std.mem.Allocator) anyerror!*abi.TokenizerOpaque {
        const box = try allocator.create(real_tok.Tokenizer);
        box.* = real_tok.Tokenizer.initEmpty(allocator);
        return box.toOpaque();
    }

    pub fn tokenizer_byteForTests(a: std.mem.Allocator, arena: std.mem.Allocator, specials: []const []const u8) anyerror!*abi.TokenizerOpaque {
        const box = try a.create(real_tok.Tokenizer);
        errdefer a.destroy(box);
        box.* = try real_tok.byteTokenizerForTests(a, arena, specials);
        return box.toOpaque();
    }

    pub fn tokenizer_packForTests(a: std.mem.Allocator, arena: std.mem.Allocator, pack: []const u8) anyerror!abi.PackTokenizerRaw {
        const box = try a.create(real_tok.Tokenizer);
        errdefer a.destroy(box);
        const pt = try real_tok.packTokenizerForTests(a, arena, pack);
        box.* = pt.tok;
        return .{ .tok = box.toOpaque(), .stops = pt.stops };
    }

    pub fn tokenizer_deinit(p: *abi.TokenizerOpaque) void {
        const box = real_tok.Tokenizer.fromOpaque(p);
        const a = box.allocator;
        box.deinit();
        a.destroy(box);
    }

    pub fn tokenizer_deinitTest(p: *abi.TokenizerOpaque) void {
        const box = real_tok.Tokenizer.fromOpaque(p);
        const a = box.allocator;
        real_tok.deinitTestTokenizer(box);
        a.destroy(box);
    }

    pub fn tokenizer_aliasOpensourceTags(p: *abi.TokenizerOpaque) anyerror!void {
        return real_tok.aliasOpensourceTags(real_tok.Tokenizer.fromOpaque(p));
    }

    pub fn tokenizer_encode(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, text: []const u8) anyerror![]u32 {
        return real_tok.Tokenizer.fromOpaqueConst(p).encode(allocator, text);
    }

    pub fn tokenizer_encodeRequest(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, text: []const u8) anyerror![]u32 {
        return real_tok.Tokenizer.fromOpaqueConst(p).encodeRequest(allocator, text);
    }

    pub fn tokenizer_decode(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, ids: []const u32) anyerror![]u8 {
        return real_tok.Tokenizer.fromOpaqueConst(p).decode(allocator, ids);
    }

    pub fn tokenizer_decodeAppend(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) anyerror!void {
        return real_tok.Tokenizer.fromOpaqueConst(p).decodeAppend(allocator, id, out);
    }

    pub fn tokenizer_decodeTokenForLogprobs(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, id: u32) anyerror![]u8 {
        return real_tok.Tokenizer.fromOpaqueConst(p).decodeTokenForLogprobs(allocator, id);
    }

    pub fn tokenizer_utf8ReplaceAlloc(allocator: std.mem.Allocator, bytes: []const u8) anyerror![]u8 {
        return real_tok.Tokenizer.utf8ReplaceAlloc(allocator, bytes);
    }

    pub fn tokenizer_specialTokenId(p: *const abi.TokenizerOpaque, name: []const u8) ?u32 {
        return real_tok.Tokenizer.fromOpaqueConst(p).specialTokenId(name);
    }

    pub fn tokenizer_definedVocabSize(p: *const abi.TokenizerOpaque) usize {
        return real_tok.Tokenizer.fromOpaqueConst(p).definedVocabSize();
    }

    pub fn tokenizer_isAddedId(p: *const abi.TokenizerOpaque, id: u32) bool {
        return real_tok.Tokenizer.fromOpaqueConst(p).isAddedId(id);
    }

    pub fn tokenizer_tokenHasNewline(p: *const abi.TokenizerOpaque, id: u32) bool {
        return real_tok.Tokenizer.fromOpaqueConst(p).tokenHasNewline(id);
    }

    pub fn tokenizer_flaggedSpecials(p: *const abi.TokenizerOpaque) []const abi.FlaggedSpecial {
        return real_tok.Tokenizer.fromOpaqueConst(p).flagged_specials;
    }

    pub fn tokenizer_reservedIds(p: *const abi.TokenizerOpaque) []const u32 {
        return real_tok.Tokenizer.fromOpaqueConst(p).reserved_ids;
    }

    pub fn tokenizer_spellDecodeInto(p: *const abi.TokenizerOpaque, allocator: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
        const sp = real_tok.Tokenizer.fromOpaqueConst(p).speller();
        return sp.decode(sp.ctx, allocator, ids, out);
    }

    pub fn tokenizer_clearCaches(p: *abi.TokenizerOpaque) void {
        const t = real_tok.Tokenizer.fromOpaque(p);
        if (t.segment_cache) |c| c.clear();
        if (t.prompt_tok_cache) |c| c.clear();
    }

    pub fn tokenizer_promptTokCacheStats(p: *const abi.TokenizerOpaque) ?abi.PromptTokStats {
        const t = real_tok.Tokenizer.fromOpaqueConst(p);
        if (t.prompt_tok_cache) |c| return c.statsSnapshot();
        return null;
    }

    pub fn tokenizer_enableSegmentCache(p: *abi.TokenizerOpaque, budget: usize) anyerror!void {
        return real_tok.Tokenizer.fromOpaque(p).enableSegmentCache(budget);
    }

    pub fn tokenizer_enablePromptTokCache(p: *abi.TokenizerOpaque, max_total_bytes: usize) anyerror!void {
        return real_tok.Tokenizer.fromOpaque(p).enablePromptTokCache(max_total_bytes);
    }

    pub fn tokenizer_segmentCachePut(p: *abi.TokenizerOpaque, text: []const u8, ids: []const u32) anyerror!void {
        if (real_tok.Tokenizer.fromOpaque(p).segment_cache) |c| return c.put(text, ids);
    }

    pub fn tokenizer_segmentCacheBytes(p: *const abi.TokenizerOpaque) usize {
        return if (real_tok.Tokenizer.fromOpaqueConst(p).segment_cache) |c| c.bytes() else 0;
    }

    pub fn tokenizer_promptTokCachePut(p: *abi.TokenizerOpaque, key_hash: u64, bytes: []const u8, ids: []const u32) anyerror!void {
        if (real_tok.Tokenizer.fromOpaque(p).prompt_tok_cache) |c| return c.put(key_hash, .{ .bytes = bytes }, ids, &.{}, null);
    }

    pub fn tokenizer_promptTokCacheBytes(p: *const abi.TokenizerOpaque) usize {
        return if (real_tok.Tokenizer.fromOpaqueConst(p).prompt_tok_cache) |c| c.bytes() else 0;
    }

    pub fn tokenizer_vocabCount(p: *const abi.TokenizerOpaque) usize {
        return real_tok.Tokenizer.fromOpaqueConst(p).vocab.count();
    }

    pub fn tokenizer_specialCount(p: *const abi.TokenizerOpaque) usize {
        return real_tok.Tokenizer.fromOpaqueConst(p).special_tokens.count();
    }

    pub fn tokenizer_byteToUnicode(p: *const abi.TokenizerOpaque, b: u8) u21 {
        return real_tok.Tokenizer.fromOpaqueConst(p).byte_to_unicode[b];
    }

    pub fn tokenizer_bindChatConfig(p: *abi.TokenizerOpaque, cfg: *const abi.ChatConfigData, stop_ids: []const u32, media_ids: []const u32) anyerror!void {
        const real_cfg: *const real_chat.ChatConfig = @ptrCast(@alignCast(cfg));
        return real_tok.Tokenizer.fromOpaque(p).bindTemplate(real_cfg.printedFacts(), stop_ids, media_ids);
    }

    pub fn tokenizer_addTestToken(p: *abi.TokenizerOpaque, id: u32, text: []const u8) anyerror!void {
        const t = real_tok.Tokenizer.fromOpaque(p);
        try t.vocab.put(text, id);
        try t.id_to_token.put(id, text);
    }

    pub fn tokenizer_addTestIdToToken(p: *abi.TokenizerOpaque, id: u32, text: []const u8) anyerror!void {
        const t = real_tok.Tokenizer.fromOpaque(p);
        try t.id_to_token.put(id, text);
    }

    pub fn tokenizer_addTestSpecial(p: *abi.TokenizerOpaque, name: []const u8, id: u32) anyerror!void {
        const t = real_tok.Tokenizer.fromOpaque(p);
        try t.special_tokens.put(name, id);
    }

    pub fn tokenizer_addTestMerge(p: *abi.TokenizerOpaque, left: []const u8, right: []const u8, rank: u32) anyerror!void {
        const t = real_tok.Tokenizer.fromOpaque(p);
        try t.merge_ranks.put(.{ .left = left, .right = right }, rank);
    }

    pub fn tokenizer_setTestFlaggedSpecials(p: *abi.TokenizerOpaque, specials: []const abi.FlaggedSpecial) void {
        real_tok.Tokenizer.fromOpaque(p).flagged_specials = specials;
    }

    pub fn tokenizer_indexSpecials(p: *abi.TokenizerOpaque) anyerror!void {
        return real_tok.Tokenizer.fromOpaque(p).indexSpecials();
    }

    // ── TokenizeCache ──────────────────────────────────────────────────────────

    pub fn tokenizeCache_create(allocator: std.mem.Allocator, capacity: u32) anyerror!*abi.TokenizeCacheOpaque {
        const box = try allocator.create(real_tcache.TokenizeCache);
        box.* = real_tcache.TokenizeCache.init(allocator, capacity);
        return @ptrCast(box);
    }

    pub fn tokenizeCache_createWithBudget(allocator: std.mem.Allocator, capacity: u32, max_entry_bytes: usize, max_total_bytes: usize) anyerror!*abi.TokenizeCacheOpaque {
        const box = try allocator.create(real_tcache.TokenizeCache);
        box.* = real_tcache.TokenizeCache.initWithBudget(allocator, capacity, max_entry_bytes, max_total_bytes);
        return @ptrCast(box);
    }

    pub fn tokenizeCache_destroy(p: *abi.TokenizeCacheOpaque) void {
        const box = tcacheFromOpaque(p);
        const a = box.allocator;
        box.deinit();
        a.destroy(box);
    }

    pub fn tokenizeCache_get(p: *abi.TokenizeCacheOpaque, io: std.Io, key: abi.TokenizeCacheKey, allocator: std.mem.Allocator) anyerror!?[]u32 {
        return tcacheFromOpaque(p).get(io_util.local(io), abi.bitReinterpret(real_tcache.TokenizeCache.Key, key), allocator);
    }

    pub fn tokenizeCache_put(p: *abi.TokenizeCacheOpaque, io: std.Io, key: abi.TokenizeCacheKey, tokens: []const u32) anyerror!void {
        return tcacheFromOpaque(p).put(io_util.local(io), abi.bitReinterpret(real_tcache.TokenizeCache.Key, key), tokens);
    }

    pub fn tokenizeCache_entryCount(p: *const abi.TokenizeCacheOpaque) usize {
        return tcacheFromOpaqueConst(p).entries.items.len;
    }

    pub fn tokenizeCache_counter(p: *const abi.TokenizeCacheOpaque) u64 {
        return tcacheFromOpaqueConst(p).counter;
    }

    pub fn tokenizeCache_entryMeta(p: *const abi.TokenizeCacheOpaque, idx: usize) abi.TokenizeCacheEntryMeta {
        const e = tcacheFromOpaqueConst(p).entries.items[idx];
        return .{ .key = e.key, .last_used = e.last_used };
    }

    pub fn tokenizeCache_maxKeyBytes(p: *const abi.TokenizeCacheOpaque) usize {
        const c = tcacheFromOpaqueConst(p);
        return @min(c.max_entry_bytes, c.max_key_bytes);
    }

    pub fn tokenizeCache_keyFor(
        allocator: std.mem.Allocator,
        messages: []const abi.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
    ) anyerror!abi.TokenizeCacheKey {
        return abi.bitReinterpret(abi.TokenizeCacheKey, try real_tcache.TokenizeCache.keyFor(
            allocator,
            messages,
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            reasoning_effort,
            continue_final,
            preserve_thinking,
        ));
    }

    pub fn tokenizeCache_keyForCapped(
        allocator: std.mem.Allocator,
        messages: []const abi.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        preserve_thinking: ?bool,
        max_bytes: usize,
    ) anyerror!?abi.TokenizeCacheKey {
        const k = (try real_tcache.TokenizeCache.keyForCapped(
            allocator,
            messages,
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            reasoning_effort,
            continue_final,
            preserve_thinking,
            max_bytes,
        )) orelse return null;
        return abi.bitReinterpret(abi.TokenizeCacheKey, k);
    }

    // ── TokenBytes, JsonSchema, JsonGrammar, SchemaConstraint, RowGrammar ──────

    pub fn tokenBytes_build(gpa: std.mem.Allocator, tok: *const abi.TokenizerOpaque) anyerror!*abi.TokenBytesOpaque {
        const box = try gpa.create(BoxedTokenBytes);
        errdefer gpa.destroy(box);
        box.* = .{
            .gpa = gpa,
            .tb = try real_tmask.build(gpa, real_tok.Tokenizer.fromOpaqueConst(tok)),
        };
        return @ptrCast(box);
    }

    pub fn tokenBytes_init(gpa: std.mem.Allocator, bytes: []const ?[]const u8, eos_id: ?u32) anyerror!*abi.TokenBytesOpaque {
        const box = try gpa.create(BoxedTokenBytes);
        errdefer gpa.destroy(box);
        var arena = std.heap.ArenaAllocator.init(gpa);
        var arena_owned = true;
        errdefer if (arena_owned) arena.deinit();
        const a = arena.allocator();
        const duped = try a.alloc(?[]const u8, bytes.len);
        for (bytes, duped) |b, *dst| {
            dst.* = if (b) |s| try a.dupe(u8, s) else null;
        }
        // `real_tmask.TokenBytes.init` takes ownership of `arena` and frees it on error.
        arena_owned = false;
        box.* = .{
            .gpa = gpa,
            .tb = try real_tmask.TokenBytes.init(arena, duped, eos_id),
        };
        return @ptrCast(box);
    }

    pub fn tokenBytes_destroy(p: *abi.TokenBytesOpaque) void {
        const box = tbFromOpaque(p);
        const gpa = box.gpa;
        box.tb.deinit();
        gpa.destroy(box);
    }

    pub fn tokenBytes_bytesSlice(p: *const abi.TokenBytesOpaque) []const ?[]const u8 {
        return tbFromOpaqueConst(p).tb.bytes;
    }

    pub fn tokenBytes_eosId(p: *const abi.TokenBytesOpaque) ?u32 {
        return tbFromOpaqueConst(p).tb.eos_id;
    }

    pub fn tokenMask_buildMask(g: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) abi.MaskResult {
        return real_tmask.buildMask(gramFromOpaque(g), &tbFromOpaqueConst(tb).tb, mask);
    }

    pub fn jsonSchema_validateExplained(gpa: std.mem.Allocator, value: std.json.Value, detail: ?*abi.SchemaDetail) anyerror!?[]u8 {
        var schema = try real_jschema.parseExplained(gpa, value, detail);
        defer schema.deinit();
        return if (schema.relaxed) |r| try gpa.dupe(u8, r) else null;
    }

    pub fn schemaConstraint_initWithVocab(
        allocator: std.mem.Allocator,
        schema_value: std.json.Value,
        tb: *const abi.TokenBytesOpaque,
        logits_vocab_size: usize,
    ) anyerror!abi.SchemaConstraintInitOut {
        const box = try allocator.create(real_dc.SchemaConstraint);
        errdefer allocator.destroy(box);
        const real_tb = &tbFromOpaqueConst(tb).tb;
        try box.initFromValueWithVocab(allocator, schema_value, real_tb, logits_vocab_size);
        return .{
            .handle = @ptrCast(box),
            .grammar = @ptrCast(&box.grammar),
            .mask_buf = box.mask_buf,
            .token_bytes_len = real_tb.bytes.len,
        };
    }

    pub fn schemaConstraint_deinit(p: *abi.SchemaConstraintOpaque) void {
        const box = scFromOpaque(p);
        const a = box.allocator;
        box.deinit();
        a.destroy(box);
    }

    pub fn grammar_acceptByte(g: *abi.GrammarOpaque, b: u8) bool {
        return gramFromOpaque(g).acceptByte(b);
    }

    pub fn grammar_isComplete(g: *const abi.GrammarOpaque) bool {
        return gramFromOpaqueConst(g).isComplete();
    }

    pub fn grammar_isDead(g: *const abi.GrammarOpaque) bool {
        return gramFromOpaqueConst(g).isDead();
    }

    pub fn grammar_setDead(g: *abi.GrammarOpaque) void {
        gramFromOpaque(g).dead = true;
    }

    pub fn grammar_allowedByteCount(g: *const abi.GrammarOpaque) u32 {
        const m = gramFromOpaqueConst(g).allowedBytes();
        var n: u32 = 0;
        for (m.bits) |w| n += @popCount(w);
        return n;
    }

    pub fn rowGrammar_advance(v: abi.RowGrammarView, token: u32) abi.RowGrammarError!abi.RowGrammarAdvance {
        return real_rg.advance(rgViewToReal(v), token);
    }

    pub fn rowGrammar_maskFor(v: abi.RowGrammarView, out: []bool) abi.RowGrammarError!abi.RowGrammarMask {
        return real_rg.maskFor(rgViewToReal(v), out);
    }

    pub fn rowGrammar_plan(v: abi.RowGrammarView, t1: u32, drafts: []const u32, masks: []bool, stride: usize) abi.RowGrammarError!abi.RowGrammarPlanned {
        return real_rg.plan(rgViewToReal(v), t1, drafts, masks, stride);
    }

    // ── ScriptBan & Regex ──────────────────────────────────────────────────────

    pub fn scriptBan_collectIds(allocator: std.mem.Allocator, tok: *const abi.TokenizerOpaque, script: abi.Script, exempt_ids: []const u32) anyerror![]u32 {
        return real_sban.collectIds(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), script, exempt_ids);
    }

    pub fn regex_compile(arena: std.mem.Allocator, pattern: []const u8) abi.RegexError!*const abi.RegexNfaOpaque {
        return @ptrCast(try real_regex.compile(arena, pattern));
    }

    pub fn regex_search(arena: std.mem.Allocator, nfa: *const abi.RegexNfaOpaque, input: []const u8) abi.RegexError!bool {
        return real_regex.search(arena, nfaFromOpaqueConst(nfa), input);
    }

    // ── Reasoning protocol ─────────────────────────────────────────────────────

    pub fn rp_observeChoice(p: *const abi.Protocol, state: *abi.ProtocolState, token_id: u32, bytes: ?[]const u8) abi.ChoiceOutcome {
        return real_rp.observeChoice(p, state, token_id, bytes);
    }

    pub fn rp_observeProtocolToken(p: *const abi.Protocol, state: *abi.ProtocolState, id: u32, ordinary: ?[]const u8) ?[]const u8 {
        return real_rp.observeProtocolToken(p, state, id, ordinary);
    }

    pub fn rp_applyChoiceMask(p: *const abi.Protocol, state: *abi.ProtocolState, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) std.mem.Allocator.Error!u32 {
        return real_rp.applyChoiceMask(p, state, gramFromOpaque(grammar), &tbFromOpaqueConst(tb).tb, mask);
    }

    pub fn rp_applyHeaderMask(p: *const abi.Protocol, state: *const abi.ProtocolState, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) anyerror!u32 {
        return real_rp.applyHeaderMask(p, state, gramFromOpaque(grammar), &tbFromOpaqueConst(tb).tb, mask);
    }

    pub fn rp_applyReasoningMask(p: *const abi.Protocol, state: *abi.ProtocolState, grammar: *abi.GrammarOpaque, tb: *const abi.TokenBytesOpaque, mask: []bool) std.mem.Allocator.Error!usize {
        return real_rp.applyReasoningMask(p, state, gramFromOpaque(grammar), &tbFromOpaqueConst(tb).tb, mask);
    }

    pub fn rp_deliveryFeed(d: *abi.DeliveryData, allocator: std.mem.Allocator, bytes: []const u8) anyerror!void {
        const impl: *real_rp.Delivery = @ptrCast(@alignCast(d));
        return impl.feed(allocator, bytes);
    }

    pub fn rp_deliveryFinish(d: *abi.DeliveryData, allocator: std.mem.Allocator) anyerror!void {
        const impl: *real_rp.Delivery = @ptrCast(@alignCast(d));
        return impl.finish(allocator);
    }

    // ── Chat ───────────────────────────────────────────────────────────────────

    pub fn chat_loadChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) anyerror!abi.ChatConfigData {
        return abi.bitReinterpret(abi.ChatConfigData, try real_chat.loadChatConfig(io_util.local(io), allocator, model_dir, model_type));
    }

    pub fn chat_peekChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) anyerror!abi.ChatConfigData {
        return abi.bitReinterpret(abi.ChatConfigData, try real_chat.peekChatConfig(io_util.local(io), allocator, model_dir, model_type));
    }

    pub fn chat_configCompile(cfg: *abi.ChatConfigData) anyerror!void {
        const impl: *real_chat.ChatConfig = @ptrCast(@alignCast(cfg));
        return impl.compile();
    }

    pub fn chat_configDropCompiled(cfg: *abi.ChatConfigData) void {
        const impl: *real_chat.ChatConfig = @ptrCast(@alignCast(cfg));
        impl.dropCompiled();
    }

    pub fn chat_configDeinit(cfg: *abi.ChatConfigData) void {
        const impl: *real_chat.ChatConfig = @ptrCast(@alignCast(cfg));
        impl.deinit();
    }

    pub fn chat_formatChat(
        allocator: std.mem.Allocator,
        tok: *const abi.TokenizerOpaque,
        messages: []const abi.Message,
        chat_config: *const abi.ChatConfigData,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        effort: ?[]const u8,
        continue_final: bool,
    ) anyerror![]u32 {
        return real_chat.formatChat(
            allocator,
            real_tok.Tokenizer.fromOpaqueConst(tok),
            messages,
            @ptrCast(@alignCast(chat_config)),
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            effort,
            continue_final,
        );
    }

    pub fn chat_renderChatTemplate(
        allocator: std.mem.Allocator,
        messages: []const abi.Message,
        chat_config: *const abi.ChatConfigData,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        effort: ?[]const u8,
        continue_final: bool,
    ) anyerror![]const u8 {
        return real_chat.renderChatTemplate(
            allocator,
            messages,
            @ptrCast(@alignCast(chat_config)),
            tools_json,
            tool_choice_instruction,
            enable_thinking,
            effort,
            continue_final,
        );
    }

    pub fn chat_continuationRequested(messages: []const abi.Message) bool {
        return real_chat.continuationRequested(messages);
    }

    pub fn chat_answerSeparator(allocator: std.mem.Allocator, chat_config: *const abi.ChatConfigData) anyerror!?[]u8 {
        return real_chat.answerSeparator(allocator, @ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_callOpener(allocator: std.mem.Allocator, chat_config: *const abi.ChatConfigData) anyerror!?[]u8 {
        return real_chat.callOpener(allocator, @ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_callDialect(allocator: std.mem.Allocator, chat_config: *const abi.ChatConfigData) anyerror!?abi.Dialect {
        return real_chat.callDialect(allocator, @ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_forcedCallText(allocator: std.mem.Allocator, chat_config: *const abi.ChatConfigData, name: ?[]const u8) anyerror!?abi.ForcedCall {
        return real_chat.forcedCallText(allocator, @ptrCast(@alignCast(chat_config)), name);
    }

    pub fn chat_encodeCallText(allocator: std.mem.Allocator, tok: *const abi.TokenizerOpaque, head: []const u8, name: []const u8, tail: []const u8) anyerror![]u32 {
        return real_chat.encodeCallText(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), head, name, tail);
    }

    pub fn chat_jsonNestingExceeds(body: []const u8, limit: usize) bool {
        return real_chat.jsonNestingExceeds(body, limit);
    }

    pub fn chat_templateConsumesEffort(chat_config: *const abi.ChatConfigData) bool {
        return real_chat.templateConsumesEffort(@ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_templateSupportsThinking(chat_config: *const abi.ChatConfigData) bool {
        return real_chat.templateSupportsThinking(@ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_templateTakesPreserveThinking(chat_config: *const abi.ChatConfigData) bool {
        return real_chat.templateTakesPreserveThinking(@ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_templateThinkOpener(chat_config: *const abi.ChatConfigData) ?[]const u8 {
        return real_chat.templateThinkOpener(@ptrCast(@alignCast(chat_config)));
    }

    pub fn chat_orderMessages(model_type: []const u8, messages: []abi.Message) void {
        real_chat.orderMessages(model_type, messages);
    }

    pub fn chat_templateRefusal() []const u8 {
        return real_chat.templateRefusal();
    }

    pub fn chat_roleRefusal() []const u8 {
        return real_chat.roleRefusal();
    }

    pub fn chat_taskRefusal() []const u8 {
        return real_chat.taskRefusal();
    }

    pub fn chat_templateFallbacks() usize {
        return real_chat.shared().template_fallbacks.load(.monotonic);
    }

    // ── Reply tags ─────────────────────────────────────────────────────────────

    pub fn replyTags_readingOf(tok: *const abi.TokenizerOpaque) abi.Reading {
        return real_rtags.readingOf(real_tok.Tokenizer.fromOpaqueConst(tok));
    }

    pub fn replyTags_thinkTokens(tok: *const abi.TokenizerOpaque) ?abi.ThinkTokens {
        return real_rtags.thinkTokens(real_tok.Tokenizer.fromOpaqueConst(tok));
    }

    pub fn replyTags_decodeReply(allocator: std.mem.Allocator, tok: *const abi.TokenizerOpaque, reading: abi.Reading, ids: []const u32) anyerror![]u8 {
        return real_rtags.decodeReply(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), reading, ids);
    }

    pub fn replyTags_decoderDecodeAppend(
        dec: *abi.ReplyDecoderData,
        allocator: std.mem.Allocator,
        tok: *const abi.TokenizerOpaque,
        id: u32,
        out: *std.ArrayList(u8),
        scratch: *std.ArrayList(u8),
    ) anyerror!abi.DecodeAppendSpan {
        const impl: *real_rtags.ReplyDecoder = @ptrCast(@alignCast(dec));
        const sp = try impl.decodeAppend(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), id, out, scratch);
        return .{ .flush_end = sp.flush_end, .token_from = sp.token_from, .token_to = sp.token_to };
    }

    pub fn replyTags_decoderDecodeInto(
        dec: *abi.ReplyDecoderData,
        allocator: std.mem.Allocator,
        tok: *const abi.TokenizerOpaque,
        token_id: u32,
        out: *std.ArrayList(u8),
    ) anyerror![]const u8 {
        const impl: *real_rtags.ReplyDecoder = @ptrCast(@alignCast(dec));
        return impl.decodeInto(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), token_id, out);
    }

    pub fn replyTags_decoderDecode(
        dec: *abi.ReplyDecoderData,
        allocator: std.mem.Allocator,
        tok: *const abi.TokenizerOpaque,
        id: u32,
    ) anyerror![]u8 {
        const impl: *real_rtags.ReplyDecoder = @ptrCast(@alignCast(dec));
        return impl.decode(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), id);
    }

    // ── Think tags ─────────────────────────────────────────────────────────────

    pub fn thinkTags_indexOfThinkCloseTag(reading: abi.Reading, text: []const u8, from: usize) ?abi.TagAt {
        return real_ttags.indexOfThinkCloseTag(reading, text, from);
    }

    pub fn thinkTags_trimLeakedToolMarkup(reading: abi.Reading, text: []const u8) []const u8 {
        return real_ttags.trimLeakedToolMarkup(reading, text);
    }

    pub fn thinkTags_visibleToolPreamble(content: []const u8) []const u8 {
        return real_ttags.visibleToolPreamble(content);
    }

    pub fn thinkTags_promptTailOpensThink(tail: []const u8) bool {
        return real_ttags.promptTailOpensThink(tail);
    }

    pub fn thinkTags_promptThinkTailClass(tail: []const u8) abi.ThinkTailClass {
        return real_ttags.promptThinkTailClass(tail);
    }

    pub fn thinkTags_noThinkTailSuffix(rendered: []const u8, enable_thinking: bool) ?[]const u8 {
        return real_ttags.noThinkTailSuffix(rendered, enable_thinking);
    }

    pub fn thinkTags_splitThinkBlock(reading: abi.Reading, text: []const u8, thinking: bool, opened_by_template: bool) abi.ThinkSplitData {
        return abi.bitReinterpret(abi.ThinkSplitData, real_ttags.splitThinkBlock(reading, text, thinking, opened_by_template));
    }

    pub fn thinkTags_splitThinkBlockKeepingMarkup(reading: abi.Reading, text: []const u8, thinking: bool, opened_by_template: bool) abi.ThinkSplitData {
        return abi.bitReinterpret(abi.ThinkSplitData, real_ttags.splitThinkBlockKeepingMarkup(reading, text, thinking, opened_by_template));
    }

    pub fn thinkTags_reasoningTokenCount(
        allocator: std.mem.Allocator,
        tok: *const abi.TokenizerOpaque,
        reading: abi.Reading,
        opens_think: bool,
        generated: []const u32,
        delivered_text: []const u8,
    ) anyerror!usize {
        return real_ttags.reasoningTokenCount(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), reading, opens_think, generated, delivered_text);
    }

    pub fn thinkTags_reasoningWithinBudget(allocator: std.mem.Allocator, tok: *const abi.TokenizerOpaque, reasoning: []const u8, budget: i32) anyerror!abi.BudgetedReasoning {
        return real_ttags.reasoningWithinBudget(allocator, real_tok.Tokenizer.fromOpaqueConst(tok), reasoning, budget);
    }

    pub fn thinkTags_reasoningWithoutMarkup(split: abi.ThinkSplitData, reading: abi.Reading) ?[]const u8 {
        const impl = abi.bitReinterpret(real_ttags.ThinkSplit, split);
        return impl.reasoningWithoutMarkup(reading);
    }

    // ── Tool syntax, calls, progress ───────────────────────────────────────────

    pub fn toolSyntax_isJsonNumber(s: []const u8) bool {
        return real_tsyn.isJsonNumber(s);
    }

    pub fn toolCalls_parseToolChoice(value: ?std.json.Value) abi.ToolChoice {
        return real_tcalls.parseToolChoice(value);
    }

    pub fn toolCalls_declaredToolNames(arena: std.mem.Allocator, tools_json: []const u8) anyerror![]const []const u8 {
        return real_tcalls.declaredToolNames(arena, tools_json);
    }

    pub fn toolCalls_validateToolChoice(allocator: std.mem.Allocator, choice: abi.ToolChoice, has_tools: bool, tools_json: ?[]const u8) abi.ToolChoiceFault {
        return real_tcalls.validateToolChoice(allocator, choice, has_tools, tools_json);
    }

    pub fn toolProgress_beatAt(
        p: *abi.Progress,
        allocator: std.mem.Allocator,
        io: std.Io,
        text: []const u8,
        origin: abi.ReplyOrigin,
        tools_json: ?[]const u8,
        policy: abi.ProgressPolicy,
    ) anyerror!?abi.ProgressBeatAt {
        const impl: *real_tprog.Progress = @ptrCast(@alignCast(p));
        return impl.beatAt(allocator, io_util.local(io), text, origin, tools_json, policy);
    }

    pub fn toolProgress_beat(
        p: *abi.Progress,
        allocator: std.mem.Allocator,
        io: std.Io,
        text: []const u8,
        origin: abi.ReplyOrigin,
        tools_json: ?[]const u8,
        policy: abi.ProgressPolicy,
    ) anyerror!?abi.ProgressBeat {
        const impl: *real_tprog.Progress = @ptrCast(@alignCast(p));
        return impl.beat(allocator, io_util.local(io), text, origin, tools_json, policy);
    }

    pub fn toolProgress_chatBeat(allocator: std.mem.Allocator, p: *const abi.Progress, b: abi.ProgressBeat) anyerror![]u8 {
        return real_tprog.chatBeat(allocator, @ptrCast(@alignCast(p)), b);
    }

    pub fn toolProgress_chatEnd(allocator: std.mem.Allocator, io: std.Io, p: *const abi.Progress, index: usize, call_item: abi.ParsedToolCall) anyerror![]u8 {
        return real_tprog.chatEnd(allocator, io_util.local(io), @ptrCast(@alignCast(p)), index, call_item);
    }

    // ── Reply & ReplyStream ────────────────────────────────────────────────────

    pub fn reply_setToolAutocorrect(enabled: bool) void {
        real_reply.setToolAutocorrect(enabled);
    }

    pub fn reply_getToolAutocorrect() bool {
        return real_reply.getToolAutocorrect();
    }

    pub fn reply_soleThought(allocator: std.mem.Allocator, text: []const u8, ask: abi.ReplyAsk) anyerror!?[]u8 {
        return real_reply.soleThought(allocator, text, ask);
    }

    pub fn reply_malformedToolOnly(allocator: std.mem.Allocator, text: []const u8, ask: abi.ReplyAsk) anyerror!bool {
        return real_reply.malformedToolOnly(allocator, text, ask);
    }

    pub fn reply_declinedObject(allocator: std.mem.Allocator, d: abi.ReplyDeclined) anyerror![]u8 {
        return real_reply.declinedObject(allocator, d);
    }

    pub fn reply_toolReply(allocator: std.mem.Allocator, text: []const u8, tools_json: ?[]const u8, allow_parallel: bool, origin: abi.ReplyOrigin) anyerror!?abi.ToolReply {
        return real_reply.toolReply(allocator, text, tools_json, allow_parallel, origin);
    }

    pub fn reply_preambleOf(origin: abi.ReplyOrigin, text: []const u8, content: []const u8, calls: []const abi.ParsedToolCall) []const u8 {
        return real_reply.preambleOf(origin, text, content, calls);
    }

    pub fn reply_settle(allocator: std.mem.Allocator, gen: abi.ReplyGenerated, ask: abi.ReplyAsk) anyerror!abi.ReplySettled {
        return real_reply.settle(allocator, gen, ask);
    }

    pub fn reply_parseToolCallsForRequest(allocator: std.mem.Allocator, text: []const u8, tools_json: ?[]const u8, allow_parallel: bool, origin: abi.ReplyOrigin) anyerror!?[]abi.ParsedToolCall {
        return real_reply.parseToolCallsForRequest(allocator, text, tools_json, allow_parallel, origin);
    }

    pub fn replyStream_create(allocator: std.mem.Allocator, config: abi.StreamConfig) anyerror!*abi.ReplyStreamOpaque {
        const box = try allocator.create(BoxedReplyStream);
        box.* = .{
            .box_gpa = allocator,
            .stream = real_rstream.ReplyStream.init(config),
        };
        return @ptrCast(box);
    }

    pub fn replyStream_destroy(p: *abi.ReplyStreamOpaque, allocator: std.mem.Allocator) void {
        const box = rsBoxFromOpaque(p);
        const box_gpa = box.box_gpa;
        box.stream.deinit(allocator);
        box_gpa.destroy(box);
    }

    pub fn replyStream_armsWait(p: *const abi.ReplyStreamOpaque) bool {
        return rsFromOpaqueConst(p).armsWait();
    }

    pub fn replyStream_noteToken(p: *abi.ReplyStreamOpaque, raw_len: usize, span: ?abi.ConstraintSpan) void {
        rsFromOpaque(p).noteToken(raw_len, span);
    }

    pub fn replyStream_pushChunk(p: *abi.ReplyStreamOpaque, allocator: std.mem.Allocator, tok: ?*const abi.TokenizerOpaque, token_text: []const u8, reply_over: bool) anyerror![]const abi.StreamEvent {
        return rsFromOpaque(p).pushChunk(allocator, real_tok.Tokenizer.fromOpaqueConstOpt(tok), token_text, reply_over);
    }

    pub fn replyStream_onKeepalive(p: *abi.ReplyStreamOpaque, allocator: std.mem.Allocator, io: std.Io, tok: ?*const abi.TokenizerOpaque) anyerror![]const abi.StreamEvent {
        return rsFromOpaque(p).onKeepalive(allocator, io_util.local(io), real_tok.Tokenizer.fromOpaqueConstOpt(tok));
    }

    pub fn replyStream_drainTail(p: *abi.ReplyStreamOpaque, allocator: std.mem.Allocator, tok: ?*const abi.TokenizerOpaque) anyerror![]const abi.StreamEvent {
        return rsFromOpaque(p).drainTail(allocator, real_tok.Tokenizer.fromOpaqueConstOpt(tok));
    }

    pub fn replyStream_settleGated(
        p: *abi.ReplyStreamOpaque,
        allocator: std.mem.Allocator,
        tok: ?*const abi.TokenizerOpaque,
        stop_matched: ?[]const u8,
        finish_reason: []const u8,
        finish_details: ?[]const u8,
    ) anyerror!abi.GatedSettlement {
        return rsFromOpaque(p).settleGated(allocator, real_tok.Tokenizer.fromOpaqueConstOpt(tok), stop_matched, finish_reason, finish_details);
    }

    pub fn replyStream_toolStream(p: *abi.ReplyStreamOpaque) *abi.Progress {
        return @ptrCast(&rsFromOpaque(p).tool_stream);
    }

    pub fn replyStream_toolStreamConst(p: *const abi.ReplyStreamOpaque) *const abi.Progress {
        return @ptrCast(&rsFromOpaqueConst(p).tool_stream);
    }

    pub fn replyStream_rawText(p: *const abi.ReplyStreamOpaque) []const u8 {
        return rsFromOpaqueConst(p).raw_text.items;
    }

    pub fn replyStream_deliveredReasoning(p: *const abi.ReplyStreamOpaque) []const u8 {
        return rsFromOpaqueConst(p).delivered_reasoning.items;
    }

    pub fn replyStream_gatedStream(p: *const abi.ReplyStreamOpaque) bool {
        return rsFromOpaqueConst(p).gated_stream;
    }

    pub fn replyStream_deliveryPayloadByte(p: *const abi.ReplyStreamOpaque) ?usize {
        return if (rsFromOpaqueConst(p).delivery) |d| d.payload_byte else null;
    }

    pub fn replyStream_cfg(p: *const abi.ReplyStreamOpaque) abi.StreamConfig {
        return rsFromOpaqueConst(p).cfg;
    }

    // ── Stop sequences ─────────────────────────────────────────────────────────

    pub fn stopSeq_valid(v: std.json.Value) bool {
        return real_stops.valid(v);
    }

    pub fn stopSeq_append(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8), v: ?std.json.Value) anyerror!void {
        return real_stops.append(allocator, list, v);
    }

    pub fn stopSeq_earliest(text: []const u8, stops: []const []const u8) ?abi.StopHit {
        return real_stops.earliest(text, stops);
    }

    pub fn stopSeq_gatePushInto(g: *abi.StopGateData, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) anyerror![]const u8 {
        const impl: *real_stops.Gate = @ptrCast(@alignCast(g));
        return impl.pushInto(allocator, text, out);
    }

    pub fn stopSeq_gatePush(g: *abi.StopGateData, allocator: std.mem.Allocator, text: []const u8) anyerror![]u8 {
        const impl: *real_stops.Gate = @ptrCast(@alignCast(g));
        return impl.push(allocator, text);
    }

    pub fn stopSeq_gateFinish(g: *abi.StopGateData, allocator: std.mem.Allocator) anyerror![]u8 {
        const impl: *real_stops.Gate = @ptrCast(@alignCast(g));
        return impl.finish(allocator);
    }

    pub fn stopSeq_gateFinishWithInto(g: *abi.StopGateData, allocator: std.mem.Allocator, extra: []const u8, out: *std.ArrayList(u8)) anyerror![]const u8 {
        const impl: *real_stops.Gate = @ptrCast(@alignCast(g));
        return impl.finishWithInto(allocator, extra, out);
    }

    pub fn stopSeq_gateFinishWith(g: *abi.StopGateData, allocator: std.mem.Allocator, extra: []const u8) anyerror![]u8 {
        const impl: *real_stops.Gate = @ptrCast(@alignCast(g));
        return impl.finishWith(allocator, extra);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(tc_call.Sigs, fns);
    unit_call.exportAll("sushi_text_chat_", fns);
}
