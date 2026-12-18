//! Hot prefix cache lookup, restore, ring checkpoint, and SSD restart tests.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const mlx_pages = @import("mlx_pages.zig");
const trunk_mod = @import("trunk.zig");
const trunk_helpers_test = @import("trunk_helpers_test.zig");
const model_mod = @import("model.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const cache_stats = @import("cache_stats.zig");
const pc = @import("prefix_cache.zig");
const pci = @import("prefix_cache_index.zig");
const prefix_cache_evict = @import("prefix_cache_evict.zig");
const util = @import("prefix_cache_helpers_test.zig");
const expectError = @import("test_expect.zig").expectError;

const KVCache = trunk_mod.KVCache;
const KVCacheSnapshot = trunk_mod.KVCacheSnapshot;
const HotPrefixCache = pc.HotPrefixCache;
const slruOps = prefix_cache_evict.Ops(HotPrefixCache, pc.restoreMoveEnabled);
const CommitStatus = pc.CommitStatus;
const SlotRingCps = pc.SlotRingCps;
const MediaSpan = pc.MediaSpan;
const chainKey = pc.chainKey;
const ringMarkPositions = pc.ringMarkPositions;
const restoreLogLine = pc.restoreLogLine;
const RING_RESTORE_MIN_TOKENS = pc.RING_RESTORE_MIN_TOKENS;
const RING_CHECKPOINT_MAX = pc.RING_CHECKPOINT_MAX;
const RING_MARKS_MAX = pc.RING_MARKS_MAX;
const SLOT_RING_CHECKPOINTS = pc.SLOT_RING_CHECKPOINTS;

const testFillCache = util.testFillCache;
const ringWriteLayer = util.ringWriteLayer;
const ringFill = util.ringFill;
const ringRowBytes = util.ringRowBytes;
const ringTurn = util.ringTurn;
const expectRingContinuesCold = util.expectRingContinuesCold;

test "HotPrefixCache: zero capacity disables RAM retention" {
    var cache = HotPrefixCache.init(testing.allocator, 0);
    defer cache.deinit();
    try testing.expectEqual(@as(u32, 0), cache.max_entries);
    try testing.expect(!cache.ram_enabled);
    try testing.expectEqual(@as(usize, 0), cache.entryCount());
}

test "HotPrefixCache: findBestMatch returns longest shared prefix" {
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();

    // Two synthetic entries (snapshots are no-ops on freshly-zero KVCache; we
    // never restore in this unit test, so no GPU work).
    const ids_a = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 4, 5 });
    const ids_b = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 9, 9, 9 });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids_a,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids_b,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = 2,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    // Looking up [1,2,3,4,5,6] should match entry A (5 shared tokens).
    const lookup_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const m = cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 0), m.idx);
    try testing.expectEqual(@as(usize, 5), m.shared);

    // Looking up [1,2,3,9,9,9,7] should match entry B (6 shared).
    const lookup_ids2 = [_]u32{ 1, 2, 3, 9, 9, 9, 7 };
    const m2 = cache.findBestMatch(&lookup_ids2, false, 0, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 1), m2.idx);
    try testing.expectEqual(@as(usize, 6), m2.shared);

    // C1: toggling has_tools still hits (tools are rendered into prompt tokens and never enter forward math).
    const m_tools = cache.findBestMatch(&lookup_ids, true, 0, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 0), m_tools.idx);
    try testing.expectEqual(@as(usize, 5), m_tools.shared);
    // vision_key mismatch returns null both ways: a text entry never serves an
    // image request and an image entry only serves the same pixels.
    try testing.expectEqual(@as(?@TypeOf(m), null), cache.findBestMatch(&lookup_ids, false, 7, kv_quant.KVQuantConfig.dense));
    cache.entries.items[0].vision_key = 7;
    // Text lookup falls through to entry B (3 shared); the keyed lookup gets A.
    try testing.expectEqual(@as(usize, 1), cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.dense).?.idx);
    try testing.expectEqual(@as(usize, 0), cache.findBestMatch(&lookup_ids, false, 7, kv_quant.KVQuantConfig.dense).?.idx);
    cache.entries.items[0].vision_key = 0;
    // Scheme mismatch returns null — entries are dense, a query for affine
    // 4-bit cannot match (Wave 1.A: cross-scheme cache hits never happen).
    try testing.expectEqual(@as(?@TypeOf(m), null), cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.affine(4)));
}

test "HotPrefixCache: a prompt that renders the last reply in the tokenizer's merged tokens is respelled as the entry that holds the reply, and then matches it to the reply's end" {
    const tokenizer_mod = @import("text/tokenizer.zig");
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A byte tokenizer with two specials and one merged token: `.` then two newlines, which a model writes apart.
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
        try name.appendSlice(arena, buf[0..n]);
    }
    try tok.id_to_token.put(merged, name.items);
    try testing.expect(!tok.isAddedId(merged) and tok.isAddedId(256));

    // The entry holds turn 1 as it was forwarded: the prompt, then the reply as generated (`.`, `\n`, `\n`).
    const record = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
    // Turn 2 renders that reply as text, which the tokenizer encodes with its merged token.
    const prompt = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', merged, 'd', 'o', 'n', 'e', 257, 256, 'n', 'e', 'x', 't' };
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    try cache.entries.append(a, .{
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    // Token for token the prompt leaves the entry inside the reply.
    try testing.expectEqual(@as(usize, 7), @import("prefix_policy.zig").commonPrefixLen(&prompt, &record, record.len));
    const dense = kv_quant.KVQuantConfig.dense;
    const next = (try cache.respelledPrompt(a, &prompt, false, dense, tok.speller())) orelse return error.TestExpectedRespell;
    defer a.free(next);
    try testing.expectEqual(prompt.len + 2, next.len);
    try testing.expectEqualSlices(u32, &record, next[0..record.len]);
    try testing.expectEqualSlices(u32, prompt[12..], next[record.len..]);
    // The same text: a second pass finds nothing to change, and so does a prompt of another conversation.
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, next, false, dense, tok.speller()));
    const other = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '!', 'd', 'o', 'n', 'e', 257 };
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &other, false, dense, tok.speller()));
    // C1: toggling has_tools still respells from the record; another KV width is not followed.
    const next_tools = (try cache.respelledPrompt(a, &prompt, true, dense, tok.speller())) orelse return error.TestExpectedRespell;
    defer a.free(next_tools);
    try testing.expectEqualSlices(u32, next, next_tools);
    var other_width = dense;
    other_width.bits = 8;
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, other_width, tok.speller()));
    // A record holding an id with no text is skipped, and the next one still serves.
    try cache.entries.insert(a, 0, .{
        .tokens = try a.dupe(u32, &.{ 256, 'h', 'i', 257, 256, 'o', 'k', 9999, 'x' }),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = 2,
        .quant_config = dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    const again = (try cache.respelledPrompt(a, &prompt, false, dense, tok.speller())) orelse return error.TestExpectedRespell;
    defer a.free(again);
    try testing.expectEqualSlices(u32, next, again);
    // The records' stamp moves when one is rewritten in place at the same length.
    const stamp = cache.recordsStamp();
    cache.entries.items[1].tokens[record.len - 1] = 'x';
    try testing.expect(stamp != cache.recordsStamp());
}

test "HotPrefixCache: respelledPrompt skips ineligible records (pending_disk quant, checkout, media ceiling) and recordsStamp tracks eligibility flips" {
    const tokenizer_mod = @import("text/tokenizer.zig");
    const prefix_arch = @import("arch/prefix.zig");
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
        try name.appendSlice(arena, buf[0..n]);
    }
    try tok.id_to_token.put(merged, name.items);

    const record = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
    const prompt = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', merged, 'd', 'o', 'n', 'e', 257, 256, 'n', 'e', 'x', 't' };
    const dense = kv_quant.KVQuantConfig.dense;
    const q4 = kv_quant.KVQuantConfig.affine(4);

    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();

    // (a) pending_disk with mismatched quant is skipped; matching quant is followed.
    cache.pending_disk = .{
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = q4 },
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
    };
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
    const q4_hit = (try cache.respelledPrompt(a, &prompt, false, q4, tok.speller())) orelse return error.TestExpectedRespell;
    a.free(q4_hit);
    const s_pending = cache.recordsStamp();
    cache.pending_disk.?.snapshot.config = dense;
    try testing.expect(s_pending != cache.recordsStamp());
    cache.pending_disk.?.deinit(a);
    cache.pending_disk = null;

    // (b) Checked-out RAM entry is skipped and flipping checkout moves recordsStamp.
    try cache.entries.append(a, .{
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    const s_free = cache.recordsStamp();
    prefix_cache_evict.beginCheckout(&cache.entries.items[0], 1, .whole);
    try testing.expect(s_free != cache.recordsStamp());
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
    prefix_cache_evict.endCheckout(&cache.entries.items[0]);
    try testing.expectEqual(s_free, cache.recordsStamp());

    // (c) Media RAM entry is clipped at media_start (or 0 when media_start == null) for text-only prompts,
    // and flipping media / tools flags moves recordsStamp.
    const s_text = cache.recordsStamp();
    cache.entries.items[0].vision_key = 0xBEEF;
    cache.entries.items[0].media_start = 7; // before the merged token at index 7
    try testing.expect(s_text != cache.recordsStamp());
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
    const s_ms7 = cache.recordsStamp();
    cache.entries.items[0].media_start = null; // unknown boundary -> 0 usable tokens
    try testing.expect(s_ms7 != cache.recordsStamp());
    try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
    cache.entries.items[0].vision_key = 0;
    const s_tools0 = cache.recordsStamp();
    cache.entries.items[0].has_tools = true;
    // C1: has_tools no longer partitions respelling, so flipping it keeps recordsStamp stable.
    try testing.expectEqual(s_tools0, cache.recordsStamp());
    cache.entries.items[0].has_tools = false;

    // (d) Arch live record: unready dsv41 record is skipped and flipping ready moves recordsStamp.
    if (comptime prefix_arch.has("dsv41")) {
        const Lives = @import("arch/registry.zig").Mod(.dsv41).PrefixTypes.CacheState;
        const lives = try cache.arch.ensure(.dsv41, Lives, a);
        cache.entries.items[0].quant_config = q4; // exclude RAM entry so only live record can serve
        lives.recs[0].tokens = try a.dupe(u32, &record);
        lives.recs[0].has_tools = false;
        lives.recs[0].quant = dense;
        lives.recs[0].ready = false;
        const s_unready = cache.recordsStamp();
        try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
        lives.recs[0].ready = true;
        try testing.expect(s_unready != cache.recordsStamp());
        const live_hit = (try cache.respelledPrompt(a, &prompt, false, dense, tok.speller())) orelse return error.TestExpectedRespell;
        a.free(live_hit);
        lives.recs[0].quant = q4;
        try testing.expectEqual(@as(?[]u32, null), try cache.respelledPrompt(a, &prompt, false, dense, tok.speller()));
    }
}

test "HotPrefixCache: an entry holding the request's first images restores up to the new one" {
    // An agent turn appends a screenshot to a conversation that already holds
    // one: the previous turn's entry carries the first image's rows, keyed by
    // that image alone, and serves everything before the new image.
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    const P = 99;
    const chain = [_]MediaSpan{ .{ .start = 3, .key = 0xA1 }, .{ .start = 8, .key = 0xB3 } };
    const request = [_]u32{ 1, 2, 3, P, P, 5, 6, 7, P, P, 9 };
    for ([_]u64{ 0xA1, 0xF0 }, 0..) |key, i| {
        try cache.entries.append(testing.allocator, .{
            .tokens = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, P, P, 5, 6, 7, 4 }),
            .has_tools = false,
            .vision_key = key,
            .media_start = 3,
            .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk_mod.KVQuantConfig.dense },
            .last_used = i,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = null,
            .ssm_bytes = 0,
        });
    }
    const dense = kv_quant.KVQuantConfig.dense;
    const m = cache.findBestRestorableMatch(&request, false, chainKey(&chain), 3, &chain, dense, false, null).?;
    try testing.expectEqual(@as(usize, 0), m.idx);
    try testing.expectEqual(@as(usize, 8), m.shared);

    // Foreign pixels under the first placeholder share only the text before it.
    cache.entries.items[0].vision_key = 0xA2;
    try testing.expectEqual(@as(usize, 3), cache.findBestRestorableMatch(&request, false, chainKey(&chain), 3, &chain, dense, false, null).?.shared);
    // Without the chain the old rule holds: the first media row bounds it.
    cache.entries.items[0].vision_key = 0xA1;
    try testing.expectEqual(@as(usize, 3), cache.findBestRestorableMatch(&request, false, chainKey(&chain), 3, &.{}, dense, false, null).?.shared);
}

test "HotPrefixCache: admission credits a retained entry only where the lookup would restore the whole of it" {
    // The credit keeps an entry's tokens out of the pool's count and the entry out of an eviction: for an entry the
    // lookup then rejects, the pool overshoots its cap.
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    const P = 99;
    const dense = kv_quant.KVQuantConfig.dense;
    const tokens = [_]u32{ 1, 2, 3, P, P, 5, 6, 7, 4 };
    try cache.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &tokens),
        .has_tools = false,
        .vision_key = 0xA1,
        .media_start = 3,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = dense },
        .last_used = 0,
        .quant_config = dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    const prompt = tokens ++ [_]u32{ 8, 9 };
    const own: HotPrefixCache.RestoreKey = .{ .has_tools = false, .vision_key = 0xA1, .media_start = 3, .media_chain = &.{}, .quant_config = dense, .require_ssm_checkpoint = false };
    try testing.expectEqual(@as(u64, tokens.len), cache.restoreEntry(&prompt, own).tokens);
    var other = own;
    other.has_tools = true;
    // C1: has_tools toggle preserves 100% prefix restore credit.
    try testing.expectEqual(@as(u64, tokens.len), cache.restoreEntry(&prompt, other).tokens);
    other = own;
    other.quant_config = kv_quant.KVQuantConfig.affine(4);
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&prompt, other).tokens);
    // Other pixels under the same placeholders: the lookup serves the text before them, never the whole entry.
    other = own;
    other.vision_key = 0xA2;
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&prompt, other).tokens);
    try testing.expectEqual(@as(usize, 3), cache.findBestRestorableMatch(&prompt, false, 0xA2, 3, &.{}, dense, false, null).?.shared);
    // Every verdict above is the lookup's own.
    for ([_]HotPrefixCache.RestoreKey{ own, other }) |key| {
        const m = cache.findBestRestorableMatch(&prompt, key.has_tools, key.vision_key, key.media_start, key.media_chain, key.quant_config, false, null);
        try testing.expectEqual(cache.restoreEntry(&prompt, key).tokens != 0, m != null and m.?.shared == tokens.len);
    }
    // A 1-token prompt is declined by lookupImpl (full reuse re-forwards the last token) and earns no admission credit.
    const one_tok = [_]u32{42};
    try cache.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &one_tok),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    const plain: HotPrefixCache.RestoreKey = .{ .has_tools = false, .vision_key = 0, .media_start = null, .media_chain = &.{}, .quant_config = dense, .require_ssm_checkpoint = false };
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&one_tok, plain).tokens);
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&.{}, plain).tokens);
}

test "HotPrefixCache: restoreEntry enforces hybrid checkpoint restorability for shed and terminal-only entries" {
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const hybrid_key: HotPrefixCache.RestoreKey = .{
        .has_tools = false,
        .vision_key = 0,
        .media_start = null,
        .media_chain = &.{},
        .quant_config = dense,
        .require_ssm_checkpoint = true,
    };
    const makeCp = struct {
        fn build(alloc: std.mem.Allocator, positions: []const usize) ![]trunk_mod.SSMCheckpoint {
            const cps = try alloc.alloc(trunk_mod.SSMCheckpoint, positions.len);
            errdefer alloc.free(cps);
            for (positions, 0..) |pos, i| {
                const layers = try alloc.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
                layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
                cps[i] = .{ .pos = pos, .layers = layers };
            }
            return cps;
        }
    }.build;
    const makeEntry = struct {
        fn build(alloc: std.mem.Allocator, id: u64, toks: []const u32, cps: ?[]trunk_mod.SSMCheckpoint) !pc.Entry {
            return .{
                .id = id,
                .tokens = try alloc.dupe(u32, toks),
                .has_tools = false,
                .snapshot = .{ .entries = try alloc.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = alloc, .config = dense },
                .last_used = id,
                .quant_config = dense,
                .kv_bytes = 0,
                .ssm_checkpoints = cps,
                .ssm_bytes = 0,
            };
        }
    }.build;

    const base_toks = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const ext_prompt = base_toks ++ [_]u32{ 70, 80 };

    // (a) Shed checkpoints (`ssm_checkpoints == null`): rejected for hybrid targets even on strict prefix match.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, try makeEntry(a, 1, &base_toks, null));
        try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);
        try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&base_toks, hybrid_key).tokens);
    }

    // (b) Full-length match (`e.tokens.len == prompt.len`) whose only checkpoint is terminal (`pos == prompt.len`):
    // lookupImpl clamps `restore_cap = prompt.len - 1` and rejects it; strict longer prompt still credits it.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, try makeEntry(a, 2, &base_toks, try makeCp(a, &.{base_toks.len})));
        try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&base_toks, hybrid_key).tokens);
        const strict = cache.restoreEntry(&ext_prompt, hybrid_key);
        try testing.expectEqual(@as(u64, 2), strict.id);
        try testing.expectEqual(@as(u64, base_toks.len), strict.tokens);
    }

    // (c) Full-length match WITH an earlier checkpoint (`pos < prompt.len`) IS restorable and credited whole.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, try makeEntry(a, 3, &base_toks, try makeCp(a, &.{ base_toks.len - 2, base_toks.len })));
        const hit = cache.restoreEntry(&base_toks, hybrid_key);
        try testing.expectEqual(@as(u64, 3), hit.id);
        try testing.expectEqual(@as(u64, base_toks.len), hit.tokens);
    }

    // (d) A longer partial entry that lookupImpl picks over a shorter whole-prefix entry earns no credit for the shorter entry.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        const longer_partial = base_toks ++ [_]u32{ 70, 999 };
        try cache.entries.append(a, try makeEntry(a, 4, &base_toks, try makeCp(a, &.{base_toks.len})));
        try cache.entries.append(a, try makeEntry(a, 5, &longer_partial, try makeCp(a, &.{base_toks.len + 1})));
        try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);
    }
}

test "HotPrefixCache: restoreEntry declines SSD-first hybrid entries that restoreWouldPinEntry declines" {
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const hybrid_key: HotPrefixCache.RestoreKey = .{
        .has_tools = false,
        .vision_key = 0,
        .media_start = null,
        .media_chain = &.{},
        .quant_config = dense,
        .require_ssm_checkpoint = true,
    };
    const makeCp = struct {
        fn build(alloc: std.mem.Allocator, pos: usize) ![]trunk_mod.SSMCheckpoint {
            const cps = try alloc.alloc(trunk_mod.SSMCheckpoint, 1);
            errdefer alloc.free(cps);
            const layers = try alloc.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
            layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            cps[0] = .{ .pos = pos, .layers = layers };
            return cps;
        }
    }.build;

    const min_bytes: u64 = 64 * 1024 * 1024;
    var entry_toks: [650]u32 = undefined;
    for (&entry_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var ext_prompt: [660]u32 = undefined;
    @memcpy(ext_prompt[0..650], &entry_toks);
    for (ext_prompt[650..], 0..) |*t, i| t.* = @intCast(2000 + i);

    // Deliverable checkpoint at pos=10 -> 10 * 64 = 640 < 650 (lien in SSD-first mode when kv_bytes >= min_bytes).
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    cache.ssd_first = true;
    cache.restore_pin_min_bytes = min_bytes;
    try cache.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &entry_toks),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = min_bytes,
        .ssm_checkpoints = try makeCp(a, 10),
        .ssm_bytes = 0,
    });

    // SSD-first lien: restoreEntry must return empty (matching lookupImpl).
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&ext_prompt, hybrid_key).id);
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);

    // Below byte floor: NOT a lien -> credited.
    cache.entries.items[0].kv_bytes = min_bytes - 1;
    try testing.expectEqual(@as(u64, 650), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);
    cache.entries.items[0].kv_bytes = min_bytes;

    // Non-SSD-first: lien guard off -> credited.
    cache.ssd_first = false;
    try testing.expectEqual(@as(u64, 650), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);
    cache.ssd_first = true;

    // Deliverable checkpoint at pos=11 -> 11 * 64 = 704 >= 650: NOT a lien -> credited even in SSD-first mode.
    cache.entries.items[0].ssm_checkpoints.?[0].pos = 11;
    try testing.expectEqual(@as(u64, 1), cache.restoreEntry(&ext_prompt, hybrid_key).id);
    try testing.expectEqual(@as(u64, 650), cache.restoreEntry(&ext_prompt, hybrid_key).tokens);
}

test "HotPrefixCache: restore clamps an inflated snapshot to the matched length (sliding mask crash)" {
    // Root cause of a broadcast_shapes crash (mask 16890 vs KV 16892 at ~16K ctx): a snapshot committed with a KV buffer
    // LONGER than its logical token count — PLD/speculative decode leaves stale
    // draft positions in the buffer past the committed step. When the NEXT prompt
    // matches the entry's ENTIRE token sequence but is longer (a partial hit,
    // effective_matched == e.tokens.len < prompt_ids.len), the old truncate guard
    // `final_len < e.tokens.len` was FALSE, so the restored cache offset kept the
    // inflated snapshot length — drifting ahead of the matched length generation
    // tracks. That drift corrupts RoPE and crashes the sliding-window prefill mask.
    const s = mlx.gpuStream();

    var toks: [67]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    const logical_len: usize = 64;

    // Source cache: 64 logical tokens, then 2 STALE tokens (offset 66) — the
    // shape a PLD round leaves behind before commit.
    var src = try KVCache.init(testing.allocator, 2);
    defer src.deinit();
    try testFillCache(&src, s, 2, @intCast(logical_len));
    try testFillCache(&src, s, 2, 2); // stale draft tail → offset 66
    try testing.expectEqual(@as(usize, 66), src.step);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    // Commit with the LOGICAL token count (64) — but the snapshot carries 66.
    _ = try hc.commit(&src, toks[0..logical_len], false);

    // Reuse with a prompt that matches all 64 entry tokens but is LONGER (67):
    // effective_matched == e.tokens.len == 64 < prompt_ids.len — the crash path.
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&dst, &moe_off, null, s, &toks, false, 0, null, null);

    try testing.expect(!res.full_match);
    try testing.expectEqual(@as(usize, 64), res.matched);
    // The invariant: restored cache offset == matched length, NOT the inflated 66.
    try testing.expectEqual(@as(usize, 64), moe_off);
    try testing.expectEqual(@as(usize, 64), dst.step);
    for (dst.entries) |*e| {
        try testing.expect(e.initialized);
        try testing.expectEqual(@as(usize, 64), e.offset); // clamped, not 66
    }
}

test "prefix cache: DFlash assistant context round-trips, clamped to the trunk's matched length" {
    const s = mlx.gpuStream();
    var toks: [64]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 5);

    // Trunk KV for 64 tokens; the assistant context covers the same span but
    // starts at 10 (the committing request was itself a partial cache hit).
    var trunk = try KVCache.init(testing.allocator, 2);
    defer trunk.deinit();
    try testFillCache(&trunk, s, 2, 64);
    var assist = try KVCache.init(testing.allocator, 2);
    defer assist.deinit();
    try testFillCache(&assist, s, 2, 54);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithSsm(&trunk, &toks, false, null, .{ .cache = &assist, .base_pos = 10 }, null);
    // The assistant context is billed like SSM state, so the memory cap sees it.
    try testing.expect(hc.entries.items[0].dflash_bytes > 0);
    try testing.expect(hc.entries.items[0].kv_bytes > hc.entries.items[0].dflash_bytes);

    // A shorter prompt that the entry fully covers: the full-match path
    // re-forwards the last token, so the trunk lands at 31 and the assistant
    // context must be clamped to 31-10 = 21 — absLen == matched, or the first
    // round's `dctx.absLen() == anchor_pos` assert fires.
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var dfl = try KVCache.init(testing.allocator, 2);
    defer dfl.deinit();
    var moe_off: usize = 0;
    var base: usize = 0;
    const res = try hc.lookupAndRestore(
        &dst,
        &moe_off,
        null,
        s,
        toks[0..32],
        false,
        0,
        .{ .cache = &dfl, .base_pos = &base },
        null,
    );
    try testing.expect(res.full_match);
    try testing.expectEqual(@as(usize, 31), res.matched);
    try testing.expectEqual(@as(?usize, 10), res.dflash_base);
    try testing.expectEqual(@as(usize, 10), base);
    try testing.expectEqual(@as(usize, 21), dfl.step);
    try testing.expectEqual(base + dfl.step, res.matched);

    // An entry with no assistant payload leaves the target untouched, and the
    // caller is told so — a blind start is a valid outcome, never a wrong one.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc2.deinit();
    _ = try hc2.commit(&trunk, &toks, false);
    var dst2 = try KVCache.init(testing.allocator, 2);
    defer dst2.deinit();
    var dfl2 = try KVCache.init(testing.allocator, 2);
    defer dfl2.deinit();
    var moe_off2: usize = 0;
    var base2: usize = 7;
    const res2 = try hc2.lookupAndRestore(
        &dst2,
        &moe_off2,
        null,
        s,
        toks[0..32],
        false,
        0,
        .{ .cache = &dfl2, .base_pos = &base2 },
        null,
    );
    try testing.expectEqual(@as(usize, 31), res2.matched);
    try testing.expectEqual(@as(?usize, null), res2.dflash_base);
    try testing.expectEqual(@as(usize, 0), dfl2.step);
    try testing.expectEqual(@as(usize, 7), base2); // untouched
}

test "prefix cache: MTP committed history round-trips, clamped; a history ending short is declined" {
    // Same DflashSnap machinery, second Entry field: the head's history is
    // built from trunk hiddens and a restore forwards nothing, so without
    // this every reused prefix drafts blind (~70 -> ~38 tok/s on warm echo).
    // Unlike the trunk KV, a history that ends BEFORE the
    // matched cursor cannot be adopted — the missing tail's hiddens are
    // unrecoverable, and a gap right below the generation point is worse
    // than a blind start.
    const s = mlx.gpuStream();
    var toks: [64]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 5);

    var trunk = try KVCache.init(testing.allocator, 2);
    defer trunk.deinit();
    try testFillCache(&trunk, s, 2, 64);
    // Committed history covers 60 of the 64 tokens (the deferred-stash lag).
    var hist = try KVCache.init(testing.allocator, 1);
    defer hist.deinit();
    try testFillCache(&hist, s, 1, 60);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithSsm(&trunk, &toks, false, null, null, .{ .cache = &hist, .base_pos = 0 });
    try testing.expect(hc.entries.items[0].mtp_bytes > 0);
    try testing.expect(hc.entries.items[0].kv_bytes > hc.entries.items[0].mtp_bytes);

    // Shorter prompt fully covered by the entry: full-match arm lands the
    // trunk at 31 and the history clamps to 31 (base 0).
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var mtp_dst = try KVCache.init(testing.allocator, 1);
    defer mtp_dst.deinit();
    var moe_off: usize = 0;
    var base: usize = 99;
    const res = try hc.lookupAndRestore(&dst, &moe_off, null, s, toks[0..32], false, 0, null, .{ .cache = &mtp_dst, .base_pos = &base });
    try testing.expect(res.full_match);
    try testing.expectEqual(@as(usize, 31), res.matched);
    try testing.expectEqual(@as(?usize, 0), res.mtp_base);
    try testing.expectEqual(@as(usize, 0), base);
    try testing.expectEqual(@as(usize, 31), mtp_dst.step);
    try testing.expectEqual(base + mtp_dst.step, res.matched);

    // Full 64-token re-issue: matched 63 > the 60 the history covers →
    // declined, target untouched, caller starts blind.
    var dst2 = try KVCache.init(testing.allocator, 2);
    defer dst2.deinit();
    var mtp2 = try KVCache.init(testing.allocator, 1);
    defer mtp2.deinit();
    var moe2: usize = 0;
    var base2: usize = 7;
    const res2 = try hc.lookupAndRestore(&dst2, &moe2, null, s, &toks, false, 0, null, .{ .cache = &mtp2, .base_pos = &base2 });
    try testing.expectEqual(@as(usize, 63), res2.matched);
    try testing.expectEqual(@as(?usize, null), res2.mtp_base);
    try testing.expectEqual(@as(usize, 0), mtp2.step);
    try testing.expectEqual(@as(usize, 7), base2); // untouched
}

test "a hot entry holds a ringed layer's retained rows, not the ring buffer's capacity" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4; // layer 0 global, 1..3 sliding
    const prompt_len: u32 = 700; // past the ring cap, so a compaction has run
    const chunk: u32 = 64;

    var toks: [prompt_len]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    live.setSwaRing(window);
    try ringFill(&live, s, n_layers, window, 0, prompt_len, chunk);

    // The ring buffer is allocated at its cap from the first token, so the
    // rows past `offset` are rows no restore can ever read.
    var want_bytes: u64 = 0;
    var ring_rows: usize = 0;
    var ring_cap: usize = 0;
    for (live.entries) |*e| {
        if (!e.initialized) continue;
        const cap: usize = @intCast(mlx.getShape(e.keys.array)[2]);
        if (e.ringed) {
            ring_rows = e.offset;
            ring_cap = cap;
        }
        const rows: u64 = if (e.ringed) @intCast(e.offset) else @intCast(cap);
        want_bytes += rows * (ringRowBytes(e.keys.array) + ringRowBytes(e.values.array));
    }
    try testing.expect(ring_rows > 0 and ring_rows < ring_cap);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithState(&live, &toks, false, 0, null, null, null);
    try testing.expectEqual(want_bytes, hc.current_kv_bytes);

    // A restore off that entry must still rebuild a ring and keep appending:
    // the reference cache walks the same absolute rows and never snapshots.
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &toks, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt_len - 1), hit.matched);

    var ref = try KVCache.init(testing.allocator, n_layers);
    defer ref.deinit();
    ref.setSwaRing(window);
    try ringFill(&ref, s, n_layers, window, 0, prompt_len + chunk, chunk);
    try ringFill(&restored, s, n_layers, window, @intCast(hit.matched), prompt_len + chunk, prompt_len + chunk);

    var li: u32 = 0;
    while (li < n_layers) : (li += 1) {
        var rv = try ringWriteLayer(&ref, s, li, prompt_len + chunk, 1, window);
        defer rv.deinit();
        var sv = try ringWriteLayer(&restored, s, li, prompt_len + chunk, 1, window);
        defer sv.deinit();
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.k, sv.k, s));
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.v, sv.v, s));
        try testing.expectEqual(ref.absSeqLen(li), restored.absSeqLen(li));
    }
}

test "a commit that records the live state for the SSD tier gives its RAM entry the record's rows, not a second copy" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt_len: u32 = 700;
    var toks: [prompt_len]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    live.setSwaRing(window);
    try ringFill(&live, s, n_layers, window, 0, prompt_len, 64);

    // Without spare ring capacity both snapshots would share the live buffers and the test could not tell a copy.
    for (live.entries) |*l| {
        if (l.ringed) try testing.expect(l.offset < KVCache.bufferCapacity(l.keys.array));
    }

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-record-share", 0, 128);
    defer hc.deinit();
    _ = try hc.commitWithState(&live, &toks, false, 0, null, null, null);

    const record = &hc.pending_disk.?.snapshot;
    const entry = &hc.entries.items[0].snapshot;
    var ringed: usize = 0;
    for (record.entries, entry.entries) |*r, *e| {
        if (!r.ringed) continue;
        ringed += 1;
        try testing.expectEqual(mlx.mlx_array_data_uint8(r.keys.array), mlx.mlx_array_data_uint8(e.keys.array));
        try testing.expectEqual(mlx.mlx_array_data_uint8(r.values.array), mlx.mlx_array_data_uint8(e.values.array));
    }
    try testing.expect(ringed > 0);
}

test "a ringed entry restores at its prompt-end checkpoint when the next turn diverges past the ring" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4; // layer 0 global, 1..3 sliding
    const prompt: u32 = 700;
    const reply: u32 = 600;

    var toks: [prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    const cp = try ringTurn(&live, s, n_layers, window, prompt, reply);

    var end = try live.snapshotRetained(s);
    const end_bytes = HotPrefixCache.snapshotBytes(&end);
    end.deinit();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithRing(&live, &toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });
    // The bill: the window plus the backoff, per sliding layer, at the entry's KV width.
    var cp_bytes: u64 = 0;
    for (live.entries) |*e| {
        if (e.ringed) cp_bytes += (window + model_mod.ModelConfig.SWA_RING_CHECKPOINT_BACKOFF) * (ringRowBytes(e.keys.array) + ringRowBytes(e.values.array));
    }
    try testing.expectEqual(end_bytes + cp_bytes, hc.current_kv_bytes);

    // The next turn keeps the prompt and its first generated token, then diverges (the
    // template re-renders the reply), far below what the ring kept at the entry's end.
    var next: [prompt + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
    for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), hit.matched);

    var ref = try KVCache.init(testing.allocator, n_layers);
    defer ref.deinit();
    ref.setSwaRing(window);
    try ringFill(&ref, s, n_layers, window, 0, prompt + 40, 64);
    try ringFill(&restored, s, n_layers, window, prompt, prompt + 40, 40);
    var li: u32 = 0;
    while (li < n_layers) : (li += 1) {
        var rv = try ringWriteLayer(&ref, s, li, prompt + 40, 1, window);
        defer rv.deinit();
        var sv = try ringWriteLayer(&restored, s, li, prompt + 40, 1, window);
        defer sv.deinit();
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.k, sv.k, s));
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.v, sv.v, s));
        try testing.expectEqual(ref.absSeqLen(li), restored.absSeqLen(li));
    }

    // A divergence below the checkpoint's rows is still un-restorable and cold-prefills.
    var edited: [prompt]u32 = undefined;
    @memcpy(edited[0 .. prompt - 40], toks[0 .. prompt - 40]);
    for (edited[prompt - 40 ..], 0..) |*t, i| t.* = @intCast(800_000 + i);
    var cold = try KVCache.init(testing.allocator, n_layers);
    defer cold.deinit();
    cold.setSwaRing(window);
    const miss = try hc.lookupAndRestore(&cold, &moe_off, null, s, &edited, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), miss.matched);
}

test "a ring checkpoint restore below the floor cold-prefills" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const reply: u32 = 600;
    const cases = [_]struct { prompt: u32, shared: u32, want: usize }{
        // A short prompt's checkpoint covers it from row 0, so a shared chat header is servable.
        .{ .prompt = 24, .shared = 3, .want = 0 },
        .{ .prompt = RING_RESTORE_MIN_TOKENS + 20, .shared = RING_RESTORE_MIN_TOKENS + 21, .want = RING_RESTORE_MIN_TOKENS + 20 },
    };
    for (cases) |c| {
        var toks: [RING_RESTORE_MIN_TOKENS + 20 + reply]u32 = undefined;
        for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
        var live = try KVCache.init(testing.allocator, n_layers);
        defer live.deinit();
        const cp = try ringTurn(&live, s, n_layers, window, c.prompt, reply);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        _ = try hc.commitWithRing(&live, toks[0 .. c.prompt + reply], false, 0, 0, null, null, null, null, c.prompt, .{ .prompt_end = cp });

        var next: [RING_RESTORE_MIN_TOKENS + 60]u32 = undefined;
        @memcpy(next[0..c.shared], toks[0..c.shared]);
        for (next[c.shared..], 0..) |*t, i| t.* = @intCast(900_000 + i);
        var restored = try KVCache.init(testing.allocator, n_layers);
        defer restored.deinit();
        restored.setSwaRing(window);
        var moe_off: usize = 0;
        const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
        try testing.expectEqual(c.want, hit.matched);
    }
}

test "a restore declined at the ring clamp leaves its entry's recency alone" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    // Two sessions that share only a chat header, the older one committed first.
    for ([_]u32{ 0, 500_000 }) |offset| {
        var toks: [prompt + reply]u32 = undefined;
        for (&toks, 0..) |*t, i| t.* = if (i < 3) @intCast(i + 1) else @intCast(offset + i + 1);
        var live = try KVCache.init(testing.allocator, n_layers);
        defer live.deinit();
        const cp = try ringTurn(&live, s, n_layers, window, prompt, reply);
        _ = try hc.commitWithRing(&live, &toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });
    }
    const before = [_]u64{ hc.entries.items[0].last_used, hc.entries.items[1].last_used };
    try testing.expect(before[0] < before[1]);

    // A request sharing only the header lands on one of them and declines at the clamp.
    var header_only: [prompt]u32 = undefined;
    for (&header_only, 0..) |*t, i| t.* = if (i < 3) @intCast(i + 1) else @intCast(900_000 + i);
    var cold = try KVCache.init(testing.allocator, n_layers);
    defer cold.deinit();
    cold.setSwaRing(window);
    var moe_off: usize = 0;
    const miss = try hc.lookupAndRestore(&cold, &moe_off, null, s, &header_only, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), miss.matched);
    // A restore that did not happen is not a use: promoted, the older entry made the newer one the eviction victim.
    try testing.expectEqual(before[0], hc.entries.items[0].last_used);
    try testing.expectEqual(before[1], hc.entries.items[1].last_used);
}

test "ringed candidates rank by restorable position, not raw match" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    const short: u32 = 400;

    var toks: [prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    // The longer raw match carries no checkpoint, so its ring cannot reach the divergence.
    var long = try KVCache.init(testing.allocator, n_layers);
    defer long.deinit();
    if (try ringTurn(&long, s, n_layers, window, prompt, reply)) |cp| {
        var doomed = cp;
        doomed.deinit();
    }
    _ = try hc.commitWithState(&long, &toks, false, 0, null, null, null);
    var shorter = try KVCache.init(testing.allocator, n_layers);
    defer shorter.deinit();
    shorter.setSwaRing(window);
    try ringFill(&shorter, s, n_layers, window, 0, short, 64);
    _ = try hc.commitWithState(&shorter, toks[0..short], false, 0, null, null, null);

    var next: [prompt + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
    for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, short), hit.matched);
}

/// A ring checkpoint with no rows; `mark` tells two at one position apart.
fn stubRingCp(step: usize, mark: usize) !KVCacheSnapshot {
    const entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 1);
    entries[0] = trunk_mod.newEmptyKVEntry();
    entries[0].offset = mark;
    return .{ .entries = entries, .step = step, .allocator = testing.allocator, .config = kv_quant.KVQuantConfig.dense };
}

fn stubRingCps(steps: []const usize, mark: usize) ![]KVCacheSnapshot {
    const out = try testing.allocator.alloc(KVCacheSnapshot, steps.len);
    for (out, steps) |*o, st| o.* = try stubRingCp(st, mark);
    return out;
}

test "ring checkpoints merge ascending, a tie keeps the newer, and past RING_CHECKPOINT_MAX the interior thins: the lowest and the newest stay" {
    const merged = (try HotPrefixCache.mergeRingCps(
        testing.allocator,
        try stubRingCps(&.{ 100, 300, 500, 1100, 1300, 1500 }, 1),
        try stubRingCps(&.{ 300, 1700, 1900, 2100, 2300 }, 2),
    )).?;
    defer HotPrefixCache.freeRingCps(testing.allocator, merged);
    try testing.expectEqual(RING_CHECKPOINT_MAX, merged.len);
    try testing.expectEqual(@as(usize, 100), merged[0].step);
    try testing.expectEqual(@as(usize, 2100), merged[merged.len - 2].step);
    try testing.expectEqual(@as(usize, 2300), merged[merged.len - 1].step);
    for (merged[0 .. merged.len - 1], merged[1..]) |a, b| try testing.expect(a.step < b.step);
    for (merged) |cp| {
        if (cp.step == 300) try testing.expectEqual(@as(usize, 2), cp.entries[0].offset);
    }

    const small = (try HotPrefixCache.mergeRingCps(testing.allocator, try stubRingCps(&.{ 100, 500 }, 1), try stubRingCps(&.{ 300, 500 }, 2))).?;
    defer HotPrefixCache.freeRingCps(testing.allocator, small);
    try testing.expectEqual(@as(usize, 3), small.len);
    for (small, [_]usize{ 100, 300, 500 }, [_]usize{ 1, 2, 2 }) |cp, step, mark| {
        try testing.expectEqual(step, cp.step);
        try testing.expectEqual(mark, cp.entries[0].offset);
    }
    try testing.expectEqual(@as(?[]KVCacheSnapshot, null), try HotPrefixCache.mergeRingCps(testing.allocator, null, null));

    // An inheritance shares what lies at or below the fork, thinned the same way.
    const src = try stubRingCps(&.{ 100, 300, 500, 700, 900, 1100, 1300, 1500, 1700, 1900 }, 1);
    defer HotPrefixCache.freeRingCps(testing.allocator, src);
    const shared = (try HotPrefixCache.shareRingCpsUpTo(testing.allocator, src, 1800, null)).?;
    defer HotPrefixCache.freeRingCps(testing.allocator, shared);
    try testing.expectEqual(RING_CHECKPOINT_MAX, shared.len);
    try testing.expectEqual(@as(usize, 100), shared[0].step);
    try testing.expectEqual(@as(usize, 1700), shared[shared.len - 1].step);
}

/// A ring checkpoint whose one entry holds 4 bf16 rows of 8 in K and in V.
fn sizedRingCp(step: usize) !KVCacheSnapshot {
    var cp = try stubRingCp(step, 0);
    errdefer cp.deinit();
    const e = &cp.entries[0];
    var keys = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&keys, &[_]c_int{ 1, 1, 4, 8 }, 4, .bfloat16, mlx.gpuStream()));
    e.keys = mlx_pages.InPlace.adopt(keys, .paged);
    var values = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&values, &[_]c_int{ 1, 1, 4, 8 }, 4, .bfloat16, mlx.gpuStream()));
    e.values = mlx_pages.InPlace.adopt(values, .paged);
    e.initialized = true;
    return cp;
}

test "a ring checkpoint list sheds bytes toward its lowest and its newest" {
    const bytes_each: u64 = 2 * 4 * 8 * 2;
    const cps = try testing.allocator.alloc(KVCacheSnapshot, 5);
    var made: usize = 0;
    errdefer {
        for (cps[0..made]) |*c| c.deinit();
        testing.allocator.free(cps);
    }
    for (cps, [_]usize{ 100, 300, 500, 700, 900 }) |*c, step| {
        c.* = try sizedRingCp(step);
        made += 1;
    }
    const kept = (try HotPrefixCache.thinRingCps(testing.allocator, cps, RING_CHECKPOINT_MAX, 3 * bytes_each)).?;
    defer HotPrefixCache.freeRingCps(testing.allocator, kept);
    try testing.expectEqual(@as(usize, 2), kept.len);
    try testing.expectEqual(@as(usize, 100), kept[0].step);
    try testing.expectEqual(@as(usize, 900), kept[1].step);
}

test "ring marks sit at the message starts a prefill forwards, thinned to RING_MARKS_MAX keeping the first and the last" {
    const im: u32 = 7;
    var prompt: [2000]u32 = @splat(1);
    for ([_]usize{ 0, 40, 300, 500, 900, 1100, 1300, 1985 }) |p| prompt[p] = im;
    var buf: [RING_MARKS_MAX]usize = undefined;
    // Under the restore floor and inside the prompt end's own reach are skipped.
    try testing.expectEqualSlices(usize, &.{ 300, 500, 900, 1300 }, ringMarkPositions(&prompt, 0, im, &buf));
    // A restored prefix is already in the cache: only the tail past it is marked.
    try testing.expectEqualSlices(usize, &.{ 900, 1100, 1300 }, ringMarkPositions(&prompt, 500, im, &buf));
    try testing.expectEqual(@as(usize, 0), ringMarkPositions(&prompt, 0, 99, &buf).len);
    try testing.expectEqual(@as(usize, 0), ringMarkPositions(prompt[0..60], 0, im, &buf).len);
}

test "a slot's ring restore points are freed by the slot and by a commit that cannot take them" {
    var held: SlotRingCps = .{ .fork = try stubRingCp(10, 0), .prompt_end = try stubRingCp(90, 0) };
    held.marks[0] = try stubRingCp(50, 0);
    held.n_marks = 1;
    held.deinit();
    try testing.expectEqual(@as(usize, 0), held.n_marks);

    var cps: SlotRingCps = .{ .fork = try stubRingCp(10, 0), .prompt_end = try stubRingCp(90, 0) };
    cps.marks[0] = try stubRingCp(50, 0);
    cps.marks[1] = try stubRingCp(70, 0);
    cps.n_marks = 2;
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    try testing.expectEqual(@as(?[]KVCacheSnapshot, null), HotPrefixCache.ownRingCps(failing.allocator(), cps));

    var ok: SlotRingCps = .{ .fork = try stubRingCp(10, 0), .prompt_end = try stubRingCp(90, 0) };
    ok.marks[0] = try stubRingCp(50, 0);
    ok.n_marks = 1;
    const owned = HotPrefixCache.ownRingCps(testing.allocator, ok).?;
    defer HotPrefixCache.freeRingCps(testing.allocator, owned);
    try testing.expectEqual(@as(usize, 3), owned.len);
    for (owned, [_]usize{ 10, 50, 90 }) |cp, step| try testing.expectEqual(step, cp.step);
}

test "a new session sharing only another's preamble restores at the message mark that prefill took" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const preamble: u32 = 500;
    const prompt: u32 = 800;
    const reply: u32 = 600;

    var toks: [prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    live.setSwaRing(window);
    var cps: SlotRingCps = .{};
    defer cps.deinit();
    // The second mark lies past what this prefill forwards, so it never fills.
    cps.armMarks(&live, &.{ preamble, prompt + 10 });
    try testing.expectEqual(@as(usize, 2), cps.n_marks);
    live.ring_marks = cps.markSlice();
    // 300-row writes: the one that crosses the mark also compacts the ring past it.
    try ringFill(&live, s, n_layers, window, 0, prompt, 300);
    live.ring_marks = &.{};
    cps.keepCompleteMarks(&live);
    try testing.expectEqual(@as(usize, 1), cps.n_marks);
    cps.prompt_end = try live.ringCheckpoint(prompt, s);
    try ringFill(&live, s, n_layers, window, prompt, prompt + reply, 16);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    const moved = cps;
    cps = .{};
    _ = try hc.commitWithRing(&live, &toks, false, 0, 0, null, null, null, null, prompt, moved);
    try testing.expectEqual(@as(usize, 2), hc.entries.items[0].ring_cps.?.len);

    // Same preamble and message header, then another task.
    var next: [prompt]u32 = undefined;
    @memcpy(next[0 .. preamble + 3], toks[0 .. preamble + 3]);
    for (next[preamble + 3 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, preamble), hit.matched);

    var ref = try KVCache.init(testing.allocator, n_layers);
    defer ref.deinit();
    ref.setSwaRing(window);
    try ringFill(&ref, s, n_layers, window, 0, prompt, 64);
    try ringFill(&restored, s, n_layers, window, preamble, prompt, 64);
    var li: u32 = 0;
    while (li < n_layers) : (li += 1) {
        var rv = try ringWriteLayer(&ref, s, li, prompt, 1, window);
        defer rv.deinit();
        var sv = try ringWriteLayer(&restored, s, li, prompt, 1, window);
        defer sv.deinit();
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.k, sv.k, s));
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.v, sv.v, s));
        try testing.expectEqual(ref.absSeqLen(li), restored.absSeqLen(li));
    }
}

test "a slot holding every ring restore point it may bills SLOT_RING_CHECKPOINTS checkpoints" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    live.setSwaRing(window);
    var cps: SlotRingCps = .{};
    defer cps.deinit();
    try ringFill(&live, s, n_layers, window, 0, 400, 64);
    cps.fork = try live.ringCheckpoint(400, s);
    cps.armMarks(&live, &.{ 700, 1000, 1300, 1600, 1700 });
    try testing.expectEqual(RING_MARKS_MAX, cps.n_marks);
    live.ring_marks = cps.markSlice();
    try ringFill(&live, s, n_layers, window, 400, 1900, 256);
    live.ring_marks = &.{};
    cps.keepCompleteMarks(&live);
    cps.prompt_end = try live.ringCheckpoint(1900, s);
    try testing.expectEqual(RING_MARKS_MAX, cps.n_marks);

    var cp_bytes: u64 = 0;
    for (live.entries) |*e| {
        if (e.ringed) cp_bytes += (window + model_mod.ModelConfig.SWA_RING_CHECKPOINT_BACKOFF) * (ringRowBytes(e.keys.array) + ringRowBytes(e.values.array));
    }
    try testing.expectEqual(@as(u64, SLOT_RING_CHECKPOINTS) * cp_bytes, cps.bytes());
}

test "an entry extended in place keeps its older ring checkpoints" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    const turn2 = prompt + reply + 100;

    var toks: [turn2 + 300]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    const cp = try ringTurn(&live, s, n_layers, window, prompt, reply);
    _ = try hc.commitWithRing(&live, toks[0 .. prompt + reply], false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });

    // A client that sends the whole reply back extends the entry, which the commit replaces.
    var ext = try KVCache.init(testing.allocator, n_layers);
    defer ext.deinit();
    ext.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&ext, &moe_off, null, s, toks[0..turn2], false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt + reply), hit.matched);
    try ringFill(&ext, s, n_layers, window, prompt + reply, turn2, 64);
    var cp2 = try ext.ringCheckpoint(turn2, s);
    errdefer if (cp2) |*c| c.deinit();
    try ringFill(&ext, s, n_layers, window, turn2, toks.len, 16);
    const moved = cp2;
    cp2 = null;
    _ = try hc.commitWithRing(&ext, &toks, false, 0, 0, null, null, null, null, turn2, .{ .prompt_end = moved });
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, 2), hc.entries.items[0].ring_cps.?.len);

    // A turn diverging right after the first prompt still restores there.
    var next: [prompt + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
    for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    const again = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), again.matched);
}

/// Bytes one row of `e`'s K and V bill, from their own shapes.
fn ringEntryRowBytes(e: *const trunk_mod.KVCacheEntry) u64 {
    return ringRowBytes(e.keys.array) + ringRowBytes(e.values.array);
}

/// The next turn's first write through both caches: identical views prove the restore.
fn ringExpectSameNext(ref: *KVCache, restored: *KVCache, s: mlx.mlx_stream, n_layers: u32, window: u32, at: u32) !void {
    var li: u32 = 0;
    while (li < n_layers) : (li += 1) {
        var rv = try ringWriteLayer(ref, s, li, at, 1, window);
        defer rv.deinit();
        var sv = try ringWriteLayer(restored, s, li, at, 1, window);
        defer sv.deinit();
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.k, sv.k, s));
        try testing.expectEqual(@as(f32, 0), try trunk_helpers_test.maxAbsDiffF32(rv.v, sv.v, s));
        try testing.expectEqual(ref.absSeqLen(li), restored.absSeqLen(li));
    }
}

test "an oversized ringed entry trims to its end: the ring is a constant, not a per-token price" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4; // layer 0 global, 1..3 sliding
    const prompt: u32 = 2000;

    var toks: [prompt]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    live.setSwaRing(window);
    try ringFill(&live, s, n_layers, window, 0, prompt, 64);

    // The global layer's buffer holds spare capacity past its rows, as a reservation does.
    var probe = try live.snapshotRetained(s);
    const cap: u64 = @intCast(mlx.getShape(probe.entries[0].keys.array)[2]);
    const rows_bytes = HotPrefixCache.snapshotBytes(&probe) - (cap - prompt) * ringEntryRowBytes(&probe.entries[0]);
    probe.deinit();
    try testing.expect(cap > prompt);

    // Room for the rows, not the capacity they sit in.
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, rows_bytes);
    defer hc.deinit();
    const status = try hc.commitWithState(&live, &toks, false, 0, null, null, null);
    try testing.expectEqual(std.meta.Tag(CommitStatus).ok, std.meta.activeTag(status));
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, prompt), hc.entries.items[0].tokens.len);
    try testing.expectEqual(rows_bytes, hc.current_kv_bytes);

    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &toks, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt - 1), hit.matched);
    var ref = try KVCache.init(testing.allocator, n_layers);
    defer ref.deinit();
    ref.setSwaRing(window);
    try ringFill(&ref, s, n_layers, window, 0, prompt + 64, 64);
    try ringFill(&restored, s, n_layers, window, @intCast(hit.matched), prompt + 64, prompt + 64);
    try ringExpectSameNext(&ref, &restored, s, n_layers, window, prompt + 64);
}

test "an oversized ringed entry trims to the highest ring checkpoint that fits, and declines below every one" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 2000;
    const reply: u32 = 600;

    var toks: [prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    const cp = try ringTurn(&live, s, n_layers, window, prompt, reply);
    const cp_bytes = HotPrefixCache.snapshotBytes(&cp.?);
    var probe = try live.snapshotRetained(s);
    const global_row = ringEntryRowBytes(&probe.entries[0]);
    probe.deinit();

    // The prompt's global rows plus the checkpoint's window: the entry ends where the checkpoint is.
    const budget = prompt * global_row + cp_bytes;
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    const status = try hc.commitWithRing(&live, &toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });
    try testing.expectEqual(std.meta.Tag(CommitStatus).ok, std.meta.activeTag(status));
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, prompt), hc.entries.items[0].tokens.len);
    try testing.expect(hc.entries.items[0].ring_cps == null);
    try testing.expectEqual(budget, hc.current_kv_bytes);

    // The next turn keeps the prompt and diverges after it.
    var next: [prompt + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
    for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), hit.matched);
    var ref = try KVCache.init(testing.allocator, n_layers);
    defer ref.deinit();
    ref.setSwaRing(window);
    try ringFill(&ref, s, n_layers, window, 0, prompt + 40, 64);
    try ringFill(&restored, s, n_layers, window, prompt, prompt + 40, 40);
    try ringExpectSameNext(&ref, &restored, s, n_layers, window, prompt + 40);

    // No room for the checkpoint's window: nothing restorable fits.
    var live2 = try KVCache.init(testing.allocator, n_layers);
    defer live2.deinit();
    const cp2 = try ringTurn(&live2, s, n_layers, window, prompt, reply);
    var tight = HotPrefixCache.initWithMem(testing.allocator, 4, prompt * global_row);
    defer tight.deinit();
    const declined = try tight.commitWithRing(&live2, &toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp2 });
    try testing.expectEqual(std.meta.Tag(CommitStatus).declined, std.meta.activeTag(declined));
    try testing.expectEqual(@as(usize, 0), tight.entries.items.len);
}

test "a replacement over the budget sheds its lowest ring checkpoints before the entry" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    const turn2 = prompt + reply + 100;

    var toks: [turn2 + 300]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    // Turn 2's cache first, to price a budget that holds it and its own checkpoint.
    var ext = try KVCache.init(testing.allocator, n_layers);
    defer ext.deinit();
    ext.setSwaRing(window);
    try ringFill(&ext, s, n_layers, window, 0, turn2, 64);
    var cp2 = try ext.ringCheckpoint(turn2, s);
    errdefer if (cp2) |*c| c.deinit();
    try ringFill(&ext, s, n_layers, window, turn2, toks.len, 16);
    var probe = try ext.snapshotRetained(s);
    const alone = HotPrefixCache.snapshotBytes(&probe) + HotPrefixCache.snapshotBytes(&cp2.?);
    probe.deinit();

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, alone);
    defer hc.deinit();
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    const cp = try ringTurn(&live, s, n_layers, window, prompt, reply);
    _ = try hc.commitWithRing(&live, toks[0 .. prompt + reply], false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);

    // Turn 2 extends the entry, and the merge brings turn 1's checkpoint along: one too many.
    const moved = cp2;
    cp2 = null;
    const status = try hc.commitWithRing(&ext, &toks, false, 0, 0, null, null, null, null, turn2, .{ .prompt_end = moved });
    try testing.expectEqual(std.meta.Tag(CommitStatus).ok, std.meta.activeTag(status));
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, toks.len), hc.entries.items[0].tokens.len);
    try testing.expectEqual(@as(usize, 1), hc.entries.items[0].ring_cps.?.len);
    try testing.expectEqual(@as(usize, turn2), hc.entries.items[0].ring_cps.?[0].step);
    try testing.expectEqual(alone, hc.current_kv_bytes);
}

test "a ring checkpoint taken at the restore keeps the fork when the donor is evicted before the commit" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    const fork_prompt = prompt + 100 + 330;

    var toks: [fork_prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 1, 0);
    defer hc.deinit();
    var donor = try KVCache.init(testing.allocator, n_layers);
    defer donor.deinit();
    const donor_cp = try ringTurn(&donor, s, n_layers, window, prompt, reply);
    var donor_toks: [prompt + reply]u32 = undefined;
    @memcpy(donor_toks[0..prompt], toks[0..prompt]);
    for (donor_toks[prompt..], 0..) |*t, i| t.* = @intCast(700_000 + i);
    _ = try hc.commitWithRing(&donor, &donor_toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = donor_cp });

    var fork = try KVCache.init(testing.allocator, n_layers);
    defer fork.deinit();
    fork.setSwaRing(window);
    var moe_off: usize = 0;
    const fork_hit = try hc.lookupAndRestore(&fork, &moe_off, null, s, toks[0..fork_prompt], false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), fork_hit.matched);
    var at_restore = try fork.ringCheckpoint(fork_hit.matched, s);
    errdefer if (at_restore) |*c| c.deinit();
    try ringFill(&fork, s, n_layers, window, prompt, fork_prompt, 64);
    var at_end = try fork.ringCheckpoint(fork_prompt, s);
    errdefer if (at_end) |*c| c.deinit();
    try ringFill(&fork, s, n_layers, window, fork_prompt, fork_prompt + reply, 16);

    // Another slot commits first and the count cap evicts the donor: nothing is left to inherit.
    var other = try KVCache.init(testing.allocator, n_layers);
    defer other.deinit();
    other.setSwaRing(window);
    try ringFill(&other, s, n_layers, window, 0, 300, 64);
    var other_toks: [300]u32 = undefined;
    for (&other_toks, 0..) |*t, i| t.* = @intCast(500_000 + i);
    _ = try hc.commitWithState(&other, &other_toks, false, 0, null, null, null);
    const cps: SlotRingCps = .{ .fork = at_restore, .prompt_end = at_end };
    at_restore = null;
    at_end = null;
    _ = try hc.commitWithRing(&fork, &toks, false, 0, 0, null, null, null, null, fork_prompt, cps);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, 2), hc.entries.items[0].ring_cps.?.len);

    var next: [prompt + 100 + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 100], toks[0 .. prompt + 100]);
    for (next[prompt + 100 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), hit.matched);
    try expectRingContinuesCold(&restored, s, n_layers, window, prompt, next.len);
}

test "a fork entry keeps its donor's ring checkpoint, so evicting the donor still restores at the fork" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;
    const tail: u32 = 100; // the conversation past the donor's prompt (its reply, re-rendered)
    const reminder: u32 = 330;
    const fork_prompt = prompt + tail + reminder;

    var toks: [fork_prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    defer hc.deinit();

    var donor = try KVCache.init(testing.allocator, n_layers);
    defer donor.deinit();
    const donor_cp = try ringTurn(&donor, s, n_layers, window, prompt, reply);
    var donor_toks: [prompt + reply]u32 = undefined;
    @memcpy(donor_toks[0..prompt], toks[0..prompt]);
    for (donor_toks[prompt..], 0..) |*t, i| t.* = @intCast(700_000 + i);
    _ = try hc.commitWithRing(&donor, &donor_toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = donor_cp });

    // The side request: the conversation plus an appended reminder, restored off the donor.
    var fork = try KVCache.init(testing.allocator, n_layers);
    defer fork.deinit();
    fork.setSwaRing(window);
    var moe_off: usize = 0;
    const fork_hit = try hc.lookupAndRestore(&fork, &moe_off, null, s, toks[0..fork_prompt], false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), fork_hit.matched);
    try ringFill(&fork, s, n_layers, window, prompt, fork_prompt, 64);
    var fork_cp = try fork.ringCheckpoint(fork_prompt, s);
    errdefer if (fork_cp) |*c| c.deinit();
    try ringFill(&fork, s, n_layers, window, fork_prompt, fork_prompt + reply, 16);
    const moved_cp = fork_cp;
    fork_cp = null;
    _ = try hc.commitWithRing(&fork, &toks, false, 0, 0, null, null, null, null, fork_prompt, .{ .prompt_end = moved_cp });

    // The fork entry bills its own end, its own checkpoint and the inherited one.
    var end = try fork.snapshotRetained(s);
    const end_bytes = HotPrefixCache.snapshotBytes(&end);
    end.deinit();
    var cp_bytes: u64 = 0;
    for (fork.entries) |*e| {
        if (e.ringed) cp_bytes += (window + model_mod.ModelConfig.SWA_RING_CHECKPOINT_BACKOFF) * (ringRowBytes(e.keys.array) + ringRowBytes(e.values.array));
    }
    for (hc.entries.items) |*e| {
        if (e.tokens.len == toks.len) try testing.expectEqual(end_bytes + 2 * cp_bytes, e.kv_bytes);
    }

    // Promote fork to match donor's SLRU tier so an unrelated commit under the count cap evicts the older donor.
    for (hc.entries.items) |*e| {
        if (e.tokens.len == toks.len) e.protected = true;
    }
    // An unrelated request under the count cap evicts the donor, the LRU entry.
    var other = try KVCache.init(testing.allocator, n_layers);
    defer other.deinit();
    other.setSwaRing(window);
    try ringFill(&other, s, n_layers, window, 0, 300, 64);
    var other_toks: [300]u32 = undefined;
    for (&other_toks, 0..) |*t, i| t.* = @intCast(500_000 + i);
    _ = try hc.commitWithState(&other, &other_toks, false, 0, null, null, null);
    for (hc.entries.items) |*e| try testing.expect(e.tokens.len != donor_toks.len);

    // The next main turn shares the conversation and diverges where the reminder was appended.
    var next: [prompt + tail + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + tail], toks[0 .. prompt + tail]);
    for (next[prompt + tail ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var restored = try KVCache.init(testing.allocator, n_layers);
    defer restored.deinit();
    restored.setSwaRing(window);
    const hit = try hc.lookupAndRestore(&restored, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), hit.matched);
    try expectRingContinuesCold(&restored, s, n_layers, window, prompt, next.len);
}

test "a ringed entry persists to the SSD tier and restores only at a ring checkpoint after a restart" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;
    const reply: u32 = 600;

    var toks: [prompt + reply]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    try persistRingTurn(io, base, "fp-ring", &toks, prompt, window, n_layers);

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring", 0, 128);
    defer hc2.deinit();
    var moe_off: usize = 0;

    // The next turn diverges right after the prompt: the prompt-end checkpoint serves it.
    var next: [prompt + 40]u32 = undefined;
    @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
    for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var a = try KVCache.init(testing.allocator, n_layers);
    defer a.deinit();
    a.setSwaRing(window);
    const hit = try hc2.lookupAndRestore(&a, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, prompt), hit.matched);
    // A ring restore's bill was never measured, so admission credits none of its rows.
    try testing.expect(!hit.ownsRestoredRows());
    try expectRingContinuesCold(&a, s, n_layers, window, prompt, next.len);

    // A verbatim re-send restores at its last token off the ring the entry ended with.
    var b = try KVCache.init(testing.allocator, n_layers);
    defer b.deinit();
    b.setSwaRing(window);
    const full = try hc2.lookupAndRestore(&b, &moe_off, null, s, &toks, false, 0, null, null);
    try testing.expect(full.full_match);
    try testing.expectEqual(@as(usize, toks.len - 1), full.matched);
    try testing.expect(!full.ownsRestoredRows());
    try expectRingContinuesCold(&b, s, n_layers, window, toks.len - 1, toks.len);

    // A divergence no ring checkpoint reaches cold-prefills.
    var early: [prompt]u32 = undefined;
    @memcpy(early[0..400], toks[0..400]);
    for (early[400..], 0..) |*t, i| t.* = @intCast(800_000 + i);
    var c = try KVCache.init(testing.allocator, n_layers);
    defer c.deinit();
    c.setSwaRing(window);
    const miss = try hc2.lookupAndRestore(&c, &moe_off, null, s, &early, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), miss.matched);
}

/// One ringed-trunk turn (`ringTurn`) committed and flushed to a fresh SSD tier at `base/fp`.
fn persistRingTurn(io: std.Io, base: []const u8, fp: []const u8, toks: []const u32, prompt: u32, window: u32, n_layers: u32) !void {
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, fp, 0, 128);
    defer hc.deinit();
    var live = try KVCache.init(testing.allocator, n_layers);
    defer live.deinit();
    const cp = try ringTurn(&live, s, n_layers, window, prompt, @intCast(toks.len - prompt));
    // Without its restore points a ringed cache is not persistable.
    try testing.expectEqual(kv_disk_cache.PersistOutcome.skipped, try hc.disk.?.appendCommit(live.entries, live.step, live.config, toks, false, null, s));
    _ = try hc.commitWithRing(&live, toks, false, 0, 0, null, null, null, null, prompt, .{ .prompt_end = cp });
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
}

test "a ringed SSD entry bills its ring files, and a truncated one is salvaged away at scan" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const window: u32 = 8;
    const n_layers: u32 = 4;
    const prompt: u32 = 700;

    var toks: [prompt + 600]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    try persistRingTurn(io, base, "fp-ring-salvage", &toks, prompt, window, n_layers);

    {
        // The tier bills exactly the files it wrote: chunks, the token record and both ring files.
        var d = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring-salvage", 0, 128);
        defer d.deinit();
        const e = &d.entries.items[0];
        try testing.expectEqual(@as(usize, 2), e.rings.len);
        try testing.expectEqual(@as(u32, prompt), e.rings[0].pos);
        try testing.expectEqual(@as(u32, toks.len), e.rings[1].pos);
        var on_disk: u64 = 0;
        var eb: [std.fs.max_path_bytes]u8 = undefined;
        const edir = try std.fmt.bufPrint(&eb, "{s}/fp-ring-salvage/e1", .{base});
        const names = try kv_disk_fs.testList(io, edir);
        defer kv_disk_fs.Fs.freeEntries(testing.allocator, names);
        for (names) |f| {
            if (std.mem.eql(u8, f.name, "meta.json")) continue;
            var fb: [std.fs.max_path_bytes]u8 = undefined;
            on_disk += kv_disk_fs.testSize(io, try std.fmt.bufPrint(&fb, "{s}/{s}", .{ edir, f.name })) orelse return error.TestUnexpectedResult;
        }
        try testing.expectEqual(on_disk, d.total_bytes);
    }

    // kill -9 mid-write: the prompt-end file no longer matches its record.
    try kv_disk_fs.testWriteAt(io, base, "fp-ring-salvage/e1/r0000700.safetensors", "trunc");
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring-salvage", 0, 128);
        defer hc.deinit();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entries.items[0].rings.len);
        var next: [prompt + 40]u32 = undefined;
        @memcpy(next[0 .. prompt + 1], toks[0 .. prompt + 1]);
        for (next[prompt + 1 ..], 0..) |*t, i| t.* = @intCast(900_000 + i);
        var a = try KVCache.init(testing.allocator, n_layers);
        defer a.deinit();
        a.setSwaRing(window);
        var moe_off: usize = 0;
        try testing.expectEqual(@as(usize, 0), (try hc.lookupAndRestore(&a, &moe_off, null, s, &next, false, 0, null, null)).matched);
        var b = try KVCache.init(testing.allocator, n_layers);
        defer b.deinit();
        b.setSwaRing(window);
        try testing.expectEqual(@as(usize, toks.len - 1), (try hc.lookupAndRestore(&b, &moe_off, null, s, &toks, false, 0, null, null)).matched);
    }

    // With no ring file left the chunks restore nothing: the entry goes.
    try kv_disk_fs.testWriteAt(io, base, "fp-ring-salvage/e1/r0001300.safetensors", "trunc");
    var d = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring-salvage", 0, 128);
    defer d.deinit();
    try testing.expectEqual(@as(usize, 0), d.entryCount());
}

test "an SSD entry without ring rows is never restored into a ringed cache" {
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const window: u32 = 8;
    const n_layers: u32 = 4;

    var toks: [700]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    {
        // Every layer holds the whole prefix (no ring), as a pre-ring manifest describes it.
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring-old", 0, 128);
        defer hc.deinit();
        var plain = try KVCache.init(testing.allocator, n_layers);
        defer plain.deinit();
        try testFillCache(&plain, s, n_layers, toks.len);
        _ = try hc.commit(&plain, &toks, false);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-ring-old", 0, 128);
    defer hc2.deinit();
    var next: [800]u32 = undefined;
    @memcpy(next[0..toks.len], &toks);
    for (next[toks.len..], 0..) |*t, i| t.* = @intCast(900_000 + i);
    var ringed = try KVCache.init(testing.allocator, n_layers);
    defer ringed.deinit();
    ringed.setSwaRing(window);
    var moe_off: usize = 0;
    const miss = try hc2.lookupAndRestore(&ringed, &moe_off, null, s, &next, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), miss.matched);
    for (ringed.entries) |*e| try testing.expect(!e.initialized);
}

test "HotPrefixCache: disk tier restores across a fresh cache instance (restart shape)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: commit through the NORMAL RAM path, then flush to disk
    // (the post-markFinished call the scheduler makes).
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hc", 0, 128);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        try testing.expect(hc.disk_dirty);
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Session 2 ("server restart"): fresh RAM cache, fresh tier over the same
    // root. The lookup must land on the SSD tier and restore the prefix.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hc", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount()); // RAM empty
        try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe_off: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
        // Full match: identical re-issue semantics — truncate to len-1 and
        // re-forward the last token, exactly like a RAM full-match hit.
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
        try testing.expectEqual(cache_stats.Source.ssd, hc2.lastRestoredTier());
        try testing.expectEqual(@as(usize, 599), cache2.step);
        try testing.expectEqual(@as(usize, 599), moe_off);
        for (cache2.entries) |*e| {
            try testing.expect(e.initialized);
            try testing.expectEqual(@as(usize, 599), e.offset);
        }

        // Diverged-tail shape: shares the first 400 tokens, then differs.
        // Restore must land at 400 and leave the tail to prefill.
        var tokens_div: [700]u32 = undefined;
        for (&tokens_div, 0..) |*t, i| t.* = if (i < 400) tokens[i] else @intCast(i + 500_000);
        var cache3 = try KVCache.init(testing.allocator, 2);
        defer cache3.deinit();
        var moe_off3: usize = 0;
        const res3 = try hc2.lookupAndRestore(&cache3, &moe_off3, null, s, &tokens_div, false, 0, null, null);
        try testing.expect(!res3.full_match);
        try testing.expectEqual(@as(usize, 400), res3.matched);
        try testing.expectEqual(@as(usize, 400), cache3.step);
        // A diverged short prefix must read ONLY the chunks covering the
        // usable 400 positions (ceil(400/128) = 4), NOT the whole 600-token
        // stored entry (5 chunks). Loading the full entry to serve a short
        // shared prefix makes a diverged "hit" slower than a cold prefill.
        try testing.expectEqual(@as(u32, 4), hc2.disk.?.chunks_loaded_last);
    }
}

test "HotPrefixCache: budget decline reports a status, not a silent success" {
    // Live 2026-09-07: every oversized decline from a cancelled prefill
    // logged "[hot-cache] committed N/M" at the scheduler because the
    // decline exits commitWithMediaState via plain return — a 122k agent
    // session looked cached while it cold-prefilled ~95k tokens per retry.
    // The commit contract must be observable: ok / kept_resident / declined.
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // 16 KB budget against ~128 B/token rows: even the 256-token commit
    // floor cannot fit, so the candidate must be DECLINED — and the caller
    // must be able to SEE that instead of mistaking it for a commit.
    const st = try hc.commit(&cache, &tokens, false);
    try testing.expect(st == .declined);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());

    // A candidate that fits commits with its effective token length.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try testFillCache(&cache2, s, 2, 600);
    const st2 = try hc2.commit(&cache2, &tokens, false);
    try testing.expect(st2 == .ok);
    try testing.expectEqual(@as(usize, 600), st2.ok);
}

test "HotPrefixCache: an entry shorter than its media boundary is pure text" {
    // Live 2026-09-07: a cancelled prefill that forwarded fewer tokens than
    // the request's first media position kept the PIXEL vision_key while
    // the boundary was dropped (scheduler shape: media_start=null, key kept)
    // — a boundary-less cross-key entry the lookup conservatively rejects.
    // The with-image and no-image retry shapes of one conversation locked
    // each other out of their shared 121819-token text prefix. An entry
    // whose [0, len) covers no media rows is text: key it as text.
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Cancel shape (the scheduler passes the boundary raw): media declared
    // at 500, entry covers [0, 400) — no media rows inside, so the entry
    // must be text-keyed.
    const st = try hc.commitWithMediaState(&cache, tokens[0..400], false, 0xABCD, 0, 500, null, null, null, 400);
    try testing.expect(st == .ok);
    try testing.expectEqual(@as(u64, 0), hc.entries.items[0].vision_key);
    try testing.expect(hc.entries.items[0].media_start == null);

    // Legacy shape (commitWithState's contract): a null boundary KEEPS the
    // caller's pixel key — boundary-less keyed entries stay possible for
    // callers that model their own media state.
    var cache_b = try KVCache.init(testing.allocator, 2);
    defer cache_b.deinit();
    try testFillCache(&cache_b, s, 2, 600);
    _ = try hc.commitWithState(&cache_b, tokens[0..400], false, 0xBEEF, null, null, null);
    try testing.expectEqual(@as(u64, 0xBEEF), hc.entries.items[1].vision_key);

    // The no-image retry shape (vision_key 0, no media) must restore it.
    {
        var c2 = try KVCache.init(testing.allocator, 2);
        defer c2.deinit();
        var moe: usize = 0;
        const res = try hc.lookupAndRestoreWithMedia(&c2, &moe, null, s, &tokens, false, 0, null, &.{}, null, null, null, false);
        try testing.expectEqual(@as(usize, 400), res.matched);
    }
    // A different-image request caps at ITS media boundary (500 > 400 here,
    // so the whole text entry is reusable through it).
    {
        var c3 = try KVCache.init(testing.allocator, 2);
        defer c3.deinit();
        var moe: usize = 0;
        const res = try hc.lookupAndRestoreWithMedia(&c3, &moe, null, s, &tokens, false, 0xFFFF, 500, &.{}, null, null, null, false);
        try testing.expectEqual(@as(usize, 400), res.matched);
    }

    // Trim shape: media INSIDE the candidate, budget forces a trim below the
    // boundary — the trimmed entry is text and must re-key to 0.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 32 * 1024);
    defer hc2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try testFillCache(&cache2, s, 2, 600);
    const st2 = try hc2.commitWithMediaState(&cache2, &tokens, false, 0xABCD, 0, 300, null, null, null, tokens.len);
    try testing.expect(st2 == .ok);
    try testing.expectEqual(@as(usize, 256), st2.ok); // 32 KB / 128 B rows
    try testing.expectEqual(@as(u64, 0), hc2.entries.items[0].vision_key);
    try testing.expect(hc2.entries.items[0].media_start == null);
}

test "HotPrefixCache: media request restores the pre-media text prefix from SSD" {
    // Live 2026-09-07: the SSD-tier lookup skipped ANY request with a
    // non-zero vision_key (`vision_key != 0 → break :disk`) — a 122k agent
    // session whose LAST turn carries one screenshot never touched the
    // 40 GB of persisted text prefixes, though 99.8% of the prompt is
    // pixel-independent text. Disk entries are text-only by construction
    // (the flush refuses vision-keyed entries), so the restore is exactly
    // the RAM path's pre-media semantics: cap at the request's media_start.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: a text-only conversation commits + flushes to disk.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vision-disk", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Session 2 (RAM empty): an image-bearing request over the same text —
    // the disk tier must serve the shared text prefix, capped at the
    // request's media boundary (400), reading only the covering chunks.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vision-disk", 0, 128);
        defer hc2.deinit();

        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe: usize = 0;
        const res = try hc2.lookupAndRestoreWithMedia(&cache2, &moe, null, s, &tokens, false, 0xDEAD, 400, &.{}, null, null, null, false);
        try testing.expect(!res.full_match);
        try testing.expectEqual(@as(usize, 400), res.matched);
        try testing.expectEqual(@as(usize, 400), cache2.step);
        try testing.expectEqual(@as(u32, 4), hc2.disk.?.chunks_loaded_last); // ceil(400/128)
    }
}

test "HotPrefixCache: dflash + mtp snapshots survive the SSD tier across a restart" {
    // A disk-tier restore forwards NO trunk layers, so state derived from
    // trunk hiddens (dflash context, MTP history) started EMPTY on every
    // disk hit — multi-turn across a restart drafted blind (the same
    // 92.6% → 66.5% acceptance class the RAM tier fixed). v4 persists both
    // in the entry's spec sidecar and restores them under the RAM tier's
    // exact clamp rule.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: commit with BOTH spec payloads through the normal RAM path,
    // then flush (the post-markFinished call the scheduler makes).
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spec-hc", 0, 128);
        defer hc.deinit();

        var trunk = try KVCache.init(testing.allocator, 2);
        defer trunk.deinit();
        try testFillCache(&trunk, s, 2, 600);
        var assist = try KVCache.init(testing.allocator, 2);
        defer assist.deinit();
        try testFillCache(&assist, s, 2, 600);
        var hist = try KVCache.init(testing.allocator, 1);
        defer hist.deinit();
        try testFillCache(&hist, s, 1, 600);

        _ = try hc.commitWithSsm(&trunk, &tokens, false, null, .{ .cache = &assist, .base_pos = 0 }, .{ .cache = &hist, .base_pos = 0 });
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expect(hc.disk.?.entries.items[0].spec_dflash != null);
        try testing.expect(hc.disk.?.entries.items[0].spec_mtp != null);
    }

    // Session 2 ("server restart"): RAM empty, disk serves the prefix AND
    // both spec snapshots, clamped to the trunk's matched length.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spec-hc", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount());

        var trunk2 = try KVCache.init(testing.allocator, 2);
        defer trunk2.deinit();
        var dfl = try KVCache.init(testing.allocator, 2);
        defer dfl.deinit();
        var mtp_dst = try KVCache.init(testing.allocator, 1);
        defer mtp_dst.deinit();
        var moe_off: usize = 0;
        var dbase: usize = 99;
        var mbase: usize = 99;
        const res = try hc2.lookupAndRestore(
            &trunk2,
            &moe_off,
            null,
            s,
            &tokens,
            false,
            0,
            .{ .cache = &dfl, .base_pos = &dbase },
            .{ .cache = &mtp_dst, .base_pos = &mbase },
        );
        // Full match: identical re-issue → trunk lands at 599; both spec
        // caches clamp to base + step == matched.
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
        try testing.expectEqual(@as(?usize, 0), res.dflash_base);
        try testing.expectEqual(@as(usize, 0), dbase);
        try testing.expectEqual(@as(usize, 599), dfl.step);
        try testing.expectEqual(@as(?usize, 0), res.mtp_base);
        try testing.expectEqual(@as(usize, 599), mtp_dst.step);

        // A geometry the persisted snap doesn't fit starts BLIND, never
        // wrong: a 3-layer dflash target declines.
        var trunk3 = try KVCache.init(testing.allocator, 2);
        defer trunk3.deinit();
        var dfl3 = try KVCache.init(testing.allocator, 3);
        defer dfl3.deinit();
        var moe3: usize = 0;
        var dbase3: usize = 42;
        const res3 = try hc2.lookupAndRestore(
            &trunk3,
            &moe3,
            null,
            s,
            &tokens,
            false,
            0,
            .{ .cache = &dfl3, .base_pos = &dbase3 },
            null,
        );
        try testing.expectEqual(@as(usize, 599), res3.matched);
        try testing.expectEqual(@as(?usize, null), res3.dflash_base);
        try testing.expectEqual(@as(usize, 0), dfl3.step);
        try testing.expectEqual(@as(usize, 42), dbase3); // untouched
    }
}

test "HotPrefixCache: an SSD entry that fails to restore is poisoned, not retried" {
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-bad", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
    }
    // A chunk whose bytes rotted at the same size passes the scan's size check and fails the load.
    const chunk = "fp-bad/e1/c000000.safetensors";
    const st = kv_disk_fs.testStatAt(io, base, chunk) orelse return error.TestUnexpectedResult;
    const junk = try testing.allocator.alloc(u8, @intCast(st.size));
    defer testing.allocator.free(junk);
    @memset(junk, 0xff);
    try kv_disk_fs.testWriteAt(io, base, chunk, junk);

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-bad", 0, 128);
    defer hc2.deinit();
    const id = hc2.disk.?.entries.items[0].id;
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    var moe_off: usize = 0;
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), res.matched);
    try testing.expect(hc2.disk.?.entryPoisoned(id));
    mlx.dropLatchedErrorUnless(false);
}

test "HotPrefixCache: an SSD restore refused for memory keeps its entry, and the next lookup restores it" {
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-oom", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
    }

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-oom", 0, 128);
    defer hc2.deinit();
    const id = hc2.disk.?.entries.items[0].id;
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    var moe_off: usize = 0;
    mlx.armLatchingMemoryFaultForTest(1);
    const refused = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
    const fired = mlx.latchingFaultFiredForTest();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired);
    try testing.expectEqual(@as(usize, 0), refused.matched);
    try testing.expect(!hc2.disk.?.entryPoisoned(id));
    try testing.expect(!mlx.errorPending());

    const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
    try testing.expectEqual(@as(usize, 599), res.matched);
}

test "HotPrefixCache: a rotted tensor block of an SSD chunk refuses the restore, poisons the entry and the request prefills" {
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-rot", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
    }

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-rot", 0, 128);
    defer hc2.deinit();
    const d = &hc2.disk.?;
    const id = d.entries.items[0].id;
    const chunk = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/c000000.safetensors", .{ d.root, id });
    defer testing.allocator.free(chunk);
    try kv_disk_fs.testFlipTensorByte(&d.fs, chunk);

    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    var moe_off: usize = 0;
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
    try testing.expectEqual(@as(usize, 0), res.matched);
    try testing.expect(d.entryPoisoned(id));
    mlx.dropLatchedErrorUnless(false);
}

test "HotPrefixCache: RAM match at least as long as disk skips the SSD read" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-skip", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    const disk_uses_before = hc.disk.?.counter;

    // Same prompt again: the RAM entry covers it fully, so the disk tier's
    // LRU counter must not move (no restore happened).
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, 0, null, null);
    try testing.expect(res.full_match);
    try testing.expectEqual(disk_uses_before, hc.disk.?.counter);
}

test "HotPrefixCache: invalidation propagates to the disk tier" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-inv", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    hc.invalidateAll("test poison");
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    try testing.expect(!hc.disk_dirty);
}

test "HotPrefixCache: findBestMatch isolates affine 4-bit from affine 8-bit" {
    // Regression for the cross-bit-width hit that crashed SDPA in
    // tests/test_kv_quant_per_request.sh. With Entry.scheme tracking only
    // the `Scheme` enum, `affine(4)` and `affine(8)` both matched as
    // `.affine` and a 4-bit snapshot would be restored into an 8-bit slot
    // → broadcast_shapes (1,H,1,64) vs (1,H,1,32) MLX abort. After moving
    // to a full-`KVQuantConfig` filter, the two are distinct keys and
    // can't alias.
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();

    const ids = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 4, 5 });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = kv_quant.KVQuantConfig.affine(4) },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.affine(4),
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    const lookup_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    // Matching config (affine 4) hits the entry.
    const hit = cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.affine(4)).?;
    try testing.expectEqual(@as(usize, 0), hit.idx);
    try testing.expectEqual(@as(usize, 5), hit.shared);
    // Same Scheme (.affine) but different bits MUST NOT hit — that's the
    // cross-scheme buffer-layout crash this filter guards against.
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.affine(8)));
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.affine(6)));
    // Dense query against an affine entry: also null (existing guarantee).
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, 0, kv_quant.KVQuantConfig.dense));
}

test "restoreLogLine: one shape for every arch, the tag aside" {
    var buf: [160]u8 = undefined;
    try testing.expectEqualStrings(
        "[prefix] reused 8161 of 16384 prompt tokens from SSD, prefilling 8223; lookup and restore 42 ms",
        try restoreLogLine(&buf, "[prefix]", 8161, 16384, "SSD", 42),
    );
}

test "prefix_cache_index: restoreSpecSnap resets target cache when clamp fails and poisonUnreadable guards OOB idx" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    // Build a ringed spec snapshot at step=40 with window=16 (base=24, offset=16); clamping to want=4 fails.
    var src = try KVCache.init(testing.allocator, 1);
    defer src.deinit();
    src.swa_ring_window = 16;
    src.entries[0].ringed = true;
    src.entries[0].base = 24;
    src.entries[0].offset = 16;
    src.entries[0].initialized = true;
    var kz = mlx.mlx_array_new();
    var vz = mlx.mlx_array_new();
    {
        errdefer _ = mlx.mlx_array_free(kz);
        errdefer _ = mlx.mlx_array_free(vz);
        try mlx.check(mlx.mlx_zeros(&kz, &[_]c_int{ 1, 1, 16, 4 }, 4, .float32, s));
        try mlx.check(mlx.mlx_zeros(&vz, &[_]c_int{ 1, 1, 16, 4 }, 4, .float32, s));
        try mlx.check(mlx.mlx_array_eval(kz));
        try mlx.check(mlx.mlx_array_eval(vz));
    }
    src.entries[0].keys = @import("mlx_pages.zig").InPlace.adopt(kz, .ring);
    src.entries[0].values = @import("mlx_pages.zig").InPlace.adopt(vz, .ring);
    src.step = 40;

    var snap: pc.DflashSnap = .{ .snapshot = try src.snapshot(), .base_pos = 0 };
    defer snap.deinit();

    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    dst.swa_ring_window = 16;
    var base_pos: usize = 99;
    const got = HotPrefixCache.restoreSpecSnap(&snap, .{ .cache = &dst, .base_pos = &base_pos }, 4, s, "test spec");
    try testing.expectEqual(@as(?usize, null), got);
    // Clamp failed -> must leave target cache empty (blind), NOT half-restored at step=40!
    try testing.expectEqual(@as(usize, 0), dst.step);
    try testing.expect(!dst.entries[0].initialized);

    // poisonUnreadable must not panic on OOB idx.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, root, "fp-oob", 0, 128);
    defer tier.deinit();
    HotPrefixCache.poisonUnreadable(&tier, 5, error.DiskCacheCorruptChunk, 0);
}

test "prefix_cache_index: QsaHistoryGap records last_restored_entry_id so dropQsaGapEntry evicts the broken entry" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(10 + i);
    var src_kv = try KVCache.init(testing.allocator, 1);
    defer src_kv.deinit();
    try testFillCache(&src_kv, s, 1, 64);

    // Build a hybrid entry whose checkpoint carries a QSA pooled bank too short for pos=32 (1 block * ratio 4 < 32).
    var ssm = util.pcBuildHybrid(s, 1.0, 2.0);
    defer util.pcFreeHybrid(&ssm);
    const cps = try testing.allocator.alloc(trunk_mod.SSMCheckpoint, 1);
    cps[0] = try trunk_mod.captureSsmCheckpoint(testing.allocator, &ssm, 32, s);
    cps[0].layers[0].qsa_rows = 64;
    cps[0].layers[0].qsa_ratio = 4;
    var short_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&short_pooled, &[_]c_int{ 1, 1, 4 }, 3, .float32, s));
    try mlx.check(mlx.mlx_array_eval(short_pooled));
    cps[0].layers[0].qsa_pooled = short_pooled;
    _ = try hc.commitWithState(&src_kv, &prompt, false, 0, cps, null, null);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);

    var dst_kv = try KVCache.init(testing.allocator, 1);
    defer dst_kv.deinit();
    var dst_ssm = util.pcEmptySsm();
    defer util.pcFreeHybrid(&dst_ssm);
    var moe_off: usize = 0;

    try expectError(error.QsaHistoryGap, hc.lookupAndRestore(&dst_kv, &moe_off, &dst_ssm, s, &prompt, false, 0, null, null));
    try testing.expect(hc.last_restored_entry_id != 0);
    // Calling dropQsaGapEntry must now actually evict the poisoned entry instead of returning false.
    try testing.expect(HotPrefixCache.dropQsaGapEntry(&hc));
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
}

test "prefix_cache_index: plain SSD restore sets slot_owned = true" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "fp-plain-owned", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var prompt: [600]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(50 + i);
    var src_kv = try KVCache.init(testing.allocator, 1);
    defer src_kv.deinit();
    try testFillCache(&src_kv, s, 1, 600);
    _ = try hc.commit(&src_kv, &prompt, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    var dst_kv = try KVCache.init(testing.allocator, 1);
    defer dst_kv.deinit();
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&dst_kv, &moe_off, null, s, &prompt, false, 0, null, null);
    try testing.expect(hit.matched >= 512);
    try testing.expect(hit.slot_owned);
    try testing.expect(hit.ownsRestoredRows());
}

test "HotPrefixCache: finishRestore enforces a lowered disk cap deferred while restoring on both cancel and success" {
    try mlx.requireGpu();
    const vt = @import("prefix_vfs_tensors.zig");
    const s = mlx.gpuStream();
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const NoopSink = struct {
        fn dest(_: *anyopaque, _: usize, _: u1, _: usize, _: vt.Named) anyerror!?[]u8 {
            return null;
        }
    };
    const PendingJob = struct {
        d: *kv_disk_cache.DiskTier,
        cache: *KVCache,
        point: *kv_disk_cache.DiskTier.PointJob,
        stream: mlx.mlx_stream,

        fn step(ctx: *anyopaque, max_bytes: u64) @import("err_name.zig").Result(bool) {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            return .from(j.point.step(max_bytes));
        }

        fn finish(ctx: *anyopaque, failed: @import("err_name.zig").Result(void)) ?pc.LookupResult {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            defer j.point.deinit();
            if (!failed.ok) return null;
            j.d.endPoint(j.point, j.cache, j.stream) catch return null;
            return .{ .matched = j.point.pos, .full_match = false, .slot_owned = true };
        }
    };

    const Case = enum { sole_cancel, sole_success, multi_cancel, multi_success };
    for ([_]Case{ .sole_cancel, .sole_success, .multi_cancel, .multi_success }, 0..) |case, ci| {
        const multi = case == .multi_cancel or case == .multi_success;
        var fp_buf: [32]u8 = undefined;
        const fp = try std.fmt.bufPrint(&fp_buf, "fp-deferred-cap-{d}", .{ci});
        var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
        defer hc.deinit();
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, fp, 0, 128);
        const d = &hc.disk.?;
        d.ssd_first = true;
        d.points_hold_state = true;
        d.armTestSpace(256 << 30, 1 << 40);

        var src_kv = try KVCache.init(testing.allocator, 3);
        defer src_kv.deinit();
        var ssm1 = util.pcBuildHybrid(s, 10.0, 20.0);
        defer util.pcFreeHybrid(&ssm1);
        var cp1 = try trunk_mod.captureSsmCheckpoint(testing.allocator, &ssm1, 512, s);
        defer cp1.deinit(testing.allocator);
        var toks1: [512]u32 = undefined;
        for (&toks1, 0..) |*t, i| t.* = @intCast(i + 100);
        src_kv.step = 512;
        try testing.expect(try d.appendCommit(src_kv.entries, src_kv.step, src_kv.config, &toks1, false, &.{cp1}, s) != .skipped);
        const one_entry_bytes = d.budgetBytes();
        try testing.expect(one_entry_bytes > 0);

        if (multi) {
            var ssm2 = util.pcBuildHybrid(s, 30.0, 40.0);
            defer util.pcFreeHybrid(&ssm2);
            var cp2 = try trunk_mod.captureSsmCheckpoint(testing.allocator, &ssm2, 512, s);
            defer cp2.deinit(testing.allocator);
            var toks2: [512]u32 = undefined;
            for (&toks2, 0..) |*t, i| t.* = @intCast(i + 900_000);
            try testing.expect(try d.appendCommit(src_kv.entries, src_kv.step, src_kv.config, &toks2, false, &.{cp2}, s) != .skipped);
            try testing.expectEqual(@as(usize, 2), d.entryCount());
        }

        var dummy: u8 = 0;
        var out_kv = try KVCache.init(testing.allocator, 3);
        defer out_kv.deinit();
        const pt = try d.beginPoint(0, 512, 3, .{ .ctx = &dummy, .dest = NoopSink.dest }, s);
        var job: PendingJob = .{ .d = d, .cache = &out_kv, .point = pt, .stream = s };
        hc.pending_restore = .{ .ctx = &job, .step = PendingJob.step, .finish = PendingJob.finish };

        // Lower cap mid-restore via operator_cap + refreshDiskBudget (same path as POST /v1/prefix-cache/disk/cap).
        d.operator_cap = if (multi) one_entry_bytes + 1024 else 1;
        d.refreshDiskBudget();
        try testing.expect(hc.pending_restore != null);
        try testing.expect(d.restoring != null);
        try testing.expect(d.budget_deferred);
        // Entry (or both entries in multi cases) must survive while restore is in flight.
        try testing.expectEqual(@as(usize, if (multi) 2 else 1), d.entryCount());
        try testing.expect(d.budgetBytes() > d.max_bytes);

        var off: usize = 0;
        switch (case) {
            .sole_cancel, .multi_cancel => {
                try testing.expect(hc.finishRestore(&off, error.Cancelled) == null);
            },
            .sole_success, .multi_success => {
                while (try hc.stepRestore(std.math.maxInt(u64))) {}
                const res = hc.finishRestore(&off, null) orelse return error.TestExpectedRestore;
                try testing.expectEqual(@as(usize, 512), res.matched);
                try testing.expectEqual(@as(usize, 512), off);
            },
        }
        // Immediately after finishRestore, with zero subsequent commits, the deferred cap must be enforced.
        try testing.expect(hc.pending_restore == null);
        try testing.expect(d.restoring == null);
        try testing.expect(!d.budget_deferred);
        try testing.expect(d.budgetBytes() <= d.max_bytes);
        try testing.expectEqual(@as(usize, if (multi) 1 else 0), d.entryCount());
        if (case == .multi_success) try testing.expectEqual(@as(u64, 1), d.entries.items[0].id);
        if (case == .multi_cancel) try testing.expectEqual(@as(u64, 2), d.entries.items[0].id);
    }
}

test "HotPrefixCache: recordsStamp moves on mid-record rewrite before tail and on allocator address reuse" {
    const a = testing.allocator;
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();

    var toks: [32]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    const buf = try a.dupe(u32, &toks);
    try cache.entries.append(a, .{
        .tokens = buf,
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    // Mid-record rewrite strictly before the last 8 tokens.
    const s0 = cache.recordsStamp();
    cache.entries.items[0].tokens[4] = 9999;
    const s1 = cache.recordsStamp();
    try testing.expect(s0 != s1);

    // Simulated allocator reuse at the exact same address, length, and last 8 tokens,
    // plus an entry replacement with a bumped id/snapshot_gen even for identical tokens.
    @memcpy(buf, &toks);
    buf[10] = 7777;
    const s2 = cache.recordsStamp();
    try testing.expect(s1 != s2);

    cache.entries.items[0].snapshot_gen += 1;
    const s3 = cache.recordsStamp();
    try testing.expect(s2 != s3);

    cache.entries.items[0].id += 1;
    try testing.expect(s3 != cache.recordsStamp());
}

test "HotPrefixCache: lookupImpl returns error.RestoreBusy while pending_restore is active" {
    const a = testing.allocator;
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();

    var dummy: u8 = 0;
    const Hooks = struct {
        fn step(_: *anyopaque, _: u64) @import("err_name.zig").Result(bool) {
            return .of(false);
        }
        fn finish(_: *anyopaque, _: @import("err_name.zig").Result(void)) ?pc.LookupResult {
            return null;
        }
    };
    cache.pending_restore = .{ .ctx = &dummy, .step = Hooks.step, .finish = Hooks.finish };
    defer cache.pending_restore = null;

    var kv = try KVCache.init(a, 0);
    defer kv.deinit();
    var moe_off: usize = 0;
    try expectError(
        error.RestoreBusy,
        cache.lookupImpl(&kv, &moe_off, .none, .{ .ctx = null }, &.{ 1, 2, 3 }, false, 0, null, &.{}, null, null, null, false, &.{}, .stepped),
    );
}

test "HotPrefixCache: #640 respelledPromptWithMedia continues a respelled text record, crosses image 1 with post-image drift, and stops at image 2" {
    const tokenizer_mod = @import("text/tokenizer.zig");
    const prefix_policy = @import("prefix_policy.zig");
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Byte tokenizer with <|im_start|>=256, <|im_end|>=257, <image>=258, plus merged token 300 = ".\n\n".
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<|im_start|>", "<|im_end|>", "<image>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const IM_S: u32 = 256;
    const IM_E: u32 = 257;
    const IMG: u32 = 258;
    const MERGED: u32 = 300;
    var merged_name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
        try merged_name.appendSlice(arena, buf[0..n]);
    }
    try tok.id_to_token.put(MERGED, merged_name.items);
    const dense = kv_quant.KVQuantConfig.dense;

    // (1) #640: Turn 1 text-only record with split '.', '\n', '\n'; Turn 2 appends a tool-result image.
    {
        const turn1_record = [_]u32{ IM_S, 'h', 'i', IM_E, IM_S, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
        // Turn 2: re-tokenized Turn 1 (merged ".\n\n") + </s> <s> user + 4 image placeholders + tail.
        const turn2_prompt = [_]u32{ IM_S, 'h', 'i', IM_E, IM_S, 'o', 'k', MERGED, 'd', 'o', 'n', 'e', IM_E, IM_S, IMG, IMG, IMG, IMG, 'g', 'o' };
        const turn2_chain = [_]MediaSpan{.{ .start = 14, .len = 4, .key = 0xA1 }};
        const turn2_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = 14, .chain = &turn2_chain };

        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, .{
            .tokens = try a.dupe(u32, &turn1_record),
            .has_tools = false,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = 1,
            .quant_config = dense,
            .kv_bytes = 0,
        });

        const res = (try cache.respelledPromptWithMedia(a, &turn2_prompt, false, dense, turn2_rule, tok.speller())) orelse return error.TestExpectedRespell;
        defer res.deinit(a);
        try testing.expectEqual(turn2_prompt.len + 2, res.tokens.len);
        try testing.expectEqualSlices(u32, &turn1_record, res.tokens[0..turn1_record.len]);
        try testing.expectEqual(@as(?usize, 16), res.media_start);
        const next_chain = res.media_chain orelse return error.TestExpectedChain;
        try testing.expectEqual(@as(usize, 1), next_chain.len);
        try testing.expectEqual(@as(usize, 16), next_chain[0].start);
        try testing.expectEqual(@as(usize, 4), next_chain[0].len);
        try testing.expectEqual(@as(u64, 0xA1), next_chain[0].key);
        try testing.expectEqualSlices(u32, &.{ IMG, IMG, IMG, IMG }, res.tokens[16..20]);

        // Now RAM lookup against Turn 1 hits the entire Turn 1 record (14 tokens, not 7!).
        const m = cache.findBestRestorableMatch(res.tokens, false, 0xA1, res.media_start, next_chain, dense, false, null).?;
        try testing.expectEqual(turn1_record.len, m.shared);

        // Second pass on already-respelled prompt is a no-op (returns null).
        const next_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = res.media_start, .chain = next_chain };
        try testing.expectEqual(@as(?pc.RespelledPrompt, null), try cache.respelledPromptWithMedia(a, res.tokens, false, dense, next_rule, tok.speller()));

        // Video pad_offset = 1 (`media_start = chain[0].start + 1`) shifts both preserving the +1 offset.
        const vid_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = 15, .chain = &turn2_chain };
        const vid_res = (try cache.respelledPromptWithMedia(a, &turn2_prompt, false, dense, vid_rule, tok.speller())) orelse return error.TestExpectedRespell;
        defer vid_res.deinit(a);
        try testing.expectEqual(@as(?usize, 17), vid_res.media_start);
        try testing.expectEqual(@as(usize, 16), vid_res.media_chain.?[0].start);
    }

    // (2) Turn 3 crossing image 1 with BOTH pre-image and post-image BPE drift.
    {
        // Turn 2 committed record (already respelled pre-image, plus image 1 at index 10, plus split post-image reply).
        const turn2_rec = [_]u32{ IM_S, 'o', 'k', '.', '\n', '\n', 'a', IM_E, IM_S, 'u', IMG, IMG, IMG, IMG, 'x', '.', '\n', '\n', 'y' };
        // Turn 3 prompt: re-tokenized pre-image (merged), image 1 at index 8, re-tokenized post-image (merged), new user text.
        const turn3_prompt = [_]u32{ IM_S, 'o', 'k', MERGED, 'a', IM_E, IM_S, 'u', IMG, IMG, IMG, IMG, 'x', MERGED, 'y', IM_E, IM_S, 'z' };
        const turn3_chain = [_]MediaSpan{.{ .start = 8, .len = 4, .key = 0xA1 }};
        const turn3_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = 8, .chain = &turn3_chain };

        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, .{
            .tokens = try a.dupe(u32, &turn2_rec),
            .has_tools = false,
            .vision_key = 0xA1,
            .media_start = 10,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = 1,
            .quant_config = dense,
            .kv_bytes = 0,
        });

        const res = (try cache.respelledPromptWithMedia(a, &turn3_prompt, false, dense, turn3_rule, tok.speller())) orelse return error.TestExpectedRespell;
        defer res.deinit(a);
        try testing.expectEqual(turn3_prompt.len + 4, res.tokens.len);
        try testing.expectEqualSlices(u32, &turn2_rec, res.tokens[0..turn2_rec.len]);
        try testing.expectEqual(@as(?usize, 10), res.media_start);
        try testing.expectEqual(@as(usize, 10), res.media_chain.?[0].start);
        const m = cache.findBestRestorableMatch(res.tokens, false, 0xA1, res.media_start, res.media_chain.?, dense, false, null).?;
        try testing.expectEqual(turn2_rec.len, m.shared);
    }

    // (3) Multi-image Turn 3: crosses image 1 and stops strictly at image 2 (even when record holds IMG tokens past it).
    {
        const turn2_rec = [_]u32{ IM_S, '.', '\n', '\n', IMG, IMG, 'a', '.', '\n', '\n', IM_E, IMG, IMG, 'q' };
        const turn3_prompt = [_]u32{ IM_S, MERGED, IMG, IMG, 'a', MERGED, IM_E, IMG, IMG, 'r' };
        const chain = [_]MediaSpan{
            .{ .start = 2, .len = 2, .key = 0xA1 },
            .{ .start = 7, .len = 2, .key = 0xB2 },
        };
        const rule: pc.MediaRule = .{ .vision_key = 0xB2, .media_start = 2, .chain = &chain };

        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, .{
            .tokens = try a.dupe(u32, &turn2_rec),
            .has_tools = false,
            .vision_key = 0xA1,
            .media_start = 4,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = 1,
            .quant_config = dense,
            .kv_bytes = 0,
        });

        const res = (try cache.respelledPromptWithMedia(a, &turn3_prompt, false, dense, rule, tok.speller())) orelse return error.TestExpectedRespell;
        defer res.deinit(a);
        // Matched through index 7 (IM_E) in prompt -> index 11 in record; image 2 shifted 7 -> 11 and NOT crossed.
        try testing.expectEqual(@as(?usize, 4), res.media_start);
        const nc = res.media_chain.?;
        try testing.expectEqual(@as(usize, 4), nc[0].start);
        try testing.expectEqual(@as(usize, 11), nc[1].start);
        try testing.expectEqualSlices(u32, &.{ IMG, IMG, 'r' }, res.tokens[11..]);
        // Lookup against Turn 2 (key=0xA1, start=4) shares exactly up to image 2 (11 tokens).
        const m = cache.findBestRestorableMatch(res.tokens, false, 0xB2, res.media_start, nc, dense, false, null).?;
        try testing.expectEqual(@as(usize, 11), m.shared);
    }

    // (4) Ordinary-vocab placeholder ID guarded by `Speller.withExtraSpecials`.
    {
        const ORD_IMG: u32 = 'P'; // ordinary byte token, NOT in added_ids
        try testing.expect(!tok.isAddedId(ORD_IMG));
        // Merged token 301 decodes to "PP" — without extra specials, [301] would erroneously match [ORD_IMG, ORD_IMG]!
        const MERGED_PP: u32 = 301;
        var pp_name: std.ArrayList(u8) = .empty;
        for ("PP") |b| {
            var buf: [4]u8 = undefined;
            const n = try std.unicode.utf8Encode(tok.byte_to_unicode[b], &buf);
            try pp_name.appendSlice(arena, buf[0..n]);
        }
        try tok.id_to_token.put(MERGED_PP, pp_name.items);

        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        const rec = [_]u32{ IM_S, 'a', ORD_IMG, ORD_IMG, 'b' };
        try cache.entries.append(a, .{
            .tokens = try a.dupe(u32, &rec),
            .has_tools = false,
            .vision_key = 0xAA,
            .media_start = 2,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = 1,
            .quant_config = dense,
            .kv_bytes = 0,
        });
        const prompt = [_]u32{ IM_S, 'a', MERGED_PP, 'b' };
        const rule: pc.MediaRule = .{ .vision_key = 0xAA, .media_start = 2, .chain = &.{.{ .start = 2, .len = 1, .key = 0xAA }} };
        const sp_extra = prefix_policy.Speller.withExtraSpecials(tok.speller(), &.{ ORD_IMG, 0, 0, 0 });
        try testing.expectEqual(@as(?pc.RespelledPrompt, null), try cache.respelledPromptWithMedia(a, &prompt, false, dense, rule, sp_extra));
    }

    // (5) Empty-chain synthetic media cap: never crosses media_start even when keys match, still respells pre-media text.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        // Record has matching key 0xA1 and split tokens AFTER media_start=4, none before.
        const rec_post = [_]u32{ IM_S, 'a', 'b', 'c', IMG, IMG, '.', '\n', '\n', 'z' };
        try cache.entries.append(a, .{
            .tokens = try a.dupe(u32, &rec_post),
            .has_tools = false,
            .vision_key = 0xA1,
            .media_start = 4,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = 1,
            .quant_config = dense,
            .kv_bytes = 0,
        });
        const prompt_post = [_]u32{ IM_S, 'a', 'b', 'c', IMG, IMG, MERGED, 'z' };
        const empty_chain_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = 4, .chain = &.{} };
        try testing.expectEqual(@as(?pc.RespelledPrompt, null), try cache.respelledPromptWithMedia(a, &prompt_post, false, dense, empty_chain_rule, tok.speller()));

        // Null media_start + empty chain + non-zero key -> 0 cap (returns null).
        const null_ms_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = null, .chain = &.{} };
        try testing.expectEqual(@as(?pc.RespelledPrompt, null), try cache.respelledPromptWithMedia(a, &prompt_post, false, dense, null_ms_rule, tok.speller()));

        // Pre-media text IS respelled and media_start shifts cleanly with media_chain == null.
        const rec_pre = [_]u32{ IM_S, '.', '\n', '\n', IMG, IMG, 'z' };
        a.free(cache.entries.items[0].tokens);
        cache.entries.items[0].tokens = try a.dupe(u32, &rec_pre);
        cache.entries.items[0].stampHead();
        const prompt_pre = [_]u32{ IM_S, MERGED, IMG, IMG, 'z' };
        const pre_rule: pc.MediaRule = .{ .vision_key = 0xA1, .media_start = 2, .chain = &.{} };
        const res = (try cache.respelledPromptWithMedia(a, &prompt_pre, false, dense, pre_rule, tok.speller())) orelse return error.TestExpectedRespell;
        defer res.deinit(a);
        try testing.expectEqual(@as(?[]MediaSpan, null), res.media_chain);
        try testing.expectEqual(@as(?usize, 4), res.media_start);
        try testing.expectEqualSlices(u32, &rec_pre, res.tokens);
    }
}

test "HotPrefixCache: recordsStamp moves on post-media edits and tracks SSD tokens_hash across cutEntryTo and loadEntryAt" {
    const disk_format = @import("disk_format.zig");
    const a = testing.allocator;
    const io = testing.io;
    const dense = kv_quant.KVQuantConfig.dense;

    // (a) RAM media record: mutating a token AFTER media_start moves recordsStamp().
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    const ram_toks = try a.dupe(u32, &.{ 1, 2, 3, 4, 99, 99, 10, 11, 12 });
    try cache.entries.append(a, .{
        .tokens = ram_toks,
        .has_tools = false,
        .vision_key = 0xBEEF,
        .media_start = 4,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 0,
    });
    const s_ram0 = cache.recordsStamp();
    cache.entries.items[0].tokens[8] = 777; // post-media token edit!
    const s_ram1 = cache.recordsStamp();
    try testing.expect(s_ram0 != s_ram1);

    // (b) Real DiskTier (host-only, zero GPU): cutEntryTo updates tokens_hash and moves recordsStamp(),
    //     and reloading via DiskTier.init (loadEntryAt) populates tokens_hash accurately.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var tier = try kv_disk_cache.DiskTier.init(a, io, root_base, "fp-records-stamp", 0, 128);
    const e_dir = try std.fmt.allocPrint(a, "{s}/e1", .{tier.root});
    defer a.free(e_dir);
    try tier.fs.mkdirp(e_dir);

    var initial_toks: [20]u32 = undefined;
    for (&initial_toks, 0..) |*t, i| t.* = @intCast(100 + i);
    const owned_toks = try a.dupe(u32, &initial_toks);
    const tok_path = try std.fmt.allocPrint(a, "{s}/tokens.bin", .{e_dir});
    defer a.free(tok_path);
    const tok_bytes = std.mem.sliceAsBytes(owned_toks);
    try tier.fs.writeAt(tok_path, true, 0, tok_bytes, tok_bytes.len);
    const chunk0_path = try std.fmt.allocPrint(a, "{s}/c000000.safetensors", .{e_dir});
    defer a.free(chunk0_path);
    const dummy_chunk: [16]u8 = @splat(0);
    try tier.fs.writeAt(chunk0_path, true, 0, &dummy_chunk, dummy_chunk.len);

    const disk_entry: kv_disk_cache.IndexEntry = .{
        .id = 1,
        .tokens = owned_toks,
        .tokens_hash = disk_format.hashTokens(owned_toks),
        .kv_len = 20,
        .has_tools = false,
        .quant = dense,
        .bytes = tok_bytes.len + dummy_chunk.len,
        .chunk_bytes = try a.dupe(u64, &.{dummy_chunk.len}),
        .ssm_positions = try a.alloc(u32, 0),
        .ssm_bytes = try a.alloc(u64, 0),
        .vision_key = 0xCAFE,
        .media_start = 4,
        .last_used = 1,
    };
    try tier.entries.append(a, disk_entry);
    tier.total_bytes = disk_entry.bytes;
    try tier.writeMeta(disk_entry);
    cache.disk = tier;

    const s_before_cut = cache.recordsStamp();
    // Cut entry to 12 tokens (still > media_start = 4): trims post-media tail, recomputes tokens_hash, moves stamp.
    cache.disk.?.cutEntryTo(0, 12);
    const e_after = &cache.disk.?.entries.items[0];
    try testing.expectEqual(@as(usize, 12), e_after.tokens.len);
    try testing.expectEqual(disk_format.hashTokens(e_after.tokens), e_after.tokens_hash);
    try testing.expect(e_after.tokens_hash != disk_format.hashTokens(&initial_toks));
    const s_after_cut = cache.recordsStamp();
    try testing.expect(s_before_cut != s_after_cut);

    // Close the first tier before reopening the VFS root to verify `loadEntryAt` populates `tokens_hash`.
    const cut_hash = e_after.tokens_hash;
    cache.disk.?.deinit();
    cache.disk = null;

    var reloaded = try kv_disk_cache.DiskTier.init(a, io, root_base, "fp-records-stamp", 0, 128);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 1), reloaded.entries.items.len);
    try testing.expectEqual(@as(usize, 12), reloaded.entries.items[0].tokens.len);
    try testing.expectEqual(cut_hash, reloaded.entries.items[0].tokens_hash);
    try testing.expectEqual(disk_format.hashTokens(reloaded.entries.items[0].tokens), reloaded.entries.items[0].tokens_hash);
}

test "R2P-04: ringed SSD restore populates disk_restore while preserving admission contract" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "fp-r2p-ring-owned", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1 << 40, 2 << 40);

    var prompt: [600]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(500 + i);
    var src_kv = try KVCache.init(testing.allocator, 2);
    defer src_kv.deinit();
    src_kv.setSwaRing(128);
    try util.ringFill(&src_kv, s, 2, 128, 0, 600, 64);

    _ = try hc.commit(&src_kv, &prompt, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    const disk_id = hc.disk.?.entries.items[0].id;

    var dst_kv = try KVCache.init(testing.allocator, 2);
    defer dst_kv.deinit();
    dst_kv.setSwaRing(128);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&dst_kv, &moe_off, null, s, &prompt, false, 0, null, null);
    try testing.expectEqual(@as(usize, 599), hit.matched);
    try testing.expect(!hit.ownsRestoredRows());
    try testing.expect(hit.disk_restore != null);
    try testing.expectEqual(disk_id, hit.disk_restore.?.id);
    try testing.expectEqual(@as(u32, 599), hit.disk_restore.?.rows);
}

test "S10 highestCheckpointAtOrBelow and highestCoveringCheckpoint: binary search matches linear/retry references" {
    const prefix_arch = @import("arch/prefix.zig");
    const linearRef = struct {
        fn run(cps: []const trunk_mod.SSMCheckpoint, limit: usize) ?*const trunk_mod.SSMCheckpoint {
            var picked: ?*const trunk_mod.SSMCheckpoint = null;
            for (cps) |*cp| {
                if (cp.layers.len == 0 or cp.isReleased()) continue;
                if (cp.pos > limit) break;
                picked = cp;
            }
            return picked;
        }
    }.run;
    const coverRef = struct {
        fn run(cps: []const trunk_mod.SSMCheckpoint, limit: usize) ?*const trunk_mod.SSMCheckpoint {
            var cap = limit;
            while (linearRef(cps, cap)) |cp| {
                const src = HotPrefixCache.qsaHistorySource(cps, cp) orelse cp;
                if (prefix_arch.aux.checkpointQsaCoversPos(cp, src, cp.pos)) return cp;
                if (cp.pos == 0) break;
                cap = cp.pos - 1;
            }
            return null;
        }
    }.run;

    var empty_layers = [_]trunk_mod.SSMCacheEntrySnapshot{};
    var dummy_layer = [_]trunk_mod.SSMCacheEntrySnapshot{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
    }};
    var cps: [160]trunk_mod.SSMCheckpoint = undefined;
    for (&cps, 0..) |*cp, i| {
        const pos: usize = if (i > 0 and i % 11 == 0) cps[i - 1].pos else (i + 1) * 64;
        cp.* = .{
            .pos = pos,
            .layers = if (i % 13 == 0) &empty_layers else &dummy_layer,
            .released = (i % 7 == 0),
        };
    }
    for ([_]usize{ 0, 1, 2, 16, 64, 160 }) |n| {
        const slice = cps[0..n];
        for ([_]usize{ 0, 63, 64, 65, 512, 704, 1024, 5000, 10_240, 999_999 }) |limit| {
            try testing.expectEqual(linearRef(slice, limit), HotPrefixCache.highestCheckpointAtOrBelow(slice, limit));
            try testing.expectEqual(coverRef(slice, limit), HotPrefixCache.highestCoveringCheckpoint(slice, limit));
        }
    }
}

test "S1 recordsStamp: cached tokens_hash moves on token updates while preserving fallback when tokens_hash == 0" {
    const df = @import("disk_format.zig");
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();

    const toks_a = try a.dupe(u32, &.{ 10, 20, 30, 40, 50 });
    const toks_b = try a.dupe(u32, &.{ 10, 20, 99, 40, 50 });
    defer a.free(toks_b);
    try cache.entries.append(a, .{
        .tokens = toks_a,
        .tokens_hash = df.hashTokens(toks_a),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 0,
    });
    const s0 = cache.recordsStamp();
    try testing.expectEqual(s0, cache.recordsStamp());

    // Update entry tokens + cached hash -> stamp moves.
    @memcpy(cache.entries.items[0].tokens, toks_b);
    cache.entries.items[0].tokens_hash = df.hashTokens(cache.entries.items[0].tokens);
    const s1 = cache.recordsStamp();
    try testing.expect(s0 != s1);

    // Raw literal with `tokens_hash == 0` still falls back to hashing slice directly.
    cache.entries.items[0].tokens_hash = 0;
    const s_raw0 = cache.recordsStamp();
    cache.entries.items[0].tokens[2] = 777;
    try testing.expect(s_raw0 != cache.recordsStamp());

    // PendingDiskFlush cached `tokens_hash`.
    const pd_toks = try a.dupe(u32, &.{ 1, 2, 3, 4, 5 });
    cache.pending_disk = .{
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .tokens = pd_toks,
        .tokens_hash = df.hashTokens(pd_toks),
        .has_tools = false,
    };
    const s_pd0 = cache.recordsStamp();
    cache.pending_disk.?.tokens[3] = 888;
    cache.pending_disk.?.tokens_hash = df.hashTokens(cache.pending_disk.?.tokens);
    try testing.expect(s_pd0 != cache.recordsStamp());
}

test "prefix_cache_index: the inline head compare plus the tail walk is exactly commonPrefixLen" {
    const cases = [_]struct { a: []const u32, b: []const u32, n: usize }{
        .{ .a = &.{}, .b = &.{ 1, 2, 3 }, .n = 0 }, // empty prompt: no compare, accepted
        .{ .a = &.{ 1, 2, 3 }, .b = &.{ 9, 2, 3 }, .n = 3 }, // first token differs
        .{ .a = &.{ 1, 2, 3 }, .b = &.{ 1, 9, 3 }, .n = 3 }, // differs inside the head
        .{ .a = &.{ 1, 2, 3 }, .b = &.{ 1, 2, 3 }, .n = 3 }, // equal short pair
        .{ .a = &.{ 1, 2, 3 }, .b = &.{ 1, 2, 3, 4 }, .n = 3 }, // prompt longer than the entry
        .{ .a = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .b = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .n = 9 }, // equal past the head
        .{ .a = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .b = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 99 }, .n = 9 }, // diverges past the head
        .{ .a = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .b = &.{ 5, 6, 7, 8, 9, 10, 11, 99 }, .n = 8 }, // diverges at the head's edge
        .{ .a = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .b = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .n = 4 }, // cut by the served span
        .{ .a = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .b = &.{ 5, 6, 99, 8, 9, 10, 11, 12, 13 }, .n = 2 }, // cut before the divergence
    };
    const policy = @import("prefix_policy.zig");
    for (cases) |c| {
        const head = pci.entryHead(c.a);
        const hs: []const u32 = head.ids[0..head.len];
        const h = @min(hs.len, c.n);
        const hshared = pci.headShared(hs[0..h], c.b[0..h]);
        // The head compare alone is the whole walk cut to the head ...
        try testing.expectEqual(policy.commonPrefixLen(c.a, c.b, h), hshared);
        // ... and the tail walk from where the head ended completes it.
        const full = if (hshared < h) hshared else h + policy.commonPrefixLen(c.a[h..], c.b[h..], c.n - h);
        try testing.expectEqual(policy.commonPrefixLen(c.a, c.b, c.n), full);
    }
}

test "prefix_cache_index: lookups count every served entry as a candidate, head-disagreeing or not, as the plain walk did" {
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.init(a, 8);
    defer cache.deinit();
    const toks = [_][]const u32{
        &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 },
        &.{ 9, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, // first token differs: counted, never walked
        &.{ 1, 2, 3, 4, 5, 6, 7, 8, 90, 10 }, // shares the head and one token past it
        &.{ 1, 2, 3 }, // shorter than the head
    };
    for (toks, 0..) |t, i| {
        var e: pc.Entry = .{
            .tokens = try a.dupe(u32, t),
            .has_tools = false,
            .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
            .last_used = i + 1,
            .quant_config = dense,
            .kv_bytes = 0,
        };
        // Half the entries are stamped, half left to read their head fresh: both must agree.
        if (i % 2 == 0) e.stampHead();
        try cache.entries.append(a, e);
    }
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    var probe: pc.MatchProbe = .{};
    const m = cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, false, &probe) orelse return error.TestExpectedMatch;
    try testing.expectEqual(@as(usize, 0), m.idx);
    try testing.expectEqual(@as(usize, 10), m.shared);
    try testing.expectEqual(@as(usize, 4), probe.candidates);
    try testing.expectEqual(@as(usize, 10), probe.best_raw);
}

/// A hand-built RAM entry: a zero-length snapshot and a fixed bill, so the eviction policy is
/// tested without a GPU.
fn slruEntry(a: std.mem.Allocator, tokens: []const u32, kv_bytes: u64, last_used: u64) !pc.Entry {
    return .{
        .tokens = try a.dupe(u32, tokens),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = trunk_mod.KVQuantConfig.dense },
        .last_used = last_used,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = kv_bytes,
    };
}

fn slruAppend(hc: *HotPrefixCache, tokens: []const u32, kv_bytes: u64, last_used: u64) !void {
    try hc.entries.append(hc.allocator, try slruEntry(hc.allocator, tokens, kv_bytes, last_used));
    hc.current_kv_bytes += kv_bytes;
}

test "HotPrefixCache: an entry larger than half the budget stays probationary on repeat hits" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer hc.deinit();
    // A 400-byte prefix the protected share holds.
    try slruAppend(&hc, &.{ 1, 2 }, 400, 1);
    slruOps.recordHit(&hc, 0);
    try testing.expect(hc.entries.items[0].protected);
    // 600 bytes is over the 500-byte share: repeated hits never promote it and never displace the
    // entry the share does hold.
    try slruAppend(&hc, &.{ 3, 4 }, 600, 2);
    slruOps.recordHit(&hc, 1);
    slruOps.recordHit(&hc, 1);
    try testing.expectEqual(@as(u32, 2), hc.entries.items[1].hit_count);
    try testing.expect(!hc.entries.items[1].protected);
    try testing.expect(hc.entries.items[0].protected);

    // Exactly the share may be protected: 500 of 1000.
    var edge = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer edge.deinit();
    try slruAppend(&edge, &.{ 5, 6 }, 500, 1);
    slruOps.recordHit(&edge, 0);
    try testing.expect(edge.entries.items[0].protected);
}

test "HotPrefixCache: protected entries over the byte share demote the oldest protected first" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer hc.deinit();
    for (1..4) |i| {
        try slruAppend(&hc, &.{@intCast(i)}, 200, i);
        slruOps.recordHit(&hc, i - 1);
    }
    // 600 protected bytes over the 500-byte share: the oldest protected entry demoted, not dropped.
    try testing.expectEqual(@as(usize, 3), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 600), hc.current_kv_bytes);
    try testing.expect(!hc.entries.items[0].protected);
    try testing.expect(hc.entries.items[1].protected and hc.entries.items[2].protected);
    var protected_bytes: u64 = 0;
    for (hc.entries.items) |*e| if (e.protected) {
        protected_bytes += e.kv_bytes;
    };
    try testing.expect(protected_bytes <= hc.max_kv_bytes / 2);
}

test "HotPrefixCache: an entry grown in place past the byte share demotes cleanly to probationary" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer hc.deinit();
    try slruAppend(&hc, &.{ 1, 2 }, 400, 1);
    try slruAppend(&hc, &.{ 2, 2 }, 100, 2);
    slruOps.recordHit(&hc, 0);
    slruOps.recordHit(&hc, 1);
    try testing.expect(hc.entries.items[0].protected and hc.entries.items[1].protected);

    // An in-place continuation grows entry 0 past the 500-byte share; the continuation's own hit
    // demotes it back to probationary instead of letting it hold the protected tier.
    hc.current_kv_bytes += 200;
    hc.entries.items[0].kv_bytes = 600;
    slruOps.recordHit(&hc, 0);
    try testing.expect(!hc.entries.items[0].protected);
    try testing.expectEqual(@as(u32, 2), hc.entries.items[0].hit_count);
    var protected_bytes: u64 = 0;
    for (hc.entries.items) |*e| if (e.protected) {
        protected_bytes += e.kv_bytes;
    };
    try testing.expect(protected_bytes <= hc.max_kv_bytes / 2);
    // The grown entry is the probationary victim now, ahead of the protected one.
    try testing.expectEqual(@as(?usize, 0), hc.lruIndexExcluding(null, null));

    // A growth no hit recorded yet (the state a commit replacement leaves) is normalized before
    // the next victim is picked.
    hc.entries.items[0].protected = true;
    hc.entries.items[0].last_used = 3;
    // The oversized entry demotes alone: the healthy small protected entry keeps its tier and the
    // oversized one (the more recently used) is the probationary victim.
    try testing.expectEqual(@as(?usize, 0), hc.lruIndexExcluding(null, null));
    try testing.expect(!hc.entries.items[0].protected);
    try testing.expect(hc.entries.items[1].protected);
}

test "HotPrefixCache: setBudget shrink demotes the oversized protected entry, not the healthy small ones" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 2000);
    defer hc.deinit();
    try slruAppend(&hc, &.{ 1, 1 }, 600, 100);
    try slruAppend(&hc, &.{ 2, 2 }, 200, 90);
    try slruAppend(&hc, &.{ 3, 3 }, 200, 95);
    for (hc.entries.items) |*e| e.protected = true;

    // Share becomes 500: the 600-byte entry can never fit; the two 200-byte entries (400) can.
    hc.setBudget(900);
    try testing.expectEqual(@as(usize, 2), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 400), hc.current_kv_bytes);
    for (hc.entries.items) |*e| {
        try testing.expectEqual(@as(u64, 200), e.kv_bytes);
        try testing.expect(e.protected);
    }

    // Without the shrink-eviction (budget equal to residency) the demotion is still per entry.
    var keep = HotPrefixCache.initWithMem(testing.allocator, 8, 4000);
    defer keep.deinit();
    try slruAppend(&keep, &.{ 4, 4 }, 600, 100);
    try slruAppend(&keep, &.{ 5, 5 }, 200, 90);
    try slruAppend(&keep, &.{ 6, 6 }, 200, 95);
    for (keep.entries.items) |*e| e.protected = true;
    keep.setBudget(1000);
    try testing.expect(!keep.entries.items[0].protected);
    try testing.expect(keep.entries.items[1].protected and keep.entries.items[2].protected);
    try testing.expectEqual(@as(?usize, 0), keep.lruIndexExcluding(null, null));
}

test "HotPrefixCache: protected demotion handles last_used at u64 max" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer hc.deinit();
    try slruAppend(&hc, &.{ 1, 1 }, 300, std.math.maxInt(u64));
    try slruAppend(&hc, &.{ 2, 2 }, 300, 5);
    for (hc.entries.items) |*e| e.protected = true;

    // 600 protected over the 500-byte share: the older entry demotes; the maxInt one survives.
    _ = hc.lruIndexExcluding(null, null);
    try testing.expect(hc.entries.items[0].protected);
    try testing.expect(!hc.entries.items[1].protected);

    // Every candidate at maxInt still terminates and lands within the share.
    var tied = HotPrefixCache.initWithMem(testing.allocator, 8, 1000);
    defer tied.deinit();
    try slruAppend(&tied, &.{ 3, 3 }, 300, std.math.maxInt(u64));
    try slruAppend(&tied, &.{ 4, 4 }, 300, std.math.maxInt(u64));
    for (tied.entries.items) |*e| e.protected = true;
    _ = tied.lruIndexExcluding(null, null);
    var protected_bytes: u64 = 0;
    for (tied.entries.items) |*e| if (e.protected) {
        protected_bytes += e.kv_bytes;
    };
    try testing.expectEqual(@as(u64, 300), protected_bytes);
}

test "proof(PrefixSoundness.hybrid_ranking_loss, one_search): hybrid ranking picks deliverable fallback checkpoint over terminal-only full match" {
    // proof/prefix-cooler/PrefixSoundness.lean: hybrid_ranking_loss, one_search
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const makeCp = struct {
        fn build(alloc: std.mem.Allocator, positions: []const usize) ![]trunk_mod.SSMCheckpoint {
            const cps = try alloc.alloc(trunk_mod.SSMCheckpoint, positions.len);
            errdefer alloc.free(cps);
            for (positions, 0..) |pos, i| {
                const layers = try alloc.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
                layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
                cps[i] = .{ .pos = pos, .layers = layers };
            }
            return cps;
        }
    }.build;
    const makeEntry = struct {
        fn build(alloc: std.mem.Allocator, id: u64, toks: []const u32, cps: []trunk_mod.SSMCheckpoint) !pc.Entry {
            return .{
                .id = id,
                .tokens = try alloc.dupe(u32, toks),
                .has_tools = false,
                .snapshot = .{ .entries = try alloc.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = alloc, .config = dense },
                .last_used = id,
                .quant_config = dense,
                .kv_bytes = 0,
                .ssm_checkpoints = cps,
                .ssm_bytes = 0,
            };
        }
    }.build;

    var prompt: [1024]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(100 + i);
    var fallback_toks: [1024]u32 = prompt;
    fallback_toks[900] = 999_999; // shares 900 tokens, checkpoint at 768

    // Both insertion orders: A (full 1024 match, sole cp=1024 > clamp 1023) must NOT beat B (shared=900, cp=768).
    for ([_]bool{ false, true }) |b_first| {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        if (b_first) {
            try cache.entries.append(a, try makeEntry(a, 2, &fallback_toks, try makeCp(a, &.{768})));
            try cache.entries.append(a, try makeEntry(a, 1, &prompt, try makeCp(a, &.{1024})));
        } else {
            try cache.entries.append(a, try makeEntry(a, 1, &prompt, try makeCp(a, &.{1024})));
            try cache.entries.append(a, try makeEntry(a, 2, &fallback_toks, try makeCp(a, &.{768})));
        }

        const m = cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, true, null) orelse return error.TestExpectedMatch;
        try testing.expectEqual(@as(u64, 2), cache.entries.items[m.idx].id);
        try testing.expectEqual(@as(usize, 900), m.shared);

        // Extending prompt by 1 token makes cp=1024 <= clampLen(1024, 1025) = 1024 deliverable, so A wins.
        var ext_prompt: [1025]u32 = undefined;
        @memcpy(ext_prompt[0..1024], &prompt);
        ext_prompt[1024] = 888_888;
        const m_ext = cache.findBestRestorableMatch(&ext_prompt, false, 0, null, &.{}, dense, true, null) orelse return error.TestExpectedMatch;
        try testing.expectEqual(@as(u64, 1), cache.entries.items[m_ext.idx].id);
        try testing.expectEqual(@as(usize, 1024), m_ext.shared);
    }

    // Sole terminal-only full-match entry reports null match while probe still records the raw candidate.
    {
        var cache = HotPrefixCache.init(a, 4);
        defer cache.deinit();
        try cache.entries.append(a, try makeEntry(a, 1, &prompt, try makeCp(a, &.{1024})));
        var probe: pc.MatchProbe = .{};
        try testing.expect(cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, true, &probe) == null);
        try testing.expectEqual(@as(usize, 1), probe.candidates);
        try testing.expectEqual(@as(usize, 1024), probe.best_raw);
    }
}

test "proof(CacheEvictionLedger.room_test): retainNewEntry declines cleanly at u64.max without integer overflow" {
    // proof/prefix-cooler/CacheEvictionLedger.lean: room_test
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.initWithMem(a, 4, 1024);
    defer cache.deinit();
    cache.current_kv_bytes = std.math.maxInt(u64);

    const incoming: pc.Entry = .{
        .id = 42,
        .tokens = try a.dupe(u32, &.{ 1, 2, 3, 4 }),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 1,
    };
    const kept = try cache.retainNewEntry(incoming);
    try testing.expect(!kept);
    try testing.expectEqual(@as(usize, 0), cache.entries.items.len);
    try testing.expectEqual(std.math.maxInt(u64), cache.current_kv_bytes);
}

// Splithunt Round-2 RED test attacking #1109 (`PrefixSoundness.hybrid_ranking_loss` & `restoreWouldPinEntry`):
// Under `ssd_first == true`, `findBestRestorableMatch` ranks a giant lien entry (`restoreWouldPinEntry == true`,
// which `lookupAndRestoreWithMedia` unconditionally declines to 0 tokens) by its nominal checkpoint position,
// allowing it to outrank and shadow a smaller healthy non-lien RAM entry!
test "splithunt2: #1109 SSD-first lien-declined RAM entry must not shadow healthy non-lien RAM entry" {
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const makeCp = struct {
        fn build(alloc: std.mem.Allocator, pos: usize) ![]trunk_mod.SSMCheckpoint {
            const cps = try alloc.alloc(trunk_mod.SSMCheckpoint, 1);
            errdefer alloc.free(cps);
            const layers = try alloc.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
            layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            cps[0] = .{ .pos = pos, .layers = layers };
            return cps;
        }
    }.build;

    const min_bytes: u64 = 64 * 1024 * 1024;
    var giant_toks: [10_000]u32 = undefined;
    for (&giant_toks, 0..) |*tok, i| tok.* = @intCast(i + 1);
    var prompt: [200]u32 = undefined;
    @memcpy(prompt[0..100], giant_toks[0..100]);
    for (prompt[100..], 0..) |*tok, i| tok.* = @intCast(900_000 + i);

    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    cache.ssd_first = true;
    cache.restore_pin_min_bytes = min_bytes;

    // Entry 1 (giant lien): 10,000 tokens, kv_bytes == min_bytes, cp@100 -> 100*64=6400 < 10000 -> DECLINED by restoreWouldPinEntry!
    try cache.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &giant_toks),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = min_bytes,
        .ssm_checkpoints = try makeCp(a, 100),
        .ssm_bytes = 0,
    });
    // Entry 2 (healthy compact): 100 tokens, kv_bytes == 1 MiB < min_bytes, cp@96 -> fully deliverable!
    try cache.entries.append(a, .{
        .id = 2,
        .tokens = try a.dupe(u32, giant_toks[0..100]),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 2,
        .quant_config = dense,
        .kv_bytes = 1024 * 1024,
        .ssm_checkpoints = try makeCp(a, 96),
        .ssm_bytes = 0,
    });

    // `findBestRestorableMatch` must pick deliverable Entry 2 (cp@96), NOT lien-declined Entry 1 (cp@100 -> 0 delivered)!
    const m = cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, true, null) orelse return error.TestExpectedMatch;
    try testing.expectEqual(@as(u64, 2), cache.entries.items[m.idx].id);
    // And `restoreEntry` must credit healthy Entry 2 instead of returning 0 due to Entry 1 shadowing it!
    const rm = cache.restoreEntry(&prompt, .{
        .has_tools = false,
        .vision_key = 0,
        .media_start = null,
        .media_chain = &.{},
        .quant_config = dense,
        .require_ssm_checkpoint = true,
    });
    try testing.expectEqual(@as(u64, 2), rm.id);
    try testing.expectEqual(@as(u64, 100), rm.tokens);
}

// Splithunt Round-3 RED tests attacking #1122 (`entryDeclinedByLien` + `deliverableShare` in `prefix_cache_index.zig`):
// 1. For ringed non-hybrid entries (`!hybrid`), `deliverableShare` ignores `ringRestore(e, shared, prompt_len)` and
//    returns raw `shared`. A giant ringed entry matching 1,000 raw tokens whose only usable ring checkpoint sits at
//    `step = 100` delivers only 100 tokens (`100 * 64 < 10_000` -> a lien!), yet BOTH `entryDeclinedByLien` and
//    `lookupImpl` weigh `1,000` (`1,000 * 64 >= 10_000`) and admit the lien restore, pinning the giant entry in RAM
//    and shadowing a compact healthy entry!
test "splithunt3: #1122 SSD-first entryDeclinedByLien and lookup must weigh deliverable ring tokens" {
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const min_bytes: u64 = 64 * 1024 * 1024;

    var giant_toks: [10_000]u32 = undefined;
    for (&giant_toks, 0..) |*tok, i| tok.* = @intCast(i + 1);
    var prompt: [1500]u32 = undefined;
    @memcpy(prompt[0..1000], giant_toks[0..1000]);
    for (prompt[1000..], 0..) |*tok, i| tok.* = @intCast(900_000 + i);

    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    cache.ssd_first = true;
    cache.restore_pin_min_bytes = min_bytes;

    const makeRingSnap = struct {
        fn build(alloc: std.mem.Allocator, step: usize, window: usize) !trunk_mod.KVCacheSnapshot {
            const ents = try alloc.alloc(trunk_mod.KVCacheEntry, 1);
            var e = @import("kv_cache.zig").newEmptyKVEntry();
            e.initialized = true;
            e.ringed = true;
            e.base = step -| window;
            e.offset = @min(step, window);
            ents[0] = e;
            return .{
                .entries = ents,
                .step = step,
                .allocator = alloc,
                .config = dense,
                .swa_ring_window = @intCast(window),
            };
        }
    }.build;

    const giant_cps = try a.alloc(trunk_mod.KVCacheSnapshot, 1);
    giant_cps[0] = try makeRingSnap(a, 100, 64);

    // Entry 1 (giant ringed lien): 10,000 tokens, window=64, end ring only covers [9936..10000], sole ring_cp@100.
    // At shared=1,000, `ringRestore` delivers only 100 tokens -> 100 * 64 = 6,400 < 10,000 -> MUST BE DECLINED!
    try cache.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &giant_toks),
        .has_tools = false,
        .snapshot = try makeRingSnap(a, 10_000, 64),
        .ring_cps = giant_cps,
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = min_bytes,
    });
    // Entry 2 (compact healthy ringed): 96 tokens, kv_bytes = 1 MiB < min_bytes, delivers 96 tokens cleanly.
    try cache.entries.append(a, .{
        .id = 2,
        .tokens = try a.dupe(u32, giant_toks[0..96]),
        .has_tools = false,
        .snapshot = try makeRingSnap(a, 96, 64),
        .last_used = 2,
        .quant_config = dense,
        .kv_bytes = 1024 * 1024,
    });

    // Entry 1 only delivers 100 tokens out of 10,000 (lien!), so `findBestRestorableMatch` must pick Entry 2!
    const m = cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, false, null) orelse return error.TestExpectedMatch;
    try testing.expectEqual(@as(u64, 2), cache.entries.items[m.idx].id);
}

// 2. For hybrid entries (`hybrid == true`), `deliverableShare` calls `highestCheckpointAtOrBelow` instead of
//    `highestCoveringCheckpoint`. When a giant entry has `cp@100` (QSA-covered) and `cp@1000` (QSA history gap),
//    only 100 tokens are actually deliverable (`100 * 64 < 10_000` -> a lien!), yet `deliverableShare` returns `1,000`,
//    bypassing both `entryDeclinedByLien` and `lookupImpl`'s lien guard and pinning the giant entry for 100 tokens!
test "splithunt3: #1122 SSD-first entryDeclinedByLien and lookup must weigh QSA-covering hybrid tokens" {
    if (@import("arch/prefix.zig").aux.QSA_RING_ROWS == 0) return error.SkipZigTest;
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const min_bytes: u64 = 64 * 1024 * 1024;

    var giant_toks: [10_000]u32 = undefined;
    for (&giant_toks, 0..) |*tok, i| tok.* = @intCast(i + 1);
    var prompt: [1500]u32 = undefined;
    @memcpy(prompt[0..1000], giant_toks[0..1000]);
    for (prompt[1000..], 0..) |*tok, i| tok.* = @intCast(900_000 + i);

    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    cache.ssd_first = true;
    cache.restore_pin_min_bytes = min_bytes;

    // Build pooled bank covering ONLY 25 blocks * ratio 4 = 100 tokens (covers cp@100, does NOT cover cp@1000!).
    const pooled_buf: [25]f32 = @splat(0.0);
    const pooled_25 = mlx.mlx_array_new_data(&pooled_buf, &[_]c_int{ 1, 25, 1 }, 3, .float32);
    defer _ = mlx.mlx_array_free(pooled_25);

    const giant_cps = try a.alloc(trunk_mod.SSMCheckpoint, 2);
    {
        const l0 = try a.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
        var p0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&p0, pooled_25));
        l0[0] = .{
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .qsa_pooled = p0,
            .qsa_ratio = 4,
            .qsa_rows = 100,
            .initialized = true,
        };
        giant_cps[0] = .{ .pos = 100, .layers = l0 };

        // cp@1000 claims qsa_rows = 1000 (needs 250 blocks) while the only bank holds 25 blocks -> QSA gap!
        const l1 = try a.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
        l1[0] = .{
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .qsa_ratio = 4,
            .qsa_rows = 1000,
            .initialized = true,
        };
        giant_cps[1] = .{ .pos = 1000, .layers = l1 };
    }
    const compact_cps = try a.alloc(trunk_mod.SSMCheckpoint, 1);
    {
        const lc = try a.alloc(trunk_mod.SSMCacheEntrySnapshot, 1);
        var pc_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&pc_arr, pooled_25));
        lc[0] = .{
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .qsa_pooled = pc_arr,
            .qsa_ratio = 4,
            .qsa_rows = 96,
            .initialized = true,
        };
        compact_cps[0] = .{ .pos = 96, .layers = lc };
    }

    try cache.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &giant_toks),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = min_bytes,
        .ssm_checkpoints = giant_cps,
    });
    try cache.entries.append(a, .{
        .id = 2,
        .tokens = try a.dupe(u32, giant_toks[0..96]),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk_mod.KVCacheEntry, 0), .step = 0, .allocator = a, .config = dense },
        .last_used = 2,
        .quant_config = dense,
        .kv_bytes = 1024 * 1024,
        .ssm_checkpoints = compact_cps,
    });

    // Entry 1's highestCoveringCheckpoint is cp@100 (100 * 64 < 10_000 -> lien!), so Entry 2 (cp@96) must win!
    const m = cache.findBestRestorableMatch(&prompt, false, 0, null, &.{}, dense, true, null) orelse return error.TestExpectedMatch;
    try testing.expectEqual(@as(u64, 2), cache.entries.items[m.idx].id);
}

test "splithunt3: #1122 deliverableShare and restoreEntry weigh QSA-covering and ring deliverable tokens" {
    if (@import("arch/prefix.zig").aux.QSA_RING_ROWS == 0) return error.SkipZigTest;
    const a = testing.allocator;
    const dense = kv_quant.KVQuantConfig.dense;
    const min_bytes: u64 = 64 * 1024 * 1024;

    const pooled_buf: [25]f32 = @splat(0.0);
    const pooled_25 = mlx.mlx_array_new_data(&pooled_buf, &[_]c_int{ 1, 25, 1 }, 3, .float32);
    defer _ = mlx.mlx_array_free(pooled_25);

    var l0 = [_]trunk_mod.SSMCacheEntrySnapshot{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .qsa_pooled = pooled_25,
        .qsa_ratio = 4,
        .qsa_rows = 100,
        .initialized = true,
    }};
    var l1 = [_]trunk_mod.SSMCacheEntrySnapshot{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .qsa_ratio = 4,
        .qsa_rows = 1000,
        .initialized = true,
    }};
    const cps = [_]trunk_mod.SSMCheckpoint{
        .{ .pos = 100, .layers = &l0 },
        .{ .pos = 1000, .layers = &l1 },
    };
    // Direct `deliverableShare` must ignore the QSA-gap cp@1000 and report cp@100.
    try testing.expectEqual(@as(usize, 100), HotPrefixCache.deliverableShare(&cps, true, 1000));

    // Sole giant ringed entry whose `ring_cp@100` delivers 100/10_000 tokens must be declined by `restoreEntry` too.
    var giant_toks: [10_000]u32 = undefined;
    for (&giant_toks, 0..) |*tok, i| tok.* = @intCast(i + 1);
    var cache = HotPrefixCache.init(a, 4);
    defer cache.deinit();
    cache.ssd_first = true;
    cache.restore_pin_min_bytes = min_bytes;

    const ents = try a.alloc(trunk_mod.KVCacheEntry, 1);
    var re = @import("kv_cache.zig").newEmptyKVEntry();
    re.initialized = true;
    re.ringed = true;
    re.base = 10_000 - 64;
    re.offset = 64;
    ents[0] = re;
    const ring_cps = try a.alloc(trunk_mod.KVCacheSnapshot, 1);
    const cp_ents = try a.alloc(trunk_mod.KVCacheEntry, 1);
    var cpe = @import("kv_cache.zig").newEmptyKVEntry();
    cpe.initialized = true;
    cpe.ringed = true;
    cpe.base = 100 - 64;
    cpe.offset = 64;
    cp_ents[0] = cpe;
    ring_cps[0] = .{ .entries = cp_ents, .step = 100, .allocator = a, .config = dense, .swa_ring_window = 64 };

    try cache.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &giant_toks),
        .has_tools = false,
        .snapshot = .{ .entries = ents, .step = 10_000, .allocator = a, .config = dense, .swa_ring_window = 64 },
        .ring_cps = ring_cps,
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = min_bytes,
    });
    var prompt_ext: [10_001]u32 = undefined;
    @memcpy(prompt_ext[0..10_000], &giant_toks);
    prompt_ext[10_000] = 999_999;
    const key: HotPrefixCache.RestoreKey = .{
        .has_tools = false,
        .vision_key = 0,
        .media_start = null,
        .media_chain = &.{},
        .quant_config = dense,
        .require_ssm_checkpoint = false,
    };
    // Extending past 10_000 (`clampLen(10_000, 10_001) == 10_000`) is served by end ring [9936..10000] -> admitted!
    try testing.expectEqual(@as(u64, 1), cache.restoreEntry(&prompt_ext, key).id);
    // Exact-length `clampLen(10_000, 10_000) == 9_999` cannot be served by end ring (63 < 64), falls back to
    // `ring_cp@100` (100/10_000 -> lien!), so `restoreEntry` must decline it!
    try testing.expectEqual(@as(u64, 0), cache.restoreEntry(&giant_toks, key).id);
    // Diverged 1_000-token prefix likewise falls back to `ring_cp@100` -> declined by lien!
    try testing.expect(cache.findBestRestorableMatch(giant_toks[0..1000], false, 0, null, &.{}, dense, false, null) == null);
}
