// Unit tests extracted from src/kv_cache.zig.
const std = @import("std");
const mlx = @import("tensor.zig");
const mlx_util = @import("tensor_util.zig");
const kv_quant = @import("kv_quant.zig");
const mlx_pages = @import("tensor_pages.zig");
const model_mod = @import("model.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const trunk_helpers_test = @import("trunk_helpers_test.zig");
const test_support = @import("test_support.zig");
const sut = @import("kv_cache.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;
const ForwardCtx = model_handle.ForwardCtx;
const KVCache = sut.KVCache;
const KVCacheSnapshot = sut.KVCacheSnapshot;
const KVQuantConfig = kv_quant.KVQuantConfig;
const ModelConfig = model_mod.ModelConfig;
const SLIDING_TRIM_UNBOUNDED = sut.SLIDING_TRIM_UNBOUNDED;
const Trunk = trunk.Trunk;
const attn256RandBf16 = test_support.attn256RandBf16;
const kvAppendDummyAttn = trunk_helpers_test.kvAppendDummyAttn;
const kvAppendOperandsEqual = trunk_helpers_test.kvAppendOperandsEqual;
const kvAppendPacked = trunk_helpers_test.kvAppendPacked;
const kvAppendPrefill = trunk_helpers_test.kvAppendPrefill;
const materializedOwnedCopy = mlx_util.materializedOwnedCopy;
const maxAbsDiffF32 = trunk_helpers_test.maxAbsDiffF32;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
const qkvIdentityArray = test_support.qkvIdentityArray;
const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
const ringCheckpointFeed = trunk_helpers_test.ringCheckpointFeed;
const sliceAttentionSeq = mlx_util.sliceAttentionSeq;
const slidingTailSpan = sut.slidingTailSpan;
const slidingViewFor = sut.slidingViewFor;
const snapshotsBitEqual = test_support.snapshotsBitEqual;
const swaRingChunk = trunk_helpers_test.swaRingChunk;
const testKVWide = test_support.testKVWide;
const verifyRollbackEvalStorage = trunk_helpers_test.verifyRollbackEvalStorage;
const verifyRollbackValidPrefixEqual = trunk_helpers_test.verifyRollbackValidPrefixEqual;

/// Helper: create a dummy K or V tensor of shape [1, 1, seq_len, 1].
fn testKV(seq_len: usize, s: mlx.mlx_stream) mlx.mlx_array {
    const sl: c_int = @intCast(seq_len);
    const shape = [_]c_int{ 1, 1, sl, 1 };
    var arr = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&arr, &shape, 4, .float32, s);
    return arr;
}

/// A donor that reserved `reserve` rows and wrote `rows`, and a cache restored from its snapshot.
fn sharedRestoreFixture(s: mlx.mlx_stream, cfg: KVQuantConfig, reserve: usize, rows: c_int, donor: *KVCache, snap: *KVCacheSnapshot, warm: *KVCache) !mlx.mlx_array {
    donor.* = try KVCache.initWithConfig(testing.allocator, 1, cfg);
    donor.*.bound(test_request_end);
    donor.reserve(reserve);
    const k = try qkvIdentityArray(s, 2, rows, 64, 0.5, .bfloat16);
    var dv = try donor.update(0, k, k, s, 0);
    dv.deinit();
    snap.* = try donor.snapshot();
    warm.* = try KVCache.initWithConfig(testing.allocator, 1, cfg);
    warm.*.bound(test_request_end);
    try warm.restore(snap);
    return k;
}

/// Give a restored cache its own copy of every buffer, as a donated checkout owns them.
fn cowAffineOrDense(cache: *KVCache, s: mlx.mlx_stream) !void {
    for (cache.entries) |*e| {
        if (!e.initialized) continue;
        const bufs = [_]*mlx_pages.InPlace{ &e.keys, &e.values, &e.keys_scales, &e.keys_biases, &e.values_scales, &e.values_biases };
        const n: usize = if (cache.config.scheme == .off) 2 else 6;
        for (bufs[0..n]) |buf| {
            const owned = try materializedOwnedCopy(s, buf.array);
            _ = mlx.mlx_array_free(buf.array);
            buf.* = buf.replaced(owned);
        }
        e.shared_view = false;
    }
}

fn batchedAppendMatchesSolo(bits: u8) !void {
    try mlx.requireGpu();
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const cfg = kv_quant.KVQuantConfig.affine(bits);
    const ns = [_]usize{ 2, 4, 8 };
    const lens = [_]usize{ 2, 5, 3, 8, 4, 7, 6, 9 };
    for (ns) |n| {
        const solo = try alloc.alloc(KVCache, n);
        const batched = try alloc.alloc(KVCache, n);
        defer {
            for (solo) |*c| c.deinit();
            alloc.free(solo);
            for (batched) |*c| c.deinit();
            alloc.free(batched);
        }
        const solo_ptrs = try alloc.alloc(*KVCache, n);
        defer alloc.free(solo_ptrs);
        const batched_ptrs = try alloc.alloc(*KVCache, n);
        defer alloc.free(batched_ptrs);
        for (0..n) |i| {
            solo[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            solo[i].bound(test_request_end);
            batched[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            batched[i].bound(test_request_end);
            try kvAppendPrefill(&solo[i], lens[i], @intCast(0xA000 + i), s);
            try kvAppendPrefill(&batched[i], lens[i], @intCast(0xA000 + i), s);
            solo_ptrs[i] = &solo[i];
            batched_ptrs[i] = &batched[i];
        }
        const stacked_k = try kvAppendPacked(@intCast(n), 1, 0xC0FFE, s);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try kvAppendPacked(@intCast(n), 1, 0x0D15EA, s);
        defer _ = mlx.mlx_array_free(stacked_v);
        try KVCache.appendFromStacked(stacked_k, stacked_v, solo_ptrs, 0, s, 0, false);
        try KVCache.appendFromStacked(stacked_k, stacked_v, batched_ptrs, 0, s, 0, true);
        for (0..n) |i| {
            try kvAppendOperandsEqual(&solo[i].entries[0], &batched[i].entries[0], s);
            const attn_s = try kvAppendDummyAttn(&solo[i], s);
            defer _ = mlx.mlx_array_free(attn_s);
            const attn_b = try kvAppendDummyAttn(&batched[i], s);
            defer _ = mlx.mlx_array_free(attn_b);
            try testing.expect(try qsaArraysAllEqual(attn_s, attn_b, s));
        }
    }
}

fn batchedAppendOpCount(bits: u8) !void {
    try mlx.requireGpu();
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const cfg = kv_quant.KVQuantConfig.affine(bits);
    const ns = [_]usize{ 2, 4, 8 };
    const lens = [_]usize{ 2, 5, 3, 8, 4, 7, 6, 9 };
    var solo_at: [3]u64 = undefined;
    var bat_at: [3]u64 = undefined;
    for (ns, 0..) |n, ni| {
        const solo = try alloc.alloc(KVCache, n);
        const batched = try alloc.alloc(KVCache, n);
        defer {
            for (solo) |*c| c.deinit();
            alloc.free(solo);
            for (batched) |*c| c.deinit();
            alloc.free(batched);
        }
        const solo_ptrs = try alloc.alloc(*KVCache, n);
        defer alloc.free(solo_ptrs);
        const batched_ptrs = try alloc.alloc(*KVCache, n);
        defer alloc.free(batched_ptrs);
        for (0..n) |i| {
            solo[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            solo[i].bound(test_request_end);
            batched[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            batched[i].bound(test_request_end);
            try kvAppendPrefill(&solo[i], lens[i], @intCast(0xB000 + i), s);
            try kvAppendPrefill(&batched[i], lens[i], @intCast(0xB000 + i), s);
            solo_ptrs[i] = &solo[i];
            batched_ptrs[i] = &batched[i];
        }
        const stacked_k = try kvAppendPacked(@intCast(n), 1, 0x1111, s);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try kvAppendPacked(@intCast(n), 1, 0x2222, s);
        defer _ = mlx.mlx_array_free(stacked_v);
        const c_solo = mlx.op_count.load(.monotonic);
        try KVCache.appendFromStacked(stacked_k, stacked_v, solo_ptrs, 0, s, 0, false);
        solo_at[ni] = mlx.op_count.load(.monotonic) - c_solo;
        const c_bat = mlx.op_count.load(.monotonic);
        try KVCache.appendFromStacked(stacked_k, stacked_v, batched_ptrs, 0, s, 0, true);
        bat_at[ni] = mlx.op_count.load(.monotonic) - c_bat;
        errdefer std.debug.print("batched KV append op-count N={d}: solo {d} batched {d}\n", .{ n, solo_at[ni], bat_at[ni] });
        // On Cooler, `appendFromStacked(..., true)` takes `appendAffineApplies` -> `updatePacked`
        // (9 ops/slot, skipping eager dense dequantize views) vs solo `update` (11 ops/slot).
        try testing.expectEqual(11 * @as(u64, @intCast(n)), solo_at[ni]);
        try testing.expectEqual(9 * @as(u64, @intCast(n)), bat_at[ni]);
    }
    try testing.expect((bat_at[2] - bat_at[0]) < (solo_at[2] - solo_at[0]));
}

/// Walk a full-length cache and a ringed one through the same chunk schedule,
/// asserting the sliding view they hand SDPA is identical at every step.
fn swaRingWalk(kv_cfg: KVQuantConfig) !void {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const heads: c_int = 2;
    const dim: c_int = 64;

    var plain = try KVCache.initWithConfig(alloc, 1, kv_cfg);
    defer plain.deinit();
    plain.bound(test_request_end);
    var ringed = try KVCache.initWithConfig(alloc, 1, kv_cfg);
    defer ringed.deinit();
    ringed.bound(test_request_end);
    ringed.setSwaRing(window);

    // Three prefill chunks past the compaction cap, then decode steps past it
    // again: both crossings, and chunk 2 straddles the window boundary.
    var schedule: [3 + 400]c_int = undefined;
    for (schedule[0..3]) |*w| w.* = 300;
    for (schedule[3..]) |*w| w.* = 1;

    var pos: c_int = 0;
    for (schedule) |q_len| {
        const k = try swaRingChunk(s, pos, q_len, heads, dim);
        defer _ = mlx.mlx_array_free(k);
        const v = try swaRingChunk(s, pos + 7919, q_len, heads, dim);
        defer _ = mlx.mlx_array_free(v);
        const span = slidingTailSpan(window, @intCast(q_len), SLIDING_TRIM_UNBOUNDED);

        var pv = try plain.update(0, k, v, s, span);
        defer pv.deinit();
        var rv = try ringed.update(0, k, v, s, span);
        defer rv.deinit();

        try std.testing.expectEqual(@as(f32, 0), try maxAbsDiffF32(pv.kArr(), rv.kArr(), s));
        try std.testing.expectEqual(@as(f32, 0), try maxAbsDiffF32(pv.vArr(), rv.vArr(), s));
        pos += q_len;
    }

    // The point of the ring: the sliding layer's storage stays bounded while the
    // full-length cache has grown to the whole walk.
    try std.testing.expectEqual(@as(usize, @intCast(pos)), plain.seqLen(0));
    try std.testing.expect(ringed.seqLen(0) <= KVCache.ringCap(window));
    // Absolute position is preserved even though the rows are not.
    try std.testing.expectEqual(plain.absSeqLen(0), ringed.absSeqLen(0));
}

/// Two prefill chunks through `layers` ringed sliding layers at MiMo's sliding geometry: every
/// layer's view is read (standing in for its attention) and each chunk's reads are evaluated.
/// Returns the bytes still active after the second chunk, over what was active before either.
fn swaRingChunkResidue(kv_cfg: KVQuantConfig, layers: u32, chunk: c_int) !usize {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 128;
    var cache = try KVCache.initWithConfig(alloc, layers, kv_cfg);
    defer cache.deinit();
    cache.bound(test_request_end);
    cache.setSwaRing(window);
    var ks: [2]mlx.mlx_array = undefined;
    var vs: [2]mlx.mlx_array = undefined;
    for (&ks, &vs, 0..) |*k, *v, i| {
        k.* = try qkvIdentityArray(s, 8, chunk, 192, 0.3 + @as(f32, @floatFromInt(i)), .bfloat16);
        v.* = try qkvIdentityArray(s, 8, chunk, 128, 1.1 + @as(f32, @floatFromInt(i)), .bfloat16);
    }
    defer for (ks, vs) |k, v| {
        _ = mlx.mlx_array_free(k);
        _ = mlx.mlx_array_free(v);
    };
    for ([_][2]mlx.mlx_array{ ks, vs }) |pair| {
        const vec = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    var before: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&before));
    for (ks, vs) |k, v| {
        const reads = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(reads);
        for (0..layers) |li| {
            var view = try cache.update(@intCast(li), k, v, s, slidingTailSpan(window, @intCast(chunk), SLIDING_TRIM_UNBOUNDED));
            defer view.deinit();
            for ([_]mlx.mlx_array{ view.kArr(), view.vArr() }) |side| {
                var read = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(read);
                try mlx.check(mlx.mlx_sum(&read, side, false, s));
                _ = mlx.mlx_vector_array_append_value(reads, read);
            }
        }
        try mlx.check(mlx.mlx_eval(reads));
    }
    try mlx.check(mlx.mlx_synchronize(s));
    var after: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&after));
    return after -| before;
}

fn ringCheckpointRestore(kv_cfg: KVQuantConfig) !void {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const prompt: usize = 700;
    const backoff: usize = ModelConfig.SWA_RING_CHECKPOINT_BACKOFF;

    var live = try KVCache.initWithConfig(alloc, 2, kv_cfg);
    defer live.deinit();
    live.bound(test_request_end);
    live.setSwaRing(window);
    var plain = try KVCache.initWithConfig(alloc, 2, kv_cfg);
    defer plain.deinit();
    plain.bound(test_request_end);
    try ringCheckpointFeed(&live, &plain, window, 0, prompt, 250);

    var cp = (try live.ringCheckpoint(prompt, s)) orelse return error.TestExpectedRingCheckpoint;
    defer cp.deinit();
    try std.testing.expect(cp.ringServes(prompt) and cp.ringServes(prompt - backoff));
    try std.testing.expect(!cp.ringServes(prompt - backoff - 1));

    // A reply long enough that the ring compacts past the prompt end.
    try ringCheckpointFeed(&live, &plain, window, prompt, prompt + 600, 50);
    var end = try live.snapshotRetained(s);
    defer end.deinit();
    try std.testing.expect(!end.ringServes(prompt));

    var restored = try KVCache.initWithConfig(alloc, 2, kv_cfg);
    defer restored.deinit();
    restored.bound(test_request_end);
    restored.setSwaRing(window);
    try restored.restore(&end);
    try expectError(error.SlidingRingRewindPastWindow, restored.truncate(prompt - 1, s));
    // The checkpoint's rows take the ringed layers; the global layer clamps as always.
    try restored.restoreRing(&cp);
    try restored.truncate(prompt - 1, s);
    try plain.truncate(prompt - 1, s);
    try std.testing.expectEqual(prompt - 1, restored.absSeqLen(0));
    try std.testing.expectEqual(prompt - 1, restored.absSeqLen(1));
    // Every view after the restore is the full-length cache's, across a compaction.
    try ringCheckpointFeed(&restored, &plain, window, prompt - 1, prompt + 700, 100);
}

fn ringMarksCapture(kv_cfg: KVQuantConfig) !void {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const end: usize = 1400;
    // Inside a write that does not compact, two inside one that does, and one never reached.
    const at = [_]usize{ 100, 610, 690, end + 5 };

    var live = try KVCache.initWithConfig(alloc, 2, kv_cfg);
    defer live.deinit();
    live.bound(test_request_end);
    live.setSwaRing(window);
    var twin = try KVCache.initWithConfig(alloc, 2, kv_cfg);
    defer twin.deinit();
    twin.bound(test_request_end);
    twin.setSwaRing(window);
    var marks: [at.len]KVCacheSnapshot = undefined;
    var n: usize = 0;
    defer for (marks[0..n]) |*m| m.deinit();
    for (at) |p| {
        marks[n] = try live.ringMark(p);
        n += 1;
    }
    live.ring_marks = &marks;
    // Every view the marked cache hands a forward is its unmarked twin's.
    try ringCheckpointFeed(&live, &twin, window, 0, end, 300);
    live.ring_marks = &.{};
    var kept = try live.snapshotRetained(s);
    defer kept.deinit();
    var twin_kept = try twin.snapshotRetained(s);
    defer twin_kept.deinit();
    try std.testing.expect(try snapshotsBitEqual(&kept, &twin_kept, s));

    for (marks[0 .. at.len - 1]) |*m| {
        try std.testing.expect(live.ringMarkComplete(m));
        var ref = try KVCache.initWithConfig(alloc, 2, kv_cfg);
        defer ref.deinit();
        ref.bound(test_request_end);
        ref.setSwaRing(window);
        var scratch = try KVCache.initWithConfig(alloc, 2, kv_cfg);
        defer scratch.deinit();
        scratch.bound(test_request_end);
        try ringCheckpointFeed(&ref, &scratch, window, 0, m.step, 300);
        var want = (try ref.ringCheckpoint(m.step, s)) orelse return error.TestExpectedRingCheckpoint;
        defer want.deinit();
        try std.testing.expect(try snapshotsBitEqual(m, &want, s));
    }
    try std.testing.expect(!live.ringMarkComplete(&marks[at.len - 1]));
}

/// `mlx_metal_is_available` is true for a Metal-enabled build with no usable
/// GPU, so this probes a real stream plus a 1x1 zeros+eval instead.
fn mlxDeviceUsable() bool {
    var trash: [256]u8 = undefined;
    if (mlx.errorPending()) _ = mlx.takeError(&trash);
    if (mlx.noGpuBackend()) return false;
    const s = mlx.gpuStream();
    if (s.ctx == null) {
        _ = mlx.takeError(&trash);
        return false;
    }
    const shape = [_]c_int{ 1, 1 };
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    if (mlx.mlx_zeros(&a, &shape, 2, .float32, s) != 0) {
        _ = mlx.takeError(&trash);
        return false;
    }
    if (mlx.mlx_array_eval(a) != 0) {
        _ = mlx.takeError(&trash);
        return false;
    }
    return true;
}

fn verifyRollbackKvCase(config: KVQuantConfig, prefix_len: usize, force_growth: bool) !void {
    const allocator = testing.allocator;
    const stream = mlx.gpuStream();
    var cache = try KVCache.initWithConfig(allocator, 1, config);
    defer cache.deinit();
    cache.bound(test_request_end);
    var reference = try KVCache.initWithConfig(allocator, 1, config);
    defer reference.deinit();
    reference.bound(test_request_end);
    var prng = std.Random.DefaultPrng.init(1911 + prefix_len + @intFromBool(force_growth));
    if (prefix_len != 0) {
        const prefix = try attn256RandBf16(prng.random(), &.{ 1, 1, @intCast(prefix_len), 64 }, stream);
        defer _ = mlx.mlx_array_free(prefix);
        var cv = try cache.update(0, prefix, prefix, stream, 0);
        cv.deinit();
        var rv = try reference.update(0, prefix, prefix, stream, 0);
        rv.deinit();
        try verifyRollbackEvalStorage(&cache.entries[0]);
        try verifyRollbackEvalStorage(&reference.entries[0]);
    }
    const tail_len = if (force_growth and prefix_len != 0)
        KVCache.bufferCapacity(cache.entries[0].keys.array) - cache.entries[0].offset + 1
    else
        4;
    const tail = try attn256RandBf16(prng.random(), &.{ 1, 1, @intCast(tail_len), 64 }, stream);
    defer _ = mlx.mlx_array_free(tail);
    var offset = prefix_len;
    var ctx = ForwardCtx{ .cache = &cache, .moe_seq_offset = &offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var xfm: Trunk = undefined;
    xfm.allocator = allocator;
    xfm.fwd_gen = 0;
    var rollback = try Trunk.VerifyRollback.capture(&xfm, &ctx);
    defer rollback.deinit();
    var appended = try cache.update(0, tail, tail, stream, 0);
    appended.deinit();
    offset += tail_len;
    try verifyRollbackEvalStorage(&cache.entries[0]);
    rollback.restore();
    try testing.expectEqual(prefix_len, offset);
    try testing.expectEqual(reference.step, cache.step);
    try verifyRollbackValidPrefixEqual(&cache.entries[0], &reference.entries[0], stream);
    var resumed = try cache.update(0, tail, tail, stream, 0);
    resumed.deinit();
    var expected = try reference.update(0, tail, tail, stream, 0);
    expected.deinit();
    try verifyRollbackEvalStorage(&cache.entries[0]);
    try verifyRollbackEvalStorage(&reference.entries[0]);
    try testing.expectEqual(reference.step, cache.step);
    try verifyRollbackValidPrefixEqual(&cache.entries[0], &reference.entries[0], stream);
}

test "slidingTailSpan covers the whole block, not just the last query" {
    // Decode width: unchanged, exactly the window.
    try testing.expectEqual(@as(u32, 2048), slidingTailSpan(2048, 1, SLIDING_TRIM_UNBOUNDED));
    // A block of q queries needs window + q - 1 tail entries: the FIRST query
    // in the block reaches back furthest.
    try testing.expectEqual(@as(u32, 2052), slidingTailSpan(2048, 5, SLIDING_TRIM_UNBOUNDED));
    try testing.expectEqual(@as(u32, 2063), slidingTailSpan(2048, 16, SLIDING_TRIM_UNBOUNDED));
    // A PREFILL CHUNK is not special-cased any more: the old 32-wide cap kept
    // a chunk from ever taking the trim.
    try testing.expectEqual(@as(u32, 2080), slidingTailSpan(2048, 33, SLIDING_TRIM_UNBOUNDED));
    try testing.expectEqual(@as(u32, 2559), slidingTailSpan(512, 2048, SLIDING_TRIM_UNBOUNDED));
    // Non-sliding layer and empty forward still decline.
    try testing.expectEqual(@as(u32, 0), slidingTailSpan(0, 5, SLIDING_TRIM_UNBOUNDED));
    try testing.expectEqual(@as(u32, 0), slidingTailSpan(2048, 0, SLIDING_TRIM_UNBOUNDED));
    // max_width 1 is how the policy pins a forward to decode-only trimming.
    try testing.expectEqual(@as(u32, 4), slidingTailSpan(4, 1, 1));
    try testing.expectEqual(@as(u32, 0), slidingTailSpan(4, 2, 1));
}

test "slidingViewFor trims a sliding layer to the window tail and leaves a non-sliding one whole" {
    var cfg = ModelConfig{};
    cfg.has_sliding_window = true;
    cfg.sliding_window = 512;

    {
        const decode = slidingViewFor(&cfg, 20000, 1);
        try testing.expectEqual(@as(u32, 512), decode.span);
        try testing.expectEqual(@as(c_int, 512), decode.kv_len);

        const verify = slidingViewFor(&cfg, 20000, 8);
        try testing.expectEqual(@as(u32, 519), verify.span);
        try testing.expectEqual(@as(c_int, 519), verify.kv_len);

        const chunk = slidingViewFor(&cfg, 32768, 2048);
        try testing.expectEqual(@as(u32, 2559), chunk.span);
        try testing.expectEqual(@as(c_int, 2559), chunk.kv_len);
    }

    // A cache shorter than the span is not trimmed, and the reported kv_len is
    // what the view will actually be — masks are built from it.
    {
        const short = slidingViewFor(&cfg, 300, 8);
        try testing.expectEqual(@as(c_int, 300), short.kv_len);
    }

    cfg.has_sliding_window = false;
    {
        const full = slidingViewFor(&cfg, 20000, 8);
        try testing.expectEqual(@as(u32, 0), full.span);
        try testing.expectEqual(@as(c_int, 20000), full.kv_len);
    }
}

test "KVCache trims the tail view for a BLOCK-wide update, not just decode" {
    // The spec-verify shape: a block of queries lands at the tail of a cache
    // already longer than the window. Before the block trim, `new_len > 1`
    // fell through with view_start 0 and the layer read the ENTIRE cache.
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    // 10 prefill positions, untrimmed (a wide chunk keeps the full view).
    {
        const k = testKV(10, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(10, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        dv.deinit();
    }
    try testing.expectEqual(@as(usize, 10), cache.entries[0].offset);

    // Now a 3-wide verify block against a window of 4 → span 4 + 3 - 1 = 6.
    const span = slidingTailSpan(4, 3, SLIDING_TRIM_UNBOUNDED);
    try testing.expectEqual(@as(u32, 6), span);
    {
        const k = testKV(3, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(3, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, span);
        defer dv.deinit();
        const view_shape = mlx.getShape(dv.kArr());
        try testing.expectEqual(@as(c_int, 6), view_shape[2]);
        const v_shape = mlx.getShape(dv.vArr());
        try testing.expectEqual(@as(c_int, 6), v_shape[2]);
    }
    // Absolute bookkeeping is untouched by the view trim.
    try testing.expectEqual(@as(usize, 13), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 13), cache.step);
}

test "KVCache carries a V head dim narrower than K (MLA 192/128)" {
    // MLA scores over nope+rope (192) but stores values at v_head_dim (128).
    // The dense path used to derive BOTH buffers from the K shape, so the V
    // slice_update wrote a 128-wide chunk into a 192-wide window and the cache
    // silently mis-shaped — grow, write, view and truncate each have to read
    // their OWN buffer's last dim. MLX's SDPA has a 192/128 vector kernel, so
    // this geometry is served, not padded.
    //
    // A cache entry's geometry is fixed by its FIRST write, so this needs its
    // own cache — the 192/128 chunk cannot land in a buffer another test's
    // narrow prefill already shaped.
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Prefill 3 tokens, then two decode steps that grow both buffers.
    {
        const k = testKVWide(3, 192, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKVWide(3, 128, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        defer dv.deinit();
        try testing.expectEqual(@as(c_int, 192), mlx.getShape(dv.kArr())[3]);
        try testing.expectEqual(@as(c_int, 128), mlx.getShape(dv.vArr())[3]);
        try testing.expectEqual(@as(c_int, 3), mlx.getShape(dv.vArr())[2]);
    }
    for (0..2) |_| {
        const k = testKVWide(1, 192, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKVWide(1, 128, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        defer dv.deinit();
        try testing.expectEqual(@as(c_int, 192), mlx.getShape(dv.kArr())[3]);
        try testing.expectEqual(@as(c_int, 128), mlx.getShape(dv.vArr())[3]);
    }
    try testing.expectEqual(@as(usize, 5), cache.entries[0].offset);
    // The views must be evaluable: a mis-shaped slice_update throws here.
    try mlx.check(mlx.mlx_array_eval(cache.entries[0].key_view));
    try mlx.check(mlx.mlx_array_eval(cache.entries[0].value_view));

    // Truncation rebuilds both views from their own buffers.
    try cache.truncate(2, s);
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(cache.entries[0].value_view)[2]);
    try testing.expectEqual(@as(c_int, 128), mlx.getShape(cache.entries[0].value_view)[3]);
    try testing.expectEqual(@as(c_int, 192), mlx.getShape(cache.entries[0].key_view)[3]);
    try mlx.check(mlx.mlx_array_eval(cache.entries[0].value_view));
}

test "KVCache affine quant carries an asymmetric K/V too (--kv-quant on MLA)" {
    // The QUANTIZED write path solved every buffer's packed and scale widths
    // from K's head dim, so at K 192 / V 128 the value buffer was 24 u32 wide
    // while the incoming chunk was 16 — an mlx slice_update mismatch inside a
    // path we cannot catch. Nothing gated the SCHEME (the "MLA never opts in"
    // note covers the fused READ kernels only), so `--kv-quant 8` plus this
    // arch was a request-killing shape error. Each of the six buffers is sized
    // from its own operand; identical on every symmetric arch.
    const s = mlx.gpuStream();
    var cache = try KVCache.initWithConfig(testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);

    const mk = struct {
        fn f(str: mlx.mlx_stream, len: c_int, d: c_int) !mlx.mlx_array {
            const shape = [_]c_int{ 1, 2, len, d };
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_ones(&a, &shape, 4, .bfloat16, str));
            return a;
        }
    }.f;

    // Prefill 4, then two decode steps (the second crosses a growth event).
    {
        const k = try mk(s, 4, 192);
        defer _ = mlx.mlx_array_free(k);
        const v = try mk(s, 4, 128);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        defer dv.deinit();
        const t = dv.quantTriples() orelse return error.TestUnexpectedResult;
        // 8-bit affine, group 64: K packs 192/4 = 48 u32 with 3 groups, V
        // 128/4 = 32 u32 with 2 — the point of the fix.
        try testing.expectEqual(@as(c_int, 48), mlx.getShape(t.k_q)[3]);
        try testing.expectEqual(@as(c_int, 32), mlx.getShape(t.v_q)[3]);
        try testing.expectEqual(@as(c_int, 3), mlx.getShape(t.k_scales)[3]);
        try testing.expectEqual(@as(c_int, 2), mlx.getShape(t.v_scales)[3]);
        // The dequantized views must be evaluable at their own widths, and the
        // values must survive the round trip (ones in, ones out).
        try mlx.check(mlx.mlx_array_eval(dv.vArr()));
        try testing.expectEqual(@as(c_int, 192), mlx.getShape(dv.kArr())[3]);
        try testing.expectEqual(@as(c_int, 128), mlx.getShape(dv.vArr())[3]);
        var vf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vf);
        try mlx.check(mlx.mlx_astype(&vf, dv.vArr(), .float32, s));
        try mlx.check(mlx.mlx_array_eval(vf));
        const vd = mlx.mlx_array_data_float32(vf) orelse return error.InvalidDtype;
        try testing.expect(@abs(vd[0] - 1.0) < 1e-2);
        try testing.expect(@abs(vd[127] - 1.0) < 1e-2);
    }
    for (0..2) |_| {
        const k = try mk(s, 1, 192);
        defer _ = mlx.mlx_array_free(k);
        const v = try mk(s, 1, 128);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        defer dv.deinit();
        try mlx.check(mlx.mlx_array_eval(dv.kArr()));
        try mlx.check(mlx.mlx_array_eval(dv.vArr()));
    }
    try testing.expectEqual(@as(usize, 6), cache.entries[0].offset);

    // Truncation slices the value scale/bias views against THEIR width, not the
    // key scales' (2 groups vs 3).
    try cache.truncate(3, s);
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(cache.entries[0].value_scales_view)[3]);
    try testing.expectEqual(@as(c_int, 3), mlx.getShape(cache.entries[0].key_scales_view)[3]);
    var restored = try cache.denseView(0, s);
    defer restored.deinit();
    try mlx.check(mlx.mlx_array_eval(restored.vArr()));
    try testing.expectEqual(@as(c_int, 3), mlx.getShape(restored.vArr())[2]);
    try testing.expectEqual(@as(c_int, 128), mlx.getShape(restored.vArr())[3]);
}

test "a REFUSED KVCache re-init leaves the live cache intact, not freed" {
    // Every re-init site once read `cache.deinit(); cache = try init(...)`, so
    // a failed init left a FREED cache installed on the Trunk and its
    // owner's deinit freed every handle a second time — EXC_BAD_ACCESS in
    // `mlx_array_free`, several frames from the refusal that caused it. The
    // refusal here is the allocator's (the entries alloc of the second init);
    // under the testing allocator the pre-fix order trips the same double
    // free on this test's own `defer`.
    const s = mlx.gpuStream();
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    var cache = try KVCache.initWithConfig(failing.allocator(), 2, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);

    // Real handles in the cache, so a double free has something to land on.
    {
        const k = testKVWide(3, 192, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKVWide(3, 128, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        dv.deinit();
    }
    try testing.expectEqual(@as(usize, 3), cache.entries[0].offset);

    try expectError(error.OutOfMemory, cache.reinit(2, kv_quant.KVQuantConfig.affine(4)));
    failing.fail_index = std.math.maxInt(usize);

    // Untouched: same scheme, same contents, same entry count...
    try testing.expectEqual(kv_quant.Scheme.affine, cache.config.scheme);
    try testing.expectEqual(@as(u8, 8), cache.config.bits);
    try testing.expectEqual(@as(usize, 2), cache.entries.len);
    try testing.expectEqual(@as(usize, 3), cache.entries[0].offset);
    // ...and still SERVING, which a freed-but-readable cache would not be.
    {
        const k = testKVWide(1, 192, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKVWide(1, 128, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 0);
        defer dv.deinit();
        try mlx.check(mlx.mlx_array_eval(dv.kArr()));
        try mlx.check(mlx.mlx_array_eval(dv.vArr()));
    }
    try testing.expectEqual(@as(usize, 4), cache.entries[0].offset);

    // A re-init that SUCCEEDS still swaps — the fix must not turn the helper
    // into a no-op: new scheme, fresh entries, offsets back to zero.
    try cache.reinit(2, kv_quant.KVQuantConfig.affine(4));
    try testing.expectEqual(@as(u8, 4), cache.config.bits);
    try testing.expectEqual(@as(usize, 0), cache.entries[0].offset);
    try testing.expect(!cache.entries[0].initialized);
    try testing.expectEqual(@as(usize, 0), cache.step);
}

test "KVCache sliding window views return last max_seq entries" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Simulate 3 prefill tokens (max_seq=4 sliding window)
    {
        const k = testKV(3, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(3, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 4);
        dv.deinit();
    }
    // After prefill: offset=3, step=3
    try testing.expectEqual(@as(usize, 3), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 3), cache.step);

    // Decode token 4 — still within window
    {
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 4);
        dv.deinit();
    }
    try testing.expectEqual(@as(usize, 4), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 4), cache.step);

    // Decode token 5 — exceeds window, but buffer grows (no trimming)
    // Views return last 4 entries only
    {
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 4);
        defer dv.deinit();
        // View should be 4 entries (max_seq), not 5
        const view_shape = mlx.getShape(dv.kArr());
        try testing.expectEqual(@as(c_int, 4), view_shape[2]);
    }
    // Buffer has 5 entries, but view shows 4. step=5 (absolute).
    try testing.expectEqual(@as(usize, 5), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 5), cache.step);

    // Decode tokens 6,7,8 — step keeps incrementing, views stay at max_seq
    for (0..3) |_| {
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try cache.update(0, k, v, s, 4);
        defer dv.deinit();
        const view_shape = mlx.getShape(dv.kArr());
        try testing.expectEqual(@as(c_int, 4), view_shape[2]);
    }
    try testing.expectEqual(@as(usize, 8), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 8), cache.step);
}

test "KVCache updateAffine returns quant triples so fused attention can engage" {
    // Engagement-bug guard (docs/kv-quant-perf.md Phase 0/1): the decode
    // forward calls `cache.update(...)`, NOT `denseView`, so the triples must
    // ride the update path's DenseKVView too — otherwise the packed arms
    // silently never engage (output-identical to dense mode, which is
    // why an equivalence test can't see it).
    const s = mlx.gpuStream();
    var cache = try KVCache.initWithConfig(testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);

    const shape = [_]c_int{ 1, 2, 4, 64 };
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    try mlx.check(mlx.mlx_ones(&k, &shape, 4, .bfloat16, s));
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_ones(&v, &shape, 4, .bfloat16, s));

    var dv = try cache.update(0, k, v, s, 0);
    defer dv.deinit();
    const t = dv.quantTriples() orelse return error.TestUnexpectedResult;
    try testing.expect(t.k_q.ctx != null);
    try testing.expect(t.v_q.ctx != null);
    try testing.expectEqual(@as(u8, 8), dv.bits);
    try testing.expectEqual(@as(u32, 64), dv.group_size);
}

test "KVCache updatePacked on the engine builds no dense pair until asked, then update's shapes and bytes" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    var eager = try KVCache.initWithConfig(testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
    defer eager.deinit();
    eager.bound(test_request_end);
    var deferred = try KVCache.initWithConfig(testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
    defer deferred.deinit();
    deferred.bound(test_request_end);
    const k = try qkvIdentityArray(s, 2, 300, 256, 0.5, .bfloat16);
    defer _ = mlx.mlx_array_free(k);
    const v = try qkvIdentityArray(s, 2, 300, 256, 0.25, .bfloat16);
    defer _ = mlx.mlx_array_free(v);
    const at_eager = mlx.engine.stats().dispatches;
    var whole = try eager.update(0, k, v, s, 0);
    defer whole.deinit();
    const eager_dispatches = mlx.engine.stats().dispatches - at_eager;
    const at_packed = mlx.engine.stats().dispatches;
    var view = try deferred.updatePacked(0, k, v, s, 0);
    defer view.deinit();
    try testing.expect(mlx.engine.stats().dispatches - at_packed < eager_dispatches);
    try testing.expect(view.kArr().ctx == null and view.vArr().ctx == null and view.hasQuantTriple());
    try testing.expectEqualSlices(c_int, mlx.getShape(whole.kArr()), &view.kShape());
    try testing.expectEqualSlices(c_int, mlx.getShape(whole.vArr()), &view.vShape());
    try view.dense(s);
    for ([_][2]mlx.mlx_array{ .{ whole.kArr(), view.kArr() }, .{ whole.vArr(), view.vArr() } }) |pair| {
        try mlx.check(mlx.mlx_array_eval(pair[0]));
        try mlx.check(mlx.mlx_array_eval(pair[1]));
        const n = mlx.mlx_array_size(pair[0]) * mlx.mlx_array_itemsize(pair[0]);
        try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(pair[0]).?[0..n], mlx.mlx_array_data_uint8(pair[1]).?[0..n]);
    }
}

test "KVCache step resets on truncate" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Add 5 tokens
    {
        const k = testKV(5, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(5, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
    }
    try testing.expectEqual(@as(usize, 5), cache.step);

    // Truncate to 3 (simulating KV cache reuse)
    try cache.truncate(3, s);
    try testing.expectEqual(@as(usize, 3), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 3), cache.step);
}

test "KVCache step without trimming matches offset" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Add tokens without max_seq (no trimming)
    for (0..10) |_| {
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
    }
    // Without trimming, step and offset should be equal
    try testing.expectEqual(@as(usize, 10), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 10), cache.step);
}

test "kvLenForBatching: the batched cap reads the ATTENTION layers, never layer 0's step" {
    // `KVCache.step` advances on global layer 0 only, so on a linear-layer-0 trunk it reads 0
    // forever; the probe is "is entry 0 initialized?", not an arch list.
    const families = [_]struct { layers: u32, first_attn: u32, len: usize }{
        .{ .layers = 48, .first_attn = 3, .len = 60_000 }, // qwen4_exp GDN
        .{ .layers = 32, .first_attn = 7, .len = 131_072 }, // KDA hybrid
    };
    for (families) |f| {
        var cache = try KVCache.init(testing.allocator, f.layers);
        defer cache.deinit();
        var li = f.first_attn;
        while (li < f.layers) : (li += 4) {
            cache.entries[li].initialized = true;
            cache.entries[li].offset = f.len;
        }
        try testing.expectEqual(@as(usize, 0), cache.step); // the trap
        try testing.expectEqual(f.len, cache.kvLenForBatching());
    }

    // Attention-first trunk: `step` stays the answer.
    var attn = try KVCache.init(testing.allocator, 4);
    defer attn.deinit();
    attn.step = 4096;
    attn.entries[0].initialized = true;
    attn.entries[0].offset = 4096;
    try testing.expectEqual(@as(usize, 4096), attn.kvLenForBatching());

    var cold = try KVCache.init(testing.allocator, 4);
    defer cold.deinit();
    try testing.expectEqual(@as(usize, 0), cold.kvLenForBatching());
}

test "KVCache step with multi-layer only increments once per update" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Update all 3 layers with 2 tokens each
    for (0..3) |layer| {
        const k = testKV(2, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(2, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(@intCast(layer), k, v, s, 0);
    }
    // step should be 2 (one sequence worth), not 6 (3 layers × 2)
    try testing.expectEqual(@as(usize, 2), cache.step);
}

// ── Cache snapshot/restore (for spec-decode rollback) ──────────────────────

test "KVCache snapshot/restore round-trip preserves entries and step" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    cache.bound(test_request_end);

    // Build state: 4 tokens across 2 layers.
    for (0..2) |layer| {
        const k = testKV(4, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(4, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(@intCast(layer), k, v, s, 0);
    }
    try testing.expectEqual(@as(usize, 4), cache.step);
    try testing.expectEqual(@as(usize, 4), cache.entries[0].offset);

    // Snapshot at this point.
    var snap = try cache.snapshot();
    defer snap.deinit();

    // Mutate cache: add 2 more tokens to layer 0 only (to verify per-layer
    // offset is captured, not just global step).
    {
        const k = testKV(2, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(2, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
    }
    try testing.expectEqual(@as(usize, 6), cache.step);
    try testing.expectEqual(@as(usize, 6), cache.entries[0].offset);

    // Restore — step and per-layer offsets revert to snapshot.
    try cache.restore(&snap);
    try testing.expectEqual(@as(usize, 4), cache.step);
    try testing.expectEqual(@as(usize, 4), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 4), cache.entries[1].offset);
}

test "KVCache snapshot then more updates does not corrupt the snapshot" {
    // Critical invariant for spec-decode rollback: if we snapshot, then verify, then
    // (rejected) restore, snapshot must NOT have been mutated by the intervening
    // updates. The buffer is shared via refcount but must not be aliased through
    // the cache entry pointer.
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);

    {
        const k = testKV(2, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(2, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
    }

    var snap = try cache.snapshot();
    defer snap.deinit();
    try testing.expectEqual(@as(usize, 2), snap.entries[0].offset);

    // Run several updates to grow the cache buffer (forces buffer reallocation
    // inside update(), which would invalidate a naive snapshot).
    for (0..6) |_| {
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
    }
    try testing.expectEqual(@as(usize, 8), cache.entries[0].offset);

    // Snapshot still reports its captured state.
    try testing.expectEqual(@as(usize, 2), snap.entries[0].offset);
    try testing.expectEqual(@as(usize, 2), snap.step);

    try cache.restore(&snap);
    try testing.expectEqual(@as(usize, 2), cache.entries[0].offset);
    try testing.expectEqual(@as(usize, 2), cache.step);
}

test "KVCache: an append after a short restore sizes its copy from the prefix, not the donor (#492)" {
    // A 4k "hi" session restored from an 80k agent session's entry kept an 80k-capacity copy,
    // and its commit evicted the agent session to fit the budget.
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        var donor: KVCache = undefined;
        var snap: KVCacheSnapshot = undefined;
        var cache: KVCache = undefined;
        const k = try sharedRestoreFixture(s, cfg, 0, 8192, &donor, &snap, &cache);
        defer _ = mlx.mlx_array_free(k);
        defer donor.deinit();
        defer snap.deinit();
        defer cache.deinit();
        try cache.truncate(100, s);
        const one = try sliceAttentionSeq(s, k, 100, 101);
        defer _ = mlx.mlx_array_free(one);
        var cv = try cache.update(0, one, one, s, 0);
        cv.deinit();
        try testing.expectEqual(@as(usize, 101), cache.entries[0].offset);
        try testing.expect(KVCache.bufferCapacity(cache.entries[0].keys.array) <= 512);
        try testing.expect(KVCache.bufferCapacity(snap.entries[0].keys.array) >= 8192);
    }
}

test "KVCache: a shared restore's first append allocates what the request reserves, not the donor's capacity" {
    // The admission bills a shared restore's copy at THIS request's reservation; the donor's buffer
    // is longer when it reserved for its own reply or decoded past its reservation.
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        var donor: KVCache = undefined;
        var snap: KVCacheSnapshot = undefined;
        var warm: KVCache = undefined;
        const k = try sharedRestoreFixture(s, cfg, 16384, 1024, &donor, &snap, &warm);
        defer _ = mlx.mlx_array_free(k);
        defer donor.deinit();
        defer snap.deinit();
        defer warm.deinit();
        try testing.expectEqual(@as(usize, 16384), KVCache.bufferCapacity(donor.entries[0].keys.array));
        warm.reserve(2048);
        warm.bound(2048);
        const tail = try sliceAttentionSeq(s, k, 0, 8);
        defer _ = mlx.mlx_array_free(tail);
        var wv = try warm.update(0, tail, tail, s, 0);
        defer wv.deinit();
        const want = KVCache.heldRows(0, 1024 + 8, warm.hold().?, &.{});
        try testing.expect(want < 16384);
        try testing.expectEqual(want, KVCache.bufferCapacity(warm.entries[0].keys.array));
        try testing.expectEqual(want, KVCache.bufferCapacity(warm.entries[0].values.array));
        try testing.expectEqual(@as(usize, 1024 + 8), warm.entries[0].offset);
        if (cfg.scheme == .off) {
            const head = try sliceAttentionSeq(s, wv.kArr(), 0, 1024);
            defer _ = mlx.mlx_array_free(head);
            try testing.expectEqual(@as(f32, 0), try maxAbsDiffF32(head, k, s));
        }
        // The donor's rows and buffer are untouched.
        try testing.expectEqual(@as(usize, 1024), donor.entries[0].offset);
        try testing.expectEqual(@as(usize, 16384), KVCache.bufferCapacity(donor.entries[0].keys.array));
    }
}

test "KVCache: a donated restore appends in place, at the entry's own capacity" {
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        var donor: KVCache = undefined;
        var snap: KVCacheSnapshot = undefined;
        var warm: KVCache = undefined;
        const k = try sharedRestoreFixture(s, cfg, 16384, 1024, &donor, &snap, &warm);
        defer _ = mlx.mlx_array_free(k);
        defer donor.deinit();
        defer snap.deinit();
        defer warm.deinit();
        donor.deinit();
        donor = try KVCache.initWithConfig(testing.allocator, 1, cfg);
        donor.bound(test_request_end);
        snap.releaseHandles();
        warm.adoptRestored();
        warm.reserve(2048);
        warm.bound(2048);
        const tail = try sliceAttentionSeq(s, k, 0, 8);
        defer _ = mlx.mlx_array_free(tail);
        var wv = try warm.update(0, tail, tail, s, 0);
        defer wv.deinit();
        try testing.expectEqual(@as(usize, 16384), KVCache.bufferCapacity(warm.entries[0].keys.array));
        try testing.expectEqual(@as(usize, 1024 + 8), warm.entries[0].offset);
    }
}

test "KVCache.growToReservation: the attention reads the same rows, and the decode never grows" {
    // A warm restore holding the prompt (C = 1024) but not the reservation (R = 2048): grown
    // before the prefill, or left to the decode step past C, every view must be bit-identical.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        for ([_]bool{ true, false }) |donate| {
            var donor: KVCache = undefined;
            var snap: KVCacheSnapshot = undefined;
            var eager: KVCache = undefined;
            const k = try sharedRestoreFixture(s, cfg, 1024, 1000, &donor, &snap, &eager);
            defer _ = mlx.mlx_array_free(k);
            defer donor.deinit();
            defer snap.deinit();
            defer eager.deinit();
            var lazy = try KVCache.initWithConfig(testing.allocator, 1, cfg);
            defer lazy.deinit();
            lazy.bound(test_request_end);
            try lazy.restore(&snap);
            if (donate) {
                // Each cache owns its buffers, as a donated checkout does.
                donor.deinit();
                donor = try KVCache.initWithConfig(testing.allocator, 1, cfg);
                donor.bound(test_request_end);
                snap.releaseHandles();
                eager.adoptRestored();
                try cowAffineOrDense(&lazy, s);
            }
            eager.reserve(2048);
            lazy.reserve(2048);
            try eager.growToReservation(s);
            try testing.expectEqual(@as(usize, 2048), KVCache.bufferCapacity(eager.entries[0].keys.array));
            try testing.expectEqual(@as(usize, 1000), eager.entries[0].offset);

            const rows = try qkvIdentityArray(s, 2, 64, 64, 0.9, .bfloat16);
            defer _ = mlx.mlx_array_free(rows);
            var lazy_grows: usize = 0;
            // A 16-row prefill, then single-row decode steps past C = 1024.
            var at: c_int = 0;
            while (at < 64) {
                const w: c_int = if (at == 0) 16 else 1;
                const step = try sliceAttentionSeq(s, rows, at, at + w);
                defer _ = mlx.mlx_array_free(step);
                const g0 = KVCache.kvCapBufGrows().*;
                var ev = try eager.update(0, step, step, s, 0);
                defer ev.deinit();
                try testing.expectEqual(g0, KVCache.kvCapBufGrows().*);
                var lv = try lazy.update(0, step, step, s, 0);
                defer lv.deinit();
                lazy_grows += KVCache.kvCapBufGrows().* - g0;
                try qkvExpectBitsEqual(s, ev.kArr(), lv.kArr());
                try qkvExpectBitsEqual(s, ev.vArr(), lv.vArr());
                at += w;
            }
            try testing.expect(lazy_grows > 0);
        }
    }
}

test "KVCache snapshot/restore in a tight loop does not leak" {
    // testing.allocator is a TrackingAllocator — any unfreed allocation here
    // surfaces as a test failure at the leak-detection step.
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    cache.bound(test_request_end);

    {
        const k = testKV(3, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(3, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
        const k2 = testKV(3, s);
        defer _ = mlx.mlx_array_free(k2);
        const v2 = testKV(3, s);
        defer _ = mlx.mlx_array_free(v2);
        _ = try cache.update(1, k2, v2, s, 0);
    }

    var i: usize = 0;
    while (i < 50) : (i += 1) {
        var snap = try cache.snapshot();
        defer snap.deinit();
        const k = testKV(1, s);
        defer _ = mlx.mlx_array_free(k);
        const v = testKV(1, s);
        defer _ = mlx.mlx_array_free(v);
        _ = try cache.update(0, k, v, s, 0);
        try cache.restore(&snap);
    }
}

test "batched KV append: affine-8 N=2/4/8 matches N solo updates at production geometry" {
    try batchedAppendMatchesSolo(8);
}

test "batched KV append: affine-6 N=2/4/8 matches N solo updates at production geometry" {
    try batchedAppendMatchesSolo(6);
}

test "batched KV append: caches of different widths append per slot, byte-equal to solo updates" {
    try mlx.requireGpu();
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const mixes = [_][3]u8{ .{ 6, 8, 0 }, .{ 8, 6, 0 }, .{ 8, 8, 6 }, .{ 6, 6, 4 } };
    for (mixes) |mix| {
        const n: usize = if (mix[2] == 0) 2 else 3;
        var solo: [3]KVCache = undefined;
        var batched: [3]KVCache = undefined;
        var solo_ptrs: [3]*KVCache = undefined;
        var batched_ptrs: [3]*KVCache = undefined;
        for (0..n) |i| {
            const cfg = kv_quant.KVQuantConfig.affine(mix[i]);
            solo[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            solo[i].bound(test_request_end);
            batched[i] = try KVCache.initWithConfig(alloc, 1, cfg);
            batched[i].bound(test_request_end);
            try kvAppendPrefill(&solo[i], 3 + i, @intCast(0xB000 + i), s);
            try kvAppendPrefill(&batched[i], 3 + i, @intCast(0xB000 + i), s);
            solo_ptrs[i] = &solo[i];
            batched_ptrs[i] = &batched[i];
        }
        defer for (0..n) |i| {
            solo[i].deinit();
            batched[i].deinit();
        };
        const stacked_k = try kvAppendPacked(@intCast(n), 1, 0xC0FFE, s);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try kvAppendPacked(@intCast(n), 1, 0x0D15EA, s);
        defer _ = mlx.mlx_array_free(stacked_v);
        try KVCache.appendFromStacked(stacked_k, stacked_v, solo_ptrs[0..n], 0, s, 0, false);
        try KVCache.appendFromStacked(stacked_k, stacked_v, batched_ptrs[0..n], 0, s, 0, true);
        for (0..n) |i| try kvAppendOperandsEqual(&solo[i].entries[0], &batched[i].entries[0], s);
    }
}

test "batched KV append: two restored siblings append and truncate independently; the snapshot stays byte-identical" {
    try mlx.requireGpu();
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const cfg = kv_quant.KVQuantConfig.affine(8);
    var src = try KVCache.initWithConfig(alloc, 1, cfg);
    defer src.deinit();
    src.bound(test_request_end);
    try kvAppendPrefill(&src, 6, 0x51A0, s);
    var snap = try src.snapshot();
    defer snap.deinit();
    const snap_k = try materializedOwnedCopy(s, snap.entries[0].keys.array);
    defer _ = mlx.mlx_array_free(snap_k);
    const snap_v = try materializedOwnedCopy(s, snap.entries[0].values.array);
    defer _ = mlx.mlx_array_free(snap_v);
    const snap_ks = try materializedOwnedCopy(s, snap.entries[0].keys_scales.array);
    defer _ = mlx.mlx_array_free(snap_ks);
    const snap_kb = try materializedOwnedCopy(s, snap.entries[0].keys_biases.array);
    defer _ = mlx.mlx_array_free(snap_kb);
    const snap_vs = try materializedOwnedCopy(s, snap.entries[0].values_scales.array);
    defer _ = mlx.mlx_array_free(snap_vs);
    const snap_vb = try materializedOwnedCopy(s, snap.entries[0].values_biases.array);
    defer _ = mlx.mlx_array_free(snap_vb);
    try mlx.check(mlx.mlx_array_eval(snap_k));
    var a = try KVCache.initWithConfig(alloc, 1, cfg);
    defer a.deinit();
    a.bound(test_request_end);
    var b = try KVCache.initWithConfig(alloc, 1, cfg);
    defer b.deinit();
    b.bound(test_request_end);
    try a.restore(&snap);
    try b.restore(&snap);
    const stacked_k = try kvAppendPacked(2, 1, 0xABBA, s);
    defer _ = mlx.mlx_array_free(stacked_k);
    const stacked_v = try kvAppendPacked(2, 1, 0xBEEF, s);
    defer _ = mlx.mlx_array_free(stacked_v);
    var sibs = [_]*KVCache{ &a, &b };
    try KVCache.appendBatched(stacked_k, stacked_v, &sibs, 0, s, 0, cfg);
    try testing.expectEqual(@as(usize, 7), a.entries[0].offset);
    try testing.expectEqual(@as(usize, 7), b.entries[0].offset);
    try a.truncate(6, s);
    try testing.expectEqual(@as(usize, 6), a.entries[0].offset);
    try testing.expectEqual(@as(usize, 7), b.entries[0].offset);
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].keys.array, snap_k, s));
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].values.array, snap_v, s));
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].keys_scales.array, snap_ks, s));
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].keys_biases.array, snap_kb, s));
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].values_scales.array, snap_vs, s));
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].values_biases.array, snap_vb, s));
    const k1 = try KVCache.sliceStackedRow(s, stacked_k, 0);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try KVCache.sliceStackedRow(s, stacked_v, 0);
    defer _ = mlx.mlx_array_free(v1);
    var dv = try a.update(0, k1, v1, s, 0);
    dv.deinit();
    try testing.expect(try qsaArraysAllEqual(snap.entries[0].keys.array, snap_k, s));
}

test "batched KV append: per-layer op count is quantize-once plus per-slot writes, not N x (2 slices + update)" {
    try batchedAppendOpCount(8);
    try batchedAppendOpCount(6);
}

test "batched KV append: dense and affine-4 stay on the per-slot path" {
    try mlx.requireGpu();
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const schemes = [_]kv_quant.KVQuantConfig{
        kv_quant.KVQuantConfig.dense,
        kv_quant.KVQuantConfig.affine(4),
    };
    for (schemes) |cfg| {
        var solo: [2]KVCache = .{ try KVCache.initWithConfig(alloc, 1, cfg), try KVCache.initWithConfig(alloc, 1, cfg) };
        var batched: [2]KVCache = .{ try KVCache.initWithConfig(alloc, 1, cfg), try KVCache.initWithConfig(alloc, 1, cfg) };
        defer for (&solo) |*c| c.deinit();
        defer for (&batched) |*c| c.deinit();
        for (&solo) |*c| c.bound(test_request_end);
        for (&batched) |*c| c.bound(test_request_end);
        try kvAppendPrefill(&solo[0], 3, 0x10, s);
        try kvAppendPrefill(&solo[1], 5, 0x11, s);
        try kvAppendPrefill(&batched[0], 3, 0x10, s);
        try kvAppendPrefill(&batched[1], 5, 0x11, s);
        var solo_ptrs = [_]*KVCache{ &solo[0], &solo[1] };
        var batched_ptrs = [_]*KVCache{ &batched[0], &batched[1] };
        const stacked_k = try kvAppendPacked(2, 1, 0x30, s);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try kvAppendPacked(2, 1, 0x31, s);
        defer _ = mlx.mlx_array_free(stacked_v);
        const c0 = mlx.op_count.load(.monotonic);
        try KVCache.appendFromStacked(stacked_k, stacked_v, &solo_ptrs, 0, s, 0, false);
        const solo_ops = mlx.op_count.load(.monotonic) - c0;
        const c1 = mlx.op_count.load(.monotonic);
        try KVCache.appendFromStacked(stacked_k, stacked_v, &batched_ptrs, 0, s, 0, true);
        const batched_ops = mlx.op_count.load(.monotonic) - c1;
        if (cfg.scheme == .off) {
            try testing.expectEqual(solo_ops, batched_ops);
        } else {
            // On Cooler, fused `appendAffineApplies` covers affine-4 too (`updatePacked`: 9 ops/slot vs solo 11 ops/slot).
            try testing.expectEqual(@as(u64, 22), solo_ops);
            try testing.expectEqual(@as(u64, 18), batched_ops);
        }
        for (0..2) |i| {
            try testing.expectEqual(solo[i].entries[0].offset, batched[i].entries[0].offset);
            try testing.expect(try qsaArraysAllEqual(solo[i].entries[0].keys.array, batched[i].entries[0].keys.array, s));
            try testing.expect(try qsaArraysAllEqual(solo[i].entries[0].values.array, batched[i].entries[0].values.array, s));
            if (cfg.scheme == .affine) {
                try kvAppendOperandsEqual(&solo[i].entries[0], &batched[i].entries[0], s);
            }
        }
    }
}

test "batched KV append on Cooler: appendFromStacked uses fused sushi_kv_quant_append bit-identically" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const alloc = testing.allocator;

    for ([_]u8{ 8, 6, 4 }) |bits| {
        const cfg = kv_quant.KVQuantConfig.affine(bits);
        var solo: [3]KVCache = .{
            try KVCache.initWithConfig(alloc, 1, cfg),
            try KVCache.initWithConfig(alloc, 1, cfg),
            try KVCache.initWithConfig(alloc, 1, cfg),
        };
        var batched: [3]KVCache = .{
            try KVCache.initWithConfig(alloc, 1, cfg),
            try KVCache.initWithConfig(alloc, 1, cfg),
            try KVCache.initWithConfig(alloc, 1, cfg),
        };
        defer for (&solo) |*c| c.deinit();
        defer for (&batched) |*c| c.deinit();
        for (&solo) |*c| c.bound(test_request_end);
        for (&batched) |*c| c.bound(test_request_end);
        const lens = [_]usize{ 3, 7, 5 };
        for (0..3) |i| {
            try kvAppendPrefill(&solo[i], lens[i], @intCast(0xC000 + i), s);
            try kvAppendPrefill(&batched[i], lens[i], @intCast(0xC000 + i), s);
        }
        var solo_ptrs = [_]*KVCache{ &solo[0], &solo[1], &solo[2] };
        var batched_ptrs = [_]*KVCache{ &batched[0], &batched[1], &batched[2] };
        const stacked_k = try kvAppendPacked(3, 1, 0x7701, s);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try kvAppendPacked(3, 1, 0x7702, s);
        defer _ = mlx.mlx_array_free(stacked_v);

        try KVCache.appendFromStacked(stacked_k, stacked_v, &solo_ptrs, 0, s, 0, false);
        try KVCache.appendFromStacked(stacked_k, stacked_v, &batched_ptrs, 0, s, 0, true);

        for (0..3) |i| {
            try testing.expectEqual(solo[i].entries[0].offset, batched[i].entries[0].offset);
            try kvAppendOperandsEqual(&solo[i].entries[0], &batched[i].entries[0], s);
        }
    }
}

test "a ringed sliding layer serves the same view as a full-length cache" {
    try mlx.requireGpu();
    try swaRingWalk(KVQuantConfig.dense);
}

test "a ringed sliding layer serves the same view under kv-quant" {
    try mlx.requireGpu();
    try swaRingWalk(.{ .scheme = .affine, .bits = 8, .group_size = 32 });
    try swaRingWalk(.{ .scheme = .affine, .bits = 4, .group_size = 32 });
}

test "a ringed layer keeps only its ring once the chunk that compacted it is evaluated" {
    // The ring bill (`ModelConfig.swaRingBytes`) holds `ringCap` rows per sliding layer across
    // chunks; the pre-compaction buffer is billed only for the width of the forward.
    try mlx.requireGpu();
    const layers: u32 = 6;
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        const residue = try swaRingChunkResidue(cfg, layers, 2048);
        const row_bytes: usize = if (cfg.scheme == .off) 8 * (192 + 128) * 2 else 8 * (192 + 128) + 8 * (192 + 128) / 64 * 2 * 2;
        const ring = layers * KVCache.ringCap(128) * row_bytes;
        std.testing.expect(residue <= ring + ring / 20) catch |err| {
            std.debug.print("ring residue {d} B over the {d} B ring bill ({s})\n", .{ residue, ring, @tagName(cfg.scheme) });
            return err;
        };
    }
}

test "a ring rewinds inside its retained window and declines below it" {
    try mlx.requireGpu();
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    var c = try KVCache.init(alloc, 1);
    defer c.deinit();
    c.setSwaRing(window);

    var pos: c_int = 0;
    while (pos < 2000) : (pos += 250) {
        const k = try swaRingChunk(s, pos, 250, 1, 4);
        defer _ = mlx.mlx_array_free(k);
        var view = try c.update(0, k, k, s, slidingTailSpan(window, 250, SLIDING_TRIM_UNBOUNDED));
        view.deinit();
    }
    const abs = c.absSeqLen(0);
    // A clamp inside the retained rows serves; the full-reuse rewind of one
    // token is the common case and must never decline.
    try c.truncate(abs - 1, s);
    try std.testing.expectEqual(abs - 1, c.absSeqLen(0));
    // A rewind past the retained window has no rows to serve it and says so.
    try expectError(error.SlidingRingRewindPastWindow, c.truncate(window, s));
    // A byte-budget trim asks the same question of a snapshot and declines the
    // same way, so an oversized candidate retries shorter instead of restoring
    // a window it cannot reproduce.
    var snap = try c.snapshot();
    defer snap.deinit();
    var kept = try snap.trimmedCopy(c.absSeqLen(0), null, s);
    kept.deinit();
    try expectError(error.SlidingRingRewindPastWindow, snap.trimmedCopy(window, null, s));
    // Zero is a reset, not a rewind.
    try c.truncate(0, s);
    try std.testing.expectEqual(@as(usize, 0), c.absSeqLen(0));
}

test "KVCache resident bytes are the buffers it owns, never a restored donor's" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);
    try testing.expectEqual(@as(u64, 0), cache.residentBytes());
    const k = testKVWide(3, 64, s);
    defer _ = mlx.mlx_array_free(k);
    var dv = try cache.update(0, k, k, s, 0);
    dv.deinit();
    const e = cache.entries[0];
    const want = 2 * @as(u64, mlx.mlx_array_size(e.keys.array)) * @as(u64, mlx.mlx_array_itemsize(e.keys.array));
    try testing.expect(want > 0);
    try testing.expectEqual(want, cache.residentBytes());
    cache.entries[0].shared_view = true;
    try testing.expectEqual(@as(u64, 0), cache.residentBytes());
    cache.entries[0].shared_view = false;
}

test "a ringed layer's resident bytes are its ring, not the history it has seen" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const window: u32 = 8;
    var c = try KVCache.init(testing.allocator, 1);
    defer c.deinit();
    c.setSwaRing(window);
    var pos: c_int = 0;
    while (pos < 2000) : (pos += 250) {
        const k = try swaRingChunk(s, pos, 250, 1, 4);
        defer _ = mlx.mlx_array_free(k);
        var view = try c.update(0, k, k, s, slidingTailSpan(window, 250, SLIDING_TRIM_UNBOUNDED));
        view.deinit();
    }
    const e = c.entries[0];
    const row: u64 = 4 * @as(u64, mlx.mlx_array_itemsize(e.keys.array));
    try testing.expectEqual(2 * @as(u64, @intCast(KVCache.bufferCapacity(e.keys.array))) * row, c.residentBytes());
    try testing.expect(c.residentBytes() < 2 * 2000 * row);
}

test "a trim below the ring takes the ringed rows from a checkpoint at the trim point" {
    try mlx.requireGpu();
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const prompt: usize = 700;

    var live = try KVCache.init(alloc, 2);
    defer live.deinit();
    live.bound(test_request_end);
    live.setSwaRing(window);
    var plain = try KVCache.init(alloc, 2);
    defer plain.deinit();
    plain.bound(test_request_end);
    try ringCheckpointFeed(&live, &plain, window, 0, prompt, 250);
    var cp = (try live.ringCheckpoint(prompt, s)) orelse return error.TestExpectedRingCheckpoint;
    defer cp.deinit();
    try ringCheckpointFeed(&live, &plain, window, prompt, prompt + 600, 50);
    var end = try live.snapshotRetained(s);
    defer end.deinit();

    try expectError(error.SlidingRingRewindPastWindow, end.trimmedCopy(prompt, null, s));
    // A checkpoint short of the trim point has no rows for it either.
    try expectError(error.SlidingRingRewindPastWindow, end.trimmedCopy(prompt + 1, &cp, s));
    var kept = try end.trimmedCopy(prompt, &cp, s);
    defer kept.deinit();
    try std.testing.expectEqual(prompt, kept.step);

    var restored = try KVCache.init(alloc, 2);
    defer restored.deinit();
    restored.bound(test_request_end);
    restored.setSwaRing(window);
    try restored.restore(&kept);
    try restored.truncate(prompt - 1, s);
    try plain.truncate(prompt - 1, s);
    // Every view after the trim is the full-length cache's, across a compaction.
    try ringCheckpointFeed(&restored, &plain, window, prompt - 1, prompt + 700, 100);
}

test "a ring checkpoint serves the clamp the ring's end state declines" {
    try mlx.requireGpu();
    try ringCheckpointRestore(KVQuantConfig.dense);
    try ringCheckpointRestore(.{ .scheme = .affine, .bits = 8, .group_size = 32 });
}

test "a ring restored from a checkpoint below its position still checkpoints a short tail's end" {
    try mlx.requireGpu();
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    const window: u32 = 8;
    const prompt: usize = 700;
    const backoff: usize = ModelConfig.SWA_RING_CHECKPOINT_BACKOFF;

    var live = try KVCache.init(alloc, 2);
    defer live.deinit();
    live.bound(test_request_end);
    live.setSwaRing(window);
    var plain = try KVCache.init(alloc, 2);
    defer plain.deinit();
    plain.bound(test_request_end);
    try ringCheckpointFeed(&live, &plain, window, 0, prompt, 250);
    var cp = (try live.ringCheckpoint(prompt, s)) orelse return error.TestExpectedRingCheckpoint;
    defer cp.deinit();
    var entry = try live.snapshotRetained(s);
    defer entry.deinit();

    // The next turn restores 20 rows below the checkpoint and forwards a 10-token tail: the
    // ring then holds fewer than window + backoff rows below the new prompt end.
    var restored = try KVCache.init(alloc, 2);
    defer restored.deinit();
    restored.bound(test_request_end);
    restored.setSwaRing(window);
    try restored.restore(&entry);
    try restored.restoreRing(&cp);
    try restored.truncate(prompt - 20, s);
    try plain.truncate(prompt - 20, s);
    try ringCheckpointFeed(&restored, &plain, window, prompt - 20, prompt - 10, 10);

    var tail_cp = (try restored.ringCheckpoint(prompt - 10, s)) orelse return error.TestExpectedRingCheckpoint;
    defer tail_cp.deinit();
    const low = prompt - window - backoff;
    try std.testing.expect(tail_cp.ringServes(prompt - 10) and tail_cp.ringServes(low + window));
    try std.testing.expect(!tail_cp.ringServes(low + window - 1));

    // Fewer rows than the window below the position is still no checkpoint.
    var short = try KVCache.init(alloc, 2);
    defer short.deinit();
    short.bound(test_request_end);
    short.setSwaRing(window);
    try short.restore(&entry);
    try short.restoreRing(&cp);
    try expectError(error.SlidingRingRewindPastWindow, short.ringCheckpoint(low + window - 1, s));
}

test "a ring mark holds the checkpoint at its position, taken as the writes pass it, and changes no view" {
    try mlx.requireGpu();
    try ringMarksCapture(KVQuantConfig.dense);
    try ringMarksCapture(.{ .scheme = .affine, .bits = 8, .group_size = 32 });
}

test "KVCache growth strands bounded bytes" {
    // Walk a decode from empty to 100_000 tokens one token at a time and count
    // what the grow-and-copy policy leaves behind. Every growth event allocates
    // a fresh capacity-sized buffer, copies the old contents in, and frees the
    // old one — and MLX only reuses a cached buffer when
    // `cached_size < requested + 2*page_size` (`buffer_cache.h`), so under the
    // old fixed +256 policy the superseded buffer is always 512 KB-plus past a
    // 32 KB tolerance and can never be reused for the NEXT KV buffer either.
    // On the reporter's 64-KiB/token model that is a whole KV cache orphaned
    // per 256 generated tokens.
    const walk = struct {
        const Result = struct { events: usize, superseded: usize, final: usize };
        fn run() Result {
            var cap: usize = 0;
            var events: usize = 0;
            var superseded: usize = 0;
            var n: usize = 1;
            while (n <= 100_000) : (n += 1) {
                const next = KVCache.nextCapacityPolicy(cap, n);
                if (next != cap) {
                    events += 1;
                    superseded += cap;
                    cap = next;
                }
            }
            return .{ .events = events, .superseded = superseded, .final = cap };
        }
    };

    const prop = walk.run();
    try testing.expect(prop.final >= 100_000);
    try testing.expect(prop.events <= 40);
    try testing.expect(prop.superseded <= 8 * prop.final);
}

test "KV growth does not ratchet the MLX buffer pool" {
    // The reporter's mechanism (issue #110) at a size that runs in seconds and
    // needs no checkpoint: single-token `update` calls against a real KVCache,
    // sampling MLX's allocator pool. Nothing here calls `mlx_clear_cache` —
    // that is the point. What the pool holds is exactly what the growth policy
    // orphaned.
    //
    // 4 layers x 2 kv heads x 64 head_dim, bf16 = 2 KiB per token across all K
    // and V buffers. Under the old +256 policy the walk to 20_000 allocates
    // ~810_000 token-slots and frees all but the last ≈ 41 MB. Measured peak
    // pool: 1544 MB linear vs 274 MB proportional, so the bar sits between them
    // with ~2x margin either side rather than on top of the passing number.
    const s = mlx.gpuStream();
    const LAYERS: u32 = 4;
    const N: usize = 20_000;
    const shape = [_]c_int{ 1, 2, 1, 64 };

    var cache = try KVCache.init(testing.allocator, LAYERS);
    defer cache.deinit();
    cache.bound(test_request_end);

    _ = mlx.mlx_clear_cache();

    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_zeros(&k, &shape, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v, &shape, 4, .bfloat16, s));
    var peak_cache: usize = 0;
    var t: usize = 0;
    while (t < N) : (t += 1) {
        var layer: u32 = 0;
        while (layer < LAYERS) : (layer += 1) {
            var view = try cache.update(layer, k, v, s, 0);
            view.deinit();
        }
        if (t % 32 == 0) {
            try cache.evalState();
            var c: usize = 0;
            _ = mlx.mlx_get_cache_memory(&c);
            if (c > peak_cache) peak_cache = c;
        }
    }
    try cache.evalState();
    var final_cache: usize = 0;
    _ = mlx.mlx_get_cache_memory(&final_cache);
    if (final_cache > peak_cache) peak_cache = final_cache;

    if (peak_cache > 512 << 20) {
        std.debug.print(
            "[kv-pool] peak MLX buffer pool {d} MB after {d} single-token updates\n",
            .{ peak_cache >> 20, N },
        );
        return error.BufferPoolRatcheted;
    }
}

test "growQuantBuf else-arm: a faulted zeros leaves the old buffer owned (no double free)" {
    // A failed mlx_zeros leaves the caller's old buffer owned. The free below
    // is then legal; freeing it first would free it twice.
    if (!mlxDeviceUsable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const B: c_int = 1;
    const heads: c_int = 1;
    const last_dim: c_int = 4;
    const old_cap: c_int = 2;
    const new_cap: c_int = 8;
    const old_shape = [_]c_int{ B, heads, old_cap, last_dim };

    var warm_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&warm_arr, &old_shape, 4, .float32, s));
    try mlx.check(mlx.mlx_array_eval(warm_arr));
    var warm = mlx_pages.InPlace.adopt(warm_arr, .paged);
    const c0 = mlx.op_count.load(.monotonic);
    try KVCache.growQuantBuf(s, &warm, false, false, 0, new_cap, B, heads, last_dim, .float32);
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    try mlx.check(mlx.mlx_array_eval(warm.array));
    try testing.expectEqual(@as(c_int, new_cap), mlx.getShape(warm.array)[2]);
    warm.deinit();
    try testing.expect(n_ops >= 1);

    var fired: usize = 0;
    var k: u64 = 1;
    while (k <= n_ops) : (k += 1) {
        var made = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&made, &old_shape, 4, .float32, s));
        try mlx.check(mlx.mlx_array_eval(made));
        var buf = mlx_pages.InPlace.adopt(made, .paged);
        mlx.fault.arm(k);
        const r = KVCache.growQuantBuf(s, &buf, false, false, 0, new_cap, B, heads, last_dim, .float32);
        const did = mlx.fault.didFire();
        mlx.fault.disarm();
        if (r) |_| {
            // Not reached for k in 1..=n_ops; free the replacement in case.
            buf.deinit();
        } else |err| {
            try testing.expectEqual(error.TensorError, err);
            try testing.expect(did);
            fired += 1;
            // This free must be legal; it is the assertion.
            buf.deinit();
        }
    }
    try testing.expectEqual(n_ops, fired);
}

test "KVCache dense update: a faulted op leaves no freed view handle in the entry" {
    // The bar: after any failing op, `deinit` frees each handle the entry holds exactly once.
    if (!mlxDeviceUsable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const first = testKV(4, s);
    defer _ = mlx.mlx_array_free(first);

    // 4 more tokens fit the first update's buffer; 300 more take the grow path.
    var ops = [_]u64{ 0, 0 };
    for ([_]usize{ 4, 300 }, &ops) |len, *n_ops| {
        const kv = testKV(len, s);
        defer _ = mlx.mlx_array_free(kv);
        {
            var cache = try KVCache.init(testing.allocator, 1);
            defer cache.deinit();
            cache.bound(test_request_end);
            var dv = try cache.update(0, first, first, s, 0);
            dv.deinit();
            const c0 = mlx.op_count.load(.monotonic);
            var dv2 = try cache.update(0, kv, kv, s, 0);
            dv2.deinit();
            n_ops.* = mlx.op_count.load(.monotonic) - c0;
        }

        var k: u64 = 1;
        while (k <= n_ops.*) : (k += 1) {
            var cache = try KVCache.init(testing.allocator, 1);
            defer cache.deinit();
            cache.bound(test_request_end);
            var dv = try cache.update(0, first, first, s, 0);
            dv.deinit();
            mlx.fault.arm(k);
            const r = cache.update(0, kv, kv, s, 0);
            const did = mlx.fault.didFire();
            mlx.fault.disarm();
            try expectError(error.TensorError, r);
            try testing.expect(did);
            // The views are built last, K then V: a fault before a view's own build leaves it empty.
            if (k + 1 < n_ops.*) try testing.expect(cache.entries[0].key_view.ctx == null);
            if (k < n_ops.*) try testing.expect(cache.entries[0].value_view.ctx == null);
        }
    }
    try testing.expect(ops[0] >= 4 and ops[1] > ops[0]);
}

test "a reservation holds the request's whole generation: neither its prefill nor its decode grows the cache" {
    const t = std.testing;
    const chunk: usize = 4096;
    const seq: usize = 40_000;
    const max_tokens: usize = 32_768;
    const reserved: usize = @intCast(KVCache.reservedTokens(seq, max_tokens, chunk, 1_048_576));
    try t.expectEqual(seq + max_tokens + chunk, reserved);
    // Bounded by the context's room past the prompt.
    try t.expectEqual(seq + 1000 + chunk, KVCache.reservedTokens(seq, max_tokens, chunk, seq + 1000));

    const s_gpu = mlx.gpuStream();
    var cache = try KVCache.init(t.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);
    cache.reserve(reserved);
    var written: usize = 0;
    var allocs: usize = 0;
    var last_cap: usize = 0;
    const total: usize = seq + max_tokens;
    while (written < total) {
        const n: c_int = @intCast(@min(chunk, total - written));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const count: f64 = @floatFromInt(n * 8);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, count, 1.0, .float32, s_gpu));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        const shape = [_]c_int{ 1, 1, n, 8 };
        try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s_gpu));
        var view = try cache.update(0, k, k, s_gpu, 0);
        view.deinit();
        const cap_now: usize = KVCache.bufferCapacity(cache.entries[0].keys.array);
        if (cap_now != last_cap) {
            allocs += 1;
            last_cap = cap_now;
        }
        written += @intCast(n);
    }
    // One allocation, at the reservation, and no grow after it.
    try t.expectEqual(@as(usize, 1), allocs);
    try t.expectEqual(total, cache.entries[0].offset);
    try t.expect(last_cap >= reserved);
}

test "a reserved KV cache grows ONCE: no old+new buffer coexists during a long prefill" {
    const t = std.testing;
    // Walking a 458,832-token prompt at chunk 4096 under the proportional policy is a ladder
    // of grows, each holding two copies inside the chunk's lazy graph.
    const seq: usize = 458_832;
    const chunk: usize = 4096;
    var cap: usize = 0;
    var pos: usize = 0;
    var grows: usize = 0;
    while (pos < seq) {
        const end = @min(pos + chunk, seq);
        if (end > cap) {
            cap = KVCache.nextCapacityPolicy(cap, end);
            grows += 1;
        }
        pos = end;
    }
    try t.expect(grows > 20);

    // Reserved: one allocation, driven through the real write path, in a context with room for the reply.
    const reserved: usize = @intCast(KVCache.reservedTokens(seq, 2048, chunk, 1 << 20));
    try t.expectEqual(seq + 2048 + chunk, reserved);
    var rcache = try KVCache.init(t.allocator, 1);
    defer rcache.deinit();
    rcache.bound(test_request_end);
    rcache.reserve(reserved);
    rcache.bound(reserved);
    var rcap: usize = 0;
    var rpos: usize = 0;
    var rgrows: usize = 0;
    while (rpos < seq) {
        const end = @min(rpos + chunk, seq);
        if (end > rcap) {
            rcap = KVCache.heldRows(rcap, end, rcache.hold().?, &.{});
            rgrows += 1;
        }
        rpos = end;
    }
    try t.expectEqual(@as(usize, 1), rgrows);
    try t.expect(rcap >= reserved);

    const s_gpu = mlx.gpuStream();
    const walk: usize = 33_000; // past RESERVE_MIN_TOKENS
    const step: usize = 4096;
    const live_reserve: usize = @intCast(KVCache.reservedTokens(walk, 512, step, 0));
    var live = try KVCache.init(t.allocator, 1);
    defer live.deinit();
    live.bound(test_request_end);
    live.reserve(live_reserve);
    var written: usize = 0;
    var caps: usize = 0;
    var last_cap: usize = 0;
    while (written < walk) {
        const n: c_int = @intCast(@min(step, walk - written));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const count: f64 = @floatFromInt(n * 8);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, count, 1.0, .float32, s_gpu));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        const shape = [_]c_int{ 1, 1, n, 8 };
        try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s_gpu));
        var view = try live.update(0, k, k, s_gpu, 0);
        view.deinit();
        const cap_now: usize = KVCache.bufferCapacity(live.entries[0].keys.array);
        if (cap_now != last_cap) {
            caps += 1;
            last_cap = cap_now;
        }
        written += @intCast(n);
    }
    try t.expectEqual(@as(usize, 1), caps);
    try t.expect(last_cap >= live_reserve);
    try t.expectEqual(walk, live.entries[0].offset);
    try t.expect(rcap >= seq + 2048);

    try t.expectEqual(@as(u64, 0), KVCache.reservedTokens(4096, 2048, chunk, 0));
    var small = try KVCache.init(t.allocator, 1);
    defer small.deinit();
    small.bound(test_request_end);
    small.reserve(@intCast(KVCache.reservedTokens(4096, 2048, chunk, 0)));
    small.bound(@intCast(KVCache.requestEnd(4096, 2048, 4096 + 2048, 0)));
    try t.expectEqual(
        KVCache.nextCapacityPolicy(1024, 2048),
        KVCache.heldRows(1024, 2048, small.hold().?, &.{}),
    );
}

test "the warm-credit capacity gate survives a hybrid trunk's uninitialized layers (W-1)" {
    const t = std.testing;
    // On a GDN trunk only the attention layers reach `update` (12 of 48 on qwen4_exp); a veto
    // on the first uninitialized entry made the warm credit unreachable on the arch it was for.
    const Fold = KVCache.CapacityFold;
    const layers: usize = 48;
    const interval: usize = 4; // full_attention_interval — layer 3, 7, 11, …
    const cap: usize = 787_456;

    var fold = Fold{};
    var attention_layers: usize = 0;
    for (0..layers) |i| {
        const is_attention = (i % interval) == interval - 1;
        if (is_attention) attention_layers += 1;
        fold.add(if (is_attention) cap else null);
    }
    try t.expectEqual(@as(usize, 12), attention_layers);
    try t.expectEqual(cap, fold.result());

    // The minimum still governs among the layers that hold a buffer.
    var ragged = Fold{};
    ragged.add(cap);
    ragged.add(null);
    ragged.add(cap - 4096);
    ragged.add(null);
    try t.expectEqual(cap - 4096, ragged.result());

    var cold = Fold{};
    for (0..layers) |_| cold.add(null);
    try t.expectEqual(@as(usize, 0), cold.result());
    const empty = Fold{};
    try t.expectEqual(@as(usize, 0), empty.result());

    var dense = Fold{};
    for (0..32) |_| dense.add(cap);
    try t.expectEqual(cap, dense.result());
}

test "offset rollback preserves dense affine growth and cold initialization" {
    try mlx.requireGpu();
    inline for (.{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |config| {
        try verifyRollbackKvCase(config, 8, false);
        try verifyRollbackKvCase(config, 8, true);
        try verifyRollbackKvCase(config, 0, false);
    }
}

test "upstream bugfix: KVCache affine quant keeps its dtype through growth" {
    const s = mlx.gpuStream();
    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
        var cache = try KVCache.initWithConfig(testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
        defer cache.deinit();
        cache.bound(test_request_end);
        for (0..2) |pass| {
            const count: c_int = if (pass == 0) 4 else @intCast(KVCache.bufferCapacity(cache.entries[0].keys.array) + 1);
            const old_cap = if (pass == 0) 0 else KVCache.bufferCapacity(cache.entries[0].keys.array);
            const shape = [_]c_int{ 1, 2, count, 64 };
            var k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k);
            try mlx.check(mlx.mlx_ones(&k, &shape, 4, dt, s));
            var dv = try cache.update(0, k, k, s, 0);
            defer dv.deinit();
            try testing.expect(KVCache.bufferCapacity(cache.entries[0].keys.array) > old_cap);
            try testing.expectEqual(dt, mlx.mlx_array_dtype(dv.kArr()));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(dv.vArr()));
            var restored = try cache.denseView(0, s);
            defer restored.deinit();
            try testing.expectEqual(dt, mlx.mlx_array_dtype(restored.kArr()));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(restored.vArr()));
            for ([_]mlx.mlx_array{ cache.entries[0].keys_scales.array, cache.entries[0].keys_biases.array, cache.entries[0].values_scales.array, cache.entries[0].values_biases.array }) |arr| {
                try testing.expectEqual(dt, mlx.mlx_array_dtype(arr));
            }
        }
    }
}

test "KVCache on MLX appends kv8 rows in place when MLX's pool holds buffers two pages past their scale rows" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);
    // Two heads of 256: 16 B of scales a row, so 1,280 rows are 1.25 pages, which a free 3-page buffer could hold.
    var prompt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prompt);
    try mlx.check(mlx.mlx_ones(&prompt, &[_]c_int{ 1, 2, 1100, 256 }, 4, .bfloat16, s));
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 2, 1, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(prompt));
    try mlx.check(mlx.mlx_array_eval(row));
    _ = mlx.mlx_clear_cache();
    var held: [64]mlx.mlx_array = undefined;
    for (&held) |*h| {
        h.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(h, &[_]c_int{3 * 16384}, 1, .uint8, s));
        try mlx.check(mlx.mlx_array_eval(h.*));
    }
    try mlx.check(mlx.mlx_synchronize(s));
    for (held) |h| _ = mlx.mlx_array_free(h);
    var pointers: [6]?[*]const u8 = undefined;
    for ([_]mlx.mlx_array{ prompt, row }, 0..) |rows, step| {
        var view = try cache.update(0, rows, rows, s, 0);
        view.deinit();
        const e = &cache.entries[0];
        const bufs = [_]mlx.mlx_array{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array };
        const vec = mlx.mlx_vector_array_new_data(&bufs, bufs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        try mlx.check(mlx.mlx_synchronize(s));
        for (bufs, &pointers) |buf, *p| {
            if (step == 0) p.* = mlx.mlx_array_data_uint8(buf) else try testing.expectEqual(p.*, mlx.mlx_array_data_uint8(buf));
        }
    }
}

/// One Flash-Next KV layer (2 heads of 256, kv8) restored at exactly `restored` rows (as an SSD restore or a trimmed hot
/// entry installs it; 0: cold), reserved and bounded as the engine runs the request (`reserveRequestCapacity`), then the
/// prompt's tail and the reply appended a row at a time: the rows it holds at the end.
fn requestHeldRows(cfg: *const @import("model.zig").ModelConfig, restored: c_int, seq: c_int, reply: c_int, chunk: u64) !usize {
    const s = mlx.gpuStream();
    var donor = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer donor.deinit();
    donor.bound(test_request_end);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_ones(&rows, &[_]c_int{ 1, 2, if (restored > 0) restored else 1, 256 }, 4, .bfloat16, s));
    var warm = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer warm.deinit();
    warm.bound(test_request_end);
    if (restored > 0) {
        var dv = try donor.update(0, rows, rows, s, 0);
        dv.deinit();
        var snap = try donor.snapshot();
        defer snap.deinit();
        var trimmed = try snap.trimmedCopy(@intCast(restored), null, s);
        defer trimmed.deinit();
        try warm.restore(&trimmed);
        warm.adoptRestored();
    }
    _ = try @import("generate.zig").reserveRequestCapacity(&warm, cfg, @intCast(seq), @intCast(reply), chunk, 0, s);
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_ones(&tail, &[_]c_int{ 1, 2, seq - restored, 256 }, 4, .bfloat16, s));
    var tv = try warm.update(0, tail, tail, s, 0);
    tv.deinit();
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_ones(&one, &[_]c_int{ 1, 2, 1, 256 }, 4, .bfloat16, s));
    var i: c_int = 0;
    while (i < reply) : (i += 1) {
        try warm.growAhead(1, s);
        var ov = try warm.update(0, one, one, s, 0);
        ov.deinit();
    }
    return KVCache.bufferCapacity(warm.entries[0].keys.array);
}

test "a Flash-Next cache restored at its rows or cold holds no more rows than its request's bill, nor than a prompt filling its context" {
    try mlx.requireGpu();
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    var cfg = @import("billing/fixtures_test.zig").qwen4ExpOomConfig();
    // {context, restored, prompt, reply}: up to a chunk no reservation (`prefill_plan.reservedPrefillTokens`), so the
    // cache grows by the policy from where the restore left it; the last three end at their context.
    const cases = [_][4]c_int{
        .{ 0, 0, 1950, 50 },      .{ 0, 1900, 1950, 50 },   .{ 0, 1600, 1700, 300 },     .{ 0, 1000, 1100, 900 },
        .{ 4100, 0, 3000, 1100 }, .{ 4100, 0, 2000, 2100 }, .{ 4100, 1900, 1950, 2150 },
    };
    var over: usize = 0;
    for (cases) |c| {
        cfg.pinned_context = @intCast(c[0]);
        const ctx = bills_ledger.getEffectiveContextLength(&cfg);
        const chunk: u64 = 2048;
        const held = try requestHeldRows(&cfg, c[1], c[2], c[3], chunk);
        const billed = bills_policy.cacheCapacityTokens(&cfg, @intCast(c[2]), @intCast(c[3]), chunk, ctx, 0, 8);
        if (held > billed or billed > bills_policy.cacheCapacityTokens(&cfg, ctx, 0, chunk, ctx, 0, 8)) over += 1;
    }
    try testing.expectEqual(@as(usize, 0), over);
}

/// Empties MLX's pool and leaves 16 free buffers of each page count in `pages`.
fn seedPoolPages(s: mlx.mlx_stream, pages: []const c_int) !void {
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    var held: [64]mlx.mlx_array = undefined;
    var n: usize = 0;
    for (pages) |p| for (0..16) |_| {
        held[n] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&held[n], &[_]c_int{p * 16384}, 1, .uint8, s));
        try mlx.check(mlx.mlx_array_eval(held[n]));
        n += 1;
    };
    try mlx.check(mlx.mlx_synchronize(s));
    for (held[0..n]) |h| _ = mlx.mlx_array_free(h);
}

/// A 1,100-row kv8 layer (2 heads of 256) trimmed to its rows (`trimmedCopy`, as a byte-budget trim or an
/// SSD restore leaves it), restored, clamped 30 rows back, then appended a row at a time inside its capacity. How many
/// of those appends moved any of the six buffers (a copy of the whole buffer).
fn clampedRestoreMoves(donated: bool) !usize {
    const s = mlx.gpuStream();
    var donor = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer donor.deinit();
    donor.bound(test_request_end);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_ones(&rows, &[_]c_int{ 1, 2, 1100, 256 }, 4, .bfloat16, s));
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_ones(&one, &[_]c_int{ 1, 2, 1, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(one));
    var dv = try donor.update(0, rows, rows, s, 0);
    dv.deinit();
    try donor.evalState();
    var snap = try donor.snapshot();
    defer snap.deinit();
    // Codes 563,200 B (35 pages), scales 17,600 B (2 pages): free buffers one page past each.
    try seedPoolPages(s, &.{ 36, 3 });
    var trimmed = try snap.trimmedCopy(1100, null, s);
    defer trimmed.deinit();
    var warm = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer warm.deinit();
    warm.bound(test_request_end);
    try warm.restore(&trimmed);
    if (donated) {
        warm.adoptRestored();
        trimmed.releaseHandles();
    }
    try warm.truncate(1070, s);
    var moved: usize = 0;
    var last: [6]?[*]const u8 = @splat(null);
    for (0..6) |step| {
        var ov = try warm.update(0, one, one, s, 0);
        ov.deinit();
        try warm.evalState();
        try mlx.check(mlx.mlx_synchronize(s));
        const e = &warm.entries[0];
        const bufs = [_]mlx.mlx_array{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array };
        var any = false;
        for (bufs, &last) |b, *p| {
            const now = mlx.mlx_array_data_uint8(b);
            if (step > 0 and now != p.*) any = true;
            p.* = now;
        }
        if (any) moved += 1;
    }
    return moved;
}

test "a trimmed restore clamped below its rows appends in place when MLX's pool holds buffers a page past it" {
    try mlx.requireGpu();
    const donated = try clampedRestoreMoves(true);
    const shared = try clampedRestoreMoves(false);
    try testing.expectEqual(@as(usize, 0), donated + shared);
}

/// Rows a warm cache holds once a request restored at `restored` of a `seq`-token prompt writes its tail and decodes
/// `reply` tokens, bound as `generate` binds every request, its tail one token or more.
fn warmTailHeldRows(cfg: *const @import("model.zig").ModelConfig, restored: c_int, seq: c_int, reply: c_int, chunk: u64) !usize {
    const s = mlx.gpuStream();
    var donor = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer donor.deinit();
    donor.bound(@intCast(restored));
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_ones(&rows, &[_]c_int{ 1, 2, restored, 256 }, 4, .bfloat16, s));
    var warm = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer warm.deinit();
    var dv = try donor.update(0, rows, rows, s, 0);
    dv.deinit();
    var snap = try donor.snapshot();
    defer snap.deinit();
    var trimmed = try snap.trimmedCopy(@intCast(restored), null, s);
    defer trimmed.deinit();
    try warm.restore(&trimmed);
    warm.adoptRestored();
    _ = try @import("generate.zig").reserveRequestCapacity(&warm, cfg, @intCast(seq), @intCast(reply), chunk, 0, s);
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_ones(&tail, &[_]c_int{ 1, 2, seq - restored, 256 }, 4, .bfloat16, s));
    var tv = try warm.update(0, tail, tail, s, 0);
    tv.deinit();
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_ones(&one, &[_]c_int{ 1, 2, 1, 256 }, 4, .bfloat16, s));
    var i: c_int = 0;
    while (i < reply) : (i += 1) {
        try warm.growAhead(1, s);
        var ov = try warm.update(0, one, one, s, 0);
        ov.deinit();
    }
    return KVCache.bufferCapacity(warm.entries[0].keys.array);
}

test "a warm Flash-Next request restored at all but its last token holds no more rows than its request's bill" {
    try mlx.requireGpu();
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    var cfg = @import("billing/fixtures_test.zig").qwen4ExpOomConfig();
    // {restored, prompt, reply}: a regenerate's trimmed RAM restore (off the grid, exact rows), an SSD-sized one, and a
    // 50-token tail beside them.
    const cases = [_][3]c_int{ .{ 1900, 1901, 100 }, .{ 8000, 8001, 300 }, .{ 1900, 1950, 100 } };
    for (cases) |c| {
        const ctx = bills_ledger.getEffectiveContextLength(&cfg);
        const chunk: u64 = 2048;
        const held = try warmTailHeldRows(&cfg, c[0], c[1], c[2], chunk);
        const billed = bills_policy.cacheCapacityTokens(&cfg, @intCast(c[1]), @intCast(c[2]), chunk, ctx, 0, 8);
        if (held > billed) std.debug.print("restored {d} seq {d} reply {d}: held {d} rows, bill {d}\n", .{ c[0], c[1], c[2], held, billed });
        try testing.expect(held <= billed);
    }
}

test "a KV cache no request has bound cannot grow" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |q| {
        var cache = try KVCache.initWithConfig(testing.allocator, 1, q);
        defer cache.deinit();
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_ones(&rows, &[_]c_int{ 1, 2, 8, 256 }, 4, .bfloat16, s));
        try testing.expect(cache.hold() == null);
        try expectError(error.KvCacheUnbound, cache.update(0, rows, rows, s, 0));
        cache.bound(8);
        var v = try cache.update(0, rows, rows, s, 0);
        v.deinit();
    }
}

test "an append writes in place only into a buffer on MLX's page grid, whichever function made the buffer" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, 1, 512 }, 4, .bfloat16, s));
    // 1,000 rows of 1 KiB are 62.5 pages (off MLX's page grid); Cooler writes in place at any size.
    try testing.expect(!mlx_pages.onGrid(1000 * 512 * 2));
    try testing.expect(mlx_pages.onGrid(1008 * 512 * 2));
    var made = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{ 1, 1, 1000, 512 }, 4, .bfloat16, s));
    var off = mlx_pages.InPlace.adopt(made, .paged);
    defer off.deinit();
    try KVCache.writeAtOffset(s, &off, 0, row);
    // 1,008 rows are 63 pages.
    var on = try mlx_pages.inPlaceBuffer(&.{ 1, 1, 1008, 512 }, .bfloat16, s);
    defer on.deinit();
    try KVCache.writeAtOffset(s, &on, 0, row);
    // A ring keeps its fixed rows off the grid.
    var ring_made = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&ring_made, &[_]c_int{ 1, 1, 1000, 512 }, 4, .bfloat16, s));
    var ring = mlx_pages.InPlace.adopt(ring_made, .ring);
    defer ring.deinit();
    try KVCache.writeAtOffset(s, &ring, 0, row);
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

/// Writes every KV layer of `cfg`'s cache from its stored rows to `rows` on `s`: the layers a regrow rebuilds.
fn fillGrowingLayers(cfg: *const ModelConfig, cache: *KVCache, rows: usize, s: mlx.mlx_stream) !void {
    var li: u32 = 0;
    while (li < cfg.num_hidden_layers) : (li += 1) {
        if (!cfg.isKvPerTokenLayer(li)) continue;
        const add: c_int = @intCast(rows - cache.seqLen(li));
        if (add == 0) continue;
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_ones(&k, &[_]c_int{ 1, @intCast(cfg.layerKVHeads(li)), add, @intCast(cfg.layerHeadDim(li)) }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&v, &[_]c_int{ 1, @intCast(cfg.layerKVHeads(li)), add, @intCast(cfg.layerVHeadDim(li)) }, 4, .bfloat16, s));
        var view = try cache.update(li, k, v, s, 0);
        view.deinit();
    }
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    cache.appendEvalArrays(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

const mlxPeakOver = test_support.mlxPeakOver;

/// One MLX page: a buffer past it is whole pages, and a step's scalars are the few bytes beside them.
const regrow_page_slack: u64 = mlx_pages.page;

test "the dearest decode regrow of a request on MLX holds beside the grown cache no more than the request's bill carries beyond it, at every prompt and reply" {
    try mlx.requireGpu();
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const fixtures = @import("billing/fixtures_test.zig");
    const s = mlx.gpuStream();
    var over: usize = 0;
    var regrows: usize = 0;
    inline for (.{.{ "qwen4", fixtures.qwen4ExpLive364kConfig }}) |arch| for ([_]u64{ 8, 16 }) |bits| for ([_]u64{ 4096, 8192 }) |seq| for ([_]u64{ 1, 4096 }) |max_tokens| {
        if (!fixtures.archBuilt(arch[0])) continue;
        var cfg = arch[1]();
        const chunk: u64 = 2048;
        const terms = bills.prefillRequestTerms(&cfg, seq, max_tokens, bits, chunk, .{});
        var cache = try KVCache.initWithConfig(testing.allocator, cfg.num_hidden_layers, if (bits == 16) KVQuantConfig.dense else KVQuantConfig.affine(8));
        defer cache.deinit();
        _ = try @import("generate.zig").reserveRequestCapacity(&cache, &cfg, seq, max_tokens, chunk, 0, s);
        try fillGrowingLayers(&cfg, &cache, seq, s);
        var last: usize = cfg.num_hidden_layers;
        while (!cfg.isKvPerTokenLayer(@intCast(last - 1))) last -= 1;
        last -= 1;
        const Grow = struct {
            cache: *KVCache,
            s: mlx.mlx_stream,
            pub fn run(self: @This()) !void {
                try self.cache.growAhead(1, self.s);
            }
        };
        // The request's decode: every row past a capacity step regrows the cache, as `forwardWith` grows it ahead of the forward.
        var offset: usize = seq;
        var dearest: u64 = 0;
        var later_most: u64 = 0;
        var case_regrows: usize = 0;
        while (offset < seq + max_tokens) {
            const old_rows = KVCache.bufferCapacity(cache.entries[last].keys.array);
            const peak = try mlxPeakOver(s, Grow, .{ .cache = &cache, .s = s });
            const new_rows = KVCache.bufferCapacity(cache.entries[last].keys.array);
            dearest = @max(dearest, peak);
            if (new_rows != old_rows) {
                regrows += 1;
                case_regrows += 1;
                // The peak is the widest buffer's old copy and tail, less what the layer's buffers after it have not yet grown by.
                const e = &cache.entries[last];
                const bufs = [_]mlx.mlx_array{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array };
                var row: [6]u64 = @splat(0);
                var widest: u64 = 0;
                for (bufs[0..if (bits == 16) 2 else 6], row[0..if (bits == 16) 2 else 6]) |b, *r| {
                    r.* = mlx.mlx_array_size(b) * mlx.mlx_array_itemsize(b) / new_rows;
                    widest = @max(widest, r.*);
                }
                var after_widest: u64 = 0;
                var seen = false;
                for (0..6) |i| {
                    if (seen) after_widest += row[i] * (new_rows - old_rows);
                    if (row[i] == widest) {
                        seen = true;
                        after_widest = 0;
                    }
                }
                later_most = @max(later_most, after_widest);
            }
            offset = @min(new_rows, seq + max_tokens);
            try fillGrowingLayers(&cfg, &cache, offset, s);
        }
        const billed = if (cfg.longCtxGated()) @max(terms.decode_regrow_bytes, terms.commit_trim_bytes) else terms.decode_regrow_bytes;
        // Incremental Qwen4 decode regrows are bounded by the decode phase's billed single-buffer transient (`commit_trim_bytes`).
        if (dearest > billed + regrow_page_slack or
            (!cfg.longCtxGated() and billed > @max(dearest + later_most + regrow_page_slack, bills_policy.ringCompactionBytes(&cfg, bits))))
        {
            over += 1;
            std.debug.print("{s} kv{d}: a {d}-token prompt + {d}: the dearest regrow holds {d} B past the grown buffers, billed {d} B\n", .{ cfg.model_type, bits, seq, max_tokens, dearest, billed });
        }
        if (cfg.longCtxGated()) {
            if (max_tokens <= sut.Hold.INITIAL_DECODE_SLACK) {
                try testing.expectEqual(@as(usize, 0), case_regrows);
            } else {
                try testing.expect(case_regrows > 0);
            }
        }
    };
    try testing.expect(regrows > 0);
    try testing.expectEqual(@as(usize, 0), over);
}

test "the dearest decode regrow of the MTP head's cache on MLX holds beside the grown cache no more than the request's bill carries beyond it, at every prompt and reply" {
    try mlx.requireGpu();
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const fixtures = @import("billing/fixtures_test.zig");
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const cfg = fixtures.qwen4ExpLive364kConfig();
    var first: u32 = 0;
    while (!cfg.isKvPerTokenLayer(first)) first += 1;
    // The head's own scheme is dense unless the kv-quant lever is on: its buffers are K and V alone, one layer of the trunk's shape.
    const kv_heads: u64 = cfg.layerKVHeads(first);
    if (bills_policy.mtpHeadKvBytesPerToken(&cfg) != kv_heads * (cfg.layerHeadDim(first) + cfg.layerVHeadDim(first)) * 2) return error.SkipZigTest;
    const chunk: u64 = 2048;
    var over: usize = 0;
    for ([_]u64{ 4096, 8192 }) |seq| for ([_]u64{ 1, 4096 }) |max_tokens| {
        const terms = bills.prefillRequestTerms(&cfg, seq, max_tokens, 8, chunk, .{ .mtp_on = true });
        const past = bills_policy.speculativeRowsPastEnd(&cfg, .{ .mtp_on = true });
        const end = KVCache.requestEnd(seq, max_tokens, bills_ledger.getEffectiveContextLength(&cfg), past);
        var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.dense);
        defer cache.deinit();
        cache.reserve(@intCast(@import("prefill_plan.zig").reservedPrefillTokens(&cfg, seq, max_tokens, chunk, past)));
        cache.bound(@intCast(end));
        const Fill = struct {
            cache: *KVCache,
            cfg: *const ModelConfig,
            layer: u32,
            rows: usize,
            s: mlx.mlx_stream,
            // Writes the head's layer from its stored rows to `rows`; the write grows the cache inside the graph, as the head's forward does.
            pub fn run(self: @This()) !void {
                const add: c_int = @intCast(self.rows - self.cache.seqLen(0));
                if (add == 0) return;
                var k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k);
                var v = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(v);
                try mlx.check(mlx.mlx_ones(&k, &[_]c_int{ 1, @intCast(self.cfg.layerKVHeads(self.layer)), add, @intCast(self.cfg.layerHeadDim(self.layer)) }, 4, .bfloat16, self.s));
                try mlx.check(mlx.mlx_ones(&v, &[_]c_int{ 1, @intCast(self.cfg.layerKVHeads(self.layer)), add, @intCast(self.cfg.layerVHeadDim(self.layer)) }, 4, .bfloat16, self.s));
                var view = try self.cache.update(0, k, v, self.s, 0);
                view.deinit();
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                self.cache.appendEvalArrays(vec);
                try mlx.check(mlx.mlx_eval(vec));
            }
        };
        try (Fill{ .cache = &cache, .cfg = &cfg, .layer = first, .rows = seq, .s = s }).run();
        var k1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k1);
        var v1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v1);
        try mlx.check(mlx.mlx_ones(&k1, &[_]c_int{ 1, @intCast(cfg.layerKVHeads(first)), 1, @intCast(cfg.layerHeadDim(first)) }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&v1, &[_]c_int{ 1, @intCast(cfg.layerKVHeads(first)), 1, @intCast(cfg.layerVHeadDim(first)) }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(k1));
        try mlx.check(mlx.mlx_array_eval(v1));
        const StepOne = struct {
            cache: *KVCache,
            k: mlx.mlx_array,
            v: mlx.mlx_array,
            s: mlx.mlx_stream,
            pub fn run(self: @This()) !void {
                var view = try self.cache.update(0, self.k, self.v, self.s, 0);
                view.deinit();
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                self.cache.appendEvalArrays(vec);
                try mlx.check(mlx.mlx_eval(vec));
            }
        };
        var dearest: u64 = 0;
        var regrows: usize = 0;
        var offset: usize = seq;
        while (offset < end) {
            const old_rows = KVCache.bufferCapacity(cache.entries[0].keys.array);
            dearest = @max(dearest, try mlxPeakOver(s, StepOne, .{ .cache = &cache, .k = k1, .v = v1, .s = s }));
            const new_rows = KVCache.bufferCapacity(cache.entries[0].keys.array);
            if (new_rows != old_rows) regrows += 1;
            offset = @min(new_rows, end);
            try (Fill{ .cache = &cache, .cfg = &cfg, .layer = first, .rows = offset, .s = s }).run();
        }
        try testing.expectEqual(@as(usize, 0), regrows);
        // The peak is the cache's old copies and zero tails whole.
        const billed = terms.decode_regrow_bytes;
        if (dearest > billed + regrow_page_slack or billed > dearest + regrow_page_slack) {
            over += 1;
            std.debug.print("a {d}-token prompt + {d}: the head's dearest regrow holds {d} B past its grown cache, billed {d} B\n", .{ seq, max_tokens, dearest, billed });
        }
    };
    try testing.expectEqual(@as(usize, 0), over);
}

test "KVCache.updateAffineFused: preserves snapshot COW isolation and works on Cooler stream outside enter(s)" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const ta = testing.allocator;

    const H: c_int = 2;
    const D: c_int = 128;
    const cfg = KVQuantConfig.affine(8);

    // Build engine tensors inside an enter scope, then drop the scope before calling KVCache.update
    // so `updateAffineFused` -> `appendAffineInPlace` must enter `s` itself.
    const makePair = struct {
        fn run(st: mlx.mlx_stream, seq: c_int, base: f32) ![2]mlx.mlx_array {
            const sc = mlx.engine.enter(st);
            defer sc.end();
            const n: usize = @intCast(H * seq * D);
            const kb = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(kb);
            const vb = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(vb);
            for (0..n) |i| {
                kb[i] = base + @as(f32, @floatFromInt(@as(i32, @intCast(i % 41)) - 20)) * 0.05;
                vb[i] = -base + @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 37)) - 18)) * 0.05;
            }
            const k32 = try mlx.newData(kb.ptr, &.{ 1, seq, H, D }, .float32);
            defer _ = mlx.mlx_array_free(k32);
            const v32 = try mlx.newData(vb.ptr, &.{ 1, seq, H, D }, .float32);
            defer _ = mlx.mlx_array_free(v32);
            var kbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kbf);
            var vbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vbf);
            try mlx.check(mlx.mlx_astype(&kbf, k32, .bfloat16, st));
            try mlx.check(mlx.mlx_astype(&vbf, v32, .bfloat16, st));
            const perm = [_]c_int{ 0, 2, 1, 3 };
            var kt = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(kt);
            var vt = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(vt);
            try mlx.check(mlx.mlx_transpose_axes(&kt, kbf, &perm, 4, st));
            try mlx.check(mlx.mlx_transpose_axes(&vt, vbf, &perm, 4, st));
            return .{ kt, vt };
        }
    }.run;

    const readBytes = struct {
        fn run(st: mlx.mlx_stream, arr: mlx.mlx_array) ![]u8 {
            const sc = mlx.engine.enter(st);
            defer sc.end();
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, arr, false, st));
            try mlx.check(mlx.mlx_array_eval(c));
            const nb = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
            const ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c) orelse return error.NullData);
            return testing.allocator.dupe(u8, ptr[0..nb]);
        }
    }.run;

    var cache = try KVCache.initWithConfig(ta, 1, cfg);
    defer cache.deinit();
    cache.bound(256);

    // 1. Append initial 3 rows OUTSIDE `mlx.engine.enter(s)`.
    const p1 = try makePair(s, 3, 1.0);
    defer _ = mlx.mlx_array_free(p1[0]);
    defer _ = mlx.mlx_array_free(p1[1]);
    var v1 = try cache.updatePacked(0, p1[0], p1[1], s, 0);
    v1.deinit();

    // Capture snapshot (refcount-shares the 6 underlying buffers) and record its initial bytes.
    var snap = try cache.snapshot();
    defer snap.deinit();
    const snap_kq_before = try readBytes(s, snap.entries[0].keys.array);
    defer ta.free(snap_kq_before);
    const snap_vq_before = try readBytes(s, snap.entries[0].values.array);
    defer ta.free(snap_vq_before);

    // 2. Append 2 more rows into the same capacity while snapshot holds a ref (must COW via launchInPlace!).
    const copied0 = core.stats().updates_copied;
    const p2 = try makePair(s, 2, -2.5);
    defer _ = mlx.mlx_array_free(p2[0]);
    defer _ = mlx.mlx_array_free(p2[1]);
    var v2 = try cache.updatePacked(0, p2[0], p2[1], s, 0);
    defer v2.deinit();
    try testing.expect(core.stats().updates_copied > copied0);

    // Snapshot buffers must remain completely unmodified.
    const snap_kq_after = try readBytes(s, snap.entries[0].keys.array);
    defer ta.free(snap_kq_after);
    const snap_vq_after = try readBytes(s, snap.entries[0].values.array);
    defer ta.free(snap_vq_after);
    try testing.expectEqualSlices(u8, snap_kq_before, snap_kq_after);
    try testing.expectEqualSlices(u8, snap_vq_before, snap_vq_after);

    // Live cache now owns private buffers; verify subsequent append runs in-place with 0 copies.
    const copied1 = core.stats().updates_copied;
    const p3 = try makePair(s, 1, 0.75);
    defer _ = mlx.mlx_array_free(p3[0]);
    defer _ = mlx.mlx_array_free(p3[1]);
    var v3 = try cache.updatePacked(0, p3[0], p3[1], s, 0);
    defer v3.deinit();
    try testing.expectEqual(copied1, core.stats().updates_copied);
    try testing.expectEqual(@as(usize, 6), cache.seqLen(0));
}

test "Cooler growToReservation and preallocateGlobalLayer trim replaced buffers and bound peak" {
    try mlx.requireGpu();
    const ta = testing.allocator;
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    const cfg = kv_quant.KVQuantConfig.affine(8);
    const n_layers: usize = 4;
    const init_rows: c_int = 512;
    const heads: c_int = 2;
    const hd: c_int = 256;
    const gs: c_int = @intCast(cfg.group_size);
    const k_words = kv_quant.packedWords(hd, cfg.bits);
    const k_groups = @divExact(hd, gs);

    var cache = try KVCache.initWithConfig(ta, n_layers, cfg);
    defer cache.deinit();

    // Seed all layers at `init_rows` (mirroring an SSD prefix restore).
    for (cache.entries) |*e| {
        e.keys = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_words }, .uint32, s);
        e.values = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_words }, .uint32, s);
        e.keys_scales = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_groups }, .bfloat16, s);
        e.keys_biases = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_groups }, .bfloat16, s);
        e.values_scales = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_groups }, .bfloat16, s);
        e.values_biases = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, k_groups }, .bfloat16, s);
        e.offset = @intCast(init_rows);
        e.initialized = true;
    }
    cache.step = @intCast(init_rows);
    mlx.engine.close();
    mlx.engine.trim();
    const old_one_layer = cache.residentBytes() / n_layers;

    // Grow all layers to 2048 rows via `growToReservation`: old buffers must be trimmed per step, not parked in pool.free.
    cache.reserve(2048);
    cache.bound(2048);
    mlx.engine.resetPoolPeak(.phase);
    try cache.growToReservation(s);
    const peak_grow = mlx.engine.poolHeldPeak(.phase);
    const live_after_grow = mlx.engine.poolTotal() - mlx.engine.poolFree();
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
    // Per-buffer settle bounds transient coexistence well below holding all old layers beside all new layers.
    try testing.expect(peak_grow < live_after_grow + 2 * old_one_layer);

    // Growing an already-initialized layer via `preallocateGlobalLayer` also trims replaced buffers.
    cache.reserve(4096);
    cache.bound(4096);
    try cache.preallocateGlobalLayer(0, 1, heads, hd, hd, .bfloat16, s);
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
}

test "KVCache: growToReservation and preallocateGlobalLayer recover cleanly after values fault without K/V shape mismatch" {
    try mlx.requireGpu();
    const ta = testing.allocator;
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    const cfg = kv_quant.KVQuantConfig.dense;
    const init_rows: c_int = 256;
    const heads: c_int = 2;
    const hd: c_int = 64;

    var cache = try KVCache.initWithConfig(ta, 1, cfg);
    defer cache.deinit();

    var e = &cache.entries[0];
    e.keys = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, hd }, .bfloat16, s);
    e.values = try mlx_pages.inPlaceBuffer(&.{ 1, heads, init_rows, hd }, .bfloat16, s);
    e.offset = @intCast(init_rows);
    e.initialized = true;
    cache.step = @intCast(init_rows);
    mlx.engine.close();
    mlx.engine.trim();

    // Grow to 512 rows, arming a Cooler pool fault on the 2nd allocation (`values` after `keys` succeeded and settled).
    cache.reserve(512);
    cache.bound(512);
    mlx.engine.fault.arm(2);
    defer {
        mlx.engine.fault.disarm();
        mlx.dropLatchedErrorUnless(false);
        mlx.engine.close();
        mlx.engine.trim();
    }
    const err_res = cache.growToReservation(s);
    try testing.expect(!mlx.engine.fault.armed());
    try expectError(error.TensorError, err_res);
    mlx.dropLatchedErrorUnless(false);

    // `keys` grew to 512 while `values` stayed at 256; `inPlaceCapacity` must report the minimum (256), never 512.
    try testing.expectEqual(@as(usize, 512), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(@as(usize, 256), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 256), KVCache.inPlaceCapacity(e));

    // Retrying `growToReservation` must grow lagging `values` to 512 (skipping already-sized `keys`).
    try cache.growToReservation(s);
    try testing.expectEqual(@as(usize, 512), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(@as(usize, 512), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 512), KVCache.inPlaceCapacity(e));

    // Repeat with `preallocateGlobalLayer` to 1024, faulting on `values`, then call `update` directly without retry:
    // `update` must detect `inPlaceCapacity == 512 < maxBufferCapacity == 1024`, grow `values`, and return uniform shapes.
    cache.reserve(1024);
    cache.bound(1024);
    mlx.engine.fault.arm(2);
    const err_pre = cache.preallocateGlobalLayer(0, 1, heads, hd, hd, .bfloat16, s);
    try testing.expect(!mlx.engine.fault.armed());
    try expectError(error.TensorError, err_pre);
    mlx.dropLatchedErrorUnless(false);

    try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(@as(usize, 512), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 512), KVCache.inPlaceCapacity(e));

    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    var v1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v1);
    const one_shape = [_]c_int{ 1, heads, 1, hd };
    try mlx.check(mlx.mlx_zeros(&k1, &one_shape, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v1, &one_shape, 4, .bfloat16, s));
    const upd = try cache.update(0, k1, v1, s, 0);
    try testing.expectEqual(@as(c_int, 257), mlx.getShape(upd.kArr())[2]);
    try testing.expectEqual(@as(c_int, 257), mlx.getShape(upd.vArr())[2]);
    try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 1024), KVCache.inPlaceCapacity(e));
    mlx.dropLatchedErrorUnless(false);
}

test "KVCache: affine KV8 preallocateGlobalLayer fault recovers cleanly via updatePacked, growAhead, and shrinkToRows" {
    try mlx.requireGpu();
    const ta = testing.allocator;
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    const cfg: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };
    const heads: c_int = 2;
    const hd: c_int = 64;

    var cache = try KVCache.initWithConfig(ta, 1, cfg);
    defer cache.deinit();

    cache.reserve(512);
    cache.bound(512);
    try cache.preallocateGlobalLayer(0, 1, heads, hd, hd, .bfloat16, s);

    // Populate 256 rows through the fused affine append path.
    {
        var k_init = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_init);
        var v_init = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_init);
        const init_sh = [_]c_int{ 1, heads, 256, hd };
        try mlx.check(mlx.mlx_zeros(&k_init, &init_sh, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&v_init, &init_sh, 4, .bfloat16, s));
        var v0 = try cache.updatePacked(0, k_init, v_init, s, 0);
        v0.deinit();
    }
    const e = &cache.entries[0];
    try testing.expectEqual(@as(usize, 256), e.offset);
    try testing.expectEqual(@as(usize, 512), KVCache.inPlaceCapacity(e));
    mlx.engine.close();
    mlx.engine.trim();

    defer {
        mlx.engine.fault.disarm();
        mlx.dropLatchedErrorUnless(false);
        mlx.engine.close();
        mlx.engine.trim();
    }

    // 1. Fault on `values` in `preallocateGlobalLayer` (512 -> 1024), leaving `keys.cap=1024`, `values.cap=512`.
    cache.reserve(1024);
    cache.bound(1024);
    mlx.engine.fault.arm(2);
    const err_pre = cache.preallocateGlobalLayer(0, 1, heads, hd, hd, .bfloat16, s);
    try testing.expect(!mlx.engine.fault.armed());
    try expectError(error.TensorError, err_pre);
    mlx.dropLatchedErrorUnless(false);

    try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(@as(usize, 512), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 512), KVCache.inPlaceCapacity(e));

    // Direct `updatePacked` at row 256 (<= 512) must detect `min_cap < max_cap`, heal all 6 buffers to 1024,
    // and return uniform shapes on the fused affine path.
    {
        var k1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k1);
        var v1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v1);
        const one_sh = [_]c_int{ 1, heads, 1, hd };
        try mlx.check(mlx.mlx_zeros(&k1, &one_sh, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&v1, &one_sh, 4, .bfloat16, s));
        var upd = try cache.updatePacked(0, k1, v1, s, 0);
        defer upd.deinit();
        try testing.expectEqual(@as(c_int, 257), upd.kShape()[2]);
        try testing.expectEqual(@as(c_int, 257), upd.vShape()[2]);
    }
    for ([_]mlx_pages.InPlace{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |buf| {
        try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(buf.array));
    }
    try testing.expectEqual(@as(usize, 1024), KVCache.inPlaceCapacity(e));

    // 2. Fault on `values` in `growAhead` (1024 -> 1536), then retry `growAhead` with small `rows=1` (needed <= min_cap):
    //    retry must detect `min_cap < cur_cap` and heal all lagging buffers.
    cache.bound(2048);
    mlx.engine.fault.arm(2);
    const err_ga = cache.growAhead(1024, s);
    try testing.expect(!mlx.engine.fault.armed());
    try expectError(error.TensorError, err_ga);
    mlx.dropLatchedErrorUnless(false);
    const grown_k = KVCache.bufferCapacity(e.keys.array);
    try testing.expect(grown_k > 1024);
    try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.values.array));
    try testing.expectEqual(@as(usize, 1024), KVCache.inPlaceCapacity(e));

    try cache.growAhead(1, s);
    for ([_]mlx_pages.InPlace{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |buf| {
        try testing.expectEqual(grown_k, KVCache.bufferCapacity(buf.array));
    }
    try testing.expectEqual(grown_k, KVCache.inPlaceCapacity(e));

    // 3. Fault on `values` in `shrinkToRows`, leaving `keys` cut to 257 while `values` stays at `grown_k`;
    //    retry `shrinkToRows` must detect `maxBufferCapacity > offset` and cut the remaining buffers.
    mlx.engine.fault.arm(2);
    const err_sh = cache.shrinkToRows(s);
    try testing.expect(!mlx.engine.fault.armed());
    try expectError(error.TensorError, err_sh);
    mlx.dropLatchedErrorUnless(false);
    try testing.expectEqual(@as(usize, 257), KVCache.bufferCapacity(e.keys.array));
    try testing.expectEqual(grown_k, KVCache.bufferCapacity(e.values.array));

    try cache.shrinkToRows(s);
    for ([_]mlx_pages.InPlace{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |buf| {
        try testing.expectEqual(@as(usize, 257), KVCache.bufferCapacity(buf.array));
    }
    mlx.dropLatchedErrorUnless(false);
}

test "KVCache: restore and restoreRing refuse mismatched quantization configs" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var q8 = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer q8.deinit();
    q8.bound(256);

    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 4, 64 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 2, 4, 64 }, 4, .bfloat16, s));
    var qv = try q8.update(0, k, v, s, 0);
    qv.deinit();

    var snap = try q8.snapshot();
    defer snap.deinit();

    var dense = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.dense);
    defer dense.deinit();
    try expectError(error.KvCacheConfigMismatch, dense.restore(&snap));
    try expectError(error.KvCacheConfigMismatch, dense.restoreRing(&snap));
    try testing.expect(!dense.entries[0].initialized);
    try testing.expectEqual(@as(usize, 0), dense.step);
}

test "KVCache: truncate clamps to stored rows and dense V preserves its own dtype" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.dense);
    defer cache.deinit();
    cache.bound(1024);

    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 100, 64 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 2, 100, 64 }, 4, .float16, s));
    var dv = try cache.update(0, k, v, s, 0);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dv.kArr()));
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(dv.vArr()));
    dv.deinit();

    try cache.truncate(60, s);
    try testing.expectEqual(@as(usize, 60), cache.kvLenForBatching());
    try testing.expectEqual(@as(usize, 60), cache.seqLen(0));

    // Truncating past the stored rows must not advance step or introduce drift.
    try cache.truncate(500, s);
    try testing.expectEqual(@as(usize, 60), cache.kvLenForBatching());
    try testing.expectEqual(@as(usize, 60), cache.seqLen(0));
}

test "KVCache: truncate clamps to step on 0-layer and arch-owned uninitialized caches" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    // 0-layer cache (e.g. mtpRoundFinish unit tests).
    var zero_layers = try KVCache.initWithConfig(testing.allocator, 0, KVQuantConfig.dense);
    defer zero_layers.deinit();
    zero_layers.step = 10;
    try zero_layers.truncate(7, s);
    try testing.expectEqual(@as(usize, 7), zero_layers.step);
    try zero_layers.truncate(50, s);
    try testing.expectEqual(@as(usize, 7), zero_layers.step);

    // Arch-owned cache (e.g. dsv41) where KVCache entries are uninitialized and step tracks position.
    var arch_owned = try KVCache.initWithConfig(testing.allocator, 4, KVQuantConfig.dense);
    defer arch_owned.deinit();
    arch_owned.step = 20;
    try arch_owned.truncate(20, s);
    try testing.expectEqual(@as(usize, 20), arch_owned.step);
    try arch_owned.truncate(12, s);
    try testing.expectEqual(@as(usize, 12), arch_owned.step);
    try arch_owned.truncate(500, s);
    try testing.expectEqual(@as(usize, 12), arch_owned.step);
}

test "R2P-06: handOffRingViews and appendAffineBatched enforce max_seq on denseView after ring compaction" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const window: u32 = 8;
    const cap = KVCache.ringCap(window);
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |cfg| {
        for ([_]bool{ false, true }) |use_batched| {
            var cache = try KVCache.initWithConfig(testing.allocator, 1, cfg);
            defer cache.deinit();
            cache.setSwaRing(window);

            // Advance to exact compaction threshold (cap), then append 1 token so offset == cap + 1 > cap triggers compaction.
            var k_pre = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_pre);
            var v_pre = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_pre);
            try mlx.check(mlx.mlx_zeros(&k_pre, &[_]c_int{ 1, 2, @intCast(cap), 64 }, 4, .bfloat16, s));
            try mlx.check(mlx.mlx_zeros(&v_pre, &[_]c_int{ 1, 2, @intCast(cap), 64 }, 4, .bfloat16, s));
            var v0 = try cache.update(0, k_pre, v_pre, s, window);
            v0.deinit();
            try testing.expectEqual(cap, cache.entries[0].offset);

            var k1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k1);
            var v1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v1);
            try mlx.check(mlx.mlx_zeros(&k1, &[_]c_int{ 1, 2, 1, 64 }, 4, .bfloat16, s));
            try mlx.check(mlx.mlx_zeros(&v1, &[_]c_int{ 1, 2, 1, 64 }, 4, .bfloat16, s));

            const caches = [_]*KVCache{&cache};
            try KVCache.appendFromStacked(k1, v1, &caches, 0, s, window, use_batched);
            // Compaction must have run (`offset == ringKeep(window)` > `window`).
            try testing.expectEqual(KVCache.ringKeep(window), cache.entries[0].offset);
            // Subsequent denseView must still expose exactly `max_seq` (`window`) rows, not `ringKeep(window)`.
            var dv = try cache.denseView(0, s);
            defer dv.deinit();
            try testing.expectEqual(@as(c_int, @intCast(window)), mlx.getShape(dv.kArr())[2]);
            try testing.expectEqual(@as(c_int, @intCast(window)), mlx.getShape(dv.vArr())[2]);
        }
    }
}

test "R2P-07: captureRingMarks drops swallowed MLX latch on fault without poisoning subsequent ops" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    const window: u32 = 8;
    var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.dense);
    defer cache.deinit();
    cache.setSwaRing(window);

    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 16, 64 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 2, 16, 64 }, 4, .bfloat16, s));
    var dv = try cache.update(0, k, v, s, window);
    dv.deinit();

    var mark = try cache.ringMark(12);
    defer mark.deinit();
    var marks = [_]KVCacheSnapshot{mark};
    defer mark = marks[0];
    cache.ring_marks = &marks;
    defer cache.ring_marks = &.{};

    mlx.dropLatchedErrorUnless(false);
    // Fault the 2nd engine alloc inside copyRingRows (after keys succeeds, values fails) to exercise both
    // partial-copy rollback and latch cleanup.
    mlx.engine.fault.arm(2);
    defer {
        mlx.engine.fault.disarm();
        mlx.dropLatchedErrorUnless(false);
        mlx.engine.close();
        mlx.engine.trim();
    }
    cache.captureRingMarks(0, s);
    try testing.expect(!mlx.engine.fault.armed());
    try testing.expect(!mlx.errorPending());
    try testing.expect(!marks[0].entries[0].initialized);
    try mlx.checkError();
}

test "issue #1053: KVCache.snapshot non-sole buffers refuse arena update and detach in growToReservation" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.dense);
    defer cache.deinit();
    cache.reserve(64);
    cache.bound(64);

    {
        const wide = mlx.engine.widePhase();
        defer wide.end();
        var k0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k0);
        var v0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v0);
        try mlx.check(mlx.mlx_ones(&k0, &[_]c_int{ 1, 2, 4, 16 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&v0, &[_]c_int{ 1, 2, 4, 16 }, 4, .bfloat16, s));
        var dv0 = try cache.update(0, k0, v0, s, 0);
        dv0.deinit();
    }

    // Take a snapshot: leaves `shared_view == false` while bumping refcount on keys/values to 2.
    var snap = try cache.snapshot();
    defer snap.deinit();
    try testing.expect(!cache.entries[0].shared_view);
    const k_ptr0 = mlx.engine.storePointer(cache.entries[0].keys.array);
    const v_ptr0 = mlx.engine.storePointer(cache.entries[0].values.array);

    // 1. Inside an active arena, `update` must refuse non-sole keys/values without CoWing onto the arena.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            var k1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k1);
            var v1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v1);
            try mlx.check(mlx.mlx_ones(&k1, &[_]c_int{ 1, 2, 1, 16 }, 4, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&v1, &[_]c_int{ 1, 2, 1, 16 }, 4, .bfloat16, s));
            try expectError(error.FixedBlocksHeld, cache.update(0, k1, v1, s, 0));
            _ = core.takeRefusal();
        }
        try core.endWide();
    }
    try testing.expectEqual(k_ptr0, mlx.engine.storePointer(cache.entries[0].keys.array));
    try testing.expectEqual(v_ptr0, mlx.engine.storePointer(cache.entries[0].values.array));
    try testing.expect(cache.entries[0].key_view.ctx != null);
    try testing.expect(cache.entries[0].value_view.ctx != null);

    // 2. Outside the arena, `growToReservation` detects non-sole buffers and detaches them even
    //    when capacity already meets `reserve_tokens` and `shared_view == false`.
    try cache.growToReservation(s);
    try testing.expect(mlx.engine.storePointer(cache.entries[0].keys.array) != k_ptr0);
    try testing.expect(mlx.engine.storePointer(cache.entries[0].values.array) != v_ptr0);

    // 3. Subsequent `update` inside an active arena succeeds strictly in-place with 0 escapes.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            var k2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k2);
            var v2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v2);
            try mlx.check(mlx.mlx_ones(&k2, &[_]c_int{ 1, 2, 1, 16 }, 4, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&v2, &[_]c_int{ 1, 2, 1, 16 }, 4, .bfloat16, s));
            var dv2 = try cache.update(0, k2, v2, s, 0);
            dv2.deinit();
        }
        try core.endWide();
    }
    try testing.expectEqual(@as(usize, 5), cache.entries[0].offset);
    var probe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probe);
    try mlx.check(mlx.mlx_add(&probe, cache.entries[0].keys.array, cache.entries[0].keys.array, s));
    try mlx.check(mlx.mlx_array_eval(probe));
}

test "issue #1053: PersistentSsmGroup fixed-ring rollback inside narrow arena patches row without escaping" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const fixed_ring = @import("tensor/plan/fixed_ring.zig");
    const ssm_cache = @import("ssm_cache.zig");
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var merged = [_]ssm_cache.SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
    }};
    defer ssm_cache.ssmFreeMergedLayer(&merged[0]);

    var entry: ssm_cache.SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
    };
    defer {
        if (entry.conv_state.ctx != null) _ = mlx.mlx_array_free(entry.conv_state);
        if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
        ssm_cache.ssmFreeSpecCapture(&entry);
        ssm_cache.ssmFreeFixed(&entry);
    }

    {
        const w = core.widePhase();
        defer w.end();
        try fixed_ring.ensureSlice(&merged[0].conv_fixed, 16, .float32, s);
        try fixed_ring.ensureSlice(&merged[0].ssm_fixed, 8, .float32, s);
        const init_conv = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2 };
        const init_ssm = [_]f32{ 10, 10, 10, 10, 20, 20, 20, 20 };
        const mc_src = try mlx.newData(&init_conv, &[_]c_int{ 2, 2, 4 }, .float32);
        defer _ = mlx.mlx_array_free(mc_src);
        const ms_src = try mlx.newData(&init_ssm, &[_]c_int{ 2, 1, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(ms_src);
        merged[0].conv_state = try fixed_ring.storeFixedPair(&merged[0].conv_fixed, &merged[0].conv_turn, mc_src, 16, s);
        merged[0].ssm_state = try fixed_ring.storeFixedPair(&merged[0].ssm_fixed, &merged[0].ssm_turn, ms_src, 8, s);

        try fixed_ring.ensureSlice(&entry.conv_fixed, 8, .float32, s);
        try fixed_ring.ensureSlice(&entry.ssm_fixed, 4, .float32, s);
        const seq_vals = [_]f32{ 77, 78, 79, 80, 99, 99, 99, 99 };
        entry.spec_state_seq = try mlx.newData(&seq_vals, &[_]c_int{ 2, 1, 1, 2, 2 }, .float32);
        const cin_vals = [_]f32{
            0, 0,  0,  0,
            5, 6,  7,  8,
            9, 10, 11, 12,
            0, 0,  0,  0,
        };
        entry.spec_conv_input = try mlx.newData(&cin_vals, &[_]c_int{ 1, 4, 4 }, .float32);
    }

    var group: ssm_cache.PersistentSsmGroup = .{
        .layers = &merged,
        .live = true,
    };
    entry.group = &group;
    entry.group_layer = 0;
    entry.group_row = 0;

    // 1. Roll back inside an active narrow arena (matching mtp_round's glue_rb):
    //    must patch row 0 into the sole ping-pong slot of merged[0], settle eagerly, and leave 0 escapes.
    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try ssm_cache.ssmRollbackFromCapture(&entry, 0, 2, s);
        try core.endNarrow();
    }

    // 2. Subsequent batched forward inside an active wide arena binding `merged[0]` must succeed
    //    without CoW or panic, with row 0 updated and row 1 untouched.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            var c_sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_sum);
            try mlx.check(mlx.mlx_add(&c_sum, merged[0].conv_state, merged[0].conv_state, s));
            var s_sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(s_sum);
            try mlx.check(mlx.mlx_add(&s_sum, merged[0].ssm_state, merged[0].ssm_state, s));
        }
        try core.endWide();
    }
    try mlx.check(mlx.mlx_array_eval(merged[0].conv_state));
    try mlx.check(mlx.mlx_array_eval(merged[0].ssm_state));
    const got_c = mlx.mlx_array_data_float32(merged[0].conv_state).?[0..16];
    const got_s = mlx.mlx_array_data_float32(merged[0].ssm_state).?[0..8];
    try testing.expectEqualSlices(f32, &.{ 5, 6, 7, 8, 9, 10, 11, 12, 2, 2, 2, 2, 2, 2, 2, 2 }, got_c);
    try testing.expectEqualSlices(f32, &.{ 77, 78, 79, 80, 20, 20, 20, 20 }, got_s);
}

test "KVCache: rowBytes widens to u64 and preallocateGlobalLayer validates affine group geometry" {
    // B * heads * last = 65536 * 512 * 64 = 2^31 overflows c_int unless widened to u64 before multiply.
    try testing.expectEqual(@as(u64, 65536) * 512 * 64 * 2, KVCache.rowBytes(65536, 512, 64, .bfloat16));

    // Cold preallocation validates D % group_size == 0 before any @divExact or GPU allocation.
    var cache = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(16);
    const dummy_stream: mlx.mlx_stream = .{ .ctx = null };
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 65, 64, .bfloat16, dummy_stream));
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 64, 96, .bfloat16, dummy_stream));
}

test "splithunt: KVCache.preallocateGlobalLayer rejects unsupported group_size that truncates packedWords to 0" {
    try mlx.requireGpu();
    var cache = try KVCache.initWithConfig(std.testing.allocator, 1, .{
        .scheme = .affine,
        .bits = 4,
        .group_size = 4, // unsupported group_size: k_dim=4 % 4 == 0, bits==4 skips %32 check -> packedWords(4, 4) == 0!
    });
    defer cache.deinit();
    cache.bound(16);
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 4, 4, .bfloat16, mlx.gpuStream()));
}

test "DenseKVView.Storage: exhaustive ownership variants and deinit idempotence (CPU)" {
    const DV = sut.DenseKVView;
    const Tracker = struct {
        freed: [16]usize = @splat(0),
        count: usize = 0,

        fn record(self: *@This(), arr: mlx.mlx_array) void {
            self.freed[self.count] = @intFromPtr(arr.ctx);
            self.count += 1;
        }
    };
    const fakeArr = struct {
        fn make(tag: usize) mlx.mlx_array {
            return .{ .ctx = @ptrFromInt(tag) };
        }
    }.make;

    // 1. `.borrowed`: deinit frees zero handles and preserves borrowed state across repeated calls.
    {
        var tr = Tracker{};
        var view = DV.borrowed(fakeArr(0x1010), fakeArr(0x1020));
        try testing.expect(!view.hasQuantTriple());
        try testing.expect(!view.isDeferred());
        try testing.expectEqual(@as(usize, 0x1010), @intFromPtr(view.kArr().ctx));
        try testing.expectEqual(@as(usize, 0x1020), @intFromPtr(view.vArr().ctx));
        view.deinitWith(&tr, Tracker.record);
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 0), tr.count);
    }

    // 2. `.owned_dense`: deinit frees both K/V exactly once and transitions to empty `.borrowed` (double-deinit safe).
    {
        var tr = Tracker{};
        var view = DV.ownedDense(fakeArr(0x2010), fakeArr(0x2020));
        try testing.expect(!view.hasQuantTriple());
        try testing.expect(!view.isDeferred());
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 2), tr.count);
        try testing.expectEqual(@as(usize, 0x2010), tr.freed[0]);
        try testing.expectEqual(@as(usize, 0x2020), tr.freed[1]);
        try testing.expect(view.storage == .borrowed);
        try testing.expect(view.kArr().ctx == null and view.vArr().ctx == null);
        // Second deinit is a strict no-op.
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 2), tr.count);
    }

    // 3a. `.deferred_affine` (deferred, borrowed triples): frees zero handles, resets to `.borrowed`.
    {
        var tr = Tracker{};
        var view = DV{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fakeArr(0x3010),
                    .k_scales = fakeArr(0x3020),
                    .k_biases = fakeArr(0x3030),
                    .v_q = fakeArr(0x3040),
                    .v_scales = fakeArr(0x3050),
                    .v_biases = fakeArr(0x3060),
                    .owns_handles = false,
                },
                .dense = null,
            } },
            .scheme = .affine,
            .bits = 8,
            .group_size = 64,
        };
        try testing.expect(view.hasQuantTriple());
        try testing.expect(view.isDeferred());
        try testing.expect(view.kArr().ctx == null and view.vArr().ctx == null);
        view.deinitWith(&tr, Tracker.record);
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 0), tr.count);
        try testing.expect(view.storage == .borrowed);
    }

    // 3b. `.deferred_affine` (deferred sym_i8 with owned compacted triples): frees the 4 non-null triple handles once.
    {
        var tr = Tracker{};
        var view = DV{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fakeArr(0x4010),
                    .k_scales = fakeArr(0x4020),
                    .v_q = fakeArr(0x4030),
                    .v_scales = fakeArr(0x4040),
                    .owns_handles = true,
                },
                .dense = null,
            } },
            .scheme = .sym_i8,
            .bits = 8,
            .group_size = 16,
        };
        try testing.expect(view.hasQuantTriple() and view.isDeferred());
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 4), tr.count);
        try testing.expectEqualSlices(usize, &.{ 0x4010, 0x4020, 0x4030, 0x4040 }, tr.freed[0..4]);
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 4), tr.count);
    }

    // 3c. `.deferred_affine` (materialized owned dense + owned 6-tensor affine triples): frees all 8 handles once.
    {
        var tr = Tracker{};
        var view = DV{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fakeArr(0x5010),
                    .k_scales = fakeArr(0x5020),
                    .k_biases = fakeArr(0x5030),
                    .v_q = fakeArr(0x5040),
                    .v_scales = fakeArr(0x5050),
                    .v_biases = fakeArr(0x5060),
                    .owns_handles = true,
                },
                .dense = .{ .k = fakeArr(0x5070), .v = fakeArr(0x5080) },
                .owns_dense = true,
            } },
            .scheme = .affine,
            .bits = 4,
            .group_size = 64,
        };
        try testing.expect(view.hasQuantTriple() and !view.isDeferred());
        try testing.expectEqual(@as(usize, 0x5070), @intFromPtr(view.kArr().ctx));
        try testing.expectEqual(@as(usize, 0x5080), @intFromPtr(view.vArr().ctx));
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 8), tr.count);
        try testing.expectEqualSlices(usize, &.{ 0x5070, 0x5080, 0x5010, 0x5020, 0x5030, 0x5040, 0x5050, 0x5060 }, tr.freed[0..8]);
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 8), tr.count);
    }

    // 3d. `.deferred_affine` (non-owning KvPrefixView view: owns_dense=false, owns_handles=false): frees 0 handles.
    {
        var tr = Tracker{};
        var view = DV{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fakeArr(0x6010),
                    .k_scales = fakeArr(0x6020),
                    .v_q = fakeArr(0x6030),
                    .v_scales = fakeArr(0x6040),
                    .owns_handles = false,
                },
                .dense = .{ .k = fakeArr(0x6050), .v = fakeArr(0x6060) },
                .owns_dense = false,
            } },
            .scheme = .sym_i8,
            .bits = 8,
            .group_size = 16,
        };
        view.deinitWith(&tr, Tracker.record);
        view.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 0), tr.count);
    }
}
