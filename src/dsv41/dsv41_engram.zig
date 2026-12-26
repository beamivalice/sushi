//! DeepSeek-V4.1's Engram: its tables' names in the release checkpoint and its compressed-vocabulary token map. The
//! hash, the table reader and the read-ahead are the shared `engram.zig`, which this file re-exports for the model.
const std = @import("std");
const engram = @import("../engram_types.zig");
const cfg_mod = @import("dsv41_config.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Hash = engram.Hash;
pub const Table = engram.Table;
pub const RowCache = engram.RowCache;
pub const ReadPool = engram.ReadPool;
pub const Prefetch = engram.Prefetch;
pub const ShardExchange = engram.ShardExchange;

pub fn tpShardExchange(tokens: usize) ?ShardExchange {
    if (tokens <= cfg_mod.narrow_rows) return null;
    return engram.tpShardExchange();
}

/// Probes up to 64 evenly-spaced Table-0 Engram row IDs from `slice` (`[tok_lo, tok_hi)`).
/// Returns true when `slice` is predominantly cold (>= half of sampled 8-row chunks miss `RowCache`),
/// so warm Chunk 0 replays (e.g. `64k_spec` Chunk 0 or warm `pf4k`) stay on the zero-overhead
/// interleaved path while cold Chunk 0 hides MB1's NVMe read behind MB0's causal layer-ahead.
pub fn sampleSliceCold(cache: *RowCache, rows: []const u32, stride: usize, nc: usize, slice: [2]usize) bool {
    if (slice[1] <= slice[0] or nc == 0 or stride < nc) return false;
    const n_tok = slice[1] - slice[0];
    const total_rows = n_tok * nc;
    const max_chunks: usize = 8;
    const chunk_len: usize = 8;
    const samples = @min(total_rows, max_chunks * chunk_len);
    if (samples == 0 or slice[1] * stride > rows.len) return false;
    var misses: usize = 0;
    var chunks: usize = 0;
    var pos: usize = 0;
    while (pos < samples) {
        const take = @min(chunk_len, samples - pos);
        var probe: [chunk_len]u32 = undefined;
        for (0..take) |j| {
            const flat = (pos + j) * total_rows / samples;
            const tok = slice[0] + flat / nc;
            const col = flat % nc;
            probe[j] = rows[tok * stride + col];
        }
        if (!cache.hasAll(probe[0..take])) misses += 1;
        chunks += 1;
        pos += take;
    }
    return misses * 2 >= chunks;
}

/// Packs `[sum(len_q)][n_layers][nc]` Engram row IDs for a 4-quarter Chunk-0 `Prefetch`:
/// layer 0 (`L1`) takes `l0_slices[q]` (per-quarter TP shard), while layers `>= 1` (`L14`)
/// take `later_slices[q]` (contiguous post-rejoin `MB0`/`MB1` TP shard split to matching lengths).
pub fn sliceQuarterIds(
    gpa: std.mem.Allocator,
    rows: []const u32,
    n_layers: usize,
    nc: usize,
    l0_slices: [4][2]usize,
    later_slices: [4][2]usize,
) ![]u32 {
    if (n_layers == 0 or nc == 0) return error.EngramRead;
    const stride = std.math.mul(usize, n_layers, nc) catch return error.EngramRead;
    var total_tok: usize = 0;
    for (0..4) |q| {
        const s0 = l0_slices[q];
        const s1 = later_slices[q];
        if (s0[0] > s0[1] or s1[0] > s1[1]) return error.EngramRead;
        const len0 = s0[1] - s0[0];
        if (len0 != s1[1] - s1[0]) return error.EngramRead;
        const hi0 = std.math.mul(usize, s0[1], stride) catch return error.EngramRead;
        const hi1 = std.math.mul(usize, s1[1], stride) catch return error.EngramRead;
        if (hi0 > rows.len or hi1 > rows.len) return error.EngramRead;
        total_tok = std.math.add(usize, total_tok, len0) catch return error.EngramRead;
    }
    const total = std.math.mul(usize, total_tok, stride) catch return error.EngramRead;
    const out = try gpa.alloc(u32, total);
    const tail_len = (n_layers - 1) * nc;
    var dst_tok: usize = 0;
    for (0..4) |q| {
        const n = l0_slices[q][1] - l0_slices[q][0];
        for (0..n) |t| {
            const dst = (dst_tok + t) * stride;
            const src0 = (l0_slices[q][0] + t) * stride;
            @memcpy(out[dst..][0..nc], rows[src0..][0..nc]);
            if (tail_len > 0) {
                const src1 = (later_slices[q][0] + t) * stride;
                @memcpy(out[dst + nc ..][0..tail_len], rows[src1 + nc ..][0..tail_len]);
            }
        }
        dst_tok += n;
    }
    return out;
}
pub const cache_rows = engram.cache_rows;
pub const cacheBytes = engram.cacheBytes;
pub const MAX_COLS = engram.MAX_COLS;

/// Layer `layer`'s table in the release checkpoint at `dir_path`.
pub fn openTable(gpa: std.mem.Allocator, dir_path: []const u8, layer: usize, rows: u64, head_dim: u32) !Table {
    var wbuf: [96]u8 = undefined;
    var sbuf: [96]u8 = undefined;
    const names: Table.Names = .{
        .weight = try std.fmt.bufPrint(&wbuf, "layers.{d}.engram.embed.weight", .{layer}),
        .scale = try std.fmt.bufPrint(&sbuf, "layers.{d}.engram.embed.scale", .{layer}),
    };
    return Table.open(gpa, dir_path, names, rows, head_dim);
}

/// V4.1's token map (`tests/dsv41/dump_dsv41_token_map.py`): one bit per token id, set where the token opens
/// the next compressed id, then every other token's id as a u32.
const v41_token_map = @embedFile("fixtures/dsv41_engram_token_map.bin");

fn unpackTokenMap(map: []u32, raw: []const u8) !void {
    const bits = (map.len + 7) / 8;
    if (raw.len < bits) return error.EngramTokenMap;
    var next: u32 = 0;
    var at = bits;
    for (map, 0..) |*v, t| {
        if ((raw[t / 8] >> @intCast(t % 8)) & 1 != 0) {
            v.* = next;
            next += 1;
        } else {
            if (at + 4 > raw.len) return error.EngramTokenMap;
            v.* = std.mem.readInt(u32, raw[at..][0..4], .little);
            at += 4;
        }
    }
    if (at != raw.len) return error.EngramTokenMap;
}

/// Token id to compressed id: a pack's own `engram_token_map.json` (a list) when it ships one, else the
/// map DeepSeek's `engram.py` derives from V4.1's tokenizer. Every hash multiplier derives from the
/// compressed vocabulary's size, so a map built for another tokenizer is refused.
pub fn loadTokenMap(gpa: std.mem.Allocator, dir_path: []const u8, vocab: u32, compressed: u32) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const map = try gpa.alloc(u32, vocab);
    errdefer gpa.free(map);
    var own = false;
    if (dir.readFileAlloc(io, "engram_token_map.json", gpa, .limited(64 << 20))) |raw| {
        defer gpa.free(raw);
        const parsed = std.json.parseFromSlice([]const u32, gpa, raw, .{}) catch return error.EngramTokenMap;
        defer parsed.deinit();
        if (parsed.value.len != vocab) return error.EngramTokenMap;
        @memcpy(map, parsed.value);
        own = true;
    } else |err| switch (err) {
        error.FileNotFound => unpackTokenMap(map, v41_token_map) catch return error.EngramTokenMapMissing,
        else => return err,
    }
    const bad = if (own) error.EngramTokenMap else error.EngramTokenMapMissing;
    if (map.len == 0) return bad;
    var hi: u32 = 0;
    for (map) |v| hi = @max(hi, v);
    const next = std.math.add(u32, hi, 1) catch return bad;
    if (next != compressed) return bad;
    return map;
}

const testing = std.testing;

fn releaseEngram() cfg_mod.Engram {
    return .{ .n = 2, .layers = .{ 1, 14, 0, 0 }, .hash_ids = .{ 1, 14, 0, 0 }, .rows = .{ 384006168, 384016682, 0, 0 }, .max_ngram = 4, .vocab_size = 16000000, .heads = 8, .head_dim = 256, .pad_id = 2, .compressed_vocab = 99092 };
}

test "dsv41 engram: hash multipliers are numpy default_rng(10007 * layer) draws" {
    // The integers DeepSeek's engram.py derives for the release.
    const h = try Hash.init(releaseEngram(), 2);
    const want = [2][4]u64{
        .{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 },
        .{ 67716810739261, 51510806800915, 30921347202721, 82619226485591 },
    };
    for (want, 0..) |row, l| try testing.expectEqualSlices(u64, &row, h.mult[l][0..4]);
}

test "dsv41 engram: prime buckets continue across layers and fill the declared tables" {
    const h = try Hash.init(releaseEngram(), 2);
    try testing.expectEqualSlices(u64, &.{ 16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183 }, h.primes[0][0..8]);
    try testing.expectEqualSlices(u64, &.{ 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889 }, h.primes[1][16..24]);
    try testing.expectEqualSlices(u64, &.{ 0, 16000477, 32000964, 48001463, 64001970 }, h.offsets[1][0..5]);
    var bad = releaseEngram();
    bad.rows[1] += 1;
    try expectError(error.EngramTableRows, Hash.init(bad, 2));
}

test "dsv41 engram: row ids match DeepSeek's NgramHashState across prefill and decode" {
    // inference/engram.py over compressed ids [3, 99091, 2, 77, 77, 1024], then one decode step [5]
    // at position 6 (identity token map, pad = 2).
    const h = try Hash.init(releaseEngram(), 2);
    const prompt = [_]u32{ 3, 99091, 2, 77, 77, 1024 };
    var pre: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &prompt, &pre);
    try testing.expectEqualSlices(u32, &.{ 7010988, 29651738, 47710115, 48176674, 72877570, 81111450, 101228567, 120693201, 143450283, 146576661, 168605081, 191902092, 196072724, 214158605, 233287660, 246388310, 261549600, 286523983, 293659617, 313227845, 320939872, 340508126, 357771274, 372619255 }, pre[0..24]);
    try testing.expectEqualSlices(u32, &.{ 11344931, 28156158, 45201617, 61942444, 78326219, 85383927, 106445668, 125242217, 129707946, 158452422, 167536917, 177080926, 202551179, 221735906, 238090062, 254314270, 259798390, 277434364, 301936998, 307898224, 335252679, 339837629, 352557585, 368186488 }, pre[(5 * 2 + 1) * 24 ..][0..24]);
    var dec: [2 * 24]u32 = undefined;
    h.rows(&prompt, &.{5}, &dec);
    try testing.expectEqualSlices(u32, &.{ 14359625, 17064925, 34766379, 48382691, 68824895, 91643820, 111054239, 121732398, 132594636, 146910113, 174982973, 181797503, 206306954, 210573457, 224988242, 243323351, 267856496, 279543941, 298892988, 316569280, 333687525, 351365567, 362014820, 382511691 }, dec[0..24]);
    // A chunk boundary anywhere hashes the same rows.
    var split: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, prompt[0..2], split[0 .. 2 * 48]);
    h.rows(prompt[0..2], prompt[2..], split[2 * 48 ..]);
    try testing.expectEqualSlices(u32, &pre, &split);
}

test "dsv41 engram: a dead token makes every n-gram across it the all-pad one" {
    const h = try Hash.init(releaseEngram(), 2);
    const ids = [_]u32{ 3, Hash.DEAD, 77 };
    var got: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &ids, &got);
    var want: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &.{2}, want[48..96]); // the dead token's own row: every slot pad
    try testing.expectEqualSlices(u32, want[48..96], got[48..96]);
    h.rows(&.{ 2, 2 }, &.{77}, want[96..]); // 77 with only pad behind it
    try testing.expectEqualSlices(u32, want[96..], got[96..]);
    h.rows(&.{}, &.{3}, want[0..48]); // no look-ahead
    try testing.expectEqualSlices(u32, want[0..48], got[0..48]);
}

test "dsv41 engram: the embedded V4.1 token map collapses case variants and ends where the config says" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const map = try loadTokenMap(testing.allocator, dir, 129280, 99092);
    defer testing.allocator.free(map);
    // the, The, " the", " The", THE, " THE" normalize alike (engram.py's ids for the release tokenizer).
    for ([_]u32{ 1805, 671, 270, 455, 20852, 6367 }) |id| try testing.expectEqual(@as(u32, 237), map[id]);
    try testing.expectEqual(@as(u32, 2), map[2]);
    try testing.expectEqual(@as(u32, 99091), map[129279]);
    // Another tokenizer's sizes: the pack must ship its own map.
    try expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 129280, 99000));
    try expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 151936, 99092));
}

test "dsv41 engram: a pack's own token map is read as a list and held to the config's size" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "engram_token_map.json", .data = "[0, 1, 1, 2]" });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const map = try loadTokenMap(testing.allocator, dir, 4, 3);
    defer testing.allocator.free(map);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 1, 2 }, map);
    try expectError(error.EngramTokenMap, loadTokenMap(testing.allocator, dir, 4, 4));
    try expectError(error.EngramTokenMap, loadTokenMap(testing.allocator, dir, 5, 3));
}

test "dsv41 engram: loadTokenMap propagates non-FileNotFound read errors instead of falling back" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    // A directory at `engram_token_map.json` triggers `error.IsDir`, which must propagate even for V4.1 sizes.
    try td.dir.createDir(io, "engram_token_map.json", .default_dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try expectError(error.IsDir, loadTokenMap(testing.allocator, dir, 129280, 99092));
}

test "dsv41 engram: loadTokenMap rejects maxInt(u32) token id without integer overflow" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "engram_token_map.json", .data = "[0, 4294967295]" });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try expectError(error.EngramTokenMap, loadTokenMap(testing.allocator, dir, 2, 1));
    try expectError(error.EngramTokenMap, loadTokenMap(testing.allocator, dir, 2, 0));
}

// Row reuse of the release's Engram hash over a token stream: `SUSHI_DSV41_ENGRAM_REUSE=<u32 tokens file>`, read as
// documents of 2048 tokens in file order (a file of u32 token ids). Per table, `RowCache`'s hit rate at
// several capacities. Prints only under the switch.
test "dsv41 engram: row reuse by cache capacity over a token file (SUSHI_DSV41_ENGRAM_REUSE=<tokens>)" {
    const path = std.c.getenv("SUSHI_DSV41_ENGRAM_REUSE") orelse return error.SkipZigTest;
    const a = std.heap.page_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.sliceTo(path, 0), a, .limited(1 << 30));
    const toks = std.mem.bytesAsSlice(u32, raw[0 .. raw.len / 4 * 4]);
    const e = releaseEngram();
    const map = try a.alloc(u32, 129280);
    try unpackTokenMap(map, v41_token_map);
    const h = try Hash.init(e, map[e.pad_id]);
    const nc = h.cols();
    const doc: usize = 2048;
    const caps = [_]u64{ 1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24 };
    var caches: [caps.len][2]RowCache = undefined;
    for (&caches, caps) |*pair, cap| for (pair) |*c| {
        c.* = try RowCache.init(a, cap, 0, 0);
    };
    const comp = try a.alloc(u32, doc);
    const rows = try a.alloc(u32, doc * h.n_layers * nc);
    var missed: [MAX_COLS]u32 = undefined;
    // A document as one batch a table, as a prefill chunk reads it: rows missed by the whole batch against the cache
    // before it, and the distinct ones among them (what `Table.read` preads).
    var batch: [2]RowCache = .{ try RowCache.init(a, cache_rows, 0, 0), try RowCache.init(a, cache_rows, 0, 0) };
    const gathered = try a.alloc(u32, doc * nc);
    const batch_missed = try a.alloc(u32, doc * nc);
    const miss_ids = try a.alloc(u32, doc * nc);
    var batch_reads: [2][2]u64 = @splat(@splat(0));
    var d: usize = 0;
    while ((d + 1) * doc <= toks.len) : (d += 1) {
        for (comp, toks[d * doc ..][0..doc]) |*o, t| o.* = if (t < map.len) map[t] else map[e.pad_id];
        h.rows(&.{}, comp, rows);
        for (0..h.n_layers) |l| {
            for (0..doc) |t| @memcpy(gathered[t * nc ..][0..nc], rows[(t * h.n_layers + l) * nc ..][0..nc]);
            const k = batch[l].lookup(gathered, &.{}, &.{}, batch_missed);
            for (batch_missed[0..k], miss_ids[0..k]) |i, *o| o.* = gathered[i];
            std.mem.sortUnstable(u32, miss_ids[0..k], {}, std.sort.asc(u32));
            var distinct: u64 = 0;
            for (miss_ids[0..k], 0..) |id, i| distinct += @intFromBool(i == 0 or miss_ids[i - 1] != id);
            batch_reads[l][0] += k;
            batch_reads[l][1] += distinct;
            batch[l].insert(gathered, batch_missed[0..k], &.{}, &.{});
        }
        for (0..doc) |t| for (0..h.n_layers) |l| {
            const ids = rows[(t * h.n_layers + l) * nc ..][0..nc];
            for (&caches) |*pair| {
                const k = pair[l].lookup(ids, &.{}, &.{}, &missed);
                pair[l].insert(ids, missed[0..k], &.{}, &.{});
            }
        };
    }
    for (batch_reads, 0..) |r, l| std.debug.print("[engram-reuse] layer {d}, {d} rows a batch, 1M-row cache: {d} rows missed, {d} distinct ({d:.1}% fewer preads)\n", .{ if (l == 0) @as(u32, 1) else 14, doc * nc, r[0], r[1], 100 * (1 - @as(f64, @floatFromInt(r[1])) / @as(f64, @floatFromInt(@max(r[0], 1)))) });
    for (caches, caps) |pair, cap| {
        const rate = [2]f64{ @as(f64, @floatFromInt(pair[0].hits)) / @as(f64, @floatFromInt(pair[0].hits + pair[0].misses)), @as(f64, @floatFromInt(pair[1].hits)) / @as(f64, @floatFromInt(pair[1].hits + pair[1].misses)) };
        std.debug.print("[engram-reuse] {d} docs, {d} rows a table ({d:.0} MB a table at 272 B a row): hit layer 1 {d:.3}, layer 14 {d:.3}\n", .{ d, cap, @as(f64, @floatFromInt(RowCache.bytesFor(cap, 256, 8))) / 1e6, rate[0], rate[1] });
    }
}

fn writeTestEngramShard(io: std.Io, dir: std.Io.Dir, rows: usize, head_dim: usize) !void {
    const sdim = head_dim / 32;
    const w_bytes = rows * head_dim;
    const s_bytes = rows * sdim;
    const w1_start: usize = 0;
    const s1_start = w1_start + w_bytes;
    const w14_start = s1_start + s_bytes;
    const s14_start = w14_start + w_bytes;
    const payload_len = s14_start + s_bytes;

    var hdr_buf: [1024]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"layers.14.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"layers.14.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{
        rows, head_dim, w1_start,  w1_start + w_bytes,
        rows, sdim,     s1_start,  s1_start + s_bytes,
        rows, head_dim, w14_start, w14_start + w_bytes,
        rows, sdim,     s14_start, s14_start + s_bytes,
    });
    const out = try testing.allocator.alloc(u8, 8 + hdr.len + payload_len);
    defer testing.allocator.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    const body = out[8 + hdr.len ..];
    for (0..rows) |r| {
        for (0..head_dim) |c| {
            body[w1_start + r * head_dim + c] = @truncate(r * 17 + c * 3 + 1);
            body[w14_start + r * head_dim + c] = @truncate(r * 23 + c * 5 + 9);
        }
        for (0..sdim) |c| {
            body[s1_start + r * sdim + c] = @truncate(r * 13 + c + 7);
            body[s14_start + r * sdim + c] = @truncate(r * 29 + c + 11);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = out });
}

test "dsv41 engram: per-microbatch sliceIds + layer-major Prefetch matches monolithic Table.read bit-for-bit" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u64 = 128;
    const head_dim: u32 = 64;
    try writeTestEngramShard(io, td.dir, @intCast(rows), head_dim);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t1 = try openTable(a, dir, 1, rows, head_dim);
    defer t1.close();
    var t14 = try openTable(a, dir, 14, rows, head_dim);
    defer t14.close();

    // Uneven microbatch local slices (MB0=4 -> local 2, MB1=6 -> local 3), 2 tables x 4 cols.
    const L: usize = 10;
    const nc: usize = 4;
    const stride: usize = 2 * nc;
    var all_rows: [L * stride]u32 = undefined;
    for (&all_rows, 0..) |*v, i| v.* = @intCast((i * 11 + 5) % rows);

    const slices = [_][2]usize{ .{ 0, 2 }, .{ 4, 7 } };
    const local_rows = try Prefetch.sliceIds(a, &all_rows, stride, &slices);
    defer a.free(local_rows);
    const len_a: usize = slices[0][1] - slices[0][0];
    const len_b: usize = slices[1][1] - slices[1][0];
    try testing.expectEqual((len_a + len_b) * stride, local_rows.len);

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    const tables = [_]*const Table{ &t1, &t14 };
    const p0: usize = 64;
    const specs = [_]Prefetch.Spec{
        .{ .at = p0, .len = len_a, .ids = local_rows[0 .. len_a * stride] },
        .{ .at = p0 + len_a, .len = len_b, .ids = local_rows[len_a * stride ..] },
    };
    const pf = try Prefetch.startLayerMajor(pool, a, &tables, &specs, nc, @max(len_a, len_b), true);
    defer pf.finish();

    try testing.expect(pf.matches(p0, local_rows[0 .. len_a * stride]));
    try testing.expect(pf.matches(p0 + len_a, local_rows[len_a * stride ..]));
    try testing.expect(pf.covers(p0, len_a));
    try testing.expect(!pf.covers(p0, len_a + len_b));

    for (tables, 0..) |tbl, ei| {
        const ra = try pf.take(p0, ei, 0);
        defer ra.deinit(a);
        const rb = try pf.take(p0 + len_a, ei, 0);
        defer rb.deinit(a);

        // Monolithic ground truth over the rank's concatenated local tokens.
        var mono_ids: [(len_a + len_b) * nc]u32 = undefined;
        for (0..(len_a + len_b)) |t| {
            @memcpy(mono_ids[t * nc ..][0..nc], local_rows[(t * 2 + ei) * nc ..][0..nc]);
        }
        const want = try tbl.read(a, &mono_ids);
        defer want.deinit(a);

        try testing.expectEqualSlices(u8, want.w[0..ra.w.len], ra.w);
        try testing.expectEqualSlices(u8, want.w[ra.w.len..], rb.w);
        try testing.expectEqualSlices(u8, want.s[0..ra.s.len], ra.s);
        try testing.expectEqualSlices(u8, want.s[ra.s.len..], rb.s);
    }
}

test "dsv41 engram: multi-chunk ahead layer-major Prefetch and decode startPriority overlap match Table.read bit-for-bit" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u64 = 256;
    const head_dim: u32 = 64;
    try writeTestEngramShard(io, td.dir, @intCast(rows), head_dim);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t1 = try openTable(a, dir, 1, rows, head_dim);
    defer t1.close();
    var t14 = try openTable(a, dir, 14, rows, head_dim);
    defer t14.close();
    var rc1 = try RowCache.init(a, 128, t1.w_row, t1.sdim);
    defer rc1.deinit();
    var rc14 = try RowCache.init(a, 128, t14.w_row, t14.sdim);
    defer rc14.deinit();
    t1.cache = &rc1;
    t14.cache = &rc14;

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    t1.pool = pool;
    t14.pool = pool;
    const tables = [_]*const Table{ &t1, &t14 };

    // 1. Multi-chunk prefill: Chunk 0 (MB0+MB1) starts with priority=true while Chunk 1 (ahead MB0+MB1)
    //    queues with priority=false, verifying layer-major completion and bit-exact match across both chunks.
    const nc: usize = 6;
    const stride: usize = 2 * nc;
    const c_len: usize = 8; // 4 MB0 + 4 MB1
    var c0_ids: [c_len * stride]u32 = undefined;
    var c1_ids: [c_len * stride]u32 = undefined;
    for (&c0_ids, 0..) |*v, i| v.* = @intCast((i * 17 + 3) % rows);
    for (&c1_ids, 0..) |*v, i| v.* = @intCast((i * 29 + 11) % rows);

    const c0_specs = [_]Prefetch.Spec{
        .{ .at = 0, .len = 4, .ids = c0_ids[0 .. 4 * stride] },
        .{ .at = 4, .len = 4, .ids = c0_ids[4 * stride ..] },
    };
    const c1_specs = [_]Prefetch.Spec{
        .{ .at = 8, .len = 4, .ids = c1_ids[0 .. 4 * stride] },
        .{ .at = 12, .len = 4, .ids = c1_ids[4 * stride ..] },
    };

    const pf0 = try Prefetch.startLayerMajor(pool, a, &tables, &c0_specs, nc, 4, true);
    defer pf0.finish();
    const pf1 = try Prefetch.startLayerMajor(pool, a, &tables, &c1_specs, nc, 4, false);
    defer pf1.finish();

    for ([_]struct { pf: *Prefetch, base: usize, ids: []const u32 }{
        .{ .pf = pf0, .base = 0, .ids = &c0_ids },
        .{ .pf = pf1, .base = 8, .ids = &c1_ids },
    }) |chunk| {
        for (tables, 0..) |tbl, ei| {
            const ra = try chunk.pf.take(chunk.base, ei, 0);
            defer ra.deinit(a);
            const rb = try chunk.pf.take(chunk.base + 4, ei, 0);
            defer rb.deinit(a);
            var want_ids: [c_len * nc]u32 = undefined;
            for (0..c_len) |t| @memcpy(want_ids[t * nc ..][0..nc], chunk.ids[(t * 2 + ei) * nc ..][0..nc]);
            const want = try tbl.read(a, &want_ids);
            defer want.deinit(a);
            try testing.expectEqualSlices(u8, want.w[0..ra.w.len], ra.w);
            try testing.expectEqualSlices(u8, want.w[ra.w.len..], rb.w);
            try testing.expectEqualSlices(u8, want.s[0..ra.s.len], ra.s);
            try testing.expectEqualSlices(u8, want.s[ra.s.len..], rb.s);
        }
    }

    // 2. Decode async overlap: warmDraftEngram-style Table-0 priority warm overlapping a 5-token
    //    verify `startPriority` job on the same `ReadPool` and `RowCache`.
    var dec_ids: [5 * stride]u32 = undefined;
    for (&dec_ids, 0..) |*v, i| v.* = @intCast((i * 31 + 19) % rows);
    const warm_tables = [_]*const Table{&t1};
    const warm = try Prefetch.startPriority(pool, a, &warm_tables, &.{.{ .at = 16, .len = 1, .ids = dec_ids[0..nc] }}, nc, 1);
    defer warm.finish();
    const verify_pf = try Prefetch.startPriority(pool, a, &tables, &.{.{ .at = 16, .len = 5, .ids = &dec_ids }}, nc, 5);
    defer verify_pf.finish();

    for (tables, 0..) |tbl, ei| {
        const got = try verify_pf.take(16, ei, 0);
        defer got.deinit(a);
        var want_ids: [5 * nc]u32 = undefined;
        for (0..5) |t| @memcpy(want_ids[t * nc ..][0..nc], dec_ids[(t * 2 + ei) * nc ..][0..nc]);
        const want = try tbl.read(a, &want_ids);
        defer want.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
}

test "dsv41 engram: sampleSliceCold distinguishes cold vs warm MB1 slices cleanly" {
    const a = testing.allocator;
    var cache = try RowCache.init(a, 256, 8, 0);
    defer cache.deinit();

    const n_tok: usize = 32;
    const nc: usize = 4;
    const stride: usize = 2 * nc;
    var rows: [n_tok * stride]u32 = undefined;
    for (0..n_tok) |t| {
        for (0..nc) |c| {
            rows[(t * 2 + 0) * nc + c] = @intCast(t * nc + c);
            rows[(t * 2 + 1) * nc + c] = @intCast(1000 + t * nc + c);
        }
    }

    // Empty cache -> MB1 slice [16, 32) is cold.
    try testing.expect(sampleSliceCold(&cache, &rows, stride, nc, .{ 16, 32 }));

    // Insert all Table-0 rows for MB1 slice [16, 32) -> slice becomes warm.
    var mb1_ids: [16 * nc]u32 = undefined;
    var mb1_pos: [16 * nc]u32 = undefined;
    var payload: [16 * nc * 8]u8 = @splat(0x5a);
    for (0..16) |t| {
        for (0..nc) |c| {
            const idx = t * nc + c;
            mb1_ids[idx] = rows[((16 + t) * 2 + 0) * nc + c];
            mb1_pos[idx] = @intCast(idx);
        }
    }
    cache.insert(&mb1_ids, &mb1_pos, &payload, &.{});
    try testing.expect(!sampleSliceCold(&cache, &rows, stride, nc, .{ 16, 32 }));
    // MB0 slice [0, 16) was never inserted -> still cold.
    try testing.expect(sampleSliceCold(&cache, &rows, stride, nc, .{ 0, 16 }));
}

test "dsv41 engram: sliceQuarterIds + 4-quarter layer-major Prefetch matches monolithic Table.read bit-for-bit across TP ranks" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows_n: u64 = 256;
    const head_dim: u32 = 64;
    try writeTestEngramShard(io, td.dir, @intCast(rows_n), head_dim);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t1 = try openTable(a, dir, 1, rows_n, head_dim);
    defer t1.close();
    var t14 = try openTable(a, dir, 14, rows_n, head_dim);
    defer t14.close();
    const pool = try ReadPool.create(a);
    defer pool.destroy();
    t1.pool = pool;
    t14.pool = pool;
    const tables = [_]*const Table{ &t1, &t14 };

    // Uneven quarter layout analogous to 4876-tok pf4k (MB0 = 4+6 = 10, MB1 = 6+8 = 14, L = 24, TP=2).
    const L: usize = 24;
    const half: usize = 10;
    const ha: usize = 4;
    const hb: usize = 6;
    const q_off = [4]usize{ 0, ha, half, half + hb };
    const q_len = [4]usize{ ha, half - ha, hb, (L - half) - hb };
    const nc: usize = 4;
    const stride: usize = 2 * nc;
    var all_ids: [L * stride]u32 = undefined;
    for (&all_ids, 0..) |*v, i| v.* = @intCast((i * 19 + 5) % rows_n);

    for ([_]usize{ 0, 1 }) |rank| {
        var l0_sl: [4][2]usize = undefined;
        var local_len: [4]usize = undefined;
        for (0..4) |q| {
            local_len[q] = q_len[q] / 2;
            l0_sl[q] = .{ q_off[q] + rank * local_len[q], q_off[q] + (rank + 1) * local_len[q] };
        }
        const a_local = half / 2;
        const b_local = (L - half) / 2;
        const mb0_base = rank * a_local;
        const mb1_base = half + rank * b_local;
        const later_sl = [4][2]usize{
            .{ mb0_base, mb0_base + local_len[0] },
            .{ mb0_base + local_len[0], mb0_base + a_local },
            .{ mb1_base, mb1_base + local_len[2] },
            .{ mb1_base + local_len[2], mb1_base + b_local },
        };

        const packed_ids = try sliceQuarterIds(a, &all_ids, 2, nc, l0_sl, later_sl);
        defer a.free(packed_ids);

        var specs: [4]Prefetch.Spec = undefined;
        var at_tok: usize = 0;
        var off_u32: usize = 0;
        var max_len: usize = 0;
        for (0..4) |q| {
            const ql = local_len[q];
            specs[q] = .{ .at = at_tok, .len = ql, .ids = packed_ids[off_u32 .. off_u32 + ql * stride] };
            at_tok += ql;
            off_u32 += ql * stride;
            max_len = @max(max_len, ql);
        }
        const pf = try Prefetch.startLayerMajor(pool, a, &tables, &specs, nc, max_len, true);
        defer pf.finish();

        // Layer 0 (Table 0): each quarter matches its own per-quarter TP shard bit-for-bit.
        var at_q: usize = 0;
        for (0..4) |q| {
            const got = try pf.take(at_q, 0, 0);
            defer got.deinit(a);
            const sl = l0_sl[q];
            const n = (sl[1] - sl[0]) * nc;
            const want_ids = try a.alloc(u32, n);
            defer a.free(want_ids);
            for (sl[0]..sl[1], 0..) |tok, t| @memcpy(want_ids[t * nc ..][0..nc], all_ids[tok * stride ..][0..nc]);
            const want = try t1.read(a, want_ids);
            defer want.deinit(a);
            try testing.expectEqualSlices(u8, want.w, got.w);
            try testing.expectEqualSlices(u8, want.s, got.s);
            at_q += local_len[q];
        }

        // Layer 1 (Table 1 / L14): concatenating (Q0, Q1) and (Q2, Q3) matches contiguous MB0 / MB1 shards bit-for-bit.
        const mb_slices = [2][2]usize{ .{ mb0_base, mb0_base + a_local }, .{ mb1_base, mb1_base + b_local } };
        const pair_at = [2][2]usize{
            .{ 0, local_len[0] },
            .{ local_len[0] + local_len[1], local_len[0] + local_len[1] + local_len[2] },
        };
        for (0..2) |mb| {
            const r0 = try pf.take(pair_at[mb][0], 1, 0);
            defer r0.deinit(a);
            const r1 = try pf.take(pair_at[mb][1], 1, 0);
            defer r1.deinit(a);
            const sl = mb_slices[mb];
            const n = (sl[1] - sl[0]) * nc;
            const want_ids = try a.alloc(u32, n);
            defer a.free(want_ids);
            for (sl[0]..sl[1], 0..) |tok, t| @memcpy(want_ids[t * nc ..][0..nc], all_ids[tok * stride + nc ..][0..nc]);
            const want = try t14.read(a, want_ids);
            defer want.deinit(a);
            try testing.expectEqualSlices(u8, want.w[0..r0.w.len], r0.w);
            try testing.expectEqualSlices(u8, want.w[r0.w.len..], r1.w);
            try testing.expectEqualSlices(u8, want.s[0..r0.s.len], r0.s);
            try testing.expectEqualSlices(u8, want.s[r0.s.len..], r1.s);
        }
    }
}
