//! Content-addressed host-RAM LRU cache for per-image vision encoder outputs.
//!
//! Keyed by a SHA-256 digest of either the raw encoded image payload + target patch grid (when
//! undecoded, skipping both decode and GPU vision encoding on a hit) or the decoded patch tensor
//! bytes + patch grid. Owned per `VisionEncoder` (so each loaded model and `vision_bf16` mode stays
//! strictly isolated and all host RAM is released on unload). Strictly accessed on the inference
//! thread inside `vision_queue.EncodeRun` and `VisionEncoder.deinit`.
//!
//! Because entries live in plain host RAM rather than Metal wired memory, the cache has zero impact
//! on GPU wired ceilings, static-bill ledgers, or `ArenaHost` sizing.

const std = @import("std");

pub const Key = [32]u8;

const GiB: u64 = 1 << 30;
const MiB: u64 = 1 << 20;

/// Default per-model host-RAM budget for cached vision embeddings scaled by system RAM.
pub fn defaultBudgetBytes(total_ram_bytes: u64) u64 {
    if (total_ram_bytes >= 192 * GiB) return 1 * GiB;
    if (total_ram_bytes >= 96 * GiB) return 512 * MiB;
    if (total_ram_bytes >= 48 * GiB) return 256 * MiB;
    return 128 * MiB;
}

fn hashPayload(tag: u8, grid_h: u32, grid_w: u32, payload: []const u8) Key {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&.{tag});
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, grid_h)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, grid_w)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, payload.len)));
    h.update(payload);
    return h.finalResult();
}

/// Content key for already-decoded float32 patch bytes and target grid dimensions.
pub fn keyDecoded(grid_h: u32, grid_w: u32, pixels: []const u8) Key {
    return hashPayload(0, grid_h, grid_w, pixels);
}

/// Content key for undecoded image file bytes (PNG/JPEG/WebP/etc.) and planned grid dimensions.
pub fn keyEncoded(grid_h: u32, grid_w: u32, raw_bytes: []const u8) Key {
    return hashPayload(1, grid_h, grid_w, raw_bytes);
}

pub const CachedImage = struct {
    bytes: []const u8,
    rows: u32,
    out_dim: u32,
    dtype_raw: u32,
};

const Entry = struct {
    bytes: []u8,
    rows: u32,
    out_dim: u32,
    dtype_raw: u32,
    last_used: u64,
};

pub const VisionEmbCache = struct {
    allocator: std.mem.Allocator = std.heap.c_allocator,
    entries: std.AutoHashMapUnmanaged(Key, Entry) = .{},
    total_bytes: u64 = 0,
    max_bytes: u64 = 0,
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, max_bytes: u64) VisionEmbCache {
        return .{
            .allocator = allocator,
            .max_bytes = max_bytes,
        };
    }

    pub fn deinit(self: *VisionEmbCache) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| self.allocator.free(e.bytes);
        self.entries.deinit(self.allocator);
        self.entries = .{};
        self.total_bytes = 0;
    }

    pub fn count(self: *const VisionEmbCache) usize {
        return self.entries.count();
    }

    pub fn contains(self: *const VisionEmbCache, key: Key) bool {
        return self.max_bytes > 0 and self.entries.contains(key);
    }

    /// Look up cached encoded rows for `key`, bumping LRU recency on hit.
    /// Returned slice is valid until the next mutating `put`/`deinit` call on this cache.
    pub fn get(self: *VisionEmbCache, key: Key) ?CachedImage {
        if (self.max_bytes == 0) return null;
        if (self.entries.getPtr(key)) |e| {
            self.clock += 1;
            e.last_used = self.clock;
            self.hits += 1;
            return .{
                .bytes = e.bytes,
                .rows = e.rows,
                .out_dim = e.out_dim,
                .dtype_raw = e.dtype_raw,
            };
        }
        self.misses += 1;
        return null;
    }

    /// Insert `owned_bytes` (allocated with `self.allocator`) under `key`.
    /// Takes ownership of `owned_bytes` on ALL paths (frees it if skipped, oversized, or OOM).
    pub fn putOwned(self: *VisionEmbCache, key: Key, rows: u32, out_dim: u32, dtype_raw: u32, owned_bytes: []u8) void {
        const size: u64 = owned_bytes.len;
        if (self.max_bytes == 0 or size == 0 or rows == 0 or out_dim == 0 or size > self.max_bytes) {
            self.allocator.free(owned_bytes);
            return;
        }
        if (self.entries.fetchRemove(key)) |removed| {
            self.total_bytes -|= removed.value.bytes.len;
            self.allocator.free(removed.value.bytes);
        }
        if (self.total_bytes +| size > self.max_bytes) {
            self.evictUntil(self.max_bytes -| size);
        }
        if (self.total_bytes +| size > self.max_bytes) {
            self.allocator.free(owned_bytes);
            return;
        }
        self.clock += 1;
        self.entries.put(self.allocator, key, .{
            .bytes = owned_bytes,
            .rows = rows,
            .out_dim = out_dim,
            .dtype_raw = dtype_raw,
            .last_used = self.clock,
        }) catch {
            self.allocator.free(owned_bytes);
            return;
        };
        self.total_bytes += size;
    }

    /// Copy `src_bytes` into owned host memory and insert under `key`.
    pub fn putCopy(self: *VisionEmbCache, key: Key, rows: u32, out_dim: u32, dtype_raw: u32, src_bytes: []const u8) void {
        if (self.max_bytes == 0 or src_bytes.len == 0 or rows == 0 or out_dim == 0 or src_bytes.len > self.max_bytes) return;
        const copy = self.allocator.dupe(u8, src_bytes) catch return;
        self.putOwned(key, rows, out_dim, dtype_raw, copy);
    }

    fn evictUntil(self: *VisionEmbCache, target_bytes: u64) void {
        while (self.total_bytes > target_bytes) {
            var victim_key: ?Key = null;
            var oldest_used: u64 = std.math.maxInt(u64);
            var it = self.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.last_used < oldest_used) {
                    oldest_used = kv.value_ptr.last_used;
                    victim_key = kv.key_ptr.*;
                }
            }
            const vk = victim_key orelse break;
            if (self.entries.fetchRemove(vk)) |removed| {
                self.total_bytes -|= removed.value.bytes.len;
                self.allocator.free(removed.value.bytes);
            } else break;
        }
    }
};

test "vision_emb_cache: key separation across tag, grid dims, and payload" {
    const t = std.testing;
    const raw = "fake-png-bytes";
    const k_enc = keyEncoded(16, 16, raw);
    const k_dec = keyDecoded(16, 16, raw);
    try t.expect(!std.mem.eql(u8, &k_enc, &k_dec));
    try t.expect(!std.mem.eql(u8, &k_enc, &keyEncoded(16, 32, raw)));
    try t.expect(!std.mem.eql(u8, &k_enc, &keyEncoded(32, 16, raw)));
    try t.expect(!std.mem.eql(u8, &k_enc, &keyEncoded(16, 16, "fake-png-bytez")));
    try t.expectEqualSlices(u8, &k_enc, &keyEncoded(16, 16, raw));
}

test "vision_emb_cache: LRU eviction, hit promotion, overwrite accounting, and oversized skip" {
    const t = std.testing;
    var cache = VisionEmbCache.init(t.allocator, 24);
    defer cache.deinit();

    const k1 = keyEncoded(8, 8, "img1");
    const k2 = keyEncoded(8, 8, "img2");
    const k3 = keyEncoded(8, 8, "img3");
    const k_big = keyEncoded(8, 8, "big");

    cache.putCopy(k1, 2, 2, 1, "1111111111"); // 10 B
    cache.putCopy(k2, 2, 2, 1, "2222222222"); // 10 B (total 20 B)
    try t.expectEqual(@as(usize, 2), cache.count());
    try t.expectEqual(@as(u64, 20), cache.total_bytes);

    // Promote k1 via hit so k2 becomes the LRU victim.
    const h1 = cache.get(k1).?;
    try t.expectEqualStrings("1111111111", h1.bytes);
    try t.expectEqual(@as(u64, 1), cache.hits);

    // Oversized entry (> 24 B) is skipped WITHOUT evicting live entries.
    cache.putCopy(k_big, 4, 4, 1, "xxxxxxxxxxxxxxxxxxxxxxxxx"); // 25 B
    try t.expectEqual(@as(usize, 2), cache.count());
    try t.expectEqual(@as(u64, 20), cache.total_bytes);

    // Inserting k3 (10 B) evicts k2 (LRU) while keeping k1.
    cache.putCopy(k3, 2, 2, 1, "3333333333");
    try t.expectEqual(@as(usize, 2), cache.count());
    try t.expectEqual(@as(u64, 20), cache.total_bytes);
    try t.expect(cache.get(k2) == null);
    try t.expectEqualStrings("1111111111", cache.get(k1).?.bytes);
    try t.expectEqualStrings("3333333333", cache.get(k3).?.bytes);

    // Overwriting k1 with a larger payload (18 B) evicts k3 cleanly without leaking.
    cache.putCopy(k1, 3, 3, 2, "AAAAAAAAAAAAAAAAAA"); // 18 B
    try t.expectEqual(@as(usize, 1), cache.count());
    try t.expectEqual(@as(u64, 18), cache.total_bytes);
    const h1b = cache.get(k1).?;
    try t.expectEqual(@as(u32, 3), h1b.rows);
    try t.expectEqual(@as(u32, 2), h1b.dtype_raw);
    try t.expectEqualStrings("AAAAAAAAAAAAAAAAAA", h1b.bytes);
}

test "vision_emb_cache: zero budget is a no-op and defaultBudgetBytes scales with system RAM" {
    const t = std.testing;
    var off = VisionEmbCache.init(t.allocator, 0);
    defer off.deinit();
    const k = keyDecoded(4, 4, "px");
    off.putCopy(k, 1, 4, 1, "abcd");
    try t.expectEqual(@as(usize, 0), off.count());
    try t.expect(off.get(k) == null);

    try t.expectEqual(@as(u64, 128 * MiB), defaultBudgetBytes(32 * GiB));
    try t.expectEqual(@as(u64, 256 * MiB), defaultBudgetBytes(64 * GiB));
    try t.expectEqual(@as(u64, 512 * MiB), defaultBudgetBytes(128 * GiB));
    try t.expectEqual(@as(u64, 1 * GiB), defaultBudgetBytes(256 * GiB));
}
