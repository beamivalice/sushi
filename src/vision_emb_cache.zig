//! Content-addressed host-RAM LRU cache for per-image vision encoder outputs.
//!
//! Keyed by a SHA-256 digest of either the raw encoded image payload + target patch grid (when
//! undecoded, skipping both decode and GPU vision encoding on a hit) or the decoded patch tensor
//! bytes + patch grid. Owned per `VisionEncoder` (so each loaded model and `vision_bf16` mode stays
//! strictly isolated and all host RAM is released on unload). Strictly accessed on the inference
//! thread inside `vision_queue.EncodeRun` and `VisionEncoder.deinit`.
//!
//! On Apple Silicon unified memory, cached host bytes count toward process footprint and are
//! accounted dynamically on `Line.parked_host` (`static_bill.parkedBytes`) so text-only workloads pay
//! 0 bytes while vision workloads stay bounded and evictable under admission or donor pressure.

const std = @import("std");

pub const Key = [32]u8;

const GiB: u64 = 1 << 30;
const MiB: u64 = 1 << 20;

/// Default per-model host-RAM budget for cached vision embeddings scaled by effective memory budget
/// (`@min(total_ram_bytes, model_mem_budget)`).
pub fn defaultBudgetBytes(effective_budget_bytes: u64) u64 {
    if (effective_budget_bytes >= 192 * GiB) return 512 * MiB;
    if (effective_budget_bytes >= 96 * GiB) return 256 * MiB;
    if (effective_budget_bytes >= 32 * GiB) return 128 * MiB;
    return 64 * MiB;
}

/// Effective per-model host-RAM budget for cached vision embeddings: 0 when vision is disabled;
/// otherwise scaled by `@min(total_ram_bytes, model_mem_budget_bytes)`.
pub fn budgetBytesFor(total_ram_bytes: u64, vision_enabled: bool, model_mem_budget_bytes: u64) u64 {
    if (!vision_enabled) return 0;
    const effective = if (model_mem_budget_bytes > 0 and total_ram_bytes > 0)
        @min(total_ram_bytes, model_mem_budget_bytes)
    else if (model_mem_budget_bytes > 0)
        model_mem_budget_bytes
    else
        total_ram_bytes;
    return defaultBudgetBytes(effective);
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

/// Digest of decoded patch pixels plus their image/grid dimensions, used as the prefix-cache media
/// identity so a cached encoded image can be keyed without decoding it again.
pub fn imageDigest(width: u32, height: u32, grid_h: u32, grid_w: u32, pixels: []const u8) u64 {
    var h = std.hash.Wyhash.init(0x696d616765);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, width)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, height)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, grid_h)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, grid_w)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, pixels.len)));
    h.update(pixels);
    return h.final();
}

pub const CachedImage = struct {
    bytes: []const u8,
    rows: u32,
    out_dim: u32,
    dtype_raw: u32,
    decoded_digest: ?u64 = null,
};

const Entry = struct {
    bytes: []u8,
    rows: u32,
    out_dim: u32,
    dtype_raw: u32,
    last_used: u64,
    decoded_digest: ?u64 = null,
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
        _ = self.clear();
        self.entries.deinit(self.allocator);
        self.entries = .{};
    }

    /// Frees all cached embeddings and returns exact host bytes freed.
    pub fn clear(self: *VisionEmbCache) u64 {
        const freed = self.total_bytes;
        var it = self.entries.valueIterator();
        while (it.next()) |e| self.allocator.free(e.bytes);
        self.entries.clearRetainingCapacity();
        self.total_bytes = 0;
        return freed;
    }

    /// Evicts least-recently-used entries until at least `target_free` bytes have been freed
    /// (or the cache is empty). Returns exact host bytes freed.
    pub fn evictBytes(self: *VisionEmbCache, target_free: u64) u64 {
        if (target_free == 0 or self.total_bytes == 0) return 0;
        const before = self.total_bytes;
        self.evictUntil(before -| target_free);
        return before -| self.total_bytes;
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
                .decoded_digest = e.decoded_digest,
            };
        }
        self.misses += 1;
        return null;
    }

    /// Decoded-pixel digest stored beside `key`, without touching LRU recency or hit/miss stats.
    pub fn decodedDigest(self: *const VisionEmbCache, key: Key) ?u64 {
        if (self.max_bytes == 0) return null;
        const e = self.entries.get(key) orelse return null;
        return e.decoded_digest;
    }

    /// Records the decoded-pixel digest for a live `key`; a no-op if the entry was skipped or evicted.
    pub fn setDecodedDigest(self: *VisionEmbCache, key: Key, digest: u64) void {
        if (self.max_bytes == 0) return;
        if (self.entries.getPtr(key)) |e| e.decoded_digest = digest;
    }

    /// Insert `owned_bytes` (allocated with `self.allocator`) under `key`.
    /// Takes ownership of `owned_bytes` on ALL paths (frees it if skipped, oversized, or OOM).
    pub fn putOwned(self: *VisionEmbCache, key: Key, rows: u32, out_dim: u32, dtype_raw: u32, owned_bytes: []u8) void {
        self.putOwnedWithCap(key, rows, out_dim, dtype_raw, owned_bytes, self.max_bytes);
    }

    /// Insert `owned_bytes` while capping final `total_bytes` to `@min(self.max_bytes, self.total_bytes +| extra_room)`.
    /// Evicts oldest entries first if needed to fit within the cap; skips insertion (freeing `owned_bytes` without
    /// evicting live entries) if `owned_bytes.len` exceeds the cap. Guarantees net growth `<= extra_room`.
    pub fn putOwnedWithinRoom(
        self: *VisionEmbCache,
        key: Key,
        rows: u32,
        out_dim: u32,
        dtype_raw: u32,
        owned_bytes: []u8,
        extra_room: u64,
    ) void {
        const cap = @min(self.max_bytes, self.total_bytes +| extra_room);
        self.putOwnedWithCap(key, rows, out_dim, dtype_raw, owned_bytes, cap);
    }

    fn putOwnedWithCap(
        self: *VisionEmbCache,
        key: Key,
        rows: u32,
        out_dim: u32,
        dtype_raw: u32,
        owned_bytes: []u8,
        cap_bytes: u64,
    ) void {
        const size: u64 = owned_bytes.len;
        const eff_cap = @min(self.max_bytes, cap_bytes);
        if (eff_cap == 0 or size == 0 or rows == 0 or out_dim == 0 or size > eff_cap) {
            self.allocator.free(owned_bytes);
            return;
        }
        if (self.entries.fetchRemove(key)) |removed| {
            self.total_bytes -|= removed.value.bytes.len;
            self.allocator.free(removed.value.bytes);
        }
        if (self.total_bytes +| size > eff_cap) {
            self.evictUntil(eff_cap -| size);
        }
        if (self.total_bytes +| size > eff_cap) {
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

    /// Copy `src_bytes` into owned host memory and insert under `key`, capped to `extra_room` net growth.
    pub fn putCopyWithinRoom(
        self: *VisionEmbCache,
        key: Key,
        rows: u32,
        out_dim: u32,
        dtype_raw: u32,
        src_bytes: []const u8,
        extra_room: u64,
    ) void {
        const cap = @min(self.max_bytes, self.total_bytes +| extra_room);
        if (cap == 0 or src_bytes.len == 0 or rows == 0 or out_dim == 0 or src_bytes.len > cap) return;
        const copy = self.allocator.dupe(u8, src_bytes) catch return;
        self.putOwnedWithCap(key, rows, out_dim, dtype_raw, copy, cap);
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

test "vision_emb_cache: zero budget is a no-op and defaultBudgetBytes scales with effective budget" {
    const t = std.testing;
    var off = VisionEmbCache.init(t.allocator, 0);
    defer off.deinit();
    const k = keyDecoded(4, 4, "px");
    off.putCopy(k, 1, 4, 1, "abcd");
    try t.expectEqual(@as(usize, 0), off.count());
    try t.expect(off.get(k) == null);

    try t.expectEqual(@as(u64, 64 * MiB), defaultBudgetBytes(16 * GiB));
    try t.expectEqual(@as(u64, 128 * MiB), defaultBudgetBytes(32 * GiB));
    try t.expectEqual(@as(u64, 128 * MiB), defaultBudgetBytes(64 * GiB));
    try t.expectEqual(@as(u64, 256 * MiB), defaultBudgetBytes(96 * GiB));
    try t.expectEqual(@as(u64, 256 * MiB), defaultBudgetBytes(128 * GiB));
    try t.expectEqual(@as(u64, 512 * MiB), defaultBudgetBytes(192 * GiB));
    try t.expectEqual(@as(u64, 512 * MiB), defaultBudgetBytes(256 * GiB));

    // budgetBytesFor: 0 when vision disabled, and clamped by @min(total_ram, model_mem_budget).
    try t.expectEqual(@as(u64, 0), budgetBytesFor(256 * GiB, false, 0));
    try t.expectEqual(@as(u64, 512 * MiB), budgetBytesFor(256 * GiB, true, 0));
    try t.expectEqual(@as(u64, 128 * MiB), budgetBytesFor(256 * GiB, true, 48 * GiB));
    try t.expectEqual(@as(u64, 64 * MiB), budgetBytesFor(256 * GiB, true, 24 * GiB));
    try t.expectEqual(@as(u64, 128 * MiB), budgetBytesFor(64 * GiB, true, 256 * GiB));
}

test "vision_emb_cache: clear, evictBytes, and putOwnedWithinRoom clamp growth to ledger room" {
    const t = std.testing;
    var cache = VisionEmbCache.init(t.allocator, 100);
    defer cache.deinit();

    const k1 = keyEncoded(8, 8, "a");
    const k2 = keyEncoded(8, 8, "b");
    const k3 = keyEncoded(8, 8, "c");
    const k4 = keyEncoded(8, 8, "d");

    cache.putCopy(k1, 1, 1, 1, "1111111111"); // 10 B
    cache.putCopy(k2, 1, 1, 1, "2222222222"); // 10 B
    cache.putCopy(k3, 1, 1, 1, "3333333333"); // 10 B (total 30 B)

    // Promote k1 so eviction order is k2, k3, k1.
    try t.expect(cache.get(k1) != null);

    // putOwnedWithinRoom with extra_room=5 and size=15: effective cap = 35 B; evicts k2 (10 B) so total = 35 B (+5 B <= room).
    const p4 = try t.allocator.dupe(u8, "444444444444444"); // 15 B
    cache.putOwnedWithinRoom(k4, 1, 1, 1, p4, 5);
    try t.expectEqual(@as(u64, 35), cache.total_bytes);
    try t.expect(cache.get(k2) == null);
    try t.expect(cache.get(k4) != null);

    // Oversized relative to total + room (40 B > 35 + 0): skipped without evicting live entries and owned slice freed.
    const too_big = try t.allocator.dupe(u8, "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"); // 40 B
    cache.putOwnedWithinRoom(keyEncoded(8, 8, "big"), 1, 1, 1, too_big, 0);
    try t.expectEqual(@as(u64, 35), cache.total_bytes);
    try t.expectEqual(@as(usize, 3), cache.count());

    // evictBytes frees LRU entries until >= target_free bytes are reclaimed.
    const freed_partial = cache.evictBytes(12);
    try t.expect(freed_partial >= 12);
    try t.expectEqual(@as(u64, 35) - freed_partial, cache.total_bytes);

    // clear drops everything and returns exact freed bytes.
    const remaining = cache.total_bytes;
    try t.expectEqual(remaining, cache.clear());
    try t.expectEqual(@as(u64, 0), cache.total_bytes);
    try t.expectEqual(@as(usize, 0), cache.count());
    try t.expectEqual(@as(u64, 0), cache.evictBytes(10));
}
