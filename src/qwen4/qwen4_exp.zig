//! Qwen3.8-Flash-Next (`model_type` qwen4_exp) host-side pieces: the hashed
//! n-gram embedding (PLE) id math and the direct-I/O quantized/BF16 n-gram table.
//!
//! The 51B-parameter table (320M rows x 160) is never uploaded to the GPU: on
//! tight-RAM hosts a token touches 16 rows via `engram_store.openUncachedFd`
//! (`F_NOCACHE=1`, `F_RDAHEAD=0`), `engram_store.BatchPool`, and a headroom-tiered
//! scan-resistant `engram_store.RowCache` (0 on <32 GiB); on ample-RAM hosts
//! (`free > table + 32 GiB`), gathers ride a 100% reclaimable read-only shared
//! `mmap` over the OS page cache (0 GPU wired bytes, 0 `RowCache` bytes). Only
//! the `[T, 2560]` result is sent to the GPU.
//! Format: `ngram_table.bin` is a safetensors-format file holding one merged
//! table, written by sashimi: affine at `bits` 2..8 (`weight` U32 [R, dim*bits/32],
//! `scales`/`biases` BF16 [R, dim/gs]) or, at `bits` 16, one raw `weight` BF16
//! [R, dim] region.

const std = @import("std");
const builtin = @import("builtin");
const engram_store = @import("../engram_store_types.zig");
const ngram_header = @import("../ngram_header.zig");
const ngram_store = @import("../ngram_store.zig");
const log = @import("../log.zig");
const qwen4_common = @import("qwen4_common.zig");
const model_mod = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const status_mod = @import("../status.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;
const MAX_HEADER_BYTES: u64 = ngram_header.MAX_HEADER_BYTES;

fn splitmix64(v0: u64) u64 {
    var v = v0 +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    var d: u64 = 3;
    while (d <= v / d) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u32) u64 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return p;
}

/// Config-driven bounds; `qwen4_config.validateQwen4Config` refuses a checkpoint past them at load.
pub const MAX_HEADS = 32;
pub const MAX_NGRAM_SIZE = 8;
pub const MAX_NGRAM_VOCAB_BASE: u64 = 1 << 30;

/// Everything `Qwen4ExpTextNGramEmbedding.__init__` derives from the config.
pub const NgramHash = struct {
    ngram_size: u32,
    heads_per_ngram: u32,
    n_heads: u32,
    eos: u32,
    multipliers: [8]i64,
    vocab: [MAX_HEADS]i64,
    offsets: [MAX_HEADS]i64,
    total_rows: u64,

    /// `ple_layer_index` is the PLE's ordinal among the config's injection points (0 for the
    /// one we support). Fallible: every bound writes a fixed array.
    pub fn init(unigram_vocab: u32, ngram_size: u32, heads_per_ngram: u32, vocab_base: u64, divisor: u64, seed: u64, ple_layer_index: u32, eos: u32) !NgramHash {
        if (ngram_size < 2 or ngram_size > MAX_NGRAM_SIZE) return error.InvalidQwen4NgramSize;
        if (heads_per_ngram == 0 or heads_per_ngram > MAX_HEADS / (ngram_size - 1)) {
            return error.InvalidQwen4NgramHeads;
        }
        if (divisor == 0 or vocab_base < 2 or vocab_base > MAX_NGRAM_VOCAB_BASE) return error.InvalidQwen4NgramVocab;
        var h: NgramHash = .{
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .n_heads = (ngram_size - 1) * heads_per_ngram,
            .eos = eos,
            .multipliers = @splat(0),
            .vocab = @splat(0),
            .offsets = @splat(0),
            .total_rows = 0,
        };
        const max_long: u64 = (1 << 63) - 1;
        const half_bound: u64 = @max(1, (max_long / @max(unigram_vocab, 1)) / 2);
        const base_seed: u64 = seed +% PRIME_1 *% ple_layer_index;
        for (0..ngram_size) |i| {
            const v = base_seed +% SPLITMIX_GAMMA *% (@as(u64, i) + 1);
            h.multipliers[i] = @intCast(2 * (splitmix64(v) % half_bound) + 1);
        }
        var total: u64 = 0;
        for (0..h.n_heads) |i| {
            const global = ple_layer_index * h.n_heads + @as(u32, @intCast(i));
            const size = nthPrimeAfter(vocab_base - 1, global + 1);
            h.vocab[i] = std.math.cast(i64, size) orelse return error.InvalidQwen4NgramVocab;
            h.offsets[i] = std.math.cast(i64, total) orelse return error.InvalidQwen4NgramVocab;
            total = std.math.add(u64, total, size) catch return error.InvalidQwen4NgramVocab;
        }
        const rem = total % divisor;
        h.total_rows = if (rem == 0) total else std.math.add(u64, total, divisor - rem) catch return error.InvalidQwen4NgramVocab;
        if (h.total_rows > std.math.maxInt(i64)) return error.InvalidQwen4NgramVocab;
        return h;
    }

    /// Row ids for `ids`, given the (ngram_size-1) tokens that precede them
    /// (`eos` for a fresh sequence). `out` is `[ids.len][n_heads]` row-major.
    /// Mirrors `_shift_right_ignore_eos` + the mixed-id hash: a shifted token
    /// is `eos` when the shift crosses the most recent eos before it.
    pub fn rowIds(self: *const NgramHash, prev: []const u32, ids: []const u32, out: []i64) void {
        const ctx: usize = self.ngram_size - 1;
        std.debug.assert(prev.len == ctx and out.len == ids.len * self.n_heads);
        var last_eos: i64 = -1;
        var t: usize = 0;
        while (t < ctx + ids.len) : (t += 1) {
            const tok = tokAt(prev, ids, t);
            if (t >= ctx) {
                const seg_pos: i64 = @as(i64, @intCast(t)) - (last_eos + 1);
                var mixed: i64 = @as(i64, tok) *% self.multipliers[0];
                const row = out[(t - ctx) * self.n_heads ..][0..self.n_heads];
                var n: usize = 2;
                var pos: usize = 1;
                while (n <= self.ngram_size) : (n += 1) {
                    while (pos < n) : (pos += 1) {
                        const shifted: u32 = if (seg_pos >= @as(i64, @intCast(pos)) and t >= pos) tokAt(prev, ids, t - pos) else self.eos;
                        mixed ^= @as(i64, shifted) *% self.multipliers[pos];
                    }
                    const h0 = (n - 2) * self.heads_per_ngram;
                    for (h0..h0 + self.heads_per_ngram) |h| {
                        row[h] = @mod(mixed, self.vocab[h]) + self.offsets[h];
                    }
                }
            }
            if (tok == self.eos) last_eos = @intCast(t);
        }
    }

    fn tokAt(prev: []const u32, ids: []const u32, i: usize) u32 {
        return if (i < prev.len) prev[i] else ids[i - prev.len];
    }
};

fn asGb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1073741824.0;
}

/// Unified scan-resistant 8-way LRU + 2-hit doorkeeper row cache (`EngramStore.RowCache`),
/// unconditionally paired with direct `F_NOCACHE=1` I/O on `>= 32 GiB` hosts.
pub const NgramRowCache = engram_store.RowCache;

pub const NgramTable = struct {
    /// Optional in-memory backing bytes for synthetic unit-test fixtures (`fd < 0`).
    /// Opened tables read via read-only shared `mmap` when `page_cache` holds,
    /// or `F_NOCACHE=1` `pread` + `RowCache` otherwise.
    inline_bytes: []const u8 = &.{},
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    w_off: u64,
    s_off: u64,
    b_off: u64,
    wcols: u32,
    scols: u32,
    /// Direct `F_NOCACHE=1` + `F_RDAHEAD=0` descriptor for `ngram_table.bin` (`-1` for sharded BF16 / test fixtures).
    fd: std.c.fd_t = -1,
    /// Persistent worker pool handle for direct `pread` batches.
    pool: ?*engram_store.BatchPool = null,
    /// Optional single-slot async row-warming coordinator for overlapping `t1` + lookup
    /// PLE reads behind GPU `mtp_draft`. Allocated alongside `pool`, drained/freed in `close()`.
    warm_rows: ?*WarmRowsSlot = null,
    bf16: ?ngram_store.Bf16NgramStore = null,
    /// Compact headroom-gated RAM row cache paired with unconditional `F_NOCACHE=1` I/O
    /// (avoiding repeated 3-pread quantized lookups and uncached NVMe hits).
    row_cache: ?*NgramRowCache = null,
    /// This table's gathers ride the OS page cache: the descriptor carries no `F_NOCACHE`
    /// because the host had room for the table plus `WARM_HEADROOM_BYTES` at open.
    page_cache: bool = false,
    /// Read-only shared whole-file `mmap` of the single-file descriptor when `page_cache`
    /// holds (0 GPU wired bytes, 100% reclaimable). `null` => gathers use `pread`.
    mapped: ?MappedSlice = null,
    /// Per-distinct-file read-only mappings for the sharded BF16 arm, indexed like
    /// `bf16.files` (all-or-nothing: non-null guarantees every shard file is mapped).
    shard_mapped: ?[]MappedSlice = null,
    shard_map_allocator: ?std.mem.Allocator = null,
    /// Remembered allocator and resolved row cap so `disablePageCache` (e.g. `enforcePageCacheHeadroom`)
    /// can restore the headroom-gated `RowCache` when downgrading from `mmap` back to `F_NOCACHE=1`.
    row_cache_allocator: ?std.mem.Allocator = null,
    row_cache_cap_rows: u64 = 0,
    /// The background page-cache warm: the whole table read once through the kept fds so
    /// the first prompt's gathers hit resident pages instead of faulting them off the SSD.
    warm_thread: ?std.Thread = null,
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Page-aligned read-only mapping slice returned by `std.posix.mmap`.
    pub const MappedSlice = []align(std.heap.page_size_min) const u8;

    /// Read-only `mmap` is available on macOS and Linux; elsewhere gathers stay on `pread`.
    pub const mmap_supported = builtin.os.tag == .macos or builtin.os.tag == .linux;

    fn tryMmap(fd: std.c.fd_t, file_len: u64) ?MappedSlice {
        if (!mmap_supported) return null;
        if (file_len == 0 or fd < 0) return null;
        const len = std.math.cast(usize, file_len) orelse return null;
        return std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch null;
    }

    fn fileLenOf(fd: std.c.fd_t) ?u64 {
        if (fd < 0) return null;
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size <= 0) return null;
        return @intCast(st.size);
    }

    /// Whole-file read-only map (single file), all-or-nothing; failure keeps `pread`.
    fn tryMapSingle(self: *NgramTable) void {
        if (self.mapped != null or self.fd < 0) return;
        self.mapped = tryMmap(self.fd, fileLenOf(self.fd) orelse return);
    }

    /// Per-file maps for the BF16 arm. All-or-nothing: any failure (or zero-length
    /// file) unmaps everything mapped so far and leaves `shard_mapped == null` (`pread`).
    fn tryMapShards(self: *NgramTable, gpa: std.mem.Allocator) void {
        if (!mmap_supported) return;
        if (self.shard_mapped != null) return;
        const store = &(self.bf16 orelse return);
        if (store.files.len == 0) return;
        const arr = gpa.alloc(MappedSlice, store.files.len) catch return;
        var mapped_n: usize = 0;
        var ok = false;
        defer if (!ok) {
            for (arr[0..mapped_n]) |m| std.posix.munmap(m);
            gpa.free(arr);
        };
        for (store.files, 0..) |file, i| {
            const len = fileLenOf(file.fd) orelse return;
            arr[i] = tryMmap(file.fd, len) orelse return;
            mapped_n = i + 1;
        }
        ok = true;
        self.shard_mapped = arr;
        self.shard_map_allocator = gpa;
    }

    /// Stops any running warm thread (which may `madvise` the mappings), unmaps
    /// every mapping (single + sharded), and clears the pointers/array.
    pub fn unmapAll(self: *NgramTable) void {
        self.stopWarm();
        if (self.mapped) |m| {
            std.posix.munmap(m);
            self.mapped = null;
        }
        if (self.shard_mapped) |arr| {
            for (arr) |m| std.posix.munmap(m);
            if (self.shard_map_allocator) |gpa| gpa.free(arr);
            self.shard_mapped = null;
            self.shard_map_allocator = null;
        }
    }

    /// True when a read-only mapping covers this table (single or every shard file).
    pub inline fn isMapped(self: *const NgramTable) bool {
        return if (self.bf16 != null) self.shard_mapped != null else self.mapped != null;
    }

    /// True when PLE rows are already resident in process RAM (`inline_bytes` test fixture or `mmap`),
    /// so there are no SSD `pread`s to warm asynchronously or overlap behind a Layer-0 handover.
    pub inline fn isRamBacked(self: *const NgramTable) bool {
        return self.inline_bytes.len > 0 or self.isMapped();
    }

    /// Switches an eligible table onto the zero-syscall mapped arm. Maps first and
    /// only evicts an existing RAM `RowCache` once the mapping succeeds, so a failed
    /// `mmap` degrades cleanly to `pread` + `RowCache`. No-op unless `page_cache` holds.
    pub fn enableMappedArm(self: *NgramTable, gpa: std.mem.Allocator) void {
        if (!self.page_cache or !mmap_supported) return;
        if (self.bf16 != null) {
            self.tryMapShards(gpa);
        } else {
            self.tryMapSingle();
        }
        if (self.isMapped()) {
            self.drainWarmRows();
            if (self.row_cache) |c| {
                // Mapped gathers never consult the RowCache; holding both wastes live RAM.
                c.destroy();
                self.row_cache = null;
            }
        }
    }

    pub fn empty() NgramTable {
        return .{
            .rows = 0,
            .dim = 0,
            .bits = 0,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
        };
    }

    pub fn open(path: []const u8) !NgramTable {
        return openWithRamBytes(path, status_mod.getTotalMemBytes());
    }

    pub fn openWithRamBytes(path: []const u8, ram_bytes: u64) !NgramTable {
        return openWithCap(path, ram_bytes, .{ .rows = effectiveNgramRowCacheCapRows(ram_bytes) });
    }

    pub fn headerRowBytes(path: []const u8) !usize {
        const header = try openHeader(path, false);
        defer _ = std.c.close(header.table.fd);
        return header.table.rowBytes();
    }

    fn openHeader(path: []const u8, warn: bool) !struct { table: NgramTable, size: u64 } {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= pbuf.len) return error.NameTooLong;
        @memcpy(pbuf[0..path.len], path);
        pbuf[path.len] = 0;
        const fd = try engram_store.openUncachedFd(pbuf[0..path.len :0]);
        errdefer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        if (st.size < 8) return error.NgramTableTruncated;
        const size: u64 = @intCast(st.size);
        var hlen_buf: [8]u8 = undefined;
        if (!engram_store.preadExact(fd, &hlen_buf, 0)) return error.NgramTableTruncated;
        const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
        if (hlen_u64 == 0 or hlen_u64 > size - 8 or hlen_u64 > MAX_HEADER_BYTES) return error.NgramTableTruncated;
        const hlen: usize = @intCast(hlen_u64);
        const header = try std.heap.page_allocator.alloc(u8, hlen);
        defer std.heap.page_allocator.free(header);
        if (!engram_store.preadExact(fd, header, 8)) return error.NgramTableTruncated;
        var t = try parseHeader(size, header, 8 + hlen_u64, warn);
        t.fd = fd;
        return .{ .table = t, .size = size };
    }

    pub const CacheLimit = struct {
        rows: u64,
        bytes: u64 = std.math.maxInt(u64),

        // The table may have changed since discovery. Keep any later mmap downgrade within admission too.
        fn cap(self: CacheLimit, table: *const NgramTable) u64 {
            const width = table.rowBytes();
            if (width > engram_store.BatchPool.ROW_BUF) return 0;
            const rows = @min(self.rows, table.rows);
            return if (NgramRowCache.bytesFor(rows, @intCast(width), 0) <= self.bytes) rows else 0;
        }
    };

    pub fn openWithCap(path: []const u8, ram_bytes: u64, limit: CacheLimit) !NgramTable {
        const header = try openHeader(path, true);
        var t = header.table;
        const size = header.size;
        const fd = t.fd;
        log.info("[qwen4] ngram table: {d} rows x {d} at {d} bits ({d:.1} GB)\n", .{ t.rows, t.dim, t.bits, asGb(size) });
        // A host with room to spare keeps the table in the OS page cache instead of bypassing it.
        const free = @min(status_mod.getAvailableMemBytes(), ram_bytes);
        if (pageCacheEligibleWithEnv(free, size, page_cache_override orelse envPageCacheOverride())) {
            // The n-gram arm bypasses the page cache only to protect RAM; with room to spare
            // the OS keeps the table resident and the gathers hit memory instead of the SSD.
            engram_store.setFdNoCache(fd, false);
            t.page_cache = true;
            log.info("[qwen4] ngram table: {d:.1} GB fits free RAM plus {d:.0} GB headroom, so the OS page cache keeps it (no F_NOCACHE)\n", .{ asGb(size), asGb(WARM_HEADROOM_BYTES) });
        }
        t.pool = engram_store.BatchPool.create(std.heap.page_allocator) catch null;
        if (t.pool != null) t.warm_rows = WarmRowsSlot.create(std.heap.c_allocator) catch null;
        t.row_cache_allocator = std.heap.page_allocator;
        t.row_cache_cap_rows = limit.cap(&t);
        if (t.page_cache) t.enableMappedArm(std.heap.page_allocator);
        if (!t.isMapped()) {
            _ = t.enableRowCache(std.heap.page_allocator, t.row_cache_cap_rows);
        }
        return t;
    }

    pub fn openBf16(allocator: std.mem.Allocator, model_dir: []const u8) !NgramTable {
        return openBf16WithRamBytes(allocator, model_dir, status_mod.getTotalMemBytes());
    }

    pub fn openBf16WithRamBytes(allocator: std.mem.Allocator, model_dir: []const u8, ram_bytes: u64) !NgramTable {
        return openBf16WithCap(allocator, model_dir, ram_bytes, .{ .rows = effectiveNgramRowCacheCapRows(ram_bytes) });
    }

    pub fn openBf16WithCap(allocator: std.mem.Allocator, model_dir: []const u8, ram_bytes: u64, limit: CacheLimit) !NgramTable {
        const store = try ngram_store.Bf16NgramStore.open(allocator, model_dir);
        var table = NgramTable{
            .rows = store.rows,
            .dim = store.dim,
            .bits = 16,
            .group_size = 0,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
            .bf16 = store,
        };
        log.info("[qwen4] ngram table (bf16 safetensors): {d} rows x {d} across {d} shards ({d:.1} GB)\n", .{ table.rows, table.dim, store.shards.len, asGb(store.totalBytes()) });
        // Same budget guard as the quantized arm: keep the shards in the page cache only when RAM is ample.
        const free = @min(status_mod.getAvailableMemBytes(), ram_bytes);
        if (pageCacheEligibleWithEnv(free, store.totalBytes(), page_cache_override orelse envPageCacheOverride())) {
            for (store.files) |file| engram_store.setFdNoCache(file.fd, false);
            table.page_cache = true;
            log.info("[qwen4] ngram shards: {d:.1} GB fits free RAM plus {d:.0} GB headroom, so the OS page cache keeps them (no F_NOCACHE)\n", .{ asGb(store.totalBytes()), asGb(WARM_HEADROOM_BYTES) });
        }
        table.pool = engram_store.BatchPool.create(allocator) catch null;
        if (table.pool != null) table.warm_rows = WarmRowsSlot.create(allocator) catch null;
        table.row_cache_allocator = allocator;
        table.row_cache_cap_rows = limit.cap(&table);
        if (table.page_cache) table.enableMappedArm(allocator);
        if (!table.isMapped()) {
            _ = table.enableRowCache(allocator, table.row_cache_cap_rows);
        }
        return table;
    }

    /// Allocates (or replaces) the table's scan-resistant RAM `EngramStore.RowCache` capped at `cap_rows` rows.
    /// Returns true if a cache was created; false if disabled, too small (< 8 rows), oversized row, or OOM.
    pub fn enableRowCache(self: *NgramTable, gpa: std.mem.Allocator, cap_rows: u64) bool {
        self.drainWarmRows();
        if (self.row_cache) |old| {
            old.destroy();
            self.row_cache = null;
        }
        const rb = self.rowBytes();
        if (cap_rows == 0 or rb == 0 or rb > engram_store.BatchPool.ROW_BUF) return false;
        const rows = @min(cap_rows, self.rows);
        const wl: u32 = @intCast(rb);
        if (NgramRowCache.bytesFor(rows, wl, 0) == 0) return false;
        self.row_cache = NgramRowCache.create(gpa, rows, wl, 0) catch return false;
        return true;
    }

    /// Actual host RAM bytes currently allocated by this table's `NgramRowCache` (0 when mmap-only or disabled).
    pub fn hostBytes(self: *const NgramTable) u64 {
        if (self.isMapped()) return 0;
        const rc = self.row_cache orelse return 0;
        return NgramRowCache.bytesFor(rc.keys.len, rc.wl, rc.sl);
    }

    /// Widths `mx.quantize` packs and `dequantRow` unpacks.
    fn bitsSupported(bits: u32) bool {
        return ngram_header.bitsSupported(bits);
    }

    /// Absent `format` stamp is accepted once, loudly; a different format is a refusal.
    var stamp_warned: bool = false;

    fn parse(file_size: u64, header: []const u8, data_off: u64) !NgramTable {
        return parseHeader(file_size, header, data_off, true);
    }

    fn parseHeader(file_size: u64, header: []const u8, data_off: u64, warn: bool) !NgramTable {
        const p = try ngram_header.parse(std.heap.page_allocator, file_size, header, data_off);
        if (!p.has_format_stamp and warn and !stamp_warned) {
            stamp_warned = true;
            log.info("[qwen4] ngram table has no \"format\" stamp (written before the converter added it); accepting\n", .{});
        }
        return .{
            .rows = p.rows,
            .dim = p.dim,
            .bits = p.bits,
            .group_size = p.group_size,
            .w_off = p.w_off,
            .s_off = p.s_off,
            .b_off = p.b_off,
            .wcols = p.wcols,
            .scols = p.scols,
        };
    }

    pub fn close(self: *NgramTable) void {
        self.stopWarm();
        self.drainWarmRows();
        self.unmapAll();
        if (self.warm_rows) |w| w.destroy();
        self.warm_rows = null;
        if (self.pool) |p| p.destroy();
        self.pool = null;
        if (self.row_cache) |c| c.destroy();
        self.row_cache = null;
        self.row_cache_allocator = null;
        self.row_cache_cap_rows = 0;
        if (self.bf16) |*store| {
            store.deinit();
            self.bf16 = null;
            self.page_cache = false;
            return;
        }
        if (self.fd >= 0) _ = std.c.close(self.fd);
        self.fd = -1;
        self.inline_bytes = &.{};
        self.page_cache = false;
    }

    /// Headroom the page-cache warm insists on beyond the table itself, so a warm pass never
    /// pushes a machine toward swap: the table must fit with 32 GiB to spare.
    pub const WARM_HEADROOM_BYTES: u64 = 32 << 30;

    /// `QWEN4_NGRAM_WARM` overrides the page-cache arm: `0` disables it, `1` forces it (tests).
    pub var page_cache_override: ?bool = null;

    fn envPageCacheOverride() ?bool {
        const raw = std.c.getenv("QWEN4_NGRAM_WARM") orelse return null;
        const v = std.mem.span(raw);
        if (v.len == 0) return null;
        if (std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off")) return false;
        return true;
    }

    /// Pure budget guard: a table may live in the OS page cache only when the host has the whole
    /// table plus `WARM_HEADROOM_BYTES` free. Small-RAM Macs answer `false`, so nothing warms.
    pub fn pageCacheEligible(free_bytes: u64, table_bytes: u64) bool {
        return pageCacheEligibleWithEnv(free_bytes, table_bytes, page_cache_override);
    }

    /// The guard with its override made explicit, so tests never touch the process environment.
    pub fn pageCacheEligibleWithEnv(free_bytes: u64, table_bytes: u64, override: ?bool) bool {
        if (table_bytes == 0) return false;
        if (override) |force| return force;
        return free_bytes > table_bytes +| WARM_HEADROOM_BYTES;
    }

    /// Re-enables `F_NOCACHE=1` on the open descriptor(s), unmaps the read-only
    /// mappings, disables page-cache warming, and restores the headroom-gated
    /// `RowCache` if the mapped arm had suppressed it. Afterwards gathers fall
    /// back to `pread` (and the `BatchPool`) with bit-identical output.
    pub fn disablePageCache(self: *NgramTable) void {
        self.stopWarm();
        self.drainWarmRows();
        const was_mapped = self.isMapped();
        self.unmapAll();
        if (self.bf16) |*store| {
            for (store.files) |file| engram_store.setFdNoCache(file.fd, true);
        } else if (self.fd >= 0) {
            engram_store.setFdNoCache(self.fd, true);
        }
        self.page_cache = false;
        if (was_mapped and self.row_cache == null) {
            if (self.row_cache_allocator) |gpa| {
                _ = self.enableRowCache(gpa, self.row_cache_cap_rows);
            }
        }
    }

    /// Re-checks page-cache eligibility once subsequent allocations (e.g., streamed expert slabs)
    /// are planned: if `@min(free, ram_bytes) -| upcoming` no longer covers the table plus
    /// headroom, re-enables `F_NOCACHE=1` so tight-RAM streamed hosts never warm into swap.
    pub fn enforcePageCacheHeadroom(self: *NgramTable, upcoming_bytes: u64, ram_bytes: u64) void {
        if (!self.page_cache) return;
        const budget_free = @min(status_mod.getAvailableMemBytes(), ram_bytes) -| upcoming_bytes;
        if (pageCacheEligibleWithEnv(budget_free, self.tableBytes(), page_cache_override orelse envPageCacheOverride())) return;
        self.disablePageCache();
    }

    /// Reads the whole table once, in the background, so the first long prompt's gathers hit
    /// resident pages instead of faulting them in off the SSD one row at a time.
    pub fn startWarm(self: *NgramTable) void {
        if (self.warm_thread != null) return;
        const total = self.tableBytes();
        if (total == 0) return;
        if (!self.page_cache) {
            log.info("[qwen4] ngram table warm: skipped, {d:.1} GB needs {d:.0} GB headroom the host does not have free (page cache)\n", .{ asGb(total), asGb(WARM_HEADROOM_BYTES) });
            return;
        }
        self.warm_stop.store(false, .release);
        self.warm_bytes.store(0, .release);
        self.warm_thread = std.Thread.spawn(.{}, warmMain, .{ self, total }) catch null;
        if (self.warm_thread == null) {
            log.info("[qwen4] ngram table warm: skipped - no thread\n", .{});
            return;
        }
        log.info("[qwen4] ngram table warm: started, {d:.1} GB in the background (page cache)\n", .{asGb(total)});
    }

    /// Bytes the warm must touch: every shard's tensor payload, or the quantized table's regions.
    fn tableBytes(self: *const NgramTable) u64 {
        if (self.bf16) |*store| return store.totalBytes();
        return if (self.fd >= 0) self.rows * @as(u64, @intCast(self.rowBytes())) else 0;
    }

    /// The `i`-th byte range the warm reads: a quantized table's three regions, or each BF16
    /// shard's tensor payload in turn.
    fn warmRegion(self: *const NgramTable, i: usize) ?struct { fd: std.c.fd_t, off: u64, len: u64 } {
        if (self.bf16) |*store| {
            if (i >= store.shards.len) return null;
            const start_row = @as(u64, i) * store.rows_per_shard;
            if (start_row >= store.rows) return null;
            const shard_rows = @min(store.rows_per_shard, store.rows - start_row);
            const s = store.shards[i];
            return .{ .fd = store.files[s.file].fd, .off = s.offset, .len = shard_rows * @as(u64, store.dim) * 2 };
        }
        if (self.fd < 0) return null;
        if (self.bits == 16) {
            // A bf16 table is one raw region: the row IS the embedding.
            return if (i == 0) .{ .fd = self.fd, .off = self.w_off, .len = self.rows * @as(u64, self.dim) * 2 } else null;
        }
        const wl: u64 = @as(u64, self.wcols) * 4;
        const sl: u64 = @as(u64, self.scols) * 2;
        return switch (i) {
            0 => .{ .fd = self.fd, .off = self.w_off, .len = self.rows * wl },
            1 => .{ .fd = self.fd, .off = self.s_off, .len = self.rows * sl },
            2 => .{ .fd = self.fd, .off = self.b_off, .len = self.rows * sl },
            else => null,
        };
    }

    const WARM_CHUNK: usize = 8 << 20;

    fn warmMain(self: *NgramTable, total: u64) void {
        // Heap-allocate the 8 MiB warm buffer: macOS secondary pthreads default to a 512 KiB stack.
        const scratch = std.heap.page_allocator.alloc(u8, WARM_CHUNK) catch {
            log.warn("[qwen4] ngram table warm: aborted - failed to allocate 8 MiB scratch buffer\n", .{});
            return;
        };
        defer std.heap.page_allocator.free(scratch);
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        var done: u64 = 0;
        var region: usize = 0;
        while (self.warmRegion(region)) |r| : (region += 1) {
            var off: u64 = 0;
            while (off < r.len) {
                if (self.warm_stop.load(.acquire)) return;
                const want: usize = @intCast(@min(r.len - off, WARM_CHUNK));
                if (!engram_store.preadExact(r.fd, scratch[0..want], r.off + off)) {
                    log.warn("[qwen4] ngram table warm: stopped early after {d:.1}/{d:.1} GB (read error)\n", .{ asGb(done), asGb(total) });
                    return;
                }
                off += want;
                done += want;
                self.warm_bytes.store(done, .release);
            }
        }
        const secs: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .boot)).nanoseconds)) / 1e9;
        log.info("[qwen4] ngram table warm: done, {d:.1} GB in {d:.1} s (page cache)\n", .{ asGb(total), secs });
        self.adviseRandomMapped();
    }

    /// Stops and joins a running warm; `close` calls it so the thread never outlives the fds.
    pub fn stopWarm(self: *NgramTable) void {
        if (self.warm_thread) |th| {
            self.warm_stop.store(true, .release);
            th.join();
            self.warm_thread = null;
        }
    }

    fn checkedRow(self: *const NgramTable, raw: i64) !u64 {
        if (raw < 0) return error.NgramReadFailed;
        const r: u64 = @intCast(raw);
        if (r >= self.rows) return error.NgramReadFailed;
        return r;
    }

    /// Bytes one row occupies across the table's regions.
    fn rowBytes(self: *const NgramTable) usize {
        return if (self.bits == 16)
            @as(usize, self.dim) * 2
        else
            @as(usize, self.wcols) * 4 + @as(usize, self.scols) * 4;
    }

    fn decodeBf16Row(bytes: []const u8, out: []f32) void {
        ngram_store.decodeBf16Row(bytes, out);
    }

    fn copyBf16Words(bytes: []const u8, out: []u16) void {
        if (@import("builtin").cpu.arch.endian() == .little) {
            @memcpy(std.mem.sliceAsBytes(out), bytes);
        } else {
            for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        }
    }

    /// Dequantize one row into `out[0..dim]` (mx.quantize packing: element i
    /// sits at bit offset i * bits of the little-endian u32 stream and may
    /// straddle a word boundary at 3/5/6 bits).
    fn dequantRow(self: *const NgramTable, words: []const u8, scales: []const u8, biases: []const u8, out: []f32) void {
        const V8f = @Vector(8, f32);
        const V8u8 = @Vector(8, u8);
        const V8u32 = @Vector(8, u32);
        const is_le = comptime @import("builtin").cpu.arch.endian() == .little;
        if (is_le and self.bits == 4 and self.group_size % 8 == 0) {
            const wpg = self.group_size / 8;
            const mask4: V8u8 = @splat(0x0F);
            const sh4: @Vector(8, u3) = @splat(4);
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                const g_off = @as(usize, g) * wpg * 4;
                var wi: u32 = 0;
                while (wi + 2 <= wpg) : (wi += 2) {
                    const b: V8u8 = words[g_off + wi * 4 ..][0..8].*;
                    const lo = b & mask4;
                    const hi = b >> sh4;
                    const p0: V8u8 = @shuffle(u8, lo, hi, [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
                    const p1: V8u8 = @shuffle(u8, lo, hi, [8]i32{ 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) });
                    out[dst..][0..8].* = @as(V8f, @floatFromInt(p0)) * sc_v + bi_v;
                    out[dst + 8 ..][0..8].* = @as(V8f, @floatFromInt(p1)) * sc_v + bi_v;
                    dst += 16;
                }
                while (wi < wpg) : (wi += 1) {
                    const b4: @Vector(4, u8) = words[g_off + wi * 4 ..][0..4].*;
                    const lo4 = b4 & @as(@Vector(4, u8), @splat(0x0F));
                    const hi4 = b4 >> @as(@Vector(4, u3), @splat(4));
                    const p: V8u8 = @shuffle(u8, lo4, hi4, [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
                    out[dst..][0..8].* = @as(V8f, @floatFromInt(p)) * sc_v + bi_v;
                    dst += 8;
                }
            }
            return;
        }
        if (is_le and self.bits == 8 and self.group_size % 8 == 0) {
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                var j: u32 = 0;
                while (j < self.group_size) : (j += 8) {
                    const q: V8u8 = words[dst..][0..8].*;
                    out[dst..][0..8].* = @as(V8f, @floatFromInt(q)) * sc_v + bi_v;
                    dst += 8;
                }
            }
            return;
        }
        if (self.bits == 2 and self.group_size % 16 == 0) {
            const wpg = self.group_size / 16;
            const sh_lo: @Vector(8, u5) = .{ 0, 2, 4, 6, 8, 10, 12, 14 };
            const sh_hi: @Vector(8, u5) = .{ 16, 18, 20, 22, 24, 26, 28, 30 };
            const mask2: V8u32 = @splat(0x3);
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                var wi: u32 = 0;
                while (wi < wpg) : (wi += 1) {
                    const word = std.mem.readInt(u32, words[(g * wpg + wi) * 4 ..][0..4], .little);
                    const wv: V8u32 = @splat(word);
                    const q0 = (wv >> sh_lo) & mask2;
                    const q1 = (wv >> sh_hi) & mask2;
                    out[dst..][0..8].* = @as(V8f, @floatFromInt(q0)) * sc_v + bi_v;
                    out[dst + 8 ..][0..8].* = @as(V8f, @floatFromInt(q1)) * sc_v + bi_v;
                    dst += 16;
                }
            }
            return;
        }
        const mask: u32 = (@as(u32, 1) << @intCast(self.bits)) - 1;
        var i: u32 = 0;
        while (i < self.dim) : (i += 1) {
            const off = i * self.bits;
            const w = off / 32;
            const shift = off % 32;
            var v: u64 = std.mem.readInt(u32, words[w * 4 ..][0..4], .little);
            if (shift + self.bits > 32) v |= @as(u64, std.mem.readInt(u32, words[w * 4 + 4 ..][0..4], .little)) << 32;
            const q: u32 = @truncate((v >> @intCast(shift)) & mask);
            const g = i / self.group_size;
            const sc = bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little));
            const bi = bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little));
            out[i] = @as(f32, @floatFromInt(q)) * sc + bi;
        }
    }

    inline fn f32ToBf16(v: f32) u16 {
        const u: u32 = @bitCast(v);
        const rounded = u +% 0x7FFF +% ((u >> 16) & 1);
        return @intCast(rounded >> 16);
    }

    inline fn f32Vec8ToBf16(vals: @Vector(8, f32)) @Vector(8, u16) {
        const V8u32 = @Vector(8, u32);
        const shift16: @Vector(8, u5) = @splat(16);
        const bias: V8u32 = @splat(0x7FFF);
        const ones: V8u32 = @splat(1);
        const bits: V8u32 = @bitCast(vals);
        const rounded = bits +% bias +% ((bits >> shift16) & ones);
        return @intCast(rounded >> shift16);
    }

    fn dequantRowBf16(self: *const NgramTable, words: []const u8, scales: []const u8, biases: []const u8, out: []u16) void {
        const V8f = @Vector(8, f32);
        const V8u8 = @Vector(8, u8);
        const V8u32 = @Vector(8, u32);
        const is_le = comptime @import("builtin").cpu.arch.endian() == .little;
        if (is_le and self.bits == 4 and self.group_size % 8 == 0) {
            const wpg = self.group_size / 8;
            const mask4: V8u8 = @splat(0x0F);
            const sh4: @Vector(8, u3) = @splat(4);
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                const g_off = @as(usize, g) * wpg * 4;
                var wi: u32 = 0;
                while (wi + 2 <= wpg) : (wi += 2) {
                    const b: V8u8 = words[g_off + wi * 4 ..][0..8].*;
                    const lo = b & mask4;
                    const hi = b >> sh4;
                    const p0: V8u8 = @shuffle(u8, lo, hi, [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
                    const p1: V8u8 = @shuffle(u8, lo, hi, [8]i32{ 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) });
                    out[dst..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(p0)) * sc_v + bi_v);
                    out[dst + 8 ..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(p1)) * sc_v + bi_v);
                    dst += 16;
                }
                while (wi < wpg) : (wi += 1) {
                    const b4: @Vector(4, u8) = words[g_off + wi * 4 ..][0..4].*;
                    const lo4 = b4 & @as(@Vector(4, u8), @splat(0x0F));
                    const hi4 = b4 >> @as(@Vector(4, u3), @splat(4));
                    const p: V8u8 = @shuffle(u8, lo4, hi4, [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
                    out[dst..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(p)) * sc_v + bi_v);
                    dst += 8;
                }
            }
            return;
        }
        if (is_le and self.bits == 8 and self.group_size % 8 == 0) {
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                var j: u32 = 0;
                while (j < self.group_size) : (j += 8) {
                    const q: V8u8 = words[dst..][0..8].*;
                    out[dst..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(q)) * sc_v + bi_v);
                    dst += 8;
                }
            }
            return;
        }
        if (self.bits == 2 and self.group_size % 16 == 0) {
            const wpg = self.group_size / 16;
            const sh_lo: @Vector(8, u5) = .{ 0, 2, 4, 6, 8, 10, 12, 14 };
            const sh_hi: @Vector(8, u5) = .{ 16, 18, 20, 22, 24, 26, 28, 30 };
            const mask2: V8u32 = @splat(0x3);
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little)));
                const bi_v: V8f = @splat(bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little)));
                var wi: u32 = 0;
                while (wi < wpg) : (wi += 1) {
                    const word = std.mem.readInt(u32, words[(g * wpg + wi) * 4 ..][0..4], .little);
                    const wv: V8u32 = @splat(word);
                    const q0 = (wv >> sh_lo) & mask2;
                    const q1 = (wv >> sh_hi) & mask2;
                    out[dst..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(q0)) * sc_v + bi_v);
                    out[dst + 8 ..][0..8].* = f32Vec8ToBf16(@as(V8f, @floatFromInt(q1)) * sc_v + bi_v);
                    dst += 16;
                }
            }
            return;
        }
        const mask: u32 = (@as(u32, 1) << @intCast(self.bits)) - 1;
        var i: u32 = 0;
        while (i < self.dim) : (i += 1) {
            const off = i * self.bits;
            const w = off / 32;
            const shift = off % 32;
            var v: u64 = std.mem.readInt(u32, words[w * 4 ..][0..4], .little);
            if (shift + self.bits > 32) v |= @as(u64, std.mem.readInt(u32, words[w * 4 + 4 ..][0..4], .little)) << 32;
            const q: u32 = @truncate((v >> @intCast(shift)) & mask);
            const g = i / self.group_size;
            const sc = bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little));
            const bi = bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little));
            out[i] = f32ToBf16(@as(f32, @floatFromInt(q)) * sc + bi);
        }
    }

    fn inlineSlice(self: *const NgramTable, off: u64, len: usize) ![]const u8 {
        const start = std.math.cast(usize, off) orelse return error.NgramReadFailed;
        if (len > self.inline_bytes.len or start > self.inline_bytes.len - len) return error.NgramReadFailed;
        return self.inline_bytes[start..][0..len];
    }

    /// Overflow-safe bounds-checked slice for `base + r * stride` inside the single-file
    /// read-only mapping (`null` if unmapped, overflowing, or out of bounds).
    inline fn mappedRowSlice(self: *const NgramTable, base: u64, r: u64, stride: usize) ?[]const u8 {
        const m = self.mapped orelse return null;
        const off128 = @as(u128, base) + @as(u128, r) * @as(u128, stride);
        const start = std.math.cast(usize, off128) orelse return null;
        if (stride > m.len or start > m.len - stride) return null;
        return m[start..][0..stride];
    }

    /// Bounds-checked slice of the mapped BF16 row. `null` if unmapped/out of range.
    inline fn mappedBf16Row(self: *const NgramTable, r: u64) ?[]const u8 {
        const arr = self.shard_mapped orelse return null;
        const store = &(self.bf16 orelse return null);
        const row_bytes: usize = @as(usize, store.dim) * 2;
        if (store.rows_per_shard == 0) return null;
        const shard_index = std.math.cast(usize, r / store.rows_per_shard) orelse return null;
        if (shard_index >= store.shards.len) return null;
        const local = r % store.rows_per_shard;
        const s = store.shards[shard_index];
        if (s.file >= arr.len) return null;
        const file_map = arr[s.file];
        const off128 = @as(u128, s.offset) + @as(u128, local) * @as(u128, row_bytes);
        const off = std.math.cast(usize, off128) orelse return null;
        if (row_bytes > file_map.len or off > file_map.len - row_bytes) return null;
        return file_map[off..][0..row_bytes];
    }

    /// Adaptive `madvise(MADV_RANDOM)` on the whole mapping, best-effort: random
    /// row gathers should not drag sequential readahead behind them. Linux/macOS only.
    fn adviseRandomMapped(self: *const NgramTable) void {
        if (!mmap_supported) return;
        if (self.mapped) |m| {
            _ = std.posix.madvise(@constCast(m.ptr), m.len, std.c.MADV.RANDOM) catch {};
        }
        if (self.shard_mapped) |arr| {
            for (arr) |s| {
                _ = std.posix.madvise(@constCast(s.ptr), s.len, std.c.MADV.RANDOM) catch {};
            }
        }
    }

    /// Copies one row's raw bytes from the read-only mapping(s) into `dst`.
    /// Returns false when unmapped or out of range (caller falls back / fails).
    fn readRowRawMapped(self: *const NgramTable, r: u64, dst: []u8) bool {
        const need = self.rowBytes();
        if (dst.len < need) return false;
        if (self.bf16 != null) {
            const src = self.mappedBf16Row(r) orelse return false;
            @memcpy(dst[0..need], src);
            return true;
        }
        if (self.bits == 16) {
            const src = self.mappedRowSlice(self.w_off, r, need) orelse return false;
            @memcpy(dst[0..need], src);
            return true;
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        const wsrc = self.mappedRowSlice(self.w_off, r, wl) orelse return false;
        const ssrc = self.mappedRowSlice(self.s_off, r, sl) orelse return false;
        const bsrc = self.mappedRowSlice(self.b_off, r, sl) orelse return false;
        @memcpy(dst[0..wl], wsrc);
        @memcpy(dst[wl .. wl + sl], ssrc);
        @memcpy(dst[wl + sl .. wl + 2 * sl], bsrc);
        return true;
    }

    fn readRowRaw(self: *const NgramTable, r: u64, dst: []u8) !void {
        const need = self.rowBytes();
        if (dst.len < need) return error.NgramReadFailed;
        if (self.isMapped()) {
            if (!self.readRowRawMapped(r, dst)) return error.NgramReadFailed;
            return;
        }
        if (self.bf16) |*store| {
            store.readRowBytes(@intCast(r), dst[0..need]) catch return error.NgramReadFailed;
            return;
        }
        if (self.bits == 16) {
            if (self.fd >= 0) {
                if (!engram_store.preadExact(self.fd, dst[0..need], self.w_off + r * need)) return error.NgramReadFailed;
            } else {
                @memcpy(dst[0..need], try self.inlineSlice(self.w_off + r * need, need));
            }
            return;
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        if (self.fd >= 0) {
            if (!engram_store.preadExact(self.fd, dst[0..wl], self.w_off + r * wl)) return error.NgramReadFailed;
            if (!engram_store.preadExact(self.fd, dst[wl .. wl + sl], self.s_off + r * sl)) return error.NgramReadFailed;
            if (!engram_store.preadExact(self.fd, dst[wl + sl .. wl + 2 * sl], self.b_off + r * sl)) return error.NgramReadFailed;
        } else {
            @memcpy(dst[0..wl], try self.inlineSlice(self.w_off + r * wl, wl));
            @memcpy(dst[wl .. wl + sl], try self.inlineSlice(self.s_off + r * sl, sl));
            @memcpy(dst[wl + sl .. wl + 2 * sl], try self.inlineSlice(self.b_off + r * sl, sl));
        }
    }

    /// Reads and decodes one row (`bits == 16` or quantized) into `out[0..dim]`
    /// straight from the mapping when mapped, else via `pread`/`inline_bytes`.
    pub fn row(self: *const NgramTable, r: u64, out: []f32) !void {
        std.debug.assert(out.len >= self.dim);
        if (r >= self.rows) return error.NgramReadFailed;
        if (self.isMapped()) {
            if (self.bf16 != null) {
                const src = self.mappedBf16Row(r) orelse return error.NgramReadFailed;
                decodeBf16Row(src, out[0..self.dim]);
                return;
            }
            if (self.bits == 16) {
                const src = self.mappedRowSlice(self.w_off, r, @as(usize, self.dim) * 2) orelse return error.NgramReadFailed;
                decodeBf16Row(src, out[0..self.dim]);
                return;
            }
            return self.mappedQuantRowF32(r, out);
        }
        const need = self.rowBytes();
        var stack_buf: [engram_store.BatchPool.ROW_BUF]u8 = undefined;
        const heap_buf = if (need > stack_buf.len) try std.heap.page_allocator.alloc(u8, need) else null;
        defer if (heap_buf) |h| std.heap.page_allocator.free(h);
        const raw = if (heap_buf) |h| h else stack_buf[0..need];
        try self.readRowRaw(r, raw);
        if (self.bits == 16) {
            decodeBf16Row(raw, out[0..self.dim]);
            return;
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        self.dequantRow(raw[0..wl], raw[wl .. wl + sl], raw[wl + sl .. wl + 2 * sl], out);
    }

    /// Decodes one quantized row straight out of the mapping (zero pread).
    fn mappedQuantRowF32(self: *const NgramTable, r: u64, out: []f32) !void {
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        const wsrc = self.mappedRowSlice(self.w_off, r, wl) orelse return error.NgramReadFailed;
        const ssrc = self.mappedRowSlice(self.s_off, r, sl) orelse return error.NgramReadFailed;
        const bsrc = self.mappedRowSlice(self.b_off, r, sl) orelse return error.NgramReadFailed;
        self.dequantRow(wsrc, ssrc, bsrc, out);
    }

    fn mappedQuantRowBf16(self: *const NgramTable, r: u64, out: []u16) !void {
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        const wsrc = self.mappedRowSlice(self.w_off, r, wl) orelse return error.NgramReadFailed;
        const ssrc = self.mappedRowSlice(self.s_off, r, sl) orelse return error.NgramReadFailed;
        const bsrc = self.mappedRowSlice(self.b_off, r, sl) orelse return error.NgramReadFailed;
        self.dequantRowBf16(wsrc, ssrc, bsrc, out);
    }

    fn rowQuantBf16(self: *const NgramTable, r: u64, out: []u16) !void {
        std.debug.assert(self.bits < 16 and out.len >= self.dim);
        if (r >= self.rows) return error.NgramReadFailed;
        if (self.isMapped()) return self.mappedQuantRowBf16(r, out);
        const need = self.rowBytes();
        var stack_buf: [engram_store.BatchPool.ROW_BUF]u8 = undefined;
        const heap_buf = if (need > stack_buf.len) try std.heap.page_allocator.alloc(u8, need) else null;
        defer if (heap_buf) |h| std.heap.page_allocator.free(h);
        const raw = if (heap_buf) |h| h else stack_buf[0..need];
        try self.readRowRaw(r, raw);
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        self.dequantRowBf16(raw[0..wl], raw[wl .. wl + sl], raw[wl + sl .. wl + 2 * sl], out);
    }

    const Bf16FloatEmit = struct {
        dim: u32,
        out: []f32,

        fn emit(raw_ctx: *anyopaque, raw: []const u8, refs: []const engram_store.BatchPool.RowRead) void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            var decoded: [engram_store.BatchPool.ROW_BUF / 2]f32 = undefined;
            decodeBf16Row(raw, decoded[0..self.dim]);
            for (refs) |ref| @memcpy(self.out[ref.dst * self.dim ..][0..self.dim], decoded[0..self.dim]);
        }
    };

    const Bf16WordEmit = struct {
        dim: u32,
        out: []u16,

        fn emit(raw_ctx: *anyopaque, raw: []const u8, refs: []const engram_store.BatchPool.RowRead) void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            for (refs) |ref| copyBf16Words(raw, self.out[ref.dst * self.dim ..][0..self.dim]);
        }
    };

    const Bf16WordMappedEmit = struct {
        dim: u32,
        out: []u16,
        dst_map: []const usize,

        fn emit(raw_ctx: *anyopaque, raw: []const u8, refs: []const engram_store.BatchPool.RowRead) void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            for (refs) |ref| {
                const orig = self.dst_map[ref.dst];
                copyBf16Words(raw, self.out[orig * self.dim ..][0..self.dim]);
            }
        }
    };

    pub const MAX_WARM_ROWS: usize = 256;
    /// Largest wide warm job (a prefill chunk's rows), heap-staged beyond `MAX_WARM_ROWS`.
    pub const MAX_WARM_WIDE: usize = 65536;

    const WarmRowsJob = struct {
        gpa: std.mem.Allocator,
        table: *const NgramTable,
        row_bytes: usize,
        node: engram_store.PrefetchNode = .{ .vtable = &vtable },
        refs: std.atomic.Value(u32) = .init(1),
        stopped: std.atomic.Value(bool) = .init(false),
        ended: std.atomic.Value(bool) = .init(false),
        mu: std.Io.Mutex = .init,
        cv: std.Io.Condition = .init,
        n_miss: usize = 0,
        wait_full: bool = false,
        miss_rows: []i64 = &.{},
        ready: []std.atomic.Value(u8) = &.{},
        raw: []u8 = &.{},

        const vtable: engram_store.PrefetchVTable = .{
            .run_body = vtRunBody,
            .retain = vtRetain,
            .release = vtRelease,
            .mark_ended = vtMarkEnded,
            .request_stop = vtRequestStop,
            .is_ended = vtIsEnded,
        };

        fn fromNode(n: *engram_store.PrefetchNode) *WarmRowsJob {
            return @alignCast(@fieldParentPtr("node", n));
        }

        fn fromNodeConst(n: *const engram_store.PrefetchNode) *const WarmRowsJob {
            return @alignCast(@fieldParentPtr("node", n));
        }

        fn vtRetain(n: *engram_store.PrefetchNode) callconv(.c) void {
            _ = fromNode(n).refs.fetchAdd(1, .monotonic);
        }

        fn release(self: *WarmRowsJob) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                const core = self.node.core;
                self.node.core = null;
                const gpa = self.gpa;
                if (self.raw.len > 0) gpa.free(self.raw);
                if (self.miss_rows.len > 0) gpa.free(self.miss_rows);
                if (self.ready.len > 0) gpa.free(self.ready);
                gpa.destroy(self);
                if (core) |c| c.release();
            }
        }

        fn vtRelease(n: *engram_store.PrefetchNode) callconv(.c) void {
            fromNode(n).release();
        }

        fn vtMarkEnded(n: *engram_store.PrefetchNode) callconv(.c) void {
            const io = std.Io.Threaded.global_single_threaded.io();
            const self = fromNode(n);
            self.mu.lockUncancelable(io);
            self.ended.store(true, .release);
            self.cv.broadcast(io);
            self.mu.unlock(io);
        }

        fn requestStop(self: *WarmRowsJob) void {
            self.stopped.store(true, .release);
        }

        fn vtRequestStop(n: *engram_store.PrefetchNode) callconv(.c) void {
            fromNode(n).requestStop();
        }

        fn vtIsEnded(n: *const engram_store.PrefetchNode) callconv(.c) bool {
            return fromNodeConst(n).ended.load(.acquire);
        }

        fn waitEnded(self: *WarmRowsJob) void {
            if (self.ended.load(.acquire)) return;
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            while (!self.ended.load(.acquire)) self.cv.waitUncancelable(io, &self.mu);
        }

        fn waitEndedTimeout(self: *WarmRowsJob, timeout_ns: u64) bool {
            if (self.ended.load(.acquire)) return true;
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            const start = std.Io.Timestamp.now(io, .awake);
            while (!self.ended.load(.acquire)) {
                const elapsed_i = start.untilNow(io, .awake).nanoseconds;
                const elapsed: u64 = if (elapsed_i <= 0) 0 else @intCast(elapsed_i);
                if (elapsed >= timeout_ns) return false;
                self.cv.waitTimeout(io, &self.mu, .{ .duration = .{
                    .raw = .fromNanoseconds(@intCast(timeout_ns - elapsed)),
                    .clock = .awake,
                } }) catch {};
            }
            return true;
        }

        fn stopAndWait(self: *WarmRowsJob, timeout_ns: u64) bool {
            if (self.node.core) |core| {
                return core.cancelOrWaitPrefetch(&self.node, timeout_ns);
            }
            self.requestStop();
            self.waitEnded();
            return true;
        }

        fn isStoppedCb(raw: *anyopaque) bool {
            const self: *WarmRowsJob = @ptrCast(@alignCast(raw));
            return self.stopped.load(.acquire);
        }

        fn runPart(raw_ctx: *anyopaque, slot: usize, stride: usize, _: usize) bool {
            const self: *WarmRowsJob = @ptrCast(@alignCast(raw_ctx));
            const rb = self.row_bytes;
            var i = slot;
            while (i < self.n_miss) : (i += stride) {
                if (self.stopped.load(.acquire)) return false;
                if (self.table.preadSite(self.miss_rows[i], 0, self.raw[i * rb ..][0..rb])) {
                    self.ready[i].store(1, .release);
                }
            }
            return true;
        }

        fn vtRunBody(n: *engram_store.PrefetchNode, core: *engram_store.PoolCore) callconv(.c) void {
            const self = fromNode(n);
            if (self.stopped.load(.acquire) or self.n_miss == 0) return;
            const active = @min(engram_store.maxParThreads(), self.n_miss);
            _ = core.runTasks(self, runPart, isStoppedCb, active, true, null);
            // Also populate RowCache with any completed rows so repeat lookups hit RAM.
            // Skip if stop was requested (e.g. lifecycle drain before mutating/destroying row_cache).
            if (!self.stopped.load(.acquire)) {
                if (self.table.row_cache) |c| {
                    if (c.sl == 0 and c.wl == self.row_bytes) {
                        const rb = self.row_bytes;
                        c.lock();
                        defer c.unlock();
                        for (0..self.n_miss) |i| {
                            if (self.ready[i].load(.acquire) == 1) {
                                c.insertI64Locked(self.miss_rows[i], self.raw[i * rb ..][0..rb]);
                            }
                        }
                    }
                }
            }
        }

        fn hasRow(self: *const WarmRowsJob, row_id: i64) bool {
            var lo: usize = 0;
            var hi: usize = self.n_miss;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const v = self.miss_rows[mid];
                if (v == row_id) return true;
                if (v < row_id) lo = mid + 1 else hi = mid;
            }
            return false;
        }

        /// True when `row_ids` actually overlaps this prefill-ahead job so waiting for completion
        /// pays off; returns false for interleaved narrow decodes behind a wide prefill job or for
        /// disjoint prompts (e.g. after a mid-prefill cancel).
        fn shouldWaitFull(self: *const WarmRowsJob, row_ids: []const i64) bool {
            if (!self.wait_full or self.n_miss == 0 or row_ids.len == 0) return false;
            if (self.n_miss > MAX_WARM_ROWS and row_ids.len <= MAX_WARM_ROWS) return false;
            const target: usize = if (self.n_miss > MAX_WARM_ROWS) 2 else 1;
            const max_probes: usize = 512;
            const n = row_ids.len;
            const probes = @min(n, max_probes);
            var hits: usize = 0;
            for (0..probes) |p| {
                const idx = if (probes == n) p else (p * n) / probes;
                if (self.hasRow(row_ids[idx])) {
                    hits += 1;
                    if (hits >= target) return true;
                }
            }
            return false;
        }

        fn findReady(self: *const WarmRowsJob, row_id: i64) ?[]const u8 {
            var lo: usize = 0;
            var hi: usize = self.n_miss;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const v = self.miss_rows[mid];
                if (v == row_id) {
                    if (self.ready[mid].load(.acquire) == 1) {
                        return self.raw[mid * self.row_bytes ..][0..self.row_bytes];
                    }
                    return null;
                } else if (v < row_id) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return null;
        }
    };

    pub const WarmRowsSlot = struct {
        gpa: std.mem.Allocator,
        mu: std.Io.Mutex = .init,
        job: ?*WarmRowsJob = null,
        hits: std.atomic.Value(u64) = .init(0),
        starts: std.atomic.Value(u64) = .init(0),

        pub fn create(gpa: std.mem.Allocator) !*WarmRowsSlot {
            const s = try gpa.create(WarmRowsSlot);
            s.* = .{ .gpa = gpa };
            return s;
        }

        fn destroy(self: *WarmRowsSlot) void {
            self.drain();
            self.gpa.destroy(self);
        }

        const DRAIN_TIMEOUT_NS: u64 = 30 * std.time.ns_per_s;
        const GATHER_TIMEOUT_NS: u64 = 5 * std.time.ns_per_s;

        fn drain(self: *WarmRowsSlot) void {
            const io = std.Io.Threaded.global_single_threaded.io();
            const old: ?*WarmRowsJob = blk: {
                self.mu.lockUncancelable(io);
                defer self.mu.unlock(io);
                const j = self.job;
                self.job = null;
                break :blk j;
            };
            if (old) |j| {
                _ = j.stopAndWait(DRAIN_TIMEOUT_NS);
                j.release();
            }
        }

        fn takeForGather(self: *WarmRowsSlot, row_ids: []const i64) ?*WarmRowsJob {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            const j = self.job;
            self.job = null;
            self.mu.unlock(io);
            if (j) |job| {
                const done = if (job.ended.load(.acquire))
                    true
                else if (job.shouldWaitFull(row_ids))
                    job.waitEndedTimeout(GATHER_TIMEOUT_NS) or job.stopAndWait(GATHER_TIMEOUT_NS)
                else
                    job.stopAndWait(GATHER_TIMEOUT_NS);
                if (!done) {
                    job.release();
                    return null;
                }
            }
            return j;
        }
    };

    /// Stops and joins any in-flight async PLE row warm job so it cannot outlive `row_cache`/`fd`/`bf16`.
    pub fn drainWarmRows(self: *NgramTable) void {
        if (self.warm_rows) |w| w.drain();
    }

    /// Launches a non-blocking background `pread` warm on `BatchPool.read_pool` for known upcoming
    /// BF16 PLE row IDs (e.g. `t1` + prompt-lookup drafts while GPU executes `mtp_draft`).
    /// Completed rows are held in a small direct staging buffer (bypassing 2-hit doorkeeper misses)
    /// and also inserted into `row_cache`; `gatherBf16Checked` harvests them in O(log N) and only
    /// reads remaining un-warmed rows from SSD.
    pub fn warmRowsAsync(self: *const NgramTable, row_ids: []const i64) bool {
        return self.warmRowsAsyncMode(row_ids, false);
    }

    /// Like `warmRowsAsync`, but the next gather waits for the job to finish instead of cancelling
    /// it: used for next-chunk prefill warming that overlaps the current chunk's GPU eval.
    pub fn warmRowsAheadAsync(self: *const NgramTable, row_ids: []const i64) bool {
        return self.warmRowsAsyncMode(row_ids, true);
    }

    fn warmRowsAsyncMode(self: *const NgramTable, row_ids: []const i64, wait_full: bool) bool {
        if (row_ids.len == 0 or plan_api.current().mode == .dry or self.isRamBacked() or self.bits != 16) return false;
        const p = self.pool orelse return false;
        const slot = self.warm_rows orelse return false;
        const need = self.rowBytes();
        if (need == 0 or need > engram_store.BatchPool.ROW_BUF) return false;
        if (self.bf16 == null and self.fd < 0) return false;

        // Deduplicate & sort valid in-range rows ascending so NVMe reads stream cleanly.
        const wide_cap = @min(row_ids.len, MAX_WARM_WIDE);
        const wide_heap = wide_cap > MAX_WARM_ROWS;
        const wide_gpa = std.heap.c_allocator;
        var sorted_stack: [MAX_WARM_ROWS]i64 = undefined;
        var uniq_stack: [MAX_WARM_ROWS]i64 = undefined;
        var miss_stack: [MAX_WARM_ROWS]i64 = undefined;
        const sorted_heap: ?[]i64 = if (wide_heap) (wide_gpa.alloc(i64, wide_cap) catch return false) else null;
        defer if (sorted_heap) |b| wide_gpa.free(b);
        const uniq_heap: ?[]i64 = if (wide_heap) (wide_gpa.alloc(i64, wide_cap) catch return false) else null;
        defer if (uniq_heap) |b| wide_gpa.free(b);
        const miss_heap: ?[]i64 = if (wide_heap) (wide_gpa.alloc(i64, wide_cap) catch return false) else null;
        defer if (miss_heap) |b| wide_gpa.free(b);
        const sorted: []i64 = if (sorted_heap) |b| b else sorted_stack[0..];
        const uniq: []i64 = if (uniq_heap) |b| b else uniq_stack[0..];
        const miss: []i64 = if (miss_heap) |b| b else miss_stack[0..];
        var n_in: usize = 0;
        for (row_ids[0..wide_cap]) |r| {
            if (r < 0 or @as(u64, @intCast(r)) >= self.rows) continue;
            sorted[n_in] = r;
            n_in += 1;
        }
        if (n_in == 0) return false;
        std.mem.sortUnstable(i64, sorted[0..n_in], {}, std.sort.asc(i64));
        var n_uniq: usize = 0;
        for (sorted[0..n_in]) |r| {
            if (n_uniq == 0 or uniq[n_uniq - 1] != r) {
                uniq[n_uniq] = r;
                n_uniq += 1;
            }
        }
        // Filter out rows already resident in RowCache without perturbing RowCache miss counters.
        var n_miss: usize = 0;
        if (self.row_cache) |c| {
            if (c.sl == 0 and c.wl == need) {
                c.lock();
                const saved_hits = c.hits;
                const saved_misses = c.misses;
                for (uniq[0..n_uniq]) |r| {
                    if (c.lookupI64Locked(r) == null) {
                        miss[n_miss] = r;
                        n_miss += 1;
                    }
                }
                c.hits = saved_hits;
                c.misses = saved_misses;
                c.unlock();
            } else {
                @memcpy(miss[0..n_uniq], uniq[0..n_uniq]);
                n_miss = n_uniq;
            }
        } else {
            @memcpy(miss[0..n_uniq], uniq[0..n_uniq]);
            n_miss = n_uniq;
        }
        if (n_miss == 0) return false;

        const io = std.Io.Threaded.global_single_threaded.io();
        var finished_old: ?*WarmRowsJob = null;
        {
            slot.mu.lockUncancelable(io);
            defer slot.mu.unlock(io);
            if (slot.job) |old| {
                if (!old.ended.load(.acquire)) return false;
                finished_old = old;
                slot.job = null;
            }
        }
        if (finished_old) |old| old.release();

        const job = slot.gpa.create(WarmRowsJob) catch return false;
        const miss_rows = slot.gpa.alloc(i64, n_miss) catch {
            slot.gpa.destroy(job);
            return false;
        };
        const ready = slot.gpa.alloc(std.atomic.Value(u8), n_miss) catch {
            slot.gpa.free(miss_rows);
            slot.gpa.destroy(job);
            return false;
        };
        for (ready) |*r| r.* = .init(0);
        const raw_bytes = std.math.mul(usize, n_miss, need) catch {
            slot.gpa.free(miss_rows);
            slot.gpa.free(ready);
            slot.gpa.destroy(job);
            return false;
        };
        const raw = slot.gpa.alloc(u8, raw_bytes) catch {
            slot.gpa.free(miss_rows);
            slot.gpa.free(ready);
            slot.gpa.destroy(job);
            return false;
        };
        job.* = .{
            .gpa = slot.gpa,
            .table = self,
            .row_bytes = need,
            .n_miss = n_miss,
            .wait_full = wait_full,
            .miss_rows = miss_rows,
            .ready = ready,
            .raw = raw,
        };
        @memcpy(job.miss_rows, miss[0..n_miss]);
        engram_store.ReadPool.markPriority(&job.node);
        // Hold `slot.mu` across `submitPrefetch` and only publish `slot.job = job` on success so
        // no concurrent `takeForGather`/`drain` can steal an unsubmitted job and race with cleanup.
        {
            slot.mu.lockUncancelable(io);
            if (slot.job != null) {
                slot.mu.unlock(io);
                job.release();
                return false;
            }
            if (!p.read_pool.submitPrefetch(&job.node)) {
                slot.mu.unlock(io);
                job.release();
                return false;
            }
            slot.job = job;
            slot.mu.unlock(io);
        }
        _ = slot.starts.fetchAdd(1, .monotonic);
        return true;
    }

    fn preadSiteCb(raw_ctx: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
        const self: *const NgramTable = @ptrCast(@alignCast(raw_ctx));
        return self.preadSite(row_id, region, buf);
    }

    fn runWideBf16(
        self: *const NgramTable,
        pool: *engram_store.BatchPool,
        allocator: std.mem.Allocator,
        row_ids: []const i64,
        emit_ctx: *anyopaque,
        emit_fn: engram_store.BatchPool.EmitRowFn,
    ) !bool {
        const before = pool.wide_preads.load(.monotonic);
        const ok = try pool.runWide(allocator, self, preadSiteCb, self.row_cache, @as(usize, self.dim) * 2, row_ids, emit_ctx, emit_fn);
        if (trunk_mod.diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) {
            log.info("[qwen4-prof] ple reads rows={d} preads={d} rounds=1\n", .{ row_ids.len, pool.wide_preads.load(.monotonic) - before });
        }
        return ok;
    }

    /// Slices routed to persistent `ReadPool` workers for wide mapped gathers.
    const MAP_PAR_MIN: usize = 512;
    const MAP_PAR_THREADS: usize = 4;

    var cached_cpu_count = std.atomic.Value(usize).init(0);

    fn mapChunkCount(row_ids: []const i64) usize {
        if (row_ids.len < MAP_PAR_MIN) return 1;
        var cpu = cached_cpu_count.load(.monotonic);
        if (cpu == 0) {
            cpu = @max(@as(usize, 1), std.Thread.getCpuCount() catch 1);
            cached_cpu_count.store(cpu, .monotonic);
        }
        return @min(@min(MAP_PAR_THREADS, cpu), row_ids.len);
    }

    const MapGatherKind = enum { f32, bf16_words, quant_bf16 };

    /// Runs `mapSerialRange` over disjoint `[begin, end)` chunks of `row_ids`.
    /// For wide gathers (`>= MAP_PAR_MIN`), dispatches across the existing lazy
    /// `BatchPool.read_pool` (zero per-call `pthread_create`/`pthread_join`, zero
    /// `pool.runs` / `pread` counter mutations; caller participates as part 0).
    /// Returns false on any row error; rows already written stay written
    /// (matching the serial gather's partial-write-on-error contract).
    fn mapParRun(
        self: *const NgramTable,
        row_ids: []const i64,
        comptime kind: MapGatherKind,
        f32_out: []f32,
        u16_out: []u16,
    ) bool {
        const nch = mapChunkCount(row_ids);
        if (nch <= 1) return self.mapSerialRange(kind, row_ids, 0, row_ids.len, f32_out, u16_out);
        const pool = self.pool orelse return self.mapSerialRange(kind, row_ids, 0, row_ids.len, f32_out, u16_out);
        const Task = struct {
            tbl: *const NgramTable,
            ids: []const i64,
            fo: []f32,
            uo: []u16,
            fn runPart(raw: *anyopaque, slot: usize, stride: usize, _: usize) bool {
                const ctx: *@This() = @ptrCast(@alignCast(raw));
                const n = ctx.ids.len;
                const begin = slot * n / stride;
                const end = if (slot + 1 == stride) n else (slot + 1) * n / stride;
                return ctx.tbl.mapSerialRange(kind, ctx.ids, begin, end, ctx.fo, ctx.uo);
            }
        };
        var task: Task = .{ .tbl = self, .ids = row_ids, .fo = f32_out, .uo = u16_out };
        return pool.read_pool.runTasks(&task, Task.runPart, null, nch, true, null);
    }

    /// Zero-syscall single-pass mapped gather over one contiguous range of `row_ids`.
    /// Every row id and mapping offset is bounds-checked before reading so a bad id
    /// or truncated map returns false cleanly without faulting.
    fn mapSerialRange(
        self: *const NgramTable,
        comptime kind: MapGatherKind,
        row_ids: []const i64,
        begin: usize,
        end: usize,
        f32_out: []f32,
        u16_out: []u16,
    ) bool {
        const dim: usize = self.dim;
        switch (kind) {
            .f32 => {
                if (self.bf16 != null) {
                    for (row_ids[begin..end], begin..) |raw, i| {
                        const r = self.checkedRow(raw) catch return false;
                        const src = self.mappedBf16Row(r) orelse return false;
                        decodeBf16Row(src, f32_out[i * dim ..][0..dim]);
                    }
                } else if (self.bits == 16) {
                    const row_bytes = dim * 2;
                    for (row_ids[begin..end], begin..) |raw, i| {
                        const r = self.checkedRow(raw) catch return false;
                        const src = self.mappedRowSlice(self.w_off, r, row_bytes) orelse return false;
                        decodeBf16Row(src, f32_out[i * dim ..][0..dim]);
                    }
                } else {
                    for (row_ids[begin..end], begin..) |raw, i| {
                        const r = self.checkedRow(raw) catch return false;
                        self.mappedQuantRowF32(r, f32_out[i * dim ..][0..dim]) catch return false;
                    }
                }
            },
            .bf16_words => {
                if (self.bf16 != null) {
                    for (row_ids[begin..end], begin..) |raw, i| {
                        const r = self.checkedRow(raw) catch return false;
                        const src = self.mappedBf16Row(r) orelse return false;
                        copyBf16Words(src, u16_out[i * dim ..][0..dim]);
                    }
                } else {
                    const row_bytes = dim * 2;
                    for (row_ids[begin..end], begin..) |raw, i| {
                        const r = self.checkedRow(raw) catch return false;
                        const src = self.mappedRowSlice(self.w_off, r, row_bytes) orelse return false;
                        copyBf16Words(src, u16_out[i * dim ..][0..dim]);
                    }
                }
            },
            .quant_bf16 => {
                for (row_ids[begin..end], begin..) |raw, i| {
                    const r = self.checkedRow(raw) catch return false;
                    self.mappedQuantRowBf16(r, u16_out[i * dim ..][0..dim]) catch return false;
                }
            },
        }
        return true;
    }

    /// Try a mapped gather; returns null when unmapped (caller uses `pread`).
    /// Returns error.NgramReadFailed when mapped but failed (bad id / truncated map).
    pub fn gatherMappedCheckedF32(self: *const NgramTable, row_ids: []const i64, out: []f32) !?void {
        if (!self.isMapped()) return null;
        if (!self.mapParRun(row_ids, .f32, out, &.{})) return error.NgramReadFailed;
    }
    pub fn gatherMappedCheckedBf16Words(self: *const NgramTable, row_ids: []const i64, out: []u16) !?void {
        if (!self.isMapped()) return null;
        if (!self.mapParRun(row_ids, .bf16_words, &.{}, out)) return error.NgramReadFailed;
    }
    pub fn gatherMappedCheckedQuantBf16(self: *const NgramTable, row_ids: []const i64, out: []u16) !?void {
        if (!self.isMapped() or self.bits >= 16) return null;
        if (!self.mapParRun(row_ids, .quant_bf16, &.{}, out)) return error.NgramReadFailed;
    }

    /// Gather + concatenate quantized rows directly into bf16 words (bit-identical to `gatherChecked`
    /// followed by round-to-nearest-even bf16 conversion, with zero intermediate f32 buffer).
    pub fn gatherQuantToBf16Checked(self: *const NgramTable, row_ids: []const i64, out: []u16) !void {
        std.debug.assert(self.bf16 == null and self.bits < 16);
        std.debug.assert(out.len >= row_ids.len * self.dim);
        if (plan_api.current().mode == .dry) {
            @memset(out[0 .. row_ids.len * self.dim], 0);
            return;
        }
        if (self.isMapped()) {
            if (row_ids.len >= MAP_PAR_MIN) noteMappedGatherArm(row_ids.len, mapChunkCount(row_ids));
            if (!self.mapParRun(row_ids, .quant_bf16, &.{}, out)) return error.NgramReadFailed;
            return;
        }
        const need: usize = self.rowBytes();
        const wide = row_ids.len > engram_store.BatchPool.MAX_ROWS;
        const want_pool = if (wide) plePrefillPrefetchEnabled() else true;
        const pooled = want_pool and self.pool != null and self.fd >= 0 and need <= engram_store.BatchPool.ROW_BUF;
        if (wide) notePrefillGatherArm(pooled, row_ids.len, engram_store.BatchPool.MAX_ROWS, want_pool);
        if (pooled) {
            const p = self.pool.?;
            const wl: usize = @as(usize, self.wcols) * 4;
            const sl: usize = @as(usize, self.scols) * 2;
            var start: usize = 0;
            while (start < row_ids.len) : (start += engram_store.BatchPool.MAX_ROWS) {
                const end = @min(start + engram_store.BatchPool.MAX_ROWS, row_ids.len);
                if (!p.runNarrow(self, preadSiteCb, 3, self.row_cache, row_ids[start..end])) return error.NgramReadFailed;
                for (start..end) |i| {
                    const b = &p.bufs[p.slotOf(i - start)];
                    self.dequantRowBf16(b[0..wl], b[wl .. wl + sl], b[wl + sl .. wl + 2 * sl], out[i * self.dim ..][0..self.dim]);
                }
            }
            return;
        }
        for (row_ids, 0..) |r, i| try self.rowQuantBf16(try self.checkedRow(r), out[i * self.dim ..][0..self.dim]);
    }

    /// Gather + concatenate the `n_heads` rows of each token: `out` is
    /// `[ids.len / n_heads][n_heads * dim]` row-major; pooled and serial reads produce identical bytes.
    pub fn gatherChecked(self: *const NgramTable, row_ids: []const i64, out: []f32) !void {
        if (plan_api.current().mode == .dry) {
            const dim: usize = if (self.bf16) |*store| store.dim else self.dim;
            @memset(out[0 .. row_ids.len * dim], 0);
            return;
        }
        if (self.isMapped()) {
            if (row_ids.len >= MAP_PAR_MIN) noteMappedGatherArm(row_ids.len, mapChunkCount(row_ids));
            if (!self.mapParRun(row_ids, .f32, out, &.{})) return error.NgramReadFailed;
            return;
        }
        const need: usize = self.rowBytes();
        const is_bf16 = self.bf16 != null or self.bits == 16;
        const wide = row_ids.len > engram_store.BatchPool.MAX_ROWS;
        const want_pool = if (wide and self.bf16 == null) plePrefillPrefetchEnabled() else true;
        const pooled = want_pool and self.pool != null and (self.bf16 != null or self.fd >= 0) and need <= engram_store.BatchPool.ROW_BUF;
        if (wide and self.bf16 == null) {
            notePrefillGatherArm(pooled, row_ids.len, if (is_bf16) row_ids.len else engram_store.BatchPool.MAX_ROWS, want_pool);
        }
        if (pooled and wide and is_bf16) {
            var emit_ctx: Bf16FloatEmit = .{ .dim = self.dim, .out = out };
            if (!try self.runWideBf16(self.pool.?, std.heap.page_allocator, row_ids, &emit_ctx, Bf16FloatEmit.emit)) {
                return error.NgramReadFailed;
            }
            return;
        }
        if (pooled) {
            const p = self.pool.?;
            const regions: usize = if (is_bf16) 1 else 3;
            const wl: usize = @as(usize, self.wcols) * 4;
            const sl: usize = @as(usize, self.scols) * 2;
            var start: usize = 0;
            while (start < row_ids.len) : (start += engram_store.BatchPool.MAX_ROWS) {
                const end = @min(start + engram_store.BatchPool.MAX_ROWS, row_ids.len);
                if (!p.runNarrow(self, preadSiteCb, regions, self.row_cache, row_ids[start..end])) return error.NgramReadFailed;
                for (start..end) |i| {
                    const b = &p.bufs[p.slotOf(i - start)];
                    if (is_bf16) {
                        decodeBf16Row(b[0..need], out[i * self.dim ..][0..self.dim]);
                    } else {
                        self.dequantRow(b[0..wl], b[wl .. wl + sl], b[wl + sl .. wl + 2 * sl], out[i * self.dim ..][0..self.dim]);
                    }
                }
            }
            return;
        }
        if (self.bf16) |*store| {
            return store.gather(row_ids, out) catch return error.NgramReadFailed;
        }
        for (row_ids, 0..) |r, i| try self.row(try self.checkedRow(r), out[i * self.dim ..][0..self.dim]);
    }

    pub fn gatherBf16Checked(self: *const NgramTable, allocator: std.mem.Allocator, row_ids: []const i64, out: []u16) !void {
        std.debug.assert(self.bits == 16);
        std.debug.assert(out.len >= row_ids.len * self.dim);
        if (plan_api.current().mode == .dry) {
            @memset(out[0 .. row_ids.len * self.dim], 0);
            return;
        }
        if (self.isMapped()) {
            if (row_ids.len >= MAP_PAR_MIN) noteMappedGatherArm(row_ids.len, mapChunkCount(row_ids));
            if (!self.mapParRun(row_ids, .bf16_words, &.{}, out)) return error.NgramReadFailed;
            return;
        }
        const need = self.rowBytes();
        // Harvest any rows pre-warmed asynchronously (e.g. during GPU `mtp_draft`).
        const warm_job: ?*WarmRowsJob = if (self.warm_rows) |w| w.takeForGather(row_ids) else null;
        defer if (warm_job) |j| j.release();
        var rem_rows_heap: ?[]i64 = null;
        defer if (rem_rows_heap) |b| allocator.free(b);
        var rem_dst_heap: ?[]usize = null;
        defer if (rem_dst_heap) |b| allocator.free(b);
        var rem_rows_stack: [MAX_WARM_ROWS]i64 = undefined;
        var rem_dst_stack: [MAX_WARM_ROWS]usize = undefined;
        var rem_rows: []const i64 = row_ids;
        var rem_dst: ?[]const usize = null;
        if (warm_job) |j| {
            if (j.n_miss > 0) {
                var hit_n: usize = 0;
                const use_stack = row_ids.len <= MAX_WARM_ROWS;
                const rr_buf: []i64 = if (use_stack) rem_rows_stack[0..row_ids.len] else blk: {
                    rem_rows_heap = try allocator.alloc(i64, row_ids.len);
                    break :blk rem_rows_heap.?;
                };
                const rd_buf: []usize = if (use_stack) rem_dst_stack[0..row_ids.len] else blk: {
                    rem_dst_heap = try allocator.alloc(usize, row_ids.len);
                    break :blk rem_dst_heap.?;
                };
                var rem_n: usize = 0;
                for (row_ids, 0..) |r, i| {
                    if (j.findReady(r)) |raw_hit| {
                        copyBf16Words(raw_hit, out[i * self.dim ..][0..self.dim]);
                        hit_n += 1;
                    } else {
                        rr_buf[rem_n] = r;
                        rd_buf[rem_n] = i;
                        rem_n += 1;
                    }
                }
                if (hit_n > 0) {
                    if (self.warm_rows) |w| _ = w.hits.fetchAdd(hit_n, .monotonic);
                    if (rem_n == 0) return;
                    rem_rows = rr_buf[0..rem_n];
                    rem_dst = rd_buf[0..rem_n];
                }
            }
        }
        const wide = rem_rows.len > engram_store.BatchPool.MAX_ROWS;
        const want_pool = if (wide and self.bf16 == null) plePrefillPrefetchEnabled() else true;
        const pooled = want_pool and self.pool != null and (self.bf16 != null or self.fd >= 0) and need <= engram_store.BatchPool.ROW_BUF;
        if (wide and self.bf16 == null) {
            notePrefillGatherArm(pooled, rem_rows.len, rem_rows.len, want_pool);
        }
        if (pooled and wide) {
            if (rem_dst) |dm| {
                var emit_ctx: Bf16WordMappedEmit = .{ .dim = self.dim, .out = out, .dst_map = dm };
                if (!try self.runWideBf16(self.pool.?, allocator, rem_rows, &emit_ctx, Bf16WordMappedEmit.emit)) {
                    return error.NgramReadFailed;
                }
            } else {
                var emit_ctx: Bf16WordEmit = .{ .dim = self.dim, .out = out };
                if (!try self.runWideBf16(self.pool.?, allocator, rem_rows, &emit_ctx, Bf16WordEmit.emit)) {
                    return error.NgramReadFailed;
                }
            }
            return;
        }
        if (pooled) {
            const p = self.pool.?;
            var start: usize = 0;
            while (start < rem_rows.len) : (start += engram_store.BatchPool.MAX_ROWS) {
                const end = @min(start + engram_store.BatchPool.MAX_ROWS, rem_rows.len);
                if (!p.runNarrow(self, preadSiteCb, 1, self.row_cache, rem_rows[start..end])) return error.NgramReadFailed;
                for (start..end) |i| {
                    const dst_i = if (rem_dst) |dm| dm[i] else i;
                    copyBf16Words(p.bufs[p.slotOf(i - start)][0..need], out[dst_i * self.dim ..][0..self.dim]);
                }
            }
            return;
        }
        var stack_raw: [engram_store.BatchPool.ROW_BUF]u8 = undefined;
        const heap_raw = if (need > stack_raw.len) try allocator.alloc(u8, need) else null;
        defer if (heap_raw) |h| allocator.free(h);
        const raw = if (heap_raw) |h| h else stack_raw[0..need];
        for (rem_rows, 0..) |r, i| {
            const dst_i = if (rem_dst) |dm| dm[i] else i;
            try self.readRowRaw(try self.checkedRow(r), raw);
            copyBf16Words(raw, out[dst_i * self.dim ..][0..self.dim]);
        }
    }

    /// One (row, region) pread into the pool's row buffer. False on an out-of-range row or short read.
    fn preadSite(self: *const NgramTable, row_id: i64, region: usize, buf: []u8) bool {
        if (row_id < 0) return false;
        const r: u64 = @intCast(row_id);
        if (r >= self.rows) return false;
        if (self.bf16) |*store| {
            const len = @as(usize, store.dim) * 2;
            if (region != 0 or len > buf.len) return false;
            store.readRowBytes(row_id, buf[0..len]) catch return false;
            return true;
        }
        if (self.bits == 16) {
            const len = @as(usize, self.dim) * 2;
            if (region != 0 or len > buf.len) return false;
            return engram_store.preadExact(self.fd, buf[0..len], self.w_off + r * len);
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        if (wl + 2 * sl > buf.len) return false;
        const off: u64, const dst: []u8 = switch (region) {
            0 => .{ self.w_off + r * wl, buf[0..wl] },
            1 => .{ self.s_off + r * sl, buf[wl .. wl + sl] },
            else => .{ self.b_off + r * sl, buf[wl + sl .. wl + 2 * sl] },
        };
        return engram_store.preadExact(self.fd, dst, off);
    }
};

/// Headroom-gated row capacity for `NgramRowCache`, paired with direct `pread` I/O that keeps the page
/// cache on ample-RAM hosts (`NgramTable.pageCacheEligible`) and bypasses it on tight ones.
/// Keeps RAM overhead modest (28–112 MiB quantized / 84–336 MiB BF16) while eliminating repeat 3-pread hits.
pub fn ngramRowCacheCapRows(ram_bytes: u64) u64 {
    return engram_store.tieredCacheCapRows(ram_bytes, &engram_store.default_single_table_tiers);
}

/// Pure helper honoring `SUSHI_ENGRAM_CACHE_ROWS` (`env.cache_rows`) over the RAM-tiered default.
pub fn ngramRowCacheCapRowsWithEnv(ram_bytes: u64, env: engram_store.EnvOverrides) u64 {
    return engram_store.tieredCacheCapRowsWithEnv(ram_bytes, &engram_store.default_single_table_tiers, env);
}

/// Effective `NgramRowCache` row capacity shared between the host-RAM bill (`ngramRowCacheBytes`)
/// and runtime table open (`NgramTable.openWithRamBytes` / `openBf16WithRamBytes`).
pub fn effectiveNgramRowCacheCapRows(ram_bytes: u64) u64 {
    return ngramRowCacheCapRowsWithEnv(ram_bytes, engram_store.envOverrides());
}

/// Effective host RAM ceiling for Qwen4 PLE caching, honoring `--memory-budget-gb` overrides.
pub fn ngramCacheRamBytes(config: *const model_mod.ModelConfig) u64 {
    const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
        config.expert_memory_budget_tenths
    else
        config.overrides.memory_budget_tenths;
    return engram_store.effectiveRamBytes(config.host_total_mem_bytes orelse status_mod.getTotalMemBytes(), tenths);
}

/// Pure host-memory bill for Qwen4 PLE `NgramRowCache` (unconditionally active on >= 32 GiB hosts or with `SUSHI_ENGRAM_CACHE_ROWS`).
pub fn ngramRowCacheBytes(config: *const model_mod.ModelConfig) u64 {
    return ngramRowCacheBytesWithEnv(config, config.engramOptions().pins);
}

/// Pure host-memory bill for Qwen4 PLE `NgramRowCache` with explicit environment overrides.
pub fn ngramRowCacheBytesWithEnv(config: *const model_mod.ModelConfig, env: engram_store.EnvOverrides) u64 {
    const geo = cacheGeometry(config);
    return geo.bytes(env.cache_rows orelse geo.auto_rows, false);
}

pub fn cacheGeometry(config: *const model_mod.ModelConfig) engram_store.CacheGeometry {
    if (config.ple_layer_idx < 0) return .{};
    if (config.ngram_size < 2 or config.ngram_size > MAX_NGRAM_SIZE) return .{};
    if (config.heads_per_ngram == 0 or config.heads_per_ngram > MAX_HEADS / (config.ngram_size - 1)) return .{};
    if (config.ngram_vocab_divisor == 0 or config.ngram_vocab_base < 2) return .{};
    const n_heads: u32 = (config.ngram_size - 1) * config.heads_per_ngram;
    const ple_dim: u32 = if (config.ple_embed_dim > 0) config.ple_embed_dim else config.hidden_size;
    const dim: u32 = ple_dim / n_heads;
    if (dim == 0) return .{};

    const hash = NgramHash.init(
        config.vocab_size,
        config.ngram_size,
        config.heads_per_ngram,
        config.ngram_vocab_base,
        config.ngram_vocab_divisor,
        config.ngram_seed,
        0,
        config.ngram_eos,
    ) catch return .{};

    const is_bf16 = config.ngram_sharded or config.ngramTableSource() != .quantized or
        (config.expert_layout == .bf16_fused and config.quant_bits == 0);
    const rb: u64 = if (config.ngramTableSource() == .quantized and config.ngram_row_bytes != 0) config.ngram_row_bytes else if (is_bf16)
        @as(u64, dim) * 2
    else blk: {
        const wcols: u64 = (@as(u64, dim) * 4 + 31) / 32;
        const scols: u64 = (@as(u64, dim) + 31) / 32;
        break :blk wcols * 4 + scols * 4;
    };

    if (rb > engram_store.BatchPool.ROW_BUF) return .{};
    return .{ .rows = .{ hash.total_rows, 0, 0, 0 }, .width = @intCast(rb), .min_rows = 256 << 10, .max_rows = 4 << 20, .auto_rows = ngramRowCacheCapRows(ngramCacheRamBytes(config)) };
}

/// Engagement lines: suppressed during plan recording (`plan_api.recording()`), and in live serving
/// logged at most once per `(arm, bucket)`.
/// Narrowest gather that is a genuine prefill chunk rather than a warmup forward.
pub const PREFILL_SAY_MIN_ROWS: usize = 1024;

/// [arm][bucket]: arm 0/1 = serial/pooled, bucket 0/1 = warmup/prefill width.
pub var ple_prefill_arm_said: [2][2]std.atomic.Value(bool) =
    .{ .{ .init(false), .init(false) }, .{ .init(false), .init(false) } };

/// The arm of the last prefill-width line: 0 none yet, 1 serial, 2 pooled.
pub var ple_prefill_last_arm = std.atomic.Value(u8).init(0);

/// [bucket]: 0/1 = warmup/prefill width for zero-syscall mapped gathers.
pub var ple_prefill_mapped_said: [2]std.atomic.Value(bool) = .{ .init(false), .init(false) };

fn noteMappedGatherArm(rows: usize, chunks: usize) void {
    if (plan_api.recording()) return;
    const bucket: usize = if (rows >= PREFILL_SAY_MIN_ROWS) 1 else 0;
    if (ple_prefill_mapped_said[bucket].swap(true, .monotonic)) return;
    const width: []const u8 = if (bucket == 1) "prefill width" else "warmup width";
    log.info("[qwen4] PLE prefill gather: MMAP zero-syscall ({s}: {d} rows, {d} chunks; read-only shared page-cache mapping)\n", .{ width, rows, chunks });
}

fn notePrefillGatherArm(pooled: bool, rows: usize, batch_rows: usize, want_pool: bool) void {
    if (plan_api.recording()) return;
    const arm: usize = if (pooled) 1 else 0;
    const bucket: usize = if (rows >= PREFILL_SAY_MIN_ROWS) 1 else 0;
    if (bucket == 1) {
        _ = ple_prefill_last_arm.swap(@intCast(arm + 1), .monotonic);
    }
    if (ple_prefill_arm_said[arm][bucket].swap(true, .monotonic)) return;
    const width: []const u8 = if (bucket == 1) "prefill width" else "warmup width";
    if (pooled) {
        const batches = (rows + batch_rows - 1) / batch_rows;
        log.info("[qwen4] PLE prefill gather: POOLED ({s}: {d} rows, {d} batches of {d}; direct pread + RowCache; QWEN4_PLE_PREFETCH_PREFILL=0 forces serial pread)\n", .{ width, rows, batches, batch_rows });
    } else {
        const why: []const u8 = if (want_pool) "no pool" else "QWEN4_PLE_PREFETCH_PREFILL=0";
        log.info("[qwen4] PLE prefill gather: SERIAL pread ({s}: {d} rows; {s}; unset QWEN4_PLE_PREFETCH_PREFILL for pooled)\n", .{ width, rows, why });
    }
}

/// Test seam for `QWEN4_PLE_PREFETCH_PREFILL` below.
pub var ple_prefill_prefetch_override: ?bool = null;

/// `QWEN4_PLE_PREFETCH_PREFILL`: absent or `1` = pooled via `BatchPool` (default), `0` = serial `pread`.
pub fn plePrefillPrefetchFromEnv(raw: ?[]const u8) bool {
    const r = raw orelse return true;
    if (r.len == 0) return true;
    return r[0] != '0';
}

fn plePrefillPrefetchEnabled() bool {
    if (ple_prefill_prefetch_override) |v| return v;
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v) |v| return v;
    const raw = std.c.getenv("QWEN4_PLE_PREFETCH_PREFILL");
    const enabled = plePrefillPrefetchFromEnv(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    S.v = enabled;
    return enabled;
}

pub fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

/// Module-owned state for one loaded qwen4_exp model: the n-gram hash and
/// the direct-I/O table. Non-null on `Trunk.arch_state.qwen4.model` => the arch is served
/// serially with speculation off (`ownsModuleDecodeState`), which is what
/// the per-request PLE/indexer state in `SSMCacheEntry.aux_state` needs
/// until the snapshot machinery carries it.
pub const Qwen4State = struct {
    hash: NgramHash,
    table: NgramTable,

    pub fn deinit(self: *Qwen4State) void {
        self.table.close();
    }
};

// ── tests ──

const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;

const Bf16GatherFixture = struct {
    const ROWS = 257;
    const DIM = 160;
    const DATA = 264;
    tmp: std.testing.TmpDir,
    bytes: []u8,
    table: NgramTable,

    fn init() !Bf16GatherFixture {
        const bytes = try testing.allocator.alloc(u8, DATA + ROWS * DIM * 2);
        errdefer testing.allocator.free(bytes);
        std.mem.writeInt(u64, bytes[0..8], DATA - 8, .little);
        @memset(bytes[8..DATA], ' ');
        const header = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"0\"}," ++
            "\"weight\":{\"dtype\":\"BF16\",\"shape\":[257,160],\"data_offsets\":[0,82240]}}";
        @memcpy(bytes[8..][0..header.len], header);
        for (0..ROWS * DIM) |i| std.mem.writeInt(u16, bytes[DATA + i * 2 ..][0..2], @truncate(i *% 73 +% 11), .little);
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const io = std.Io.Threaded.global_single_threaded.io();
        try tmp.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = bytes });
        var root: [std.fs.max_path_bytes]u8 = undefined;
        const len = try tmp.dir.realPath(io, &root);
        var full: [std.fs.max_path_bytes]u8 = undefined;
        const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{root[0..len]});
        return .{ .tmp = tmp, .bytes = bytes, .table = try NgramTable.open(path) };
    }

    fn deinit(self: *Bf16GatherFixture) void {
        self.table.close();
        self.tmp.cleanup();
        testing.allocator.free(self.bytes);
    }

    fn expectRows(self: *const Bf16GatherFixture, ids: []const i64, out: []const f32) !void {
        for (ids, 0..) |r, i| for (0..DIM) |c| {
            const at = DATA + (@as(usize, @intCast(r)) * DIM + c) * 2;
            const want = @as(u32, std.mem.readInt(u16, self.bytes[at..][0..2], .little)) << 16;
            try testing.expectEqual(want, @as(u32, @bitCast(out[i * DIM + c])));
        };
    }
};

/// 4-bit, group 32, dim 256, 4096 rows: realistic quantized table test image.
const QuantTableImage = struct {
    const ROWS: usize = 4096;
    const HDR: usize = 512;
    const W: usize = ROWS * 128;
    const SB: usize = ROWS * 16;

    fn build() ![]u8 {
        const buf = try testing.allocator.alloc(u8, 8 + HDR + W + 2 * SB);
        const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4096,32],\"data_offsets\":[0,524288]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4096,8],\"data_offsets\":[524288,589824]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4096,8],\"data_offsets\":[589824,655360]}}";
        std.mem.writeInt(u64, buf[0..8], HDR, .little);
        @memset(buf[8 .. 8 + HDR], ' ');
        @memcpy(buf[8..][0..header.len], header);
        for (buf[8 + HDR ..], 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
        return buf;
    }
};

test "ngram oversized bf16: first chunk uses one pool round and preserves every row bit" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    f.table.disablePageCache();
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(f32, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    const before = pool.runs.load(.monotonic);
    const wp_before = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(&ids, out);
    try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
    try testing.expectEqual(wp_before + Bf16GatherFixture.ROWS, pool.wide_preads.load(.monotonic));
    try f.expectRows(&ids, out);

    // Repeat wide gather hits RowCache heavily (256 slots across 32 Fibonacci-hashed sets for 257 rows).
    const wp_after = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(&ids, out);
    if (f.table.row_cache != null) {
        try testing.expect(pool.wide_preads.load(.monotonic) - wp_after < Bf16GatherFixture.ROWS / 4);
    }
    try f.expectRows(&ids, out);

    // Explicit serial override reads via serial pread with 0 pool runs.
    const before_serial = pool.runs.load(.monotonic);
    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    try f.table.gatherChecked(&ids, out);
    try testing.expectEqual(before_serial, pool.runs.load(.monotonic));
    try f.expectRows(&ids, out);

    // Narrow gather without RowCache uses the pool.
    if (f.table.row_cache) |rc| {
        rc.destroy();
        f.table.row_cache = null;
    }
    try f.table.gatherChecked(ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM]);
    try testing.expectEqual(before_serial + 1, pool.runs.load(.monotonic));
    try f.expectRows(ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM]);
}

test "ngram oversized bf16: each unique row is read once and duplicates keep their positions" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    f.table.disablePageCache();
    if (f.table.row_cache) |rc| {
        rc.destroy();
        f.table.row_cache = null;
    }
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(f32, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    const before = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(&ids, out);
    try testing.expectEqual(before + Bf16GatherFixture.ROWS, pool.wide_preads.load(.monotonic));
    try f.expectRows(&ids, out);

    @memset(&ids, Bf16GatherFixture.ROWS - 1);
    const next = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(ids[0..65], out[0 .. 65 * Bf16GatherFixture.DIM]);
    try testing.expectEqual(next + 1, pool.wide_preads.load(.monotonic));
    try f.expectRows(ids[0..65], out[0 .. 65 * Bf16GatherFixture.DIM]);

    // Opened tables hold no mmap VMA: without fd, gather fails cleanly with NgramReadFailed.
    const fd = f.table.fd;
    f.table.fd = -1;
    defer f.table.fd = fd;
    try expectError(error.NgramReadFailed, f.table.gatherChecked(&ids, out));
}

test "ngram raw bf16 gather needs only row references as workspace" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    f.table.disablePageCache();
    if (f.table.row_cache) |rc| {
        rc.destroy();
        f.table.row_cache = null;
    }
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(u16, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    var workspace: [ids.len * 16]u8 align(8) = undefined;
    var allocator = std.heap.FixedBufferAllocator.init(&workspace);
    for (0..2) |_| {
        const before = pool.runs.load(.monotonic);
        f.table.gatherBf16Checked(allocator.allocator(), &ids, out) catch |err| {
            std.debug.print("raw bf16 gather: {s} with a {d}-byte row-reference workspace\n", .{ @errorName(err), workspace.len });
            return err;
        };
        try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
        try testing.expectEqual(@as(u32, 0), pool.failed.load(.acquire));
        for (ids, 0..) |r, i| for (0..Bf16GatherFixture.DIM) |c| {
            const at = Bf16GatherFixture.DATA + (@as(usize, @intCast(r)) * Bf16GatherFixture.DIM + c) * 2;
            try testing.expectEqual(std.mem.readInt(u16, f.bytes[at..][0..2], .little), out[i * Bf16GatherFixture.DIM + c]);
        };
        std.mem.reverse(i64, &ids);
    }
    var empty: [0]u8 = .{};
    var no_workspace = std.heap.FixedBufferAllocator.init(&empty);
    const before = pool.runs.load(.monotonic);
    try f.table.gatherBf16Checked(no_workspace.allocator(), ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM]);
    try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), pool.failed.load(.acquire));
    for (ids[0..16], 0..) |r, i| for (0..Bf16GatherFixture.DIM) |c| {
        const at = Bf16GatherFixture.DATA + (@as(usize, @intCast(r)) * Bf16GatherFixture.DIM + c) * 2;
        try testing.expectEqual(std.mem.readInt(u16, f.bytes[at..][0..2], .little), out[i * Bf16GatherFixture.DIM + c]);
    };
    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    const serial = pool.runs.load(.monotonic);
    try f.table.gatherBf16Checked(no_workspace.allocator(), &ids, out);
    try testing.expectEqual(serial, pool.runs.load(.monotonic));
    for (ids, 0..) |r, i| for (0..Bf16GatherFixture.DIM) |c| {
        const at = Bf16GatherFixture.DATA + (@as(usize, @intCast(r)) * Bf16GatherFixture.DIM + c) * 2;
        try testing.expectEqual(std.mem.readInt(u16, f.bytes[at..][0..2], .little), out[i * Bf16GatherFixture.DIM + c]);
    };
    ple_prefill_prefetch_override = true;
    const floats = try testing.allocator.alloc(f32, out.len);
    defer testing.allocator.free(floats);
    try f.table.gatherChecked(&ids, floats);
    try testing.expectEqual(@as(u32, 0), pool.failed.load(.acquire));
    try f.expectRows(&ids, floats);
}

test "ngram hash reproduces the reference multipliers, primes and offsets" {
    const h = try NgramHash.init(248320, 3, 8, 20_000_000, 128, 1234, 0, 248044);
    try testing.expectEqual(@as(i64, 23703573157769), h.multipliers[0]);
    try testing.expectEqual(@as(i64, 20109073645365), h.multipliers[1]);
    try testing.expectEqual(@as(i64, 8052911324071), h.multipliers[2]);
    try testing.expectEqual(@as(i64, 20000003), h.vocab[0]);
    try testing.expectEqual(@as(i64, 20000171), h.vocab[15]);
    try testing.expectEqual(@as(i64, 300001275), h.offsets[15]);
    try testing.expectEqual(@as(u64, 320001536), h.total_rows);
}

test "ngram row ids match the reference on an eos-split history" {
    // Reference (modeling_qwen4_exp.py, run in python): history
    // [eos, eos | 5, 7, eos, 9, 11]; shifts reset across the eos.
    const h = try NgramHash.init(248320, 3, 8, 20_000_000, 128, 1234, 0, 248044);
    const prev = [_]u32{ 248044, 248044 };
    const ids = [_]u32{ 5, 7, 248044, 9, 11 };
    var out: [5 * 16]i64 = undefined;
    h.rowIds(&prev, &ids, &out);
    const want = [5][16]i64{
        .{ 15389869, 39778609, 55713969, 62213332, 88817728, 118483999, 133731511, 155458159, 179763390, 197956758, 205378969, 220499474, 242466248, 265658744, 293662119, 315720898 },
        .{ 12441580, 26378836, 53347667, 75104214, 99467174, 114254887, 126436461, 156012011, 169119442, 187827161, 214803956, 239809754, 242938905, 266427765, 294337448, 314484167 },
        .{ 10204458, 27984170, 41283776, 68842151, 85621153, 118821647, 129504214, 158727320, 176298516, 181690702, 206665473, 238343128, 252151767, 267018740, 285543023, 319927855 },
        .{ 18043673, 37626835, 51159316, 78294604, 94015356, 106720349, 136526052, 144330141, 176817901, 186368539, 203707490, 230017629, 247662678, 266533413, 293096193, 307951937 },
        .{ 10041117, 28960672, 48420531, 71664411, 83016360, 106800418, 122476460, 150044571, 163654473, 184259024, 206781966, 224776026, 248853488, 273290488, 294849492, 303242927 },
    };
    for (want, 0..) |row, t| {
        for (row, 0..) |v, i| try testing.expectEqual(v, out[t * 16 + i]);
    }
}

test "ngram table row dequant follows the MLX affine nibble layout" {
    // Two rows, dim 32, 4-bit, one group: word k packs elements 8k..8k+7,
    // element i at nibble i % 8.
    var buf: [8 + 512 + 2 * 16 + 2 * 2 + 2 * 2]u8 = undefined;
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[32,36]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[36,40]}}";
    var hdr: [512]u8 = @splat(' ');
    @memcpy(hdr[0..header.len], header);
    std.mem.writeInt(u64, buf[0..8], 512, .little);
    @memcpy(buf[8..520], &hdr);
    const data = buf[520..];
    // row 0: elements 0..31 = i % 16; row 1: all 3
    var i: u32 = 0;
    while (i < 4) : (i += 1) {
        var w: u32 = 0;
        var j: u32 = 0;
        while (j < 8) : (j += 1) w |= ((i * 8 + j) % 16) << @intCast(j * 4);
        std.mem.writeInt(u32, data[i * 4 ..][0..4], w, .little);
        std.mem.writeInt(u32, data[16 + i * 4 ..][0..4], 0x33333333, .little);
    }
    // scales: row0 = 0.5 (bf16 0x3F00), row1 = 2.0 (0x4000); biases: row0 = 1.0 (0x3F80), row1 = -1 (0xBF80)
    std.mem.writeInt(u16, data[32..34], 0x3F00, .little);
    std.mem.writeInt(u16, data[34..36], 0x4000, .little);
    std.mem.writeInt(u16, data[36..38], 0x3F80, .little);
    std.mem.writeInt(u16, data[38..40], 0xBF80, .little);
    var t = try NgramTable.parse(buf.len, buf[8..520], 520);
    t.inline_bytes = &buf;
    try testing.expectEqual(@as(u32, 32), t.dim);
    var out: [32]f32 = undefined;
    try t.row(0, &out);
    try testing.expectEqual(@as(f32, 1.0), out[0]);
    try testing.expectEqual(@as(f32, 0.5 * 7 + 1.0), out[7]);
    try testing.expectEqual(@as(f32, 0.5 * 15 + 1.0), out[31]);
    try t.row(1, &out);
    try testing.expectEqual(@as(f32, 5.0), out[13]);
}

test "ngram table row dequant reads the dense mx.quantize packing at every width" {
    // mx.quantize packs element i at bit offset i*bits of the little-endian
    // u32 stream (wcols = dim*bits/32); at 3/5/6 bits elements straddle words.
    // dim 32, one group, q[i] = i % 4, scale 1, bias 0 => out[i] == i % 4.
    inline for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        const wcols = 32 * bits / 32;
        var packed_words: [8]u32 = @splat(0);
        var i: u32 = 0;
        while (i < 32) : (i += 1) {
            const off = i * bits;
            const q: u64 = i % 4;
            const w = off / 32;
            packed_words[w] |= @truncate(q << @intCast(off % 32));
            if (off % 32 + bits > 32) packed_words[w + 1] |= @truncate(q >> @intCast(32 - off % 32));
        }
        var hbuf: [256]u8 = undefined;
        const header = try std.fmt.bufPrint(&hbuf, "{{\"__metadata__\":{{\"bits\":\"{d}\",\"group_size\":\"32\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[1,{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[{d},{d}]}}}}", .{ bits, wcols, wcols * 4, wcols * 4, wcols * 4 + 2, wcols * 4 + 2, wcols * 4 + 4 });
        const total = 8 + 256 + wcols * 4 + 4;
        const buf = try testing.allocator.alloc(u8, total);
        defer testing.allocator.free(buf);
        @memset(buf, ' ');
        std.mem.writeInt(u64, buf[0..8], 256, .little);
        @memcpy(buf[8 .. 8 + header.len], header);
        const data = buf[264..];
        for (0..wcols) |w| std.mem.writeInt(u32, data[w * 4 ..][0..4], packed_words[w], .little);
        std.mem.writeInt(u16, data[wcols * 4 ..][0..2], 0x3F80, .little);
        std.mem.writeInt(u16, data[wcols * 4 + 2 ..][0..2], 0, .little);
        var t = try NgramTable.parse(buf.len, buf[8..264], 264);
        t.inline_bytes = buf;
        var out: [32]f32 = undefined;
        try t.row(0, &out);
        for (out, 0..) |v, k| try testing.expectEqual(@as(f32, @floatFromInt(k % 4)), v);
    }
}

test "ngram prefill prefetch env defaults on and respects QWEN4_PLE_PREFETCH_PREFILL=0" {
    try testing.expect(plePrefillPrefetchFromEnv(null));
    try testing.expect(plePrefillPrefetchFromEnv(""));
    try testing.expect(plePrefillPrefetchFromEnv("1"));
    try testing.expect(!plePrefillPrefetchFromEnv("0"));
}

test "ngram prefill gather: 4096 rows through the pool equal the direct pread walk" {
    // 4-bit, group 32, dim 32 -> wcols 4 u32, scols 1. 4096 rows = 64 pool batches.
    const ROWS: usize = 4096;
    const HDR: usize = 512;
    const W: usize = ROWS * 16;
    const SB: usize = ROWS * 2;
    const buf = try testing.allocator.alloc(u8, 8 + HDR + W + 2 * SB);
    defer testing.allocator.free(buf);
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[4096,4],\"data_offsets\":[0,65536]}," ++
        "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4096,1],\"data_offsets\":[65536,73728]}," ++
        "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4096,1],\"data_offsets\":[73728,81920]}}";
    std.mem.writeInt(u64, buf[0..8], HDR, .little);
    @memset(buf[8 .. 8 + HDR], ' ');
    @memcpy(buf[8..][0..header.len], header);
    for (buf[8 + HDR ..], 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);

    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    if (t.row_cache) |rc| {
        rc.destroy();
        t.row_cache = null;
    }
    const pool = t.pool orelse return error.SkipZigTest;
    try testing.expectEqual(@as(u32, 32), t.dim);

    const ids = try testing.allocator.alloc(i64, ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ROWS);
    const ref = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(ref);
    const got = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(got);

    ple_prefill_last_arm.store(0, .monotonic);
    ple_prefill_arm_said[0][0].store(false, .monotonic);
    ple_prefill_arm_said[0][1].store(false, .monotonic);
    ple_prefill_arm_said[1][0].store(false, .monotonic);
    ple_prefill_arm_said[1][1].store(false, .monotonic);
    const said = struct {
        fn f(arm: usize, bucket: usize) bool {
            return ple_prefill_arm_said[arm][bucket].load(.monotonic);
        }
    }.f;

    // Explicit serial override: serial pread walk, no pool round.
    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    const before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, ref);
    try testing.expectEqual(before, pool.runs.load(.monotonic));
    try testing.expect(said(0, 1));
    try testing.expect(!said(0, 0));
    try testing.expect(!said(1, 1) and !said(1, 0));

    // Default direct F_NOCACHE=1 mode: rides the pool unconditionally.
    ple_prefill_prefetch_override = null;
    try t.gatherChecked(ids, got);
    try testing.expectEqual(before + ROWS / engram_store.BatchPool.MAX_ROWS, pool.runs.load(.monotonic));
    try testing.expect(said(1, 1));
    try testing.expect(!said(1, 0));
    try testing.expectEqualSlices(f32, ref, got);

    // Explicit on/off toggle preserves bit-identical output.
    ple_prefill_prefetch_override = false;
    const forced_off = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, got);
    try testing.expectEqual(forced_off, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
    ple_prefill_prefetch_override = true;
    try t.gatherChecked(ids, got);
    try testing.expectEqual(forced_off + ROWS / engram_store.BatchPool.MAX_ROWS, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    // A wide-but-short gather (> MAX_ROWS, < PREFILL_SAY_MIN_ROWS) reports the warmup bucket.
    const warm = ids[0..128];
    const w_out = try testing.allocator.alloc(f32, warm.len * t.dim);
    defer testing.allocator.free(w_out);
    try t.gatherChecked(warm, w_out);
    try testing.expect(said(1, 0));
    try testing.expectEqualSlices(f32, got[0 .. warm.len * t.dim], w_out);

    // Narrow decode/verify gathers always use the pool even when QWEN4_PLE_PREFETCH_PREFILL=0.
    const serial_warm_before = said(0, 0);
    const dec = ids[0..16];
    const d_ref = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_ref);
    const d_got = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_got);
    ple_prefill_prefetch_override = false;
    const dec_before = pool.runs.load(.monotonic);
    try t.gatherChecked(dec, d_ref);
    try testing.expectEqual(dec_before + 1, pool.runs.load(.monotonic));
    ple_prefill_prefetch_override = true;
    try t.gatherChecked(dec, d_got);
    try testing.expectEqualSlices(f32, d_ref, d_got);
    try testing.expectEqual(serial_warm_before, said(0, 0));
    try t.gatherChecked(ids, got);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(got));
}

test "ngram prefill gather: unconditional F_NOCACHE=1 pools on first miss and serves repeats from RowCache" {
    // 4-bit, group 32, dim 32: 256 rows, 4 pool batches.
    const ROWS: usize = 256;
    const HDR: usize = 512;
    const W: usize = ROWS * 16;
    const SB: usize = ROWS * 2;
    const buf = try testing.allocator.alloc(u8, 8 + HDR + W + 2 * SB);
    defer testing.allocator.free(buf);
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[256,4],\"data_offsets\":[0,4096]}," ++
        "\"scales\":{\"dtype\":\"BF16\",\"shape\":[256,1],\"data_offsets\":[4096,4608]}," ++
        "\"biases\":{\"dtype\":\"BF16\",\"shape\":[256,1],\"data_offsets\":[4608,5120]}}";
    std.mem.writeInt(u64, buf[0..8], HDR, .little);
    @memset(buf[8 .. 8 + HDR], ' ');
    @memcpy(buf[8..][0..header.len], header);
    for (buf[8 + HDR ..], 0..) |*b, i| b.* = @truncate(i *% 29 +% 3);

    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);

    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    const pool = t.pool orelse return error.SkipZigTest;
    try testing.expect(t.row_cache != null);
    const ids = try testing.allocator.alloc(i64, ROWS);
    defer testing.allocator.free(ids);
    // 64 unique rows spread across 4 batches (16 new rows/batch) and 32 Fibonacci-hashed 8-way sets (max 4/set).
    for (ids, 0..) |*r, i| r.* = @intCast((i / 4) % 64);
    const out = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(out);
    const ref = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(ref);

    // First wide gather pools and populates RowCache.
    const cold = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out);
    try testing.expectEqual(cold + ROWS / engram_store.BatchPool.MAX_ROWS, pool.runs.load(.monotonic));

    // Repeat gather: 100% RowCache hit, 0 new pool runs!
    const warm = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, ref);
    try testing.expectEqual(warm, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, out, ref);
}

test "ngram table: a bf16 .bin gathers rows serially and through the pool" {
    // bits 16 = raw bf16 rows: one region, no scales or biases.
    const ROWS: usize = 128;
    const DIM: usize = 32;
    const HDR: usize = 256;
    const buf = try testing.allocator.alloc(u8, 8 + HDR + ROWS * DIM * 2);
    defer testing.allocator.free(buf);
    const header = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"0\"}," ++
        "\"weight\":{\"dtype\":\"BF16\",\"shape\":[128,32],\"data_offsets\":[0,8192]}}";
    std.mem.writeInt(u64, buf[0..8], HDR, .little);
    @memset(buf[8 .. 8 + HDR], ' ');
    @memcpy(buf[8..][0..header.len], header);
    for (buf[8 + HDR ..], 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);

    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    try testing.expectEqual(@as(u32, DIM), t.dim);
    try testing.expectEqual(@as(u32, 16), t.bits);
    try testing.expectEqual(@as(u64, ROWS), t.rows);

    const ids = try testing.allocator.alloc(i64, ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 53) % ROWS);
    const want = try testing.allocator.alloc(f32, ROWS * DIM);
    defer testing.allocator.free(want);
    for (ids, 0..) |r, i| {
        const rowb = buf[8 + HDR + @as(usize, @intCast(r)) * DIM * 2 ..][0 .. DIM * 2];
        for (0..DIM) |c| want[i * DIM + c] = bf16ToF32(std.mem.readInt(u16, rowb[c * 2 ..][0..2], .little));
    }
    const got = try testing.allocator.alloc(f32, ROWS * DIM);
    defer testing.allocator.free(got);

    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    try t.gatherChecked(ids, got);
    try testing.expectEqualSlices(f32, want, got);

    const pool = t.pool orelse return error.SkipZigTest;
    ple_prefill_prefetch_override = true;
    const before = pool.runs.load(.monotonic);
    @memset(got, 0);
    try t.gatherChecked(ids, got);
    try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, want, got);
}

test "qwen4 bf16 ngram table opens checkpoint shards" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const key1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[8,16]}}}}", .{ key0, key1 });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 16);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const values = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&values));
    try tmp.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"table.safetensors\",\"{s}\":\"table.safetensors\"}}}}", .{ key0, key1 });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var table = try NgramTable.openBf16(t.allocator, path_buf[0..path_len]);
    defer table.close();
    table.disablePageCache();
    try t.expectEqual(@as(u32, 16), table.bits);
    try t.expect(table.pool != null);
    const runs_before = table.pool.?.runs.load(.monotonic);
    var out: [4]f32 = undefined;
    try table.gatherChecked(&.{ 1, 2 }, &out);
    try t.expectEqual(runs_before + 1, table.pool.?.runs.load(.monotonic));
    try t.expectEqualSlices(f32, &.{ 3.0, 4.0, 5.0, 6.0 }, &out);
    // Direct zero-copy BF16 word gather (narrow and wide > MAX_ROWS).
    var out_bf16: [4]u16 = undefined;
    try table.gatherBf16Checked(t.allocator, &.{ 1, 2 }, &out_bf16);
    try t.expectEqualSlices(u16, &.{ 0x4040, 0x4080, 0x40a0, 0x40c0 }, &out_bf16);
    var wide_ids: [80]i64 = undefined;
    for (&wide_ids, 0..) |*id, i| id.* = @intCast(i % 4);
    var wide_bf16: [80 * 2]u16 = undefined;
    try table.gatherBf16Checked(t.allocator, &wide_ids, &wide_bf16);
    for (0..80) |i| {
        const r = i % 4;
        try t.expectEqual(values[r * 2], wide_bf16[i * 2]);
        try t.expectEqual(values[r * 2 + 1], wide_bf16[i * 2 + 1]);
    }
    table.pool.?.destroy();
    table.pool = null;
    _ = std.c.close(table.bf16.?.files[0].fd);
    table.bf16.?.files[0].fd = -1;
    try expectError(error.NgramReadFailed, table.gatherChecked(&.{0}, out[0..2]));
    try expectError(error.NgramReadFailed, table.gatherBf16Checked(t.allocator, &.{0}, out_bf16[0..2]));
}

test "ngram narrow decode/verify gather: pooled preads and RowCache match serial bit-for-bit" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    const pool = t.pool orelse return error.SkipZigTest;

    const small_ids = [_]i64{ 0, 17, 1024, 4095 };
    var ids: [64]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i *% 61 +% 3) % QuantTableImage.ROWS);
    const ref_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(ref_f32);
    const got_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(got_f32);
    const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(ref_bf16);
    const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(got_bf16);

    if (t.row_cache) |rc| {
        rc.destroy();
        t.row_cache = null;
    }
    const r0 = pool.runs.load(.monotonic);
    try t.gatherChecked(&small_ids, ref_f32[0 .. small_ids.len * t.dim]);
    try testing.expectEqual(r0 + 1, pool.runs.load(.monotonic));
    try t.gatherChecked(&ids, ref_f32);
    try testing.expectEqual(r0 + 2, pool.runs.load(.monotonic));
    for (ref_f32, ref_bf16) |v, *b| b.* = NgramTable.f32ToBf16(v);

    // Stress test capped BatchPool narrow dispatch back-to-back with varying active counts
    // (plus empty 0-work early return) to ensure no deadlocks or lost wakeups.
    {
        const runs_before_zero = pool.runs.load(.monotonic);
        try testing.expect(pool.runNarrow(&t, NgramTable.preadSiteCb, 3, null, &.{}));
        try testing.expectEqual(runs_before_zero, pool.runs.load(.monotonic));
        const counts = [_]usize{ 1, 2, 4, 16, 1, 4, 16, 1 };
        for (0..25) |_| {
            for (counts) |cnt| {
                try t.gatherQuantToBf16Checked(ids[0..cnt], got_bf16[0 .. cnt * t.dim]);
                try testing.expectEqualSlices(u16, ref_bf16[0 .. cnt * t.dim], got_bf16[0 .. cnt * t.dim]);
            }
        }
        var t16 = t;
        t16.bits = 16;
        t16.row_cache = null;
        var small_r: [48]i64 = undefined;
        for (&small_r, 0..) |*r, i| r.* = @intCast(i);
        const actives = [_]usize{ 1, 4, 12, 48, 1, 12, 4, 48 };
        for (0..25) |_| {
            for (actives) |act| try testing.expect(pool.runNarrow(&t16, NgramTable.preadSiteCb, 1, null, small_r[0..act]));
        }
    }

    // Direct F_NOCACHE=1 + RowCache: repeat narrow gathers hit RAM with 0 pool runs bit-identically.
    try testing.expect(t.enableRowCache(testing.allocator, 256));
    const r_miss = pool.runs.load(.monotonic);
    try t.gatherChecked(&ids, got_f32);
    try testing.expectEqual(r_miss + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref_f32, got_f32);

    const r_hit = pool.runs.load(.monotonic);
    @memset(got_f32, 0);
    @memset(got_bf16, 0);
    try t.gatherChecked(&ids, got_f32);
    try t.gatherQuantToBf16Checked(&ids, got_bf16);
    try testing.expectEqual(r_hit, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
}

fn ngramTestParse(header: []const u8, data_bytes: usize) !NgramTable {
    const hlen: usize = 512;
    std.debug.assert(header.len <= hlen);
    return NgramTable.parse(8 + hlen + data_bytes, header, 8 + hlen);
}

/// rows 4, dim 64, 4-bit, group 32 => wcols 8, scols 2; w 128 B, s/b 16 B each.
const NGRAM_GOOD_HEADER =
    "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"}," ++
    "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
    "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
    "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}";
const NGRAM_GOOD_BYTES = 160;

test "ngram table header: a missing or wrong-typed field is a named error, never a trap" {
    const t = try ngramTestParse(NGRAM_GOOD_HEADER, NGRAM_GOOD_BYTES);
    try testing.expectEqual(@as(u64, 4), t.rows);
    try testing.expectEqual(@as(u32, 64), t.dim);
    try testing.expectEqual(@as(u32, 4), t.bits);

    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":4,\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"format\":\"pt\",\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
}

test "ngram table header: bits must be a width mx.quantize actually ships" {
    try expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"32\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,64],\"data_offsets\":[0,1024]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[1024,1040]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[1040,1056]}}",
        1056,
    ));
    try expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"7\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,14],\"data_offsets\":[0,224]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[224,240]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[240,256]}}",
        256,
    ));
    try expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"0\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        160,
    ));
}

test "ngram table header: every region is bounded, sized by its own shape and disjoint" {
    // Weight region too small for rows x wcols x 4.
    try expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,64]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    // Scales overlapping the weights.
    try expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[120,136]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[0,8],\"data_offsets\":[0,0]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[0,2],\"data_offsets\":[0,0]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[0,2],\"data_offsets\":[0,0]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[128,136]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try expectError(error.NgramTableTruncated, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[400,416]}}",
        NGRAM_GOOD_BYTES,
    ));
}

test "NgramHash.init refuses a config past its fixed arrays instead of asserting" {
    try expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 9, 8, 20_000_000, 128, 1234, 0, 248044));
    try expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 1, 8, 20_000_000, 128, 1234, 0, 248044));
    try expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 5, 16, 20_000_000, 128, 1234, 0, 248044));
    try expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 3, 0, 20_000_000, 128, 1234, 0, 248044));
    try expectError(error.InvalidQwen4NgramVocab, NgramHash.init(248320, 3, 8, 20_000_000, 0, 1234, 0, 248044));
    const wide = try NgramHash.init(248320, 5, 8, 20_000_000, 128, 1234, 0, 248044);
    try testing.expectEqual(@as(u32, 32), wide.n_heads);
}

test "n-gram head count overflow is refused by the hash" {
    try expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 3, 2147483656, 20_000_000, 128, 1234, 0, 248044));
}

test "ngram gatherChecked handles bf16 safetensors shard with dim > 256 without ROW_BUF overflow" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Valid BF16 safetensors n-gram shard with dim = 320 (row_bytes = 640 > BatchPool.ROW_BUF = 512).
    const dim: usize = 320;
    const rows: usize = 4;
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const data_bytes = rows * dim * 2;
    const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, rows, dim, data_bytes });
    defer a.free(header);
    const file_bytes = try a.alloc(u8, 8 + header.len + data_bytes);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    @memset(file_bytes[8 + header.len ..], 0);
    // Write bf16 1.0 (0x3f80) to row 2, col 319.
    std.mem.writeInt(u16, file_bytes[8 + header.len + (2 * dim + 319) * 2 ..][0..2], 0x3f80, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard0.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shard0.safetensors\"}}}}", .{key0});
    defer a.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var table = try NgramTable.openBf16(a, path_buf[0..path_len]);
    defer table.close();
    table.disablePageCache();

    const out_u16 = try a.alloc(u16, 2 * dim);
    defer a.free(out_u16);
    try table.gatherBf16Checked(a, &.{ 0, 2 }, out_u16);
    try testing.expectEqual(@as(u16, 0x3f80), out_u16[dim + 319]);

    const out_f32 = try a.alloc(f32, 2 * dim);
    defer a.free(out_f32);
    try table.gatherChecked(&.{ 0, 2 }, out_f32);
    try testing.expectEqual(@as(f32, 1.0), out_f32[dim + 319]);
}

test "ngram BatchPool: condvar completion handles 1..48 concurrent workers with caller_participates=false without lost wakeup or deadlock" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    ple_prefill_prefetch_override = true;
    defer ple_prefill_prefetch_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    if (t.row_cache) |rc| {
        rc.destroy();
        t.row_cache = null;
    }
    const pool = t.pool orelse return error.TestExpectedPool;
    // Force immediate condvar sleep on every round to stress lost-wakeup races across varying active counts.
    pool.caller_participates = false;

    var ids: [64]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i *% 79 +% 5) % QuantTableImage.ROWS);
    const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(ref_bf16);
    const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(got_bf16);
    for (ids, 0..) |r, i| try t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);

    const counts = [_]usize{ 1, 2, 3, 4, 8, 16, 32, 64 };
    for (0..30) |_| {
        for (counts) |cnt| {
            try t.gatherQuantToBf16Checked(ids[0..cnt], got_bf16[0 .. cnt * t.dim]);
            try testing.expectEqualSlices(u16, ref_bf16[0 .. cnt * t.dim], got_bf16[0 .. cnt * t.dim]);
        }
    }
    try testing.expect(pool.condvar_waits.load(.monotonic) > 0);
}

test "ngram BatchPool: narrow pooled batch sorts and dedups row IDs ascending and scatters bit-identically" {
    // 1. Direct planSortedUnique verification on unsorted duplicate inputs.
    const raw_ids = [_]i64{ 42, 7, 42, 100, 7, 1, 100, 7 };
    var unique: [engram_store.BatchPool.MAX_ROWS]i64 = undefined;
    var slots: [engram_store.BatchPool.MAX_ROWS]u8 = undefined;
    const n_unique = engram_store.BatchPool.planSortedUnique(&raw_ids, &unique, &slots);
    try testing.expectEqual(@as(usize, 4), n_unique);
    try testing.expectEqualSlices(i64, &.{ 1, 7, 42, 100 }, unique[0..n_unique]);
    for (raw_ids, 0..) |r, i| try testing.expectEqual(r, unique[slots[i]]);

    // 2. End-to-end quantized gather with heavy duplicates in reverse/scrambled order:
    //    only unique_rows * 3 preads are issued, and both f32 and bf16 outputs match serial bit-for-bit.
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    ple_prefill_prefetch_override = true;
    defer ple_prefill_prefetch_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    const pool = t.pool orelse return error.TestExpectedPool;

    const palette = [_]i64{ 3999, 17, 2048, 0, 1024, 513, 3000 };
    var ids: [64]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = palette[(i * 5 + 3) % palette.len];

    const ref_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(ref_f32);
    const got_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(got_f32);
    const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(ref_bf16);
    const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(got_bf16);
    for (ids, 0..) |r, i| {
        try t.row(@intCast(r), ref_f32[i * t.dim ..][0..t.dim]);
        try t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);
    }

    const preads0 = pool.narrow_preads.load(.monotonic);
    try t.gatherChecked(&ids, got_f32);
    try testing.expectEqual(preads0 + palette.len * 3, pool.narrow_preads.load(.monotonic));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_f32), std.mem.sliceAsBytes(got_f32));

    // With RowCache active on >= 32 GiB, repeat narrow gather hits RAM with 0 new preads;
    // with RowCache cleared, gatherQuantToBf16Checked also dedups to palette.len * 3 preads.
    if (t.row_cache) |rc| {
        const preads_cached = pool.narrow_preads.load(.monotonic);
        try t.gatherQuantToBf16Checked(&ids, got_bf16);
        try testing.expectEqual(preads_cached, pool.narrow_preads.load(.monotonic));
        try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
        rc.destroy();
        t.row_cache = null;
    }

    const preads1 = pool.narrow_preads.load(.monotonic);
    @memset(got_bf16, 0);
    try t.gatherQuantToBf16Checked(&ids, got_bf16);
    try testing.expectEqual(preads1 + palette.len * 3, pool.narrow_preads.load(.monotonic));
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

    // 3. Negative and out-of-range row IDs fail cleanly without panicking or reading past the region.
    var raw_buf: [engram_store.BatchPool.ROW_BUF]u8 = undefined;
    try testing.expect(!t.preadSite(-1, 0, &raw_buf));
    try testing.expect(!t.preadSite(@intCast(t.rows), 0, &raw_buf));
    try testing.expect(!pool.runNarrow(&t, NgramTable.preadSiteCb, 3, null, &.{ -1, 0 }));
    try testing.expect(!pool.runNarrow(&t, NgramTable.preadSiteCb, 3, null, &.{ @intCast(t.rows), 0 }));
}

test "ngram row cache: headroom gating and quantized and bf16 caches eliminate repeat SSD preads" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRows(0));
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRows(16 * gib));
    try testing.expectEqual(@as(u64, 256 << 10), ngramRowCacheCapRows(32 * gib));
    try testing.expectEqual(@as(u64, 512 << 10), ngramRowCacheCapRows(64 * gib));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRows(128 * gib));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRows(512 * gib));

    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;

    // 1. Quantized table: auto-enables RowCache on >= 32 GiB, stays null on < 32 GiB;
    //    repeat gathers hit RAM with 0 narrow_preads and 0 pool wakeups.
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    status_mod.shared().total_mem_override = 16 * gib;
    {
        var tight = try NgramTable.open(path);
        defer tight.close();
        try testing.expect(tight.row_cache == null);
    }

    status_mod.shared().total_mem_override = 64 * gib;
    {
        var t = try NgramTable.open(path);
        defer t.close();
        t.disablePageCache();
        try testing.expect(t.row_cache != null);
        // Re-bind with testing.allocator to prove zero leaks on close().
        try testing.expect(t.enableRowCache(testing.allocator, 256));
        const pool = t.pool orelse return error.TestExpectedPool;

        var ids: [32]i64 = undefined;
        for (&ids, 0..) |*r, i| r.* = @intCast((i * 11 + 3) % 64);
        const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
        defer testing.allocator.free(ref_bf16);
        const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
        defer testing.allocator.free(got_bf16);
        for (ids, 0..) |r, i| try t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);

        const runs0 = pool.runs.load(.monotonic);
        const preads0 = pool.narrow_preads.load(.monotonic);
        try t.gatherQuantToBf16Checked(&ids, got_bf16);
        try testing.expectEqual(runs0 + 1, pool.runs.load(.monotonic));
        try testing.expect(pool.narrow_preads.load(.monotonic) > preads0);
        try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

        // Second identical gather: 100% cache hit -> 0 new runs, 0 new preads!
        const runs1 = pool.runs.load(.monotonic);
        const preads1 = pool.narrow_preads.load(.monotonic);
        @memset(got_bf16, 0);
        try t.gatherQuantToBf16Checked(&ids, got_bf16);
        try testing.expectEqual(runs1, pool.runs.load(.monotonic));
        try testing.expectEqual(preads1, pool.narrow_preads.load(.monotonic));
        try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
    }

    // 2. Sharded BF16 store (`F_NOCACHE=1`): auto-enables RowCache; wide gather hits 100% on repeat.
    {
        const a = testing.allocator;
        var tmp2 = testing.tmpDir(.{});
        defer tmp2.cleanup();
        const n_rows: usize = 32;
        const dim: usize = 4;
        const key0 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight";
        const data_bytes = n_rows * dim * 2;
        const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, n_rows, dim, data_bytes });
        defer a.free(header);
        const file_bytes = try a.alloc(u8, 8 + header.len + data_bytes);
        defer a.free(file_bytes);
        std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
        @memcpy(file_bytes[8 .. 8 + header.len], header);
        for (0..n_rows * dim) |idx| std.mem.writeInt(u16, file_bytes[8 + header.len + idx * 2 ..][0..2], @truncate(0x3F80 +% idx *% 13), .little);
        try tmp2.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = file_bytes });
        const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"table.safetensors\"}}}}", .{key0});
        defer a.free(index);
        try tmp2.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
        var root2: [std.fs.max_path_bytes]u8 = undefined;
        const len2 = try tmp2.dir.realPath(io, &root2);

        status_mod.shared().total_mem_override = 64 * gib;
        var tbl = try NgramTable.openBf16(a, root2[0..len2]);
        defer tbl.close();
        tbl.disablePageCache();
        try testing.expect(tbl.row_cache != null);
        const pool = tbl.pool orelse return error.TestExpectedPool;

        const unique_rows: usize = 16; // 16 rows across 4 Fibonacci-hashed 8-way sets (max 5/set) fit with zero evictions.
        var wide_ids: [80]i64 = undefined;
        for (&wide_ids, 0..) |*r, i| r.* = @intCast((i * 7 + 5) % unique_rows);
        var out_w1: [80 * dim]u16 = undefined;
        var out_w2: [80 * dim]u16 = undefined;
        var out_f: [80 * dim]f32 = undefined;

        const wp0 = pool.wide_preads.load(.monotonic);
        try tbl.gatherBf16Checked(a, &wide_ids, &out_w1);
        try testing.expectEqual(wp0 + unique_rows, pool.wide_preads.load(.monotonic));

        // Repeat wide gather (both words and floats): 100% RowCache hit, 0 SSD preads, 0 pool wakeups!
        const runs_after = pool.runs.load(.monotonic);
        const wp1 = pool.wide_preads.load(.monotonic);
        try tbl.gatherBf16Checked(a, &wide_ids, &out_w2);
        try tbl.gatherChecked(&wide_ids, &out_f);
        try testing.expectEqual(runs_after, pool.runs.load(.monotonic));
        try testing.expectEqual(wp1, pool.wide_preads.load(.monotonic));
        try testing.expectEqualSlices(u16, &out_w1, &out_w2);
        for (out_w1, out_f) |w, f| try testing.expectEqual(bf16ToF32(w), f);
    }
}

test "ngram EngramStore integration: scan-resistant RowCache, SUSHI_ENGRAM_THREADS cap, and 0-thread lazy open" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    const saved_threads = engram_store.parThreadsOverride().*;
    defer engram_store.parThreadsOverride().* = saved_threads;
    const saved_pf = ple_prefill_prefetch_override;
    defer ple_prefill_prefetch_override = saved_pf;

    status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);

    // 1. Opening a table allocates RowCache on >= 32 GiB with zero eagerly spawned worker threads!
    {
        var opened = try NgramTable.open(path);
        defer opened.close();
        opened.disablePageCache();
        try testing.expect(opened.row_cache != null);
        const core = opened.pool.?.read_pool.testImpl().core.?;
        try testing.expectEqual(@as(usize, 0), core.n_workers);
        try testing.expect(core.n_pf_workers == 0);
    }

    // 2. Table with 8-row (1-set) scan-resistant RowCache + SUSHI_ENGRAM_THREADS=16 cap.
    ple_prefill_prefetch_override = true;
    engram_store.parThreadsOverride().* = 16;
    {
        var t = try NgramTable.open(path);
        defer t.close();
        t.disablePageCache();
        try testing.expect(t.enableRowCache(testing.allocator, NgramRowCache.WAYS));
        const cache = t.row_cache.?;
        const pool = t.pool.?;
        const core = pool.read_pool.testImpl().core.?;

        // Fill all 8 cold EMPTY slots immediately on 1st sighting.
        const hot = [_]i64{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const out8 = try testing.allocator.alloc(u16, hot.len * t.dim);
        defer testing.allocator.free(out8);
        try t.gatherQuantToBf16Checked(&hot, out8);
        try testing.expect(cache.hasAll(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }));
        // ReadPool obeyed SUSHI_ENGRAM_THREADS=16 (at most 15 helper workers spawned).
        try testing.expect(core.n_workers <= 15);

        // 1-hit scan burst of 32 cold rows must be blocked by the 2-hit doorkeeper, preserving hot rows!
        var cold: [32]i64 = undefined;
        for (&cold, 0..) |*r, i| r.* = @intCast(100 + i);
        const out32 = try testing.allocator.alloc(u16, cold.len * t.dim);
        defer testing.allocator.free(out32);
        try t.gatherQuantToBf16Checked(&cold, out32);
        try testing.expect(cache.admit_rejects >= 28);
        try testing.expect(core.n_workers <= 15);
        var kept: usize = 0;
        for (0..8) |id| {
            if (cache.hasAll(&.{@intCast(id)})) kept += 1;
        }
        try testing.expect(kept >= 7);
    }
}

test "qwen4 ngram checked gathers propagate pooled pread failures and reject out-of-bounds row IDs" {
    const saved_pf = ple_prefill_prefetch_override;
    defer ple_prefill_prefetch_override = saved_pf;
    const saved_pc = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_pc;
    NgramTable.page_cache_override = false;
    ple_prefill_prefetch_override = true;

    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "empty.bin", .data = "" });
    var ebuf: [std.fs.max_path_bytes]u8 = undefined;
    const elen = try td.dir.realPath(io, &ebuf);
    var efull: [std.fs.max_path_bytes]u8 = undefined;
    const empty_path = try std.fmt.bufPrintSentinel(&efull, "{s}/empty.bin", .{ebuf[0..elen]}, 0);

    // 1. Quantized NgramTable (`bits < 16`): both `gatherQuantToBf16Checked` and `gatherChecked`
    //    must return `error.NgramReadFailed` on pooled pread failure.
    {
        const buf = try QuantTableImage.build();
        defer testing.allocator.free(buf);
        try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
        var qfull: [std.fs.max_path_bytes]u8 = undefined;
        const qpath = try std.fmt.bufPrint(&qfull, "{s}/ngram_table.bin", .{ebuf[0..elen]});
        var t = try NgramTable.open(qpath);
        defer t.close();

        const empty_fd = std.c.open(empty_path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        try testing.expect(empty_fd >= 0);
        defer _ = std.c.close(empty_fd);
        try testing.expectEqual(@as(c_int, t.fd), std.c.dup2(empty_fd, t.fd));

        const ids = [_]i64{ 0, 1, 2, 3 };
        const out_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
        defer testing.allocator.free(out_bf16);
        try expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&ids, out_bf16));

        const out_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
        defer testing.allocator.free(out_f32);
        try expectError(error.NgramReadFailed, t.gatherChecked(&ids, out_f32));
    }

    // 2. Merged BF16 `ngram_table.bin` (`bf16 == null, bits == 16`): both wide and narrow
    //    pooled paths in `gatherChecked` and `gatherBf16Checked` must return `error.NgramReadFailed`.
    {
        const rows: usize = 80; // > BatchPool.MAX_ROWS (64)
        const dim: usize = 16;
        const hdr_pad: usize = 256;
        const data_bytes = rows * dim * 2;
        const img = try testing.allocator.alloc(u8, 8 + hdr_pad + data_bytes);
        defer testing.allocator.free(img);
        const hdr = try std.fmt.allocPrint(testing.allocator, "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"0\"}},\"weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ rows, dim, data_bytes });
        defer testing.allocator.free(hdr);
        std.mem.writeInt(u64, img[0..8], hdr_pad, .little);
        @memset(img[8 .. 8 + hdr_pad], ' ');
        @memcpy(img[8..][0..hdr.len], hdr);
        @memset(img[8 + hdr_pad ..], 0x3F);
        try td.dir.writeFile(io, .{ .sub_path = "ngram_bf16.bin", .data = img });
        var bfull: [std.fs.max_path_bytes]u8 = undefined;
        const bpath = try std.fmt.bufPrint(&bfull, "{s}/ngram_bf16.bin", .{ebuf[0..elen]});

        var t = try NgramTable.open(bpath);
        defer t.close();

        const empty_fd = std.c.open(empty_path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        try testing.expect(empty_fd >= 0);
        defer _ = std.c.close(empty_fd);
        try testing.expectEqual(@as(c_int, t.fd), std.c.dup2(empty_fd, t.fd));

        var wide_ids: [rows]i64 = undefined;
        for (&wide_ids, 0..) |*r, i| r.* = @intCast(i);
        const out_wf32 = try testing.allocator.alloc(f32, rows * dim);
        defer testing.allocator.free(out_wf32);
        const out_wu16 = try testing.allocator.alloc(u16, rows * dim);
        defer testing.allocator.free(out_wu16);

        try expectError(error.NgramReadFailed, t.gatherChecked(&wide_ids, out_wf32));
        try expectError(error.NgramReadFailed, t.gatherChecked(wide_ids[0..4], out_wf32[0 .. 4 * dim]));
        try expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &wide_ids, out_wu16));
        try expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, wide_ids[0..4], out_wu16[0 .. 4 * dim]));
    }

    // 3. Serial paths reject negative / >= self.rows IDs cleanly.
    ple_prefill_prefetch_override = false;
    {
        const buf = try QuantTableImage.build();
        defer testing.allocator.free(buf);
        try td.dir.writeFile(io, .{ .sub_path = "ngram_table_oob.bin", .data = buf });
        var qfull: [std.fs.max_path_bytes]u8 = undefined;
        const qpath = try std.fmt.bufPrint(&qfull, "{s}/ngram_table_oob.bin", .{ebuf[0..elen]});
        var t = try NgramTable.open(qpath);
        defer t.close();

        const out_bf16 = try testing.allocator.alloc(u16, 2 * t.dim);
        defer testing.allocator.free(out_bf16);
        const out_f32 = try testing.allocator.alloc(f32, 2 * t.dim);
        defer testing.allocator.free(out_f32);
        const neg = [_]i64{ 0, -1 };
        const oob = [_]i64{ 0, @intCast(t.rows) };
        try expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&neg, out_bf16));
        try expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&oob, out_bf16));
        try expectError(error.NgramReadFailed, t.gatherChecked(&neg, out_f32));
        try expectError(error.NgramReadFailed, t.gatherChecked(&oob, out_f32));
    }
    {
        var bfull: [std.fs.max_path_bytes]u8 = undefined;
        const bpath = try std.fmt.bufPrint(&bfull, "{s}/ngram_bf16.bin", .{ebuf[0..elen]});
        var t = try NgramTable.open(bpath);
        defer t.close();

        const out_u16 = try testing.allocator.alloc(u16, 2 * t.dim);
        defer testing.allocator.free(out_u16);
        const out_f32 = try testing.allocator.alloc(f32, 2 * t.dim);
        defer testing.allocator.free(out_f32);
        const neg = [_]i64{ 0, -1 };
        const oob = [_]i64{ 0, @intCast(t.rows) };
        try expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &neg, out_u16));
        try expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &oob, out_u16));
        try expectError(error.NgramReadFailed, t.gatherChecked(&neg, out_f32));
        try expectError(error.NgramReadFailed, t.gatherChecked(&oob, out_f32));
    }
}

test "qwen4 quantized NgramTable.open unconditionally sets F_NOCACHE=1 and headroom-gated RowCache" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..len]});

    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    const saved_hook = engram_store.testHooks().on_fcntl_nocache;
    defer engram_store.testHooks().on_fcntl_nocache = saved_hook;

    const Hook = struct {
        var called: bool = false;
        var saw_false: bool = false;
        fn on(_: c_int, enable: bool) callconv(.c) void {
            if (enable) called = true else saw_false = true;
        }
    };
    engram_store.testHooks().on_fcntl_nocache = Hook.on;

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    // Pin the page-cache arm off: this test is about the F_NOCACHE arm and the RowCache bill.
    NgramTable.page_cache_override = false;

    // 1. Even on a tiny table on 128 GiB host: unconditionally sets F_NOCACHE=1 and allocates RowCache.
    Hook.called = false;
    Hook.saw_false = false;
    status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);
    {
        var t = try NgramTable.open(path);
        defer t.close();
        try testing.expect(Hook.called);
        try testing.expect(!Hook.saw_false);
        try testing.expect(t.fd >= 0);
        try testing.expect(t.inline_bytes.len == 0);
        try testing.expect(t.row_cache != null);
    }

    // 2. Under < 32 GiB host RAM: F_NOCACHE=1 is still set unconditionally, while RowCache stays null.
    Hook.called = false;
    Hook.saw_false = false;
    status_mod.shared().total_mem_override = 16 * (@as(u64, 1) << 30);
    {
        var t_small = try NgramTable.open(path);
        defer t_small.close();
        try testing.expect(Hook.called);
        try testing.expect(!Hook.saw_false);
        try testing.expect(t_small.row_cache == null);
    }
}

test "qwen4 ngram RowCache bill vs runtime parity under --memory-budget-gb tiers and SUSHI_ENGRAM_CACHE_ROWS" {
    const gib: u64 = 1 << 30;
    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    const saved_cr = engram_store.cacheRowsOverride().*;
    defer engram_store.cacheRowsOverride().* = saved_cr;
    const saved_pc = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_pc;
    // Pin page-cache arm off: this test checks F_NOCACHE=1 RowCache bill vs runtime parity.
    NgramTable.page_cache_override = false;

    status_mod.shared().total_mem_override = 128 * gib;
    engram_store.cacheRowsOverride().* = null;

    // Pure env helper parity: null falls back to RAM tiers; explicit cache_rows overrides every tier.
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRowsWithEnv(24 * gib, .{}));
    try testing.expectEqual(@as(u64, 256 << 10), ngramRowCacheCapRowsWithEnv(48 * gib, .{}));
    try testing.expectEqual(@as(u64, 512 << 10), ngramRowCacheCapRowsWithEnv(96 * gib, .{}));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRowsWithEnv(128 * gib, .{}));
    try testing.expectEqual(@as(u64, 32 << 10), ngramRowCacheCapRowsWithEnv(24 * gib, .{ .cache_rows = 32 << 10 }));
    try testing.expectEqual(@as(u64, 32 << 10), ngramRowCacheCapRowsWithEnv(128 * gib, .{ .cache_rows = 32 << 10 }));

    // Release-like BF16 PLE config on a 128 GiB host under --memory-budget-gb tiers.
    var rel: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .hidden_size = 2560,
        .ple_embed_dim = 2560,
        .num_hidden_layers = 48,
        .ple_layer_idx = 1,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ngram_vocab_base = 20_000_000,
        .ngram_vocab_divisor = 128,
    };
    try testing.expectEqual(NgramRowCache.bytesFor(1 << 20, 320, 0), ngramRowCacheBytes(&rel));
    rel.expert_memory_budget_tenths = 960;
    try testing.expectEqual(96 * gib, ngramCacheRamBytes(&rel));
    try testing.expectEqual(NgramRowCache.bytesFor(512 << 10, 320, 0), ngramRowCacheBytes(&rel));
    rel.expert_memory_budget_tenths = 480;
    try testing.expectEqual(48 * gib, ngramCacheRamBytes(&rel));
    try testing.expectEqual(NgramRowCache.bytesFor(256 << 10, 320, 0), ngramRowCacheBytes(&rel));
    rel.expert_memory_budget_tenths = 240;
    try testing.expectEqual(24 * gib, ngramCacheRamBytes(&rel));
    try testing.expectEqual(@as(u64, 0), ngramRowCacheBytes(&rel));
    try testing.expectEqual(NgramRowCache.bytesFor(32 << 10, 320, 0), ngramRowCacheBytesWithEnv(&rel, .{ .cache_rows = 32 << 10 }));

    // Unconditional RowCache billing even on small tables that would fit inside host RAM.
    var small_cfg = rel;
    small_cfg.expert_memory_budget_tenths = 0;
    small_cfg.ngram_vocab_base = 1024;
    small_cfg.ngram_vocab_divisor = 1;
    const small_hash = try NgramHash.init(
        small_cfg.vocab_size,
        small_cfg.ngram_size,
        small_cfg.heads_per_ngram,
        small_cfg.ngram_vocab_base,
        small_cfg.ngram_vocab_divisor,
        small_cfg.ngram_seed,
        0,
        small_cfg.ngram_eos,
    );
    const want_small_bill = NgramRowCache.bytesFor(@min(@as(u64, 1 << 20), small_hash.total_rows), 320, 0);
    try testing.expectEqual(want_small_bill, ngramRowCacheBytes(&small_cfg));
    try testing.expectEqual(want_small_bill, ngramRowCacheBytesWithEnv(&small_cfg, .{}));

    // Build small quantized + sharded BF16 tables to test runtime openWithRamBytes / openBf16WithRamBytes.
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const qbuf = try QuantTableImage.build();
    defer a.free(qbuf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = qbuf });

    const bf_rows: usize = 64;
    const bf_dim: usize = 8;
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const bf_data_bytes = bf_rows * bf_dim * 2;
    const bf_hdr = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, bf_rows, bf_dim, bf_data_bytes });
    defer a.free(bf_hdr);
    const bf_file = try a.alloc(u8, 8 + bf_hdr.len + bf_data_bytes);
    defer a.free(bf_file);
    std.mem.writeInt(u64, bf_file[0..8], bf_hdr.len, .little);
    @memcpy(bf_file[8 .. 8 + bf_hdr.len], bf_hdr);
    @memset(bf_file[8 + bf_hdr.len ..], 0x3F);
    try td.dir.writeFile(io, .{ .sub_path = "shard0.safetensors", .data = bf_file });
    const bf_index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shard0.safetensors\"}}}}", .{key0});
    defer a.free(bf_index);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = bf_index });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &root_buf);
    const dir = root_buf[0..root_len];
    var qfull: [std.fs.max_path_bytes]u8 = undefined;
    const qpath = try std.fmt.bufPrint(&qfull, "{s}/ngram_table.bin", .{dir});

    // 1. --memory-budget-gb=24 on 128 GiB host: runtime allocates 0 B (null cache), matching bill=0.
    //    --memory-budget-gb=48 on 128 GiB host: runtime allocates RowCache matching 256K tier cap.
    {
        rel.expert_memory_budget_tenths = 240;
        const ram_24 = ngramCacheRamBytes(&rel);
        try testing.expectEqual(@as(u64, 0), ngramRowCacheBytes(&rel));
        var q24 = try NgramTable.openWithRamBytes(qpath, ram_24);
        defer q24.close();
        try testing.expect(q24.row_cache == null);
        try testing.expectEqual(q24.rowBytes(), try NgramTable.headerRowBytes(qpath));
        var b24 = try NgramTable.openBf16WithRamBytes(a, dir, ram_24);
        defer b24.close();
        try testing.expect(b24.row_cache == null);

        rel.expert_memory_budget_tenths = 480;
        const ram_48 = ngramCacheRamBytes(&rel);
        try testing.expectEqual(NgramRowCache.bytesFor(256 << 10, 320, 0), ngramRowCacheBytes(&rel));
        var q48 = try NgramTable.openWithRamBytes(qpath, ram_48);
        defer q48.close();
        try testing.expect(q48.row_cache != null);
        try testing.expectEqual(@as(usize, @intCast(@min(effectiveNgramRowCacheCapRows(ram_48), q48.rows))), q48.row_cache.?.keys.len);
        var b48 = try NgramTable.openBf16WithRamBytes(a, dir, ram_48);
        defer b48.close();
        try testing.expect(b48.row_cache != null);
        try testing.expectEqual(@as(usize, @intCast(@min(effectiveNgramRowCacheCapRows(ram_48), b48.rows))), b48.row_cache.?.keys.len);
    }

    {
        var q = try NgramTable.openWithCap(qpath, 128 * gib, .{ .rows = 0 });
        defer q.close();
        var b = try NgramTable.openBf16WithCap(a, dir, 128 * gib, .{ .rows = 0 });
        defer b.close();
        q.disablePageCache();
        b.disablePageCache();
        try testing.expect(q.row_cache == null and b.row_cache == null);
    }

    // 2. SUSHI_ENGRAM_CACHE_ROWS override (`cache_rows_override = 16`) matches identically across bill & runtime.
    engram_store.cacheRowsOverride().* = 16;
    rel.engram_env = engram_store.envOverrides();
    {
        const want_bill_16 = NgramRowCache.bytesFor(16, 320, 0);
        rel.expert_memory_budget_tenths = 240;
        try testing.expectEqual(want_bill_16, ngramRowCacheBytes(&rel));
        var q24_ov = try NgramTable.openWithRamBytes(qpath, ngramCacheRamBytes(&rel));
        defer q24_ov.close();
        try testing.expect(q24_ov.row_cache != null);
        try testing.expectEqual(@as(usize, 16), q24_ov.row_cache.?.keys.len);

        var b24_ov = try NgramTable.openBf16WithRamBytes(a, dir, ngramCacheRamBytes(&rel));
        defer b24_ov.close();
        try testing.expect(b24_ov.row_cache != null);
        try testing.expectEqual(@as(usize, 16), b24_ov.row_cache.?.keys.len);

        rel.expert_memory_budget_tenths = 0;
        try testing.expectEqual(want_bill_16, ngramRowCacheBytes(&rel));
        var b128_ov = try NgramTable.openBf16WithRamBytes(a, dir, ngramCacheRamBytes(&rel));
        defer b128_ov.close();
        try testing.expect(b128_ov.row_cache != null);
        try testing.expectEqual(@as(usize, 16), b128_ov.row_cache.?.keys.len);
    }
}

test "qwen4 ngram wide bf16 batched RowCache insert populates cache across workers with 0 repeat preads and preserves doorkeeper" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    const saved_threads = engram_store.parThreadsOverride().*;
    defer engram_store.parThreadsOverride().* = saved_threads;
    const saved_cr = engram_store.cacheRowsOverride().*;
    defer engram_store.cacheRowsOverride().* = saved_cr;
    const saved_pc = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_pc;
    // Pin page-cache arm off: this test checks F_NOCACHE=1 RowCache bill vs runtime parity.
    NgramTable.page_cache_override = false;

    // 1. Direct RowCache.insertBatchI64 edge cases: stride > wl, negative / EMPTY ids ignored, short raw safe.
    {
        var rc = try NgramRowCache.init(a, 16, 4, 0);
        defer rc.deinit();
        const batch_ids = [_]i64{ -1, 2, @intCast(NgramRowCache.EMPTY), 5 };
        // Stride 8 (> wl=4) to verify explicit stride handling.
        const raw = [_]u8{
            0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, // ignored (-1)
            0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, // row 2
            0xEE, 0xEE, 0xEE, 0xEE, 0, 0, 0, 0, // ignored (EMPTY)
            0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0, // row 5
        };
        rc.insertBatchI64(&batch_ids, &raw, 8);
        try testing.expect(rc.hasAll(&.{ 2, 5 }));
        // Truncated `raw`: row 9 fits (off=0..4), row 10 is past EOF (off=8..12 > len=10) and must not be inserted.
        const short_ids = [_]i64{ 9, 10 };
        const short_raw = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0, 0, 0, 0, 0x99, 0x88 };
        rc.insertBatchI64(&short_ids, &short_raw, 8);
        try testing.expect(rc.hasAll(&.{9}));
        try testing.expect(!rc.hasAll(&.{10}));
        // Overflow-safe huge stride: idx=0 fits (off=0), idx=1 overflows `idx * stride` and breaks cleanly.
        const big_stride_ids = [_]i64{ 11, 12 };
        const big_stride_raw = [_]u8{ 0x10, 0x20, 0x30, 0x40 };
        rc.insertBatchI64(&big_stride_ids, &big_stride_raw, std.math.maxInt(usize));
        try testing.expect(rc.hasAll(&.{11}));
        try testing.expect(!rc.hasAll(&.{12}));
        rc.lock();
        defer rc.unlock();
        try testing.expectEqualSlices(u8, &.{ 0x11, 0x22, 0x33, 0x44 }, rc.lookupI64Locked(2).?);
        try testing.expectEqualSlices(u8, &.{ 0x55, 0x66, 0x77, 0x88 }, rc.lookupI64Locked(5).?);
        try testing.expectEqualSlices(u8, &.{ 0xAA, 0xBB, 0xCC, 0xDD }, rc.lookupI64Locked(9).?);
        try testing.expectEqualSlices(u8, &.{ 0x10, 0x20, 0x30, 0x40 }, rc.lookupI64Locked(11).?);
    }

    // 2. Multi-threaded wide BF16 gather (> MAX_ROWS and spanning multiple WIDE_INSERT_BATCH flushes + tail).
    const n_rows: usize = 1024;
    const dim: usize = 8;
    const key0 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const data_bytes = n_rows * dim * 2;
    const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, n_rows, dim, data_bytes });
    defer a.free(header);
    const file_bytes = try a.alloc(u8, 8 + header.len + data_bytes);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    for (0..n_rows) |r| {
        for (0..dim) |d| {
            const w: u16 = @truncate(0x3F80 +% r *% 17 +% d *% 3);
            std.mem.writeInt(u16, file_bytes[8 + header.len + (r * dim + d) * 2 ..][0..2], w, .little);
        }
    }
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "shard0.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shard0.safetensors\"}}}}", .{key0});
    defer a.free(index);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &root);

    status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);
    engram_store.parThreadsOverride().* = 8;
    engram_store.cacheRowsOverride().* = null;

    var tbl = try NgramTable.openBf16WithRamBytes(a, root[0..root_len], 128 * (@as(u64, 1) << 30));
    defer tbl.close();
    tbl.disablePageCache();
    try testing.expect(tbl.enableRowCache(a, 1024)); // 1024 rows -> 128 power-of-2 sets x 8 ways; all 260 unique rows fit without eviction
    const pool = tbl.pool orelse return error.TestExpectedPool;

    // 400 requests covering 260 unique rows (with duplicates) -> crosses multiple 32-row batches per worker + tail.
    const unique_count: usize = 260;
    const req_count: usize = 400;
    var req_ids: [req_count]i64 = undefined;
    for (&req_ids, 0..) |*r, i| r.* = @intCast((i * 19 + 7) % unique_count);

    const out_w1 = try a.alloc(u16, req_count * dim);
    defer a.free(out_w1);
    const out_w2 = try a.alloc(u16, req_count * dim);
    defer a.free(out_w2);
    const out_f = try a.alloc(f32, req_count * dim);
    defer a.free(out_f);

    const wp0 = pool.wide_preads.load(.monotonic);
    try tbl.gatherBf16Checked(a, &req_ids, out_w1);
    try testing.expectEqual(wp0 + unique_count, pool.wide_preads.load(.monotonic));

    // Verify every decoded word matches the written BF16 shard bytes.
    for (req_ids, 0..) |row, i| {
        const r: usize = @intCast(row);
        for (0..dim) |d| {
            const want: u16 = @truncate(0x3F80 +% r *% 17 +% d *% 3);
            try testing.expectEqual(want, out_w1[i * dim + d]);
        }
    }

    // Repeat wide gathers (both u16 words and f32): 100% RowCache hit, 0 new preads and 0 pool wakeups!
    const runs1 = pool.runs.load(.monotonic);
    const wp1 = pool.wide_preads.load(.monotonic);
    try tbl.gatherBf16Checked(a, &req_ids, out_w2);
    try tbl.gatherChecked(&req_ids, out_f);
    try testing.expectEqual(runs1, pool.runs.load(.monotonic));
    try testing.expectEqual(wp1, pool.wide_preads.load(.monotonic));
    try testing.expectEqualSlices(u16, out_w1, out_w2);
    for (out_w1, out_f) |w, f| try testing.expectEqual(bf16ToF32(w), f);

    // 3. Doorkeeper preservation under wide BF16 batched insert: 1-set (8-way) cache resists a 96-row 1-hit scan burst.
    try testing.expect(tbl.enableRowCache(a, NgramRowCache.WAYS));
    const small_cache = tbl.row_cache.?;
    const hot_ids = [_]i64{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var hot_out: [hot_ids.len * dim]u16 = undefined;
    try tbl.gatherBf16Checked(a, &hot_ids, &hot_out);
    try testing.expect(small_cache.hasAll(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }));

    var cold_ids: [96]i64 = undefined; // > BatchPool.MAX_ROWS (64) -> exercises wide batched runPart
    for (&cold_ids, 0..) |*r, i| r.* = @intCast(50 + i);
    const cold_out = try a.alloc(u16, cold_ids.len * dim);
    defer a.free(cold_out);
    try tbl.gatherBf16Checked(a, &cold_ids, cold_out);
    // Across all 8! worker completion orders on the dual-generation 512-bit/gen doorkeeper, >= 88 of 96 cold rows are rejected.
    try testing.expect(small_cache.admit_rejects >= 88);
    const admitted: usize = @intCast(cold_ids.len - small_cache.admit_rejects);
    var kept: usize = 0;
    for (0..8) |id| {
        if (small_cache.hasAll(&.{@intCast(id)})) kept += 1;
    }
    try testing.expectEqual(@as(usize, 8) - admitted, kept);

    // 4. Adversarial wide BF16 edge cases: empty ids, all-duplicate >64 ids, zero-cap override, and out-of-range id.
    {
        var empty_out: [0]u16 = .{};
        try tbl.gatherBf16Checked(a, &.{}, &empty_out);

        var dup_ids: [80]i64 = @splat(17);
        const dup_out = try a.alloc(u16, dup_ids.len * dim);
        defer a.free(dup_out);
        try tbl.gatherBf16Checked(a, &dup_ids, dup_out);
        for (0..dup_ids.len) |i| {
            for (0..dim) |d| {
                const want: u16 = @truncate(0x3F80 +% 17 *% 17 +% d *% 3);
                try testing.expectEqual(want, dup_out[i * dim + d]);
            }
        }

        // Invalid row id (negative or >= rows) in a wide BF16 batch returns NgramReadFailed cleanly without crashing.
        var bad_ids: [70]i64 = undefined;
        for (&bad_ids, 0..) |*r, i| r.* = @intCast(i);
        bad_ids[35] = -1;
        const bad_out = try a.alloc(u16, bad_ids.len * dim);
        defer a.free(bad_out);
        try expectError(error.NgramReadFailed, tbl.gatherBf16Checked(a, &bad_ids, bad_out));

        // Zero-cap cache override disables row_cache identically in bill & runtime.
        engram_store.cacheRowsOverride().* = 0;
        defer engram_store.cacheRowsOverride().* = null;
        var tbl_zero = try NgramTable.openBf16WithRamBytes(a, root[0..root_len], 128 * (@as(u64, 1) << 30));
        defer tbl_zero.close();
        try testing.expect(tbl_zero.row_cache == null);
        try tbl_zero.gatherBf16Checked(a, &dup_ids, dup_out);
    }
}

test "qwen4 ngram decodeBf16Row matches scalar bf16ToF32 bit-for-bit across lengths, unaligned slices, and special values" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 160, 256 };
    const specials = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0x3F80, // 1.0
        0xBF80, // -1.0
        0x0001, // min subnormal
        0x7F7F, // max finite
        0x7F80, // +Inf
        0xFF80, // -Inf
        0x7FC0, // qNaN
        0x7F81, // sNaN
        0xFFFF, // -NaN
    };

    var raw_backing: [256 * 2 + 4]u8 = undefined;
    var out_backing: [256 + 2]f32 = undefined;
    for (lengths) |len| {
        for ([_]usize{ 0, 1, 3 }) |byte_align_off| {
            const raw = raw_backing[byte_align_off .. byte_align_off + len * 2];
            for (0..len) |j| {
                const w: u16 = if (j < specials.len) specials[j] else @truncate(j *% 0x9E37 +% byte_align_off *% 31 +% 0x3C01);
                std.mem.writeInt(u16, raw[j * 2 ..][0..2], w, .little);
            }
            for ([_]usize{ 0, 1 }) |out_off| {
                const out = out_backing[out_off .. out_off + len];
                @memset(out, @bitCast(@as(u32, 0xCAFEBABE)));
                NgramTable.decodeBf16Row(raw, out);
                for (0..len) |j| {
                    const w = std.mem.readInt(u16, raw[j * 2 ..][0..2], .little);
                    const expected_bits: u32 = @bitCast(bf16ToF32(w));
                    const got_bits: u32 = @bitCast(out[j]);
                    try testing.expectEqual(expected_bits, got_bits);
                }
            }
        }
    }

    // Explicit special-value vector spanning >16 elements from an odd-address byte slice.
    var special_raw_buf: [specials.len * 2 * 2 + 1]u8 = undefined;
    const special_raw = special_raw_buf[1..];
    var special_out: [specials.len * 2]f32 = undefined;
    for (0..specials.len * 2) |j| {
        std.mem.writeInt(u16, special_raw[j * 2 ..][0..2], specials[j % specials.len], .little);
    }
    NgramTable.decodeBf16Row(special_raw, &special_out);
    for (0..specials.len * 2) |j| {
        const expected_bits: u32 = @bitCast(bf16ToF32(specials[j % specials.len]));
        try testing.expectEqual(expected_bits, @as(u32, @bitCast(special_out[j])));
    }
}

test "ngram dry-run recording skips pool and logs, and live gather keeps pooled/serial parity" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });

    const saved_pf = ple_prefill_prefetch_override;
    defer ple_prefill_prefetch_override = saved_pf;
    const saved_mode = plan_api.current().mode;
    defer plan_api.current().mode = saved_mode;

    var t = try NgramTable.open(path);
    defer t.close();
    t.disablePageCache();
    const pool = t.pool orelse return error.SkipZigTest;

    const ids = try testing.allocator.alloc(i64, QuantTableImage.ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % QuantTableImage.ROWS);
    const out_f32_a = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(out_f32_a);
    const out_f32_b = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(out_f32_b);
    const out_bf16_a = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(out_bf16_a);
    const out_bf16_b = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(out_bf16_b);

    ple_prefill_last_arm.store(0, .monotonic);
    ple_prefill_arm_said[0][0].store(false, .monotonic);
    ple_prefill_arm_said[0][1].store(false, .monotonic);
    ple_prefill_arm_said[1][0].store(false, .monotonic);
    ple_prefill_arm_said[1][1].store(false, .monotonic);

    // During `.dry` recording: no pool runs, no arm announcements, zeroed output.
    plan_api.current().mode = .dry;
    @memset(out_f32_a, 1.0);
    @memset(out_bf16_a, 0x3F80);
    const dry_runs_before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out_f32_a);
    try t.gatherQuantToBf16Checked(ids, out_bf16_a);
    try testing.expectEqual(dry_runs_before, pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u8, 0), ple_prefill_last_arm.load(.monotonic));
    try testing.expect(!ple_prefill_arm_said[0][1].load(.monotonic));
    try testing.expect(!ple_prefill_arm_said[1][1].load(.monotonic));
    try testing.expectEqual(@as(f32, 0.0), out_f32_a[0]);
    try testing.expectEqual(@as(u16, 0), out_bf16_a[0]);

    // During live execution (`.off`): pooled and serial paths produce bit-identical f32 & bf16 outputs.
    plan_api.current().mode = .off;
    ple_prefill_prefetch_override = false;
    try t.gatherChecked(ids, out_f32_a);
    try t.gatherQuantToBf16Checked(ids, out_bf16_a);
    try testing.expect(ple_prefill_arm_said[0][1].load(.monotonic));

    ple_prefill_prefetch_override = true;
    const live_runs_before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out_f32_b);
    try t.gatherQuantToBf16Checked(ids, out_bf16_b);
    try testing.expect(pool.runs.load(.monotonic) > live_runs_before);
    try testing.expect(ple_prefill_arm_said[1][1].load(.monotonic));
    try testing.expectEqualSlices(f32, out_f32_a, out_f32_b);
    try testing.expectEqualSlices(u16, out_bf16_a, out_bf16_b);
}

test "ngram dequantRow / dequantRowBf16 SIMD matches scalar bit-for-bit across 2/4/8-bit, odd groups, and IEEE edge cases" {
    const scalarRef = struct {
        fn run(dim: u32, bits: u32, gs: u32, words: []const u8, scales: []const u8, biases: []const u8, out_f32: []f32, out_bf16: []u16) void {
            const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
            var i: u32 = 0;
            while (i < dim) : (i += 1) {
                const off = i * bits;
                const w = off / 32;
                const shift = off % 32;
                var v: u64 = std.mem.readInt(u32, words[w * 4 ..][0..4], .little);
                if (shift + bits > 32) v |= @as(u64, std.mem.readInt(u32, words[w * 4 + 4 ..][0..4], .little)) << 32;
                const q: u32 = @truncate((v >> @intCast(shift)) & mask);
                const g = i / gs;
                const sc = bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little));
                const bi = bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little));
                const val = @as(f32, @floatFromInt(q)) * sc + bi;
                out_f32[i] = val;
                out_bf16[i] = NgramTable.f32ToBf16(val);
            }
        }
    }.run;

    const Case = struct { bits: u32, gs: u32, scols: u32 };
    // Covers empty (scols=0), odd wpg (gs=8 -> wpg=1 for 4-bit, gs=24 -> wpg=3), exact multiples, and 2/4/8-bit.
    const cases = [_]Case{
        .{ .bits = 4, .gs = 8, .scols = 0 },
        .{ .bits = 4, .gs = 8, .scols = 1 },
        .{ .bits = 4, .gs = 24, .scols = 3 },
        .{ .bits = 4, .gs = 32, .scols = 5 },
        .{ .bits = 4, .gs = 64, .scols = 4 },
        .{ .bits = 8, .gs = 8, .scols = 0 },
        .{ .bits = 8, .gs = 8, .scols = 3 },
        .{ .bits = 8, .gs = 24, .scols = 2 },
        .{ .bits = 8, .gs = 32, .scols = 5 },
        .{ .bits = 2, .gs = 16, .scols = 0 },
        .{ .bits = 2, .gs = 16, .scols = 3 },
        .{ .bits = 2, .gs = 32, .scols = 5 },
        .{ .bits = 2, .gs = 48, .scols = 2 },
    };
    const special_bf16 = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0x3F80, // +1.0
        0xBF80, // -1.0
        0x3E01, // non-dyadic scale
        0x7F80, // +Inf
        0xFF80, // -Inf
        0x7FC0, // qNaN
        0x0001, // min subnormal
        0x7F7F, // max finite bf16
    };

    var prng = std.Random.DefaultPrng.init(0xD39A_4816);
    const rnd = prng.random();
    for (cases) |c| {
        const dim = c.gs * c.scols;
        const wcols = (dim * c.bits) / 32;
        const words = try testing.allocator.alloc(u8, wcols * 4);
        defer testing.allocator.free(words);
        const scales = try testing.allocator.alloc(u8, c.scols * 2);
        defer testing.allocator.free(scales);
        const biases = try testing.allocator.alloc(u8, c.scols * 2);
        defer testing.allocator.free(biases);
        rnd.bytes(words);
        for (0..c.scols) |g| {
            const sc_u16 = special_bf16[(g * 3 + c.bits) % special_bf16.len];
            const bi_u16 = special_bf16[(g * 5 + 1) % special_bf16.len];
            std.mem.writeInt(u16, scales[g * 2 ..][0..2], sc_u16, .little);
            std.mem.writeInt(u16, biases[g * 2 ..][0..2], bi_u16, .little);
        }

        const want_f32 = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(want_f32);
        const got_f32 = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(got_f32);
        const want_bf16 = try testing.allocator.alloc(u16, dim);
        defer testing.allocator.free(want_bf16);
        const got_bf16 = try testing.allocator.alloc(u16, dim);
        defer testing.allocator.free(got_bf16);

        scalarRef(dim, c.bits, c.gs, words, scales, biases, want_f32, want_bf16);
        const tbl: NgramTable = .{
            .rows = 1,
            .dim = dim,
            .bits = c.bits,
            .group_size = c.gs,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = wcols,
            .scols = c.scols,
        };
        tbl.dequantRow(words, scales, biases, got_f32);
        tbl.dequantRowBf16(words, scales, biases, got_bf16);
        for (0..dim) |i| {
            const wb: u32 = @bitCast(want_f32[i]);
            const gb: u32 = @bitCast(got_f32[i]);
            if (std.math.isNan(want_f32[i])) {
                try testing.expect(std.math.isNan(got_f32[i]));
            } else {
                try testing.expectEqual(wb, gb);
            }
            if ((want_bf16[i] & 0x7FFF) > 0x7F80) {
                try testing.expect((got_bf16[i] & 0x7FFF) > 0x7F80);
            } else {
                try testing.expectEqual(want_bf16[i], got_bf16[i]);
            }
        }
    }
}

test "qwen4 ngram page-cache guard: only a host with table + 32 GiB free keeps the table resident" {
    const gib: u64 = 1 << 30;
    const table: u64 = 20 * gib;
    // Small-RAM Mac: never warm (zero swap/pressure).
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(16 * gib, table, null));
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(32 * gib, table, null));
    // Exactly table + headroom is not enough: the guard wants room to spare.
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(table + NgramTable.WARM_HEADROOM_BYTES, table, null));
    try testing.expect(NgramTable.pageCacheEligibleWithEnv(table + NgramTable.WARM_HEADROOM_BYTES + 1, table, null));
    try testing.expect(NgramTable.pageCacheEligibleWithEnv(128 * gib, table, null));
    // An empty table never warms, whatever the host has free or whatever override asks.
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(128 * gib, 0, null));
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(128 * gib, 0, true));
    // The override wins in both directions for non-empty tables (tests, QWEN4_NGRAM_WARM).
    try testing.expect(NgramTable.pageCacheEligibleWithEnv(0, table, true));
    try testing.expect(!NgramTable.pageCacheEligibleWithEnv(128 * gib, table, false));
}

test "qwen4 ngram page-cache warm: sharded bf16 warms all shards, respects budget, and resets state on close" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();

    const bf_rows: usize = 32;
    const bf_dim: usize = 8;
    const shard_bytes = bf_rows * bf_dim * 2;
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const key1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ key0, bf_rows, bf_dim, shard_bytes, key1, bf_rows, bf_dim, shard_bytes, shard_bytes * 2 },
    );
    defer a.free(hdr);
    const file_buf = try a.alloc(u8, 8 + hdr.len + shard_bytes * 2);
    defer a.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr.len, .little);
    @memcpy(file_buf[8 .. 8 + hdr.len], hdr);
    @memset(file_buf[8 + hdr.len ..], 0x3F);
    try td.dir.writeFile(io, .{ .sub_path = "shards.safetensors", .data = file_buf });
    const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shards.safetensors\",\"{s}\":\"shards.safetensors\"}}}}", .{ key0, key1 });
    defer a.free(index);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &root_buf);
    const dir = root_buf[0..root_len];

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    const saved_avail = status_mod.shared().available_mem_override;
    defer status_mod.shared().available_mem_override = saved_avail;
    const saved_hook = engram_store.testHooks().on_fcntl_nocache;
    defer engram_store.testHooks().on_fcntl_nocache = saved_hook;

    const Hook = struct {
        var enabled_true: usize = 0;
        var enabled_false: usize = 0;
        fn on(_: c_int, enable: bool) callconv(.c) void {
            if (enable) enabled_true += 1 else enabled_false += 1;
        }
    };
    engram_store.testHooks().on_fcntl_nocache = Hook.on;

    // 1. Tight --memory-budget-gb caps eligibility even when OS reports ample free RAM.
    NgramTable.page_cache_override = null;
    status_mod.shared().available_mem_override = 128 * (@as(u64, 1) << 30);
    {
        var t_budget = try NgramTable.openBf16WithRamBytes(a, dir, 16 * (@as(u64, 1) << 30));
        defer t_budget.close();
        try testing.expect(!t_budget.page_cache);
    }

    // 2. Ample RAM + budget: clears F_NOCACHE on shard fd, warms both shards, and close() resets page_cache.
    Hook.enabled_true = 0;
    Hook.enabled_false = 0;
    {
        var t = try NgramTable.openBf16WithRamBytes(a, dir, 128 * (@as(u64, 1) << 30));
        try testing.expect(t.page_cache);
        try testing.expect(Hook.enabled_false > 0);
        const total = t.tableBytes();
        try testing.expectEqual(@as(u64, shard_bytes * 2), total);
        t.startWarm();
        var spins: usize = 0;
        while (t.warm_bytes.load(.acquire) != total) : (spins += 1) {
            if (spins > 20_000) return error.WarmNeverFinished;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        t.close();
        try testing.expect(t.warm_thread == null);
        try testing.expect(!t.page_cache);
    }

    // 3. enforcePageCacheHeadroom downgrades when planned streamed expert slabs consume headroom.
    Hook.enabled_true = 0;
    Hook.enabled_false = 0;
    {
        var t = try NgramTable.openBf16WithRamBytes(a, dir, 128 * (@as(u64, 1) << 30));
        defer t.close();
        try testing.expect(t.page_cache);
        const true_before = Hook.enabled_true;
        t.enforcePageCacheHeadroom(110 * (@as(u64, 1) << 30), 128 * (@as(u64, 1) << 30));
        try testing.expect(!t.page_cache);
        try testing.expect(Hook.enabled_true > true_before);
    }
}

test "qwen4 ngram page-cache warm: touches the whole table in the background; close() joins mid-warm" {
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..len]});

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;

    // 1. Not eligible: no thread, nothing read, the log says skipped.
    NgramTable.page_cache_override = false;
    {
        var t = try NgramTable.open(path);
        defer t.close();
        try testing.expect(!t.page_cache);
        t.startWarm();
        try testing.expect(t.warm_thread == null);
        try testing.expectEqual(@as(u64, 0), t.warm_bytes.load(.acquire));
    }

    // 2. Eligible: the warm reads every region of the table, then close() joins it.
    NgramTable.page_cache_override = true;
    var t = try NgramTable.open(path);
    try testing.expect(t.page_cache);
    const total = t.tableBytes();
    try testing.expect(total > 0);
    t.startWarm();
    var spins: usize = 0;
    while (t.warm_bytes.load(.acquire) != total) : (spins += 1) {
        if (spins > 20_000) return error.WarmNeverFinished;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    // Every byte of the three quantized regions was read exactly once.
    try testing.expectEqual(total, t.rows * @as(u64, @intCast(t.rowBytes())));
    t.close();
    try testing.expect(t.warm_thread == null);

    // 3. close() during the warm joins instead of racing the fds.
    var t2 = try NgramTable.open(path);
    t2.startWarm();
    t2.close();
    try testing.expect(t2.warm_thread == null);
}

test "ngram mmap arm: quantized single-file gathers are bit-identical to pread with zero pool runs" {
    if (!NgramTable.mmap_supported) return error.SkipZigTest;
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    NgramTable.page_cache_override = true;

    var t = try NgramTable.open(path);
    defer t.close();
    // Eligible tiny table still maps; the RowCache is evicted by the mapped arm.
    try testing.expect(t.page_cache);
    try testing.expect(t.isMapped());
    try testing.expect(t.mapped != null);
    try testing.expect(t.row_cache == null);
    const pool = t.pool orelse return error.TestExpectedPool;

    const n: usize = 700; // > MAP_PAR_MIN: exercises chunked parallel mapped copy
    const ids = try testing.allocator.alloc(i64, n);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % QuantTableImage.ROWS);
    const got_f32 = try testing.allocator.alloc(f32, n * t.dim);
    defer testing.allocator.free(got_f32);
    const ref_f32 = try testing.allocator.alloc(f32, n * t.dim);
    defer testing.allocator.free(ref_f32);
    const got_bf16 = try testing.allocator.alloc(u16, n * t.dim);
    defer testing.allocator.free(got_bf16);
    const ref_bf16 = try testing.allocator.alloc(u16, n * t.dim);
    defer testing.allocator.free(ref_bf16);

    const runs0 = pool.runs.load(.monotonic);
    const wp0 = pool.wide_preads.load(.monotonic);
    const np0 = pool.narrow_preads.load(.monotonic);
    try t.gatherChecked(ids, got_f32);
    try t.gatherQuantToBf16Checked(ids, got_bf16);
    // Zero-syscall: no pool runs and no pread counters moved.
    try testing.expectEqual(runs0, pool.runs.load(.monotonic));
    try testing.expectEqual(wp0, pool.wide_preads.load(.monotonic));
    try testing.expectEqual(np0, pool.narrow_preads.load(.monotonic));

    // `row`/`rowQuantBf16` also read the mapping: identical bytes, and their
    // outputs define the reference the pooled `pread` path must match after unmap.
    for (ids, 0..) |r, i| {
        try t.row(@intCast(r), ref_f32[i * t.dim ..][0..t.dim]);
        try t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);
    }
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

    // Bad ids fail cleanly (never a fault on the mapping).
    try expectError(error.NgramReadFailed, t.gatherChecked(&.{-1}, got_f32[0..t.dim]));
    try expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&.{@intCast(t.rows)}, got_bf16[0..t.dim]));

    // disablePageCache unmaps + restores F_NOCACHE; the pool path is bit-identical.
    t.disablePageCache();
    try testing.expect(!t.page_cache);
    try testing.expect(t.mapped == null);
    try testing.expect(!t.isMapped());
    @memset(got_f32, 0);
    @memset(got_bf16, 0);
    try t.gatherChecked(ids, got_f32);
    try t.gatherQuantToBf16Checked(ids, got_bf16);
    try testing.expect(pool.runs.load(.monotonic) > runs0);
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
}

test "ngram mmap arm: sharded bf16 gathers are bit-identical to pread with zero pool runs" {
    if (!NgramTable.mmap_supported) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();

    const rows_per: usize = 64;
    const dim: usize = 8;
    const data_bytes = rows_per * dim * 2;
    const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const key1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    const hdr = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ key0, rows_per, dim, data_bytes, key1, rows_per, dim, data_bytes, data_bytes * 2 });
    defer a.free(hdr);
    const file_buf = try a.alloc(u8, 8 + hdr.len + data_bytes * 2);
    defer a.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr.len, .little);
    @memcpy(file_buf[8 .. 8 + hdr.len], hdr);
    for (0..rows_per * 2 * dim) |idx| std.mem.writeInt(u16, file_buf[8 + hdr.len + idx * 2 ..][0..2], @truncate(0x3F80 +% idx *% 13), .little);
    try td.dir.writeFile(io, .{ .sub_path = "shards.safetensors", .data = file_buf });
    const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shards.safetensors\",\"{s}\":\"shards.safetensors\"}}}}", .{ key0, key1 });
    defer a.free(index);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &root_buf);

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    NgramTable.page_cache_override = true;

    var tbl = try NgramTable.openBf16(a, root_buf[0..root_len]);
    defer tbl.close();
    try testing.expect(tbl.page_cache);
    try testing.expect(tbl.isMapped());
    try testing.expect(tbl.shard_mapped != null);
    try testing.expect(tbl.row_cache == null);
    try testing.expectEqual(@as(u64, rows_per * 2), tbl.rows);
    const pool = tbl.pool orelse return error.TestExpectedPool;

    const n: usize = 600;
    var ids: [n]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i *% 37) % (rows_per * 2));
    const got_f32 = try a.alloc(f32, n * dim);
    defer a.free(got_f32);
    const ref_f32 = try a.alloc(f32, n * dim);
    defer a.free(ref_f32);
    const got_w = try a.alloc(u16, n * dim);
    defer a.free(got_w);
    const ref_w = try a.alloc(u16, n * dim);
    defer a.free(ref_w);

    const runs0 = pool.runs.load(.monotonic);
    const wp0 = pool.wide_preads.load(.monotonic);
    const np0 = pool.narrow_preads.load(.monotonic);
    try tbl.gatherChecked(&ids, got_f32);
    try tbl.gatherBf16Checked(a, &ids, got_w);
    try testing.expectEqual(runs0, pool.runs.load(.monotonic));
    try testing.expectEqual(wp0, pool.wide_preads.load(.monotonic));
    try testing.expectEqual(np0, pool.narrow_preads.load(.monotonic));

    for (ids, 0..) |r, i| {
        try tbl.row(@intCast(r), ref_f32[i * dim ..][0..dim]);
        for (0..dim) |c| {
            const at = 8 + hdr.len + (@as(usize, @intCast(r)) * dim + c) * 2;
            ref_w[i * dim + c] = std.mem.readInt(u16, file_buf[at..][0..2], .little);
        }
    }
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_w, got_w);
    try expectError(error.NgramReadFailed, tbl.gatherChecked(&.{-1}, got_f32[0..dim]));

    // disablePageCache unmaps every shard mapping and restores the pread path.
    tbl.disablePageCache();
    try testing.expect(!tbl.page_cache);
    try testing.expect(tbl.shard_mapped == null);
    try testing.expect(!tbl.isMapped());
    @memset(got_f32, 0);
    @memset(got_w, 0);
    try tbl.gatherChecked(&ids, got_f32);
    try tbl.gatherBf16Checked(a, &ids, got_w);
    try testing.expect(pool.runs.load(.monotonic) > runs0);
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_w, got_w);
}

test "ngram mmap arm: close stops the warm thread and unmaps without leaks" {
    if (!NgramTable.mmap_supported) return error.SkipZigTest;
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    NgramTable.page_cache_override = true;

    // Open (maps), start the warm, then close mid-warm: close must stopWarm
    // first, munmap, and leave no mapping or thread behind.
    var t = try NgramTable.open(path);
    try testing.expect(t.isMapped());
    t.startWarm();
    try testing.expect(t.warm_thread != null);
    t.close();
    try testing.expect(t.warm_thread == null);
    try testing.expect(t.mapped == null);
    try testing.expect(!t.page_cache);
    try testing.expect(t.fd == -1);

    // Open where mmap fails (fd closed first) stays on pread without crashing or leaking a VMA.
    var t2 = try NgramTable.open(path);
    defer t2.close();
    t2.unmapAll();
    _ = std.c.close(t2.fd);
    t2.fd = -1;
    t2.tryMapSingle();
    try testing.expect(t2.mapped == null);
    try testing.expect(!t2.isMapped());
}

test "ngram mmap arm: multi-file sharded bf16, single-file bf16 .bin, RowCache restoration, and u128 overflow guard" {
    if (!NgramTable.mmap_supported) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    const saved_mem = status_mod.shared().total_mem_override;
    defer status_mod.shared().total_mem_override = saved_mem;
    NgramTable.page_cache_override = true;
    status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);

    // 1. Multi-file sharded BF16 (`files.len == 2`): shard_0 in shard0.safetensors, shard_1 in shard1.safetensors.
    {
        const rows_per: usize = 32;
        const dim: usize = 8;
        const data_bytes = rows_per * dim * 2;
        const key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        const key1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
        const hdr0 = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key0, rows_per, dim, data_bytes });
        defer a.free(hdr0);
        const hdr1 = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ key1, rows_per, dim, data_bytes });
        defer a.free(hdr1);
        const f0 = try a.alloc(u8, 8 + hdr0.len + data_bytes);
        defer a.free(f0);
        const f1 = try a.alloc(u8, 8 + hdr1.len + data_bytes);
        defer a.free(f1);
        std.mem.writeInt(u64, f0[0..8], hdr0.len, .little);
        @memcpy(f0[8 .. 8 + hdr0.len], hdr0);
        std.mem.writeInt(u64, f1[0..8], hdr1.len, .little);
        @memcpy(f1[8 .. 8 + hdr1.len], hdr1);
        for (0..rows_per * dim) |idx| {
            std.mem.writeInt(u16, f0[8 + hdr0.len + idx * 2 ..][0..2], @truncate(0x3F80 +% idx *% 7), .little);
            std.mem.writeInt(u16, f1[8 + hdr1.len + idx * 2 ..][0..2], @truncate(0x4000 +% idx *% 11), .little);
        }
        try td.dir.writeFile(io, .{ .sub_path = "shard0.safetensors", .data = f0 });
        try td.dir.writeFile(io, .{ .sub_path = "shard1.safetensors", .data = f1 });
        const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"{s}\":\"shard0.safetensors\",\"{s}\":\"shard1.safetensors\"}}}}", .{ key0, key1 });
        defer a.free(index);
        try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
        var root_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = root_buf[0..try td.dir.realPath(io, &root_buf)];

        var tbl = try NgramTable.openBf16(a, dir);
        defer tbl.close();
        try testing.expect(tbl.isMapped());
        try testing.expectEqual(@as(usize, 2), tbl.shard_mapped.?.len);
        try testing.expect(tbl.row_cache == null);

        var ids: [600]i64 = undefined;
        for (&ids, 0..) |*r, i| r.* = @intCast((i *% 19) % (rows_per * 2));
        const got_w = try a.alloc(u16, ids.len * dim);
        defer a.free(got_w);
        const ref_w = try a.alloc(u16, ids.len * dim);
        defer a.free(ref_w);
        try tbl.gatherBf16Checked(a, &ids, got_w);

        // disablePageCache unmaps both files AND restores the budgeted RowCache automatically.
        tbl.disablePageCache();
        try testing.expect(!tbl.isMapped());
        try testing.expect(tbl.row_cache != null);
        try tbl.gatherBf16Checked(a, &ids, ref_w);
        try testing.expectEqualSlices(u16, ref_w, got_w);

        // Partial shard-map failure rolls back cleanly AND preserves existing RowCache!
        tbl.page_cache = true;
        const saved_fd1 = tbl.bf16.?.files[1].fd;
        tbl.bf16.?.files[1].fd = -1;
        tbl.enableMappedArm(a);
        tbl.bf16.?.files[1].fd = saved_fd1;
        try testing.expect(!tbl.isMapped());
        try testing.expect(tbl.shard_mapped == null);
        try testing.expect(tbl.row_cache != null);
    }

    // 2. Single-file BF16 `.bin` (`bits == 16, bf16 == null`) mapped vs pread parity + u128 overflow guard.
    {
        var f = try Bf16GatherFixture.init();
        defer f.deinit();
        try testing.expect(f.table.isMapped());
        try testing.expect(f.table.row_cache == null);
        // Huge row index must return null (not panic on u64 mul/add overflow).
        try testing.expect(f.table.mappedRowSlice(f.table.w_off, std.math.maxInt(u64), @as(usize, f.table.dim) * 2) == null);

        var ids: [600]i64 = undefined;
        for (&ids, 0..) |*r, i| r.* = @intCast((i *% 41) % Bf16GatherFixture.ROWS);
        const got_f32 = try a.alloc(f32, ids.len * Bf16GatherFixture.DIM);
        defer a.free(got_f32);
        const got_u16 = try a.alloc(u16, ids.len * Bf16GatherFixture.DIM);
        defer a.free(got_u16);
        try f.table.gatherChecked(&ids, got_f32);
        try f.table.gatherBf16Checked(a, &ids, got_u16);
        try f.expectRows(&ids, got_f32);
        for (got_f32, got_u16) |fv, uv| try testing.expectEqual(@as(u32, uv) << 16, @as(u32, @bitCast(fv)));

        f.table.disablePageCache();
        try testing.expect(!f.table.isMapped());
        try testing.expect(f.table.row_cache != null);
    }
}

test "qwen4 NgramTable.enforcePageCacheHeadroom deducts upcoming_bytes against ram_bytes cap and saturates cleanly" {
    if (!NgramTable.mmap_supported) return error.SkipZigTest;
    const buf = try QuantTableImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    const saved_avail = status_mod.shared().available_mem_override;
    defer status_mod.shared().available_mem_override = saved_avail;

    const gib: u64 = 1 << 30;
    const budget: u64 = 64 * gib;
    NgramTable.page_cache_override = null;
    status_mod.shared().available_mem_override = 200 * gib;

    // 1 byte above the headroom boundary stays page-cached and mapped; exact boundary downgrades.
    {
        var t = try NgramTable.openWithRamBytes(path, budget);
        defer t.close();
        try testing.expect(t.page_cache);
        try testing.expect(t.isMapped());
        const boundary_upcoming = budget - (t.tableBytes() + NgramTable.WARM_HEADROOM_BYTES);
        t.enforcePageCacheHeadroom(boundary_upcoming - 1, budget);
        try testing.expect(t.page_cache);
        try testing.expect(t.isMapped());
        t.enforcePageCacheHeadroom(boundary_upcoming, budget);
        try testing.expect(!t.page_cache);
        try testing.expect(!t.isMapped());
    }

    // Upcoming slabs exceeding remaining budgeted headroom downgrade and restore RowCache.
    {
        var t = try NgramTable.openWithRamBytes(path, budget);
        defer t.close();
        try testing.expect(t.page_cache);
        try testing.expect(t.isMapped());
        t.enforcePageCacheHeadroom(40 * gib, budget);
        try testing.expect(!t.page_cache);
        try testing.expect(!t.isMapped());
        try testing.expect(t.row_cache != null);
    }

    // Overflowing upcoming_bytes saturates at 0 without underflow.
    {
        var t = try NgramTable.openWithRamBytes(path, budget);
        defer t.close();
        try testing.expect(t.page_cache);
        try testing.expect(t.isMapped());
        t.enforcePageCacheHeadroom(std.math.maxInt(u64), budget);
        try testing.expect(!t.page_cache);
        try testing.expect(!t.isMapped());
    }
}

test "ngram warmRowsAsync harvests warmed rows bit-identically across partial, full, and duplicate gathers and drains cleanly" {
    const a = testing.allocator;
    const test_wait = @import("../test_wait.zig");
    const saved_override = NgramTable.page_cache_override;
    defer NgramTable.page_cache_override = saved_override;
    NgramTable.page_cache_override = false;

    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    try testing.expect(!f.table.isRamBacked());
    try testing.expect(f.table.warm_rows != null);

    const waitSlotDone = struct {
        fn run(slot: *NgramTable.WarmRowsSlot, what: []const u8) !void {
            const io = std.Io.Threaded.global_single_threaded.io();
            var w: test_wait.Bounded = .{ .what = what };
            while (true) {
                slot.mu.lockUncancelable(io);
                const done = if (slot.job) |j| j.ended.load(.acquire) else true;
                slot.mu.unlock(io);
                if (done) return;
                try w.tick();
            }
        }
    }.run;

    // Build a wide (> MAX_ROWS) query with duplicates and out-of-order rows.
    const n_q: usize = engram_store.BatchPool.MAX_ROWS + 32;
    const query = try a.alloc(i64, n_q);
    defer a.free(query);
    for (query, 0..) |*r, i| r.* = @intCast((i *% 37) % Bf16GatherFixture.ROWS);

    // Reference un-warmed gather.
    const ref_u16 = try a.alloc(u16, n_q * Bf16GatherFixture.DIM);
    defer a.free(ref_u16);
    try f.table.gatherBf16Checked(a, query, ref_u16);

    // Clear RowCache so warmRowsAsync must actually hit disk/pread.
    if (f.table.row_cache) |c| {
        c.destroy();
        f.table.row_cache = null;
    }

    // 1. Partial warm (first half of query, including duplicates + out-of-range id ignored).
    var warm_slice: [48]i64 = undefined;
    for (0..46) |i| warm_slice[i] = query[i];
    warm_slice[46] = -1;
    warm_slice[47] = @intCast(Bf16GatherFixture.ROWS);
    try testing.expect(f.table.warmRowsAsync(&warm_slice));
    try waitSlotDone(f.table.warm_rows.?, "partial warmRowsAsync job");
    const hits_before = f.table.warm_rows.?.hits.load(.monotonic);
    const got_partial = try a.alloc(u16, n_q * Bf16GatherFixture.DIM);
    defer a.free(got_partial);
    try f.table.gatherBf16Checked(a, query, got_partial);
    try testing.expectEqualSlices(u16, ref_u16, got_partial);
    try testing.expect(f.table.warm_rows.?.hits.load(.monotonic) > hits_before);

    // 2. Full warm (entire narrow query satisfied with 0 BatchPool preads).
    const narrow_q = query[0..16];
    try testing.expect(f.table.warmRowsAsync(narrow_q));
    try waitSlotDone(f.table.warm_rows.?, "full warmRowsAsync job");
    const runs_before = f.table.pool.?.runs.load(.monotonic);
    const got_full = try a.alloc(u16, narrow_q.len * Bf16GatherFixture.DIM);
    defer a.free(got_full);
    try f.table.gatherBf16Checked(a, narrow_q, got_full);
    try testing.expectEqualSlices(u16, ref_u16[0 .. narrow_q.len * Bf16GatherFixture.DIM], got_full);
    try testing.expectEqual(runs_before, f.table.pool.?.runs.load(.monotonic));

    // 3. In-flight drain, enableRowCache, RowCache hit filtering, disablePageCache, and enableMappedArm drain.
    try testing.expect(f.table.warmRowsAsync(narrow_q));
    f.table.drainWarmRows();
    try testing.expect(f.table.warm_rows.?.job == null);

    try testing.expect(f.table.warmRowsAsync(narrow_q));
    try testing.expect(f.table.enableRowCache(a, 64));
    try testing.expect(f.table.warm_rows.?.job == null);

    // Populate RowCache for narrow_q (insert via gather twice to pass 2-hit doorkeeper if needed)
    // and verify warmRowsAsync filters cached rows without perturbing RowCache counters.
    const cache = f.table.row_cache.?;
    try f.table.gatherBf16Checked(a, narrow_q, got_full);
    try f.table.gatherBf16Checked(a, narrow_q, got_full);
    const rc_hits_before = cache.hits;
    const rc_misses_before = cache.misses;
    try testing.expect(!f.table.warmRowsAsync(narrow_q));
    try testing.expectEqual(rc_hits_before, cache.hits);
    try testing.expectEqual(rc_misses_before, cache.misses);

    // Clear RowCache and test disablePageCache & enableMappedArm drain.
    cache.destroy();
    f.table.row_cache = null;
    try testing.expect(f.table.warmRowsAsync(narrow_q));
    f.table.disablePageCache();
    try testing.expect(f.table.warm_rows.?.job == null);

    try testing.expect(f.table.warmRowsAsync(narrow_q));
    f.table.page_cache = true;
    f.table.enableMappedArm(a);
    try testing.expect(f.table.warm_rows.?.job == null);
    try testing.expect(f.table.isRamBacked());
    try testing.expect(!f.table.warmRowsAsync(narrow_q));

    // 4. Concurrent warmRowsAsync + drain/gather race stress (clear row_cache restored by disablePageCache).
    f.table.disablePageCache();
    if (f.table.row_cache) |rc| {
        rc.destroy();
        f.table.row_cache = null;
    }
    try testing.expect(!f.table.isRamBacked());
    for (0..8) |_| {
        try testing.expect(f.table.warmRowsAsync(narrow_q));
        try f.table.gatherBf16Checked(a, narrow_q, got_full);
        try testing.expectEqualSlices(u16, ref_u16[0 .. narrow_q.len * Bf16GatherFixture.DIM], got_full);
    }

    // 5. Prefill-ahead warm: genuinely wide query (> MAX_WARM_ROWS = 256, with 257 unique rows
    // exercising both `wide_heap` in `warmRowsAsyncMode` and `rem_rows_heap` in `gatherBf16Checked`),
    // where the immediately following gather waits for completion and harvests every row.
    const wide_n: usize = NgramTable.MAX_WARM_ROWS + 64;
    const wide_q = try a.alloc(i64, wide_n);
    defer a.free(wide_q);
    for (0..Bf16GatherFixture.ROWS) |i| wide_q[i] = @intCast(i);
    for (Bf16GatherFixture.ROWS..wide_n) |i| wide_q[i] = @intCast((i *% 17) % Bf16GatherFixture.ROWS);
    const wide_ref = try a.alloc(u16, wide_n * Bf16GatherFixture.DIM);
    defer a.free(wide_ref);
    try f.table.gatherBf16Checked(a, wide_q, wide_ref);
    if (f.table.row_cache) |rc| {
        rc.destroy();
        f.table.row_cache = null;
    }
    const wide_got = try a.alloc(u16, wide_n * Bf16GatherFixture.DIM);
    defer a.free(wide_got);

    const runs_before_ahead = f.table.pool.?.runs.load(.monotonic);
    const hits_before_ahead = f.table.warm_rows.?.hits.load(.monotonic);
    try testing.expect(f.table.warmRowsAheadAsync(wide_q));
    try f.table.gatherBf16Checked(a, wide_q, wide_got);
    try testing.expectEqualSlices(u16, wide_ref, wide_got);
    try testing.expectEqual(hits_before_ahead + wide_n, f.table.warm_rows.?.hits.load(.monotonic));
    try testing.expectEqual(runs_before_ahead, f.table.pool.?.runs.load(.monotonic));

    // 6. Wide prefill-ahead safety: (a) `shouldWaitFull` rejects interleaved narrow decodes and
    // disjoint wide prompts while accepting matching wide chunks and narrow tails; (b) in-flight
    // wide drain (simulating mid-prefill cancel / teardown) leaves zero leaks or dangling jobs.
    {
        var probe_miss: [NgramTable.MAX_WARM_ROWS + 1]i64 = undefined;
        for (0..probe_miss.len) |i| probe_miss[i] = @intCast(i);
        const wide_job: NgramTable.WarmRowsJob = .{
            .gpa = a,
            .table = &f.table,
            .row_bytes = Bf16GatherFixture.DIM * 2,
            .n_miss = probe_miss.len,
            .wait_full = true,
            .miss_rows = &probe_miss,
        };
        try testing.expect(wide_job.shouldWaitFull(wide_q));
        try testing.expect(!wide_job.shouldWaitFull(narrow_q)); // narrow decode never stalls behind wide prefill
        const disjoint_q = try a.alloc(i64, wide_n);
        defer a.free(disjoint_q);
        for (disjoint_q, 0..) |*r, i| r.* = @intCast(1000 + i);
        try testing.expect(!wide_job.shouldWaitFull(disjoint_q));
        const tail_job: NgramTable.WarmRowsJob = .{
            .gpa = a,
            .table = &f.table,
            .row_bytes = Bf16GatherFixture.DIM * 2,
            .n_miss = 4,
            .wait_full = true,
            .miss_rows = probe_miss[0..4],
        };
        try testing.expect(tail_job.shouldWaitFull(&.{ 0, 1, 2, 3 }));
        try testing.expect(!tail_job.shouldWaitFull(&.{ 99, 100 }));
    }
    try testing.expect(f.table.warmRowsAheadAsync(wide_q));
    f.table.drainWarmRows();
    try testing.expect(f.table.warm_rows.?.job == null);

    // Interleaved narrow gather after wide ahead warm completes cleanly and returns exact bytes.
    try testing.expect(f.table.warmRowsAheadAsync(wide_q));
    try f.table.gatherBf16Checked(a, narrow_q, got_full);
    try testing.expectEqualSlices(u16, ref_u16[0 .. narrow_q.len * Bf16GatherFixture.DIM], got_full);
}

test "qwen4 bounds: NgramHash rejects excessive prime searches and signed row overflow" {
    for ([_]u64{ MAX_NGRAM_VOCAB_BASE + 1, std.math.maxInt(i64) }) |base| {
        try expectError(error.InvalidQwen4NgramVocab, NgramHash.init(248320, 2, 1, base, 128, 1234, 0, 248044));
    }
    try expectError(error.InvalidQwen4NgramVocab, NgramHash.init(248320, 2, 1, 3, std.math.maxInt(u64), 1234, 0, 248044));
}
