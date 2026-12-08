//! Qwen3.8-Flash-Next (`model_type` qwen4_exp) host-side pieces: the hashed
//! n-gram embedding (PLE) id math and the mmapped quantized n-gram table.
//!
//! The 51B-parameter table (320M rows x 160) is never uploaded to the GPU:
//! a token touches 16 rows, so the rows are dequantized from the mmap on the
//! host and only the [T, 2560] result is sent. Memory cost = page cache.
//! Format: `ngram_table.bin` is a safetensors-format file holding one merged
//! table, written by sashimi: affine at
//! `bits` 2..8 (`weight` U32 [R, dim*bits/32], `scales`/`biases` BF16
//! [R, dim/gs]) or, at `bits` 16, one raw `weight` BF16 [R, dim] region.

const std = @import("std");
const io_util = @import("../io_util.zig");
const engram_store = @import("../engram_store.zig");
const ngram_store = @import("../ngram_store.zig");
const log = @import("../log.zig");
const qwen4_common = @import("qwen4_common.zig");
const model_mod = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const status_mod = @import("../status.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");

const MASK64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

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
    while (d * d <= v) : (d += 2) {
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
        if (divisor == 0 or vocab_base < 2) return error.InvalidQwen4NgramVocab;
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
            h.vocab[i] = @intCast(size);
            h.offsets[i] = @intCast(total);
            total += size;
        }
        h.total_rows = (total + divisor - 1) / divisor * divisor;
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

/// The merged quantized table, mmapped read-only.
var warm_env_cached: ?bool = null;
pub var warm_override: ?bool = null;

fn warmEnabled() bool {
    if (warm_override) |v| return v;
    if (warm_env_cached) |v| return v;
    const v = blk: {
        const raw = std.c.getenv("SUSHI_NGRAM_WARM") orelse break :blk true;
        break :blk raw[0] != '0';
    };
    warm_env_cached = v;
    return v;
}

/// Residency threshold (half of effective host RAM, capped by `test_ngram_cache_limit` in tests).
/// Single source of truth shared between `ngramRowCacheBytes` (bill) and `NgramTable.open*` (runtime).
pub fn ngramCacheLimitFor(ram_bytes: u64) usize {
    const half: u64 = if (ram_bytes == 0) std.math.maxInt(u64) else ram_bytes / 2;
    if (@import("builtin").is_test) {
        if (test_ngram_cache_limit) |limit| return @intCast(@min(half, @as(u64, limit)));
    }
    return @intCast(@min(half, std.math.maxInt(usize)));
}

/// What the background page-cache warm has read so far, and the table's total size. Published
/// by the warm thread, read lock-free by metrics and `/props`; zero when nothing is warming.
pub var live_warm_bytes = std.atomic.Value(u64).init(0);
pub var live_warm_total = std.atomic.Value(u64).init(0);

/// Page cache the open tables keep resident (`startWarm` to `close`), which the hot cache's
/// unnamed budget must leave standing: the decode gathers rows from it every token.
pub var page_cache_claim = std.atomic.Value(u64).init(0);
const empty_ngram_map: [0]u8 align(std.heap.page_size_min) = .{};

/// A progress line at each 8 GB step or after 10 s of silence, never twice per step. Pure.
pub const WARM_LOG_BYTES: u64 = 8 << 30;
pub const WARM_LOG_NS: u64 = 10_000_000_000;

pub const WarmProgress = struct {
    next_bytes: u64 = WARM_LOG_BYTES,
    last_ns: u64 = 0,

    pub fn should(self: *WarmProgress, bytes: u64, elapsed_ns: u64) bool {
        const by_bytes = bytes >= self.next_bytes;
        const by_time = elapsed_ns -| self.last_ns >= WARM_LOG_NS;
        if (!by_bytes and !by_time) return false;
        while (self.next_bytes <= bytes) self.next_bytes += WARM_LOG_BYTES;
        self.last_ns = elapsed_ns;
        return true;
    }
};

fn asGb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1073741824.0;
}

pub const NgramTable = struct {
    map: []align(std.heap.page_size_min) const u8,
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    w_off: usize,
    s_off: usize,
    b_off: usize,
    wcols: u32,
    scols: u32,
    /// Kept open for the pool's `pread` gather (page faults on one mapping
    /// serialize on the VM map lock; preads run in parallel).
    fd: std.c.fd_t = -1,
    pool: ?*PrefetchPool = null,
    /// Boot-time page-cache warm: the weights load evicts this file, and the
    /// first long prompt then faults 48 rows/token from SSD (38k: 174 s vs
    /// 55 s warm). preads through the kept fd, never the mapping.
    warm_thread: ?std.Thread = null,
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    bf16: ?ngram_store.Bf16NgramStore = null,
    /// Set by `calibrateArm` when the pool measured faster than the serial walk.
    prefer_pool: bool = false,
    /// What the calibration read, for the one line that reports it.
    calib: Calibration = .{},
    /// This table's share of `page_cache_claim`.
    claimed: u64 = 0,
    /// Compact headroom-gated RAM row cache used when the table exceeds the OS page-cache residency cap
    /// (avoiding repeated 3-pread quantized lookups and uncached `F_NOCACHE` NVMe hits).
    row_cache: ?*NgramRowCache = null,
    /// Effective host RAM ceiling (`--memory-budget-gb` capped) recorded at open time for residency/cache parity.
    cache_ram_bytes: ?u64 = null,

    pub fn empty() NgramTable {
        return .{
            .map = empty_ngram_map[0..],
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
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= pbuf.len) return error.NameTooLong;
        @memcpy(pbuf[0..path.len], path);
        pbuf[path.len] = 0;
        const fd = std.c.open(pbuf[0..path.len :0], .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        errdefer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        const size: usize = @intCast(st.size);
        const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        errdefer std.posix.munmap(map);
        if (size < 8) return error.NgramTableTruncated;
        const hlen: usize = @intCast(std.mem.readInt(u64, map[0..8], .little));
        if (hlen > size - 8) return error.NgramTableTruncated;
        var t = try parse(map, map[8 .. 8 + hlen], 8 + hlen);
        t.fd = fd;
        t.cache_ram_bytes = ram_bytes;
        log.info("[qwen4] ngram table: {d} rows x {d} at {d} bits ({d:.1} GB)\n", .{ t.rows, t.dim, t.bits, asGb(size) });
        t.pool = PrefetchPool.create() catch null;
        if (t.pastResidencyCapFor(ram_bytes) or engram_store.noCacheEnabled()) {
            engram_store.setFdNoCache(t.fd, true);
            engram_store.setFdReadahead(t.fd, false);
            _ = t.enableRowCache(std.heap.page_allocator, effectiveNgramRowCacheCapRows(ram_bytes));
        }
        return t;
    }

    pub fn openBf16(allocator: std.mem.Allocator, model_dir: []const u8) !NgramTable {
        return openBf16WithRamBytes(allocator, model_dir, status_mod.getTotalMemBytes());
    }

    pub fn openBf16WithRamBytes(allocator: std.mem.Allocator, model_dir: []const u8, ram_bytes: u64) !NgramTable {
        const store = try ngram_store.Bf16NgramStore.openWithCacheLimit(allocator, model_dir, ngramCacheLimitFor(ram_bytes));
        var table = NgramTable{
            .map = empty_ngram_map[0..],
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
            .cache_ram_bytes = ram_bytes,
        };
        log.info("[qwen4] ngram table (bf16 safetensors): {d} rows x {d} across {d} shards ({d:.1} GB)\n", .{ table.rows, table.dim, store.shards.len, asGb(store.totalBytes()) });
        table.pool = PrefetchPool.create() catch null;
        if (table.pastResidencyCapFor(ram_bytes) or store.nocache) {
            _ = table.enableRowCache(allocator, effectiveNgramRowCacheCapRows(ram_bytes));
        }
        return table;
    }

    /// Allocates (or replaces) the table's scan-resistant RAM `EngramStore.RowCache` capped at `cap_rows` rows.
    /// Returns true if a cache was created; false if disabled, too small (< 8 rows), oversized row, or OOM.
    pub fn enableRowCache(self: *NgramTable, gpa: std.mem.Allocator, cap_rows: u64) bool {
        if (self.row_cache) |old| {
            old.destroy();
            self.row_cache = null;
        }
        const rb = self.rowBytes();
        if (cap_rows == 0 or rb == 0 or rb > PrefetchPool.ROW_BUF) return false;
        const rows = @min(cap_rows, self.rows);
        const wl: u32 = @intCast(rb);
        if (NgramRowCache.bytesFor(rows, wl, 0) == 0) return false;
        self.row_cache = NgramRowCache.create(gpa, rows, wl, 0) catch return false;
        return true;
    }

    /// Widths `mx.quantize` packs and `dequantRow` unpacks.
    fn bitsSupported(bits: u32) bool {
        return switch (bits) {
            2, 3, 4, 5, 6, 8 => true,
            else => false,
        };
    }

    const HeaderRegion = struct {
        rows: u64,
        cols: u64,
        start: u64, // relative to the data section, as the header spells it
        end: u64,

        fn overlaps(a: HeaderRegion, b: HeaderRegion) bool {
            return a.start < b.end and b.start < a.end;
        }
    };

    /// One header entry, every access checked and the region proven to hold exactly
    /// `rows x cols x elem` bytes inside the mapping.
    fn headerRegion(
        obj: std.json.ObjectMap,
        key: []const u8,
        dtype: []const u8,
        elem: u64,
        map_len: usize,
        data_off: usize,
    ) !HeaderRegion {
        const v = obj.get(key) orelse return error.NgramTableHeader;
        if (v != .object) return error.NgramTableHeader;
        const o = v.object;
        const dt = o.get("dtype") orelse return error.NgramTableHeader;
        if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.NgramTableHeader;
        const shape = o.get("shape") orelse return error.NgramTableHeader;
        if (shape != .array or shape.array.items.len != 2) return error.NgramTableHeader;
        if (shape.array.items[0] != .integer or shape.array.items[1] != .integer) return error.NgramTableHeader;
        const dofs = o.get("data_offsets") orelse return error.NgramTableHeader;
        if (dofs != .array or dofs.array.items.len != 2) return error.NgramTableHeader;
        if (dofs.array.items[0] != .integer or dofs.array.items[1] != .integer) return error.NgramTableHeader;

        const rows_i = shape.array.items[0].integer;
        const cols_i = shape.array.items[1].integer;
        const start_i = dofs.array.items[0].integer;
        const end_i = dofs.array.items[1].integer;
        if (rows_i <= 0 or cols_i <= 0 or start_i < 0 or end_i < start_i) return error.NgramTableRegion;
        const r: HeaderRegion = .{
            .rows = @intCast(rows_i),
            .cols = @intCast(cols_i),
            .start = @intCast(start_i),
            .end = @intCast(end_i),
        };
        if (r.cols > std.math.maxInt(u32) or r.rows > std.math.maxInt(u32)) return error.NgramTableRegion;
        const need = std.math.mul(u64, r.rows, r.cols * elem) catch return error.NgramTableRegion;
        if (r.end - r.start != need) return error.NgramTableRegion;
        const abs_end = std.math.add(u64, data_off, r.end) catch return error.NgramTableTruncated;
        if (abs_end > map_len) return error.NgramTableTruncated;
        return r;
    }

    /// Absent `format` stamp is accepted once, loudly; a different format is a refusal.
    var stamp_warned: bool = false;

    fn parse(map: []align(std.heap.page_size_min) const u8, header: []const u8, data_off: usize) !NgramTable {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.NgramTableHeader;
        if (parsed != .object) return error.NgramTableHeader;
        const obj = parsed.object;
        const meta_v = obj.get("__metadata__") orelse return error.NgramTableHeader;
        if (meta_v != .object) return error.NgramTableHeader;
        const meta = meta_v.object;
        if (meta.get("format")) |f| {
            if (f != .string or !std.mem.eql(u8, f.string, "mlx-serve-ngram")) return error.NgramTableHeader;
        } else if (!stamp_warned) {
            stamp_warned = true;
            log.info("[qwen4] ngram table has no \"format\" stamp (written before the converter added it); accepting\n", .{});
        }
        const bits_v = meta.get("bits") orelse return error.NgramTableHeader;
        const gs_v = meta.get("group_size") orelse return error.NgramTableHeader;
        if (bits_v != .string or gs_v != .string) return error.NgramTableHeader;
        const bits: u32 = std.fmt.parseInt(u32, bits_v.string, 10) catch return error.NgramTableHeader;
        const gs: u32 = std.fmt.parseInt(u32, gs_v.string, 10) catch return error.NgramTableHeader;
        if (bits == 16) {
            // A bf16 table is one raw region: the row IS the embedding, no groups.
            const raw = try headerRegion(obj, "weight", "BF16", 2, map.len, data_off);
            return .{
                .map = map,
                .rows = raw.rows,
                .dim = @intCast(raw.cols),
                .bits = 16,
                .group_size = 0,
                .w_off = data_off + @as(usize, @intCast(raw.start)),
                .s_off = 0,
                .b_off = 0,
                .wcols = 0,
                .scols = 0,
            };
        }
        if (!bitsSupported(bits)) return error.NgramTableBits;
        if (gs == 0 or gs > 1024) return error.NgramTableBits;

        const w = try headerRegion(obj, "weight", "U32", 4, map.len, data_off);
        const sc = try headerRegion(obj, "scales", "BF16", 2, map.len, data_off);
        const bi = try headerRegion(obj, "biases", "BF16", 2, map.len, data_off);
        // The three regions describe the same rows and may not overlap.
        if (sc.rows != w.rows or bi.rows != w.rows or sc.cols != bi.cols) return error.NgramTableRegion;
        if (w.overlaps(sc) or w.overlaps(bi) or sc.overlaps(bi)) return error.NgramTableRegion;

        const dim: u64 = sc.cols * gs;
        if (dim > std.math.maxInt(u32)) return error.NgramTableRegion;
        if (dim * bits != w.cols * 32) return error.NgramTableHeader;

        return .{
            .map = map,
            .rows = w.rows,
            .dim = @intCast(dim),
            .bits = bits,
            .group_size = gs,
            .w_off = data_off + @as(usize, @intCast(w.start)),
            .s_off = data_off + @as(usize, @intCast(sc.start)),
            .b_off = data_off + @as(usize, @intCast(bi.start)),
            .wcols = @intCast(w.cols),
            .scols = @intCast(sc.cols),
        };
    }

    pub fn close(self: *NgramTable) void {
        if (self.warm_thread) |th| {
            self.warm_stop.store(true, .release);
            th.join();
            self.warm_thread = null;
        }
        live_warm_bytes.store(0, .release);
        live_warm_total.store(0, .release);
        _ = page_cache_claim.fetchSub(self.claimed, .release);
        self.claimed = 0;
        if (self.pool) |p| p.destroy();
        self.pool = null;
        if (self.row_cache) |c| c.destroy();
        self.row_cache = null;
        if (self.bf16) |*store| {
            store.deinit();
            self.bf16 = null;
            return;
        }
        if (self.fd >= 0) _ = std.c.close(self.fd);
        self.fd = -1;
        if (self.map.len > 0) std.posix.munmap(self.map);
    }

    /// Measure before `startWarm`, using disjoint rows and the wide gather's pool shape:
    /// the choice depends on SSD and page-cache state, not just available RAM.
    pub fn calibrateArm(self: *NgramTable) void {
        if (self.bf16 != null) return; // the bf16 store has its own wide path
        const p = self.pool orelse return;
        if (self.fd < 0 or self.rows < 2 * PLE_CALIBRATION_ROWS) return;
        if (self.rowBytes() > PrefetchPool.ROW_BUF) return;

        var seed: u64 = 0x9E37_79B9_7F4A_7C15;
        var serial_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
        var pool_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
        for (&serial_rows) |*r| r.* = @intCast(calibRow(&seed, self.rows));
        for (&pool_rows) |*r| r.* = @intCast(calibRow(&seed, self.rows));

        // Use the gather's mmap path so calibration includes its page faults.
        const io = std.Io.Threaded.global_single_threaded.io();
        var sw = io_util.Stopwatch.init(io);
        var acc: u64 = 0;
        for (serial_rows) |r| acc +%= self.touchRow(@intCast(r));
        const serial_ns = sw.read();
        std.mem.doNotOptimizeAway(acc);

        sw.reset();
        var start: usize = 0;
        while (start < pool_rows.len) : (start += PrefetchPool.MAX_ROWS) {
            const end = @min(start + PrefetchPool.MAX_ROWS, pool_rows.len);
            if (!p.run(self, pool_rows[start..end])) return; // an unreadable pool leaves the default
        }
        const pool_ns = sw.read();

        self.calib = .{ .serial_ns = serial_ns, .pool_ns = pool_ns, .rows = pool_rows.len };
        self.prefer_pool = plePrefillPrefetchArm(serial_ns, pool_ns);
        if (self.calib.serial_ns == 0) return; // the timer never ticked; say nothing
        log.info("[qwen4] ngram gather arm: {s} ({d} cold rows: serial {d:.2} ms, pool {d:.2} ms, {d:.1}x)\n", .{
            if (self.prefer_pool) "POOLED" else "SERIAL",
            pool_rows.len,
            asMs(serial_ns),
            asMs(pool_ns),
            @as(f64, @floatFromInt(serial_ns)) / @as(f64, @floatFromInt(pool_ns)),
        });
    }

    fn warmDone(self: *const NgramTable) bool {
        return self.map.len > 0 and self.warm_bytes.load(.acquire) >= self.map.len;
    }

    fn checkedRow(self: *const NgramTable, raw: i64) !u64 {
        if (raw < 0) return error.NgramReadFailed;
        const r: u64 = @intCast(raw);
        if (r >= self.rows) return error.NgramReadFailed;
        return r;
    }

    /// Fraction of the table's pages the OS still holds, from the first page of each region of up to
    /// `RESIDENT_SAMPLE_ROWS` rows spread over `row_ids`: the rows the gather is about to read.
    fn residentFraction(self: *const NgramTable, row_ids: []const i64) f32 {
        if (row_ids.len == 0) return 0;
        const n = @min(row_ids.len, RESIDENT_SAMPLE_ROWS);
        const wl: usize = self.wcols * 4;
        const sl: usize = self.scols * 2;
        var seen: usize = 0;
        var resident: usize = 0;
        for (0..n) |k| {
            const raw_r = row_ids[k * row_ids.len / n];
            const r: usize = @intCast(self.checkedRow(raw_r) catch continue);
            if (self.bits == 16) {
                seen += 1;
                resident += @intFromBool(pageResident(self.map, self.w_off + r * self.dim * 2));
            } else {
                seen += 3;
                resident += @intFromBool(pageResident(self.map, self.w_off + r * wl));
                resident += @intFromBool(pageResident(self.map, self.s_off + r * sl));
                resident += @intFromBool(pageResident(self.map, self.b_off + r * sl));
            }
        }
        if (seen == 0) return 0;
        return @as(f32, @floatFromInt(resident)) / @as(f32, @floatFromInt(seen));
    }

    const WideArm = struct { wanted: bool, resident: ?f32, prefer_pool: bool };

    /// Which arm a wide gather takes, and the residency it was decided on (null when not sampled).
    /// A table the warm has read is trusted only while the OS still holds its pages.
    /// Dry-run plan recording skips `mincore` residency probes completely.
    fn wideArm(self: *const NgramTable, row_ids: []const i64, kv_len: u64, oversized: bool) WideArm {
        if (plan_api.session.mode == .dry) {
            return .{ .wanted = false, .resident = null, .prefer_pool = oversized or self.prefer_pool };
        }
        const mode = plePrefillPrefetchMode();
        const min_kv = plePrefillPrefetchMinKv();
        const done = !oversized and self.warmDone();
        const sampled = done and mode == .kv_gated and kv_len < min_kv;
        const resident: f32 = if (sampled) self.residentFraction(row_ids) else 0;
        const prev_arm: u8 = if (self.pool) |p| p.last_wide_arm.load(.monotonic) else 0;
        const wanted = if (sampled)
            poolPreferredWithHysteresis(oversized or self.prefer_pool, done, resident, prev_arm)
        else
            plePrefillPrefetchWanted(mode, kv_len, min_kv, oversized or self.prefer_pool, done, resident);
        if (self.pool) |p| {
            p.last_wide_arm.store(if (wanted) 2 else 1, .monotonic);
        }
        return .{
            .wanted = wanted,
            .resident = if (sampled) resident else null,
            .prefer_pool = oversized or self.prefer_pool,
        };
    }

    /// Sum a byte from each of the row's regions through the mmap, so the read cannot be
    /// elided and a missing page is faulted in. The regions mirror `preadSite`.
    fn touchRow(self: *const NgramTable, r: u64) u64 {
        const wl: usize = self.wcols * 4;
        const sl: usize = self.scols * 2;
        var regions: [3]Region = undefined;
        var count: usize = 0;
        if (self.bits == 16) {
            const len = self.dim * 2;
            regions[count] = .{ .off = self.w_off + r * len, .len = len };
            count += 1;
        } else {
            regions[count] = .{ .off = self.w_off + r * wl, .len = wl };
            regions[count + 1] = .{ .off = self.s_off + r * sl, .len = sl };
            regions[count + 2] = .{ .off = self.b_off + r * sl, .len = sl };
            count += 3;
        }
        var acc: u64 = 0;
        for (regions[0..count]) |region| {
            if (region.off + region.len > self.map.len) continue;
            var i: usize = 0;
            while (i < region.len) : (i += std.heap.page_size_min) acc +%= self.map[region.off + i];
            if (region.len > 0) acc +%= self.map[region.off + region.len - 1];
        }
        return acc;
    }

    const WARM_CHUNK: usize = 8 << 20;

    /// A table this box cannot hold (over half of RAM): read by row, never warmed or claimed.
    fn totalTableBytes(self: *const NgramTable) u64 {
        return if (self.bf16) |*store| store.totalBytes() else self.map.len;
    }

    fn residencyLimit(self: *const NgramTable) usize {
        return ngramCacheLimitFor(self.cache_ram_bytes orelse status_mod.getTotalMemBytes());
    }

    fn pastResidencyCapFor(self: *const NgramTable, ram_bytes: u64) bool {
        return self.totalTableBytes() > ngramCacheLimitFor(ram_bytes);
    }

    fn pastResidencyCap(self: *const NgramTable) bool {
        return self.totalTableBytes() > self.residencyLimit();
    }

    fn usesDirectUncachedIo(self: *const NgramTable) bool {
        if (self.bf16) |*store| return store.nocache;
        return self.pastResidencyCap() or engram_store.noCacheEnabled();
    }

    /// Call only at the table's final address; the warm thread retains `self`
    /// until close joins it.
    pub fn startWarm(self: *NgramTable) void {
        if (self.warm_thread != null) return;
        const total = self.totalTableBytes();
        if (self.bf16 == null and self.fd < 0) return;
        if (total == 0) return;
        const direct_uncached = self.usesDirectUncachedIo();
        // Warm or not, a table under its residency cap ends up in page cache through the gathers.
        if (self.claimed == 0 and !direct_uncached) {
            self.claimed = total;
            _ = page_cache_claim.fetchAdd(self.claimed, .release);
        }
        // The off arm says so: a cold first request faults rows off the SSD (38k prompt: 174 s vs 55 s).
        if (!warmEnabled()) {
            log.info("[qwen4] ngram table warm: disabled (SUSHI_NGRAM_WARM=0) - the first long prompt faults the table in from SSD\n", .{});
            return;
        }
        if (direct_uncached) {
            if (self.pastResidencyCap()) {
                log.info("[qwen4] ngram table warm: skipped, {d:.1} GB exceeds the {d:.1} GB residency cap; prefill reads requested rows\n", .{ asGb(total), asGb(self.residencyLimit()) });
            }
            return;
        }
        self.warm_stop.store(false, .release);
        self.warm_bytes.store(0, .release);
        live_warm_bytes.store(0, .release);
        live_warm_total.store(total, .release);
        log.info("[qwen4] ngram table warm: started, {d:.1} GB in the background (page cache; SUSHI_NGRAM_WARM=0 disables)\n", .{asGb(total)});
        self.warm_thread = (if (self.bf16 != null)
            std.Thread.spawn(.{}, warmBf16Main, .{self})
        else
            std.Thread.spawn(.{}, warmMain, .{self})) catch null;
    }

    fn warmBf16Main(self: *NgramTable) void {
        const store = &(self.bf16 orelse return);
        var scratch: [WARM_CHUNK]u8 align(16) = undefined;
        const wio = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(wio, .boot);
        const total: u64 = store.totalBytes();
        const shard_bytes: u64 = store.rows_per_shard * @as(u64, store.dim) * 2;
        var done: u64 = 0;
        var prog: WarmProgress = .{};
        for (store.shards) |sh| {
            const fd = store.files[sh.file].fd;
            var off: u64 = 0;
            while (off < shard_bytes) {
                if (self.warm_stop.load(.acquire)) return;
                const want: usize = @intCast(@min(shard_bytes - off, WARM_CHUNK));
                const got = std.c.pread(fd, &scratch, want, @intCast(sh.offset + off));
                if (got <= 0) return;
                off += @intCast(got);
                done += @intCast(got);
                self.warm_bytes.store(done, .release);
                live_warm_bytes.store(done, .release);
                const el: u64 = @intCast(t0.untilNow(wio, .boot).nanoseconds);
                if (prog.should(done, el)) log.info("[qwen4] ngram table warm: {d:.1}/{d:.1} GB after {d:.0} s\n", .{ asGb(done), asGb(total), @as(f64, @floatFromInt(el)) / 1e9 });
            }
        }
        const secs: f64 = @as(f64, @floatFromInt(t0.untilNow(wio, .boot).nanoseconds)) / 1e9;
        log.info("[qwen4] ngram table warm: done, {d:.1} GB in {d:.1} s (page cache; SUSHI_NGRAM_WARM=0 disables)\n", .{ asGb(total), secs });
    }

    fn warmMain(self: *NgramTable) void {
        var scratch: [WARM_CHUNK]u8 align(16) = undefined;
        const wio = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(wio, .boot);
        var off: u64 = 0;
        const total: u64 = self.map.len;
        var prog: WarmProgress = .{};
        while (off < total) {
            if (self.warm_stop.load(.acquire)) return;
            const want: usize = @intCast(@min(total - off, WARM_CHUNK));
            const got = std.c.pread(self.fd, &scratch, want, @intCast(off));
            if (got <= 0) return;
            off += @intCast(got);
            self.warm_bytes.store(off, .release);
            live_warm_bytes.store(off, .release);
            // One clock read per 8 MB pread is free next to the read itself.
            const el: u64 = @intCast(t0.untilNow(wio, .boot).nanoseconds);
            if (prog.should(off, el)) log.info("[qwen4] ngram table warm: {d:.1}/{d:.1} GB after {d:.0} s\n", .{ asGb(off), asGb(total), @as(f64, @floatFromInt(el)) / 1e9 });
        }
        const secs: f64 = @as(f64, @floatFromInt(t0.untilNow(wio, .boot).nanoseconds)) / 1e9;
        log.info("[qwen4] ngram table warm: done, {d:.1} GB in {d:.1} s (page cache; SUSHI_NGRAM_WARM=0 disables)\n", .{ asGb(total), secs });
    }

    /// Dequantize one row into `out[0..dim]` (mx.quantize packing: element i
    /// sits at bit offset i * bits of the little-endian u32 stream and may
    /// straddle a word boundary at 3/5/6 bits).
    pub fn row(self: *const NgramTable, r: u64, out: []f32) void {
        std.debug.assert(r < self.rows and out.len >= self.dim);
        if (self.bits == 16) {
            decodeBf16Row(self.map[self.w_off + r * self.dim * 2 ..][0 .. self.dim * 2], out[0..self.dim]);
            return;
        }
        const words = self.map[self.w_off + r * self.wcols * 4 ..][0 .. self.wcols * 4];
        const scales = self.map[self.s_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        const biases = self.map[self.b_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        self.dequantRow(words, scales, biases, out);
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

    /// Bytes one row occupies across the table's regions.
    fn rowBytes(self: *const NgramTable) usize {
        return if (self.bits == 16) self.dim * 2 else self.wcols * 4 + self.scols * 4;
    }

    fn regionResident(map: []align(std.heap.page_size_min) const u8, off: usize, len: usize) bool {
        if (len == 0 or len > map.len or off > map.len - len) return false;
        const ps = std.heap.page_size_min;
        const p0 = std.mem.alignBackward(usize, off, ps);
        const p1 = std.mem.alignBackward(usize, off + len - 1, ps);
        if (p0 == p1) return pageResident(map, p0);
        const span = p1 - p0 + ps;
        if (span == 2 * ps) {
            var vec: [2]u8 = .{ 0, 0 };
            const base: *align(std.heap.page_size_min) anyopaque = @ptrFromInt(@intFromPtr(map.ptr) + p0);
            if (std.c.mincore(base, span, &vec) != 0) return true;
            // Darwin MINCORE_INCORE is bit 0 (0x1); higher bits (e.g. MINCORE_PAGED_OUT = 0x20)
            // can be set on non-resident pages.
            return (vec[0] & 1) != 0 and (vec[1] & 1) != 0;
        }
        var p = p0;
        while (p <= p1) : (p += ps) {
            if (!pageResident(map, p)) return false;
        }
        return true;
    }

    /// True when at most 1 region (weight, scale, or bias slice) across the requested rows has a
    /// non-resident page in the OS page cache.
    fn rowsMostlyResident(self: *const NgramTable, row_ids: []const i64) bool {
        var misses: usize = 0;
        if (self.bits == 16) {
            const len: usize = @as(usize, self.dim) * 2;
            for (row_ids) |rid| {
                if (rid < 0 or @as(u64, @intCast(rid)) >= self.rows) return false;
                const r: usize = @intCast(rid);
                if (!regionResident(self.map, self.w_off + r * len, len)) {
                    misses += 1;
                    if (misses > 1) return false;
                }
            }
            return true;
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        for (row_ids) |rid| {
            if (rid < 0 or @as(u64, @intCast(rid)) >= self.rows) return false;
            const r: usize = @intCast(rid);
            if (!regionResident(self.map, self.w_off + r * wl, wl)) {
                misses += 1;
                if (misses > 1) return false;
            }
            if (!regionResident(self.map, self.s_off + r * sl, sl)) {
                misses += 1;
                if (misses > 1) return false;
            }
            if (!regionResident(self.map, self.b_off + r * sl, sl)) {
                misses += 1;
                if (misses > 1) return false;
            }
        }
        return true;
    }

    /// True when a narrow decode/verify gather (`<= MAX_ROWS`) can read directly from the resident
    /// mmap without waking `PrefetchPool` or issuing `pread` syscalls.
    fn narrowResidentDirect(self: *const NgramTable, row_ids: []const i64, kv_len: u64, oversized: bool) bool {
        if (plan_api.session.mode == .dry) return true;
        if (oversized or !self.warmDone()) return false;
        if (plePrefillPrefetchMode() == .on) return false;
        if (kv_len >= plePrefillPrefetchMinKv()) return false;
        return self.rowsMostlyResident(row_ids);
    }

    fn dequantRow(self: *const NgramTable, words: []const u8, scales: []const u8, biases: []const u8, out: []f32) void {
        if (self.bits == 4 and self.group_size % 8 == 0) {
            const wpg = self.group_size / 8;
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc = bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little));
                const bi = bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little));
                var wi: u32 = 0;
                while (wi < wpg) : (wi += 1) {
                    var word = std.mem.readInt(u32, words[(g * wpg + wi) * 4 ..][0..4], .little);
                    inline for (0..8) |_| {
                        out[dst] = @as(f32, @floatFromInt(word & 0xF)) * sc + bi;
                        word >>= 4;
                        dst += 1;
                    }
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

    fn dequantRowBf16(self: *const NgramTable, words: []const u8, scales: []const u8, biases: []const u8, out: []u16) void {
        if (self.bits == 4 and self.group_size % 8 == 0) {
            const wpg = self.group_size / 8;
            var g: u32 = 0;
            var dst: usize = 0;
            while (g < self.scols) : (g += 1) {
                const sc = bf16ToF32(std.mem.readInt(u16, scales[g * 2 ..][0..2], .little));
                const bi = bf16ToF32(std.mem.readInt(u16, biases[g * 2 ..][0..2], .little));
                var wi: u32 = 0;
                while (wi < wpg) : (wi += 1) {
                    var word = std.mem.readInt(u32, words[(g * wpg + wi) * 4 ..][0..4], .little);
                    inline for (0..8) |_| {
                        out[dst] = f32ToBf16(@as(f32, @floatFromInt(word & 0xF)) * sc + bi);
                        word >>= 4;
                        dst += 1;
                    }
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

    fn rowQuantBf16(self: *const NgramTable, r: u64, out: []u16) void {
        std.debug.assert(self.bits < 16 and r < self.rows and out.len >= self.dim);
        const words = self.map[self.w_off + r * self.wcols * 4 ..][0 .. self.wcols * 4];
        const scales = self.map[self.s_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        const biases = self.map[self.b_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        self.dequantRowBf16(words, scales, biases, out);
    }

    /// Gather + concatenate quantized rows directly into bf16 words (bit-identical to `gatherChecked`
    /// followed by round-to-nearest-even bf16 conversion, with zero intermediate f32 buffer).
    pub fn gatherQuantToBf16Checked(self: *const NgramTable, row_ids: []const i64, out: []u16, kv_len: u64) !void {
        std.debug.assert(self.bf16 == null and self.bits < 16);
        std.debug.assert(out.len >= row_ids.len * self.dim);
        if (plan_api.session.mode == .dry) {
            @memset(out[0 .. row_ids.len * self.dim], 0);
            return;
        }
        const need: usize = self.rowBytes();
        const wide = row_ids.len > PrefetchPool.MAX_ROWS;
        const oversized = self.usesDirectUncachedIo();
        const arm = if (wide) self.wideArm(row_ids, kv_len, oversized) else null;
        const wide_ok = if (wide) arm.?.wanted else !self.narrowResidentDirect(row_ids, kv_len, oversized);
        const pooled = wide_ok and self.pool != null and self.fd >= 0 and need <= PrefetchPool.ROW_BUF;
        if (wide) notePrefillGatherArm(pooled, row_ids.len, PrefetchPool.MAX_ROWS, prefillGatherWhy(wide_ok, pooled, arm.?, self.prefer_pool), arm.?.resident);
        if (pooled) {
            const p = self.pool.?;
            const wl: usize = self.wcols * 4;
            const sl: usize = self.scols * 2;
            var start: usize = 0;
            while (start < row_ids.len) : (start += PrefetchPool.MAX_ROWS) {
                const end = @min(start + PrefetchPool.MAX_ROWS, row_ids.len);
                if (!p.run(self, row_ids[start..end])) return error.NgramReadFailed;
                for (start..end) |i| {
                    const b = &p.bufs[p.slotOf(i - start)];
                    self.dequantRowBf16(b[0..wl], b[wl .. wl + sl], b[wl + sl .. wl + 2 * sl], out[i * self.dim ..][0..self.dim]);
                }
            }
            return;
        }
        for (row_ids, 0..) |r, i| self.rowQuantBf16(try self.checkedRow(r), out[i * self.dim ..][0..self.dim]);
    }

    /// Gather + concatenate the `n_heads` rows of each token: `out` is
    /// `[ids.len / n_heads][n_heads * dim]` row-major. `kv_len` is the context position;
    /// pooled and mapped reads produce identical bytes.
    pub fn gatherChecked(self: *const NgramTable, row_ids: []const i64, out: []f32, kv_len: u64) !void {
        if (plan_api.session.mode == .dry) {
            const dim: usize = if (self.bf16) |*store| store.dim else self.dim;
            @memset(out[0 .. row_ids.len * dim], 0);
            return;
        }
        if (self.bf16) |*store| {
            const need: usize = @as(usize, store.dim) * 2;
            if (self.pool) |pool| {
                if (row_ids.len > PrefetchPool.MAX_ROWS and need <= PrefetchPool.ROW_BUF) {
                    if (!try pool.runBf16(self, row_ids, out)) return error.NgramReadFailed;
                    return;
                }
                if (need <= PrefetchPool.ROW_BUF) {
                    var start: usize = 0;
                    while (start < row_ids.len) : (start += PrefetchPool.MAX_ROWS) {
                        const end = @min(start + PrefetchPool.MAX_ROWS, row_ids.len);
                        if (!pool.run(self, row_ids[start..end])) return error.NgramReadFailed;
                        for (start..end) |i| try store.decodeRowBytes(pool.bufs[pool.slotOf(i - start)][0..need], out[i * store.dim ..][0..store.dim]);
                    }
                    return;
                }
            }
            return store.gather(row_ids, out) catch return error.NgramReadFailed;
        }
        const need: usize = self.rowBytes();
        const wide = row_ids.len > PrefetchPool.MAX_ROWS;
        const oversized = self.usesDirectUncachedIo();
        const arm = if (wide) self.wideArm(row_ids, kv_len, oversized) else null;
        const wide_ok = if (wide) arm.?.wanted else !self.narrowResidentDirect(row_ids, kv_len, oversized);
        // Announce the arm that actually runs, not the lever that permits it.
        const pooled = wide_ok and self.pool != null and self.fd >= 0 and need <= PrefetchPool.ROW_BUF;
        const whole_chunk = wide and oversized and self.bits == 16;
        if (wide) notePrefillGatherArm(pooled, row_ids.len, if (whole_chunk) row_ids.len else PrefetchPool.MAX_ROWS, prefillGatherWhy(wide_ok, pooled, arm.?, self.prefer_pool), arm.?.resident);
        if (pooled and whole_chunk) {
            if (!try self.pool.?.runBf16(self, row_ids, out)) return error.NgramReadFailed;
            return;
        } else if (pooled) {
            const p = self.pool.?;
            const wl: usize = self.wcols * 4;
            const sl: usize = self.scols * 2;
            var start: usize = 0;
            while (start < row_ids.len) : (start += PrefetchPool.MAX_ROWS) {
                const end = @min(start + PrefetchPool.MAX_ROWS, row_ids.len);
                if (!p.run(self, row_ids[start..end])) return error.NgramReadFailed;
                for (start..end) |i| {
                    const b = &p.bufs[p.slotOf(i - start)];
                    if (self.bits == 16) {
                        decodeBf16Row(b[0 .. self.dim * 2], out[i * self.dim ..][0..self.dim]);
                    } else {
                        self.dequantRow(b[0..wl], b[wl .. wl + sl], b[wl + sl .. wl + 2 * sl], out[i * self.dim ..][0..self.dim]);
                    }
                }
            }
            return;
        }
        for (row_ids, 0..) |r, i| self.row(try self.checkedRow(r), out[i * self.dim ..][0..self.dim]);
    }

    pub fn gatherBf16Checked(self: *const NgramTable, allocator: std.mem.Allocator, row_ids: []const i64, out: []u16, kv_len: u64) !void {
        std.debug.assert(self.bits == 16);
        std.debug.assert(out.len >= row_ids.len * self.dim);
        if (plan_api.session.mode == .dry) {
            @memset(out[0 .. row_ids.len * self.dim], 0);
            return;
        }
        const need = self.rowBytes();
        if (self.bf16) |*store| {
            if (self.pool) |pool| {
                if (row_ids.len > PrefetchPool.MAX_ROWS and need <= PrefetchPool.ROW_BUF) {
                    if (!try pool.runBf16Into(self, row_ids, .{ .words = out }, allocator)) return error.NgramReadFailed;
                    return;
                }
                if (need <= PrefetchPool.ROW_BUF) {
                    var start: usize = 0;
                    while (start < row_ids.len) : (start += PrefetchPool.MAX_ROWS) {
                        const end = @min(start + PrefetchPool.MAX_ROWS, row_ids.len);
                        if (!pool.run(self, row_ids[start..end])) return error.NgramReadFailed;
                        for (start..end) |i| copyBf16Words(pool.bufs[pool.slotOf(i - start)][0..need], out[i * self.dim ..][0..self.dim]);
                    }
                    return;
                }
            }
            const raw = try allocator.alloc(u8, need);
            defer allocator.free(raw);
            for (row_ids, 0..) |r, i| {
                store.readRowBytes(r, raw) catch return error.NgramReadFailed;
                copyBf16Words(raw, out[i * self.dim ..][0..self.dim]);
            }
            return;
        }
        const wide = row_ids.len > PrefetchPool.MAX_ROWS;
        const oversized = self.usesDirectUncachedIo();
        const arm = if (wide) self.wideArm(row_ids, kv_len, oversized) else null;
        const wide_ok = if (wide) arm.?.wanted else !self.narrowResidentDirect(row_ids, kv_len, oversized);
        const pooled = wide_ok and self.pool != null and self.fd >= 0 and need <= PrefetchPool.ROW_BUF;
        const whole_chunk = wide and oversized;
        if (wide) notePrefillGatherArm(pooled, row_ids.len, if (whole_chunk) row_ids.len else PrefetchPool.MAX_ROWS, prefillGatherWhy(wide_ok, pooled, arm.?, self.prefer_pool), arm.?.resident);
        if (pooled and whole_chunk) {
            if (!try self.pool.?.runBf16Into(self, row_ids, .{ .words = out }, allocator)) return error.NgramReadFailed;
            return;
        } else if (pooled) {
            const pool = self.pool.?;
            var start: usize = 0;
            while (start < row_ids.len) : (start += PrefetchPool.MAX_ROWS) {
                const end = @min(start + PrefetchPool.MAX_ROWS, row_ids.len);
                if (!pool.run(self, row_ids[start..end])) return error.NgramReadFailed;
                for (start..end) |i| copyBf16Words(pool.bufs[pool.slotOf(i - start)][0..need], out[i * self.dim ..][0..self.dim]);
            }
            return;
        }
        for (row_ids, 0..) |r, i| {
            const off = self.w_off + @as(usize, @intCast(try self.checkedRow(r))) * need;
            copyBf16Words(self.map[off..][0..need], out[i * self.dim ..][0..self.dim]);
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
            return std.c.pread(self.fd, buf.ptr, len, @intCast(self.w_off + r * len)) == @as(isize, @intCast(len));
        }
        const wl: usize = @as(usize, self.wcols) * 4;
        const sl: usize = @as(usize, self.scols) * 2;
        if (wl + 2 * sl > buf.len) return false;
        const off: usize, const dst: []u8 = switch (region) {
            0 => .{ self.w_off + r * wl, buf[0..wl] },
            1 => .{ self.s_off + r * sl, buf[wl .. wl + sl] },
            else => .{ self.b_off + r * sl, buf[wl + sl .. wl + 2 * sl] },
        };
        return std.c.pread(self.fd, dst.ptr, dst.len, @intCast(off)) == @as(isize, @intCast(dst.len));
    }
};

/// Headroom-gated row capacity for `NgramRowCache` when an n-gram table exceeds the OS page-cache residency cap.
/// Keeps RAM overhead modest (28–112 MiB quantized / 84–336 MiB BF16) while eliminating repeat 3-pread & `F_NOCACHE` hits.
pub fn ngramRowCacheCapRows(ram_bytes: u64) u64 {
    const gib: u64 = 1 << 30;
    if (ram_bytes < 32 * gib) return 0;
    if (ram_bytes < 64 * gib) return 256 << 10;
    if (ram_bytes < 128 * gib) return 512 << 10;
    return 1 << 20;
}

/// Pure helper honoring `SUSHI_ENGRAM_CACHE_ROWS` (`env.cache_rows`) over the RAM-tiered default.
pub fn ngramRowCacheCapRowsWithEnv(ram_bytes: u64, env: engram_store.EnvOverrides) u64 {
    return env.cache_rows orelse ngramRowCacheCapRows(ram_bytes);
}

/// Effective `NgramRowCache` row capacity shared between the host-RAM bill (`ngramRowCacheBytes`)
/// and runtime table open (`NgramTable.openWithRamBytes` / `openBf16WithRamBytes`).
pub fn effectiveNgramRowCacheCapRows(ram_bytes: u64) u64 {
    return ngramRowCacheCapRowsWithEnv(ram_bytes, engram_store.envOverrides());
}

/// Effective host RAM ceiling for Qwen4 PLE residency/caching, honoring `--memory-budget-gb` overrides.
pub fn ngramCacheRamBytes(config: *const model_mod.ModelConfig) u64 {
    const total = status_mod.getTotalMemBytes();
    const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
        config.expert_memory_budget_tenths
    else
        config.overrides.memory_budget_tenths;
    const budget: u64 = if (tenths > 0) (@as(u64, tenths) * (1 << 30)) / 10 else 0;
    if (budget == 0) return total;
    return if (total > 0) @min(total, budget) else budget;
}

/// Pure host-memory bill for Qwen4 PLE `NgramRowCache` when the table exceeds half RAM or `SUSHI_ENGRAM_NOCACHE=1`.
pub fn ngramRowCacheBytes(config: *const model_mod.ModelConfig) u64 {
    return ngramRowCacheBytesWithEnv(config, engram_store.envOverrides());
}

/// Pure host-memory bill for Qwen4 PLE `NgramRowCache` with explicit environment overrides.
pub fn ngramRowCacheBytesWithEnv(config: *const model_mod.ModelConfig, env: engram_store.EnvOverrides) u64 {
    if (config.ple_layer_idx < 0) return 0;
    if (config.ngram_size < 2 or config.ngram_size > MAX_NGRAM_SIZE) return 0;
    if (config.heads_per_ngram == 0 or config.heads_per_ngram > MAX_HEADS / (config.ngram_size - 1)) return 0;
    if (config.ngram_vocab_divisor == 0 or config.ngram_vocab_base < 2) return 0;
    const n_heads: u32 = (config.ngram_size - 1) * config.heads_per_ngram;
    const ple_dim: u32 = if (config.ple_embed_dim > 0) config.ple_embed_dim else config.hidden_size;
    const dim: u32 = ple_dim / n_heads;
    if (dim == 0) return 0;

    const ram_bytes = ngramCacheRamBytes(config);
    const cap_rows = ngramRowCacheCapRowsWithEnv(ram_bytes, env);
    if (cap_rows == 0) return 0;

    const hash = NgramHash.init(
        config.vocab_size,
        config.ngram_size,
        config.heads_per_ngram,
        config.ngram_vocab_base,
        config.ngram_vocab_divisor,
        config.ngram_seed,
        0,
        config.ngram_eos,
    ) catch return 0;
    if (hash.total_rows == 0) return 0;

    const is_bf16 = config.ngramTableSource() != .quantized or
        (config.expert_layout == .bf16_fused and config.quant_bits == 0);
    const rb: u64 = if (is_bf16)
        @as(u64, dim) * 2
    else blk: {
        const wcols: u64 = (@as(u64, dim) * 4 + 31) / 32;
        const scols: u64 = (@as(u64, dim) + 31) / 32;
        break :blk wcols * 4 + scols * 4;
    };
    if (rb == 0 or rb > PrefetchPool.ROW_BUF) return 0;

    const total_bytes: u64 = hash.total_rows *| rb;
    const limit: u64 = ngramCacheLimitFor(ram_bytes);
    if (total_bytes <= limit and !(env.nocache orelse false)) return 0;
    return NgramRowCache.bytesFor(@min(cap_rows, hash.total_rows), @intCast(rb), 0);
}

/// Unified scan-resistant 8-way LRU + 2-hit doorkeeper row cache (`EngramStore.RowCache`),
/// allocated only for oversized / `F_NOCACHE` tables so resident `1x` mmap paths pay zero RAM.
pub const NgramRowCache = engram_store.RowCache;

/// Pooled PLE row gatherer backed by the shared exact-count `EngramStore.ReadPool` (zero eagerly spawned
/// threads on boot, zero busy-spin, respects `SUSHI_ENGRAM_THREADS` uniformly across architectures).
/// The caller owns each job's table, rows and output until all workers finish.
const PrefetchPool = struct {
    const MAX_ROWS = 64;
    const ROW_BUF = 512;
    const DEFAULT_SPIN_LIMIT: usize = 2048;
    const RowRead = struct {
        row: i64,
        dst: usize,

        fn less(_: void, a: RowRead, b: RowRead) bool {
            return a.row < b.row;
        }
    };
    const WideOutput = union(enum) {
        floats: []f32,
        words: []u16,
    };

    read_pool: *engram_store.ReadPool,
    /// When `0` (tests), forces non-participating condvar wait on `ReadPool.part_done_cv`.
    spin_limit: usize = DEFAULT_SPIN_LIMIT,
    wide_preads: std.atomic.Value(u64) = .init(0),
    narrow_preads: std.atomic.Value(u64) = .init(0),
    condvar_waits: std.atomic.Value(u64) = .init(0),
    unique_rows: [MAX_ROWS]i64 = undefined,
    miss_rows: [MAX_ROWS]i64 = undefined,
    miss_slots: [MAX_ROWS]u8 = undefined,
    row_slot: [MAX_ROWS]u8 = undefined,
    bufs: [MAX_ROWS][ROW_BUF]u8 = undefined,
    failed: std.atomic.Value(u32) = .init(0),
    /// Fan-out rounds issued; the engagement counter the prefill test reads.
    runs: std.atomic.Value(u64) = .init(0),
    /// Last wide gather arm for hysteresis (`0` unset, `1` serial, `2` pooled).
    last_wide_arm: std.atomic.Value(u8) = .init(0),

    fn create() !*PrefetchPool {
        const a = std.heap.page_allocator;
        const p = try a.create(PrefetchPool);
        errdefer a.destroy(p);
        const rp = try engram_store.ReadPool.create(a);
        p.* = .{ .read_pool = rp };
        return p;
    }

    fn destroy(self: *PrefetchPool) void {
        self.read_pool.destroy();
        std.heap.page_allocator.destroy(self);
    }

    /// Sorts `rows` ascending by row ID, deduplicates into `unique_out[0..n_unique]`,
    /// and writes `slot_out[orig_idx] = unique_idx` so callers scatter back bit-identically.
    fn planSortedUnique(rows: []const i64, unique_out: []i64, slot_out: []u8) usize {
        std.debug.assert(rows.len <= MAX_ROWS);
        if (rows.len == 0) return 0;
        var order: [MAX_ROWS]RowRead = undefined;
        for (rows, 0..) |r, i| order[i] = .{ .row = r, .dst = i };
        std.sort.insertion(RowRead, order[0..rows.len], {}, RowRead.less);
        var n_unique: usize = 0;
        for (order[0..rows.len], 0..) |item, k| {
            if (k == 0 or item.row != order[k - 1].row) {
                unique_out[n_unique] = item.row;
                n_unique += 1;
            }
            slot_out[item.dst] = @intCast(n_unique - 1);
        }
        return n_unique;
    }

    fn slotOf(self: *const PrefetchPool, idx: usize) usize {
        return self.row_slot[idx];
    }

    fn lookupCacheBatch(
        cache: *NgramRowCache,
        unique_rows: []const i64,
        bufs: *[MAX_ROWS][ROW_BUF]u8,
        miss_rows: []i64,
        miss_slots: []u8,
    ) usize {
        cache.lock();
        defer cache.unlock();
        var n_miss: usize = 0;
        for (unique_rows, 0..) |row, u| {
            if (cache.lookupI64Locked(row)) |raw| {
                @memcpy(bufs[u][0..raw.len], raw);
            } else {
                miss_rows[n_miss] = row;
                miss_slots[n_miss] = @intCast(u);
                n_miss += 1;
            }
        }
        return n_miss;
    }

    fn insertCacheBatch(
        cache: *NgramRowCache,
        miss_rows: []const i64,
        miss_slots: []const u8,
        bufs: *const [MAX_ROWS][ROW_BUF]u8,
    ) void {
        cache.lock();
        defer cache.unlock();
        for (miss_rows, miss_slots) |row, slot| {
            cache.insertI64Locked(row, bufs[slot][0..cache.wl]);
        }
    }

    /// Resolves cached BF16 rows in a sorted `refs` slice in-place under one lock, compacting missed runs to `refs[0..n_miss]`.
    fn filterWideBf16Cache(
        cache: *NgramRowCache,
        dim: u32,
        refs: []RowRead,
        out: WideOutput,
    ) usize {
        const need: usize = @as(usize, dim) * 2;
        if (need != cache.wl) return refs.len;
        cache.lock();
        defer cache.unlock();
        var miss_len: usize = 0;
        var i: usize = 0;
        while (i < refs.len) {
            const row = refs[i].row;
            var end = i + 1;
            while (end < refs.len and refs[end].row == row) : (end += 1) {}
            if (cache.lookupI64Locked(row)) |raw| {
                switch (out) {
                    .floats => |dst| {
                        var decoded: [ROW_BUF / 2]f32 = undefined;
                        NgramTable.decodeBf16Row(raw, decoded[0..dim]);
                        for (refs[i..end]) |ref| @memcpy(dst[ref.dst * dim ..][0..dim], decoded[0..dim]);
                    },
                    .words => |dst| {
                        for (refs[i..end]) |ref| NgramTable.copyBf16Words(raw, dst[ref.dst * dim ..][0..dim]);
                    },
                }
            } else {
                for (refs[i..end]) |ref| {
                    refs[miss_len] = ref;
                    miss_len += 1;
                }
            }
            i = end;
        }
        return miss_len;
    }

    /// Sorts/dedups `rows` ascending, serves hits from `table.row_cache` when present, and reads missed
    /// unique rows into `bufs`; callers read slot `self.slotOf(i)` for caller index `i`.
    fn run(self: *PrefetchPool, table: *const NgramTable, rows: []const i64) bool {
        if (rows.len == 0) return true;
        std.debug.assert(rows.len <= MAX_ROWS);
        const n_unique = planSortedUnique(rows, &self.unique_rows, &self.row_slot);
        if (table.row_cache) |cache| {
            const n_miss = lookupCacheBatch(cache, self.unique_rows[0..n_unique], &self.bufs, &self.miss_rows, &self.miss_slots);
            if (n_miss == 0) return true;
            const ok = self.dispatch(table, self.miss_rows[0..n_miss], self.miss_slots[0..n_miss], null, &.{});
            if (ok) insertCacheBatch(cache, self.miss_rows[0..n_miss], self.miss_slots[0..n_miss], &self.bufs);
            return ok;
        }
        for (0..n_unique) |u| self.miss_slots[u] = @intCast(u);
        return self.dispatch(table, self.unique_rows[0..n_unique], self.miss_slots[0..n_unique], null, &.{});
    }

    fn runBf16(self: *PrefetchPool, table: *const NgramTable, rows: []const i64, out: []f32) !bool {
        return self.runBf16Into(table, rows, .{ .floats = out }, std.heap.page_allocator);
    }

    fn runBf16Into(self: *PrefetchPool, table: *const NgramTable, rows: []const i64, out: WideOutput, allocator: std.mem.Allocator) !bool {
        const refs = try allocator.alloc(RowRead, rows.len);
        defer allocator.free(refs);
        for (refs, rows, 0..) |*ref, row, dst| ref.* = .{ .row = row, .dst = dst };
        std.mem.sort(RowRead, refs, {}, RowRead.less);
        const miss_refs = if (table.row_cache) |cache|
            refs[0..filterWideBf16Cache(cache, table.dim, refs, out)]
        else
            refs;
        if (miss_refs.len == 0) return true;
        const before = self.wide_preads.load(.monotonic);
        const ok = self.dispatch(table, rows, &.{}, out, miss_refs);
        if (trunk_mod.diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) {
            log.info("[qwen4-prof] ple reads rows={d} preads={d} rounds=1\n", .{ rows.len, self.wide_preads.load(.monotonic) - before });
        }
        return ok;
    }

    const DispatchTask = struct {
        const WIDE_INSERT_BATCH: usize = 32;

        pool: *PrefetchPool,
        table: *const NgramTable,
        rows: []const i64,
        buf_slots: []const u8,
        wide_out: ?WideOutput,
        refs: []const RowRead,

        fn runPart(raw: *anyopaque, slot: usize, stride: usize, _: usize) bool {
            const self: *DispatchTask = @ptrCast(@alignCast(raw));
            const table = self.table;
            if (self.wide_out) |output| {
                const refs = self.refs;
                const row_bytes: usize = @as(usize, table.dim) * 2;
                std.debug.assert(row_bytes <= ROW_BUF);
                var batch_rows: [WIDE_INSERT_BATCH]i64 = undefined;
                var batch_raw: [WIDE_INSERT_BATCH * ROW_BUF]u8 = undefined;
                var batch_len: usize = 0;
                var reads: u64 = 0;
                var ok = true;
                var i = slot;
                while (i < refs.len) : (i += stride) {
                    if (i > 0 and refs[i - 1].row == refs[i].row) continue;
                    reads += 1;
                    const row_dst = batch_raw[batch_len * row_bytes ..][0..row_bytes];
                    if (table.preadSite(refs[i].row, 0, row_dst)) {
                        switch (output) {
                            .floats => |out| {
                                var decoded: [ROW_BUF / 2]f32 = undefined;
                                NgramTable.decodeBf16Row(row_dst, decoded[0..table.dim]);
                                var j = i;
                                while (j < refs.len and refs[j].row == refs[i].row) : (j += 1) {
                                    @memcpy(out[refs[j].dst * table.dim ..][0..table.dim], decoded[0..table.dim]);
                                }
                            },
                            .words => |out| {
                                var j = i;
                                while (j < refs.len and refs[j].row == refs[i].row) : (j += 1) {
                                    NgramTable.copyBf16Words(row_dst, out[refs[j].dst * table.dim ..][0..table.dim]);
                                }
                            },
                        }
                        if (table.row_cache) |cache| {
                            batch_rows[batch_len] = refs[i].row;
                            batch_len += 1;
                            if (batch_len == WIDE_INSERT_BATCH) {
                                cache.insertBatchI64(batch_rows[0..batch_len], batch_raw[0 .. batch_len * row_bytes], row_bytes);
                                batch_len = 0;
                            }
                        }
                    } else {
                        _ = self.pool.failed.fetchAdd(1, .acq_rel);
                        ok = false;
                    }
                }
                if (table.row_cache) |cache| {
                    if (batch_len > 0) {
                        cache.insertBatchI64(batch_rows[0..batch_len], batch_raw[0 .. batch_len * row_bytes], row_bytes);
                    }
                }
                _ = self.pool.wide_preads.fetchAdd(reads, .monotonic);
                return ok;
            }
            const regions: usize = if (table.bf16 != null or table.bits == 16) 1 else 3;
            const n_rows = self.rows.len;
            var reads: u64 = 0;
            var ok = true;
            var i = slot;
            while (i < n_rows * regions) : (i += stride) {
                const region = i / n_rows;
                const r_idx = i % n_rows;
                const dst_slot: usize = self.buf_slots[r_idx];
                reads += 1;
                if (!table.preadSite(self.rows[r_idx], region, &self.pool.bufs[dst_slot])) {
                    _ = self.pool.failed.fetchAdd(1, .acq_rel);
                    ok = false;
                }
            }
            _ = self.pool.narrow_preads.fetchAdd(reads, .monotonic);
            return ok;
        }
    };

    fn dispatch(self: *PrefetchPool, table: *const NgramTable, rows: []const i64, buf_slots: []const u8, out: ?WideOutput, refs: []const RowRead) bool {
        const regions: usize = if (table.bf16 != null or table.bits == 16) 1 else 3;
        const total_work: usize = if (out != null) refs.len else rows.len * regions;
        if (total_work == 0) return true;
        _ = self.runs.fetchAdd(1, .monotonic);
        self.failed.store(0, .release);
        const active: usize = @min(engram_store.maxParThreads(), total_work);
        var task: DispatchTask = .{
            .pool = self,
            .table = table,
            .rows = rows,
            .buf_slots = buf_slots,
            .wide_out = out,
            .refs = refs,
        };
        const caller_participates = self.spin_limit > 0;
        if (active == 1 and caller_participates) {
            return DispatchTask.runPart(&task, 0, 1, 0) and self.failed.load(.acquire) == 0;
        }
        return self.read_pool.runTasks(&task, DispatchTask.runPart, null, active, caller_participates, &self.condvar_waits) and self.failed.load(.acquire) == 0;
    }
};

/// Engagement lines: suppressed during plan recording (`plan_api.recording()`), and in live serving
/// logged at most once per `(arm, bucket)` so partial residency swings do not spam every chunk.
/// Narrowest gather that is a genuine prefill chunk rather than a warmup forward.
pub const PREFILL_SAY_MIN_ROWS: usize = 1024;

/// [arm][bucket]: arm 0/1 = serial/pooled, bucket 0/1 = warmup/prefill width.
pub var ple_prefill_arm_said: [2][2]std.atomic.Value(bool) =
    .{ .{ .init(false), .init(false) }, .{ .init(false), .init(false) } };

/// The arm of the last prefill-width line: 0 none yet, 1 serial, 2 pooled.
pub var ple_prefill_last_arm = std.atomic.Value(u8).init(0);

fn notePrefillGatherArm(pooled: bool, rows: usize, batch_rows: usize, why: []const u8, resident: ?f32) void {
    if (plan_api.recording()) return;
    const arm: usize = if (pooled) 1 else 0;
    const bucket: usize = if (rows >= PREFILL_SAY_MIN_ROWS) 1 else 0;
    if (bucket == 1) {
        _ = ple_prefill_last_arm.swap(@intCast(arm + 1), .monotonic);
    }
    if (ple_prefill_arm_said[arm][bucket].swap(true, .monotonic)) return;
    const width: []const u8 = if (bucket == 1) "prefill width" else "warmup width";
    var sbuf: [48]u8 = undefined;
    const seen: []const u8 = if (resident) |r| std.fmt.bufPrint(&sbuf, ", sampled residency {d:.1}%", .{r * 100}) catch "" else "";
    if (pooled) {
        const batches = (rows + batch_rows - 1) / batch_rows;
        log.info("[qwen4] PLE prefill gather: POOLED ({s}: {d} rows, {d} batches of {d}; {s}{s}, kv gate {d}; QWEN4_PLE_PREFETCH_PREFILL=0 forces the serial walk)\n", .{ width, rows, batches, batch_rows, why, seen, plePrefillPrefetchMinKv() });
    } else {
        log.info("[qwen4] PLE prefill gather: SERIAL mmap walk ({s}: {d} rows; {s}{s}, kv gate {d}; QWEN4_PLE_PREFETCH_PREFILL=1 forces the pool)\n", .{ width, rows, why, seen, plePrefillPrefetchMinKv() });
    }
}

/// Test seams for the prefill gate below.
pub var ple_prefill_prefetch_override: ?bool = null;
pub var ple_prefill_min_kv_override: ?u64 = null;

/// The kv length past which a wide prefill gather takes the pool: the top of the measured
/// cost range (the pool loses at every rung to 256k on a resident table; the only win is the
/// evicted table on the 374k ladder).
pub const PREFILL_PREFETCH_MIN_KV: u64 = 262144;

pub const PrefillPrefetchMode = enum { off, kv_gated, on };

/// `QWEN4_PLE_PREFETCH_PREFILL`: absent = the kv gate, `0` = serial walk, `1` = pool.
pub fn plePrefillPrefetchModeFromEnv(raw: ?[]const u8) PrefillPrefetchMode {
    const r = raw orelse return .kv_gated;
    if (r.len == 0) return .kv_gated;
    if (r[0] == '0') return .off;
    if (r[0] == '1') return .on;
    return .kv_gated;
}

const Region = struct { off: usize, len: usize };

pub const Calibration = struct { serial_ns: u64 = 0, pool_ns: u64 = 0, rows: usize = 0 };

fn asMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / (1000.0 * 1000.0);
}

fn calibRow(seed: *u64, rows: u64) u64 {
    seed.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = seed.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    z ^= z >> 31;
    return z % rows;
}

pub const PLE_CALIBRATION_ROWS: usize = 128;

/// Keep the serial default unless the pool wins beyond timing noise.
pub const PLE_CALIBRATION_MARGIN_PCT: u64 = 20;

/// Which arm the calibration picked. Unreadable timings (0) never claim the pool.
pub fn plePrefillPrefetchArm(serial_ns: u64, pool_ns: u64) bool {
    if (serial_ns == 0 or pool_ns == 0) return false;
    return pool_ns * 100 < serial_ns * (100 - PLE_CALIBRATION_MARGIN_PCT);
}

/// Fraction of sampled table pages the OS must still hold for the serial walk to beat the pool: every miss
/// is a serial SSD fault, so the walk loses to the pool well before the table is half evicted.
pub const RESIDENT_MIN: f32 = 0.99;
/// Lower residency band to leave SERIAL for POOLED once already walking serially, dampening 1–4% sampling
/// jitter near `RESIDENT_MIN` so live prefill chunks do not bounce POOLED <-> SERIAL on every chunk.
pub const RESIDENT_HYSTERESIS_LOW: f32 = 0.95;
pub const RESIDENT_SAMPLE_ROWS: usize = 256;

/// The calibration reads the table before the warm, so a pool it chose on a cold table stops paying once the warm
/// has read every byte AND the OS still holds those pages; a warmed table the OS evicted again keeps the pool.
pub fn poolPreferred(prefer_pool: bool, warm_done: bool, resident_fraction: f32) bool {
    if (!warm_done) return prefer_pool;
    return resident_fraction < RESIDENT_MIN;
}

/// Hysteresis-guarded version of `poolPreferred` used on live wide gathers:
/// `prev_arm == 1` (currently SERIAL) stays SERIAL until residency drops below `RESIDENT_HYSTERESIS_LOW`;
/// `prev_arm == 2` (currently POOLED) stays POOLED until residency reaches `RESIDENT_MIN`.
pub fn poolPreferredWithHysteresis(prefer_pool: bool, warm_done: bool, resident_fraction: f32, prev_arm: u8) bool {
    if (!warm_done) return prefer_pool;
    return switch (prev_arm) {
        1 => resident_fraction < RESIDENT_HYSTERESIS_LOW,
        2 => resident_fraction < RESIDENT_MIN,
        else => resident_fraction < RESIDENT_MIN,
    };
}

/// The kv gate still forces the pool past the threshold, whatever the measurement said.
pub fn plePrefillPrefetchWanted(mode: PrefillPrefetchMode, kv_len: u64, min_kv: u64, prefer_pool: bool, warm_done: bool, resident_fraction: f32) bool {
    return switch (mode) {
        .off => false,
        .on => true,
        .kv_gated => kv_len >= min_kv or poolPreferred(prefer_pool, warm_done, resident_fraction),
    };
}

/// True when the page holding `off` is in the OS page cache.
fn pageResident(map: []align(std.heap.page_size_min) const u8, off: usize) bool {
    if (off >= map.len) return false;
    const page = std.mem.alignBackward(usize, off, std.heap.page_size_min);
    var vec: [1]u8 = .{0};
    const base: *align(std.heap.page_size_min) anyopaque = @ptrFromInt(@intFromPtr(map.ptr) + page);
    if (std.c.mincore(base, std.heap.page_size_min, &vec) != 0) return true; // unreadable: do not demote the arm
    return (vec[0] & 1) != 0;
}

fn plePrefillPrefetchMinKv() u64 {
    return ple_prefill_min_kv_override orelse PREFILL_PREFETCH_MIN_KV;
}

fn plePrefillPrefetchMode() PrefillPrefetchMode {
    if (ple_prefill_prefetch_override) |v| return if (v) .on else .off;
    const S = struct {
        var v: ?PrefillPrefetchMode = null;
    };
    if (S.v) |v| return v;
    const raw = std.c.getenv("QWEN4_PLE_PREFETCH_PREFILL");
    const m = plePrefillPrefetchModeFromEnv(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    S.v = m;
    return m;
}

/// Why a wide gather took its arm, for the engagement line.
fn prefillGatherWhy(wanted: bool, pooled: bool, arm: NgramTable.WideArm, measured_pool: bool) []const u8 {
    if (wanted and !pooled) return "no pool";
    if (plePrefillPrefetchMode() != .kv_gated) return "QWEN4_PLE_PREFETCH_PREFILL";
    if (arm.resident != null) return if (wanted) "the warm finished but the OS evicted the table again" else "the warm finished and the table is resident";
    if (arm.prefer_pool) return "pool measured faster";
    if (wanted) return "kv past the gate";
    return if (measured_pool) "the warm made the table resident, kv under the gate" else "serial measured faster, kv under the gate";
}

pub fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

// ── tests ──

const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;

var test_ngram_cache_limit: ?usize = null;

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

test "ngram oversized bf16: first chunk uses one pool round and preserves every row bit" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(f32, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    const before = pool.runs.load(.monotonic);
    try f.table.gatherChecked(&ids, out, 0);
    try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
    try f.expectRows(&ids, out);

    test_ngram_cache_limit = f.bytes.len;
    const resident = pool.runs.load(.monotonic);
    try f.table.gatherChecked(&ids, out, 0);
    try testing.expectEqual(resident, pool.runs.load(.monotonic));
    try f.expectRows(&ids, out);

    test_ngram_cache_limit = f.bytes.len - 1;
    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    try f.table.gatherChecked(&ids, out, 0);
    try testing.expectEqual(resident, pool.runs.load(.monotonic));
    try f.expectRows(&ids, out);

    try f.table.gatherChecked(ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM], 0);
    try testing.expectEqual(resident + 1, pool.runs.load(.monotonic));
    try f.expectRows(ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM]);
}

test "ngram oversized bf16: warming stops at the residency cap" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    warm_override = true;
    defer warm_override = null;
    f.table.startWarm();
    try testing.expect(f.table.warm_thread == null);
    try testing.expectEqual(@as(u64, 0), f.table.warm_bytes.load(.acquire));

    test_ngram_cache_limit = f.bytes.len;
    f.table.startWarm();
    try testing.expect(f.table.warm_thread != null);
}

test "ngram table: the page cache it keeps is claimed until close, unless its residency cap declined it" {
    const before = page_cache_claim.load(.acquire);
    var f = try Bf16GatherFixture.init();
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    warm_override = false;
    defer warm_override = null;
    f.table.startWarm();
    try testing.expectEqual(before, page_cache_claim.load(.acquire));
    // Under the cap it is claimed with the warm off too: the gathers fault it in.
    test_ngram_cache_limit = f.bytes.len;
    f.table.startWarm();
    f.table.startWarm();
    try testing.expectEqual(before + f.bytes.len, page_cache_claim.load(.acquire));
    f.deinit();
    try testing.expectEqual(before, page_cache_claim.load(.acquire));
}

test "ngram oversized bf16: each unique row is read once and duplicates keep their positions" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(f32, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    const before = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(&ids, out, 0);
    try testing.expectEqual(before + Bf16GatherFixture.ROWS, pool.wide_preads.load(.monotonic));
    try f.expectRows(&ids, out);

    @memset(&ids, Bf16GatherFixture.ROWS - 1);
    const next = pool.wide_preads.load(.monotonic);
    try f.table.gatherChecked(ids[0..65], out[0 .. 65 * Bf16GatherFixture.DIM], 0);
    try testing.expectEqual(next + 1, pool.wide_preads.load(.monotonic));
    try f.expectRows(ids[0..65], out[0 .. 65 * Bf16GatherFixture.DIM]);

    const fd = f.table.fd;
    f.table.fd = -1;
    defer f.table.fd = fd;
    try f.table.gatherChecked(&ids, out, 0);
    try testing.expectEqual(next + 1, pool.wide_preads.load(.monotonic));
    try f.expectRows(&ids, out);
}

test "ngram raw bf16 gather needs only row references as workspace" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    const pool = f.table.pool orelse return error.TestExpectedPool;
    var ids: [4099]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i * 53) % Bf16GatherFixture.ROWS);
    const out = try testing.allocator.alloc(u16, ids.len * Bf16GatherFixture.DIM);
    defer testing.allocator.free(out);
    var workspace: [ids.len * 16]u8 align(8) = undefined;
    var allocator = std.heap.FixedBufferAllocator.init(&workspace);
    for (0..2) |_| {
        const before = pool.runs.load(.monotonic);
        f.table.gatherBf16Checked(allocator.allocator(), &ids, out, 0) catch |err| {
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
    try f.table.gatherBf16Checked(no_workspace.allocator(), ids[0..16], out[0 .. 16 * Bf16GatherFixture.DIM], 0);
    try testing.expectEqual(before + 1, pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), pool.failed.load(.acquire));
    for (ids[0..16], 0..) |r, i| for (0..Bf16GatherFixture.DIM) |c| {
        const at = Bf16GatherFixture.DATA + (@as(usize, @intCast(r)) * Bf16GatherFixture.DIM + c) * 2;
        try testing.expectEqual(std.mem.readInt(u16, f.bytes[at..][0..2], .little), out[i * Bf16GatherFixture.DIM + c]);
    };
    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    const serial = pool.runs.load(.monotonic);
    try f.table.gatherBf16Checked(no_workspace.allocator(), &ids, out, 0);
    try testing.expectEqual(serial, pool.runs.load(.monotonic));
    for (ids, 0..) |r, i| for (0..Bf16GatherFixture.DIM) |c| {
        const at = Bf16GatherFixture.DATA + (@as(usize, @intCast(r)) * Bf16GatherFixture.DIM + c) * 2;
        try testing.expectEqual(std.mem.readInt(u16, f.bytes[at..][0..2], .little), out[i * Bf16GatherFixture.DIM + c]);
    };
    ple_prefill_prefetch_override = true;
    const floats = try testing.allocator.alloc(f32, out.len);
    defer testing.allocator.free(floats);
    try f.table.gatherChecked(&ids, floats, 0);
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
    const aligned = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), buf.len);
    defer std.heap.page_allocator.free(aligned);
    @memcpy(aligned, &buf);
    const t = try NgramTable.parse(aligned, aligned[8..520], 520);
    try testing.expectEqual(@as(u32, 32), t.dim);
    var out: [32]f32 = undefined;
    t.row(0, &out);
    try testing.expectEqual(@as(f32, 1.0), out[0]);
    try testing.expectEqual(@as(f32, 0.5 * 7 + 1.0), out[7]);
    try testing.expectEqual(@as(f32, 0.5 * 15 + 1.0), out[31]);
    t.row(1, &out);
    try testing.expectEqual(@as(f32, 5.0), out[13]);
}

test "ngram table row dequant reads the dense mx.quantize packing at every width" {
    // mx.quantize packs element i at bit offset i*bits of the little-endian
    // u32 stream (wcols = dim*bits/32); at 3/5/6 bits elements straddle words.
    // dim 32, one group, q[i] = i % 4, scale 1, bias 0 ⇒ out[i] == i % 4.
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
        const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
        defer std.heap.page_allocator.free(buf);
        @memset(buf, ' ');
        std.mem.writeInt(u64, buf[0..8], 256, .little);
        @memcpy(buf[8 .. 8 + header.len], header);
        const data = buf[264..];
        for (0..wcols) |w| std.mem.writeInt(u32, data[w * 4 ..][0..4], packed_words[w], .little);
        std.mem.writeInt(u16, data[wcols * 4 ..][0..2], 0x3F80, .little);
        std.mem.writeInt(u16, data[wcols * 4 + 2 ..][0..2], 0, .little);
        const t = try NgramTable.parse(buf, buf[8..264], 264);
        var out: [32]f32 = undefined;
        t.row(0, &out);
        for (out, 0..) |v, k| try testing.expectEqual(@as(f32, @floatFromInt(k % 4)), v);
    }
}

/// Module-owned state for one loaded qwen4_exp model: the n-gram hash and
/// the mmapped table. Non-null on `Trunk.arch_state.qwen4.model` ⇒ the arch is served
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

test "ngram prefill prefetch is KV-GATED: a short prompt walks, a long one pools" {
    const min = PREFILL_PREFETCH_MIN_KV;
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 0, min, false, false, 0));
    for ([_]u64{ 4096, 8192, 16_384, 65_536, 131_072, 262_143 }) |kv| {
        try testing.expect(!plePrefillPrefetchWanted(.kv_gated, kv, min, false, false, 0));
    }
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, min, min, false, false, 0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 355_000, min, false, false, 0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 8192, 4096, false, false, 0));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 8192, 131_072, false, false, 0));
    try testing.expect(!plePrefillPrefetchWanted(.off, 1_000_000, min, false, false, 0));
    try testing.expect(plePrefillPrefetchWanted(.on, 0, min, false, false, 0));

    try testing.expectEqual(PrefillPrefetchMode.kv_gated, plePrefillPrefetchModeFromEnv(null));
    try testing.expectEqual(PrefillPrefetchMode.kv_gated, plePrefillPrefetchModeFromEnv(""));
    try testing.expectEqual(PrefillPrefetchMode.off, plePrefillPrefetchModeFromEnv("0"));
    try testing.expectEqual(PrefillPrefetchMode.on, plePrefillPrefetchModeFromEnv("1"));
}

test "ngram prefill prefetch pools at any kv when the calibration measured the pool faster" {
    const min = PREFILL_PREFETCH_MIN_KV;
    const slow_ssd = plePrefillPrefetchArm(9_000_000, 1_000_000);
    const fast_ssd = plePrefillPrefetchArm(1_000_000, 2_000_000);
    try testing.expect(slow_ssd and !fast_ssd);
    // Timing noise must not move the arm.
    try testing.expect(!plePrefillPrefetchArm(1_000_000, 1_000_000));
    try testing.expect(!plePrefillPrefetchArm(1_000_000, 900_000));
    // An unreadable measurement (no timer) never claims the pool.
    try testing.expect(!plePrefillPrefetchArm(0, 0));
    try testing.expect(!plePrefillPrefetchArm(1_000_000, 0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 4096, min, slow_ssd, false, 0));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 4096, min, fast_ssd, false, 0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, min, min, fast_ssd, false, 0));
    try testing.expect(!plePrefillPrefetchWanted(.off, 4096, min, slow_ssd, false, 0));
    try testing.expect(plePrefillPrefetchWanted(.on, 4096, min, fast_ssd, false, 0));
}

test "ngram prefill gather: 4096 rows through the pool equal the direct mmap read" {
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

    warm_override = false; // the warm thread would race the fd for no benefit
    defer warm_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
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

    // Below the kv gate: serial mmap walk, no pool round.
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    const before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, ref, 8192);
    try testing.expectEqual(before, pool.runs.load(.monotonic));
    try testing.expect(said(0, 1));
    try testing.expect(!said(0, 0));
    try testing.expect(!said(1, 1) and !said(1, 0));

    // Past the threshold the same gather rides the pool.
    try t.gatherChecked(ids, got, 131_072);
    try testing.expectEqual(before + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
    try testing.expect(said(1, 1));
    try testing.expect(!said(1, 0));

    try testing.expectEqualSlices(f32, ref, got);

    // A calibration that measured the pool faster rides it below the gate too.
    t.prefer_pool = true;
    const calibrated_before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, got, 8192);
    try testing.expectEqual(calibrated_before + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
    t.prefer_pool = false;

    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    const forced_off = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, got, 1_000_000);
    try testing.expectEqual(forced_off, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
    ple_prefill_prefetch_override = true;
    try t.gatherChecked(ids, got, 0);
    try testing.expectEqual(forced_off + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    // A wide-but-short gather (> MAX_ROWS, < PREFILL_SAY_MIN_ROWS) reports the warmup bucket.
    const warm = ids[0..128];
    const w_out = try testing.allocator.alloc(f32, warm.len * t.dim);
    defer testing.allocator.free(w_out);
    try t.gatherChecked(warm, w_out, 0); // forced on: the warmup forward runs at kv 0
    try testing.expect(said(1, 0));
    try testing.expectEqualSlices(f32, got[0 .. warm.len * t.dim], w_out);

    const serial_warm_before = said(0, 0);
    const dec = ids[0..16];
    const d_ref = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_ref);
    const d_got = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_got);
    ple_prefill_prefetch_override = false;
    const dec_before = pool.runs.load(.monotonic);
    try t.gatherChecked(dec, d_ref, 1_000_000);
    try testing.expectEqual(dec_before + 1, pool.runs.load(.monotonic)); // still pooled
    ple_prefill_prefetch_override = true;
    try t.gatherChecked(dec, d_got, 0);
    try testing.expectEqualSlices(f32, d_ref, d_got);
    try testing.expectEqual(serial_warm_before, said(0, 0));
    test_ngram_cache_limit = t.map.len - 1;
    defer test_ngram_cache_limit = null;
    try t.gatherChecked(ids, got, 0);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(got));
}

/// Waits for a warm `startWarm` began to read the whole table: its thread ends there, so this joins it, no poll.
fn joinWarm(t: *NgramTable) !void {
    const th = t.warm_thread orelse return error.WarmNeverStarted;
    th.join();
    t.warm_thread = null;
}

test "ngram prefill gather: a pool chosen on a cold table yields to the serial walk once the warm has read the table" {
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

    warm_override = true;
    defer warm_override = null;
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;
    const ids = try testing.allocator.alloc(i64, ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 37) % ROWS);
    const out = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(out);

    // The calibration read the table cold and chose the pool: below the kv gate the gather rides it.
    t.prefer_pool = true;
    const cold = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out, 8192);
    try testing.expectEqual(cold + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));

    t.startWarm();
    try joinWarm(&t);
    try testing.expect(t.warm_bytes.load(.acquire) >= t.map.len);
    const warm = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out, 8192);
    try testing.expectEqual(warm, pool.runs.load(.monotonic));
    // The kv gate still pools a long context.
    try t.gatherChecked(ids, out, 131_072);
    try testing.expectEqual(warm + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
}

/// Writes `data` with the page cache bypassed, so a fresh mapping of the file starts non-resident.
fn writeUncached(path: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

/// 4-bit, group 32, dim 256, 4096 rows: about forty pages, so residency has a resolution.
const ResidencyImage = struct {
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

test "ngram arm: the pool yields to the serial walk only for a warmed table the OS still holds" {
    // Not warmed: the measured arm stands, whatever the residency reads.
    try testing.expect(poolPreferred(true, false, 1.0));
    try testing.expect(!poolPreferred(false, false, 0.0));
    // Warmed and resident: serial, whichever way the calibration went.
    try testing.expect(!poolPreferred(true, true, 1.0));
    try testing.expect(!poolPreferred(true, true, RESIDENT_MIN));
    // Warmed but evicted again: the pool, even when the calibration read it warm at boot.
    try testing.expect(poolPreferred(true, true, 0.4));
    try testing.expect(poolPreferred(false, true, 0.0));
    try testing.expect(poolPreferred(true, true, RESIDENT_MIN - 0.01));
    // The mode and the kv gate keep their meaning.
    const min = PREFILL_PREFETCH_MIN_KV;
    try testing.expect(!plePrefillPrefetchWanted(.off, 4096, min, true, true, 0.0));
    try testing.expect(plePrefillPrefetchWanted(.on, 4096, min, false, true, 1.0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, min, min, false, true, 1.0));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 4096, min, false, true, 0.2));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 4096, min, true, true, 1.0));
}

test "ngram residency sampler: a file written around the page cache reads empty, read back it reads full" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try writeUncached(path, buf);

    warm_override = false;
    defer warm_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const ids = try testing.allocator.alloc(i64, ResidencyImage.ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ResidencyImage.ROWS);

    try testing.expect(t.residentFraction(ids) < 0.1);
    try testing.expectEqual(@as(f32, 0), t.residentFraction(ids[0..0]));
    var scratch: [64 * 1024]u8 = undefined;
    var off: usize = 0;
    while (off < t.map.len) {
        const n = std.c.pread(t.fd, &scratch, scratch.len, @intCast(off));
        if (n <= 0) break;
        off += @intCast(n);
    }
    try testing.expectEqual(@as(f32, 1), t.residentFraction(ids));
    try testing.expect(!pageResident(t.map, t.map.len + 1));
}

test "ngram prefill gather: a warmed table the OS evicted again keeps the pool, a resident one walks serially" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try writeUncached(path, buf);

    warm_override = false;
    defer warm_override = null;
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;
    const ids = try testing.allocator.alloc(i64, ResidencyImage.ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ResidencyImage.ROWS);
    const ref = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(ref);
    const got = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(got);

    // The calibration chose the pool on the cold table and the warm has since read every byte.
    t.prefer_pool = true;
    t.warm_bytes.store(t.map.len, .release);
    const batches = ids.len / PrefetchPool.MAX_ROWS;
    const evicted = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, got, 8192);
    try testing.expectEqual(evicted + batches, pool.runs.load(.monotonic));

    // Reading the file back (what the warm does) makes it resident: the serial walk takes over.
    var scratch: [64 * 1024]u8 = undefined;
    var off: usize = 0;
    while (off < t.map.len) {
        const n = std.c.pread(t.fd, &scratch, scratch.len, @intCast(off));
        if (n <= 0) break;
        off += @intCast(n);
    }
    const resident = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, ref, 8192);
    try testing.expectEqual(resident, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
}

test "ngram prefill gather: a table past the residency cap never samples residency and keeps the pool" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });

    warm_override = false;
    defer warm_override = null;
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;
    test_ngram_cache_limit = t.map.len - 1;
    defer test_ngram_cache_limit = null;
    const ids = try testing.allocator.alloc(i64, ResidencyImage.ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ResidencyImage.ROWS);
    const out = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(out);

    // Every page is in the cache and a warm is claimed done, yet a table this box cannot hold pools.
    var scratch: [64 * 1024]u8 = undefined;
    var off: usize = 0;
    while (off < t.map.len) {
        const n = std.c.pread(t.fd, &scratch, scratch.len, @intCast(off));
        if (n <= 0) break;
        off += @intCast(n);
    }
    t.warm_bytes.store(t.map.len, .release);
    try testing.expectEqual(@as(?f32, null), t.wideArm(ids, 8192, true).resident);
    const before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out, 8192);
    try testing.expectEqual(before + ids.len / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
}

test "ngram table: a bf16 .bin gathers rows from the mmap and through the pool" {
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

    warm_override = false;
    defer warm_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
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
    try t.gatherChecked(ids, got, 0);
    try testing.expectEqualSlices(f32, want, got);

    const pool = t.pool orelse return error.SkipZigTest;
    ple_prefill_prefetch_override = true;
    const before = pool.runs.load(.monotonic);
    @memset(got, 0);
    try t.gatherChecked(ids, got, 1_000_000);
    try testing.expectEqual(before + ROWS / PrefetchPool.MAX_ROWS, pool.runs.load(.monotonic));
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
    try t.expectEqual(@as(u32, 16), table.bits);
    try t.expect(table.pool != null);
    const runs_before = table.pool.?.runs.load(.monotonic);
    var out: [4]f32 = undefined;
    try table.gatherChecked(&.{ 1, 2 }, &out, 0);
    try t.expectEqual(runs_before + 1, table.pool.?.runs.load(.monotonic));
    try t.expectEqualSlices(f32, &.{ 3.0, 4.0, 5.0, 6.0 }, &out);
    // Direct zero-copy BF16 word gather (narrow and wide > MAX_ROWS) plus background warm.
    var out_bf16: [4]u16 = undefined;
    try table.gatherBf16Checked(t.allocator, &.{ 1, 2 }, &out_bf16, 0);
    try t.expectEqualSlices(u16, &.{ 0x4040, 0x4080, 0x40a0, 0x40c0 }, &out_bf16);
    var wide_ids: [80]i64 = undefined;
    for (&wide_ids, 0..) |*id, i| id.* = @intCast(i % 4);
    var wide_bf16: [80 * 2]u16 = undefined;
    try table.gatherBf16Checked(t.allocator, &wide_ids, &wide_bf16, 0);
    for (0..80) |i| {
        const r = i % 4;
        try t.expectEqual(values[r * 2], wide_bf16[i * 2]);
        try t.expectEqual(values[r * 2 + 1], wide_bf16[i * 2 + 1]);
    }
    warm_override = true;
    defer warm_override = null;
    table.startWarm();
    if (table.warm_thread) |th| {
        th.join();
        table.warm_thread = null;
    }
    try t.expectEqual(@as(u64, 16), table.warm_bytes.load(.acquire));
    table.pool.?.destroy();
    table.pool = null;
    _ = std.c.close(table.bf16.?.files[0].fd);
    table.bf16.?.files[0].fd = -1;
    try t.expectError(error.NgramReadFailed, table.gatherChecked(&.{0}, out[0..2], 0));
    try t.expectError(error.NgramReadFailed, table.gatherBf16Checked(t.allocator, &.{0}, out_bf16[0..2], 0));
}

test "ngram table warm: touches the whole file in the background; close() joins mid-warm" {
    // The 4-bit fixture from the nibble-layout test, written to a real file
    // so open()'s kept fd serves the warm preads.
    var buf: [8 + 512 + 2 * 16 + 2 * 2 + 2 * 2]u8 = undefined;
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[32,36]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[36,40]}}";
    var hdr: [512]u8 = @splat(' ');
    @memcpy(hdr[0..header.len], header);
    std.mem.writeInt(u64, buf[0..8], 512, .little);
    @memcpy(buf[8..520], &hdr);
    @memset(buf[520..], 0x33);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = &buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    warm_override = true;
    defer warm_override = null;
    var t = try NgramTable.open(path);
    t.startWarm();
    try testing.expect(t.warm_thread != null);
    try joinWarm(&t);
    try testing.expectEqual(@as(u64, buf.len), t.warm_bytes.load(.acquire));
    t.close();

    // close() during the warm joins instead of racing the fd/munmap.
    var t2 = try NgramTable.open(path);
    t2.startWarm();
    t2.close();

    // Kill switch: no thread.
    warm_override = false;
    var t3 = try NgramTable.open(path);
    t3.startWarm();
    try testing.expect(t3.warm_thread == null);
    t3.close();

    test_ngram_cache_limit = buf.len - 1;
    defer test_ngram_cache_limit = null;
    warm_override = true;
    var t4 = try NgramTable.open(path);
    defer t4.close();
    try testing.expectEqual(@as(u32, 4), t4.bits);
    t4.startWarm();
    try testing.expect(t4.warm_thread == null);
}

test "ngram narrow decode/verify gather: resident warmed table skips pool bit-identically and falls back when evicted or past kv gate" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try writeUncached(path, buf);

    warm_override = false;
    defer warm_override = null;
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;

    // 4-row narrow batch (12 regions < PrefetchPool.N = 48): exercises capped pool dispatch too.
    const small_ids = [_]i64{ 0, 17, 1024, 4095 };
    var ids: [64]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i *% 61 +% 3) % ResidencyImage.ROWS);
    const ref_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(ref_f32);
    const got_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
    defer testing.allocator.free(got_f32);
    const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(ref_bf16);
    const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(got_bf16);

    // 1. Warmed flag set, but pages are NOT resident yet (file written with F_NOCACHE):
    //    must still use the pool (using disjoint `evict_ids` that haven't been pread yet).
    var evict_ids: [64]i64 = undefined;
    for (&evict_ids, 0..) |*r, i| r.* = @intCast((i *% 61 +% 11) % ResidencyImage.ROWS);
    t.warm_bytes.store(t.map.len, .release);
    const r_evicted = pool.runs.load(.monotonic);
    try t.gatherQuantToBf16Checked(&evict_ids, got_bf16, 4096);
    try testing.expectEqual(r_evicted + 1, pool.runs.load(.monotonic));
    // Verify the evicted-path gather output matches serial f32->bf16 bit-for-bit.
    t.warm_bytes.store(0, .release);
    try t.gatherChecked(&evict_ids, ref_f32, 0);
    for (ref_f32, ref_bf16) |v, *b| b.* = NgramTable.f32ToBf16(v);
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

    // 1b. Page-straddling residency check: fault page 0 of a fresh uncached mapping while leaving
    //     page 1 evicted; a slice straddling the 16 KiB boundary must report non-resident until
    //     page 1 is also resident.
    {
        const ps = std.heap.page_size_min;
        var td2 = std.testing.tmpDir(.{});
        defer td2.cleanup();
        var pbuf2: [std.fs.max_path_bytes]u8 = undefined;
        const rlen2 = try td2.dir.realPath(io, &pbuf2);
        var full2: [std.fs.max_path_bytes]u8 = undefined;
        const path2 = try std.fmt.bufPrintSentinel(&full2, "{s}/straddle.bin", .{pbuf2[0..rlen2]}, 0);
        const raw2 = try testing.allocator.alloc(u8, 3 * ps);
        defer testing.allocator.free(raw2);
        @memset(raw2, 0x5A);
        try writeUncached(path2, raw2);
        const fd2 = std.c.open(path2, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        try testing.expect(fd2 >= 0);
        defer _ = std.c.close(fd2);
        const mapped2 = try std.posix.mmap(null, raw2.len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd2, 0);
        defer std.posix.munmap(mapped2);
        // Fault only page 0 via volatile read (avoid kernel read-ahead past page 0 with MADV_RANDOM).
        _ = std.c.madvise(mapped2.ptr, mapped2.len, std.c.MADV.RANDOM);
        const touch0: *const volatile u8 = &mapped2[0];
        _ = touch0.*;
        try testing.expect(NgramTable.regionResident(mapped2, 0, 64));
        if (!pageResident(mapped2, ps)) {
            // Page 0 resident, page 1 evicted -> straddling [ps - 16, ps + 16) MUST be false.
            try testing.expect(!NgramTable.regionResident(mapped2, ps - 16, 32));
            // 3-page span [0, 2*ps + 16) with middle page evicted MUST also be false.
            const touch2: *const volatile u8 = &mapped2[2 * ps];
            _ = touch2.*;
            try testing.expect(!NgramTable.regionResident(mapped2, 0, 2 * ps + 16));
        }
        // Fault page 1 -> now straddling region is resident.
        const touch1: *const volatile u8 = &mapped2[ps];
        _ = touch1.*;
        try testing.expect(NgramTable.regionResident(mapped2, ps - 16, 32));
        // Out-of-bounds and zero-length regions must return false without overflow.
        try testing.expect(!NgramTable.regionResident(mapped2, 0, 0));
        try testing.expect(!NgramTable.regionResident(mapped2, mapped2.len, 16));
        try testing.expect(!NgramTable.regionResident(mapped2, std.math.maxInt(usize) - 8, 16));
    }

    // 2. Unwarmed/cold: must use the pool (even for 4 rows = 12 regions < N=48 workers).
    t.warm_bytes.store(0, .release);
    const r0 = pool.runs.load(.monotonic);
    try t.gatherChecked(&small_ids, ref_f32[0 .. small_ids.len * t.dim], 0);
    try testing.expectEqual(r0 + 1, pool.runs.load(.monotonic));
    try t.gatherChecked(&ids, ref_f32, 0);
    try testing.expectEqual(r0 + 2, pool.runs.load(.monotonic));
    for (ref_f32, ref_bf16) |v, *b| b.* = NgramTable.f32ToBf16(v);

    // 2b. Stress test capped PrefetchPool.dispatch back-to-back with varying active counts
    //     (rows=1->3, 2->6, 4->12, 16->48 workers, plus empty 0-work early return) to ensure
    //     the uniform work-claiming condition never deadlocks or loses wakeups.
    {
        const runs_before_zero = pool.runs.load(.monotonic);
        try testing.expect(pool.run(&t, &.{}));
        try testing.expectEqual(runs_before_zero, pool.runs.load(.monotonic));
        const counts = [_]usize{ 1, 2, 4, 16, 1, 4, 16, 1 };
        for (0..25) |_| {
            for (counts) |cnt| {
                try t.gatherQuantToBf16Checked(ids[0..cnt], got_bf16[0 .. cnt * t.dim], 0);
                try testing.expectEqualSlices(u16, ref_bf16[0 .. cnt * t.dim], got_bf16[0 .. cnt * t.dim]);
            }
        }
        // Also exercise exact active counts {1, 4, 12, 48} (1 region/row via bits=16 view).
        var t16 = t;
        t16.bits = 16;
        var small_r: [48]i64 = undefined;
        for (&small_r, 0..) |*r, i| r.* = @intCast(i);
        const actives = [_]usize{ 1, 4, 12, 48, 1, 12, 4, 48 };
        for (0..25) |_| {
            for (actives) |act| try testing.expect(pool.run(&t16, small_r[0..act]));
        }
    }

    // 3. Read every byte into OS page cache and mark warm done: resident narrow gather skips pool bit-identically.
    t.warm_bytes.store(t.map.len, .release);
    var scratch: [64 * 1024]u8 = undefined;
    var off: usize = 0;
    while (off < t.map.len) {
        const n = std.c.pread(t.fd, &scratch, scratch.len, @intCast(off));
        if (n <= 0) break;
        off += @intCast(n);
    }
    const r_res = pool.runs.load(.monotonic);
    @memset(got_f32, 0);
    @memset(got_bf16, 0);
    try t.gatherChecked(&ids, got_f32, 4096);
    try t.gatherQuantToBf16Checked(&ids, got_bf16, 4096);
    try testing.expectEqual(r_res, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref_f32, got_f32);
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

    // 4. Past the kv gate: falls back to the pool.
    try t.gatherQuantToBf16Checked(&ids, got_bf16, 131_072);
    try testing.expectEqual(r_res + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
}

/// A whole `ngram_table.bin` image in one page-aligned buffer. Caller frees with the page allocator.
fn ngramTestImage(header: []const u8, data_bytes: usize) ![]align(std.heap.page_size_min) u8 {
    const hlen: usize = 512;
    std.debug.assert(header.len <= hlen);
    const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + hlen + data_bytes);
    @memset(buf, ' ');
    std.mem.writeInt(u64, buf[0..8], hlen, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    @memset(buf[8 + hlen ..], 0);
    return buf;
}

fn ngramTestParse(header: []const u8, data_bytes: usize) !NgramTable {
    const buf = try ngramTestImage(header, data_bytes);
    return NgramTable.parse(buf, buf[8..520], 520);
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
    std.heap.page_allocator.free(@constCast(t.map));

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
    try testing.expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 9, 8, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 1, 8, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 5, 16, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 3, 0, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramVocab, NgramHash.init(248320, 3, 8, 20_000_000, 0, 1234, 0, 248044));
    const wide = try NgramHash.init(248320, 5, 8, 20_000_000, 128, 1234, 0, 248044);
    try testing.expectEqual(@as(u32, 32), wide.n_heads);
}

test "n-gram head count overflow is refused by the hash" {
    try testing.expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 3, 2147483656, 20_000_000, 128, 1234, 0, 248044));
}

test "WarmProgress emits on the byte step, on the silence timeout, and never twice for one step" {
    const GB: u64 = 1 << 30;
    const S: u64 = 1_000_000_000;
    var p: WarmProgress = .{};
    // Nothing before the first step, however long it takes... except that a
    // long silence is itself worth a line.
    try testing.expect(!p.should(1 * GB, 1 * S));
    try testing.expect(!p.should(2 * GB, 9 * S));
    try testing.expect(p.should(3 * GB, 10 * S)); // silence timeout
    try testing.expect(!p.should(4 * GB, 11 * S)); // clock restarted by that line
    // Crossing the byte step emits once, and the step advances past it.
    try testing.expect(p.should(WARM_LOG_BYTES, 12 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES, 13 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES + 1, 13 * S));
    // A jump of several steps still emits exactly once and does not backlog.
    try testing.expect(p.should(WARM_LOG_BYTES * 4, 14 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES * 4 + 1, 15 * S));
    try testing.expect(p.should(WARM_LOG_BYTES * 5, 16 * S));
}

test "EXL3 streaming CPU oversized quantized PLE is not warmed or claimed" {
    var f = try Bf16GatherFixture.init();
    defer f.deinit();
    f.table.bits = 4;
    test_ngram_cache_limit = f.bytes.len - 1;
    defer test_ngram_cache_limit = null;
    warm_override = false;
    defer warm_override = null;
    const before = page_cache_claim.load(.acquire);
    f.table.startWarm();
    try testing.expectEqual(before, page_cache_claim.load(.acquire));
    try testing.expect(f.table.warm_thread == null);
}

test "ngram gatherChecked handles bf16 safetensors shard with dim > 256 without ROW_BUF overflow" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Valid BF16 safetensors n-gram shard with dim = 320 (row_bytes = 640 > PrefetchPool.ROW_BUF = 512).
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

    const out_u16 = try a.alloc(u16, 2 * dim);
    defer a.free(out_u16);
    try table.gatherBf16Checked(a, &.{ 0, 2 }, out_u16, 0);
    try testing.expectEqual(@as(u16, 0x3f80), out_u16[dim + 319]);

    const out_f32 = try a.alloc(f32, 2 * dim);
    defer a.free(out_f32);
    try table.gatherChecked(&.{ 0, 2 }, out_f32, 0);
    try testing.expectEqual(@as(f32, 1.0), out_f32[dim + 319]);
}

test "ngram PrefetchPool: condvar completion handles 1..48 concurrent workers with spin_limit=0 without lost wakeup or deadlock" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    warm_override = false;
    defer warm_override = null;
    ple_prefill_prefetch_override = true;
    defer ple_prefill_prefetch_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.TestExpectedPool;
    // Force immediate condvar sleep on every round to stress lost-wakeup races across varying active counts.
    pool.spin_limit = 0;

    var ids: [64]i64 = undefined;
    for (&ids, 0..) |*r, i| r.* = @intCast((i *% 79 +% 5) % ResidencyImage.ROWS);
    const ref_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(ref_bf16);
    const got_bf16 = try testing.allocator.alloc(u16, ids.len * t.dim);
    defer testing.allocator.free(got_bf16);
    for (ids, 0..) |r, i| t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);

    const counts = [_]usize{ 1, 2, 3, 4, 8, 16, 32, 64 };
    for (0..30) |_| {
        for (counts) |cnt| {
            try t.gatherQuantToBf16Checked(ids[0..cnt], got_bf16[0 .. cnt * t.dim], 0);
            try testing.expectEqualSlices(u16, ref_bf16[0 .. cnt * t.dim], got_bf16[0 .. cnt * t.dim]);
        }
    }
    try testing.expect(pool.condvar_waits.load(.monotonic) > 0);
}

test "ngram PrefetchPool: narrow pooled batch sorts and dedups row IDs ascending and scatters bit-identically" {
    // 1. Direct planSortedUnique verification on unsorted duplicate inputs.
    const raw_ids = [_]i64{ 42, 7, 42, 100, 7, 1, 100, 7 };
    var unique: [PrefetchPool.MAX_ROWS]i64 = undefined;
    var slots: [PrefetchPool.MAX_ROWS]u8 = undefined;
    const n_unique = PrefetchPool.planSortedUnique(&raw_ids, &unique, &slots);
    try testing.expectEqual(@as(usize, 4), n_unique);
    try testing.expectEqualSlices(i64, &.{ 1, 7, 42, 100 }, unique[0..n_unique]);
    for (raw_ids, 0..) |r, i| try testing.expectEqual(r, unique[slots[i]]);

    // 2. End-to-end quantized gather with heavy duplicates in reverse/scrambled order:
    //    only unique_rows * 3 preads are issued, and both f32 and bf16 outputs match serial bit-for-bit.
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    warm_override = false;
    defer warm_override = null;
    ple_prefill_prefetch_override = true;
    defer ple_prefill_prefetch_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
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
        t.row(@intCast(r), ref_f32[i * t.dim ..][0..t.dim]);
        t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);
    }

    const preads0 = pool.narrow_preads.load(.monotonic);
    try t.gatherChecked(&ids, got_f32, 0);
    try testing.expectEqual(preads0 + palette.len * 3, pool.narrow_preads.load(.monotonic));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_f32), std.mem.sliceAsBytes(got_f32));

    const preads1 = pool.narrow_preads.load(.monotonic);
    try t.gatherQuantToBf16Checked(&ids, got_bf16, 0);
    try testing.expectEqual(preads1 + palette.len * 3, pool.narrow_preads.load(.monotonic));
    try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

    // 3. Negative and out-of-range row IDs fail cleanly without panicking or reading past the region.
    var raw_buf: [PrefetchPool.ROW_BUF]u8 = undefined;
    try testing.expect(!t.preadSite(-1, 0, &raw_buf));
    try testing.expect(!t.preadSite(@intCast(t.rows), 0, &raw_buf));
    try testing.expect(!pool.run(&t, &.{ -1, 0 }));
    try testing.expect(!pool.run(&t, &.{ @intCast(t.rows), 0 }));
}

test "ngram row cache: headroom gating and oversized quantized and bf16 caches eliminate repeat SSD preads" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRows(0));
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRows(16 * gib));
    try testing.expectEqual(@as(u64, 256 << 10), ngramRowCacheCapRows(32 * gib));
    try testing.expectEqual(@as(u64, 512 << 10), ngramRowCacheCapRows(64 * gib));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRows(128 * gib));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRows(512 * gib));

    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;
    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;

    // 1. Oversized quantized table: auto-enables RowCache on >= 32 GiB, stays null on < 32 GiB;
    //    repeat gathers hit RAM with 0 narrow_preads and 0 pool wakeups.
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    test_ngram_cache_limit = buf.len - 1;
    status_mod.total_mem_override = 16 * gib;
    {
        var tight = try NgramTable.open(path);
        defer tight.close();
        try testing.expect(tight.row_cache == null);
    }

    status_mod.total_mem_override = 64 * gib;
    {
        var t = try NgramTable.open(path);
        defer t.close();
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
        for (ids, 0..) |r, i| t.rowQuantBf16(@intCast(r), ref_bf16[i * t.dim ..][0..t.dim]);

        const runs0 = pool.runs.load(.monotonic);
        const preads0 = pool.narrow_preads.load(.monotonic);
        try t.gatherQuantToBf16Checked(&ids, got_bf16, 0);
        try testing.expectEqual(runs0 + 1, pool.runs.load(.monotonic));
        try testing.expect(pool.narrow_preads.load(.monotonic) > preads0);
        try testing.expectEqualSlices(u16, ref_bf16, got_bf16);

        // Second identical gather: 100% cache hit -> 0 new runs, 0 new preads!
        const runs1 = pool.runs.load(.monotonic);
        const preads1 = pool.narrow_preads.load(.monotonic);
        @memset(got_bf16, 0);
        try t.gatherQuantToBf16Checked(&ids, got_bf16, 0);
        try testing.expectEqual(runs1, pool.runs.load(.monotonic));
        try testing.expectEqual(preads1, pool.narrow_preads.load(.monotonic));
        try testing.expectEqualSlices(u16, ref_bf16, got_bf16);
    }

    // 2. Oversized sharded BF16 store (`F_NOCACHE`): auto-enables RowCache; wide gather hits 100% on repeat.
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

        test_ngram_cache_limit = 1;
        status_mod.total_mem_override = 64 * gib;
        var tbl = try NgramTable.openBf16(a, root2[0..len2]);
        defer tbl.close();
        try testing.expect(tbl.bf16.?.nocache);
        try testing.expect(tbl.row_cache != null);
        const pool = tbl.pool orelse return error.TestExpectedPool;

        var wide_ids: [80]i64 = undefined;
        for (&wide_ids, 0..) |*r, i| r.* = @intCast((i * 7 + 5) % n_rows);
        var out_w1: [80 * dim]u16 = undefined;
        var out_w2: [80 * dim]u16 = undefined;
        var out_f: [80 * dim]f32 = undefined;

        const wp0 = pool.wide_preads.load(.monotonic);
        try tbl.gatherBf16Checked(a, &wide_ids, &out_w1, 0);
        try testing.expectEqual(wp0 + n_rows, pool.wide_preads.load(.monotonic));

        // Repeat wide gather (both words and floats): 100% RowCache hit, 0 SSD preads, 0 pool wakeups!
        const runs_after = pool.runs.load(.monotonic);
        const wp1 = pool.wide_preads.load(.monotonic);
        try tbl.gatherBf16Checked(a, &wide_ids, &out_w2, 0);
        try tbl.gatherChecked(&wide_ids, &out_f, 0);
        try testing.expectEqual(runs_after, pool.runs.load(.monotonic));
        try testing.expectEqual(wp1, pool.wide_preads.load(.monotonic));
        try testing.expectEqualSlices(u16, &out_w1, &out_w2);
        for (out_w1, out_f) |w, f| try testing.expectEqual(bf16ToF32(w), f);
    }
}

test "ngram EngramStore integration: scan-resistant RowCache, SUSHI_ENGRAM_THREADS cap, and 0-thread resident fast path" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;
    const saved_threads = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_threads;
    const saved_warm = warm_override;
    defer warm_override = saved_warm;
    const saved_pf = ple_prefill_prefetch_override;
    defer ple_prefill_prefetch_override = saved_pf;

    warm_override = false;

    // 1. Resident table (under cache limit): zero RowCache allocation and zero spawned worker threads on open!
    test_ngram_cache_limit = buf.len;
    {
        var resident = try NgramTable.open(path);
        defer resident.close();
        try testing.expect(resident.row_cache == null);
        const core = resident.pool.?.read_pool.core.?;
        try testing.expectEqual(@as(usize, 0), core.n_workers);
        try testing.expect(core.pf_thread == null);
    }

    // 2. Oversized table with 8-row (1-set) scan-resistant RowCache + SUSHI_ENGRAM_THREADS=16 cap.
    test_ngram_cache_limit = buf.len - 1;
    ple_prefill_prefetch_override = true;
    engram_store.par_threads_override = 16;
    {
        var t = try NgramTable.open(path);
        defer t.close();
        try testing.expect(t.enableRowCache(testing.allocator, NgramRowCache.WAYS));
        const cache = t.row_cache.?;
        const pool = t.pool.?;
        const core = pool.read_pool.core.?;

        // Fill all 8 cold EMPTY slots immediately on 1st sighting.
        const hot = [_]i64{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const out8 = try testing.allocator.alloc(u16, hot.len * t.dim);
        defer testing.allocator.free(out8);
        try t.gatherQuantToBf16Checked(&hot, out8, 0);
        try testing.expect(cache.hasAll(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }));
        // ReadPool obeyed SUSHI_ENGRAM_THREADS=16 (at most 15 helper workers spawned).
        try testing.expect(core.n_workers <= 15);

        // 1-hit scan burst of 32 cold rows must be blocked by the 2-hit doorkeeper, preserving hot rows!
        var cold: [32]i64 = undefined;
        for (&cold, 0..) |*r, i| r.* = @intCast(100 + i);
        const out32 = try testing.allocator.alloc(u16, cold.len * t.dim);
        defer testing.allocator.free(out32);
        try t.gatherQuantToBf16Checked(&cold, out32, 0);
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
    const saved_warm = warm_override;
    defer warm_override = saved_warm;
    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;

    warm_override = false;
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
    //    must return `error.NgramReadFailed` on pooled pread failure rather than falling back to `self.map`.
    {
        const buf = try ResidencyImage.build();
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
        try testing.expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&ids, out_bf16, 0));

        const out_f32 = try testing.allocator.alloc(f32, ids.len * t.dim);
        defer testing.allocator.free(out_f32);
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&ids, out_f32, 0));
    }

    // 2. Merged BF16 `ngram_table.bin` (`bf16 == null, bits == 16`): both `whole_chunk` and batched
    //    pooled paths in `gatherChecked` and `gatherBf16Checked` must return `error.NgramReadFailed`.
    {
        const rows: usize = 80; // > PrefetchPool.MAX_ROWS (64)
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

        test_ngram_cache_limit = 1; // forces `oversized=true` -> `whole_chunk=true` when wide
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

        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&wide_ids, out_wf32, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(wide_ids[0..4], out_wf32[0 .. 4 * dim], 0));
        try testing.expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &wide_ids, out_wu16, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, wide_ids[0..4], out_wu16[0 .. 4 * dim], 0));
    }

    // 3. Serial/mmap paths and `residentFraction` reject or safely skip negative / >= self.rows IDs.
    ple_prefill_prefetch_override = false;
    {
        const buf = try ResidencyImage.build();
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
        try testing.expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&neg, out_bf16, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherQuantToBf16Checked(&oob, out_bf16, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&neg, out_f32, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&oob, out_f32, 0));
        const frac_mixed = t.residentFraction(&.{ -1, 0, @intCast(t.rows) });
        try testing.expect(std.math.isFinite(frac_mixed) and frac_mixed >= 0.0 and frac_mixed <= 1.0);
        try testing.expectEqual(@as(f32, 0), t.residentFraction(&.{ -1, @intCast(t.rows) }));
    }
    {
        var bfull: [std.fs.max_path_bytes]u8 = undefined;
        const bpath = try std.fmt.bufPrint(&bfull, "{s}/ngram_bf16.bin", .{ebuf[0..elen]});
        test_ngram_cache_limit = null;
        var t = try NgramTable.open(bpath);
        defer t.close();

        const out_u16 = try testing.allocator.alloc(u16, 2 * t.dim);
        defer testing.allocator.free(out_u16);
        const out_f32 = try testing.allocator.alloc(f32, 2 * t.dim);
        defer testing.allocator.free(out_f32);
        const neg = [_]i64{ 0, -1 };
        const oob = [_]i64{ 0, @intCast(t.rows) };
        try testing.expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &neg, out_u16, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherBf16Checked(testing.allocator, &oob, out_u16, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&neg, out_f32, 0));
        try testing.expectError(error.NgramReadFailed, t.gatherChecked(&oob, out_f32, 0));
        const frac_mixed = t.residentFraction(&.{ -1, 0, @intCast(t.rows) });
        try testing.expect(std.math.isFinite(frac_mixed) and frac_mixed >= 0.0 and frac_mixed <= 1.0);
        try testing.expectEqual(@as(f32, 0), t.residentFraction(&.{ -1, @intCast(t.rows) }));
    }
}

test "qwen4 quantized NgramTable.open honors SUSHI_ENGRAM_NOCACHE with F_NOCACHE and RowCache" {
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..len]});

    const saved_nc = engram_store.nocache_override;
    defer engram_store.nocache_override = saved_nc;
    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;
    const saved_hook = engram_store.test_hooks.on_fcntl_nocache;
    defer engram_store.test_hooks.on_fcntl_nocache = saved_hook;
    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;

    const Hook = struct {
        var called: bool = false;
        fn on(_: c_int, enable: bool) void {
            if (enable) called = true;
        }
    };
    engram_store.test_hooks.on_fcntl_nocache = Hook.on;
    status_mod.total_mem_override = 128 * (@as(u64, 1) << 30);
    test_ngram_cache_limit = buf.len;

    // 1. Default (SUSHI_ENGRAM_NOCACHE=0) on a resident-sized table: no F_NOCACHE, no RowCache.
    Hook.called = false;
    engram_store.nocache_override = false;
    {
        var t_res = try NgramTable.open(path);
        defer t_res.close();
        try testing.expect(!Hook.called);
        try testing.expect(t_res.row_cache == null);
    }

    // 2. SUSHI_ENGRAM_NOCACHE=1 on the same resident-sized table: sets F_NOCACHE=1 and allocates RowCache.
    Hook.called = false;
    engram_store.nocache_override = true;
    var t = try NgramTable.open(path);
    defer t.close();
    try testing.expect(Hook.called);
    try testing.expect(t.row_cache != null);
}

test "qwen4 ngram RowCache bill vs runtime parity under --memory-budget-gb tiers and SUSHI_ENGRAM_CACHE_ROWS" {
    const gib: u64 = 1 << 30;
    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;
    const saved_nc = engram_store.nocache_override;
    defer engram_store.nocache_override = saved_nc;
    const saved_cr = engram_store.cache_rows_override;
    defer engram_store.cache_rows_override = saved_cr;
    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;

    status_mod.total_mem_override = 128 * gib;
    engram_store.nocache_override = false;
    engram_store.cache_rows_override = null;
    test_ngram_cache_limit = null;

    // Pure env helper parity: null falls back to RAM tiers; explicit cache_rows overrides every tier.
    try testing.expectEqual(@as(u64, 0), ngramRowCacheCapRowsWithEnv(24 * gib, .{}));
    try testing.expectEqual(@as(u64, 256 << 10), ngramRowCacheCapRowsWithEnv(48 * gib, .{}));
    try testing.expectEqual(@as(u64, 512 << 10), ngramRowCacheCapRowsWithEnv(96 * gib, .{}));
    try testing.expectEqual(@as(u64, 1 << 20), ngramRowCacheCapRowsWithEnv(128 * gib, .{}));
    try testing.expectEqual(@as(u64, 32 << 10), ngramRowCacheCapRowsWithEnv(24 * gib, .{ .cache_rows = 32 << 10 }));
    try testing.expectEqual(@as(u64, 32 << 10), ngramRowCacheCapRowsWithEnv(128 * gib, .{ .cache_rows = 32 << 10 }));
    try testing.expectEqual(@as(usize, @intCast(12 * gib)), ngramCacheLimitFor(24 * gib));
    try testing.expectEqual(@as(usize, @intCast(24 * gib)), ngramCacheLimitFor(48 * gib));
    try testing.expectEqual(@as(usize, @intCast(64 * gib)), ngramCacheLimitFor(128 * gib));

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

    // Pure `env.nocache` handling: explicit `.nocache` controls whether a resident-sized table bills RowCache.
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
    engram_store.nocache_override = false;
    try testing.expectEqual(@as(u64, 0), ngramRowCacheBytesWithEnv(&small_cfg, .{ .nocache = false }));
    try testing.expectEqual(want_small_bill, ngramRowCacheBytesWithEnv(&small_cfg, .{ .nocache = true }));
    engram_store.nocache_override = true;
    try testing.expectEqual(want_small_bill, ngramRowCacheBytes(&small_cfg));
    try testing.expectEqual(@as(u64, 0), ngramRowCacheBytesWithEnv(&small_cfg, .{ .nocache = false }));
    engram_store.nocache_override = false;

    // Build small quantized + sharded BF16 tables (64 rows each) to test runtime openWithRamBytes / openBf16WithRamBytes.
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const qbuf = try ResidencyImage.build();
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

    // 1. Residency cap directly honors passed `ram_bytes` (without test_ngram_cache_limit) on a 128 GiB host.
    {
        var q_over = try NgramTable.openWithRamBytes(qpath, qbuf.len); // half < qbuf.len -> oversized
        defer q_over.close();
        try testing.expect(q_over.pastResidencyCap());
        try testing.expect(q_over.row_cache == null); // < 32 GiB -> 0 rows

        var q_fit = try NgramTable.openWithRamBytes(qpath, qbuf.len * 2 + 2); // half > qbuf.len -> resident
        defer q_fit.close();
        try testing.expect(!q_fit.pastResidencyCap());
        try testing.expect(q_fit.row_cache == null);

        var b_over = try NgramTable.openBf16WithRamBytes(a, dir, bf_data_bytes); // half < bf_data_bytes -> oversized
        defer b_over.close();
        try testing.expect(b_over.pastResidencyCap());
        try testing.expect(b_over.bf16.?.nocache);
        try testing.expect(b_over.row_cache == null); // < 32 GiB -> 0 rows

        var b_fit = try NgramTable.openBf16WithRamBytes(a, dir, bf_data_bytes * 2 + 2); // half > bf_data_bytes -> resident
        defer b_fit.close();
        try testing.expect(!b_fit.pastResidencyCap());
        try testing.expect(!b_fit.bf16.?.nocache);
        try testing.expect(b_fit.row_cache == null);
    }

    // 2. --memory-budget-gb=24 on 128 GiB host: oversized runtime allocates 0 B (null cache), matching bill=0.
    //    --memory-budget-gb=48 on 128 GiB host: oversized runtime allocates RowCache matching 256K tier cap.
    test_ngram_cache_limit = 1;
    {
        rel.expert_memory_budget_tenths = 240;
        const ram_24 = ngramCacheRamBytes(&rel);
        try testing.expectEqual(@as(u64, 0), ngramRowCacheBytes(&rel));
        var q24 = try NgramTable.openWithRamBytes(qpath, ram_24);
        defer q24.close();
        try testing.expect(q24.row_cache == null);
        var b24 = try NgramTable.openBf16WithRamBytes(a, dir, ram_24);
        defer b24.close();
        try testing.expect(b24.bf16.?.nocache);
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

    // 3. SUSHI_ENGRAM_CACHE_ROWS override (`cache_rows_override = 16`) matches identically across bill & runtime.
    engram_store.cache_rows_override = 16;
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
    const saved_limit = test_ngram_cache_limit;
    defer test_ngram_cache_limit = saved_limit;
    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;
    const saved_threads = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_threads;
    const saved_cr = engram_store.cache_rows_override;
    defer engram_store.cache_rows_override = saved_cr;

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
    const n_rows: usize = 300;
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

    test_ngram_cache_limit = 1;
    status_mod.total_mem_override = 128 * (@as(u64, 1) << 30);
    engram_store.par_threads_override = 8;
    engram_store.cache_rows_override = null;

    var tbl = try NgramTable.openBf16WithRamBytes(a, root[0..root_len], 128 * (@as(u64, 1) << 30));
    defer tbl.close();
    try testing.expect(tbl.bf16.?.nocache);
    try testing.expect(tbl.enableRowCache(a, 512)); // 300 rows -> 37 sets x 8 ways = 296 slots; all 260 unique rows fit without eviction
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
    try tbl.gatherBf16Checked(a, &req_ids, out_w1, 0);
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
    try tbl.gatherBf16Checked(a, &req_ids, out_w2, 0);
    try tbl.gatherChecked(&req_ids, out_f, 0);
    try testing.expectEqual(runs1, pool.runs.load(.monotonic));
    try testing.expectEqual(wp1, pool.wide_preads.load(.monotonic));
    try testing.expectEqualSlices(u16, out_w1, out_w2);
    for (out_w1, out_f) |w, f| try testing.expectEqual(bf16ToF32(w), f);

    // 3. Doorkeeper preservation under wide BF16 batched insert: 1-set (8-way) cache resists a 96-row 1-hit scan burst.
    try testing.expect(tbl.enableRowCache(a, NgramRowCache.WAYS));
    const small_cache = tbl.row_cache.?;
    const hot_ids = [_]i64{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var hot_out: [hot_ids.len * dim]u16 = undefined;
    try tbl.gatherBf16Checked(a, &hot_ids, &hot_out, 0);
    try testing.expect(small_cache.hasAll(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }));

    var cold_ids: [96]i64 = undefined; // > PrefetchPool.MAX_ROWS (64) -> exercises wide batched runPart
    for (&cold_ids, 0..) |*r, i| r.* = @intCast(50 + i);
    const cold_out = try a.alloc(u16, cold_ids.len * dim);
    defer a.free(cold_out);
    try tbl.gatherBf16Checked(a, &cold_ids, cold_out, 0);
    // Across all 8! worker completion orders on the 1024-bit doorkeeper, at most 2 of 96 cold rows false-positive.
    try testing.expect(small_cache.admit_rejects >= 90);
    const admitted: usize = @intCast(cold_ids.len - small_cache.admit_rejects);
    var kept: usize = 0;
    for (0..8) |id| {
        if (small_cache.hasAll(&.{@intCast(id)})) kept += 1;
    }
    try testing.expect(kept >= 6);
    try testing.expectEqual(@as(usize, 8) - admitted, kept);

    // 4. Adversarial wide BF16 edge cases: empty ids, all-duplicate >64 ids, zero-cap override, and out-of-range id.
    {
        var empty_out: [0]u16 = .{};
        try tbl.gatherBf16Checked(a, &.{}, &empty_out, 0);

        var dup_ids: [80]i64 = @splat(17);
        const dup_out = try a.alloc(u16, dup_ids.len * dim);
        defer a.free(dup_out);
        try tbl.gatherBf16Checked(a, &dup_ids, dup_out, 0);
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
        try testing.expectError(error.NgramReadFailed, tbl.gatherBf16Checked(a, &bad_ids, bad_out, 0));

        // Zero-cap cache override disables row_cache identically in bill & runtime.
        engram_store.cache_rows_override = 0;
        defer engram_store.cache_rows_override = null;
        var tbl_zero = try NgramTable.openBf16WithRamBytes(a, root[0..root_len], 128 * (@as(u64, 1) << 30));
        defer tbl_zero.close();
        try testing.expect(tbl_zero.row_cache == null);
        try tbl_zero.gatherBf16Checked(a, &dup_ids, dup_out, 0);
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

test "ngram dry-run recording skips mincore/pool/logs, hysteresis dampens residency jitter, and live gather keeps pooled/serial parity" {
    // 1. Hysteresis band [0.95, 0.99) dampens jitter while preserving initial decision and eviction recovery.
    try testing.expect(!poolPreferredWithHysteresis(true, true, 0.99, 0));
    try testing.expect(poolPreferredWithHysteresis(true, true, 0.98, 0));
    // Once SERIAL (1), 0.95..0.989 stays SERIAL; real eviction (<0.95) switches to POOLED.
    try testing.expect(!poolPreferredWithHysteresis(true, true, 0.98, 1));
    try testing.expect(!poolPreferredWithHysteresis(true, true, 0.95, 1));
    try testing.expect(poolPreferredWithHysteresis(true, true, 0.94, 1));
    // Once POOLED (2), stays POOLED until >= 0.99.
    try testing.expect(poolPreferredWithHysteresis(true, true, 0.98, 2));
    try testing.expect(!poolPreferredWithHysteresis(true, true, 0.99, 2));
    // Before warm finishes, follows prefer_pool regardless of prev_arm.
    try testing.expect(poolPreferredWithHysteresis(true, false, 1.0, 1));
    try testing.expect(!poolPreferredWithHysteresis(false, false, 0.0, 2));

    // 2. Dry-run recording skips mincore (`wideArm.resident == null`), skips PrefetchPool, suppresses
    //    `notePrefillGatherArm`, and live pooled vs serial gathers remain bit-identical.
    const buf = try ResidencyImage.build();
    defer testing.allocator.free(buf);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]}, 0);
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });

    warm_override = false;
    defer warm_override = null;
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    const saved_pf = ple_prefill_prefetch_override;
    defer ple_prefill_prefetch_override = saved_pf;
    const saved_mode = plan_api.session.mode;
    defer plan_api.session.mode = saved_mode;

    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;
    t.warm_bytes.store(t.map.len, .release);

    const ids = try testing.allocator.alloc(i64, ResidencyImage.ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ResidencyImage.ROWS);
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

    // During `.dry` recording: no mincore sampling, no pool runs, no arm announcements, zeroed output.
    plan_api.session.mode = .dry;
    @memset(out_f32_a, 1.0);
    @memset(out_bf16_a, 0x3F80);
    const dry_runs_before = pool.runs.load(.monotonic);
    try testing.expectEqual(@as(?f32, null), t.wideArm(ids, 8192, false).resident);
    try t.gatherChecked(ids, out_f32_a, 131_072);
    try t.gatherQuantToBf16Checked(ids, out_bf16_a, 131_072);
    try testing.expectEqual(dry_runs_before, pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u8, 0), ple_prefill_last_arm.load(.monotonic));
    try testing.expect(!ple_prefill_arm_said[0][1].load(.monotonic));
    try testing.expect(!ple_prefill_arm_said[1][1].load(.monotonic));
    try testing.expectEqual(@as(f32, 0.0), out_f32_a[0]);
    try testing.expectEqual(@as(u16, 0), out_bf16_a[0]);

    // During live execution (`.off`): pooled and serial paths produce bit-identical f32 & bf16 outputs.
    plan_api.session.mode = .off;
    ple_prefill_prefetch_override = false;
    try t.gatherChecked(ids, out_f32_a, 8192);
    try t.gatherQuantToBf16Checked(ids, out_bf16_a, 8192);
    try testing.expect(ple_prefill_arm_said[0][1].load(.monotonic));

    ple_prefill_prefetch_override = true;
    const live_runs_before = pool.runs.load(.monotonic);
    try t.gatherChecked(ids, out_f32_b, 8192);
    try t.gatherQuantToBf16Checked(ids, out_bf16_b, 8192);
    try testing.expect(pool.runs.load(.monotonic) > live_runs_before);
    try testing.expect(ple_prefill_arm_said[1][1].load(.monotonic));
    try testing.expectEqualSlices(f32, out_f32_a, out_f32_b);
    try testing.expectEqualSlices(u16, out_bf16_a, out_bf16_b);
}
