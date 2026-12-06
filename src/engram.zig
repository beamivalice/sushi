//! Engram: the n-gram hash of the reference `engram.py` (DeepSeek's, which Hy4-Flash shares), the on-disk tables it
//! indexes, and their read-ahead. A table (tens of GB a module) is read from the checkpoint's shards per lookup and
//! never loaded. An arch gives the geometry and the tables' names; the tables are fp8 rows with one e8m0 scale per 32
//! columns. Ported from mlx-serve's `dsv41_engram.zig` (MIT).
const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const mlx = @import("mlx.zig");
const expert_io = @import("expert_io.zig");
const safetensors = @import("safetensors.zig");
const status = @import("status.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

/// The most Engram modules a model carries, the longest n-gram and the most hash heads an n-gram size takes.
pub const max_modules = 4;
pub const max_ngram = 8;
pub const max_heads = 16;

/// A model's Engram modules: the layer each sits at, the id its hash multipliers are drawn with, its table's rows, and
/// the hash's shape.
pub const Geometry = struct {
    n: u32 = 0,
    layers: [max_modules]u32 = @splat(0),
    /// The multipliers of module i are numpy `default_rng(seed + 10007 * hash_ids[i])` draws.
    hash_ids: [max_modules]u32 = @splat(0),
    seed: u32 = 0,
    rows: [max_modules]u64 = @splat(0),
    max_ngram: u32 = 0,
    vocab_size: u64 = 0,
    heads: u32 = 0,
    head_dim: u32 = 0,
    pad_id: u32 = 0,
    compressed_vocab: u32 = 0,

    pub fn cols(self: Geometry) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    pub fn layerAt(self: Geometry, layer: usize) ?usize {
        for (self.layers[0..self.n], 0..) |l, i| if (l == layer) return i;
        return null;
    }
};

pub const MAX_COLS = (max_ngram - 1) * max_heads;

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64 (XSL-RR), and `integers()`'s
/// Lemire draw. The hash multipliers come from it; any other generator rehashes the whole table.
pub const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    pub fn init(seed: u32) NumpyRng {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const hashmix = struct {
            fn f(value: u32, hash_const: *u32) u32 {
                var v = value ^ hash_const.*;
                hash_const.* *%= MULT_A;
                v *%= hash_const.*;
                return v ^ (v >> 16);
            }
        }.f;
        const mix = struct {
            fn f(x: u32, y: u32) u32 {
                const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
                return r ^ (r >> 16);
            }
        }.f;
        var pool: [4]u32 = undefined;
        var hc = INIT_A;
        for (&pool, 0..) |*p, i| p.* = hashmix(if (i == 0) seed else 0, &hc);
        for (0..4) |src| for (0..4) |dst| {
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], &hc));
        };
        var words: [8]u32 = undefined;
        var hb = INIT_B;
        for (&words, 0..) |*w, i| {
            var v = pool[i % 4] ^ hb;
            hb *%= MULT_B;
            v *%= hb;
            w.* = v ^ (v >> 16);
        }
        var u: [4]u64 = undefined;
        for (&u, 0..) |*x, k| x.* = @as(u64, words[2 * k]) | (@as(u64, words[2 * k + 1]) << 32);
        var r: NumpyRng = .{ .state = 0, .inc = ((@as(u128, u[2]) << 64 | u[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, u[0]) << 64 | u[1];
        r.step();
        return r;
    }

    fn step(self: *NumpyRng) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn next64(self: *NumpyRng) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        return std.math.rotr(u64, x, @as(u32, @truncate(self.state >> 122)));
    }

    /// A draw in [0, n): numpy's 64-bit Lemire arm, the one `integers` takes for a range wider than 32 bits.
    pub fn below(self: *NumpyRng, n: u64) u64 {
        std.debug.assert(n > 1 << 32);
        var m: u128 = @as(u128, self.next64()) * n;
        var leftover: u64 = @truncate(m);
        if (leftover < n) {
            const threshold = (std.math.maxInt(u64) - (n - 1)) % n;
            while (leftover < threshold) {
                m = @as(u128, self.next64()) * n;
                leftover = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var i: u64 = 3;
    while (i * i <= n) : (i += 2) {
        if (n % i == 0) return false;
    }
    return true;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime bucket per
/// (n-gram size, head), and each bucket's first row.
pub const Hash = struct {
    /// The compressed id of a token that takes no part in an n-gram: every n-gram reaching back to or
    /// past it hashes as all-pad, as the release's `engram_hash` blocks them.
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [max_modules][max_ngram]u64 = @splat(@splat(0)),
    primes: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),
    offsets: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),

    /// `pad` is the compressed id of the config's pad token. Refuses a config whose prime buckets do
    /// not add up to its declared table rows.
    pub fn init(e: Geometry, pad: u32) !Hash {
        var h: Hash = .{ .n_layers = e.n, .max_ngram = e.max_ngram, .heads = e.heads, .pad = pad };
        if (e.n > max_modules or e.max_ngram < 2 or e.max_ngram > max_ngram or e.heads == 0 or e.heads > max_heads) return error.EngramGeometry;
        const bound = (@as(u64, std.math.maxInt(i64)) / e.compressed_vocab) / 2;
        if (bound <= 1 << 32) return error.EngramGeometry;
        var p = e.vocab_size - 1;
        for (0..e.n) |l| {
            var rng = NumpyRng.init(e.seed + 10007 * e.hash_ids[l]);
            for (0..h.max_ngram) |k| h.mult[l][k] = rng.below(bound) * 2 + 1;
            var off: u64 = 0;
            for (0..h.cols()) |c| {
                p += 1;
                while (!isPrime(p)) p += 1;
                h.primes[l][c] = p;
                h.offsets[l][c] = off;
                off += p;
            }
            if (off != e.rows[l]) return error.EngramTableRows;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    /// Row ids of the n-grams ending at each of `ids`, which follow `hist` (the request's earlier
    /// compressed ids). `out` is `[ids.len][n_layers][cols]`. Look-back stops at the sequence start,
    /// where the slots read `pad`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * self.n_layers * nc);
        for (ids, 0..) |_, i| {
            const pos = hist.len + i;
            var toks: [max_ngram]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            for (0..self.n_layers) |l| {
                const dst = out[(i * self.n_layers + l) * nc ..][0..nc];
                var rolling = toks[0] *% self.mult[l][0];
                for (1..self.max_ngram) |k| {
                    rolling ^= toks[k] *% self.mult[l][k];
                    for (0..self.heads) |hd| {
                        const c = (k - 1) * self.heads + hd;
                        dst[c] = @intCast(rolling % self.primes[l][c] + self.offsets[l][c]);
                    }
                }
            }
        }
    }
};

/// Ref-counted host buffer holding an Engram table's full `[rows, sdim]` e8m0 scales in RAM so
/// quarantined/detached prefetch workers can safely outlive `Table.close()` without UAF.
pub const ScaleBuf = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    data: []u8,

    pub fn create(gpa: std.mem.Allocator, len: usize) !*ScaleBuf {
        const self = try gpa.create(ScaleBuf);
        errdefer gpa.destroy(self);
        const data = try gpa.alloc(u8, len);
        self.* = .{ .gpa = gpa, .data = data };
        return self;
    }

    pub fn retain(self: *ScaleBuf) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn release(self: *ScaleBuf) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            gpa.free(self.data);
            gpa.destroy(self);
        }
    }
};

/// One module's table, read per lookup from the shard that holds it: e4m3 code bytes `[rows, head_dim]`
/// and one e8m0 scale byte per 32 columns `[rows, head_dim / 32]`.
pub const Table = struct {
    fd: c_int,
    rows: u64,
    head_dim: u32,
    w_off: u64,
    s_off: u64,
    /// Scale bytes a row; 0 for a BF16 table, which stores its rows as values.
    sdim: u32,
    /// Bytes a row of `w`: `head_dim` FP8 codes, or twice that as BF16.
    w_row: u32,
    /// Optional RAM-resident `[rows, sdim]` e8m0 scale table; null reads scales from `fd` at `s_off`.
    scales_buf: ?*ScaleBuf = null,
    /// Hot rows held in RAM; null reads every row from the shard.
    cache: ?*RowCache = null,
    /// Persistent worker pool for multi-part reads; null spawns threads per read.
    pool: ?*ReadPool = null,
    /// A counter of the rows `pread` from the shard, for a test to point at its own cell.
    rows_read: ?*std.atomic.Value(u64) = null,
    /// A counter of the `F_RDADVISE` calls, for a test to point at its own cell.
    advised: ?*std.atomic.Value(u64) = null,

    pub fn hasResidentScales(self: *const Table) bool {
        return self.scales_buf != null;
    }

    pub fn residentScaleBytes(self: *const Table) u64 {
        return if (self.scales_buf) |sb| sb.data.len else 0;
    }

    /// Reads the entire `[rows, sdim]` e8m0 scale tensor sequentially into RAM once at load time,
    /// eliminating per-miss scale `pread` and `F_RDADVISE` syscalls at inference.
    pub fn loadResidentScales(self: *Table, gpa: std.mem.Allocator) !void {
        if (self.sdim == 0 or self.rows == 0 or self.scales_buf != null) return;
        const total_u64 = std.math.mul(u64, self.rows, self.sdim) catch return error.OutOfMemory;
        const total = std.math.cast(usize, total_u64) orelse return error.OutOfMemory;
        const sb = try ScaleBuf.create(gpa, total);
        errdefer sb.release();

        // Temporarily enable sequential read-ahead on Darwin for full NVMe bandwidth, then restore off.
        if (comptime builtin.os.tag.isDarwin()) {
            _ = std.c.fcntl(self.fd, std.c.F.RDAHEAD, @as(c_int, 1));
        }
        defer if (comptime builtin.os.tag.isDarwin()) {
            _ = std.c.fcntl(self.fd, std.c.F.RDAHEAD, @as(c_int, 0));
        };

        const chunk_max: usize = 16 << 20;
        var off: usize = 0;
        while (off < total) {
            const n = @min(chunk_max, total - off);
            try expert_io.readExact(self.fd, sb.data[off..][0..n], self.s_off + @as(u64, off));
            off += n;
        }
        self.scales_buf = sb;
    }

    pub fn close(self: *Table) void {
        if (self.scales_buf) |sb| {
            sb.release();
            self.scales_buf = null;
        }
        _ = std.c.close(self.fd);
    }

    /// `dtype` is the position of the stored dtype among the ones `locate` was offered.
    pub const TensorAt = struct { file: []const u8, start: u64, shape: [2]u64, dtype: usize = 0 };

    /// Resolves `name` in an already-opened `CheckpointCatalog` (zero I/O, zero JSON parsing).
    pub fn locateInCatalog(catalog: *const CheckpointCatalog, name: []const u8, dtypes: []const []const u8) !TensorAt {
        const entry = catalog.get(name) orelse return error.EngramTableMissing;
        const shard = catalog.shardOf(entry);
        if (catalog.has_index) {
            if (catalog.weight_map.get(name)) |owner| {
                if (!std.mem.eql(u8, shard.name, owner)) return error.EngramTableMissing;
            }
        }
        if (std.mem.indexOfAny(u8, shard.name, "/\\") != null) return error.EngramTableMissing;
        if (entry.ndim != 2) return error.EngramTableHeader;
        const which = matchWireDtype(entry.wire_dtype, dtypes) orelse return error.EngramTableHeader;
        return .{ .file = shard.name, .start = entry.file_offset, .shape = .{ entry.shape[0], entry.shape[1] }, .dtype = which };
    }

    /// Where `name` sits: the shard the index names for it, or the first shard whose header lists it. Its stored dtype
    /// must be one of `dtypes`.
    pub fn locate(a: std.mem.Allocator, dir_path: []const u8, name: []const u8, dtypes: []const []const u8) !TensorAt {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            var at = try locateInCatalog(cat, name, dtypes);
            at.file = try a.dupe(u8, at.file);
            return at;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
        defer dir.close(io);
        var named: ?[]const u8 = null;
        if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(256 << 20))) |raw| {
            const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.EngramTableMissing;
            if (idx == .object) if (idx.object.get("weight_map")) |wm| if (wm == .object) if (wm.object.get(name)) |f| {
                if (f != .string) return error.EngramTableMissing;
                named = f.string;
            };
        } else |_| {}
        if (named) |file| return try inShard(a, dir_path, file, name, dtypes) orelse error.EngramTableMissing;
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            if (try inShard(a, dir_path, try a.dupe(u8, entry.name), name, dtypes)) |t| return t;
        }
        return error.EngramTableMissing;
    }

    fn matchWireDtype(w: safetensors.WireDtype, dtypes: []const []const u8) ?usize {
        for (dtypes, 0..) |d, i| {
            if (safetensors.WireDtype.fromName(d)) |want| {
                if (want == w) return i;
            }
        }
        return null;
    }

    fn inShard(a: std.mem.Allocator, dir_path: []const u8, file: []const u8, name: []const u8, dtypes: []const []const u8) !?TensorAt {
        if (std.mem.indexOfAny(u8, file, "/\\") != null) return error.EngramTableMissing;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, file }, 0);
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header_arena = std.heap.ArenaAllocator.init(a);
        defer header_arena.deinit();
        const header = safetensors.readHeaderFd(header_arena.allocator(), fd) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.EngramTableHeader;
        const entry = header.find(name) orelse return null;
        if (entry.shape.len != 2) return error.EngramTableHeader;
        const which = matchWireDtype(entry.wire_dtype, dtypes) orelse return error.EngramTableHeader;
        return .{
            .file = file,
            .start = header.data_start + entry.offset,
            .shape = .{ @intCast(entry.shape[0]), @intCast(entry.shape[1]) },
            .dtype = which,
        };
    }

    /// The checkpoint's names of one table's code and scale tensors.
    pub const Names = struct { weight: []const u8, scale: []const u8 };

    /// The table `names` resolved from an already-opened `CheckpointCatalog`.
    pub fn openFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, names: Names, rows: u64, head_dim: u32) !Table {
        const w = try locateInCatalog(catalog, names.weight, &.{"F8_E4M3"});
        const s = try locateInCatalog(catalog, names.scale, &.{"F8_E8M0"});
        if (!std.mem.eql(u8, w.file, s.file)) return error.EngramTableSplit;
        if (w.shape[0] != rows or s.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim or s.shape[1] * 32 != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ catalog.dir_path, w.file }, 0);
        defer gpa.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = true });
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = s.start, .sdim = head_dim / 32, .w_row = head_dim };
    }

    /// The table `names` in the checkpoint at `dir_path`.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, names: Names, rows: u64, head_dim: u32) !Table {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openFromCatalog(gpa, cat, names, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try locate(a, dir_path, names.weight, &.{"F8_E4M3"});
        const s = try locate(a, dir_path, names.scale, &.{"F8_E8M0"});
        if (!std.mem.eql(u8, w.file, s.file)) return error.EngramTableSplit;
        if (w.shape[0] != rows or s.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim or s.shape[1] * 32 != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, w.file }, 0);
        // Rows are read at random: read-ahead would pull their neighbours in.
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = true });
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = s.start, .sdim = head_dim / 32, .w_row = head_dim };
    }

    /// The BF16 table `name` resolved from an already-opened `CheckpointCatalog`.
    pub fn openBf16FromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) !Table {
        const w = try locateInCatalog(catalog, name, &.{"BF16"});
        if (w.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ catalog.dir_path, w.file }, 0);
        defer gpa.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = true });
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = 0, .sdim = 0, .w_row = 2 * head_dim };
    }

    /// The BF16 table `name` (`[rows, head_dim]`, no scales) in the checkpoint at `dir_path`.
    pub fn openBf16(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) !Table {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openBf16FromCatalog(gpa, cat, name, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try locate(a, dir_path, name, &.{"BF16"});
        if (w.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, w.file }, 0);
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = true });
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = 0, .sdim = 0, .w_row = 2 * head_dim };
    }

    /// Rows `ids` as they sit on disk (host only, any thread).
    pub const Raw = struct {
        w: []align(4) u8,
        s: []align(4) u8,

        pub fn deinit(self: Raw, gpa: std.mem.Allocator) void {
            gpa.free(self.w);
            gpa.free(self.s);
        }
    };

    /// Fast inline path: if every row of `ids` is already in `RowCache`, copies them immediately without waking
    /// `ReadPool` or touching SSD. Returns `null` on any miss (or if caching is disabled), leaving cache stats
    /// untouched so the caller can fall back to `read` without double-counting.
    pub fn tryReadCached(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !?Raw {
        const cache = self.cache orelse return null;
        if (!cache.hasAll(ids)) return null;
        const n = ids.len;
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.w_row);
        errdefer gpa.free(w);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * self.sdim);
        errdefer gpa.free(sc);
        if (!cache.tryLookupAll(ids, w, sc)) {
            gpa.free(sc);
            gpa.free(w);
            return null;
        }
        return .{ .w = w, .s = sc };
    }

    /// Each distinct id is read once, from the cache or the shard, and copied to every position that holds it.
    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        return self.readWithCtx(gpa, ids, .{});
    }

    const ReadCtx = struct {
        core: ?*PoolCore = null,
        stop: ?*const std.atomic.Value(bool) = null,
        table_mu: ?*std.Io.Mutex = null,
        diag: ?*InFlightDiag = null,
        layer: usize = 0,
    };

    fn readWithCtx(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, ctx: ReadCtx) !Raw {
        const io = std.Io.Threaded.global_single_threaded.io();
        const Snap = struct {
            fd: c_int,
            rows: u64,
            w_off: u64,
            s_off: u64,
            sdim: u32,
            w_row: u32,
            scales_buf: ?*ScaleBuf,
            cache: ?*RowCache,
            pool: ?*ReadPool,
            rows_read: ?*std.atomic.Value(u64),
            advised: ?*std.atomic.Value(u64),
        };
        const snap: Snap = blk: {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            const sb = self.scales_buf;
            if (sb) |b| b.retain();
            break :blk .{
                .fd = self.fd,
                .rows = self.rows,
                .w_off = self.w_off,
                .s_off = self.s_off,
                .sdim = self.sdim,
                .w_row = self.w_row,
                .scales_buf = sb,
                .cache = self.cache,
                .pool = if (ctx.core != null or ctx.table_mu != null) null else self.pool,
                .rows_read = self.rows_read,
                .advised = if (ctx.table_mu != null) null else self.advised,
            };
        };
        defer if (snap.scales_buf) |sb| sb.release();

        const n = ids.len;
        const w = try gpa.alignedAlloc(u8, .@"4", n * snap.w_row);
        errdefer gpa.free(w);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * snap.sdim);
        errdefer gpa.free(sc);
        var stack_first: [16 * MAX_COLS]u32 = undefined;
        const heap_first = if (n > stack_first.len) try gpa.alloc(u32, n) else null;
        defer if (heap_first) |h| gpa.free(h);
        const first = heap_first orelse stack_first[0..n];
        // Out of memory for the map reads every position, as a batch without repeats does.
        const repeats = firstOccurrences(gpa, ids, first) catch 0;
        const cache = snap.cache orelse {
            if (repeats == 0) {
                if (n <= 1) {
                    try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.advised, ctx, ids, null, w, sc);
                    return .{ .w = w, .s = sc };
                }
                var stack_only: [16 * MAX_COLS]u32 = undefined;
                const heap_only = if (n > stack_only.len) try gpa.alloc(u32, n) else null;
                defer if (heap_only) |h| gpa.free(h);
                const only = heap_only orelse stack_only[0..n];
                for (only, 0..) |*dst, i| dst.* = @intCast(i);
                sortPositionsByRowId(ids, only);
                try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.advised, ctx, ids, only, w, sc);
                return .{ .w = w, .s = sc };
            }
            var stack_only: [16 * MAX_COLS]u32 = undefined;
            const heap_only = if (n - repeats > stack_only.len) try gpa.alloc(u32, n - repeats) else null;
            defer if (heap_only) |h| gpa.free(h);
            const only = heap_only orelse stack_only[0 .. n - repeats];
            var k: usize = 0;
            for (first, 0..) |f, i| if (f == i) {
                only[k] = @intCast(i);
                k += 1;
            };
            sortPositionsByRowId(ids, only);
            try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.advised, ctx, ids, only, w, sc);
            copyRepeatsScalars(snap.w_row, snap.sdim, first, w, sc);
            return .{ .w = w, .s = sc };
        };
        var stack_missed: [16 * MAX_COLS]u32 = undefined;
        const heap_missed = if (n > stack_missed.len) try gpa.alloc(u32, n) else null;
        defer if (heap_missed) |h| gpa.free(h);
        const missed = heap_missed orelse stack_missed[0..n];
        var k: usize = 0;
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            k = cache.lookup(ids, w, sc, missed);
        }
        if (repeats > 0) {
            var kept: usize = 0;
            for (missed[0..k]) |i| if (first[i] == i) {
                missed[kept] = i;
                kept += 1;
            };
            k = kept;
        }
        sortPositionsByRowId(ids, missed[0..k]);
        try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.advised, ctx, ids, missed[0..k], w, sc);
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            cache.insert(ids, missed[0..k], w, sc);
        }
        if (repeats > 0) copyRepeatsScalars(snap.w_row, snap.sdim, first, w, sc);
        return .{ .w = w, .s = sc };
    }

    fn sortPositionsByRowId(ids: []const u32, pos: []u32) void {
        if (pos.len <= 1) return;
        const Ctx = struct {
            ids: []const u32,
            fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                const ra = ctx.ids[a];
                const rb = ctx.ids[b];
                return if (ra != rb) ra < rb else a < b;
            }
        };
        std.mem.sortUnstable(u32, pos, Ctx{ .ids = ids }, Ctx.lessThan);
    }

    fn copyRepeatsScalars(wl: u32, sl: u32, first: []const u32, w: []u8, sc: []u8) void {
        for (first, 0..) |f, i| if (f != i) {
            @memcpy(w[i * wl ..][0..wl], w[f * wl ..][0..wl]);
            @memcpy(sc[i * sl ..][0..sl], sc[f * sl ..][0..sl]);
        };
    }

    /// Reads `ids[i]` into row i of `w` and `sc` for every i of `only` (all of them when null).
    fn readInto(self: *const Table, ids: []const u32, only: ?[]const u32, w: []u8, sc: []u8) !void {
        return readIntoSnap(self.fd, self.rows, self.w_off, self.s_off, self.w_row, self.sdim, self.scales_buf, self.pool, self.rows_read, self.advised, .{}, ids, only, w, sc);
    }

    fn readIntoSnap(
        fd: c_int,
        rows: u64,
        w_off: u64,
        s_off: u64,
        w_row: u32,
        sdim: u32,
        scales_buf: ?*ScaleBuf,
        pool: ?*ReadPool,
        rows_read: ?*std.atomic.Value(u64),
        advised: ?*std.atomic.Value(u64),
        ctx: ReadCtx,
        ids: []const u32,
        only: ?[]const u32,
        w: []u8,
        sc: []u8,
    ) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const n = if (only) |o| o.len else ids.len;
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            if (rows_read) |c| _ = c.fetchAdd(n, .monotonic);
        }
        var job: Job = .{
            .fd = fd,
            .rows = rows,
            .w_off = w_off,
            .s_off = s_off,
            .w_row = w_row,
            .sdim = sdim,
            .scales_buf = scales_buf,
            .pool = pool,
            .core = ctx.core,
            .advised = advised,
            .stop = ctx.stop,
            .diag = ctx.diag,
            .layer = ctx.layer,
            .ids = ids,
            .only = only,
            .w = w,
            .s = sc,
        };
        if (n == 0) return;
        if (n >= WIDE_READ_ROWS and builtin.os.tag.isDarwin()) return job.readWide(n, expert_io.processDiskBytesRead);
        return job.readRange(0, n, readParts(n));
    }

    /// The first `n` rows of `raw` dequantized to `dt`: `[n, head_dim]` (the caller frees).
    pub fn dequantAs(self: *const Table, raw: Raw, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        const rows: c_int = @intCast(n);
        if (self.sdim == 0) {
            const va = try mlx.newData(raw.w.ptr, &[_]c_int{ rows, @intCast(self.head_dim) }, .bfloat16);
            if (dt == .bfloat16) return va;
            defer _ = mlx.mlx_array_free(va);
            var wide = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(wide);
            try mlx.check(mlx.mlx_astype(&wide, va, dt, s));
            return wide;
        }
        const wa = try mlx.newData(raw.w.ptr, &[_]c_int{ rows, @intCast(self.head_dim / 4) }, .uint32);
        defer _ = mlx.mlx_array_free(wa);
        const sa = try mlx.newData(raw.s.ptr, &[_]c_int{ rows, @intCast(self.sdim) }, .uint8);
        defer _ = mlx.mlx_array_free(sa);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(&out, wa, sa, .{ .ctx = null }, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, .{ .value = dt, .has_value = true }, s));
        return out;
    }

    /// The first `n` rows of `raw` dequantized: f32 `[n, head_dim]` (the caller frees).
    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.dequantAs(raw, n, .float32, s);
    }

    /// Rows `ids`, dequantized to `dt`: `[ids.len, head_dim]` (the caller frees).
    pub fn gatherAs(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        if (mlx.engine.dryOn()) return self.dequantDryAs(gpa, ids.len, dt, s);
        const raw = try self.read(gpa, ids);
        defer raw.deinit(gpa);
        return self.dequantAs(raw, ids.len, dt, s);
    }

    /// Rows `ids`, dequantized: f32 `[ids.len, head_dim]` (the caller frees).
    pub fn gather(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.gatherAs(gpa, ids, .float32, s);
    }

    /// Dry recording of `gatherAs` for `n` rows: materializes zeroed host slices of exact byte size without SSD reads.
    pub fn dequantDryAs(self: *const Table, gpa: std.mem.Allocator, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.w_row);
        defer gpa.free(w);
        @memset(w, 0);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * self.sdim);
        defer gpa.free(sc);
        @memset(sc, 0);
        return self.dequantAs(.{ .w = w, .s = sc }, n, dt, s);
    }

    /// Dry recording of `gather` for `n` rows: materializes zeroed host slices of exact byte size without SSD reads.
    pub fn dequantDry(self: *const Table, gpa: std.mem.Allocator, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.dequantDryAs(gpa, n, .float32, s);
    }

    /// Asks the kernel to read `[lo, hi)` of `ids` (or `only`) into the page cache now
    /// (`F_RDADVISE`: asynchronous, no copy), so the preads behind it find the rows cached or in
    /// flight and a small batch of random rows costs about one SSD latency, not one per row. An
    /// out-of-range id is left for `read` to refuse. Larger batches (`>= ADVISE_BELOW` rows, 16+ threads)
    /// already queue deep enough via parallel `pread`s; advising them wastes kernel CPU in `fcntl`.
    /// When scales are RAM-resident, scale `F_RDADVISE` is skipped completely.
    fn advise(self: *const Table, ids: []const u32, only: ?[]const u32, lo: usize, hi: usize) void {
        adviseFields(self.fd, self.rows, self.w_off, self.s_off, self.w_row, self.sdim, self.scales_buf != null, self.advised, null, ids, only, lo, hi);
    }

    fn adviseFields(
        fd: c_int,
        rows: u64,
        w_off: u64,
        s_off: u64,
        w_row: u32,
        sdim: u32,
        resident_scales: bool,
        advised: ?*std.atomic.Value(u64),
        stop: ?*const std.atomic.Value(bool),
        ids: []const u32,
        only: ?[]const u32,
        lo: usize,
        hi: usize,
    ) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        const n = if (only) |o| o.len else ids.len;
        if (n >= ADVISE_BELOW) return;
        const advise_scales = sdim > 0 and !resident_scales;
        const bound = @min(hi, n);
        var j = lo;
        while (j < bound) : (j += 1) {
            if (stop) |s| if (s.load(.acquire)) return;
            const r: u64 = ids[if (only) |o| o[j] else j];
            if (r >= rows) continue;
            if (advised) |c| _ = c.fetchAdd(if (advise_scales) 2 else 1, .monotonic);
            rdadvise(fd, w_off + r * w_row, w_row);
            if (advise_scales) {
                if (stop) |s| if (s.load(.acquire)) return;
                rdadvise(fd, s_off + r * sdim, sdim);
            }
        }
    }

    /// Snapshot of scalar table metadata for shard `pread`s; never dereferences `*const Table` or `*RowCache`.
    const Job = struct {
        fd: c_int,
        rows: u64,
        w_off: u64,
        s_off: u64,
        w_row: u32,
        sdim: u32,
        scales_buf: ?*ScaleBuf = null,
        pool: ?*ReadPool = null,
        core: ?*PoolCore = null,
        advised: ?*std.atomic.Value(u64) = null,
        stop: ?*const std.atomic.Value(bool) = null,
        diag: ?*InFlightDiag = null,
        layer: usize = 0,
        ids: []const u32,
        only: ?[]const u32 = null,
        w: []u8,
        s: []u8,
        bad: std.atomic.Value(bool) = .init(false),

        fn fromTable(t: *const Table, ids: []const u32, only: ?[]const u32, w: []u8, s: []u8) Job {
            return .{
                .fd = t.fd,
                .rows = t.rows,
                .w_off = t.w_off,
                .s_off = t.s_off,
                .w_row = t.w_row,
                .sdim = t.sdim,
                .scales_buf = t.scales_buf,
                .pool = t.pool,
                .advised = t.advised,
                .ids = ids,
                .only = only,
                .w = w,
                .s = s,
            };
        }

        fn isStopped(self: *const Job) bool {
            return if (self.stop) |s| s.load(.acquire) else false;
        }

        /// Page-cached rows read fastest on a few threads (64 preads spend ~25x the CPU for the same rows); a batch that
        /// reaches the SSD needs the queue depth, so the first sign of a physical read widens the rest to `readParts`.
        fn readWide(self: *Job, n: usize, comptime diskBytes: fn () u64) !void {
            const cached_readers = 4;
            var start: usize = 0;
            var end: usize = 256;
            var previous = diskBytes();
            while (true) {
                if (self.isStopped()) return error.EngramRead;
                try self.readRange(start, end, @min(end - start, cached_readers));
                if (end == n) return;
                if (self.isStopped()) return error.EngramRead;
                const current = diskBytes();
                if (current > previous) return self.readRange(end, n, readParts(n - end));
                previous = current;
                start = end;
                end = @min(n, start + WIDE_READ_ROWS);
            }
        }

        fn readRange(self: *Job, start: usize, end: usize, parts: usize) !void {
            if (comptime builtin.is_test) peak_readers_for_test = @max(peak_readers_for_test, parts);
            if (self.isStopped()) return error.EngramRead;
            if (parts == 1) {
                if (!self.run(start, end, 1, 0)) return error.EngramRead;
                return;
            }
            if (self.core) |core| {
                if (!core.runRange(self, start, end, parts)) return error.EngramRead;
                return;
            }
            if (self.pool) |p| {
                if (p.runRangeIfActive(self, start, end, parts)) |ok| {
                    if (!ok) return error.EngramRead;
                    return;
                }
            }
            const spawn_parts = @min(parts, PAR_THREADS_MAX);
            var threads: [PAR_THREADS_MAX]?std.Thread = @splat(null);
            for (threads[1..spawn_parts], 1..) |*t, k| {
                if (self.isStopped()) break;
                const b = partBounds(start, end, k, spawn_parts);
                t.* = std.Thread.spawn(.{}, runVoid, .{ self, b.lo, b.hi, spawn_parts, k }) catch null;
            }
            const b0 = partBounds(start, end, 0, spawn_parts);
            var failed = !self.run(b0.lo, b0.hi, spawn_parts, 0);
            for (threads[1..spawn_parts], 1..) |t, k| {
                if (t) |th| th.join() else if (!self.isStopped()) {
                    const bk = partBounds(start, end, k, spawn_parts);
                    failed = !self.run(bk.lo, bk.hi, spawn_parts, k) or failed;
                } else {
                    failed = true;
                }
            }
            if (failed or self.bad.load(.acquire) or self.isStopped()) return error.EngramRead;
        }

        fn runVoid(self: *Job, lo: usize, hi: usize, parts: usize, slot_idx: usize) void {
            _ = self.run(lo, hi, parts, slot_idx);
        }

        fn preadTracked(self: *const Job, dst: []u8, off: u64, slot_idx: usize, op_idx: usize) bool {
            if (self.diag) |d| {
                d.trackOp(slot_idx, off, dst.len, op_idx > 0 and (op_idx & 63) == 0);
            }
            return preadAll(self.fd, dst, off);
        }

        /// Contiguous `[lo, hi)` partition of rows (ascending file offsets when sorted by caller).
        fn run(self: *Job, lo: usize, hi: usize, parts: usize, slot_idx: usize) bool {
            if (self.isStopped()) return false;
            if (lo >= hi) return true;
            const wl = self.w_row;
            const sl = self.sdim;
            const scales_ram: ?[]const u8 = if (self.scales_buf) |sb| sb.data else null;
            _ = parts;
            adviseFields(self.fd, self.rows, self.w_off, self.s_off, wl, sl, scales_ram != null, self.advised, self.stop, self.ids, self.only, lo, hi);
            if (self.diag) |d| d.beginBatch(slot_idx, self.layer);
            defer if (self.diag) |d| d.end(slot_idx);
            var op_idx: usize = 0;
            var j = lo;
            while (j < hi) : (j += 1) {
                if (self.isStopped()) return false;
                const i = if (self.only) |o| o[j] else j;
                const r: u64 = self.ids[i];
                if (r >= self.rows) {
                    self.bad.store(true, .release);
                    return false;
                }
                if (!self.preadTracked(self.w[i * wl ..][0..wl], self.w_off + r * wl, slot_idx, op_idx) or self.isStopped()) {
                    self.bad.store(true, .release);
                    return false;
                }
                op_idx += 1;
                if (sl > 0) {
                    if (scales_ram) |ram| {
                        @memcpy(self.s[i * sl ..][0..sl], ram[@intCast(r * sl) ..][0..sl]);
                    } else {
                        if (!self.preadTracked(self.s[i * sl ..][0..sl], self.s_off + r * sl, slot_idx, op_idx) or self.isStopped()) {
                            self.bad.store(true, .release);
                            return false;
                        }
                        op_idx += 1;
                    }
                }
            }
            return true;
        }
    };
};

/// Sets `first[i]` to the earliest position holding `ids[i]` and returns how many positions repeat an earlier one.
pub fn firstOccurrences(gpa: std.mem.Allocator, ids: []const u32, first: []u32) !usize {
    var seen: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer seen.deinit(gpa);
    try seen.ensureTotalCapacity(gpa, @intCast(ids.len));
    var repeats: usize = 0;
    for (ids, first, 0..) |id, *f, i| {
        const slot = seen.getOrPutAssumeCapacity(id);
        if (slot.found_existing) repeats += 1 else slot.value_ptr.* = @intCast(i);
        f.* = slot.value_ptr.*;
    }
    return repeats;
}

/// Baseline rows each table's cache holds when RAM headroom is tight.
pub const cache_rows: u64 = 1 << 20;
/// Expanded rows each table's cache holds when RAM headroom is generous (`4M` rows/table ≈ `2.28 GB` for 2 DSV4.1 tables).
pub const expanded_cache_rows: u64 = 4 << 20;
/// Conservative full-model resident floor used when billing Engram host memory from machine RAM alone (`200 GiB`),
/// ensuring 48–192 GiB Macs keep the baseline `1M` RowCache + disk scales while 256/512 GiB Macs enable upgrades.
pub const assumed_model_bill_bytes: u64 = 200 << 30;
/// Minimum RAM headroom above the model bill required to keep full `e8m0` scale tables resident in RAM.
pub const resident_scales_min_headroom: u64 = 24 << 30;
/// Minimum RAM headroom above the model bill required to expand `RowCache` from `1M` to `4M` rows/table.
pub const expanded_cache_min_headroom: u64 = 12 << 30;

/// Optional A/B environment overrides (`SUSHI_ENGRAM_RESIDENT_SCALES=0|1`, `SUSHI_ENGRAM_CACHE_ROWS=<n>[K|M]`).
pub const EnvOverrides = struct {
    resident_scales: ?bool = null,
    cache_rows: ?u64 = null,
};

/// Planned host memory for a model's Engram tables (RowCaches + optional RAM-resident e8m0 scale tables).
pub const HostPlan = struct {
    cache_rows_per_table: u64 = cache_rows,
    resident_scales: bool = false,
    row_cache_bytes: u64 = 0,
    scale_bytes: u64 = 0,

    pub fn totalBytes(self: HostPlan) u64 {
        return self.row_cache_bytes +| self.scale_bytes;
    }
};

/// Total host bytes of all e8m0 scale tables across `e`'s modules (0 for tables without scales).
pub fn scaleBytes(e: Geometry) u64 {
    const sdim: u64 = e.head_dim / 32;
    if (sdim == 0) return 0;
    var total: u64 = 0;
    for (e.rows[0..e.n]) |rows| total +|= rows *| sdim;
    return total;
}

pub fn parseEnvBool(raw: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(raw, "1") or std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "on") or std.ascii.eqlIgnoreCase(raw, "yes")) return true;
    if (std.ascii.eqlIgnoreCase(raw, "0") or std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "off") or std.ascii.eqlIgnoreCase(raw, "no")) return false;
    return null;
}

pub fn parseEnvRows(raw: []const u8) ?u64 {
    if (raw.len == 0) return null;
    var mult: u64 = 1;
    var digits = raw;
    const last = raw[raw.len - 1];
    if (last == 'k' or last == 'K') {
        mult = 1 << 10;
        digits = raw[0 .. raw.len - 1];
    } else if (last == 'm' or last == 'M') {
        mult = 1 << 20;
        digits = raw[0 .. raw.len - 1];
    }
    if (digits.len == 0) return null;
    const base = std.fmt.parseInt(u64, digits, 10) catch return null;
    const rows = std.math.mul(u64, base, mult) catch return null;
    if (rows < RowCache.WAYS) return null;
    return rows;
}

pub fn envOverrides() EnvOverrides {
    var out: EnvOverrides = .{};
    if (std.c.getenv("SUSHI_ENGRAM_RESIDENT_SCALES")) |p| {
        out.resident_scales = parseEnvBool(std.mem.sliceTo(p, 0));
    }
    if (std.c.getenv("SUSHI_ENGRAM_CACHE_ROWS")) |p| {
        out.cache_rows = parseEnvRows(std.mem.sliceTo(p, 0));
    }
    return out;
}

/// Estimated RAM headroom above a full Engram model's resident bill, derived from static total RAM so
/// pre-flight billing (`cacheBytes`) and post-load checks stay invariant across load phases.
pub fn defaultHeadroomBytes() u64 {
    return status.getTotalMemBytes() -| assumed_model_bill_bytes;
}

/// Pure headroom-gated host memory plan for `e` given `free_above_bill` bytes above the model bill and `env`.
/// Tables that fit entirely inside `RowCache` (`rows <= cache_rows`) never allocate a separate resident scale
/// buffer automatically (since `RowCache` already holds every row).
pub fn hostPlanWith(e: Geometry, free_above_bill: u64, env: EnvOverrides) HostPlan {
    if (e.n == 0) return .{};
    const sdim: u32 = e.head_dim / 32;
    const s_bytes = scaleBytes(e);
    var spills_base_cache = false;
    for (e.rows[0..e.n]) |rows| {
        if (rows > cache_rows) {
            spills_base_cache = true;
            break;
        }
    }
    const chosen_cache_rows: u64 = env.cache_rows orelse
        if (spills_base_cache and free_above_bill >= expanded_cache_min_headroom) expanded_cache_rows else cache_rows;

    var spills_chosen_cache = false;
    for (e.rows[0..e.n]) |rows| {
        if (rows > chosen_cache_rows) {
            spills_chosen_cache = true;
            break;
        }
    }
    const resident_scales: bool = if (sdim == 0 or s_bytes == 0)
        false
    else if (env.resident_scales) |forced|
        forced
    else
        spills_chosen_cache and free_above_bill >= resident_scales_min_headroom and
            free_above_bill >= s_bytes +| expanded_cache_min_headroom;

    var row_cache_bytes: u64 = 0;
    for (e.rows[0..e.n]) |rows| {
        row_cache_bytes +|= RowCache.bytesFor(@min(chosen_cache_rows, rows), e.head_dim, sdim);
    }
    return .{
        .cache_rows_per_table = chosen_cache_rows,
        .resident_scales = resident_scales,
        .row_cache_bytes = row_cache_bytes,
        .scale_bytes = if (resident_scales) s_bytes else 0,
    };
}

/// Pure headroom-gated host memory plan for `e` using current environment overrides.
pub fn hostPlanForHeadroom(e: Geometry, free_above_bill: u64) HostPlan {
    return hostPlanWith(e, free_above_bill, envOverrides());
}

/// Host memory plan for `e` on this machine (`defaultHeadroomBytes` + env overrides).
pub fn hostPlan(e: Geometry) HostPlan {
    return hostPlanWith(e, defaultHeadroomBytes(), envOverrides());
}

/// Load-time host plan: starts from `hostPlanWith` and conservatively downgrades unforced upgrades if
/// live free RAM (`live_avail`, 0 = unknown) is too tight, guaranteeing allocated bytes never exceed billed bytes.
pub fn hostPlanForLoadWith(e: Geometry, free_above_bill: u64, live_avail: u64, env: EnvOverrides) HostPlan {
    var plan = hostPlanWith(e, free_above_bill, env);
    if (live_avail == 0) return plan;
    const sdim: u32 = e.head_dim / 32;
    if (plan.resident_scales and env.resident_scales == null) {
        if (live_avail < plan.scale_bytes +| plan.row_cache_bytes +| (12 << 30)) {
            plan.resident_scales = false;
            plan.scale_bytes = 0;
        }
    }
    if (plan.cache_rows_per_table > cache_rows and env.cache_rows == null) {
        if (live_avail < plan.row_cache_bytes +| (8 << 30)) {
            plan.cache_rows_per_table = cache_rows;
            var rc_bytes: u64 = 0;
            for (e.rows[0..e.n]) |rows| {
                rc_bytes +|= RowCache.bytesFor(@min(cache_rows, rows), e.head_dim, sdim);
            }
            plan.row_cache_bytes = rc_bytes;
        }
    }
    return plan;
}

pub fn hostPlanForLoad(e: Geometry, live_avail: u64) HostPlan {
    return hostPlanForLoadWith(e, defaultHeadroomBytes(), live_avail, envOverrides());
}

/// Host bytes the row caches (and optional RAM-resident e8m0 scale tables) of `e`'s tables hold,
/// which a load bills beside the trunk.
pub fn cacheBytes(e: Geometry) u64 {
    return hostPlan(e).totalBytes();
}

/// Engram rows held in RAM by row id: 8-way set-associative, least recent out of a set. A frequent n-gram's row is
/// read from the shard once, not as a fresh SSD page each token. Shared by a table's readers (the forward and the
/// read-ahead thread). Row ids are already hashes, so a set is the id's residue.
pub const RowCache = struct {
    pub const WAYS = 8;
    const EMPTY = std.math.maxInt(u32);

    gpa: std.mem.Allocator,
    mu: std.Io.Mutex = .init,
    keys: []u32,
    ages: []u32,
    w: []u8,
    s: []u8,
    wl: u32,
    sl: u32,
    tick: u32 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    /// Host bytes a cache of `rows` rows holds.
    pub fn bytesFor(rows: u64, wl: u32, sl: u32) u64 {
        return rows / WAYS * WAYS * (wl + sl + 8);
    }

    pub fn init(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) !RowCache {
        const n: usize = @intCast(rows / WAYS * WAYS);
        if (n == 0) return error.EngramRowCacheEmpty;
        var self: RowCache = .{ .gpa = gpa, .keys = &.{}, .ages = &.{}, .w = &.{}, .s = &.{}, .wl = wl, .sl = sl };
        errdefer self.deinit();
        self.keys = try gpa.alloc(u32, n);
        @memset(self.keys, EMPTY);
        self.ages = try gpa.alloc(u32, n);
        @memset(self.ages, 0);
        self.w = try gpa.alloc(u8, n * wl);
        self.s = try gpa.alloc(u8, n * sl);
        return self;
    }

    pub fn create(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) !*RowCache {
        const self = try gpa.create(RowCache);
        errdefer gpa.destroy(self);
        self.* = try init(gpa, rows, wl, sl);
        return self;
    }

    pub fn destroy(self: *RowCache) void {
        const gpa = self.gpa;
        self.deinit();
        gpa.destroy(self);
    }

    pub fn deinit(self: *RowCache) void {
        self.gpa.free(self.keys);
        self.gpa.free(self.ages);
        self.gpa.free(self.w);
        self.gpa.free(self.s);
    }

    fn set(self: *const RowCache, id: u32) usize {
        return (id % (self.keys.len / WAYS)) * WAYS;
    }

    fn find(self: *const RowCache, id: u32) ?usize {
        if (id == EMPTY) return null;
        const base = self.set(id);
        for (self.keys[base..][0..WAYS], base..) |k, slot| if (k == id) return slot;
        return null;
    }

    fn bump(self: *RowCache, slot: usize) void {
        self.tick +%= 1;
        self.ages[slot] = self.tick;
    }

    /// Lock-held check for whether every row id in `ids` is currently cached (no mutation or stat updates).
    pub fn hasAll(self: *RowCache, ids: []const u32) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (ids) |id| if (self.find(id) == null) return false;
        return true;
    }

    /// Copies all rows of `ids` into `w` and `s` iff every id is resident in the cache; on any miss returns `false`
    /// with zero stat mutation so the caller can fall back to `Table.read` without double-counting.
    pub fn tryLookupAll(self: *RowCache, ids: []const u32, w: []u8, s: []u8) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (ids) |id| if (self.find(id) == null) return false;
        for (ids, 0..) |id, i| {
            const slot = self.find(id).?;
            self.bump(slot);
            @memcpy(w[i * self.wl ..][0..self.wl], self.w[slot * self.wl ..][0..self.wl]);
            @memcpy(s[i * self.sl ..][0..self.sl], self.s[slot * self.sl ..][0..self.sl]);
        }
        self.hits += ids.len;
        return true;
    }

    /// Copies each cached row of `ids` into its row of `w` and `s`; the positions of the others go to `missed`, whose
    /// count it returns.
    pub fn lookup(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        var k: usize = 0;
        for (ids, 0..) |id, i| {
            const slot = self.find(id) orelse {
                missed[k] = @intCast(i);
                k += 1;
                continue;
            };
            self.bump(slot);
            @memcpy(w[i * self.wl ..][0..self.wl], self.w[slot * self.wl ..][0..self.wl]);
            @memcpy(s[i * self.sl ..][0..self.sl], self.s[slot * self.sl ..][0..self.sl]);
        }
        self.hits += ids.len - k;
        self.misses += k;
        return k;
    }

    /// Keeps the rows just read (positions `missed` of `ids`), each in place of its set's least recent row.
    pub fn insert(self: *RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (missed) |i| {
            const id = ids[i];
            if (id == EMPTY or self.find(id) != null) continue;
            const base = self.set(id);
            var slot = base;
            // Ages wrap with the tick: the oldest is the one furthest behind it.
            for (base..base + WAYS) |j| {
                if (self.keys[j] == EMPTY) {
                    slot = j;
                    break;
                }
                if (self.tick -% self.ages[j] > self.tick -% self.ages[slot]) slot = j;
            }
            self.keys[slot] = id;
            self.bump(slot);
            @memcpy(self.w[slot * self.wl ..][0..self.wl], w[i * self.wl ..][0..self.wl]);
            @memcpy(self.s[slot * self.sl ..][0..self.sl], s[i * self.sl ..][0..self.sl]);
        }
    }
};

/// Default slow-read diagnostic heartbeat interval in `Prefetch.take`.
pub const default_heartbeat_ns: u64 = 5 * std.time.ns_per_s;
/// Default bounded wait deadline in `Prefetch.take` / `Prefetch.finish` before quarantining a wedged worker.
pub const default_timeout_ns: u64 = 30 * std.time.ns_per_s;

fn awakeNowNs(io: std.Io) u64 {
    const ns: i96 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

fn elapsedSince(io: std.Io, start: std.Io.Timestamp) u64 {
    const ns: i96 = start.untilNow(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

const DiagSnap = struct {
    layer: u32,
    offset: u64,
    len: u32,
    elapsed_ms: u64,
    in_flight: u32,
};

/// Relaxed-atomic in-flight `pread` metadata per worker slot (cache-line isolated; zero hot-path locks,
/// allocations, or shared atomic RMWs).
const InFlightDiag = struct {
    const Slot = struct {
        active: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
        layer: std.atomic.Value(u32) = .init(0),
        offset: std.atomic.Value(u64) = .init(0),
        len: std.atomic.Value(u32) = .init(0),
        start_ns: std.atomic.Value(u64) = .init(0),
    };

    slots: [PAR_THREADS_MAX]Slot = @splat(.{}),

    fn beginBatch(self: *InFlightDiag, slot_idx: usize, layer: usize) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        const io = std.Io.Threaded.global_single_threaded.io();
        slot.layer.store(@intCast(layer), .monotonic);
        slot.offset.store(0, .monotonic);
        slot.len.store(0, .monotonic);
        slot.start_ns.store(awakeNowNs(io), .monotonic);
        slot.active.store(true, .release);
    }

    fn trackOp(self: *InFlightDiag, slot_idx: usize, off: u64, len: usize, refresh_clock: bool) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        slot.offset.store(off, .monotonic);
        slot.len.store(@intCast(@min(len, std.math.maxInt(u32))), .monotonic);
        if (refresh_clock) {
            const io = std.Io.Threaded.global_single_threaded.io();
            slot.start_ns.store(awakeNowNs(io), .monotonic);
        }
    }

    fn end(self: *InFlightDiag, slot_idx: usize) void {
        self.slots[slot_idx % PAR_THREADS_MAX].active.store(false, .release);
    }

    fn snapshot(self: *const InFlightDiag, fallback_layer: usize, wait_elapsed_ns: u64, for_timeout: bool) DiagSnap {
        const io = std.Io.Threaded.global_single_threaded.io();
        const now_ns = awakeNowNs(io);
        var active_count: u32 = 0;
        var best: ?DiagSnap = null;
        var best_start: u64 = std.math.maxInt(u64);
        for (&self.slots) |*slot| {
            if (!slot.active.load(.acquire)) continue;
            active_count += 1;
            const s_start = slot.start_ns.load(.monotonic);
            const s_layer = slot.layer.load(.monotonic);
            const s_off = slot.offset.load(.monotonic);
            const s_len = slot.len.load(.monotonic);
            if (!slot.active.load(.acquire)) continue;
            if (s_start < best_start) {
                best_start = s_start;
                const age_ns = now_ns -| s_start;
                const report_ns = if (for_timeout) @max(age_ns, wait_elapsed_ns) else age_ns;
                best = .{
                    .layer = s_layer,
                    .offset = s_off,
                    .len = s_len,
                    .elapsed_ms = report_ns / std.time.ns_per_ms,
                    .in_flight = 0,
                };
            }
        }
        if (best) |*b| {
            b.in_flight = @max(active_count, 1);
            return b.*;
        }
        return .{
            .layer = @intCast(fallback_layer),
            .offset = 0,
            .len = 0,
            .elapsed_ms = wait_elapsed_ns / std.time.ns_per_ms,
            .in_flight = active_count,
        };
    }
};

/// Ref-counted worker group behind `ReadPool`. Swapped out on timeout so a Darwin kernel-blocked
/// `pread` can be quarantined without wedging callers, `Prefetch.finish`, or `ReadPool.destroy`.
const PoolCore = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    quarantined: std.atomic.Value(bool) = .init(false),

    pf_mu: std.Io.Mutex = .init,
    pf_cv: std.Io.Condition = .init,
    pf_done_cv: std.Io.Condition = .init,
    pf_head: ?*Prefetch = null,
    pf_tail: ?*Prefetch = null,
    pf_stop: bool = false,
    pf_thread: ?std.Thread = null,

    part_mu: std.Io.Mutex = .init,
    part_cv: std.Io.Condition = .init,
    part_done_cv: std.Io.Condition = .init,
    batch: ?*PartBatch = null,
    batch_seq: u64 = 0,
    part_busy: bool = false,
    part_stop: bool = false,
    workers: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null),
    n_workers: usize = 0,
    /// Tests: total worker entries into batches on this core (asserts exact-count wakeups).
    workers_entered_for_test: std.atomic.Value(u64) = .init(0),

    const PartBatch = struct {
        job: *Table.Job,
        start: usize,
        end: usize,
        parts: usize,
        next_part: std.atomic.Value(usize) = .init(1),
        wake_budget: usize = 0,
        active_workers: usize = 0,
    };

    fn create(gpa: std.mem.Allocator) !*PoolCore {
        const self = try gpa.create(PoolCore);
        errdefer gpa.destroy(self);
        // 1 ref for `ReadPool`, 1 ref for `pf_thread`.
        self.* = .{ .gpa = gpa, .refs = .init(2) };
        self.pf_thread = try std.Thread.spawn(.{}, pfWorkerMain, .{self});
        return self;
    }

    fn retain(self: *PoolCore) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    fn release(self: *PoolCore) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            const was_quarantined = self.quarantined.load(.acquire);
            gpa.destroy(self);
            if (comptime builtin.is_test) if (test_hooks.on_core_destroyed) |cb| cb(was_quarantined);
        }
    }

    /// Caller holds `self.pf_mu`. Marks every queued (not-yet-started) prefetch ended and detaches the list.
    fn drainQueueLocked(self: *PoolCore) ?*Prefetch {
        const head = self.pf_head;
        self.pf_head = null;
        self.pf_tail = null;
        var cur = head;
        while (cur) |node| : (cur = node.next) node.markEnded();
        return head;
    }

    fn releaseDrained(head: ?*Prefetch) void {
        var cur = head;
        while (cur) |node| {
            const next = node.next;
            node.next = null;
            node.release();
            cur = next;
        }
    }

    fn shutdownAndJoin(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var drained: ?*Prefetch = null;
        const pf_t: ?std.Thread = blk: {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            const t = self.pf_thread;
            self.pf_thread = null;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
            break :blk t;
        };
        releaseDrained(drained);
        if (pf_t) |t| t.join();

        var to_join: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null);
        const n: usize = blk: {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            self.part_stop = true;
            to_join = self.workers;
            self.workers = @splat(null);
            self.part_cv.broadcast(io);
            self.part_done_cv.broadcast(io);
            break :blk self.n_workers;
        };
        for (to_join[0..n]) |w| if (w) |t| t.join();
        self.release();
    }

    fn detachAndShutdown(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.quarantined.store(true, .release);
        var drained: ?*Prefetch = null;
        const pf_t: ?std.Thread = blk: {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            const t = self.pf_thread;
            self.pf_thread = null;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
            break :blk t;
        };
        releaseDrained(drained);
        if (pf_t) |t| t.detach();

        var to_detach: [PAR_THREADS_MAX - 1]?std.Thread = @splat(null);
        const n: usize = blk: {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            self.part_stop = true;
            to_detach = self.workers;
            self.workers = @splat(null);
            self.part_cv.broadcast(io);
            self.part_done_cv.broadcast(io);
            break :blk self.n_workers;
        };
        for (to_detach[0..n]) |w| if (w) |t| t.detach();
        self.release();
    }

    fn submitPrefetch(self: *PoolCore, pf: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.pf_mu.lockUncancelable(io);
        if (self.pf_stop) {
            self.pf_mu.unlock(io);
            pf.markEnded();
            return;
        }
        pf.retain();
        self.retain();
        pf.core = self;
        pf.next = null;
        if (self.pf_tail) |t| t.next = pf else self.pf_head = pf;
        self.pf_tail = pf;
        self.pf_cv.signal(io);
        self.pf_mu.unlock(io);
    }

    /// Cancels `pf` if still queued or waits up to `timeout_ns` for it to end. Returns `false` on timeout.
    fn cancelOrWaitPrefetch(self: *PoolCore, pf: *Prefetch, timeout_ns: u64) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.requestStop();
        self.pf_mu.lockUncancelable(io);
        var prev: ?*Prefetch = null;
        var cur = self.pf_head;
        while (cur) |node| : ({
            prev = node;
            cur = node.next;
        }) {
            if (node == pf) {
                if (prev) |p| p.next = node.next else self.pf_head = node.next;
                if (self.pf_tail == node) self.pf_tail = prev;
                node.next = null;
                pf.markEnded();
                self.pf_mu.unlock(io);
                pf.release();
                return true;
            }
        }
        const start = std.Io.Timestamp.now(io, .awake);
        while (!pf.ended.load(.acquire)) {
            const elapsed_ns = elapsedSince(io, start);
            if (elapsed_ns >= timeout_ns) {
                self.pf_mu.unlock(io);
                return false;
            }
            const left = timeout_ns - elapsed_ns;
            self.pf_done_cv.waitTimeout(io, &self.pf_mu, .{ .duration = .{
                .raw = .fromNanoseconds(@intCast(left)),
                .clock = .awake,
            } }) catch {};
        }
        self.pf_mu.unlock(io);
        return true;
    }

    fn pfWorkerMain(self: *PoolCore) void {
        defer self.release();
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.pf_mu.lockUncancelable(io);
            while (self.pf_head == null and !self.pf_stop) self.pf_cv.wait(io, &self.pf_mu) catch {};
            if (self.pf_stop) {
                const drained = self.drainQueueLocked();
                self.pf_done_cv.broadcast(io);
                self.pf_mu.unlock(io);
                releaseDrained(drained);
                return;
            }
            const pf = self.pf_head.?;
            self.pf_head = pf.next;
            if (self.pf_head == null) self.pf_tail = null;
            pf.next = null;
            self.pf_mu.unlock(io);

            pf.runBody(self);

            self.pf_mu.lockUncancelable(io);
            pf.markEnded();
            self.pf_done_cv.broadcast(io);
            self.pf_mu.unlock(io);

            pf.release();
        }
    }

    fn runRange(self: *PoolCore, job: *Table.Job, start: usize, end: usize, parts: usize) bool {
        if (parts == 0) return true;
        if (job.isStopped()) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        var batch: PartBatch = .{ .job = job, .start = start, .end = end, .parts = parts };
        var fallback_inline = false;
        {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            while (self.part_busy and !self.part_stop and !job.isStopped()) {
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
            if (job.isStopped()) return false;
            if (self.part_stop) {
                fallback_inline = true;
            } else {
                const want_workers = @min(parts -| 1, self.workers.len);
                while (self.n_workers < want_workers) : (self.n_workers += 1) {
                    const slot_idx = self.n_workers + 1;
                    self.retain();
                    self.workers[self.n_workers] = std.Thread.spawn(.{}, partWorkerMain, .{ self, slot_idx }) catch {
                        self.release();
                        break;
                    };
                }
                const wake_n = @min(want_workers, self.n_workers);
                batch.wake_budget = wake_n;
                self.batch = &batch;
                self.batch_seq +%= 1;
                self.part_busy = true;
                for (0..wake_n) |_| self.part_cv.signal(io);
            }
        }
        if (fallback_inline) {
            var ok = true;
            for (0..parts) |k| {
                if (job.isStopped()) return false;
                const b = partBounds(start, end, k, parts);
                ok = job.run(b.lo, b.hi, parts, 0) and ok;
            }
            return ok and !job.bad.load(.acquire) and !job.isStopped();
        }
        const b0 = partBounds(start, end, 0, parts);
        var failed = !job.run(b0.lo, b0.hi, parts, 0);
        while (!job.isStopped()) {
            const k = batch.next_part.fetchAdd(1, .monotonic);
            if (k >= parts) break;
            const bk = partBounds(start, end, k, parts);
            if (!job.run(bk.lo, bk.hi, parts, 0)) failed = true;
        }
        self.part_mu.lockUncancelable(io);
        if (self.batch == &batch) self.batch = null;
        while (batch.active_workers > 0) self.part_done_cv.wait(io, &self.part_mu) catch {};
        self.part_busy = false;
        self.part_done_cv.broadcast(io);
        self.part_mu.unlock(io);
        return !failed and !job.bad.load(.acquire) and !job.isStopped();
    }

    fn partWorkerMain(self: *PoolCore, slot_idx: usize) void {
        defer self.release();
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen_seq: u64 = 0;
        while (true) {
            self.part_mu.lockUncancelable(io);
            while (!self.part_stop and (self.batch == null or self.batch_seq == seen_seq or self.batch.?.wake_budget == 0)) {
                self.part_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.part_stop) {
                self.part_mu.unlock(io);
                return;
            }
            seen_seq = self.batch_seq;
            const b = self.batch.?;
            b.wake_budget -= 1;
            b.active_workers += 1;
            if (comptime builtin.is_test) _ = self.workers_entered_for_test.fetchAdd(1, .monotonic);
            self.part_mu.unlock(io);

            while (!b.job.isStopped()) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                const bk = partBounds(b.start, b.end, k, b.parts);
                _ = b.job.run(bk.lo, bk.hi, b.parts, slot_idx);
            }

            self.part_mu.lockUncancelable(io);
            b.active_workers -= 1;
            if (b.active_workers == 0) self.part_done_cv.broadcast(io);
            self.part_mu.unlock(io);
        }
    }
};

/// Persistent worker pool handle for Engram prefetch and multi-part shard preads.
/// Holds a swappable ref-counted `PoolCore` so callers keep a stable `*ReadPool` even across quarantine.
pub const ReadPool = struct {
    gpa: std.mem.Allocator,
    core_mu: std.Io.Mutex = .init,
    core: ?*PoolCore = null,
    destroyed: bool = false,
    heartbeat_ns: u64 = default_heartbeat_ns,
    timeout_ns: u64 = default_timeout_ns,

    pub fn create(gpa: std.mem.Allocator) !*ReadPool {
        const self = try gpa.create(ReadPool);
        errdefer gpa.destroy(self);
        const core = try PoolCore.create(gpa);
        self.* = .{ .gpa = gpa, .core = core };
        return self;
    }

    pub fn destroy(self: *ReadPool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const cur: ?*PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            self.destroyed = true;
            const c = self.core;
            self.core = null;
            break :blk c;
        };
        if (cur) |c| c.shutdownAndJoin();
        self.gpa.destroy(self);
    }

    /// Quarantines `expected` if it is still the active core, swapping in a fresh core (or `null` on spawn error).
    fn quarantine(self: *ReadPool, expected: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var to_detach: ?*PoolCore = null;
        {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (!self.destroyed and self.core == expected) {
                to_detach = expected;
                self.core = PoolCore.create(self.gpa) catch null;
            }
        }
        if (to_detach) |old| {
            if (comptime builtin.is_test) if (test_hooks.on_quarantine) |cb| cb();
            old.detachAndShutdown();
        }
    }

    /// Submits `pf` to the active core; returns `false` if no core could be spawned (caller falls back to standalone).
    fn submitPrefetch(self: *ReadPool, pf: *Prefetch) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const core: *PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (self.destroyed) {
                pf.markEnded();
                return true;
            }
            if (self.core == null) self.core = PoolCore.create(self.gpa) catch null;
            const c = self.core orelse return false;
            c.retain();
            break :blk c;
        };
        defer core.release();
        pf.pool = self;
        core.submitPrefetch(pf);
        return true;
    }

    fn runRangeIfActive(self: *ReadPool, job: *Table.Job, start: usize, end: usize, parts: usize) ?bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const core: *PoolCore = blk: {
            self.core_mu.lockUncancelable(io);
            defer self.core_mu.unlock(io);
            if (self.destroyed) return null;
            const c = self.core orelse return null;
            c.retain();
            break :blk c;
        };
        defer core.release();
        return core.runRange(job, start, end, parts);
    }

    fn runRange(self: *ReadPool, job: *Table.Job, start: usize, end: usize, parts: usize) bool {
        if (parts == 0) return true;
        if (self.runRangeIfActive(job, start, end, parts)) |ok| return ok;
        var ok = true;
        for (0..parts) |k| {
            const b = partBounds(start, end, k, parts);
            ok = job.run(b.lo, b.hi, parts, 0) and ok;
        }
        return ok and !job.bad.load(.acquire);
    }
};

/// Engram rows read ahead on a thread of its own: per grid (a run of `len` tokens from position `at`),
/// layer by layer and span by span, the order the forward asks for them, so the SSD reads hide behind
/// the GPU work of the spans, layers and chunks before.
pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    tables: []const *const Table,
    grids: []Grid,
    span: usize,
    nc: usize,
    /// Reference count: 1 for caller (`finish`), +1 for worker while scheduled/running.
    refs: std.atomic.Value(u32) = .init(1),
    stop: std.atomic.Value(bool) = .init(false),
    /// Set once the thread has read every grid (or was stopped).
    ended: std.atomic.Value(bool) = .init(false),
    /// Set once `take` or `finish` timed out and quarantined/detached the worker.
    abandoned: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    pool: ?*ReadPool = null,
    core: ?*PoolCore = null,
    next: ?*Prefetch = null,
    item_mu: std.Io.Mutex = .init,
    item_cv: std.Io.Condition = .init,
    /// Serializes non-blocking `Table`/`RowCache` dereferences against `requestStop` so a timed-out worker
    /// never touches caller-owned tables or row caches after `take`/`finish` returns.
    table_mu: std.Io.Mutex = .init,
    diag: InFlightDiag = .{},
    heartbeat_ns: u64 = default_heartbeat_ns,
    timeout_ns: u64 = default_timeout_ns,

    /// Tests: total `Prefetch.startWithPool` jobs started in this process.
    pub var starts_for_test: std.atomic.Value(u64) = .init(0);

    /// `ids` is `[len][tables.len][nc]` row ids (`Hash.rows`).
    pub const Spec = struct { at: usize, len: usize, ids: []const u32 };

    const Grid = struct {
        at: usize,
        len: usize,
        ids: []u32,
        items: []Item,
    };
    const Item = struct {
        raw: ?Table.Raw = null,
        state: std.atomic.Value(u8) = .init(pending),
    };
    const pending = 0;
    const done = 1;
    const failed = 2;

    /// Reads `specs` in order. Copies what it is given; the returned value must not move (the thread holds it).
    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startWithPool(null, gpa, tables, specs, nc, span);
    }

    /// Reads `specs` in order on `pool`'s persistent worker thread when non-null, else spawns a dedicated thread.
    pub fn startWithPool(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        std.debug.assert(!mlx.engine.dryOn());
        if (tables.len == 0 or span == 0) return error.EngramRead;
        for (specs) |sp| {
            const toks_layers = @mulWithOverflow(sp.len, tables.len);
            if (toks_layers[1] != 0) return error.EngramRead;
            const need_ids = @mulWithOverflow(toks_layers[0], nc);
            if (need_ids[1] != 0 or sp.ids.len < need_ids[0]) return error.EngramRead;
            const n_spans = std.math.divCeil(usize, sp.len, span) catch return error.EngramRead;
            if (@mulWithOverflow(tables.len, n_spans)[1] != 0) return error.EngramRead;
        }
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const own_tables = try gpa.dupe(*const Table, tables);
        errdefer gpa.free(own_tables);
        const grids = try gpa.alloc(Grid, specs.len);
        var made: usize = 0;
        errdefer {
            for (grids[0..made]) |g| freeGrid(gpa, g);
            gpa.free(grids);
        }
        for (specs, grids) |sp, *g| {
            const ids = try gpa.dupe(u32, sp.ids);
            errdefer gpa.free(ids);
            const n_spans = std.math.divCeil(usize, sp.len, span) catch unreachable;
            const items = try gpa.alloc(Item, tables.len * n_spans);
            @memset(items, .{});
            g.* = .{ .at = sp.at, .len = sp.len, .ids = ids, .items = items };
            made += 1;
        }
        self.* = .{
            .gpa = gpa,
            .tables = own_tables,
            .grids = grids,
            .span = span,
            .nc = nc,
            .refs = .init(1),
            .heartbeat_ns = if (pool) |p| p.heartbeat_ns else default_heartbeat_ns,
            .timeout_ns = if (pool) |p| p.timeout_ns else default_timeout_ns,
        };
        if (comptime builtin.is_test) _ = starts_for_test.fetchAdd(1, .monotonic);
        if (pool) |p| {
            if (p.submitPrefetch(self)) return self;
        }
        self.retain();
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch |err| {
            _ = self.refs.fetchSub(1, .monotonic);
            return err;
        };
        return self;
    }

    fn retain(self: *Prefetch) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    fn release(self: *Prefetch) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) self.destroy();
    }

    fn destroy(self: *Prefetch) void {
        const gpa = self.gpa;
        const core = self.core;
        for (self.grids) |g| freeGrid(gpa, g);
        gpa.free(self.grids);
        gpa.free(self.tables);
        gpa.destroy(self);
        if (comptime builtin.is_test) if (test_hooks.on_prefetch_destroyed) |cb| cb();
        if (core) |c| c.release();
    }

    fn freeGrid(gpa: std.mem.Allocator, g: Grid) void {
        for (g.items) |*item| if (item.raw) |r| r.deinit(gpa);
        gpa.free(g.items);
        gpa.free(g.ids);
    }

    fn requestStop(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.table_mu.lockUncancelable(io);
        self.stop.store(true, .release);
        self.table_mu.unlock(io);
    }

    fn markEnded(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.item_mu.lockUncancelable(io);
        self.ended.store(true, .release);
        self.item_cv.broadcast(io);
        self.item_mu.unlock(io);
    }

    fn run(self: *Prefetch) void {
        defer self.release();
        defer self.markEnded();
        self.runBody(null);
    }

    fn runBody(self: *Prefetch, core: ?*PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        for (self.grids) |*g| {
            const n_spans = g.items.len / self.tables.len;
            for (self.tables, 0..) |table, layer| for (0..n_spans) |k| {
                if (self.stop.load(.acquire)) return;
                const item = &g.items[layer * n_spans + k];
                const raw = self.readSpan(core, g, table, layer, k) catch null;
                self.item_mu.lockUncancelable(io);
                if (self.stop.load(.acquire)) {
                    self.item_mu.unlock(io);
                    if (raw) |r| r.deinit(self.gpa);
                    return;
                }
                item.raw = raw;
                item.state.store(if (raw != null) done else failed, .release);
                self.item_cv.broadcast(io);
                self.item_mu.unlock(io);
            };
        }
    }

    fn readSpan(self: *Prefetch, core: ?*PoolCore, g: *const Grid, table: *const Table, layer: usize, k: usize) !Table.Raw {
        const lo = k * self.span;
        const hi = @min(g.len, lo + self.span);
        const mine = try self.gpa.alloc(u32, (hi - lo) * self.nc);
        defer self.gpa.free(mine);
        for (lo..hi) |t| @memcpy(mine[(t - lo) * self.nc ..][0..self.nc], g.ids[(t * self.tables.len + layer) * self.nc ..][0..self.nc]);
        return table.readWithCtx(self.gpa, mine, .{
            .core = core,
            .stop = &self.stop,
            .table_mu = &self.table_mu,
            .diag = &self.diag,
            .layer = layer,
        });
    }

    /// Does a grid start at `at` and cover `len` tokens?
    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        for (self.grids) |g| if (g.at == at and g.len >= len) return true;
        return false;
    }

    /// Does a grid start at `at` with `ids` (row ids, `Spec.ids`' layout) as its first tokens' rows? Row ids decide what
    /// the reads hold, so a grid that matches serves exactly the rows a fresh read of `ids` would.
    pub fn matches(self: *const Prefetch, at: usize, ids: []const u32) bool {
        for (self.grids) |g| if (g.at == at and g.ids.len >= ids.len and std.mem.eql(u32, g.ids[0..ids.len], ids)) return true;
        return false;
    }

    /// Has the thread read everything it was given?
    pub fn finished(self: *const Prefetch) bool {
        return self.ended.load(.acquire);
    }

    fn emitSlowReadWarning(snap: DiagSnap) void {
        if (comptime builtin.is_test) if (test_hooks.on_slow_read) |cb| cb(snap);
        log.warn("[engram] slow read: layer={d} offset={d} len={d} elapsed_ms={d} in_flight={d}\n", .{
            snap.layer, snap.offset, snap.len, snap.elapsed_ms, snap.in_flight,
        });
    }

    fn abandon(self: *Prefetch, snap: DiagSnap, from_finish: bool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        if (self.abandoned.swap(true, .acq_rel)) return;
        self.requestStop();

        const detached_thread: ?std.Thread = blk: {
            self.item_mu.lockUncancelable(io);
            defer self.item_mu.unlock(io);
            const th = self.thread;
            self.thread = null;
            self.item_cv.broadcast(io);
            break :blk th;
        };

        const pool = self.pool;
        self.pool = null;
        const core = self.core;

        if (comptime builtin.is_test) if (test_hooks.on_timeout) |cb| cb(snap);
        if (pool != null and core != null) {
            if (from_finish) {
                log.warn("[engram] prefetch finish timed out after {d} ms (layer={d}, offset={d}, len={d}) — quarantining prefetch pool\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            } else {
                log.warn("[engram] read timed out after {d} ms (layer={d}, offset={d}, len={d}) — quarantining prefetch pool\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            }
            pool.?.quarantine(core.?);
        } else {
            if (from_finish) {
                log.warn("[engram] prefetch finish timed out after {d} ms (layer={d}, offset={d}, len={d}) — detaching prefetch thread\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            } else {
                log.warn("[engram] read timed out after {d} ms (layer={d}, offset={d}, len={d}) — detaching prefetch thread\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            }
            if (detached_thread) |th| th.detach();
        }
    }

    /// The rows of `layer`'s span `k` of the grid at `at`, once read (the caller frees them).
    /// Waits in diagnostic heartbeat slices up to `timeout_ns`; on deadline expiry quarantines/detaches
    /// the wedged worker and returns `error.EngramReadTimeout`.
    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        if (self.abandoned.load(.acquire)) return error.EngramReadTimeout;
        for (self.grids) |*g| if (g.at == at) {
            const n_spans = g.items.len / self.tables.len;
            if (layer >= self.tables.len or k >= n_spans) return error.EngramRead;
            const item = &g.items[layer * n_spans + k];
            if (item.state.load(.acquire) == done) {
                const raw = item.raw orelse return error.EngramRead;
                item.raw = null;
                return raw;
            }
            if (item.state.load(.acquire) == pending and !self.ended.load(.acquire)) {
                const io = std.Io.Threaded.global_single_threaded.io();
                const wait_start = std.Io.Timestamp.now(io, .awake);
                const timeout_ns = self.timeout_ns;
                const hb_ns = if (self.heartbeat_ns == 0) timeout_ns else @min(self.heartbeat_ns, timeout_ns);
                var next_hb_ns: u64 = hb_ns;

                self.item_mu.lockUncancelable(io);
                while (item.state.load(.acquire) == pending and !self.ended.load(.acquire) and !self.abandoned.load(.acquire)) {
                    const elapsed_ns = elapsedSince(io, wait_start);
                    if (elapsed_ns >= timeout_ns) {
                        const snap = self.diag.snapshot(layer, elapsed_ns, true);
                        self.item_mu.unlock(io);
                        self.abandon(snap, false);
                        return error.EngramReadTimeout;
                    }
                    if (hb_ns > 0 and hb_ns < timeout_ns and elapsed_ns >= next_hb_ns) {
                        const snap = self.diag.snapshot(layer, elapsed_ns, false);
                        next_hb_ns = (elapsed_ns / hb_ns + 1) * hb_ns;
                        self.item_mu.unlock(io);
                        emitSlowReadWarning(snap);
                        self.item_mu.lockUncancelable(io);
                        continue;
                    }
                    const target_ns = if (hb_ns > 0 and hb_ns < timeout_ns) @min(timeout_ns, next_hb_ns) else timeout_ns;
                    const slice_ns = target_ns -| elapsed_ns;
                    if (slice_ns == 0) continue;
                    self.item_cv.waitTimeout(io, &self.item_mu, .{ .duration = .{
                        .raw = .fromNanoseconds(@intCast(slice_ns)),
                        .clock = .awake,
                    } }) catch {};
                }
                const was_abandoned = self.abandoned.load(.acquire);
                const st = item.state.load(.acquire);
                const raw_opt = if (!was_abandoned and st == done) blk: {
                    const r = item.raw;
                    item.raw = null;
                    break :blk r;
                } else null;
                self.item_mu.unlock(io);
                if (was_abandoned) return error.EngramReadTimeout;
                if (st != done) return error.EngramRead;
                return raw_opt orelse error.EngramRead;
            }
            if (self.abandoned.load(.acquire)) return error.EngramReadTimeout;
            if (item.state.load(.acquire) != done) return error.EngramRead;
            const raw = item.raw orelse return error.EngramRead;
            item.raw = null;
            return raw;
        };
        return error.EngramRead;
    }

    fn cancelOrWaitStandalone(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.requestStop();
        const wait_start = std.Io.Timestamp.now(io, .awake);
        var joined_thread: ?std.Thread = null;
        var timed_out = false;
        self.item_mu.lockUncancelable(io);
        while (!self.ended.load(.acquire) and !self.abandoned.load(.acquire)) {
            const elapsed_ns = elapsedSince(io, wait_start);
            if (elapsed_ns >= self.timeout_ns) {
                timed_out = true;
                break;
            }
            const left = self.timeout_ns - elapsed_ns;
            self.item_cv.waitTimeout(io, &self.item_mu, .{ .duration = .{
                .raw = .fromNanoseconds(@intCast(left)),
                .clock = .awake,
            } }) catch {};
        }
        if (!timed_out and !self.abandoned.load(.acquire)) {
            joined_thread = self.thread;
            self.thread = null;
        }
        self.item_mu.unlock(io);
        if (timed_out) {
            const snap = self.diag.snapshot(0, elapsedSince(io, wait_start), true);
            self.abandon(snap, true);
        } else if (joined_thread) |th| {
            th.join();
        }
    }

    /// Stops the thread and drops the caller's reference; returns immediately if already abandoned.
    pub fn finish(self: *Prefetch) void {
        if (!self.abandoned.load(.acquire)) {
            if (self.core) |core| {
                if (!core.cancelOrWaitPrefetch(self, self.timeout_ns)) {
                    const snap = self.diag.snapshot(0, self.timeout_ns, true);
                    self.abandon(snap, true);
                }
            } else {
                const io = std.Io.Threaded.global_single_threaded.io();
                self.item_mu.lockUncancelable(io);
                const has_thread = self.thread != null;
                self.item_mu.unlock(io);
                if (has_thread) self.cancelOrWaitStandalone();
            }
        }
        self.release();
    }
};

const WIDE_READ_ROWS = 4096;
const PAR_ROWS_PER_THREAD = 16;
const PAR_THREADS_MAX = 64;
const DEFAULT_PAR_THREADS = 64;
var cached_par_threads: std.atomic.Value(u8) = .init(0);
/// Tests only: override `maxParThreads()` without mutating process environment.
var par_threads_override: ?usize = null;
threadlocal var peak_readers_for_test: usize = 0;
/// Rows below which a narrow read issues `F_RDADVISE` async read-ahead; batches at or above
/// `ADVISE_BELOW` (`16+` parallel threads) already saturate NVMe via parallel `pread`s without
/// burning kernel CPU in `fcntl`. Keeping `ADVISE_BELOW = 256` ensures 3..15-thread decode verify
/// batches (48..255 misses) still pipeline async NVMe reads instead of serializing 16+ `pread`s/thread.
const ADVISE_BELOW = 256;

fn partBounds(start: usize, end: usize, k: usize, parts: usize) struct { lo: usize, hi: usize } {
    const total = end - start;
    const base = total / parts;
    const rem = total % parts;
    const lo = start + k * base + @min(k, rem);
    const hi = lo + base + @intFromBool(k < rem);
    return .{ .lo = lo, .hi = hi };
}

pub fn parseParThreads(raw: []const u8) ?usize {
    const n = std.fmt.parseInt(usize, raw, 10) catch return null;
    if (n == 0) return null;
    return std.math.clamp(n, 1, PAR_THREADS_MAX);
}

/// Active thread cap for multi-part Engram reads (`SUSHI_ENGRAM_THREADS` clamped `1..64`, default `64`).
pub fn maxParThreads() usize {
    if (comptime builtin.is_test) {
        if (par_threads_override) |v| return std.math.clamp(v, 1, PAR_THREADS_MAX);
    }
    const cached = cached_par_threads.load(.monotonic);
    if (cached != 0) return cached;
    const val: usize = if (std.c.getenv("SUSHI_ENGRAM_THREADS")) |p|
        parseParThreads(std.mem.sliceTo(p, 0)) orelse DEFAULT_PAR_THREADS
    else
        DEFAULT_PAR_THREADS;
    cached_par_threads.store(@intCast(val), .monotonic);
    return val;
}

/// Threads a read of `n` rows takes, this one included: one per 16 rows, up to `maxParThreads()`.
fn readParts(n: usize) usize {
    return std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, maxParThreads());
}

const TestHooks = struct {
    pread_fn: ?*const fn (fd: c_int, dst: []u8, off: u64) bool = null,
    on_slow_read: ?*const fn (ev: DiagSnap) void = null,
    on_timeout: ?*const fn (ev: DiagSnap) void = null,
    on_quarantine: ?*const fn () void = null,
    on_prefetch_destroyed: ?*const fn () void = null,
    on_core_destroyed: ?*const fn (was_quarantined: bool) void = null,
};
var test_hooks: TestHooks = .{};

fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    if (comptime builtin.is_test) {
        if (test_hooks.pread_fn) |hook| return hook(fd, dst, off);
    }
    expert_io.readExact(fd, dst, off) catch return false;
    return true;
}

/// macOS `struct radvisory`.
const Radvisory = extern struct { ra_offset: i64, ra_count: c_int };

pub fn rdadvise(fd: c_int, off: u64, len: usize) void {
    var ra: Radvisory = .{ .ra_offset = @intCast(off), .ra_count = @intCast(len) };
    _ = std.c.fcntl(fd, std.c.F.RDADVISE, &ra);
}

const testing = std.testing;

const layer1: Table.Names = .{ .weight = "layers.1.engram.embed.weight", .scale = "layers.1.engram.embed.scale" };
const layer3: Table.Names = .{ .weight = "layers.3.engram.embed.weight", .scale = "layers.3.engram.embed.scale" };

/// A shard holding layer 1's table: 4 rows of head_dim 64 as raw e4m3 codes (1.0) with row r's first
/// scale 2^r and its second 0.5.
fn writeFp8Fixture(io: std.Io, dir: std.Io.Dir, indexed: bool) !void {
    const hdr = "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,64],\"data_offsets\":[0,256]}," ++
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,2],\"data_offsets\":[256,264]}}";
    var shard: [8 + hdr.len + 264]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    @memset(data[0..256], 0x38); // e4m3 1.0
    for (0..4) |r| {
        data[256 + 2 * r] = @intCast(127 + r); // 2^r for the first 32 columns
        data[256 + 2 * r + 1] = 126; // 0.5 for the rest
    }
    try dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
    if (indexed) try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{" ++
        "\"layers.1.engram.embed.weight\":\"model-00002-of-00002.safetensors\"," ++
        "\"layers.1.engram.embed.scale\":\"model-00002-of-00002.safetensors\"}}" });
}

test "engram: the table is found by the index, or by the headers when there is none, and dequantizes as mxfp8" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]bool{ true, false }) |indexed| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        try writeFp8Fixture(io, td.dir, indexed);
        var buf: [512]u8 = undefined;
        var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
        defer t.close();
        const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_array_eval(rows));
        const v = mlx.mlx_array_data_float32(rows).?;
        try testing.expectEqual(@as(f32, 8), v[0]);
        try testing.expectEqual(@as(f32, 0.5), v[63]);
        try testing.expectEqual(@as(f32, 1), v[64]);
        try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
        if (indexed) {
            const bf = try t.gatherAs(testing.allocator, &.{ 3, 0 }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(bf);
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, rows, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(bf));
            try mlx.check(mlx.mlx_array_eval(cast));
            try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(bf));
            const n = mlx.mlx_array_size(bf);
            const got_u16: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(bf).?);
            const want_u16: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(cast).?);
            try testing.expectEqualSlices(u16, want_u16[0..n], got_u16[0..n]);
        }
    }
}

test "engram: a table of the wrong size or geometry is refused by name" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try testing.expectError(error.EngramTableSize, Table.open(testing.allocator, dir, layer1, 5, 64));
    try testing.expectError(error.EngramTableGeometry, Table.open(testing.allocator, dir, layer1, 4, 128));
    try testing.expectError(error.EngramTableMissing, Table.open(testing.allocator, dir, layer3, 4, 64));
}

test "engram: an id past the table is refused by a plain read and by one split over threads" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    t.advise(&.{ 3, 7 }, null, 0, 2);
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &.{ 3, 1, 7 }));
    var ids: [144]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    const raw = try t.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    for (ids, 0..) |id, i| {
        try testing.expectEqual(@as(u8, @intCast(127 + id)), raw.s[2 * i]);
        try testing.expectEqual(@as(u8, 126), raw.s[2 * i + 1]);
        try testing.expect(std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38));
    }
    ids[100] = 7;
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &ids));
}

/// Layer 1's table of `rows` rows of head_dim 64, every byte a function of its row and column.
fn patternByte(plane: u8, row: u64, col: u64) u8 {
    return @truncate(row *% 131 +% col *% 7 +% plane *% 91 +% (row >> 8));
}

fn writePatternShard(io: std.Io, dir: std.Io.Dir, rows: usize) !void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},64],\"data_offsets\":[0,{d}]}}," ++
        "\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}}}", .{ rows, rows * 64, rows, rows * 64, rows * 66 });
    const shard = try testing.allocator.alloc(u8, 8 + hdr.len + rows * 66);
    defer testing.allocator.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    for (0..rows) |r| {
        for (0..64) |c| data[r * 64 + c] = patternByte(0, r, c);
        for (0..2) |c| data[rows * 64 + r * 2 + c] = patternByte(1, r, c);
    }
    try dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = shard });
    try dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
}

fn expectPatternRows(raw: Table.Raw, ids: []const u32) !void {
    for (ids, 0..) |id, i| {
        for (0..64) |c| try testing.expectEqual(patternByte(0, id, c), raw.w[i * 64 + c]);
        for (0..2) |c| try testing.expectEqual(patternByte(1, id, c), raw.s[i * 2 + c]);
    }
}

test "engram: rows read together equal rows read one at a time, in any order, with repeats and at both ends" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 1000;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer t.close();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var ids: [900]u32 = undefined;
    for (&ids) |*id| id.* = rnd.uintLessThan(u32, rows);
    ids[0] = rows - 1;
    ids[1] = 0;
    ids[2] = rows - 1;
    ids[899] = 0;
    // A run of neighbours, in order and reversed, among the random ones.
    for (300..340) |i| ids[i] = @intCast(500 + (i - 300));
    for (340..380) |i| ids[i] = @intCast(539 - (i - 340));
    for ([_][]const u32{ ids[0..1], ids[0..20], ids[290..390], &ids, &.{ 0, 1, 2, 3, 999, 998, 997 } }) |part| {
        const together = try t.read(testing.allocator, part);
        defer together.deinit(testing.allocator);
        try expectPatternRows(together, part);
        for (part, 0..) |id, i| {
            const one = try t.read(testing.allocator, &.{id});
            defer one.deinit(testing.allocator);
            try testing.expectEqualSlices(u8, one.w, together.w[i * 64 ..][0..64]);
            try testing.expectEqualSlices(u8, one.s, together.s[i * 2 ..][0..2]);
        }
    }
    var bad = ids;
    for ([_]u32{ rows, rows + 1, std.math.maxInt(u32) }) |id| {
        bad[450] = id;
        try testing.expectError(error.EngramRead, t.read(testing.allocator, &bad));
        try testing.expectError(error.EngramRead, t.read(testing.allocator, &.{ 5, id }));
    }
}

test "engram: a read takes one thread per 16 rows, up to maxParThreads (default 64, tunable 1..64)" {
    const saved = par_threads_override;
    defer par_threads_override = saved;

    par_threads_override = DEFAULT_PAR_THREADS;
    for ([_][2]usize{ .{ 0, 1 }, .{ 24, 1 }, .{ 32, 2 }, .{ 192, 12 }, .{ 512, 32 }, .{ 1024, 64 }, .{ 49152, 64 } }) |c|
        try testing.expectEqual(c[1], readParts(c[0]));

    par_threads_override = 32;
    for ([_][2]usize{ .{ 0, 1 }, .{ 24, 1 }, .{ 32, 2 }, .{ 512, 32 }, .{ 1024, 32 }, .{ 49152, 32 } }) |c|
        try testing.expectEqual(c[1], readParts(c[0]));

    par_threads_override = 16;
    try testing.expectEqual(@as(usize, 16), readParts(1024));
    try testing.expectEqual(@as(usize, 1), parseParThreads("1").?);
    try testing.expectEqual(@as(usize, 24), parseParThreads("24").?);
    try testing.expectEqual(@as(usize, 64), parseParThreads("128").?);
    try testing.expectEqual(@as(?usize, null), parseParThreads("0"));
    try testing.expectEqual(@as(?usize, null), parseParThreads("abc"));
}

test "engram: smart F_RDADVISE fires across multi-part batches below ADVISE_BELOW and skips scales when RAM-resident" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 1000;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer t.close();
    var advised: std.atomic.Value(u64) = .init(0);
    t.advised = &advised;
    var ids: [ADVISE_BELOW + 40]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 389) % rows);
    // Disk-backed scales: 2 advises per row below ADVISE_BELOW (including 3..15-part decode batches), 0 at or above.
    for ([_]struct { n: usize, advises: u64 }{
        .{ .n = 24, .advises = 48 },
        .{ .n = 48, .advises = 96 },
        .{ .n = 128, .advises = 256 },
        .{ .n = ADVISE_BELOW - 1, .advises = 2 * (ADVISE_BELOW - 1) },
        .{ .n = ADVISE_BELOW, .advises = 0 },
        .{ .n = ids.len, .advises = 0 },
    }) |c| {
        const before = advised.load(.monotonic);
        const raw = try t.read(testing.allocator, ids[0..c.n]);
        defer raw.deinit(testing.allocator);
        try testing.expectEqual(c.advises, advised.load(.monotonic) - before);
        try expectPatternRows(raw, ids[0..c.n]);
    }
    // RAM-resident scales: 1 advise per row (weight only) below ADVISE_BELOW, 0 at or above.
    try t.loadResidentScales(testing.allocator);
    try testing.expect(t.hasResidentScales());
    for ([_]struct { n: usize, advises: u64 }{
        .{ .n = 24, .advises = 24 },
        .{ .n = 48, .advises = 48 },
        .{ .n = 128, .advises = 128 },
        .{ .n = ADVISE_BELOW - 1, .advises = ADVISE_BELOW - 1 },
        .{ .n = ADVISE_BELOW, .advises = 0 },
        .{ .n = ids.len, .advises = 0 },
    }) |c| {
        const before = advised.load(.monotonic);
        const raw = try t.read(testing.allocator, ids[0..c.n]);
        defer raw.deinit(testing.allocator);
        try testing.expectEqual(c.advises, advised.load(.monotonic) - before);
        try expectPatternRows(raw, ids[0..c.n]);
    }
}

test "engram: a row cache serves repeats from RAM with the bytes a pread gives, through evictions" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer plain.close();
    var cached = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer cached.close();
    var cache = try RowCache.init(testing.allocator, RowCache.WAYS, 64, 2);
    defer cache.deinit();
    cached.cache = &cache;
    for ([_][]const u32{ &.{ 3, 0, 3 }, &.{3}, &.{ 0, 1, 2 }, &.{ 2, 1, 0, 3, 3 } }) |ids| {
        const want = try plain.read(testing.allocator, ids);
        defer want.deinit(testing.allocator);
        const got = try cached.read(testing.allocator, ids);
        defer got.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
    // {3, 0, 3}: row 3 is read once; {3}: a hit.
    try testing.expect(cache.hits >= 2);
    try testing.expectEqual(@as(u64, 12), cache.hits + cache.misses);
    try testing.expectError(error.EngramRead, cached.read(testing.allocator, &.{ 1, 7 }));
}

test "engram: a full row-cache set gives up its least recent row" {
    var c = try RowCache.init(testing.allocator, RowCache.WAYS, 1, 1);
    defer c.deinit();
    var w: [1]u8 = undefined;
    var sc: [1]u8 = undefined;
    var missed: [1]u32 = undefined;
    for (0..RowCache.WAYS + 1) |id| {
        const ids = [_]u32{@intCast(id)};
        w[0] = @intCast(id);
        sc[0] = @intCast(id);
        try testing.expectEqual(@as(usize, 1), c.lookup(&ids, &w, &sc, &missed));
        c.insert(&ids, &missed, &w, &sc);
        // Row 0 stays the most recent, so row 1 is the one the ninth row replaces.
        if (id > 0) try testing.expectEqual(@as(usize, 0), c.lookup(&.{0}, &w, &sc, &missed));
    }
    try testing.expectEqual(@as(usize, 1), c.lookup(&.{1}, &w, &sc, &missed));
    try testing.expectEqual(@as(usize, 0), c.lookup(&.{8}, &w, &sc, &missed));
    try testing.expectEqual(@as(u8, 8), w[0]);
}

test "engram: a prefetch hands each span's rows as a gather of the same ids would" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // 5 tokens, 2 layers, 2 columns: ids [(token * 2 + layer) * 2 + column]; spans of 2 leave a ragged last one.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    var pf = try Prefetch.start(testing.allocator, &tables, &.{ .{ .at = 0, .len = 5, .ids = &ids }, .{ .at = 5, .len = 2, .ids = ids[0..8] } }, 2, 2);
    defer pf.finish();
    try testing.expect(pf.covers(5, 2) and pf.covers(0, 3) and !pf.covers(0, 6) and !pf.covers(4, 1));
    for (0..2) |layer| for (0..3) |k| {
        const lo = k * 2;
        const hi = @min(5, lo + 2);
        var mine: [4]u32 = undefined;
        for (lo..hi) |tok| @memcpy(mine[(tok - lo) * 2 ..][0..2], ids[(tok * 2 + layer) * 2 ..][0..2]);
        const want = try t.gather(testing.allocator, mine[0 .. (hi - lo) * 2], s);
        defer _ = mlx.mlx_array_free(want);
        const raw = try pf.take(0, layer, k);
        defer raw.deinit(testing.allocator);
        const got = try t.dequant(raw, (hi - lo) * 2, s);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const n = (hi - lo) * 2 * 64;
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(got).?[0..n]);
    };
}

test "engram: an id repeated within a batch is read from the shard once and fills every place it sits" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();
    var rows_read: std.atomic.Value(u64) = .init(0);
    t.rows_read = &rows_read;
    var wide: [144]u32 = undefined;
    for (&wide, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    for ([_][]const u32{ &.{ 3, 1, 3, 3, 0, 1, 2, 3 }, &.{ 2, 2 }, &.{1}, &wide }) |ids| {
        const before = rows_read.load(.monotonic);
        const got = try t.read(testing.allocator, ids);
        defer got.deinit(testing.allocator);
        var distinct: u64 = 0;
        for (0..4) |r| distinct += @intFromBool(std.mem.indexOfScalar(u32, ids, @intCast(r)) != null);
        try testing.expectEqual(distinct, rows_read.load(.monotonic) - before);
        for (ids, 0..) |id, i| {
            try testing.expectEqual(@as(u8, @intCast(127 + id)), got.s[2 * i]);
            try testing.expectEqual(@as(u8, 126), got.s[2 * i + 1]);
            try testing.expect(std.mem.allEqual(u8, got.w[64 * i ..][0..64], 0x38));
        }
    }
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &.{ 7, 7 }));
}

test "engram: with a row cache a repeated missed id is read once, and a cached one not at all" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();
    var cache = try RowCache.init(testing.allocator, 4 * RowCache.WAYS, 64, 2);
    defer cache.deinit();
    t.cache = &cache;
    var rows_read: std.atomic.Value(u64) = .init(0);
    t.rows_read = &rows_read;
    for ([_]struct { ids: []const u32, reads: u64 }{
        .{ .ids = &.{ 2, 1, 2, 2, 1 }, .reads = 2 },
        .{ .ids = &.{ 1, 2, 3, 3 }, .reads = 1 },
        .{ .ids = &.{ 3, 2, 1, 2 }, .reads = 0 },
    }) |c| {
        const before = rows_read.load(.monotonic);
        const got = try t.read(testing.allocator, c.ids);
        defer got.deinit(testing.allocator);
        try testing.expectEqual(c.reads, rows_read.load(.monotonic) - before);
        for (c.ids, 0..) |id, i| try testing.expectEqual(@as(u8, @intCast(127 + id)), got.s[2 * i]);
    }
}

test "engram: a bad id in a helper thread's rows fails the read" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    // 64 rows make four parts; part k takes the rows j with j % 4 == k, so row 17 is a helper's.
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 4);
    var w: [64 * 64]u8 = undefined;
    var sc: [64 * 2]u8 = undefined;
    try t.readInto(&ids, null, &w, &sc);
    ids[17] = 7;
    try testing.expectError(error.EngramRead, t.readInto(&ids, null, &w, &sc));
}

test "engram: a prefetch is the next chunk's only when its grid starts there and holds the same row ids" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    // 5 tokens, 2 tables, 2 columns.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    var pf = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 7, .len = 5, .ids = &ids }}, 2, 5);
    defer pf.finish();
    try testing.expect(pf.matches(7, &ids) and pf.matches(7, ids[0..8]) and pf.matches(7, &.{}));
    try testing.expect(!pf.matches(6, &ids) and !pf.matches(8, ids[0..8]));
    var longer: [5 * 2 * 2 + 4]u32 = undefined;
    @memcpy(longer[0..ids.len], &ids);
    @memset(longer[ids.len..], 0);
    try testing.expect(!pf.matches(7, &longer));
    var other = ids;
    other[9] ^= 1;
    try testing.expect(!pf.matches(7, &other) and pf.matches(7, other[0..8]));
    for (0..2) |layer| (try pf.take(7, layer, 0)).deinit(testing.allocator);
    var read: @import("test_wait.zig").Bounded = .{ .what = "the prefetch thread to finish its reads" };
    while (!pf.finished()) try read.tick();
}

test "engram: a module drawn with its own hash id and a seed, as Hy4-Flash's four are" {
    // Hy4-Flash: modules at layers 1, 11, 21, 31 hash with the 1-based ids 2, 12, 22, 32; its config lists the
    // 16 primes of each, which are the derived ones. Multipliers: numpy over an identity map (120818 ids).
    var g: Geometry = .{ .n = 4, .layers = .{ 1, 11, 21, 31 }, .hash_ids = .{ 2, 12, 22, 32 }, .rows = .{ 164994380, 164999008, 165004086, 165008942 }, .max_ngram = 3, .vocab_size = 10312000, .heads = 8, .head_dim = 96, .pad_id = 120002, .compressed_vocab = 120818 };
    const h = try Hash.init(g, 120002);
    const want = [4][3]u64{
        .{ 62749575316035, 30426722171175, 18574837598557 },
        .{ 14916611332703, 34290019069965, 64992498366675 },
        .{ 55942601167937, 16505523750331, 42928537650479 },
        .{ 22330137526737, 12836963598171, 17229190754683 },
    };
    for (want, 0..) |row, l| try testing.expectEqualSlices(u64, &row, h.mult[l][0..3]);
    try testing.expectEqualSlices(u64, &.{ 10312007, 10312021, 10312039 }, h.primes[0][0..3]);
    try testing.expectEqualSlices(u64, &.{ 10313179, 10313189, 10313201 }, h.primes[3][13..16]);
    g.seed = 5;
    try testing.expectEqualSlices(u64, &.{ 8224917011737, 28807692472155, 5317873185359 }, (try Hash.init(g, 120002)).mult[0][0..3]);
}

test "engram reads a page-cached wide shard without fanning out to the SSD queue depth" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 8193;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(rows - 1 - i);
    const primed = try table.read(testing.allocator, &ids);
    primed.deinit(testing.allocator);
    peak_readers_for_test = 0;
    const raw = try table.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    try expectPatternRows(raw, &ids);
    try testing.expectEqual(@as(usize, 4), peak_readers_for_test);

    const MixedPages = struct {
        threadlocal var samples: usize = 0;

        fn bytes() u64 {
            samples += 1;
            return if (samples >= 3) 16384 else 0;
        }
    };
    @memset(raw.w, 0);
    @memset(raw.s, 0);
    MixedPages.samples = 0;
    var job = Table.Job.fromTable(&table, &ids, null, raw.w, raw.s);
    try job.readWide(ids.len, MixedPages.bytes);
    try testing.expectEqual(maxParThreads(), peak_readers_for_test);
    try testing.expectEqual(@as(usize, 3), MixedPages.samples);
    try expectPatternRows(raw, &ids);
}

test "engram ReadPool and inline RowCache tryReadCached match Table.read without SSD hits" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const cache = try RowCache.create(testing.allocator, rows, table.w_row, table.sdim);
    defer cache.destroy();
    var reads = std.atomic.Value(u64).init(0);
    table.pool = pool;
    table.cache = cache;
    table.rows_read = &reads;

    // Cold miss returns null with zero stat mutation or shard reads.
    const probe = [_]u32{ 3, 17, 42, 63, 17 };
    try testing.expect((try table.tryReadCached(testing.allocator, &probe)) == null);
    try testing.expectEqual(@as(u64, 0), cache.hits);
    try testing.expectEqual(@as(u64, 0), cache.misses);
    try testing.expectEqual(@as(u64, 0), reads.load(.monotonic));

    // Pooled multi-part read warms cache and matches exact pattern bytes.
    var all_ids: [rows]u32 = undefined;
    for (&all_ids, 0..) |*id, i| id.* = @intCast(i);
    const warmed = try table.read(testing.allocator, &all_ids);
    defer warmed.deinit(testing.allocator);
    try expectPatternRows(warmed, &all_ids);
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));

    // Hot tryReadCached returns exact rows with zero additional shard reads.
    const cached = (try table.tryReadCached(testing.allocator, &probe)).?;
    defer cached.deinit(testing.allocator);
    try expectPatternRows(cached, &probe);
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));

    // Pooled Prefetch serves multiple grids on the persistent worker without spawning.
    var pf_ids: [4 * 2 * 2]u32 = undefined;
    for (&pf_ids, 0..) |*id, i| id.* = @intCast((i * 7 + 5) % rows);
    const tables = [_]*const Table{ &table, &table };
    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2);
    defer pf.finish();
    for (0..2) |layer| for (0..2) |k| {
        const raw = try pf.take(0, layer, k);
        defer raw.deinit(testing.allocator);
        var want: [4]u32 = undefined;
        for (0..2) |t| @memcpy(want[t * 2 ..][0..2], pf_ids[((k * 2 + t) * 2 + layer) * 2 ..][0..2]);
        try expectPatternRows(raw, &want);
    };
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));
}

test "engram: RowCache ignores the EMPTY sentinel so tryReadCached and read reject maxInt(u32)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const cache = try RowCache.create(testing.allocator, rows, table.w_row, table.sdim);
    defer cache.destroy();
    table.cache = cache;

    const sentinel = [_]u32{std.math.maxInt(u32)};
    try testing.expect(!cache.hasAll(&sentinel));
    try testing.expect((try table.tryReadCached(testing.allocator, &sentinel)) == null);
    try testing.expectEqual(@as(u64, 0), cache.hits);
    try testing.expectEqual(@as(u64, 0), cache.misses);
    try testing.expectError(error.EngramRead, table.read(testing.allocator, &sentinel));

    var w: [64]u8 = @splat(0xaa);
    var sc: [2]u8 = @splat(0xbb);
    cache.insert(&sentinel, &.{0}, &w, &sc);
    try testing.expect(!cache.hasAll(&sentinel));
}

test "engram: Prefetch refuses invalid specs and out-of-range take indices without crossing layers" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();

    var pf_ids: [4 * 2 * 2]u32 = undefined;
    for (&pf_ids, 0..) |*id, i| id.* = @intCast((i * 7 + 5) % rows);
    const tables = [_]*const Table{ &table, &table };

    try testing.expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &.{}, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2));
    try testing.expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 0));
    try testing.expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = pf_ids[0..4] }}, 2, 2));

    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2);
    defer pf.finish();
    // Out-of-range span k must refuse instead of stealing layer 1's span 0.
    try testing.expectError(error.EngramRead, pf.take(0, 0, 2));
    try testing.expectError(error.EngramRead, pf.take(0, 2, 0));
    // Layer 1's span 0 must still be intact.
    const raw = try pf.take(0, 1, 0);
    defer raw.deinit(testing.allocator);
    var want: [4]u32 = undefined;
    for (0..2) |t| @memcpy(want[t * 2 ..][0..2], pf_ids[(t * 2 + 1) * 2 ..][0..2]);
    try expectPatternRows(raw, &want);
}

test "engram: a BF16 table counts one advise per row" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const hdr = "{\"layers.1.engram.weight\":{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,512]}}";
    var shard: [8 + hdr.len + 512]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    @memset(shard[8 + hdr.len ..], 0x3f);
    try td.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = &shard });

    var buf: [512]u8 = undefined;
    var table = try Table.openBf16(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], "layers.1.engram.weight", 4, 64);
    defer table.close();
    var advised: std.atomic.Value(u64) = .init(0);
    table.advised = &advised;

    const raw = try table.read(testing.allocator, &.{ 0, 2, 3 });
    defer raw.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 3), advised.load(.monotonic));
}

test "engram: Prefetch.take wakes and returns EngramRead when stopped or submitted to a stopped pool" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();

    // 1. Submitting a Prefetch to a stopping ReadPool marks it ended so take returns EngramRead instead of hanging.
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const core = pool.core.?;
    core.pf_mu.lockUncancelable(io);
    core.pf_stop = true;
    core.pf_cv.broadcast(io);
    core.pf_mu.unlock(io);

    var pf_ids: [4 * 2]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const tables = [_]*const Table{&table};
    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2);
    defer pf.finish();
    try testing.expect(pf.finished());
    try testing.expectError(error.EngramRead, pf.take(0, 0, 0));

    // 2. A waiter already asleep in Prefetch.take wakes when markEnded fires on a pending item.
    var items = [_]Prefetch.Item{.{}};
    var grids = [_]Prefetch.Grid{.{ .at = 0, .len = 2, .ids = pf_ids[0..4], .items = &items }};
    var manual: Prefetch = .{ .gpa = testing.allocator, .tables = &tables, .grids = &grids, .span = 2, .nc = 2 };
    const Waiter = struct {
        pf: *Prefetch,
        entered: std.atomic.Value(bool) = .init(false),
        got_err: bool = false,
        fn run(self: *@This()) void {
            self.entered.store(true, .release);
            _ = self.pf.take(0, 0, 0) catch |e| {
                self.got_err = (e == error.EngramRead);
                return;
            };
        }
    };
    var waiter: Waiter = .{ .pf = &manual };
    {
        const th = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
        defer {
            manual.markEnded();
            th.join();
        }
        var entered: @import("test_wait.zig").Bounded = .{ .what = "the waiter to enter Prefetch.take" };
        while (!waiter.entered.load(.acquire)) try entered.tick();
    }
    try testing.expect(waiter.got_err);

    // 3. ReadPool.runRange handles parts == 0 and parts > PAR_THREADS without underflow or worker-table OOB.
    const active_pool = try ReadPool.create(testing.allocator);
    defer active_pool.destroy();
    var w: [4 * 64]u8 align(4) = undefined;
    var sc: [4 * 2]u8 align(4) = undefined;
    const ids = [_]u32{ 0, 1, 2, 3 };
    var job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
    try testing.expect(active_pool.runRange(&job, 0, 4, 0));
    try testing.expect(active_pool.runRange(&job, 0, 4, PAR_THREADS_MAX + 4));
    try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
}

const FaultHarness = struct {
    var mu: std.Io.Mutex = .init;
    var cv: std.Io.Condition = .init;

    var block_off: ?u64 = null;
    var block_len: ?usize = null;
    var max_blocks: u32 = 1;
    var blocked_count: u32 = 0;
    var release: bool = false;
    var release_on_slow: bool = false;
    var simulate_late_success: bool = false;
    var preads_after_release: u32 = 0;

    var slow_events: u32 = 0;
    var last_slow: DiagSnap = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
    var timeout_events: u32 = 0;
    var last_timeout: DiagSnap = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
    var quarantine_events: u32 = 0;
    var prefetches_destroyed: u32 = 0;
    var cores_destroyed: u32 = 0;
    var quarantined_cores_destroyed: u32 = 0;

    fn reset() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        block_off = null;
        block_len = null;
        max_blocks = 1;
        blocked_count = 0;
        release = false;
        release_on_slow = false;
        simulate_late_success = false;
        preads_after_release = 0;
        slow_events = 0;
        last_slow = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
        timeout_events = 0;
        last_timeout = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
        quarantine_events = 0;
        prefetches_destroyed = 0;
        cores_destroyed = 0;
        quarantined_cores_destroyed = 0;
        mu.unlock(io);
    }

    fn install() void {
        reset();
        test_hooks = .{
            .pread_fn = preadHook,
            .on_slow_read = onSlowRead,
            .on_timeout = onTimeout,
            .on_quarantine = onQuarantine,
            .on_prefetch_destroyed = onPrefetchDestroyed,
            .on_core_destroyed = onCoreDestroyed,
        };
    }

    fn uninstall() void {
        test_hooks = .{};
    }

    fn unblockAll() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        release = true;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn preadHook(fd: c_int, dst: []u8, off: u64) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        var should_simulate = false;
        {
            mu.lockUncancelable(io);
            defer mu.unlock(io);
            if (release and simulate_late_success) {
                preads_after_release += 1;
                @memset(dst, 0x5a);
                return true;
            }
            const off_match = if (block_off) |want| want == off else true;
            const len_match = if (block_len) |want| want == dst.len else true;
            if (!release and off_match and len_match and blocked_count < max_blocks) {
                blocked_count += 1;
                cv.broadcast(io);
                while (!release) cv.wait(io, &mu) catch {};
                should_simulate = simulate_late_success;
            }
        }
        if (should_simulate) {
            @memset(dst, 0x5a);
            return true;
        }
        expert_io.readExact(fd, dst, off) catch return false;
        return true;
    }

    fn onSlowRead(ev: DiagSnap) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        slow_events += 1;
        last_slow = ev;
        if (release_on_slow) {
            release = true;
            cv.broadcast(io);
        }
        mu.unlock(io);
    }

    fn onTimeout(ev: DiagSnap) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        timeout_events += 1;
        last_timeout = ev;
        mu.unlock(io);
    }

    fn onQuarantine() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        quarantine_events += 1;
        mu.unlock(io);
    }

    fn onPrefetchDestroyed() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        prefetches_destroyed += 1;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn onCoreDestroyed(was_quarantined: bool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        cores_destroyed += 1;
        if (was_quarantined) quarantined_cores_destroyed += 1;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn waitBlocked(want: u32) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const start = std.Io.Timestamp.now(io, .awake);
        mu.lockUncancelable(io);
        defer mu.unlock(io);
        while (blocked_count < want) {
            if (elapsedSince(io, start) >= 5 * std.time.ns_per_s) return error.TestWaitTimeout;
            cv.waitTimeout(io, &mu, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
    }

    fn waitDestroyed(want_pf: u32, want_cores: u32, want_q_cores: u32) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const start = std.Io.Timestamp.now(io, .awake);
        mu.lockUncancelable(io);
        defer mu.unlock(io);
        while (prefetches_destroyed < want_pf or cores_destroyed < want_cores or quarantined_cores_destroyed < want_q_cores) {
            if (elapsedSince(io, start) >= 5 * std.time.ns_per_s) return error.TestWaitTimeout;
            cv.waitTimeout(io, &mu, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
    }
};

test "engram: slow-read heartbeat reports exact layer, offset, and len before normal completion" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var table0 = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table0.close();
    var table1 = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table1.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const target_row: u32 = 19;
    const expected_off = table1.w_off + @as(u64, target_row) * table1.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = table1.w_row;
    FaultHarness.release_on_slow = true;

    const pool = try ReadPool.create(testing.allocator);
    defer {
        FaultHarness.unblockAll();
        pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 250 * std.time.ns_per_ms;

    // 1 token, 2 layers, 2 cols: layer 0 has rows {3, 4}, layer 1 has rows {19, 20}.
    var pf_ids = [_]u32{ 3, 4, target_row, 20 };
    const tables = [_]*const Table{ &table0, &table1 };
    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    defer pf.finish();

    const r0 = try pf.take(0, 0, 0);
    defer r0.deinit(testing.allocator);
    try expectPatternRows(r0, &.{ 3, 4 });

    const r1 = try pf.take(0, 1, 0);
    defer r1.deinit(testing.allocator);
    try expectPatternRows(r1, &.{ target_row, 20 });

    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(@as(u32, 1), FaultHarness.last_slow.layer);
    try testing.expectEqual(expected_off, FaultHarness.last_slow.offset);
    try testing.expectEqual(@as(u32, table1.w_row), FaultHarness.last_slow.len);
    try testing.expect(FaultHarness.last_slow.in_flight >= 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.timeout_events);
    try testing.expectEqual(@as(u32, 0), FaultHarness.quarantine_events);
}

test "engram: stuck pread times out, quarantines pool, serves fresh Prefetch, and frees cleanly on late unblock" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    // Heap-allocate Table + RowCache so we can destroy & poison them BEFORE unblocking the detached worker.
    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    var healthy_table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer healthy_table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 11;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;
    heap_table.pool = pool;
    healthy_table.pool = pool;

    // Queue pf1 (will block on stuck_row) and pf_queued behind it on the same core.
    var pf1_ids = [_]u32{ stuck_row, 12, 13, 14 };
    const tables1 = [_]*const Table{ heap_table, heap_table };
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables1, &.{.{ .at = 0, .len = 1, .ids = &pf1_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);

    var queued_ids = [_]u32{ 1, 2 };
    const healthy_tables = [_]*const Table{&healthy_table};
    const pf_queued = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 1, .ids = &queued_ids }}, 2, 1);

    // 1. pf1.take emits slow-read heartbeat(s), hits deadline, quarantines core1, and returns EngramReadTimeout.
    try testing.expectError(error.EngramReadTimeout, pf1.take(0, 0, 0));
    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.last_slow.layer);
    try testing.expectEqual(expected_off, FaultHarness.last_slow.offset);
    try testing.expectEqual(@as(u32, heap_table.w_row), FaultHarness.last_slow.len);
    try testing.expectEqual(@as(u32, 1), FaultHarness.timeout_events);
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);

    // 2. Subsequent take on abandoned pf1 fails immediately without waiting another timeout.
    const t_again = std.Io.Timestamp.now(io, .awake);
    try testing.expectError(error.EngramReadTimeout, pf1.take(0, 1, 0));
    try testing.expect(elapsedSince(io, t_again) < 5 * std.time.ns_per_ms);

    // 3. Queued prefetch behind stuck pf1 was drained on quarantine and returns immediately.
    try testing.expect(pf_queued.finished());
    try testing.expectError(error.EngramRead, pf_queued.take(0, 0, 0));
    pf_queued.finish();

    // 4. pf1.finish returns immediately while worker #1 is STILL blocked.
    const t_fin = std.Io.Timestamp.now(io, .awake);
    pf1.finish();
    try testing.expect(elapsedSince(io, t_fin) < 5 * std.time.ns_per_ms);

    // 5. While worker #1 is STILL blocked, a fresh Prefetch on the SAME ReadPool + Table succeeds on replacement core2.
    var pf2_ids = [_]u32{ 21, 22, 23, 24 };
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 2, .ids = &pf2_ids }}, 2, 2);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &pf2_ids);
    pf2.finish();

    // 6. ReadPool.destroy returns immediately while worker #1 is STILL blocked!
    const t_des = std.Io.Timestamp.now(io, .awake);
    pool.destroy();
    pool_alive = false;
    try testing.expect(elapsedSince(io, t_des) < 50 * std.time.ns_per_ms);

    // 7. Destroy RowCache + Table BEFORE unblocking worker #1 — proves zero UAF on late wakeup.
    try testing.expect(!cache.hasAll(&.{stuck_row}));
    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    // 8. Unblock detached worker #1: must exit cleanly without issuing new preads or leaking memory.
    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(3, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: multi-part stuck partWorkerMain quarantines cleanly and recovers with zero leaks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    var healthy_table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer healthy_table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    // 32 distinct rows => readParts(32) == 2. Part 1 (partWorkerMain) reads [16..32), including row 17.
    var ids32: [32]u32 = undefined;
    for (&ids32, 0..) |*id, i| id.* = @intCast(i);
    const stuck_row: u32 = 17;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;
    heap_table.pool = pool;
    healthy_table.pool = pool;

    const tables1 = [_]*const Table{heap_table};
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables1, &.{.{ .at = 0, .len = 16, .ids = &ids32 }}, 2, 16);
    try FaultHarness.waitBlocked(1);

    try testing.expectError(error.EngramReadTimeout, pf1.take(0, 0, 0));
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);
    pf1.finish();

    // Fresh multi-part Prefetch + direct multi-part Table.read on replacement core succeed while old partWorkerMain is stuck.
    const healthy_tables = [_]*const Table{&healthy_table};
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 16, .ids = &ids32 }}, 2, 16);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &ids32);
    pf2.finish();

    const sync_raw = try healthy_table.read(testing.allocator, &ids32);
    defer sync_raw.deinit(testing.allocator);
    try expectPatternRows(sync_raw, &ids32);

    pool.destroy();
    pool_alive = false;
    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(2, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: standalone Prefetch timeout detaches thread without blocking finish or leaking on late unblock" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 7;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    var pf_ids = [_]u32{ stuck_row, 8 };
    const tables = [_]*const Table{heap_table};
    const pf = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    pf.heartbeat_ns = 5 * std.time.ns_per_ms;
    pf.timeout_ns = 20 * std.time.ns_per_ms;
    defer FaultHarness.unblockAll();

    try FaultHarness.waitBlocked(1);
    try testing.expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);

    const t_again = std.Io.Timestamp.now(io, .awake);
    try testing.expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    try testing.expect(elapsedSince(io, t_again) < 5 * std.time.ns_per_ms);

    const t_fin = std.Io.Timestamp.now(io, .awake);
    pf.finish();
    try testing.expect(elapsedSince(io, t_fin) < 5 * std.time.ns_per_ms);

    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(1, 0, 0);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: Prefetch.finish without take bounds wait on stuck pread and quarantines pool" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 5;
    FaultHarness.block_off = table.w_off + @as(u64, stuck_row) * table.w_row;
    FaultHarness.block_len = table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;

    var pf1_ids = [_]u32{ stuck_row, 6 };
    const tables = [_]*const Table{&table};
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf1_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);

    // Caller abandons an unused prefetch (e.g. mismatched engram_ahead) via finish() without calling take().
    pf1.finish();
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);

    var pf2_ids = [_]u32{ 9, 10 };
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf2_ids }}, 2, 1);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &pf2_ids);
    pf2.finish();

    pool.destroy();
    pool_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(2, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: RAM-resident e8m0 scales match disk bit-for-bit, issue zero scale preads, and survive quarantine UAF-free" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 256;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var disk_t = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer disk_t.close();
    var ram_t = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer ram_t.close();
    try ram_t.loadResidentScales(testing.allocator);
    try testing.expect(ram_t.hasResidentScales());
    try testing.expectEqual(@as(u64, rows * 2), ram_t.residentScaleBytes());

    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    ram_t.pool = pool;
    const cache = try RowCache.create(testing.allocator, 64, ram_t.w_row, ram_t.sdim);
    defer cache.destroy();

    // Count scale-region preads via test_hooks.pread_fn: must be 0 when scales are RAM-resident.
    const ScaleWatch = struct {
        var s_off: u64 = 0;
        var w_preads: std.atomic.Value(u64) = .init(0);
        var s_preads: std.atomic.Value(u64) = .init(0);

        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            if (off >= s_off) {
                _ = s_preads.fetchAdd(1, .monotonic);
            } else {
                _ = w_preads.fetchAdd(1, .monotonic);
            }
            expert_io.readExact(fd, dst, off) catch return false;
            return true;
        }
    };
    ScaleWatch.s_off = ram_t.s_off;
    ScaleWatch.w_preads.store(0, .monotonic);
    ScaleWatch.s_preads.store(0, .monotonic);

    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    var ids: [180]u32 = undefined;
    for (&ids) |*id| id.* = rnd.uintLessThan(u32, rows);
    ids[0] = rows - 1;
    ids[1] = 0;
    ids[2] = rows - 1;

    // 1. Uncached + cached bit-exact parity vs disk table, with zero scale preads.
    for ([_]?*RowCache{ null, cache }) |c_opt| {
        ram_t.cache = c_opt;
        const want = try disk_t.read(testing.allocator, &ids);
        defer want.deinit(testing.allocator);

        test_hooks = .{ .pread_fn = ScaleWatch.hook };
        defer test_hooks = .{};
        ScaleWatch.w_preads.store(0, .monotonic);
        ScaleWatch.s_preads.store(0, .monotonic);
        const got = try ram_t.read(testing.allocator, &ids);
        defer got.deinit(testing.allocator);

        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
        try testing.expect(ScaleWatch.w_preads.load(.monotonic) > 0);
        try testing.expectEqual(@as(u64, 0), ScaleWatch.s_preads.load(.monotonic));
    }

    // 2. Quarantine + Table.close() before late unblock: ScaleBuf ref-count prevents UAF and leaks.
    const heap_table = try testing.allocator.create(Table);
    var heap_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    try heap_table.loadResidentScales(testing.allocator);

    FaultHarness.install();
    defer FaultHarness.uninstall();
    const stuck_row: u32 = 9;
    FaultHarness.block_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const qpool = try ReadPool.create(testing.allocator);
    var qpool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (qpool_alive) qpool.destroy();
    }
    qpool.heartbeat_ns = 5 * std.time.ns_per_ms;
    qpool.timeout_ns = 20 * std.time.ns_per_ms;

    var pf_ids = [_]u32{ stuck_row, 10 };
    const tables = [_]*const Table{heap_table};
    const pf = try Prefetch.startWithPool(qpool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);
    try testing.expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    pf.finish();
    qpool.destroy();
    qpool_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_alive = false;
    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(1, 1, 1);
}

test "engram: missed row IDs are read in strictly ascending file-offset order and scattered bit-identically" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 512;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    try table.loadResidentScales(testing.allocator);

    const saved_par = par_threads_override;
    defer par_threads_override = saved_par;
    // Pin to 1 thread so every single weight pread in the batch is serialized and strictly ascending.
    par_threads_override = 1;

    const OrderWatch = struct {
        var prev_off: u64 = 0;
        var count: usize = 0;
        var monotonic: bool = true;

        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            if (count > 0 and off <= prev_off) monotonic = false;
            prev_off = off;
            count += 1;
            expert_io.readExact(fd, dst, off) catch return false;
            return true;
        }
    };

    // Unsorted with repeats and boundary rows; must read ascending and scatter back to exact input positions.
    const ids = [_]u32{ 511, 3, 250, 12, 511, 0, 400, 12, 77, 1, 300, 250, 499, 2 };
    OrderWatch.prev_off = 0;
    OrderWatch.count = 0;
    OrderWatch.monotonic = true;
    test_hooks = .{ .pread_fn = OrderWatch.hook };
    defer test_hooks = .{};

    const raw = try table.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    try testing.expect(OrderWatch.monotonic);
    try testing.expectEqual(@as(usize, 11), OrderWatch.count); // 11 distinct IDs in `ids`
    try expectPatternRows(raw, &ids);

    // Also verify multi-part scatter bit-exactness with 8 threads over unsorted IDs + RowCache.
    par_threads_override = 8;
    test_hooks = .{};
    const cache = try RowCache.create(testing.allocator, 64, table.w_row, table.sdim);
    defer cache.destroy();
    table.cache = cache;
    var big: [300]u32 = undefined;
    for (&big, 0..) |*id, i| id.* = @intCast((rows - 1 - (i * 37) % rows));
    const raw_big = try table.read(testing.allocator, &big);
    defer raw_big.deinit(testing.allocator);
    try expectPatternRows(raw_big, &big);
}

test "engram: ReadPool exact-count wakeup avoids 63-thread broadcast herd across parts=1,2,4,32,64" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 256;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    try table.loadResidentScales(testing.allocator);

    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const core = pool.core.?;

    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((rows - 1) - i);
    var w: [rows * 64]u8 align(4) = undefined;
    var sc: [rows * 2]u8 align(4) = undefined;

    // Warm the pool up to all 63 worker threads (parts = 64).
    {
        var warm_job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
        try testing.expect(pool.runRange(&warm_job, 0, rows, PAR_THREADS_MAX));
        try testing.expectEqual(@as(usize, PAR_THREADS_MAX - 1), core.n_workers);
        try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
    }

    // Repeated runs across parts = 1, 2, 4, 32, 64: each run must wake AT MOST (parts - 1) workers,
    // never all 63, and complete bit-identically with zero hangs or deadlocks.
    for ([_]usize{ 1, 2, 4, 32, 64 }) |parts| {
        for (0..8) |_| {
            @memset(&w, 0);
            @memset(&sc, 0);
            const before = core.workers_entered_for_test.load(.monotonic);
            var job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
            try testing.expect(pool.runRange(&job, 0, rows, parts));
            const entered = core.workers_entered_for_test.load(.monotonic) - before;
            try testing.expect(entered <= parts - 1);
            try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
        }
    }
}

test "engram: headroom gating keeps 64-192 GB Macs lean and enables 4M RowCache + resident scales on >= 256 GB" {
    const GiB: u64 = 1 << 30;
    const dsv41_geo: Geometry = .{
        .n = 2,
        .layers = .{ 1, 14, 0, 0 },
        .hash_ids = .{ 1, 14, 0, 0 },
        .rows = .{ 384_006_168, 384_016_682, 0, 0 },
        .max_ngram = 4,
        .vocab_size = 16_000_000,
        .heads = 8,
        .head_dim = 256,
        .pad_id = 2,
        .compressed_vocab = 99_092,
    };
    const base_rc_bytes = 2 * RowCache.bytesFor(cache_rows, 256, 8);
    const expanded_rc_bytes = 2 * RowCache.bytesFor(expanded_cache_rows, 256, 8);
    const full_scale_bytes: u64 = (384_006_168 + 384_016_682) * 8;
    try testing.expectEqual(full_scale_bytes, scaleBytes(dsv41_geo));

    // Tight headroom (< 12 GiB): baseline 1M RowCache, disk scales (zero RAM regression).
    const p_tight = hostPlanWith(dsv41_geo, 11 * GiB, .{});
    try testing.expectEqual(cache_rows, p_tight.cache_rows_per_table);
    try testing.expect(!p_tight.resident_scales);
    try testing.expectEqual(base_rc_bytes, p_tight.totalBytes());

    // Medium headroom (12..23 GiB): 4M RowCache, disk scales.
    const p_med = hostPlanWith(dsv41_geo, 16 * GiB, .{});
    try testing.expectEqual(expanded_cache_rows, p_med.cache_rows_per_table);
    try testing.expect(!p_med.resident_scales);
    try testing.expectEqual(expanded_rc_bytes, p_med.totalBytes());

    // Generous headroom (>= 24 GiB): 4M RowCache + 6.14 GB RAM-resident e8m0 scales.
    const p_gen = hostPlanWith(dsv41_geo, 24 * GiB, .{});
    try testing.expectEqual(expanded_cache_rows, p_gen.cache_rows_per_table);
    try testing.expect(p_gen.resident_scales);
    try testing.expectEqual(expanded_rc_bytes + full_scale_bytes, p_gen.totalBytes());

    // Load-time downgrade when live free RAM is tight: allocated <= billed!
    const p_live_tight = hostPlanForLoadWith(dsv41_geo, 56 * GiB, 14 * GiB, .{});
    try testing.expect(!p_live_tight.resident_scales);
    try testing.expectEqual(expanded_cache_rows, p_live_tight.cache_rows_per_table);
    try testing.expect(p_live_tight.totalBytes() <= p_gen.totalBytes());

    const p_live_very_tight = hostPlanForLoadWith(dsv41_geo, 56 * GiB, 6 * GiB, .{});
    try testing.expect(!p_live_very_tight.resident_scales);
    try testing.expectEqual(cache_rows, p_live_very_tight.cache_rows_per_table);

    // Env overrides (for A/B testing).
    const p_off = hostPlanWith(dsv41_geo, 56 * GiB, .{ .resident_scales = false, .cache_rows = cache_rows });
    try testing.expect(!p_off.resident_scales);
    try testing.expectEqual(base_rc_bytes, p_off.totalBytes());
    try testing.expectEqual(@as(?bool, true), parseEnvBool("1"));
    try testing.expectEqual(@as(?bool, false), parseEnvBool("0"));
    try testing.expectEqual(@as(?u64, 4 << 20), parseEnvRows("4M"));
    try testing.expectEqual(@as(?u64, 1 << 20), parseEnvRows("1048576"));

    // Tiny table (rows <= cache_rows, e.g. DSV41_TINY): never allocates redundant resident scales automatically.
    const tiny_geo: Geometry = .{
        .n = 2,
        .layers = .{ 1, 2, 0, 0 },
        .hash_ids = .{ 1, 2, 0, 0 },
        .rows = .{ 4096, 4096, 0, 0 },
        .max_ngram = 3,
        .vocab_size = 512,
        .heads = 4,
        .head_dim = 64,
        .pad_id = 0,
        .compressed_vocab = 256,
    };
    const p_tiny = hostPlanWith(tiny_geo, 200 * GiB, .{});
    try testing.expect(!p_tiny.resident_scales);
    try testing.expectEqual(2 * RowCache.bytesFor(4096, 64, 2), p_tiny.totalBytes());

    // Machine-tier simulation via status.total_mem_override: 64/128/192 GiB keep baseline; 256/512 GiB upgrade.
    const saved_total = status.total_mem_override;
    defer status.total_mem_override = saved_total;
    for ([_]u64{ 64 * GiB, 96 * GiB, 128 * GiB, 192 * GiB }) |ram| {
        status.total_mem_override = ram;
        try testing.expectEqual(base_rc_bytes, cacheBytes(dsv41_geo));
    }
    for ([_]u64{ 256 * GiB, 512 * GiB }) |ram| {
        status.total_mem_override = ram;
        try testing.expectEqual(expanded_rc_bytes + full_scale_bytes, cacheBytes(dsv41_geo));
    }
}
