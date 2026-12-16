//! Unified small-row SSD table offload primitives (`EngramStore`):
//! - Unified uncached file open (`openUncachedFd`: `O_RDONLY` + Darwin `F_NOCACHE=1` + `F_RDAHEAD=0`) and
//!   EINTR-safe `preadExact`.
//! - Scan-resistant 8-way `RowCache` with a 2-hit Bloom/doorkeeper admission filter (fills cold `EMPTY`
//!   slots immediately on 1st sighting and gates full-set evictions on 2nd sighting, with 50%-fill aging reset)
//!   and optional zero-allocation scale omission (`sl == 0`) when scales are RAM-resident.
//! - Ref-counted `ScaleBuf` for RAM-resident scale sidecars safe across quarantined/detached workers.
//! - Shared exact-count `ReadPool` / `PoolCore` (`part_cv.signal` + `wake_budget`, zero busy-spin, lazy worker
//!   spawn, quarantine recovery, batched `InFlightDiag`, and uniform `SUSHI_ENGRAM_THREADS` concurrency cap),
//!   plus `BatchPool` for sorted/deduped narrow & wide small-row gathers.
//! - Host planning (1M rows/table by default, opt-in resident scales) and RAM-tiered
//!   single-table `RowCache` sizing (`CacheTier`, `effectiveRamBytes`, `tieredCacheCapRows`, `singleTableRowCacheBytes`).
//!
//! Strictly MLX-free and architecture-agnostic so host billing, table loaders, and every model family
//! share one implementation.
const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("io_util.zig");
const status = @import("status.zig");

pub const EngramStore = @This();

/// The most Engram modules a model carries, the longest n-gram and the most hash heads an n-gram size takes.
pub const max_modules = 4;
pub const max_ngram = 8;
pub const max_heads = 16;
pub const MAX_COLS = (max_ngram - 1) * max_heads;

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

/// Immutable after load. Detached prefetch workers retain the same packed sidecar.
pub const ScaleBuf = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    data: []const u8,
    rows: usize,
    stride: usize = 0,
    lut: [16]u8 = @splat(0),
    bits: enum { raw, two, four } = .raw,
    flags: []const u8 = &.{},
    exceptions: []const u8 = &.{},

    const chunk = 8 << 20;
    const rare_divisor = 4096;
    fn flagBytes(rows: u64) u64 {
        return (rows +| 511) / 512;
    }

    pub fn maxBilledBytes(rows: u64, dim: u64) u64 {
        if (rows == 0 or dim == 0) return 0;
        return @sizeOf(ScaleBuf) +| storageBytes(rows, dim);
    }

    fn storageBytes(rows: u64, dim: u64) u64 {
        const raw = rows *| dim;
        if (raw <= 4096) return raw;
        return @min(raw, rows *| ((dim +| 3) / 4) +| flagBytes(rows) +| (rows / rare_divisor) *| (dim +| 4));
    }

    pub const RowReader = struct {
        ctx: *const anyopaque,
        read_rows: *const fn (ctx: *const anyopaque, row_start: usize, count: usize, dst: []u8) anyerror!void,
    };

    const RawFdCtx = struct {
        fd: std.c.fd_t,
        off: u64,
        dim: usize,
        fn readRows(raw: *const anyopaque, row_start: usize, count: usize, dst: []u8) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            try io_util.readExact(self.fd, dst[0 .. count * self.dim], self.off + @as(u64, row_start) * self.dim);
        }
    };

    pub fn load(gpa: std.mem.Allocator, fd: std.c.fd_t, off: u64, rows: usize, dim: usize) !?*ScaleBuf {
        const ctx: RawFdCtx = .{ .fd = fd, .off = off, .dim = dim };
        return loadFromReader(gpa, rows, dim, .{ .ctx = &ctx, .read_rows = RawFdCtx.readRows });
    }

    pub fn loadFromReader(gpa: std.mem.Allocator, rows: usize, dim: usize, reader: RowReader) !?*ScaleBuf {
        if (rows == 0 or dim == 0 or rows > std.math.maxInt(u32) or dim > 16384) return null;
        const data = try gpa.alloc(u8, storageBytes(rows, dim));
        var keep = false;
        defer if (!keep) gpa.free(data);
        var buf: ScaleBuf = .{ .gpa = gpa, .data = data, .rows = rows };
        if (data.len == rows * dim) {
            try reader.read_rows(reader.ctx, 0, rows, data);
        } else if (!try buf.pack(reader, data, dim)) return null;
        const result = try gpa.create(ScaleBuf);
        result.* = buf;
        keep = true;
        return result;
    }

    fn pack(self: *ScaleBuf, reader: RowReader, data: []u8, dim: usize) !bool {
        var hist: [256]usize = @splat(0);
        const max_rows_per_step = @max(@as(usize, 1), @min(chunk, data.len) / dim);
        var rpos: usize = 0;
        while (rpos < self.rows) {
            const rcount = @min(max_rows_per_step, self.rows - rpos);
            const n = rcount * dim;
            try reader.read_rows(reader.ctx, rpos, rcount, data[0..n]);
            for (data[0..n]) |x| hist[x] += 1;
            rpos += rcount;
        }
        var codes: [256]u8 = @splat(255);
        var rare = self.rows * dim;
        for (0..16) |i| {
            const v = std.mem.findMax(usize, &hist);
            if (hist[v] == 0) break;
            self.lut[i] = @intCast(v);
            codes[v] = @intCast(i);
            if (i < 4) rare -= hist[v];
            hist[v] = 0;
        }
        const four = rare > self.rows / rare_divisor and self.rows * ((dim + 1) / 2) <= data.len and std.mem.max(usize, &hist) == 0;
        self.bits = if (four) .four else .two;
        const per_byte: usize = if (four) 2 else 4;
        self.stride = (dim + per_byte - 1) / per_byte;
        const payload = data[0 .. self.rows * self.stride];
        const flags = data[payload.len..][0..if (four) 0 else flagBytes(self.rows)];
        @memset(flags, 0);
        self.flags = flags;
        const records = data[payload.len + flags.len ..];
        var used: usize = 0;
        // Stage reads in the unwritten payload, disjoint from this batch's output.
        // A bounded stack tail finishes the last rows without another heap allocation.
        var tail: [16384]u8 = undefined;
        var row: usize = 0;
        while (row < self.rows) {
            const free = payload[row * self.stride ..];
            const staging = if (free.len >= 2 * tail.len) free[free.len / 2 ..] else tail[0..];
            const count = @min(self.rows - row, @min(chunk, staging.len) / dim);
            try reader.read_rows(reader.ctx, row, count, staging[0 .. count * dim]);
            for (0..count) |j| {
                const src = staging[j * dim ..][0..dim];
                const dst = payload[row * self.stride ..][0..self.stride];
                var outside = false;
                for (dst, 0..) |*out, k| {
                    var byte: u8 = 0;
                    const start = k * per_byte;
                    for (src[start..@min(start + per_byte, dim)], 0..) |v, b| {
                        const c = codes[v];
                        outside = outside or c >= (if (four) @as(u8, 16) else 4);
                        byte |= c << @intCast(b * (8 / per_byte));
                    }
                    out.* = byte;
                }
                if (outside) {
                    if (four or used + dim + 4 > records.len) return false;
                    @memset(dst, 0xff);
                    flags[row / 512] |= @as(u8, 1) << @intCast(row / 64 % 8);
                    std.mem.writeInt(u32, records[used..][0..4], @intCast(row), .little);
                    @memcpy(records[used + 4 ..][0..dim], src);
                    used += dim + 4;
                }
                row += 1;
            }
        }
        self.exceptions = records[0..used];
        return true;
    }

    pub fn readRow(self: *const ScaleBuf, row: usize, dst: []u8) void {
        if (self.bits == .raw) {
            @memcpy(dst, self.data[row * dst.len ..][0..dst.len]);
            return;
        }
        const src = self.data[row * self.stride ..][0..self.stride];
        // A flagged block may also contain ordinary all-3 codes. Only an exact key overrides the LUT.
        if (self.bits == .two and self.flags[row / 512] & (@as(u8, 1) << @intCast(row / 64 % 8)) != 0 and std.mem.allEqual(u8, src, 0xff)) {
            const size = dst.len + 4;
            var lo: usize = 0;
            var hi = self.exceptions.len / size;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const rec = self.exceptions[mid * size ..][0..size];
                const key = std.mem.readInt(u32, rec[0..4], .little);
                if (key == row) {
                    @memcpy(dst, rec[4..]);
                    return;
                }
                if (key < row) lo = mid + 1 else hi = mid;
            }
        }
        for (dst, 0..) |*v, i| {
            const code = if (self.bits == .two) (src[i / 4] >> @intCast(2 * (i % 4))) & 3 else (src[i / 2] >> @intCast(4 * (i % 2))) & 15;
            v.* = self.lut[code];
        }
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

/// Auto keeps 1M rows per table with inline scales. Larger caches are opt-in.
pub const cache_rows: u64 = 1 << 20;
pub const expanded_cache_rows: u64 = 4 << 20;
pub const large_cache_rows: u64 = 8 << 20;
pub const max_cache_rows: u64 = 16 << 20;
/// Reserve the model footprint when checking headroom for whole-table mapping.
pub const assumed_model_bill_bytes: u64 = 200 << 30;
/// Per-field pins shared by admission and loading. Null selects Auto.
pub const EnvOverrides = struct {
    resident_scales: ?bool = null,
    cache_rows: ?u64 = null,
};

pub fn cacheLabel(buf: []u8, rows: u64, bytes: u64) []const u8 {
    if (bytes == 0) return "off (0 MB)";
    const unit: u64 = if (rows % (1 << 20) == 0) 1 << 20 else if (rows % 1024 == 0) 1024 else 1;
    return std.fmt.bufPrint(buf, "{d}{s} rows/table ({d:.0} MB)", .{ rows / unit, if (unit == 1) "" else if (unit == 1024) "K" else "M", @as(f64, @floatFromInt(bytes)) / 1e6 }) catch unreachable;
}

/// Copyable sizing facts for a loaded model or a discovery stub. Keep the
/// doorkeeper, set rounding and small-table clamp in the same bill as the loader.
pub const CacheGeometry = struct {
    rows: [max_modules]u64 = @splat(0),
    width: u32 = 0,
    sdim: u32 = 0,
    scale_bytes: u64 = 0,
    can_keep_scales: bool = false,
    auto_rows: u64 = 0,
    min_rows: u64 = cache_rows,
    max_rows: u64 = max_cache_rows,

    pub fn autoScales(self: CacheGeometry, cap: u64) bool {
        return self.can_keep_scales and std.mem.max(u64, &self.rows) > cap;
    }

    pub fn bytes(self: CacheGeometry, cap: u64, resident: bool) u64 {
        var total: u64 = 0;
        for (self.rows) |n| total +|= RowCache.bytesFor(@min(n, cap), self.width, if (resident) 0 else self.sdim);
        return total;
    }
};

pub const Source = enum { default, env, settings, cli };

pub const Options = struct {
    pins: EnvOverrides = .{},
    rows_source: Source = .default,
    scales_source: Source = .default,

    pub fn resolve(cli: @import("flag_value.zig").TableCacheFlags, saved: EnvOverrides, env: EnvOverrides) Options {
        return .{
            .pins = .{
                .cache_rows = if (cli.rows) |v| v.value() else saved.cache_rows orelse env.cache_rows,
                .resident_scales = if (cli.scales) |v| v.value() else saved.resident_scales orelse env.resident_scales,
            },
            .rows_source = if (cli.rows != null) .cli else if (saved.cache_rows != null) .settings else if (env.cache_rows != null) .env else .default,
            .scales_source = if (cli.scales != null) .cli else if (saved.resident_scales != null) .settings else if (env.resident_scales != null) .env else .default,
        };
    }
};

pub const HostPolicy = struct {
    headroom: u64,
    options: Options,

    pub fn forLoad(self: HostPolicy, e: Geometry, available: u64) HostPlan {
        return hostPlanForLoadWith(e, self.headroom, available, self.options.pins);
    }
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

    /// Scale bytes stored inside each `RowCache` entry (`0` when scales are RAM-resident so `RowCache.s` is omitted).
    pub fn cacheSdim(self: HostPlan, head_dim: u32) u32 {
        return if (self.resident_scales) 0 else head_dim / 32;
    }
};

/// Total host bytes of all e8m0 scale tables across `e`'s modules (0 for tables without scales).
pub fn scaleBytes(e: Geometry) u64 {
    const sdim: u64 = e.head_dim / 32;
    if (sdim == 0) return 0;
    var total: u64 = 0;
    for (e.rows[0..e.n]) |rows| total +|= ScaleBuf.maxBilledBytes(rows, sdim);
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
    if (std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off")) return 0;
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
    if (comptime builtin.is_test) {
        if (cache_rows_override) |v| out.cache_rows = v;
    }
    return out;
}

/// Estimated RAM headroom above a full Engram model's resident bill, derived from static total RAM so
/// pre-flight billing (`cacheBytes`) and post-load checks stay invariant across load phases.
pub fn defaultHeadroomBytes() u64 {
    return status.getTotalMemBytes() -| assumed_model_bill_bytes;
}

/// Estimated RAM headroom above a full Engram model's resident bill, honoring an optional `--memory-budget-gb` cap.
pub fn headroomBytesForBudget(total_mem: u64, budget_bytes: u64) u64 {
    const effective = if (budget_bytes == 0) total_mem else if (total_mem > 0) @min(total_mem, budget_bytes) else budget_bytes;
    return effective -| assumed_model_bill_bytes;
}

fn computeRowCacheBytes(e: Geometry, cap_rows: u64, resident_scales: bool) u64 {
    const sdim: u32 = if (resident_scales) 0 else e.head_dim / 32;
    var row_cache_bytes: u64 = 0;
    for (e.rows[0..e.n]) |rows| {
        row_cache_bytes +|= RowCache.bytesFor(@min(cap_rows, rows), e.head_dim, sdim);
    }
    return row_cache_bytes;
}

/// Headroom governs whole-table mapping separately. A resident scale buffer
/// replaces the inline scale bytes in each cached row.
pub fn hostPlanWith(e: Geometry, _: u64, env: EnvOverrides) HostPlan {
    if (e.n == 0) return .{};
    const chosen_cache_rows = env.cache_rows orelse cache_rows;
    const s_bytes = if (env.resident_scales orelse false) scaleBytes(e) else 0;
    const resident_scales = s_bytes != 0;
    return .{
        .cache_rows_per_table = chosen_cache_rows,
        .resident_scales = resident_scales,
        .row_cache_bytes = computeRowCacheBytes(e, chosen_cache_rows, resident_scales),
        .scale_bytes = s_bytes,
    };
}

/// Host memory plan for `e` using current environment overrides.
pub fn hostPlanForHeadroom(e: Geometry, free_above_bill: u64) HostPlan {
    return hostPlanWith(e, free_above_bill, envOverrides());
}

/// Host memory plan for `e` on this machine (`defaultHeadroomBytes` + env overrides).
pub fn hostPlan(e: Geometry) HostPlan {
    return hostPlanWith(e, defaultHeadroomBytes(), envOverrides());
}

/// Loading uses the same fixed caps as admission, including under memory pressure.
pub fn hostPlanForLoadWith(e: Geometry, free_above_bill: u64, _: u64, env: EnvOverrides) HostPlan {
    return hostPlanWith(e, free_above_bill, env);
}

pub fn hostPlanForLoad(e: Geometry, live_avail: u64) HostPlan {
    return hostPlanForLoadWith(e, defaultHeadroomBytes(), live_avail, envOverrides());
}

/// Host bytes the row caches (and optional RAM-resident e8m0 scale tables) of `e`'s tables hold,
/// which a load bills beside the trunk.
pub fn cacheBytes(e: Geometry) u64 {
    return hostPlan(e).totalBytes();
}

/// One `(min_ram_bytes, cap_rows)` rung for `tieredCacheCapRows`, ordered ascending by `min_ram_bytes`.
pub const CacheTier = struct {
    min_ram_bytes: u64,
    cap_rows: u64,
};

/// Default headroom-gated row-cache tiers for a single small-row SSD table
/// (`< 32 GiB`: off, `32..63 GiB`: 256K, `64..127 GiB`: 512K, `>= 128 GiB`: 1M rows).
pub const default_single_table_tiers = [_]CacheTier{
    .{ .min_ram_bytes = 32 << 30, .cap_rows = 256 << 10 },
    .{ .min_ram_bytes = 64 << 30, .cap_rows = 512 << 10 },
    .{ .min_ram_bytes = 128 << 30, .cap_rows = 1 << 20 },
};

/// Effective host RAM ceiling given total physical RAM and an optional budget in tenths of GiB (`0` = uncapped).
pub fn effectiveRamBytes(total_mem: u64, budget_tenths_gib: u32) u64 {
    const budget: u64 = if (budget_tenths_gib > 0) (@as(u64, budget_tenths_gib) * (1 << 30)) / 10 else 0;
    if (budget == 0) return total_mem;
    return if (total_mem > 0) @min(total_mem, budget) else budget;
}

/// Selects the highest tier in `tiers` (ordered ascending by `min_ram_bytes`) satisfied by `ram_bytes`,
/// or `0` when below the first tier.
pub fn tieredCacheCapRows(ram_bytes: u64, tiers: []const CacheTier) u64 {
    var cap: u64 = 0;
    for (tiers) |tier| {
        if (ram_bytes >= tier.min_ram_bytes) cap = tier.cap_rows else break;
    }
    return cap;
}

/// Resolves the row-cache capacity for `ram_bytes` against `tiers`, honoring `env.cache_rows`
/// (`SUSHI_ENGRAM_CACHE_ROWS`) when set.
pub fn tieredCacheCapRowsWithEnv(ram_bytes: u64, tiers: []const CacheTier, env: EnvOverrides) u64 {
    return env.cache_rows orelse tieredCacheCapRows(ram_bytes, tiers);
}

/// Host bytes billed by a scale-free (`sl == 0`) `RowCache` for a single table of `table_rows` rows of
/// `row_bytes` bytes each (`row_bytes <= max_row_bytes`), sized from `ram_bytes`, `tiers`, and `env`.
pub fn singleTableRowCacheBytes(
    table_rows: u64,
    row_bytes: u64,
    max_row_bytes: u64,
    ram_bytes: u64,
    tiers: []const CacheTier,
    env: EnvOverrides,
) u64 {
    if (table_rows == 0 or row_bytes == 0 or row_bytes > max_row_bytes) return 0;
    const wl = std.math.cast(u32, row_bytes) orelse return 0;
    const cap_rows = tieredCacheCapRowsWithEnv(ram_bytes, tiers, env);
    if (cap_rows == 0) return 0;
    return RowCache.bytesFor(@min(cap_rows, table_rows), wl, 0);
}

/// Scan-resistant rows held in RAM by row id: 8-way set-associative LRU with a compact 1-bit
/// 2-hit Bloom/doorkeeper admission filter.
///
/// Cold `EMPTY` slots are filled immediately on 1st sighting (zero cold-start / `1x` regression).
/// Once a set is full, a missed row must pass the doorkeeper (2nd sighting) before evicting the
/// set's LRU victim, preventing 8,192-tok prefill bursts of one-hit-wonder n-grams from flushing
/// hot decode rows. The doorkeeper resets cleanly when its fill ratio reaches 50%.
///
/// When `sl == 0` (scales are RAM-resident or absent), `s` is left empty (`&.{}`), saving RAM
/// and avoiding redundant per-hit/per-insert copies.
pub const RowCache = struct {
    pub const WAYS = 8;
    const VecU32 = @Vector(WAYS, u32);
    pub const EMPTY = std.math.maxInt(u32);
    /// Packed `ages[slot]` layout (0 extra RAM): low 24 bits = wrapping recency tick, top 8 bits = saturating LFU count.
    pub const AGE_TICK_MASK: u32 = 0x00FF_FFFF;
    pub const AGE_FREQ_SHIFT: u5 = 24;
    /// Minimum `keys.len` before issuing software cache prefetches (`32768` u32s = `128 KiB`, exceeding L1D).
    /// Smaller caches stay L1-resident and skip all prefetch instructions.
    pub const PREFETCH_MIN_KEYS: usize = 32768;
    /// Lookahead distance in elements for batched `RowCache` key-set prefetches.
    pub const PREFETCH_DIST: usize = 8;
    pub const DOORKEEPER_MIN_BITS: u64 = 1024;
    pub const DOORKEEPER_MAX_BITS: u64 = 64 << 20;
    const TRY_LOOKUP_STACK_SLOTS: usize = 4096;

    pub const CachedRaw = struct {
        w: []align(4) u8,
        s: []align(4) u8,
    };

    comptime {
        std.debug.assert(WAYS == 8);
    }

    const SetProbe = union(enum) {
        present,
        empty: usize,
        full,
    };

    gpa: std.mem.Allocator,
    mu: std.Io.Mutex = .init,
    keys: []u32,
    ages: []u32,
    w: []u8,
    s: []u8,
    /// Dual-generation decaying doorkeeper bitset split into two equal halves (zero extra RAM vs single-gen).
    filter: []u64,
    filter_mask: u64,
    active_gen: u1 = 0,
    filter_bits_set: u64 = 0,
    filter_resets: u64 = 0,
    admit_rejects: u64 = 0,
    empty_slots: usize = 0,
    nsets: u32,
    nsets_mask: u32,
    nsets_rcp: u64,
    nsets_shift: u6,
    nsets_pow2: bool,
    wl: u32,
    sl: u32,
    tick: u32 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub inline fn packAge(tick: u32, freq: u8) u32 {
        return (@as(u32, freq) << AGE_FREQ_SHIFT) | (tick & AGE_TICK_MASK);
    }

    pub inline fn ageTick(packed_age: u32) u32 {
        return packed_age & AGE_TICK_MASK;
    }

    pub inline fn ageFreq(packed_age: u32) u8 {
        return @intCast(packed_age >> AGE_FREQ_SHIFT);
    }

    pub inline fn bumpPackedAge(prev_age: u32, tick: u32) u32 {
        return packAge(tick, ageFreq(prev_age) +| 1);
    }

    /// Power-of-two doorkeeper bit width scaled cleanly with `rows` (`4M–64M` bits = `0.5–8 MiB` for `1M–16M` rows).
    pub fn doorkeeperBitsFor(rows: u64) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        const clamped = std.math.clamp(n *| 4, DOORKEEPER_MIN_BITS, DOORKEEPER_MAX_BITS);
        return std.math.ceilPowerOfTwo(u64, clamped) catch DOORKEEPER_MAX_BITS;
    }

    /// Host bytes held by the compact doorkeeper bitset for `rows`.
    pub fn doorkeeperBytesFor(rows: u64) u64 {
        return doorkeeperBitsFor(rows) / 8;
    }

    /// Host bytes for the cache owner, keys, ages, weight payload, optional scale payload,
    /// and the compact doorkeeper bitset.
    pub fn bytesFor(rows: u64, wl: u32, sl: u32) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        return @sizeOf(RowCache) +| n *| (@as(u64, wl) + @as(u64, sl) + 8) +| doorkeeperBytesFor(n);
    }

    // Commit the budgeted payload at load so random cold fills don't fault it in.
    // The allocator can return a partial first page. Only inserted rows are readable.
    fn touchPages(payload: []u8) void {
        if (payload.len == 0) return;
        const page = std.heap.pageSize();
        const bytes: [*]volatile u8 = payload.ptr;
        bytes[0] = 0;
        var offset = page - @intFromPtr(payload.ptr) % page;
        while (offset < payload.len) : (offset += page) bytes[offset] = 0;
    }

    pub fn init(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) !RowCache {
        const n: usize = @intCast(rows / WAYS * WAYS);
        if (n == 0) return error.EngramRowCacheEmpty;
        const filter_bits = doorkeeperBitsFor(n);
        const filter_words: usize = @intCast(filter_bits / 64);
        const gen_bits = filter_bits / 2;
        const nsets: u32 = @intCast(n / WAYS);
        const nsets_pow2 = std.math.isPowerOfTwo(nsets);
        const nsets_mask: u32 = if (nsets_pow2) nsets - 1 else 0;
        const nsets_shift: u6 = if (nsets_pow2) 0 else @intCast(31 - @clz(nsets));
        const nsets_rcp: u64 = if (nsets_pow2) 0 else (@as(u64, 1) << (@as(u6, 32) + nsets_shift)) / @as(u64, nsets);
        var self: RowCache = .{
            .gpa = gpa,
            .keys = &.{},
            .ages = &.{},
            .w = &.{},
            .s = &.{},
            .filter = &.{},
            .filter_mask = gen_bits - 1,
            .empty_slots = n,
            .nsets = nsets,
            .nsets_mask = nsets_mask,
            .nsets_rcp = nsets_rcp,
            .nsets_shift = nsets_shift,
            .nsets_pow2 = nsets_pow2,
            .wl = wl,
            .sl = sl,
        };
        errdefer self.deinit();
        self.keys = try gpa.alloc(u32, n);
        @memset(self.keys, EMPTY);
        self.ages = try gpa.alloc(u32, n);
        @memset(self.ages, 0);
        if (wl > 0) self.w = try gpa.alloc(u8, n * @as(usize, wl));
        if (sl > 0) self.s = try gpa.alloc(u8, n * @as(usize, sl));
        self.filter = try gpa.alloc(u64, filter_words);
        @memset(self.filter, 0);
        touchPages(self.w);
        touchPages(self.s);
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
        if (self.keys.len > 0) self.gpa.free(self.keys);
        if (self.ages.len > 0) self.gpa.free(self.ages);
        if (self.w.len > 0) self.gpa.free(self.w);
        if (self.s.len > 0) self.gpa.free(self.s);
        if (self.filter.len > 0) self.gpa.free(self.filter);
    }

    pub fn lock(self: *RowCache) void {
        self.mu.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
    }

    pub fn unlock(self: *RowCache) void {
        self.mu.unlock(std.Io.Threaded.global_single_threaded.io());
    }

    /// Fibonacci hash-mixed set index via power-of-2 mask or exact 32-bit reciprocal (zero `udiv`,
    /// bit-exact parity with `@as(usize, spread) % nsets`).
    pub inline fn setIndex(self: *const RowCache, id: u32) usize {
        const mixed: u32 = id *% 0x9E37_79B1;
        const spread: u32 = mixed ^ (mixed >> 16);
        if (self.nsets_pow2) return @as(usize, spread & self.nsets_mask);
        const q: u64 = ((@as(u64, spread) * self.nsets_rcp) >> 32) >> self.nsets_shift;
        const r: u64 = @as(u64, spread) - q * @as(u64, self.nsets);
        return @intCast(if (r >= self.nsets) r - self.nsets else r);
    }

    fn set(self: *const RowCache, id: u32) usize {
        return self.setIndex(id) * WAYS;
    }

    fn findInSet(self: *const RowCache, base: usize, id: u32) ?usize {
        if (id == EMPTY) return null;
        const kv: VecU32 = self.keys[base..][0..WAYS].*;
        const eq = kv == @as(VecU32, @splat(id));
        return if (std.simd.firstTrue(eq)) |lane| base + @as(usize, lane) else null;
    }

    fn find(self: *const RowCache, id: u32) ?usize {
        if (id == EMPTY) return null;
        return self.findInSet(self.set(id), id);
    }

    inline fn prefetchKeyBase(self: *const RowCache, base: usize) void {
        // Locality 3 (`prfm pldl1keep` on ARM64 / `prefetcht0` on x86-64) pulls the 8-way key set
        // into L1D/L2; lower locality hints (`pldl3keep`) do not hide L2/SLC/DRAM stalls on Apple Silicon.
        @prefetch(&self.keys[base], .{ .rw = .read, .locality = 3, .cache = .data });
    }

    inline fn prefetchKeySet(self: *const RowCache, id: u32) void {
        if (id == EMPTY) return;
        self.prefetchKeyBase(self.set(id));
    }

    /// Probes all `WAYS` keys in the set at `base` in one `@Vector(WAYS, u32)` load.
    /// Caller guarantees `id != EMPTY`. Returns `.present` if `id` is already cached,
    /// `.empty` with the lowest-index `EMPTY` slot if one exists, or `.full` otherwise.
    fn probeSet(self: *const RowCache, base: usize, id: u32) SetProbe {
        std.debug.assert(id != EMPTY);
        const kv: VecU32 = self.keys[base..][0..WAYS].*;
        if (@reduce(.Or, kv == @as(VecU32, @splat(id)))) return .present;
        if (std.simd.firstTrue(kv == @as(VecU32, @splat(EMPTY)))) |lane| {
            return .{ .empty = base + @as(usize, lane) };
        }
        return .full;
    }

    /// Exact comptime reciprocals for `(@as(u64, dist) << 8) / (freq + 1)` across all 24-bit `dist`
    /// and 8-bit `freq`: `(@as(u64, dist) * victim_rcp[freq]) >> 32` is bit-exact with zero `udiv`
    /// and never overflows `u64` (`(2^24 - 1) * 2^40 < 2^64`).
    const victim_rcp: [256]u64 = blk: {
        @setEvalBranchQuota(2000);
        var tbl: [256]u64 = undefined;
        for (0..256) |freq| {
            const d: u64 = freq + 1;
            tbl[freq] = ((@as(u64, 1) << 40) + d - 1) / d;
        }
        break :blk tbl;
    };

    inline fn victimScore(now: u32, packed_age: u32) u64 {
        const dist: u64 = (now -% (packed_age & AGE_TICK_MASK)) & AGE_TICK_MASK;
        const freq: usize = packed_age >> AGE_FREQ_SHIFT;
        return (dist * victim_rcp[freq]) >> 32;
    }

    /// Returns the lowest-index slot in `base..base + WAYS` with the highest frequency-weighted eviction score
    /// `(24-bit wrapping recency distance << 8) / (8-bit LFU freq + 1)`. Reduces to exact 24-bit LRU on equal freq.
    fn oldestVictim(self: *const RowCache, base: usize) usize {
        const now: u32 = self.tick & AGE_TICK_MASK;
        const ages = self.ages[base..][0..WAYS];
        var best_lane: usize = 0;
        var best_score: u64 = victimScore(now, ages[0]);
        inline for (1..WAYS) |lane| {
            const score = victimScore(now, ages[lane]);
            if (score > best_score) {
                best_score = score;
                best_lane = lane;
            }
        }
        return base + best_lane;
    }

    fn bump(self: *RowCache, slot: usize) void {
        self.tick = (self.tick +% 1) & AGE_TICK_MASK;
        self.ages[slot] = bumpPackedAge(self.ages[slot], self.tick);
    }

    fn bumpInsert(self: *RowCache, slot: usize) void {
        self.tick = (self.tick +% 1) & AGE_TICK_MASK;
        self.ages[slot] = packAge(self.tick, 1);
    }

    fn doorkeeperMix(id: u32) struct { b0: u64, b1: u64 } {
        var h: u64 = @as(u64, id) +% 0x9E37_79B9_7F4A_7C15;
        h = (h ^ (h >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        h = (h ^ (h >> 27)) *% 0x94D0_49BB_1331_11EB;
        h = h ^ (h >> 31);
        const b0 = h;
        const b1 = (h >> 32) ^ (h *% 0x517C_C1B7_2722_0A95);
        return .{ .b0 = b0, .b1 = b1 };
    }

    /// Dual-generation decaying doorkeeper (same RAM budget, split into active + previous half):
    /// returns `true` if `id` was sighted in either generation (promoting previous hits into active),
    /// otherwise records `id` in active and rotates generations past ~33% fill (zero amnesia cliff).
    fn doorkeeperTestAndSet(self: *RowCache, id: u32) bool {
        const gen_words = self.filter.len / 2;
        if (gen_words == 0) return true;
        const m = doorkeeperMix(id);
        const bit0 = m.b0 & self.filter_mask;
        const bit1 = m.b1 & self.filter_mask;
        const wi0: usize = @intCast(bit0 >> 6);
        const wi1: usize = @intCast(bit1 >> 6);
        const m0: u64 = @as(u64, 1) << @intCast(bit0 & 63);
        const m1: u64 = @as(u64, 1) << @intCast(bit1 & 63);

        const cur = self.filter[@as(usize, self.active_gen) * gen_words ..][0..gen_words];
        if ((cur[wi0] & m0) != 0 and (cur[wi1] & m1) != 0) return true;

        const prev = self.filter[@as(usize, self.active_gen ^ 1) * gen_words ..][0..gen_words];
        const in_prev = (prev[wi0] & m0) != 0 and (prev[wi1] & m1) != 0;

        if ((cur[wi0] & m0) == 0) {
            cur[wi0] |= m0;
            self.filter_bits_set += 1;
        }
        if ((cur[wi1] & m1) == 0) {
            cur[wi1] |= m1;
            self.filter_bits_set += 1;
        }
        const gen_bits: u64 = @as(u64, gen_words) * 64;
        if (self.filter_bits_set * 3 >= gen_bits) {
            self.active_gen ^= 1;
            const next_cur = self.filter[@as(usize, self.active_gen) * gen_words ..][0..gen_words];
            @memset(next_cur, 0);
            self.filter_bits_set = 0;
            self.filter_resets += 1;
            next_cur[wi0] |= m0;
            self.filter_bits_set += 1;
            if ((next_cur[wi1] & m1) == 0) {
                next_cur[wi1] |= m1;
                self.filter_bits_set += 1;
            }
        }
        return in_prev;
    }

    /// Lock-held check for whether every row id in `ids` is currently cached (no mutation or stat updates).
    pub fn hasAll(self: *RowCache, ids: []const u32) bool {
        self.lock();
        defer self.unlock();
        const parts = hostParts(ids.len);
        if (parts <= 1) {
            if (self.keys.len >= PREFETCH_MIN_KEYS and ids.len > PREFETCH_DIST) {
                for (ids, 0..) |id, i| {
                    if (i + PREFETCH_DIST < ids.len) self.prefetchKeySet(ids[i + PREFETCH_DIST]);
                    if (self.find(id) == null) return false;
                }
                return true;
            }
            for (ids) |id| if (self.find(id) == null) return false;
            return true;
        }
        const Probe = struct {
            missed: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
            cache: *const RowCache align(std.atomic.cache_line),
            ids: []const u32,
            fn run(p: *@This(), part: usize, nparts: usize) void {
                const lo = part * p.ids.len / nparts;
                const hi = (part + 1) * p.ids.len / nparts;
                const slice = p.ids[lo..hi];
                if (p.cache.keys.len >= PREFETCH_MIN_KEYS and slice.len > PREFETCH_DIST) {
                    for (slice, 0..) |id, idx| {
                        if (p.missed.load(.monotonic)) return;
                        if (idx + PREFETCH_DIST < slice.len) p.cache.prefetchKeySet(slice[idx + PREFETCH_DIST]);
                        if (p.cache.find(id) == null) return p.missed.store(true, .monotonic);
                    }
                } else {
                    for (slice) |id| {
                        if (p.missed.load(.monotonic)) return;
                        if (p.cache.find(id) == null) return p.missed.store(true, .monotonic);
                    }
                }
            }
        };
        var probe: Probe = .{ .cache = self, .ids = ids };
        fanOut(parts, &probe, Probe.run);
        return !probe.missed.load(.monotonic);
    }

    const ScaleMode = enum { none, inline_s, ram_s };

    inline fn scaleMode(self: *const RowCache, sdim: u32) ScaleMode {
        if (self.sl > 0) return .inline_s;
        if (sdim > 0) return .ram_s;
        return .none;
    }

    fn probeSerialSlotsMode(
        self: *const RowCache,
        comptime do_prefetch: bool,
        comptime check_ram_scale: bool,
        ids: []const u32,
        slots: []u32,
        max_scale_id: usize,
    ) bool {
        if (comptime do_prefetch) {
            const pre_end = ids.len - PREFETCH_DIST;
            for (ids[0..pre_end], slots[0..pre_end], 0..) |id, *slot_out, i| {
                self.prefetchKeySet(ids[i + PREFETCH_DIST]);
                const slot = self.find(id) orelse return false;
                if (comptime check_ram_scale) if (id >= max_scale_id) return false;
                slot_out.* = @intCast(slot);
            }
            for (ids[pre_end..], slots[pre_end..]) |id, *slot_out| {
                const slot = self.find(id) orelse return false;
                if (comptime check_ram_scale) if (id >= max_scale_id) return false;
                slot_out.* = @intCast(slot);
            }
            return true;
        }
        for (ids, slots) |id, *slot_out| {
            const slot = self.find(id) orelse return false;
            if (comptime check_ram_scale) if (id >= max_scale_id) return false;
            slot_out.* = @intCast(slot);
        }
        return true;
    }

    inline fn probeSerialSlotsLocked(
        self: *const RowCache,
        comptime do_prefetch: bool,
        ids: []const u32,
        slots: []u32,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) bool {
        if (sdim > 0 and self.sl == 0) {
            const max_scale_id = scales_ram.?.rows;
            return self.probeSerialSlotsMode(do_prefetch, true, ids, slots, max_scale_id);
        }
        return self.probeSerialSlotsMode(do_prefetch, false, ids, slots, 0);
    }

    fn probeAllSlotsLocked(
        self: *const RowCache,
        parts: usize,
        ids: []const u32,
        slots: []u32,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) bool {
        if (parts <= 1) {
            if (self.keys.len >= PREFETCH_MIN_KEYS and ids.len > PREFETCH_DIST) {
                return self.probeSerialSlotsLocked(true, ids, slots, scales_ram, sdim);
            }
            return self.probeSerialSlotsLocked(false, ids, slots, scales_ram, sdim);
        }
        const check_ram = sdim > 0 and self.sl == 0;
        const max_scale_id: usize = if (check_ram) scales_ram.?.rows else 0;
        const Probe = struct {
            missed: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
            cache: *const RowCache align(std.atomic.cache_line),
            ids: []const u32,
            slots: []u32,
            max_scale_id: usize,
            check_ram: bool,

            fn scan(p: *@This(), comptime do_prefetch: bool, comptime check_ram_scale: bool, slice: []const u32, slot_slice: []u32) void {
                if (comptime do_prefetch) {
                    const pre_end = slice.len - PREFETCH_DIST;
                    for (slice[0..pre_end], slot_slice[0..pre_end], 0..) |id, *slot_out, idx| {
                        if (p.missed.load(.monotonic)) return;
                        p.cache.prefetchKeySet(slice[idx + PREFETCH_DIST]);
                        const slot = p.cache.find(id) orelse return p.missed.store(true, .monotonic);
                        if (comptime check_ram_scale) if (id >= p.max_scale_id) return p.missed.store(true, .monotonic);
                        slot_out.* = @intCast(slot);
                    }
                    for (slice[pre_end..], slot_slice[pre_end..]) |id, *slot_out| {
                        if (p.missed.load(.monotonic)) return;
                        const slot = p.cache.find(id) orelse return p.missed.store(true, .monotonic);
                        if (comptime check_ram_scale) if (id >= p.max_scale_id) return p.missed.store(true, .monotonic);
                        slot_out.* = @intCast(slot);
                    }
                    return;
                }
                for (slice, slot_slice) |id, *slot_out| {
                    if (p.missed.load(.monotonic)) return;
                    const slot = p.cache.find(id) orelse return p.missed.store(true, .monotonic);
                    if (comptime check_ram_scale) if (id >= p.max_scale_id) return p.missed.store(true, .monotonic);
                    slot_out.* = @intCast(slot);
                }
            }

            fn run(p: *@This(), part: usize, nparts: usize) void {
                const lo = part * p.ids.len / nparts;
                const hi = (part + 1) * p.ids.len / nparts;
                const slice = p.ids[lo..hi];
                const slot_slice = p.slots[lo..hi];
                const do_pre = p.cache.keys.len >= PREFETCH_MIN_KEYS and slice.len > PREFETCH_DIST;
                if (do_pre) {
                    if (p.check_ram) p.scan(true, true, slice, slot_slice) else p.scan(true, false, slice, slot_slice);
                } else {
                    if (p.check_ram) p.scan(false, true, slice, slot_slice) else p.scan(false, false, slice, slot_slice);
                }
            }
        };
        var probe: Probe = .{ .cache = self, .ids = ids, .slots = slots, .max_scale_id = max_scale_id, .check_ram = check_ram };
        fanOut(parts, &probe, Probe.run);
        return !probe.missed.load(.monotonic);
    }

    fn copyFromSlotsSerialMode(
        self: *RowCache,
        comptime do_prefetch: bool,
        comptime has_w: bool,
        comptime mode: ScaleMode,
        ids: []const u32,
        slots: []const u32,
        w: []u8,
        s: []u8,
        ram: *const ScaleBuf,
        sdim: u32,
    ) void {
        const wl = self.wl;
        const sl = self.sl;
        var tick = self.tick;
        const pre_end: usize = if (comptime do_prefetch and has_w) ids.len - PREFETCH_DIST else 0;
        if (comptime do_prefetch and has_w) {
            for (ids[0..pre_end], slots[0..pre_end], 0..) |id, slot32, i| {
                const next_slot: usize = slots[i + PREFETCH_DIST];
                @prefetch(&self.w[next_slot * wl], .{ .rw = .read, .locality = 1, .cache = .data });
                const slot: usize = slot32;
                tick = (tick +% 1) & AGE_TICK_MASK;
                self.ages[slot] = bumpPackedAge(self.ages[slot], tick);
                io_util.fastCopy(w[i * wl ..][0..wl], self.w[slot * wl ..][0..wl]);
                switch (comptime mode) {
                    .inline_s => io_util.fastCopy(s[i * sl ..][0..sl], self.s[slot * sl ..][0..sl]),
                    .ram_s => ram.readRow(id, s[i * sdim ..][0..sdim]),
                    .none => {},
                }
            }
        }
        for (ids[pre_end..], slots[pre_end..], pre_end..) |id, slot32, i| {
            const slot: usize = slot32;
            tick = (tick +% 1) & AGE_TICK_MASK;
            self.ages[slot] = bumpPackedAge(self.ages[slot], tick);
            if (comptime has_w) io_util.fastCopy(w[i * wl ..][0..wl], self.w[slot * wl ..][0..wl]);
            switch (comptime mode) {
                .inline_s => io_util.fastCopy(s[i * sl ..][0..sl], self.s[slot * sl ..][0..sl]),
                .ram_s => ram.readRow(id, s[i * sdim ..][0..sdim]),
                .none => {},
            }
        }
        self.tick = tick;
        self.hits += ids.len;
    }

    inline fn copyFromSlotsSerialLocked(
        self: *RowCache,
        comptime do_prefetch: bool,
        ids: []const u32,
        slots: []const u32,
        w: []u8,
        s: []u8,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) void {
        const mode = self.scaleMode(sdim);
        const ram: *const ScaleBuf = if (mode == .ram_s) scales_ram.? else undefined;
        if (self.wl > 0) {
            switch (mode) {
                .none => self.copyFromSlotsSerialMode(do_prefetch, true, .none, ids, slots, w, s, ram, sdim),
                .inline_s => self.copyFromSlotsSerialMode(do_prefetch, true, .inline_s, ids, slots, w, s, ram, sdim),
                .ram_s => self.copyFromSlotsSerialMode(do_prefetch, true, .ram_s, ids, slots, w, s, ram, sdim),
            }
        } else {
            switch (mode) {
                .none => self.copyFromSlotsSerialMode(do_prefetch, false, .none, ids, slots, w, s, ram, sdim),
                .inline_s => self.copyFromSlotsSerialMode(do_prefetch, false, .inline_s, ids, slots, w, s, ram, sdim),
                .ram_s => self.copyFromSlotsSerialMode(do_prefetch, false, .ram_s, ids, slots, w, s, ram, sdim),
            }
        }
    }

    fn copyFromSlotsLocked(
        self: *RowCache,
        parts: usize,
        ids: []const u32,
        slots: []const u32,
        w: []u8,
        s: []u8,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) void {
        if (parts <= 1) {
            if (self.keys.len >= PREFETCH_MIN_KEYS and ids.len > PREFETCH_DIST) {
                self.copyFromSlotsSerialLocked(true, ids, slots, w, s, scales_ram, sdim);
            } else {
                self.copyFromSlotsSerialLocked(false, ids, slots, w, s, scales_ram, sdim);
            }
            return;
        }
        const base_tick = self.tick;
        const mode = self.scaleMode(sdim);
        const ram_slice: *const ScaleBuf = if (mode == .ram_s) scales_ram.? else undefined;
        const Copy = struct {
            cache: *RowCache,
            ids: []const u32,
            slots: []const u32,
            w: []u8,
            s: []u8,
            ram: *const ScaleBuf,
            sdim: u32,
            mode: ScaleMode,
            base_tick: u32,
            fn copySliceMode(
                c: *const @This(),
                comptime do_prefetch: bool,
                comptime has_w: bool,
                comptime smode: ScaleMode,
                slice: []const u32,
                slot_slice: []const u32,
                lo: usize,
            ) void {
                const wl = c.cache.wl;
                const sl = c.cache.sl;
                const pre_end: usize = if (comptime do_prefetch and has_w) slice.len - PREFETCH_DIST else 0;
                if (comptime do_prefetch and has_w) {
                    for (slice[0..pre_end], slot_slice[0..pre_end], lo.., 0..) |id, slot32, i, idx| {
                        const next_slot: usize = slot_slice[idx + PREFETCH_DIST];
                        @prefetch(&c.cache.w[next_slot * wl], .{ .rw = .read, .locality = 1, .cache = .data });
                        const slot: usize = slot32;
                        io_util.fastCopy(c.w[i * wl ..][0..wl], c.cache.w[slot * wl ..][0..wl]);
                        switch (comptime smode) {
                            .inline_s => io_util.fastCopy(c.s[i * sl ..][0..sl], c.cache.s[slot * sl ..][0..sl]),
                            .ram_s => c.ram.readRow(id, c.s[i * c.sdim ..][0..c.sdim]),
                            .none => {},
                        }
                    }
                }
                for (slice[pre_end..], slot_slice[pre_end..], lo + pre_end..) |id, slot32, i| {
                    const slot: usize = slot32;
                    if (comptime has_w) io_util.fastCopy(c.w[i * wl ..][0..wl], c.cache.w[slot * wl ..][0..wl]);
                    switch (comptime smode) {
                        .inline_s => io_util.fastCopy(c.s[i * sl ..][0..sl], c.cache.s[slot * sl ..][0..sl]),
                        .ram_s => c.ram.readRow(id, c.s[i * c.sdim ..][0..c.sdim]),
                        .none => {},
                    }
                }
            }
            inline fn copySlice(c: *const @This(), comptime do_prefetch: bool, slice: []const u32, slot_slice: []const u32, lo: usize) void {
                if (c.cache.wl > 0) {
                    switch (c.mode) {
                        .none => c.copySliceMode(do_prefetch, true, .none, slice, slot_slice, lo),
                        .inline_s => c.copySliceMode(do_prefetch, true, .inline_s, slice, slot_slice, lo),
                        .ram_s => c.copySliceMode(do_prefetch, true, .ram_s, slice, slot_slice, lo),
                    }
                } else {
                    switch (c.mode) {
                        .none => c.copySliceMode(do_prefetch, false, .none, slice, slot_slice, lo),
                        .inline_s => c.copySliceMode(do_prefetch, false, .inline_s, slice, slot_slice, lo),
                        .ram_s => c.copySliceMode(do_prefetch, false, .ram_s, slice, slot_slice, lo),
                    }
                }
            }
            fn run(c: *const @This(), part: usize, nparts: usize) void {
                std.debug.assert(std.math.isPowerOfTwo(nparts));
                const lo = part * c.ids.len / nparts;
                const hi = (part + 1) * c.ids.len / nparts;
                const slice = c.ids[lo..hi];
                const slot_slice = c.slots[lo..hi];
                if (c.cache.keys.len >= PREFETCH_MIN_KEYS and slice.len > PREFETCH_DIST) {
                    c.copySlice(true, slice, slot_slice, lo);
                } else {
                    c.copySlice(false, slice, slot_slice, lo);
                }
                const part_mask = nparts - 1;
                for (c.slots, 1..) |slot32, step| {
                    const slot: usize = slot32;
                    if (((slot >> 3) & part_mask) == part) {
                        c.cache.ages[slot] = bumpPackedAge(c.cache.ages[slot], c.base_tick +% @as(u32, @truncate(step)));
                    }
                }
            }
        };
        const copy: Copy = .{ .cache = self, .ids = ids, .slots = slots, .w = w, .s = s, .ram = ram_slice, .sdim = sdim, .mode = mode, .base_tick = base_tick };
        fanOut(parts, &copy, Copy.run);
        self.tick = (base_tick +% @as(u32, @truncate(ids.len))) & AGE_TICK_MASK;
        self.hits += ids.len;
    }

    fn probeAllNoSlotsLocked(self: *const RowCache, ids: []const u32, scales_ram: ?*const ScaleBuf, sdim: u32) bool {
        for (ids) |id| {
            if (self.find(id) == null) return false;
            if (sdim > 0 and self.sl == 0) {
                if (id >= scales_ram.?.rows) return false;
            }
        }
        return true;
    }

    fn copyNoSlotsLocked(self: *RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?*const ScaleBuf, sdim: u32) void {
        const wl = self.wl;
        const sl = self.sl;
        for (ids, 0..) |id, i| {
            const slot = self.find(id).?;
            self.bump(slot);
            if (wl > 0) io_util.fastCopy(w[i * wl ..][0..wl], self.w[slot * wl ..][0..wl]);
            if (sl > 0) {
                io_util.fastCopy(s[i * sl ..][0..sl], self.s[slot * sl ..][0..sl]);
            } else if (sdim > 0) {
                scales_ram.?.readRow(id, s[i * sdim ..][0..sdim]);
            }
        }
        self.hits += ids.len;
    }

    /// Copies all rows of `ids` into `w` and `s` iff every id is resident in the cache; on any miss returns `false`
    /// with zero stat mutation so the caller can fall back to `Table.read` without double-counting.
    pub fn tryLookupAll(self: *RowCache, ids: []const u32, w: []u8, s: []u8) bool {
        return self.tryLookupAllWithScales(ids, w, s, null, 0);
    }

    /// Like `tryLookupAll`, sourcing scale bytes from `scales_ram` when `self.sl == 0` and `sdim > 0`.
    pub fn tryLookupAllWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?*const ScaleBuf, sdim: u32) bool {
        if (sdim > 0 and self.sl == 0 and scales_ram == null) return false;
        self.lock();
        defer self.unlock();
        const n = ids.len;
        const parts = hostParts(n);
        var stack_slots: [TRY_LOOKUP_STACK_SLOTS]u32 = undefined;
        const use_slots = self.keys.len <= std.math.maxInt(u32);
        const heap_slots = if (use_slots and n > stack_slots.len) self.gpa.alloc(u32, n) catch null else null;
        defer if (heap_slots) |h| self.gpa.free(h);
        const slots_opt: ?[]u32 = if (!use_slots)
            null
        else if (n <= stack_slots.len)
            stack_slots[0..n]
        else
            heap_slots;
        if (slots_opt) |slots| {
            if (!self.probeAllSlotsLocked(parts, ids, slots, scales_ram, sdim)) return false;
            self.copyFromSlotsLocked(parts, ids, slots, w, s, scales_ram, sdim);
            return true;
        }
        if (!self.probeAllNoSlotsLocked(ids, scales_ram, sdim)) return false;
        self.copyNoSlotsLocked(ids, w, s, scales_ram, sdim);
        return true;
    }

    /// Single-pass cached lookup that probes once under `mu`, returns `null` immediately on any miss
    /// (zero `w`/`s` allocation and zero stat/tick mutation), and on full hit allocates `w`/`s` and
    /// copies directly from the probed slots via `io_util.fastCopy`.
    pub fn tryLookupAllAllocWithScales(
        self: *RowCache,
        gpa: std.mem.Allocator,
        ids: []const u32,
        w_row: u32,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) !?CachedRaw {
        if (sdim > 0 and self.sl == 0 and scales_ram == null) return null;
        self.lock();
        defer self.unlock();
        const n = ids.len;
        const parts = hostParts(n);
        var stack_slots: [TRY_LOOKUP_STACK_SLOTS]u32 = undefined;
        const use_slots = self.keys.len <= std.math.maxInt(u32);
        const heap_slots = if (use_slots and n > stack_slots.len) self.gpa.alloc(u32, n) catch null else null;
        defer if (heap_slots) |h| self.gpa.free(h);
        const slots_opt: ?[]u32 = if (!use_slots)
            null
        else if (n <= stack_slots.len)
            stack_slots[0..n]
        else
            heap_slots;
        if (slots_opt) |slots| {
            if (!self.probeAllSlotsLocked(parts, ids, slots, scales_ram, sdim)) return null;
            const w = try gpa.alignedAlloc(u8, .@"4", n * w_row);
            errdefer gpa.free(w);
            const sc = try gpa.alignedAlloc(u8, .@"4", n * sdim);
            errdefer gpa.free(sc);
            self.copyFromSlotsLocked(parts, ids, slots, w, sc, scales_ram, sdim);
            return .{ .w = w, .s = sc };
        }
        if (!self.probeAllNoSlotsLocked(ids, scales_ram, sdim)) return null;
        const w = try gpa.alignedAlloc(u8, .@"4", n * w_row);
        errdefer gpa.free(w);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * sdim);
        errdefer gpa.free(sc);
        self.copyNoSlotsLocked(ids, w, sc, scales_ram, sdim);
        return .{ .w = w, .s = sc };
    }

    fn lookupWithScalesMode(
        self: *RowCache,
        comptime do_prefetch: bool,
        comptime has_w: bool,
        comptime mode: ScaleMode,
        ids: []const u32,
        w: []u8,
        s: []u8,
        missed: []u32,
        ram: *const ScaleBuf,
        sdim: u32,
        max_scale_id: usize,
    ) usize {
        const wl = self.wl;
        const sl = self.sl;
        var k: usize = 0;
        const pre_end: usize = if (comptime do_prefetch) ids.len - PREFETCH_DIST else 0;
        if (comptime do_prefetch) {
            for (ids[0..pre_end], 0..) |id, i| {
                self.prefetchKeySet(ids[i + PREFETCH_DIST]);
                const slot = self.find(id) orelse {
                    missed[k] = @intCast(i);
                    k += 1;
                    continue;
                };
                switch (comptime mode) {
                    .ram_s => {
                        if (id >= max_scale_id) {
                            missed[k] = @intCast(i);
                            k += 1;
                            continue;
                        }
                        ram.readRow(id, s[i * sdim ..][0..sdim]);
                    },
                    .inline_s => io_util.fastCopy(s[i * sl ..][0..sl], self.s[slot * sl ..][0..sl]),
                    .none => {},
                }
                self.bump(slot);
                if (comptime has_w) io_util.fastCopy(w[i * wl ..][0..wl], self.w[slot * wl ..][0..wl]);
            }
        }
        for (ids[pre_end..], pre_end..) |id, i| {
            const slot = self.find(id) orelse {
                missed[k] = @intCast(i);
                k += 1;
                continue;
            };
            switch (comptime mode) {
                .ram_s => {
                    if (id >= max_scale_id) {
                        missed[k] = @intCast(i);
                        k += 1;
                        continue;
                    }
                    ram.readRow(id, s[i * sdim ..][0..sdim]);
                },
                .inline_s => io_util.fastCopy(s[i * sl ..][0..sl], self.s[slot * sl ..][0..sl]),
                .none => {},
            }
            self.bump(slot);
            if (comptime has_w) io_util.fastCopy(w[i * wl ..][0..wl], self.w[slot * wl ..][0..wl]);
        }
        self.hits += ids.len - k;
        self.misses += k;
        return k;
    }

    inline fn lookupWithScalesLocked(
        self: *RowCache,
        comptime do_prefetch: bool,
        ids: []const u32,
        w: []u8,
        s: []u8,
        missed: []u32,
        scales_ram: ?*const ScaleBuf,
        sdim: u32,
    ) usize {
        const mode = self.scaleMode(sdim);
        if (mode == .ram_s and scales_ram == null) {
            for (0..ids.len) |i| missed[i] = @intCast(i);
            self.misses += ids.len;
            return ids.len;
        }
        const ram: *const ScaleBuf = if (mode == .ram_s) scales_ram.? else undefined;
        const max_scale_id: usize = if (mode == .ram_s) ram.rows else 0;
        if (self.wl > 0) {
            return switch (mode) {
                .none => self.lookupWithScalesMode(do_prefetch, true, .none, ids, w, s, missed, ram, sdim, max_scale_id),
                .inline_s => self.lookupWithScalesMode(do_prefetch, true, .inline_s, ids, w, s, missed, ram, sdim, max_scale_id),
                .ram_s => self.lookupWithScalesMode(do_prefetch, true, .ram_s, ids, w, s, missed, ram, sdim, max_scale_id),
            };
        }
        return switch (mode) {
            .none => self.lookupWithScalesMode(do_prefetch, false, .none, ids, w, s, missed, ram, sdim, max_scale_id),
            .inline_s => self.lookupWithScalesMode(do_prefetch, false, .inline_s, ids, w, s, missed, ram, sdim, max_scale_id),
            .ram_s => self.lookupWithScalesMode(do_prefetch, false, .ram_s, ids, w, s, missed, ram, sdim, max_scale_id),
        };
    }

    // The caller holds the cache lock across the join. Each worker owns a contiguous
    // output range and records slots in the existing miss buffer. Replay hits in
    // order so duplicate rows across workers get exactly the serial LFU and tick.
    fn lookupWideLocked(self: *RowCache, parts: usize, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?*const ScaleBuf, sdim: u32) usize {
        const Gather = struct {
            cache: *const RowCache,
            ids: []const u32,
            w: []u8,
            s: []u8,
            slots: []u32,
            ram: *const ScaleBuf,
            dim: usize,
            limit: usize,

            fn run(g: *const @This(), part: usize, count: usize) void {
                const c = g.cache;
                const bounds = partBounds(0, g.ids.len, part, count);
                for (bounds.lo..bounds.hi) |i| {
                    if (i + PREFETCH_DIST < bounds.hi) c.prefetchKeySet(g.ids[i + PREFETCH_DIST]);
                    const id = g.ids[i];
                    const slot = c.find(id) orelse {
                        g.slots[i] = EMPTY;
                        continue;
                    };
                    if (c.sl > 0) {
                        io_util.fastCopy(g.s[i * c.sl ..][0..c.sl], c.s[slot * c.sl ..][0..c.sl]);
                    } else if (g.dim > 0) {
                        if (id >= g.limit) {
                            g.slots[i] = EMPTY;
                            continue;
                        }
                        g.ram.readRow(id, g.s[i * g.dim ..][0..g.dim]);
                    }
                    if (c.wl > 0) io_util.fastCopy(g.w[i * c.wl ..][0..c.wl], c.w[slot * c.wl ..][0..c.wl]);
                    g.slots[i] = @intCast(slot);
                }
            }
        };
        const ram = scales_ram orelse undefined;
        const gather: Gather = .{ .cache = self, .ids = ids, .w = w, .s = s, .slots = missed, .ram = ram, .dim = sdim, .limit = if (scales_ram) |sb| sb.rows else 0 };
        fanOut(parts, &gather, Gather.run);
        var k: usize = 0;
        for (missed[0..ids.len], 0..) |slot, i| {
            if (slot == EMPTY) {
                missed[k] = @intCast(i);
                k += 1;
            } else self.bump(slot);
        }
        self.hits += ids.len - k;
        self.misses += k;
        return k;
    }

    /// Copies each cached row of `ids` into its row of `w` and `s`; the positions of the others go to `missed`, whose
    /// count it returns.
    pub fn lookup(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
        return self.lookupWithScales(ids, w, s, missed, null, 0);
    }

    /// Like `lookup`, sourcing scale bytes for hits from `scales_ram` when `self.sl == 0` and `sdim > 0`.
    pub fn lookupWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?*const ScaleBuf, sdim: u32) usize {
        self.lock();
        defer self.unlock();
        const parts = hostParts(ids.len);
        if (parts > 1 and missed.len >= ids.len and self.keys.len <= EMPTY) {
            return self.lookupWideLocked(parts, ids, w, s, missed, scales_ram, sdim);
        }
        if (self.keys.len >= PREFETCH_MIN_KEYS and ids.len > PREFETCH_DIST) {
            return self.lookupWithScalesLocked(true, ids, w, s, missed, scales_ram, sdim);
        }
        return self.lookupWithScalesLocked(false, ids, w, s, missed, scales_ram, sdim);
    }

    fn insertPairLocked(self: *RowCache, id: u32, w_src: []const u8, s_src: []const u8) void {
        if (id == EMPTY) return;
        const base = self.set(id);
        const slot = switch (self.probeSet(base, id)) {
            .present => return,
            .empty => |s| blk: {
                self.empty_slots -|= 1;
                break :blk s;
            },
            .full => blk: {
                if (!self.doorkeeperTestAndSet(id)) {
                    self.admit_rejects += 1;
                    return;
                }
                break :blk self.oldestVictim(base);
            },
        };
        self.keys[slot] = id;
        self.bumpInsert(slot);
        if (self.wl > 0) io_util.fastCopy(self.w[slot * self.wl ..][0..self.wl], w_src[0..self.wl]);
        if (self.sl > 0) io_util.fastCopy(self.s[slot * self.sl ..][0..self.sl], s_src[0..self.sl]);
    }

    inline fn insertSerialLocked(self: *RowCache, comptime do_prefetch: bool, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        for (missed, 0..) |i, idx| {
            if (comptime do_prefetch) {
                if (idx + PREFETCH_DIST < missed.len) self.prefetchKeySet(ids[missed[idx + PREFETCH_DIST]]);
            }
            const id = ids[i];
            const w_slice = if (self.wl > 0) w[i * self.wl ..][0..self.wl] else &.{};
            const s_slice = if (self.sl > 0) s[i * self.sl ..][0..self.sl] else &.{};
            self.insertPairLocked(id, w_slice, s_slice);
        }
    }

    /// Keeps the rows just read (positions `missed` of `ids`), filling cold `EMPTY` slots immediately on 1st sighting
    /// and gating evictions of full sets on the 2-hit doorkeeper. Partitions `EMPTY`-slot inserts across `hostParts`
    /// disjoint set stripes in parallel and finishes any full-set doorkeeper evictions serially under the lock.
    pub fn insert(self: *RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        self.lock();
        defer self.unlock();
        const parts = hostParts(missed.len);
        if (parts <= 1 or self.empty_slots == 0) {
            if (self.keys.len >= PREFETCH_MIN_KEYS and missed.len > PREFETCH_DIST) {
                self.insertSerialLocked(true, ids, missed, w, s);
            } else {
                self.insertSerialLocked(false, ids, missed, w, s);
            }
            return;
        }
        const nsets = self.keys.len / WAYS;
        const base_tick = self.tick;
        const Par = struct {
            any_full: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
            cache: *RowCache align(std.atomic.cache_line),
            ids: []const u32,
            missed: []const u32,
            w: []const u8,
            s: []const u8,
            nsets: usize,
            base_tick: u32,
            filled: [HOST_PARTS_MAX]usize = @splat(0),
            fn run(p: *@This(), part: usize, nparts: usize) void {
                std.debug.assert(std.math.isPowerOfTwo(nparts));
                const part_mask = nparts - 1;
                const wl = p.cache.wl;
                const sl = p.cache.sl;
                var local_full = false;
                var local_filled: usize = 0;
                for (p.missed, 1..) |i, step| {
                    const id = p.ids[i];
                    if (id == EMPTY) continue;
                    const si = p.cache.setIndex(id);
                    if ((si & part_mask) != part) continue;
                    const base = si * WAYS;
                    switch (p.cache.probeSet(base, id)) {
                        .present => continue,
                        .empty => |slot| {
                            p.cache.keys[slot] = id;
                            p.cache.ages[slot] = packAge(p.base_tick +% @as(u32, @truncate(step)), 1);
                            if (wl > 0) io_util.fastCopy(p.cache.w[slot * wl ..][0..wl], p.w[i * wl ..][0..wl]);
                            if (sl > 0) io_util.fastCopy(p.cache.s[slot * sl ..][0..sl], p.s[i * sl ..][0..sl]);
                            local_filled += 1;
                        },
                        .full => local_full = true,
                    }
                }
                p.filled[part] = local_filled;
                if (local_full) p.any_full.store(true, .monotonic);
            }
        };
        var par: Par = .{ .cache = self, .ids = ids, .missed = missed, .w = w, .s = s, .nsets = nsets, .base_tick = base_tick };
        fanOut(parts, &par, Par.run);
        var total_filled: usize = 0;
        for (par.filled[0..parts]) |f| total_filled += f;
        self.empty_slots -|= total_filled;
        self.tick = (base_tick +% @as(u32, @truncate(missed.len))) & AGE_TICK_MASK;
        if (par.any_full.load(.monotonic)) {
            if (self.keys.len >= PREFETCH_MIN_KEYS and missed.len > PREFETCH_DIST) {
                self.insertSerialLocked(true, ids, missed, w, s);
            } else {
                self.insertSerialLocked(false, ids, missed, w, s);
            }
        }
    }

    /// Caller holds `mu`. Looks up a single raw-payload row (`sl == 0`), updating LRU age and hit/miss counters.
    pub fn lookupRawLocked(self: *RowCache, id: u32) ?[]const u8 {
        const slot = self.find(id) orelse {
            self.misses += 1;
            return null;
        };
        self.bump(slot);
        self.hits += 1;
        return self.w[slot * self.wl ..][0..self.wl];
    }

    /// Caller holds `mu`. Looks up a signed `i64` row id (bounds-checked against `[0, EMPTY)`).
    pub fn lookupI64Locked(self: *RowCache, row: i64) ?[]const u8 {
        if (row < 0 or row >= EMPTY) {
            self.misses += 1;
            return null;
        }
        return self.lookupRawLocked(@intCast(row));
    }

    /// Caller holds `mu`. Inserts a single raw-payload row with 2-hit doorkeeper scan resistance on full sets.
    /// Only valid on scale-free (`sl == 0`) caches.
    pub fn insertRawLocked(self: *RowCache, id: u32, raw: []const u8) void {
        if (self.sl != 0 or raw.len < self.wl) return;
        self.insertPairLocked(id, raw[0..self.wl], &.{});
    }

    /// Caller holds `mu`. Inserts a signed `i64` raw-payload row (ignoring negative / `>= EMPTY` ids).
    pub fn insertI64Locked(self: *RowCache, row: i64, raw: []const u8) void {
        if (row < 0 or row >= EMPTY) return;
        self.insertRawLocked(@intCast(row), raw);
    }

    /// Acquires `mu` once and inserts `rows.len` packed raw-payload rows (`raw` laid out with stride `stride >= self.wl`).
    /// Preserves exact 2-hit doorkeeper / 8-way LRU semantics while amortizing lock contention across concurrent workers.
    pub fn insertBatchI64(self: *RowCache, rows: []const i64, raw: []const u8, stride: usize) void {
        if (rows.len == 0 or self.sl != 0 or stride < self.wl) return;
        self.lock();
        defer self.unlock();
        for (rows, 0..) |row, idx| {
            const off = std.math.mul(usize, idx, stride) catch break;
            if (self.wl > raw.len or off > raw.len - self.wl) break;
            self.insertI64Locked(row, raw[off..][0..self.wl]);
        }
    }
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

/// Sorts index positions `pos` by ascending `ids[p]` so shard `pread`s stream in ascending file-offset order.
pub fn sortPositionsByRowId(ids: []const u32, pos: []u32) void {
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

/// Default slow-read diagnostic heartbeat interval in `Prefetch.take`.
pub const default_heartbeat_ns: u64 = 5 * std.time.ns_per_s;
/// Default bounded wait deadline in `Prefetch.take` / `Prefetch.finish` before quarantining a wedged worker.
pub const default_timeout_ns: u64 = 30 * std.time.ns_per_s;

pub fn awakeNowNs(io: std.Io) u64 {
    const ns: i96 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

pub fn elapsedSince(io: std.Io, start: std.Io.Timestamp) u64 {
    const ns: i96 = start.untilNow(io, .awake).nanoseconds;
    return @intCast(@max(@as(i96, 0), ns));
}

pub const DiagSnap = struct {
    layer: u32,
    offset: u64,
    len: u32,
    elapsed_ms: u64,
    in_flight: u32,
};

/// Relaxed-atomic in-flight `pread` metadata per worker slot (cache-line isolated; zero hot-path locks,
/// allocations, or shared atomic RMWs).
pub const InFlightDiag = struct {
    const Slot = struct {
        active: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
        layer: std.atomic.Value(u32) = .init(0),
        offset: std.atomic.Value(u64) = .init(0),
        len: std.atomic.Value(u32) = .init(0),
        start_ns: std.atomic.Value(u64) = .init(0),
    };

    slots: [PAR_THREADS_MAX]Slot = @splat(.{}),

    pub fn beginBatch(self: *InFlightDiag, slot_idx: usize, layer: usize) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        const io = std.Io.Threaded.global_single_threaded.io();
        slot.layer.store(@intCast(layer), .monotonic);
        slot.offset.store(0, .monotonic);
        slot.len.store(0, .monotonic);
        slot.start_ns.store(awakeNowNs(io), .monotonic);
        slot.active.store(true, .release);
    }

    pub fn trackOp(self: *InFlightDiag, slot_idx: usize, off: u64, len: usize, refresh_clock: bool) void {
        const slot = &self.slots[slot_idx % PAR_THREADS_MAX];
        slot.offset.store(off, .monotonic);
        slot.len.store(@intCast(@min(len, std.math.maxInt(u32))), .monotonic);
        if (refresh_clock) {
            const io = std.Io.Threaded.global_single_threaded.io();
            slot.start_ns.store(awakeNowNs(io), .monotonic);
        }
    }

    pub fn end(self: *InFlightDiag, slot_idx: usize) void {
        self.slots[slot_idx % PAR_THREADS_MAX].active.store(false, .release);
    }

    pub fn snapshot(self: *const InFlightDiag, fallback_layer: usize, wait_elapsed_ns: u64, for_timeout: bool) DiagSnap {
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

/// Type-erased callback table for intrusive async prefetch jobs queued onto `PoolCore`.
pub const PrefetchVTable = struct {
    run_body: *const fn (node: *PrefetchNode, core: *PoolCore) void,
    retain: *const fn (node: *PrefetchNode) void,
    release: *const fn (node: *PrefetchNode) void,
    mark_ended: *const fn (node: *PrefetchNode) void,
    request_stop: *const fn (node: *PrefetchNode) void,
    is_ended: *const fn (node: *const PrefetchNode) bool,
};

/// Intrusive queue node embedded in `engram.Prefetch` so `PoolCore` stays decoupled and MLX-free.
pub const PrefetchNode = struct {
    vtable: *const PrefetchVTable,
    next: ?*PrefetchNode = null,
    pool: ?*ReadPool = null,
    core: ?*PoolCore = null,
    /// `true`: queued ahead of normal jobs (an imminent span's prefetch); the queue is stable,
    /// so FIFO holds within each class and results (row bytes) are unchanged either way.
    priority: bool = false,
};

/// Generic per-part worker callback for `PoolCore.runTasks` / `ReadPool.runTasks`.
pub const TaskFn = *const fn (ctx: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) bool;
pub const StopFn = *const fn (ctx: *anyopaque) bool;

/// Max concurrent prefetch runners per `PoolCore`: enough for an imminent-span job plus a
/// warm/ahead job to overlap, bounded so stray `part_busy` serialization stays cheap.
pub const PF_WORKERS_MAX: usize = 4;

/// Ref-counted worker group behind `ReadPool`. Swapped out on timeout so a Darwin kernel-blocked
/// `pread` can be quarantined without wedging callers, `Prefetch.finish`, or `ReadPool.destroy`.
/// Both the async prefetch runners and parallel part workers spawn lazily on first demand.
pub const PoolCore = struct {
    // Contended ref-count and independent lock heads isolated at `2 * cache_line` ahead of the
    // `cache_line`-aligned `gpa` sentinel so Zig's unstable alignment sort can never pack
    // unaligned state onto these lines.
    refs: std.atomic.Value(u32) align(2 * std.atomic.cache_line),
    pf_mu: std.Io.Mutex align(2 * std.atomic.cache_line) = .init,
    part_mu: std.Io.Mutex align(2 * std.atomic.cache_line) = .init,

    // Remaining allocator, lifecycle, and lock-guarded queue/worker fields.
    gpa: std.mem.Allocator align(std.atomic.cache_line),
    quarantined: std.atomic.Value(bool) = .init(false),

    pf_cv: std.Io.Condition = .init,
    pf_done_cv: std.Io.Condition = .init,
    pf_head: ?*PrefetchNode = null,
    pf_tail: ?*PrefetchNode = null,
    pf_stop: bool = false,
    /// All lazy `pfWorkerMain` runners on this queue (spawned in `submitPrefetch`): one runner
    /// serialized every joined prefetch FIFO, so L1 (needed after layer 0 only) waited behind
    /// L14 and any warm/ahead job queued ahead of it (c=4: L1 p95 5.2 ms vs L14's 49 ms total).
    pf_threads: [PF_WORKERS_MAX]?std.Thread = @splat(null),
    n_pf_workers: usize = 0,
    /// Runners currently inside `run_body` on this queue (guarded by `pf_mu`). A submit spawns one
    /// more runner iff every existing runner is busy: queue-nonempty is the wrong signal because a
    /// runner pops its job before running it, so a lone busy runner leaves `pf_head == null` while
    /// the next submit must still overlap instead of queueing behind the running job.
    pf_busy: usize = 0,
    pf_started_for_test: std.atomic.Value(u64) = .init(0),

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
        // Contended work-stealing cursor (`fetchAdd` across all workers) and failure latch,
        // isolated at `2 * cache_line` ahead of the `cache_line`-aligned `ctx` sentinel.
        next_part: std.atomic.Value(usize) align(2 * std.atomic.cache_line),
        failed: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
        ctx: *anyopaque align(std.atomic.cache_line),
        run_part: TaskFn,
        is_stopped: ?StopFn = null,
        parts: usize,
        wake_budget: usize = 0,
        active_workers: usize = 0,

        fn stopped(self: *const PartBatch) bool {
            return if (self.is_stopped) |f| f(self.ctx) else false;
        }
    };

    pub fn create(gpa: std.mem.Allocator) !*PoolCore {
        const self = try gpa.create(PoolCore);
        // 1 ref for `ReadPool`; each `pfWorkerMain` runner and part worker retains its own ref when lazily spawned.
        self.* = .{ .gpa = gpa, .refs = .init(1) };
        return self;
    }

    pub fn retain(self: *PoolCore) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn release(self: *PoolCore) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            const was_quarantined = self.quarantined.load(.acquire);
            gpa.destroy(self);
            if (comptime builtin.is_test) if (test_hooks.on_core_destroyed) |cb| cb(was_quarantined);
        }
    }

    /// Caller holds `self.pf_mu`. Marks every queued (not-yet-started) prefetch ended and detaches the list.
    fn drainQueueLocked(self: *PoolCore) ?*PrefetchNode {
        const head = self.pf_head;
        self.pf_head = null;
        self.pf_tail = null;
        var cur = head;
        while (cur) |node| : (cur = node.next) node.vtable.mark_ended(node);
        return head;
    }

    fn releaseDrained(head: ?*PrefetchNode) void {
        var cur = head;
        while (cur) |node| {
            const next = node.next;
            node.next = null;
            node.vtable.release(node);
            cur = next;
        }
    }

    pub fn shutdownAndJoin(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var drained: ?*PrefetchNode = null;
        var pf_ts: [PF_WORKERS_MAX]?std.Thread = @splat(null);
        {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            pf_ts = self.pf_threads;
            self.pf_threads = @splat(null);
            self.n_pf_workers = 0;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
        }
        releaseDrained(drained);
        for (pf_ts) |t| if (t) |th| th.join();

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

    pub fn detachAndShutdown(self: *PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.quarantined.store(true, .release);
        var drained: ?*PrefetchNode = null;
        var pf_ts: [PF_WORKERS_MAX]?std.Thread = @splat(null);
        {
            self.pf_mu.lockUncancelable(io);
            defer self.pf_mu.unlock(io);
            self.pf_stop = true;
            drained = self.drainQueueLocked();
            pf_ts = self.pf_threads;
            self.pf_threads = @splat(null);
            self.n_pf_workers = 0;
            self.pf_cv.broadcast(io);
            self.pf_done_cv.broadcast(io);
        }
        releaseDrained(drained);
        for (pf_ts) |t| if (t) |th| th.detach();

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

    pub const SubmitStatus = enum { submitted, stopped, spawn_failed };

    /// Submits `node` to this core's async prefetch queue, lazily spawning `pfWorkerMain` runners
    /// on demand: the first runner on first use, one extra per submit while every existing runner
    /// is busy running a job (idle runners sleep on `pf_cv`), capped at `PF_WORKERS_MAX`.
    /// Returns `.stopped` if this core is stopping
    /// (quarantined or shutting down) and `.spawn_failed` if no runner could be spawned.
    pub fn submitPrefetch(self: *PoolCore, node: *PrefetchNode) SubmitStatus {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.pf_mu.lockUncancelable(io);
        if (self.pf_stop) {
            self.pf_mu.unlock(io);
            return .stopped;
        }
        // One extra runner per submit while every existing runner is busy (avoids a spawn storm
        // on a burst; busy-vs-total, not queue-nonempty — a runner pops its job before running
        // it, so the queue reads empty while the next job would still serialize behind it).
        if (self.n_pf_workers < PF_WORKERS_MAX and (self.n_pf_workers == 0 or (self.pf_busy >= self.n_pf_workers and self.n_pf_workers > 0))) {
            self.retain();
            if (std.Thread.spawn(.{}, pfWorkerMain, .{self})) |th| {
                self.pf_threads[self.n_pf_workers] = th;
                self.n_pf_workers += 1;
                if (comptime builtin.is_test) _ = self.pf_started_for_test.fetchAdd(1, .monotonic);
            } else |_| {
                self.release();
            }
        }
        if (self.n_pf_workers == 0) {
            self.pf_mu.unlock(io);
            return .spawn_failed;
        }
        node.vtable.retain(node);
        self.retain();
        node.core = self;
        node.next = null;
        if (self.pf_head == null) {
            self.pf_head = node;
            self.pf_tail = node;
        } else if (node.priority) {
            // Ahead of every normal job, behind earlier priority jobs (stable within class).
            var prev: ?*PrefetchNode = null;
            var cur = self.pf_head;
            while (cur) |n| {
                if (!n.priority) break;
                prev = n;
                cur = n.next;
            }
            if (prev) |p| {
                node.next = p.next;
                p.next = node;
                if (self.pf_tail == p) self.pf_tail = node;
            } else {
                node.next = self.pf_head;
                self.pf_head = node;
            }
        } else {
            if (self.pf_tail) |t| t.next = node else self.pf_head = node;
            self.pf_tail = node;
        }
        self.pf_cv.broadcast(io);
        self.pf_mu.unlock(io);
        return .submitted;
    }

    /// Cancels `node` if still queued or waits up to `timeout_ns` for it to end. Returns `false` on timeout.
    pub fn cancelOrWaitPrefetch(self: *PoolCore, node: *PrefetchNode, timeout_ns: u64) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        node.vtable.request_stop(node);
        self.pf_mu.lockUncancelable(io);
        var prev: ?*PrefetchNode = null;
        var cur = self.pf_head;
        while (cur) |it| : ({
            prev = it;
            cur = it.next;
        }) {
            if (it == node) {
                if (prev) |p| p.next = it.next else self.pf_head = it.next;
                if (self.pf_tail == it) self.pf_tail = prev;
                it.next = null;
                node.vtable.mark_ended(node);
                self.pf_mu.unlock(io);
                node.vtable.release(node);
                return true;
            }
        }
        const start = std.Io.Timestamp.now(io, .awake);
        while (!node.vtable.is_ended(node)) {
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
            const node = self.pf_head.?;
            self.pf_head = node.next;
            if (self.pf_head == null) self.pf_tail = null;
            node.next = null;
            self.pf_busy += 1;
            self.pf_mu.unlock(io);

            node.vtable.run_body(node, self);

            self.pf_mu.lockUncancelable(io);
            self.pf_busy -= 1;
            node.vtable.mark_ended(node);
            self.pf_done_cv.broadcast(io);
            self.pf_mu.unlock(io);

            node.vtable.release(node);
        }
    }

    /// Runs `parts` parallel tasks on this core's exact-count worker pool (`part_cv.signal` + `wake_budget`).
    /// When `caller_participates` is true, the caller executes part 0 and wakes at most `parts - 1` workers.
    /// When false, up to `parts` workers claim parts `0..parts` while the caller sleeps on `part_done_cv`.
    pub fn runTasks(
        self: *PoolCore,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) bool {
        if (parts == 0) return true;
        if (is_stopped) |stop_fn| if (stop_fn(ctx)) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        var batch: PartBatch = .{
            .ctx = ctx,
            .run_part = run_part,
            .is_stopped = is_stopped,
            .parts = parts,
            .next_part = .init(if (caller_participates) 1 else 0),
        };
        var fallback_inline = false;
        var woke_any = false;
        {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            while (self.part_busy and !self.part_stop and !batch.stopped()) {
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
            if (batch.stopped()) return false;
            if (self.part_stop) {
                fallback_inline = true;
            } else {
                const want_workers = @min(if (caller_participates) parts -| 1 else parts, self.workers.len);
                while (self.n_workers < want_workers) : (self.n_workers += 1) {
                    const slot_idx = self.n_workers + 1;
                    self.retain();
                    self.workers[self.n_workers] = std.Thread.spawn(.{}, partWorkerMain, .{ self, slot_idx }) catch {
                        self.release();
                        break;
                    };
                }
                const wake_n = @min(want_workers, self.n_workers);
                if (!caller_participates and wake_n == 0) {
                    fallback_inline = true;
                } else {
                    woke_any = wake_n > 0;
                    batch.wake_budget = wake_n;
                    self.batch = &batch;
                    self.batch_seq +%= 1;
                    self.part_busy = true;
                    for (0..wake_n) |_| self.part_cv.signal(io);
                }
            }
        }
        if (fallback_inline) {
            var ok = true;
            for (0..parts) |k| {
                if (batch.stopped()) return false;
                ok = run_part(ctx, k, parts, 0) and ok;
            }
            return ok and !batch.failed.load(.acquire) and !batch.stopped();
        }
        var failed = false;
        if (caller_participates) {
            if (!run_part(ctx, 0, parts, 0)) failed = true;
            while (!batch.stopped()) {
                const k = batch.next_part.fetchAdd(1, .monotonic);
                if (k >= parts) break;
                if (!run_part(ctx, k, parts, 0)) failed = true;
            }
        }
        self.part_mu.lockUncancelable(io);
        if (caller_participates) {
            if (self.batch == &batch) self.batch = null;
            while (batch.active_workers > 0) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
        } else {
            // Wait until every dispatched part has been claimed and all workers exit (even if a worker
            // has not yet entered before the caller acquires `part_mu`).
            while (woke_any and !self.part_stop and (batch.active_workers > 0 or (batch.next_part.load(.acquire) < parts and !batch.stopped()))) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.batch == &batch) self.batch = null;
            while (batch.active_workers > 0) {
                if (condvar_waits) |c| _ = c.fetchAdd(1, .monotonic);
                self.part_done_cv.wait(io, &self.part_mu) catch {};
            }
        }
        self.part_busy = false;
        self.part_done_cv.broadcast(io);
        self.part_mu.unlock(io);
        if (!caller_participates and !batch.stopped()) {
            // If `part_stop` interrupted mid-wait before workers claimed every part, finish any
            // unclaimed parts inline so `runTasks` never reports partial execution as success.
            while (!batch.stopped()) {
                const k = batch.next_part.fetchAdd(1, .monotonic);
                if (k >= parts) break;
                if (!run_part(ctx, k, parts, 0)) failed = true;
            }
        }
        return !failed and !batch.failed.load(.acquire) and !batch.stopped();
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

            while (!b.stopped()) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                if (!b.run_part(b.ctx, k, b.parts, slot_idx)) b.failed.store(true, .release);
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
    pub fn quarantine(self: *ReadPool, expected: *PoolCore) void {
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

    /// Marks `node` an imminent-span job (see `PrefetchNode.priority`) before `submitPrefetch`.
    pub fn markPriority(node: *PrefetchNode) void {
        node.priority = true;
    }

    /// Submits `node` to the active core; returns `false` if no core/worker could be spawned.
    pub fn submitPrefetch(self: *ReadPool, node: *PrefetchNode) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            const core: *PoolCore = blk: {
                self.core_mu.lockUncancelable(io);
                defer self.core_mu.unlock(io);
                if (self.destroyed) {
                    node.vtable.mark_ended(node);
                    return true;
                }
                if (self.core == null) self.core = PoolCore.create(self.gpa) catch null;
                const c = self.core orelse return false;
                c.retain();
                break :blk c;
            };
            defer core.release();
            if (comptime builtin.is_test) if (test_hooks.on_before_submit_prefetch) |cb| cb(self, core);
            node.pool = self;
            switch (core.submitPrefetch(node)) {
                .submitted => return true,
                .stopped => {
                    node.pool = null;
                    // If `core` was quarantined between releasing `core_mu` and locking `core.pf_mu`,
                    // retry on the replacement core instead of silently dropping the prefetch job.
                    if (core.quarantined.load(.acquire)) continue;
                    // Non-quarantined stop (`shutdownAndJoin` or explicitly stopped core): mark ended
                    // without touching `self` again and without spawning a standalone fallback.
                    node.vtable.mark_ended(node);
                    return true;
                },
                .spawn_failed => {
                    node.pool = null;
                    return false;
                },
            }
        }
    }

    pub fn runTasksIfActive(
        self: *ReadPool,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) ?bool {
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
        return core.runTasks(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
    }

    pub fn runTasks(
        self: *ReadPool,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) bool {
        if (parts == 0) return true;
        if (self.runTasksIfActive(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits)) |ok| return ok;
        var ok = true;
        for (0..parts) |k| {
            if (is_stopped) |stop_fn| if (stop_fn(ctx)) return false;
            ok = run_part(ctx, k, parts, 0) and ok;
        }
        return ok;
    }
};

/// Model-agnostic parallel small-row batch reader backed by the shared exact-count `ReadPool`
/// (zero eagerly spawned threads on boot, zero busy-spin, respects `SUSHI_ENGRAM_THREADS` uniformly).
/// Sorts and deduplicates row IDs ascending for SSD locality, integrates with an optional `RowCache`
/// (`sl == 0`), and invokes caller-supplied `ReadSiteFn` / `EmitRowFn` callbacks without knowing any
/// table format or dequantization math.
pub const BatchPool = struct {
    pub const MAX_ROWS = 64;
    pub const ROW_BUF = 512;
    pub const WIDE_INSERT_BATCH: usize = 32;
    const RADIX_SORT_MIN: usize = 512;

    pub const RowRead = struct {
        row: i64,
        dst: usize,

        pub fn less(_: void, a: RowRead, b: RowRead) bool {
            return a.row < b.row;
        }
    };

    /// Reads one `(row_id, region)` payload into `buf`. Returns `false` on out-of-range row or I/O error.
    pub const ReadSiteFn = *const fn (ctx: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool;
    /// Emits one raw row payload into every destination index in `refs` (all sharing the same `row`).
    pub const EmitRowFn = *const fn (ctx: *anyopaque, raw: []const u8, refs: []const RowRead) void;

    // Worker-updated atomic pread counters isolated at `2 * cache_line` ahead of the
    // `cache_line`-aligned `read_pool` sentinel so parallel `fetchAdd` updates never share
    // cache lines with read-mostly config or scratch arrays.
    wide_preads: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    narrow_preads: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    // Read-mostly dispatch configuration, caller-only counters, and scratch buffers.
    read_pool: *ReadPool align(std.atomic.cache_line),
    gpa: std.mem.Allocator,
    /// When `false` (tests), forces non-participating condvar wait on `ReadPool.part_done_cv`.
    caller_participates: bool = true,
    condvar_waits: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(u32) = .init(0),
    /// Fan-out rounds issued.
    runs: std.atomic.Value(u64) = .init(0),
    unique_rows: [MAX_ROWS]i64 = undefined,
    miss_rows: [MAX_ROWS]i64 = undefined,
    miss_slots: [MAX_ROWS]u8 = undefined,
    row_slot: [MAX_ROWS]u8 = undefined,
    bufs: [MAX_ROWS][ROW_BUF]u8 = undefined,

    pub fn create(gpa: std.mem.Allocator) !*BatchPool {
        const p = try gpa.create(BatchPool);
        errdefer gpa.destroy(p);
        const rp = try ReadPool.create(gpa);
        p.* = .{ .gpa = gpa, .read_pool = rp };
        return p;
    }

    pub fn destroy(self: *BatchPool) void {
        const gpa = self.gpa;
        self.read_pool.destroy();
        gpa.destroy(self);
    }

    /// Sorts `rows` ascending by row ID, deduplicates into `unique_out[0..n_unique]`,
    /// and writes `slot_out[orig_idx] = unique_idx` so callers scatter back bit-identically.
    pub fn planSortedUnique(rows: []const i64, unique_out: []i64, slot_out: []u8) usize {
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

    pub fn slotOf(self: *const BatchPool, idx: usize) usize {
        return self.row_slot[idx];
    }

    fn lookupCacheBatch(
        cache: *RowCache,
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
        cache: *RowCache,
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

    /// Resolves cached rows in a sorted `refs` slice in-place under one lock, compacting missed runs to `refs[0..n_miss]`.
    fn filterWideCache(
        cache: *RowCache,
        row_bytes: usize,
        refs: []RowRead,
        emit_ctx: *anyopaque,
        emit_row: EmitRowFn,
    ) usize {
        if (row_bytes != cache.wl or cache.sl != 0) return refs.len;
        cache.lock();
        defer cache.unlock();
        var miss_len: usize = 0;
        var i: usize = 0;
        while (i < refs.len) {
            const row = refs[i].row;
            var end = i + 1;
            while (end < refs.len and refs[end].row == row) : (end += 1) {}
            if (cache.lookupI64Locked(row)) |raw| {
                emit_row(emit_ctx, raw, refs[i..end]);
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

    /// Sorts/dedups `rows` (`<= MAX_ROWS`) ascending, serves hits from `cache` when present, and reads missed
    /// unique `(row, region)` sites into `self.bufs`; callers read slot `self.slotOf(i)` for caller index `i`.
    pub fn runNarrow(
        self: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        regions: usize,
        cache: ?*RowCache,
        rows: []const i64,
    ) bool {
        if (rows.len == 0 or regions == 0) return true;
        std.debug.assert(rows.len <= MAX_ROWS);
        const n_unique = planSortedUnique(rows, &self.unique_rows, &self.row_slot);
        const active_cache: ?*RowCache = if (cache) |c|
            if (c.sl == 0 and c.wl > 0 and c.wl <= ROW_BUF) c else null
        else
            null;
        if (active_cache) |c| {
            const n_miss = lookupCacheBatch(c, self.unique_rows[0..n_unique], &self.bufs, &self.miss_rows, &self.miss_slots);
            if (n_miss == 0) return true;
            const ok = self.dispatchNarrow(ctx, read_site, regions, self.miss_rows[0..n_miss], self.miss_slots[0..n_miss]);
            if (ok) insertCacheBatch(c, self.miss_rows[0..n_miss], self.miss_slots[0..n_miss], &self.bufs);
            return ok;
        }
        for (0..n_unique) |u| self.miss_slots[u] = @intCast(u);
        return self.dispatchNarrow(ctx, read_site, regions, self.unique_rows[0..n_unique], self.miss_slots[0..n_unique]);
    }

    /// Stably sorts `refs` ascending by `RowRead.row` using 11-bit LSD radix sort when `refs.len >= RADIX_SORT_MIN`
    /// and all row IDs are non-negative, falling back to `std.mem.sort` for small batches, negative rows, or OOM.
    /// Returns the active slice (`refs` or `scratch.?`) holding the sorted output with zero trailing copy.
    fn sortRowReads(refs: []RowRead, scratch: ?[]RowRead) []RowRead {
        if (refs.len < RADIX_SORT_MIN or refs.len > std.math.maxInt(u32) or scratch == null) {
            std.mem.sort(RowRead, refs, {}, RowRead.less);
            return refs;
        }
        var any_neg = false;
        var diff: u64 = 0;
        const first: u64 = @bitCast(refs[0].row);
        for (refs) |ref| {
            if (ref.row < 0) {
                any_neg = true;
                break;
            }
            diff |= @as(u64, @bitCast(ref.row)) ^ first;
        }
        if (any_neg) {
            std.mem.sort(RowRead, refs, {}, RowRead.less);
            return refs;
        }
        if (diff == 0) return refs;

        const bits = 11;
        const buckets = 1 << bits;
        const mask = buckets - 1;
        var src = refs;
        var dst = scratch.?;
        var shift: u7 = 0;
        while (shift < 64 and (diff >> @as(u6, @intCast(shift))) != 0) : (shift += bits) {
            const sh: u6 = @intCast(shift);
            if (((diff >> sh) & mask) == 0) continue;
            var count: [buckets]u32 = @splat(0);
            for (src) |ref| {
                const key: u64 = @bitCast(ref.row);
                count[@intCast((key >> sh) & mask)] += 1;
            }
            var sum: u32 = 0;
            for (&count) |*c| {
                const k = c.*;
                c.* = sum;
                sum += k;
            }
            for (src) |ref| {
                const key: u64 = @bitCast(ref.row);
                const d: usize = @intCast((key >> sh) & mask);
                dst[count[d]] = ref;
                count[d] += 1;
            }
            std.mem.swap([]RowRead, &src, &dst);
        }
        return src;
    }

    /// Sorts/dedups an arbitrarily wide single-region batch (`rows.len` unbounded, `row_bytes <= ROW_BUF`),
    /// serves hits from `cache` under one lock, reads missed unique rows in parallel across `read_pool`,
    /// emits each unique row to all of its duplicate destination slots via `emit_row`, and batch-inserts
    /// misses back into `cache`.
    pub fn runWide(
        self: *BatchPool,
        allocator: std.mem.Allocator,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        cache: ?*RowCache,
        row_bytes: usize,
        rows: []const i64,
        emit_ctx: *anyopaque,
        emit_row: EmitRowFn,
    ) !bool {
        if (rows.len == 0) return true;
        if (row_bytes == 0 or row_bytes > ROW_BUF) return false;
        const refs_buf = try allocator.alloc(RowRead, rows.len);
        defer allocator.free(refs_buf);
        for (refs_buf, rows, 0..) |*ref, row, dst| ref.* = .{ .row = row, .dst = dst };
        const scratch = if (rows.len >= RADIX_SORT_MIN and rows.len <= std.math.maxInt(u32))
            allocator.alloc(RowRead, rows.len) catch null
        else
            null;
        defer if (scratch) |s| allocator.free(s);
        const refs = sortRowReads(refs_buf, scratch);
        const active_cache: ?*RowCache = if (cache) |c|
            if (c.sl == 0 and c.wl == row_bytes) c else null
        else
            null;
        const miss_refs = if (active_cache) |c|
            refs[0..filterWideCache(c, row_bytes, refs, emit_ctx, emit_row)]
        else
            refs;
        if (miss_refs.len == 0) return true;
        return self.dispatchWide(ctx, read_site, active_cache, row_bytes, miss_refs, emit_ctx, emit_row);
    }

    const NarrowTask = struct {
        pool: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        regions: usize,
        rows: []const i64,
        buf_slots: []const u8,

        fn runPart(raw: *anyopaque, slot: usize, stride: usize, _: usize) bool {
            const self: *NarrowTask = @ptrCast(@alignCast(raw));
            const n_rows = self.rows.len;
            const total = n_rows * self.regions;
            var reads: u64 = 0;
            var ok = true;
            var i = slot;
            while (i < total) : (i += stride) {
                const region = i / n_rows;
                const r_idx = i % n_rows;
                const dst_slot: usize = self.buf_slots[r_idx];
                reads += 1;
                if (!self.read_site(self.ctx, self.rows[r_idx], region, &self.pool.bufs[dst_slot])) {
                    _ = self.pool.failed.fetchAdd(1, .acq_rel);
                    ok = false;
                }
            }
            _ = self.pool.narrow_preads.fetchAdd(reads, .monotonic);
            return ok;
        }
    };

    const WideTask = struct {
        pool: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        cache: ?*RowCache,
        row_bytes: usize,
        refs: []const RowRead,
        emit_ctx: *anyopaque,
        emit_row: EmitRowFn,

        fn runPart(raw: *anyopaque, slot: usize, stride: usize, _: usize) bool {
            const self: *WideTask = @ptrCast(@alignCast(raw));
            const refs = self.refs;
            const row_bytes = self.row_bytes;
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
                if (self.read_site(self.ctx, refs[i].row, 0, row_dst)) {
                    var j = i + 1;
                    while (j < refs.len and refs[j].row == refs[i].row) : (j += 1) {}
                    self.emit_row(self.emit_ctx, row_dst, refs[i..j]);
                    if (self.cache) |c| {
                        batch_rows[batch_len] = refs[i].row;
                        batch_len += 1;
                        if (batch_len == WIDE_INSERT_BATCH) {
                            c.insertBatchI64(batch_rows[0..batch_len], batch_raw[0 .. batch_len * row_bytes], row_bytes);
                            batch_len = 0;
                        }
                    }
                } else {
                    _ = self.pool.failed.fetchAdd(1, .acq_rel);
                    ok = false;
                }
            }
            if (self.cache) |c| {
                if (batch_len > 0) {
                    c.insertBatchI64(batch_rows[0..batch_len], batch_raw[0 .. batch_len * row_bytes], row_bytes);
                }
            }
            _ = self.pool.wide_preads.fetchAdd(reads, .monotonic);
            return ok;
        }
    };

    fn dispatchNarrow(
        self: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        regions: usize,
        rows: []const i64,
        buf_slots: []const u8,
    ) bool {
        const total_work = rows.len * regions;
        if (total_work == 0) return true;
        _ = self.runs.fetchAdd(1, .monotonic);
        self.failed.store(0, .release);
        const active: usize = @min(maxParThreads(), total_work);
        var task: NarrowTask = .{
            .pool = self,
            .ctx = ctx,
            .read_site = read_site,
            .regions = regions,
            .rows = rows,
            .buf_slots = buf_slots,
        };
        if (active == 1 and self.caller_participates) {
            return NarrowTask.runPart(&task, 0, 1, 0) and self.failed.load(.acquire) == 0;
        }
        return self.read_pool.runTasks(&task, NarrowTask.runPart, null, active, self.caller_participates, &self.condvar_waits) and self.failed.load(.acquire) == 0;
    }

    fn dispatchWide(
        self: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        cache: ?*RowCache,
        row_bytes: usize,
        refs: []const RowRead,
        emit_ctx: *anyopaque,
        emit_row: EmitRowFn,
    ) bool {
        if (refs.len == 0) return true;
        _ = self.runs.fetchAdd(1, .monotonic);
        self.failed.store(0, .release);
        const active: usize = @min(maxParThreads(), refs.len);
        var task: WideTask = .{
            .pool = self,
            .ctx = ctx,
            .read_site = read_site,
            .cache = cache,
            .row_bytes = row_bytes,
            .refs = refs,
            .emit_ctx = emit_ctx,
            .emit_row = emit_row,
        };
        if (active == 1 and self.caller_participates) {
            return WideTask.runPart(&task, 0, 1, 0) and self.failed.load(.acquire) == 0;
        }
        return self.read_pool.runTasks(&task, WideTask.runPart, null, active, self.caller_participates, &self.condvar_waits) and self.failed.load(.acquire) == 0;
    }
};

pub const WIDE_READ_ROWS = 4096;
/// Target max serial `pread` ops per worker thread on latency-critical batches (each disk-scale row = 2 ops,
/// each resident-scale / BF16 row = 1 op). Keeps `n = 48..144` disk-scale decode/verify misses at `<= 6` ops/thread
/// across 16–32 parallel workers instead of 3–6 threads doing 32 serial random SSD reads.
pub const PAR_OPS_PER_THREAD = 6;
pub const PAR_THREADS_MAX = 64;
/// Default thread cap (`64`): keeps full QD=64 on 2048-row disk-scale prefill while `PoolCore`'s
/// exact-count `wake_budget` + `signal` costs zero extra wakeups on narrow decode batches.
pub const DEFAULT_PAR_THREADS = 64;
var cached_par_threads: std.atomic.Value(u8) = .init(0);
/// Tests only: override `maxParThreads()` without mutating process environment.
pub var par_threads_override: ?usize = null;
/// Tests only: override `envOverrides().cache_rows` without mutating process environment.
pub var cache_rows_override: ?u64 = null;

pub fn partBounds(start: usize, end: usize, k: usize, parts: usize) struct { lo: usize, hi: usize } {
    const total = end - start;
    const base = total / parts;
    const rem = total % parts;
    const lo = start + k * base + @min(k, rem);
    const hi = lo + base + @intFromBool(k < rem);
    return .{ .lo = lo, .hi = hi };
}

/// Most threads a host pass over one chunk's rows takes, and the rows that earn each one past the caller's.
pub const HOST_PARTS_MAX = 8;
pub const HOST_PART_ROWS = 16384;

/// Power-of-2 worker count in `{1, 2, 4, 8}` so per-row stripe filters use a 1-cycle bitmask instead of `udiv`.
pub fn hostParts(rows: usize) usize {
    const raw = std.math.clamp(rows / HOST_PART_ROWS, 1, HOST_PARTS_MAX);
    return std.math.floorPowerOfTwo(usize, raw);
}

/// Runs `run(ctx, part, parts)` for every part: the caller takes part 0, a thread of its own each of the rest (or the
/// caller, when one does not start). Returns once every part is done.
pub fn fanOut(parts: usize, ctx: anytype, comptime run: fn (@TypeOf(ctx), usize, usize) void) void {
    var threads: [HOST_PARTS_MAX]?std.Thread = @splat(null);
    for (threads[1..parts], 1..) |*thread, part| thread.* = std.Thread.spawn(.{ .stack_size = 256 << 10 }, run, .{ ctx, part, parts }) catch null;
    run(ctx, 0, parts);
    for (threads[1..parts], 1..) |thread, part| if (thread) |t| t.join() else run(ctx, part, parts);
}

pub fn parseParThreads(raw: []const u8) ?usize {
    const n = std.fmt.parseInt(usize, raw, 10) catch return null;
    if (n == 0) return null;
    return std.math.clamp(n, 1, PAR_THREADS_MAX);
}

/// Active thread cap for multi-part Engram / PLE reads (`SUSHI_ENGRAM_THREADS` clamped `1..64`, default `64`).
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

/// Threads a read of `n` rows takes, caller included: targets `<= PAR_OPS_PER_THREAD` (6) `pread` ops/thread
/// (`2` ops/row when `disk_scales` is true, `1` op/row when scales are RAM-resident or absent), capped at
/// `@min(n, maxParThreads())`.
pub fn readPartsFor(n: usize, disk_scales: bool) usize {
    if (n <= 1) return 1;
    const ops_per_row: usize = if (disk_scales) 2 else 1;
    const total_ops = n *| ops_per_row;
    const want = (total_ops +| (PAR_OPS_PER_THREAD - 1)) / PAR_OPS_PER_THREAD;
    return std.math.clamp(want, 1, @min(n, maxParThreads()));
}

/// A null result requests the adaptive page-cache probe before widening.
pub fn wideReadParts(n: usize, disk_scales: bool, page_cache: bool) ?usize {
    return if (page_cache) null else readPartsFor(n, disk_scales);
}

/// Latency-sensitive pooled disk reads can issue one part per unique miss.
pub fn imminentReadParts(n: usize) usize {
    return std.math.clamp(n, 1, maxParThreads());
}

/// Threads a 1-op/row read of `n` rows takes, caller included.
pub fn readParts(n: usize) usize {
    return readPartsFor(n, false);
}

// ------------------------------------------------- headroom-gated page-cache / mmap gather

/// Headroom the OS page-cache warm insists on beyond an `engram.Table`'s own bytes, so a warm
/// pass never pushes a machine toward swap: the table must fit with 32 GiB to spare.
/// Ports the proven Qwen4 `#849`/`#855` `WARM_HEADROOM_BYTES` rule to `deepseek_v41`.
pub const WARM_HEADROOM_BYTES: u64 = 32 << 30;

/// Page-aligned read-only mapping slice returned by `std.posix.mmap`.
pub const MappedSlice = []align(std.heap.page_size_min) const u8;

/// Read-only `mmap` is available on macOS and Linux; elsewhere gathers stay on `pread`.
pub const mmap_supported = builtin.os.tag == .macos or builtin.os.tag == .linux;

/// `SUSHI_ENGRAM_WARM` overrides the page-cache arm: `0` disables it, `1` forces it (tests).
pub var engram_warm_override: ?bool = null;

pub fn envEngramWarmOverride() ?bool {
    const raw = std.c.getenv("SUSHI_ENGRAM_WARM") orelse return null;
    return parseEnvBool(std.mem.span(raw));
}

/// Pure budget guard (explicit override, so tests never touch the process environment):
/// a table may live in the OS page cache only when the host has the whole table plus
/// `WARM_HEADROOM_BYTES` free. Small-RAM Macs answer `false`, so nothing warms.
pub fn pageCacheEligibleWithEnv(free_bytes: u64, table_bytes: u64, override: ?bool) bool {
    if (table_bytes == 0) return false;
    if (override) |force| return force;
    return free_bytes > table_bytes +| WARM_HEADROOM_BYTES;
}

/// The guard with the process override (`SUSHI_ENGRAM_WARM` / test seam) applied.
pub fn pageCacheEligible(free_bytes: u64, table_bytes: u64) bool {
    const override = if (comptime builtin.is_test) engram_warm_override else envEngramWarmOverride();
    if (comptime builtin.is_test) {
        return pageCacheEligibleWithEnv(free_bytes, table_bytes, override orelse envEngramWarmOverride());
    }
    return pageCacheEligibleWithEnv(free_bytes, table_bytes, override);
}

pub fn tryMmap(fd: std.c.fd_t, file_len: u64) ?MappedSlice {
    if (!mmap_supported) return null;
    if (file_len == 0 or fd < 0) return null;
    const len = std.math.cast(usize, file_len) orelse return null;
    return std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch null;
}

pub fn fileLenOf(fd: std.c.fd_t) ?u64 {
    if (fd < 0) return null;
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size <= 0) return null;
    return @intCast(st.size);
}

/// Overflow-safe bounds-checked slice `base + r * stride` inside `map`
/// (`null` if unmapped, overflowing, or out of bounds).
pub fn mappedSlice(map: ?MappedSlice, base: u64, r: u64, stride: usize) ?[]const u8 {
    const m = map orelse return null;
    const off128 = @as(u128, base) + @as(u128, r) * @as(u128, stride);
    const start = std.math.cast(usize, off128) orelse return null;
    if (stride > m.len or start > m.len - stride) return null;
    return m[start..][0..stride];
}

/// `MADV_RANDOM` on a whole mapping, best-effort: random row gathers must not drag sequential
/// readahead behind them (Linux/macOS only).
pub fn adviseRandomMapped(map: ?MappedSlice) void {
    const m = map orelse return;
    if (!mmap_supported) return;
    _ = std.posix.madvise(@constCast(m.ptr), m.len, std.c.MADV.RANDOM) catch {};
}

/// One wide mapped gather: copies rows `ids[begin..end]` (ids gather into `out`
/// at `dst_stride` bytes/row) through the caller's `copy_row` callback, which
/// returns `false` on any out-of-bounds row (no fault, no partial row copy).
pub const MapGather = struct {
    ids: []const u32,
    /// Caller reads this back through `copy_row`'s `dst` pointer; kept opaque.
    out: []u8,
    dst_stride: usize,
    copy_ctx: *anyopaque,
    copy_row: *const fn (ctx: *anyopaque, r: u64, dst: []u8) bool,

    fn runPart(raw: *anyopaque, slot: usize, stride: usize, _: usize) bool {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const n = self.ids.len;
        const begin = slot * n / stride;
        const end = if (slot + 1 == stride) n else (slot + 1) * n / stride;
        return self.runRange(begin, end);
    }

    pub fn runRange(self: *const MapGather, begin: usize, end: usize) bool {
        for (self.ids[begin..end], begin..) |id, i| {
            const dst = self.out[i * self.dst_stride ..][0..self.dst_stride];
            if (!self.copy_row(self.copy_ctx, id, dst)) return false;
        }
        return true;
    }
};

/// Minimum rows for which a mapped gather fans out across persistent readers.
pub const MAP_PAR_MIN: usize = 512;
/// Cap on mapped gather fan-out threads (persistent `ReadPool` workers).
pub const MAP_PAR_THREADS: usize = 16;

var cached_cpu_count = std.atomic.Value(usize).init(0);

pub fn mapChunkCount(row_ids_len: usize) usize {
    if (row_ids_len < MAP_PAR_MIN) return 1;
    var cpu = cached_cpu_count.load(.monotonic);
    if (cpu == 0) {
        cpu = @max(@as(usize, 1), std.Thread.getCpuCount() catch 1);
        cached_cpu_count.store(cpu, .monotonic);
    }
    // Keep the four-reader budget for small gathers, then earn another
    // persistent reader per 4096 unique rows on wide prefill spans.
    const readers = std.math.clamp(row_ids_len / WIDE_READ_ROWS, 4, MAP_PAR_THREADS);
    return @min(readers, cpu, maxParThreads());
}

/// Zero-syscall parallel mapped gather over disjoint chunks of `ids` on the existing
/// persistent `ReadPool` (zero per-call `pthread_create`/`pthread_join`, zero `runs` /
/// `wide_preads` mutations; the caller participates as part 0). Falls back to a serial
/// range when no pool exists. Returns `false` on the first bad row id; rows already
/// written stay written (matching the serial gather's partial-write-on-error contract).
pub fn runMapGather(pool: ?*ReadPool, gather: *MapGather) bool {
    const nch = mapChunkCount(gather.ids.len);
    if (nch <= 1) return gather.runRange(0, gather.ids.len);
    const rp = pool orelse return gather.runRange(0, gather.ids.len);
    return rp.runTasks(gather, MapGather.runPart, null, nch, true, null);
}

/// Sets or clears `F_NOCACHE` on `fd` on Darwin (notifying `test_hooks.on_fcntl_nocache` in test builds).
pub fn setFdNoCache(fd: c_int, enable: bool) void {
    if (comptime builtin.is_test) {
        if (test_hooks.on_fcntl_nocache) |cb| cb(fd, enable);
    }
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, if (enable) 1 else 0));
    }
}

/// Sets or clears `F_RDAHEAD` on `fd` on Darwin.
pub fn setFdReadahead(fd: c_int, enable: bool) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, if (enable) 1 else 0));
    }
}

/// Opens `path` read-only with unconditional Darwin `F_NOCACHE=1` and `F_RDAHEAD=0` hints so random
/// small-row table reads bypass the OS page cache uniformly across every table reader.
pub fn openUncachedFd(path: [:0]const u8) error{FileNotFound}!std.c.fd_t {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    setFdNoCache(fd, true);
    setFdReadahead(fd, false);
    return fd;
}

/// Reads exactly `dst.len` bytes from `fd` at `offset`, retrying on `EINTR` and partial reads.
/// Returns `false` on negative fd, offset overflow, EOF, or I/O error.
pub fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) bool {
    if (fd < 0) return false;
    if (dst.len == 0) return true;
    _ = io_util.checkedOffT(offset, dst.len) orelse return false;
    var done: usize = 0;
    while (done < dst.len) {
        const off = io_util.checkedOffT(offset, done) orelse return false;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0) return false;
        if (std.posix.errno(n) == .INTR) continue;
        return false;
    }
    return true;
}

pub const TestHooks = struct {
    pread_fn: ?*const fn (fd: c_int, dst: []u8, off: u64) bool = null,
    on_slow_read: ?*const fn (ev: DiagSnap) void = null,
    on_timeout: ?*const fn (ev: DiagSnap) void = null,
    on_quarantine: ?*const fn () void = null,
    on_prefetch_destroyed: ?*const fn () void = null,
    on_core_destroyed: ?*const fn (was_quarantined: bool) void = null,
    on_fcntl_nocache: ?*const fn (fd: c_int, enable: bool) void = null,
    on_before_submit_prefetch: ?*const fn (pool: *ReadPool, core: *PoolCore) void = null,
};
pub var test_hooks: TestHooks = .{};

test "engram_store wide uncached reads skip the probe and start at the configured limit" {
    const saved = par_threads_override;
    defer par_threads_override = saved;
    for ([_]usize{ 64, 8 }) |limit| {
        par_threads_override = limit;
        for ([_]bool{ false, true }) |disk_scales| {
            try std.testing.expectEqual(@as(?usize, limit), wideReadParts(WIDE_READ_ROWS, disk_scales, false));
            try std.testing.expect(wideReadParts(WIDE_READ_ROWS, disk_scales, true) == null);
        }
    }
}

test "engram_store imminent reads expose independent misses up to the configured pool limit" {
    const saved = par_threads_override;
    defer par_threads_override = saved;
    par_threads_override = 64;
    try std.testing.expectEqual(@as(usize, 1), imminentReadParts(0));
    try std.testing.expectEqual(@as(usize, 24), imminentReadParts(24));
    try std.testing.expectEqual(@as(usize, 64), imminentReadParts(192));
    par_threads_override = 8;
    try std.testing.expectEqual(@as(usize, 8), imminentReadParts(24));
    try std.testing.expectEqual(@as(usize, 4), readPartsFor(24, false));
}

test "engram_store RowCache pre-touches every weight and scale page before admission" {
    const page = std.heap.pageSize();
    const width: u32 = @intCast(page / RowCache.WAYS + 1);
    var cache = try RowCache.init(std.testing.allocator, RowCache.WAYS, width, width);
    defer cache.deinit();
    try std.testing.expectEqual(RowCache.WAYS, cache.empty_slots);
    for ([_][]const u8{ cache.w, cache.s }) |payload| {
        try std.testing.expectEqual(@as(u8, 0), payload[0]);
        var offset = page - @intFromPtr(payload.ptr) % page;
        while (offset < payload.len) : (offset += page)
            try std.testing.expectEqual(@as(u8, 0), payload[offset]);
    }
}

test "engram_store RowCache.find: bit-exact scalar parity across all 8 ways, misses, partial sets, and EMPTY sentinel" {
    const testing = std.testing;
    const Scalar = struct {
        fn find(cache: *const RowCache, id: u32) ?usize {
            if (id == RowCache.EMPTY) return null;
            const base = cache.set(id);
            for (cache.keys[base..][0..RowCache.WAYS], base..) |k, slot| {
                if (k == id) return slot;
            }
            return null;
        }
    };

    const nsets: usize = 4;
    var cache = try RowCache.init(testing.allocator, nsets * RowCache.WAYS, 0, 0);
    defer cache.deinit();

    // All-empty cache: every id misses, and EMPTY is rejected.
    try testing.expectEqual(@as(?usize, null), cache.find(RowCache.EMPTY));
    for (0..nsets) |s| {
        const probe_id: u32 = @intCast(s);
        try testing.expectEqual(Scalar.find(&cache, probe_id), cache.find(probe_id));
        try testing.expectEqual(@as(?usize, null), cache.find(probe_id));
    }

    const idForSet = struct {
        fn run(c: *const RowCache, target_set: usize, nth: usize) u32 {
            var found: usize = 0;
            var cand: u32 = 1;
            while (true) : (cand += 1) {
                if (c.setIndex(cand) == target_set) {
                    if (found == nth) return cand;
                    found += 1;
                }
            }
        }
    }.run;

    // For every set: single-slot hit at each way 0..7 in a partially empty set, then full set hits/misses.
    for (0..nsets) |s| {
        const base = s * RowCache.WAYS;
        const miss_id: u32 = idForSet(&cache, s, 200);

        // Single occupied slot at every way 0..7.
        for (0..RowCache.WAYS) |way| {
            @memset(cache.keys[base..][0..RowCache.WAYS], RowCache.EMPTY);
            const id: u32 = idForSet(&cache, s, way);
            cache.keys[base + way] = id;
            try testing.expectEqual(@as(?usize, base + way), cache.find(id));
            try testing.expectEqual(Scalar.find(&cache, id), cache.find(id));
            try testing.expectEqual(@as(?usize, null), cache.find(miss_id));
            try testing.expectEqual(@as(?usize, null), cache.find(RowCache.EMPTY));
        }

        // Partially empty set with non-contiguous holes (EMPTY at lanes 0, 2, 5).
        @memset(cache.keys[base..][0..RowCache.WAYS], RowCache.EMPTY);
        const populated = [_]usize{ 1, 3, 4, 6, 7 };
        for (populated) |way| {
            cache.keys[base + way] = idForSet(&cache, s, 10 + way);
        }
        for (populated) |way| {
            const id: u32 = idForSet(&cache, s, 10 + way);
            try testing.expectEqual(@as(?usize, base + way), cache.find(id));
            try testing.expectEqual(Scalar.find(&cache, id), cache.find(id));
        }
        try testing.expectEqual(@as(?usize, null), cache.find(miss_id));
        try testing.expectEqual(@as(?usize, null), cache.find(RowCache.EMPTY));

        // Full set: hit at every way 0..7, miss on absent id, EMPTY rejected.
        for (0..RowCache.WAYS) |way| {
            cache.keys[base + way] = idForSet(&cache, s, 50 + way);
        }
        for (0..RowCache.WAYS) |way| {
            const id: u32 = idForSet(&cache, s, 50 + way);
            try testing.expectEqual(@as(?usize, base + way), cache.find(id));
            try testing.expectEqual(Scalar.find(&cache, id), cache.find(id));
        }
        try testing.expectEqual(@as(?usize, null), cache.find(miss_id));
        try testing.expectEqual(@as(?usize, null), cache.find(RowCache.EMPTY));
    }
}

test "engram_store RowCache probeSet and oldestVictim: bit-exact scalar parity across empty lanes, LRU ties, and tick wrap-around" {
    const testing = std.testing;
    const Scalar = struct {
        fn probeSet(cache: *const RowCache, base: usize, id: u32) RowCache.SetProbe {
            var empty_slot: ?usize = null;
            for (base..base + RowCache.WAYS) |j| {
                const k = cache.keys[j];
                if (k == id) return .present;
                if (k == RowCache.EMPTY and empty_slot == null) empty_slot = j;
            }
            return if (empty_slot) |s| .{ .empty = s } else .full;
        }

        fn oldestVictim(cache: *const RowCache, base: usize) usize {
            const now = cache.tick & RowCache.AGE_TICK_MASK;
            var victim = base;
            var best_score: u64 = 0;
            for (base..base + RowCache.WAYS) |j| {
                const dist: u32 = (now -% RowCache.ageTick(cache.ages[j])) & RowCache.AGE_TICK_MASK;
                const freq: u64 = @as(u64, RowCache.ageFreq(cache.ages[j]));
                const score: u64 = (@as(u64, dist) << 8) / (freq + 1);
                if (j == base or score > best_score) {
                    best_score = score;
                    victim = j;
                }
            }
            return victim;
        }
    };

    const nsets: usize = 4;
    var cache = try RowCache.init(testing.allocator, nsets * RowCache.WAYS, 0, 0);
    defer cache.deinit();

    // 1. Exhaustive EMPTY bitmask coverage (all 256 subsets of 8 lanes) across multiple sets:
    //    verifies single EMPTY at every way 0..7, multiple EMPTYs pick lowest index,
    //    full set returns .full, and .present wins even when an EMPTY precedes the matching id.
    for (0..nsets) |s| {
        const base = s * RowCache.WAYS;
        const absent_id: u32 = @intCast(900 * nsets + s);
        for (0..256) |mask| {
            for (0..RowCache.WAYS) |way| {
                const is_empty = ((mask >> @intCast(way)) & 1) != 0;
                cache.keys[base + way] = if (is_empty) RowCache.EMPTY else @intCast((way + 1) * nsets + s);
            }
            const expected_absent = Scalar.probeSet(&cache, base, absent_id);
            const actual_absent = cache.probeSet(base, absent_id);
            try testing.expectEqual(expected_absent, actual_absent);
            if (mask == 0) {
                try testing.expectEqual(RowCache.SetProbe.full, actual_absent);
            } else {
                const lowest_empty: usize = @ctz(@as(u8, @intCast(mask)));
                try testing.expectEqual(RowCache.SetProbe{ .empty = base + lowest_empty }, actual_absent);
            }
            for (0..RowCache.WAYS) |way| {
                const k = cache.keys[base + way];
                if (k == RowCache.EMPTY) continue;
                try testing.expectEqual(Scalar.probeSet(&cache, base, k), cache.probeSet(base, k));
                try testing.expectEqual(RowCache.SetProbe.present, cache.probeSet(base, k));
            }
        }
    }

    // 2. Full set with unique oldest at every way 0..7 across non-zero set bases.
    for (0..nsets) |s| {
        const base = s * RowCache.WAYS;
        cache.tick = 1000;
        for (0..RowCache.WAYS) |oldest_way| {
            for (0..RowCache.WAYS) |way| {
                cache.ages[base + way] = 950 + @as(u32, @intCast(way));
            }
            cache.ages[base + oldest_way] = 100;
            try testing.expectEqual(base + oldest_way, cache.oldestVictim(base));
            try testing.expectEqual(Scalar.oldestVictim(&cache, base), cache.oldestVictim(base));
        }
    }

    // 3. Ties for oldest: all equal, every pair (a, b), and multi-way ties (must pick lowest index).
    const tie_base = 2 * RowCache.WAYS;
    cache.tick = 500;
    @memset(cache.ages[tie_base..][0..RowCache.WAYS], 400);
    try testing.expectEqual(tie_base, cache.oldestVictim(tie_base));
    try testing.expectEqual(Scalar.oldestVictim(&cache, tie_base), cache.oldestVictim(tie_base));

    for (0..RowCache.WAYS) |a| {
        for (a + 1..RowCache.WAYS) |b| {
            @memset(cache.ages[tie_base..][0..RowCache.WAYS], 499);
            cache.ages[tie_base + a] = 10;
            cache.ages[tie_base + b] = 10;
            try testing.expectEqual(tie_base + a, cache.oldestVictim(tie_base));
            try testing.expectEqual(Scalar.oldestVictim(&cache, tie_base), cache.oldestVictim(tie_base));
        }
    }
    @memset(cache.ages[tie_base..][0..RowCache.WAYS], 499);
    cache.ages[tie_base + 2] = 7;
    cache.ages[tie_base + 5] = 7;
    cache.ages[tie_base + 7] = 7;
    try testing.expectEqual(tie_base + 2, cache.oldestVictim(tie_base));
    try testing.expectEqual(Scalar.oldestVictim(&cache, tie_base), cache.oldestVictim(tie_base));

    // 4. Wrap-around tick edge cases (24-bit recency wrap): tick = 5 with ages spanning 0x00FF_FFFE, 0x00FF_FFFF, 0, 1, 5.
    const wrap_base = 3 * RowCache.WAYS;
    cache.tick = 5;
    const wrap_ages = [RowCache.WAYS]u32{ 5, 1, 0, 0x00FF_FFFF, 0x00FF_FFFE, 4, 3, 2 };
    for (0..RowCache.WAYS) |rot| {
        for (0..RowCache.WAYS) |way| {
            cache.ages[wrap_base + way] = wrap_ages[(way + rot) % RowCache.WAYS];
        }
        // Oldest is 0x00FF_FFFE (distance (5 -% 0x00FF_FFFE) & 0x00FF_FFFF = 7).
        const expected_lane = (4 + RowCache.WAYS - rot) % RowCache.WAYS;
        try testing.expectEqual(wrap_base + expected_lane, cache.oldestVictim(wrap_base));
        try testing.expectEqual(Scalar.oldestVictim(&cache, wrap_base), cache.oldestVictim(wrap_base));
    }
    // Tie across 24-bit wrap-around boundary at 0x00FF_FFFE.
    cache.ages[wrap_base..][0..RowCache.WAYS].* = .{ 5, 0x00FF_FFFF, 0x00FF_FFFE, 0, 1, 0x00FF_FFFE, 5, 0 };
    try testing.expectEqual(wrap_base + 2, cache.oldestVictim(wrap_base));
    try testing.expectEqual(Scalar.oldestVictim(&cache, wrap_base), cache.oldestVictim(wrap_base));

    // Extreme boundary ticks across 24-bit recency and 8-bit LFU bands.
    const extreme_cases = [_]struct { tick: u32, ages: [RowCache.WAYS]u32 }{
        .{ .tick = 5, .ages = .{ 5, 1, 0, 0x00FF_FFFF, 0x00FF_FFFE, 6, 6, 4 } },
        .{ .tick = 0, .ages = .{ 0, 0x00FF_FFFF, 0x0080_0000, 0x007F_FFFF, 1, 1, 2, 0 } },
        .{ .tick = RowCache.AGE_TICK_MASK, .ages = .{ RowCache.AGE_TICK_MASK, 0x0080_0000, 0, 0, 1, 0x00FF_FFFE, 0x007F_FFFF, 5 } },
    };
    for (extreme_cases) |tc| {
        cache.tick = tc.tick;
        cache.ages[wrap_base..][0..RowCache.WAYS].* = tc.ages;
        try testing.expectEqual(Scalar.oldestVictim(&cache, wrap_base), cache.oldestVictim(wrap_base));
    }

    // 5. Deterministic PRNG stress across 2,000 random sets (including forced ties and extreme ticks).
    var rng = std.Random.DefaultPrng.init(0x5A17_C0DE_1234_5678);
    const rand = rng.random();
    for (0..2000) |iter| {
        const base = (iter % nsets) * RowCache.WAYS;
        cache.tick = switch (iter % 5) {
            0 => 0,
            1 => 5,
            2 => std.math.maxInt(u32),
            else => rand.int(u32),
        };
        for (0..RowCache.WAYS) |way| cache.ages[base + way] = rand.int(u32);
        if (iter % 3 == 0) {
            // Force a tie between two random lanes.
            const a = rand.uintLessThan(usize, RowCache.WAYS);
            const b = rand.uintLessThan(usize, RowCache.WAYS);
            cache.ages[base + b] = cache.ages[base + a];
        }
        try testing.expectEqual(Scalar.oldestVictim(&cache, base), cache.oldestVictim(base));
    }
}

test "engram_store RowCache insertPairLocked and parallel insert preserve exact empty-fill, tie-break, and wrap-around eviction" {
    const testing = std.testing;
    const wl: u32 = 4;

    // 1. Single-set end-to-end test: cold fills in lane order 0..7, duplicate no-op, EMPTY no-op,
    //    doorkeeper rejection on 1st sighting, and LRU victim eviction across u32 tick wrap-around.
    var cache = try RowCache.init(testing.allocator, RowCache.WAYS, wl, 0);
    defer cache.deinit();
    cache.tick = std.math.maxInt(u32) - 3; // wraps during initial 8 fills!

    // Cold fills populate lanes 0..7 in exact ascending order.
    for (0..RowCache.WAYS) |way| {
        var payload: [wl]u8 = undefined;
        std.mem.writeInt(u32, &payload, @intCast(100 + way), .little);
        cache.insertRawLocked(@intCast(10 + way), &payload);
        try testing.expectEqual(@as(?usize, way), cache.find(@intCast(10 + way)));
    }
    // Duplicate and EMPTY inserts are no-ops.
    const saved_tick = cache.tick;
    const dup_payload = [_]u8{ 0xFF, 0xFF, 0xFF, 0xFF };
    cache.insertRawLocked(10, &dup_payload);
    cache.insertRawLocked(RowCache.EMPTY, &dup_payload);
    try testing.expectEqual(saved_tick, cache.tick);

    // Manually set a 24-bit wrap-around tie at lanes 3 and 6 (oldest = 0x00FF_FFFE with tick = 5, equal freq = 1).
    cache.tick = 5;
    cache.ages[0..RowCache.WAYS].* = .{
        RowCache.packAge(5, 1),
        RowCache.packAge(1, 1),
        RowCache.packAge(0, 1),
        RowCache.packAge(0x00FF_FFFE, 1),
        RowCache.packAge(0x00FF_FFFF, 1),
        RowCache.packAge(4, 1),
        RowCache.packAge(0x00FF_FFFE, 1),
        RowCache.packAge(2, 1),
    };

    const newcomer: u32 = 99;
    const newcomer_payload = [_]u8{ 0xDE, 0xAD, 0xBE, 0xEF };
    // 1st sighting on full set: rejected by doorkeeper; lane 3 untouched.
    cache.insertRawLocked(newcomer, &newcomer_payload);
    try testing.expectEqual(@as(?usize, null), cache.find(newcomer));
    try testing.expectEqual(@as(u64, 1), cache.admit_rejects);
    try testing.expectEqual(@as(?usize, 3), cache.find(13));

    // 2nd sighting on full set: admitted into lowest-index tied oldest lane (3), not lane 6.
    cache.insertRawLocked(newcomer, &newcomer_payload);
    try testing.expectEqual(@as(?usize, 3), cache.find(newcomer));
    try testing.expectEqual(@as(?usize, null), cache.find(13));
    try testing.expectEqual(@as(?usize, 6), cache.find(16));
    try testing.expectEqualSlices(u8, &newcomer_payload, cache.lookupRawLocked(newcomer).?);

    // 2. Wide multi-part `insert` (exercises vectorized `Par.run` path across HOST_PART_ROWS*2 misses).
    const wide_sets: usize = 16;
    var wide_cache = try RowCache.init(testing.allocator, wide_sets * RowCache.WAYS, wl, 0);
    defer wide_cache.deinit();
    const n_wide: usize = HOST_PART_ROWS * 2;
    const ids = try testing.allocator.alloc(u32, n_wide);
    defer testing.allocator.free(ids);
    const missed = try testing.allocator.alloc(u32, n_wide);
    defer testing.allocator.free(missed);
    const w = try testing.allocator.alloc(u8, n_wide * wl);
    defer testing.allocator.free(w);

    for (0..n_wide) |i| {
        // Cycle through 320 distinct ids (20/set avg > 8 ways) plus occasional EMPTY sentinels
        // so both empty-slot fills, duplicates, EMPTY skips, and full-set serial fallback run.
        const id: u32 = if (i % 97 == 0) RowCache.EMPTY else @intCast(i % 320);
        ids[i] = id;
        missed[i] = @intCast(i);
        std.mem.writeInt(u32, w[i * wl ..][0..wl], id, .little);
    }
    wide_cache.insert(ids, missed, w, &.{});

    // Every occupied slot must hold a valid non-EMPTY key whose payload matches its id,
    // and no set may contain duplicate keys.
    for (0..wide_sets) |s| {
        const base = s * RowCache.WAYS;
        for (0..RowCache.WAYS) |a| {
            const ka = wide_cache.keys[base + a];
            try testing.expect(ka != RowCache.EMPTY);
            try testing.expectEqual(@as(?usize, base + a), wide_cache.find(ka));
            try testing.expectEqual(ka, std.mem.readInt(u32, wide_cache.w[(base + a) * wl ..][0..wl], .little));
            for (a + 1..RowCache.WAYS) |b| {
                try testing.expect(ka != wide_cache.keys[base + b]);
            }
        }
    }
}

test "engram_store RowCache guarded prefetch: exact hasAll, tryLookupAllWithScales, and lookupWithScales across small and large caches" {
    const testing = std.testing;
    const wl: u32 = 4;
    const sl: u32 = 2;
    const batch_lens = [_]usize{ 0, 1, 3, 4, 5, 8, 9, 64 };
    const cache_sizes = [_]u64{ 64, RowCache.PREFETCH_MIN_KEYS };

    for (cache_sizes) |rows| {
        // Test both cached-scales (`sl > 0`) and RAM-resident-scales (`sl == 0`) modes.
        for ([_]bool{ false, true }) |resident_scales| {
            const cache_sl: u32 = if (resident_scales) 0 else sl;
            var cache = try RowCache.init(testing.allocator, rows, wl, cache_sl);
            defer cache.deinit();

            // Populate 48 resident ids spread across distinct sets (well within both 64-row and 32768-row caches).
            const n_resident: usize = 48;
            const ram_rows: usize = 256;
            const scales_ram: ?[]u8 = if (resident_scales) try testing.allocator.alloc(u8, ram_rows * sl) else null;
            const sidecar: ?*const ScaleBuf = if (scales_ram) |buf| &.{ .data = buf, .rows = ram_rows, .gpa = std.testing.allocator } else null;
            defer if (scales_ram) |buf| testing.allocator.free(buf);
            if (scales_ram) |buf| {
                for (0..ram_rows) |r| {
                    buf[r * sl] = @truncate(r ^ 0xA5);
                    buf[r * sl + 1] = @truncate((r * 7) ^ 0x5A);
                }
            }

            {
                const ins_ids = try testing.allocator.alloc(u32, n_resident);
                defer testing.allocator.free(ins_ids);
                const ins_pos = try testing.allocator.alloc(u32, n_resident);
                defer testing.allocator.free(ins_pos);
                const ins_w = try testing.allocator.alloc(u8, n_resident * wl);
                defer testing.allocator.free(ins_w);
                const ins_s = try testing.allocator.alloc(u8, n_resident * sl);
                defer testing.allocator.free(ins_s);
                for (0..n_resident) |i| {
                    const id: u32 = @intCast(i * 3 + 1); // stays < ram_rows (max = 142)
                    ins_ids[i] = id;
                    ins_pos[i] = @intCast(i);
                    std.mem.writeInt(u32, ins_w[i * wl ..][0..wl], id ^ 0x1357_2468, .little);
                    ins_s[i * sl] = @truncate(id ^ 0xA5);
                    ins_s[i * sl + 1] = @truncate((id * 7) ^ 0x5A);
                }
                cache.insert(ins_ids, ins_pos, ins_w, if (resident_scales) &.{} else ins_s);
            }

            // Also insert one high id >= ram_rows to test scales_ram out-of-bounds rejection.
            const oob_scale_id: u32 = @intCast(ram_rows + 5);
            {
                const one_id = [_]u32{oob_scale_id};
                const one_pos = [_]u32{0};
                var one_w: [wl]u8 = undefined;
                std.mem.writeInt(u32, &one_w, oob_scale_id ^ 0x1357_2468, .little);
                const one_s = [_]u8{ 0x11, 0x22 };
                cache.insert(&one_id, &one_pos, &one_w, if (resident_scales) &.{} else &one_s);
            }

            for (batch_lens) |len| {
                const ids = try testing.allocator.alloc(u32, len);
                defer testing.allocator.free(ids);
                const w_out = try testing.allocator.alloc(u8, len * wl);
                defer testing.allocator.free(w_out);
                const s_out = try testing.allocator.alloc(u8, len * sl);
                defer testing.allocator.free(s_out);
                const missed = try testing.allocator.alloc(u32, len);
                defer testing.allocator.free(missed);

                // 1. All-hit batch (with deliberate repeats when len > n_resident) + tick wrap-around.
                for (0..len) |i| ids[i] = @intCast((i % n_resident) * 3 + 1);
                try testing.expect(cache.hasAll(ids));

                cache.tick = RowCache.AGE_TICK_MASK - 2;
                const hits_before = cache.hits;
                const misses_before = cache.misses;
                @memset(w_out, 0xCC);
                @memset(s_out, 0xDD);
                try testing.expect(cache.tryLookupAllWithScales(ids, w_out, s_out, sidecar, sl));
                try testing.expectEqual(hits_before + len, cache.hits);
                try testing.expectEqual(misses_before, cache.misses);
                const expected_tick = ((RowCache.AGE_TICK_MASK - 2) +% @as(u32, @truncate(len))) & RowCache.AGE_TICK_MASK;
                try testing.expectEqual(expected_tick, cache.tick);

                for (ids, 0..) |id, i| {
                    try testing.expectEqual(id ^ 0x1357_2468, std.mem.readInt(u32, w_out[i * wl ..][0..wl], .little));
                    try testing.expectEqual(@as(u8, @truncate(id ^ 0xA5)), s_out[i * sl]);
                    try testing.expectEqual(@as(u8, @truncate((id * 7) ^ 0x5A)), s_out[i * sl + 1]);
                }
                // Verify each resident id's packed 24-bit recency reflects its last occurrence in `ids` under wrap-around.
                for (ids, 0..) |id, i| {
                    var last = i;
                    for (i + 1..len) |j| if (ids[j] == id) {
                        last = j;
                    };
                    if (last == i) {
                        const slot = cache.find(id).?;
                        const want_tick = ((RowCache.AGE_TICK_MASK - 2) +% @as(u32, @truncate(i + 1))) & RowCache.AGE_TICK_MASK;
                        try testing.expectEqual(want_tick, RowCache.ageTick(cache.ages[slot]));
                        try testing.expect(RowCache.ageFreq(cache.ages[slot]) >= 2);
                    }
                }

                // 2. Mixed hits, misses, and EMPTY sentinels: verify hasAll == false,
                //    tryLookupAllWithScales == false (zero stat/tick mutation), and exact lookupWithScales.
                if (len > 0) {
                    var expected_misses: [64]u32 = undefined;
                    var exp_k: usize = 0;
                    for (0..len) |i| {
                        if (i == len - 1) {
                            ids[i] = RowCache.EMPTY;
                            expected_misses[exp_k] = @intCast(i);
                            exp_k += 1;
                        } else if (i % 4 == 1) {
                            ids[i] = 900_000 + @as(u32, @intCast(i)); // absent miss
                            expected_misses[exp_k] = @intCast(i);
                            exp_k += 1;
                        } else if (resident_scales and i % 7 == 3) {
                            ids[i] = oob_scale_id; // cached key, but scales_ram OOB -> miss
                            expected_misses[exp_k] = @intCast(i);
                            exp_k += 1;
                        } else {
                            ids[i] = @intCast((i % n_resident) * 3 + 1);
                        }
                    }

                    // hasAll must be false whenever any miss or EMPTY is present (last element is always EMPTY).
                    try testing.expect(!cache.hasAll(ids));

                    const saved_tick = cache.tick;
                    const saved_hits = cache.hits;
                    const saved_misses = cache.misses;
                    try testing.expect(!cache.tryLookupAllWithScales(ids, w_out, s_out, sidecar, sl));
                    try testing.expectEqual(saved_tick, cache.tick);
                    try testing.expectEqual(saved_hits, cache.hits);
                    try testing.expectEqual(saved_misses, cache.misses);

                    // lookupWithScales with 24-bit wrap-around tick must return exact miss indices and hit payloads.
                    cache.tick = RowCache.AGE_TICK_MASK - 1;
                    const l_hits_before = cache.hits;
                    const l_misses_before = cache.misses;
                    @memset(w_out, 0xEE);
                    @memset(s_out, 0xFF);
                    const got_k = cache.lookupWithScales(ids, w_out, s_out, missed, sidecar, sl);
                    try testing.expectEqual(exp_k, got_k);
                    try testing.expectEqualSlices(u32, expected_misses[0..exp_k], missed[0..got_k]);
                    try testing.expectEqual(l_hits_before + (len - exp_k), cache.hits);
                    try testing.expectEqual(l_misses_before + exp_k, cache.misses);
                    try testing.expectEqual(((RowCache.AGE_TICK_MASK - 1) +% @as(u32, @truncate(len - exp_k))) & RowCache.AGE_TICK_MASK, cache.tick);

                    var hit_step: u32 = 0;
                    var mi: usize = 0;
                    for (ids, 0..) |id, i| {
                        if (mi < exp_k and expected_misses[mi] == i) {
                            mi += 1;
                            continue;
                        }
                        hit_step += 1;
                        try testing.expectEqual(id ^ 0x1357_2468, std.mem.readInt(u32, w_out[i * wl ..][0..wl], .little));
                        try testing.expectEqual(@as(u8, @truncate(id ^ 0xA5)), s_out[i * sl]);
                        try testing.expectEqual(@as(u8, @truncate((id * 7) ^ 0x5A)), s_out[i * sl + 1]);
                    }
                    try testing.expectEqual(len - exp_k, @as(usize, hit_step));
                } else {
                    // Empty batch lookupWithScales must be an exact no-op.
                    const saved_tick = cache.tick;
                    const saved_hits = cache.hits;
                    const saved_misses = cache.misses;
                    try testing.expectEqual(@as(usize, 0), cache.lookupWithScales(ids, w_out, s_out, missed, sidecar, sl));
                    try testing.expectEqual(saved_tick, cache.tick);
                    try testing.expectEqual(saved_hits, cache.hits);
                    try testing.expectEqual(saved_misses, cache.misses);
                }
            }
        }
    }
}

test "engram_store RowCache guarded prefetch parallel hasAll and tryLookupAllWithScales match serial ages and payloads" {
    const testing = std.testing;
    const wl: u32 = 4;
    const sl: u32 = 2;
    const n_wide: usize = HOST_PART_ROWS * 2; // forces parts >= 2 (fanOut)
    try testing.expect(hostParts(n_wide) >= 2);

    const ids = try testing.allocator.alloc(u32, n_wide);
    defer testing.allocator.free(ids);
    const w_out = try testing.allocator.alloc(u8, n_wide * wl);
    defer testing.allocator.free(w_out);
    const s_out = try testing.allocator.alloc(u8, n_wide * sl);
    defer testing.allocator.free(s_out);

    for ([_]u64{ 1024, RowCache.PREFETCH_MIN_KEYS }) |rows| {
        var cache = try RowCache.init(testing.allocator, rows, wl, sl);
        defer cache.deinit();

        const n_resident: usize = 256;
        const ins_ids = try testing.allocator.alloc(u32, n_resident);
        defer testing.allocator.free(ins_ids);
        const ins_pos = try testing.allocator.alloc(u32, n_resident);
        defer testing.allocator.free(ins_pos);
        const ins_w = try testing.allocator.alloc(u8, n_resident * wl);
        defer testing.allocator.free(ins_w);
        const ins_s = try testing.allocator.alloc(u8, n_resident * sl);
        defer testing.allocator.free(ins_s);
        for (0..n_resident) |i| {
            const id: u32 = @intCast(i * 5 + 3);
            ins_ids[i] = id;
            ins_pos[i] = @intCast(i);
            std.mem.writeInt(u32, ins_w[i * wl ..][0..wl], id ^ 0xCAFE_BABE, .little);
            ins_s[i * sl] = @truncate(id);
            ins_s[i * sl + 1] = @truncate(id >> 4);
        }
        cache.insert(ins_ids, ins_pos, ins_w, ins_s);

        // Build a pseudo-random all-hit batch with heavy repeats across partitions.
        var last_step: [n_resident]u32 = @splat(0);
        var rng = std.Random.DefaultPrng.init(0x5054_1E57);
        for (0..n_wide) |i| {
            const idx = rng.random().uintLessThan(usize, n_resident);
            ids[i] = ins_ids[idx];
            last_step[idx] = @intCast(i + 1);
        }

        try testing.expect(cache.hasAll(ids));

        // Force 24-bit tick wrap-around across the 32768-element parallel batch.
        var hit_counts: [n_resident]u32 = @splat(0);
        for (ids) |id| {
            const idx = (id - 3) / 5;
            hit_counts[idx] += 1;
        }
        const start_tick: u32 = RowCache.AGE_TICK_MASK - 100;
        cache.tick = start_tick;
        @memset(w_out, 0);
        @memset(s_out, 0);
        try testing.expect(cache.tryLookupAllWithScales(ids, w_out, s_out, null, 0));
        try testing.expectEqual((start_tick +% @as(u32, @truncate(n_wide))) & RowCache.AGE_TICK_MASK, cache.tick);
        try testing.expectEqual(@as(u64, n_wide), cache.hits);

        // Verify sampled & boundary outputs and exact last-occurrence 24-bit recency + 8-bit LFU for every resident id.
        for (0..n_wide) |i| {
            const id = ids[i];
            try testing.expectEqual(id ^ 0xCAFE_BABE, std.mem.readInt(u32, w_out[i * wl ..][0..wl], .little));
            try testing.expectEqual(@as(u8, @truncate(id)), s_out[i * sl]);
            try testing.expectEqual(@as(u8, @truncate(id >> 4)), s_out[i * sl + 1]);
        }
        for (ins_ids, 0..) |id, idx| {
            if (last_step[idx] == 0) continue;
            const slot = cache.find(id).?;
            const want_tick = (start_tick +% last_step[idx]) & RowCache.AGE_TICK_MASK;
            const want_freq: u8 = @intCast(@min(@as(u32, 1) + hit_counts[idx], 255));
            try testing.expectEqual(RowCache.packAge(want_tick, want_freq), cache.ages[slot]);
        }

        // Inject a single EMPTY sentinel near the end of part 1: both hasAll and tryLookupAllWithScales must fail cleanly.
        const saved_tick = cache.tick;
        const saved_hits = cache.hits;
        const saved_id = ids[n_wide - 3];
        ids[n_wide - 3] = RowCache.EMPTY;
        try testing.expect(!cache.hasAll(ids));
        try testing.expect(!cache.tryLookupAllWithScales(ids, w_out, s_out, null, 0));
        try testing.expectEqual(saved_tick, cache.tick);
        try testing.expectEqual(saved_hits, cache.hits);
        ids[n_wide - 3] = saved_id;
    }
}

test "engram_store openUncachedFd, preadExact, and tiered RowCache sizing helpers" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    const gib: u64 = 1 << 30;

    // 1. effectiveRamBytes + tieredCacheCapRows + singleTableRowCacheBytes
    try testing.expectEqual(@as(u64, 128 * gib), effectiveRamBytes(128 * gib, 0));
    try testing.expectEqual(@as(u64, 48 * gib), effectiveRamBytes(128 * gib, 480));
    try testing.expectEqual(@as(u64, 128 * gib), effectiveRamBytes(128 * gib, 2560));
    try testing.expectEqual(@as(u64, 48 * gib), effectiveRamBytes(0, 480));

    try testing.expectEqual(@as(u64, 0), tieredCacheCapRows(0, &default_single_table_tiers));
    try testing.expectEqual(@as(u64, 0), tieredCacheCapRows(31 * gib, &default_single_table_tiers));
    try testing.expectEqual(@as(u64, 256 << 10), tieredCacheCapRows(32 * gib, &default_single_table_tiers));
    try testing.expectEqual(@as(u64, 512 << 10), tieredCacheCapRows(64 * gib, &default_single_table_tiers));
    try testing.expectEqual(@as(u64, 1 << 20), tieredCacheCapRows(128 * gib, &default_single_table_tiers));
    try testing.expectEqual(@as(u64, 32 << 10), tieredCacheCapRowsWithEnv(16 * gib, &default_single_table_tiers, .{ .cache_rows = 32 << 10 }));

    try testing.expectEqual(RowCache.bytesFor(256 << 10, 320, 0), singleTableRowCacheBytes(10_000_000, 320, BatchPool.ROW_BUF, 48 * gib, &default_single_table_tiers, .{}));
    try testing.expectEqual(RowCache.bytesFor(64, 320, 0), singleTableRowCacheBytes(64, 320, BatchPool.ROW_BUF, 128 * gib, &default_single_table_tiers, .{}));
    try testing.expectEqual(@as(u64, 0), singleTableRowCacheBytes(10_000_000, BatchPool.ROW_BUF + 1, BatchPool.ROW_BUF, 128 * gib, &default_single_table_tiers, .{}));
    try testing.expectEqual(@as(u64, 0), singleTableRowCacheBytes(10_000_000, @as(u64, std.math.maxInt(u32)) + 1, std.math.maxInt(u64), 128 * gib, &default_single_table_tiers, .{}));
    try testing.expectEqual(@as(u64, 0), singleTableRowCacheBytes(10_000_000, 320, BatchPool.ROW_BUF, 16 * gib, &default_single_table_tiers, .{}));

    // 2. openUncachedFd + preadExact
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const payload = "0123456789abcdef";
    try td.dir.writeFile(io, .{ .sub_path = "sample.bin", .data = payload });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try td.dir.realPath(io, &root);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&full, "{s}/sample.bin", .{root[0..rlen]}, 0);
    var missing_buf: [std.fs.max_path_bytes]u8 = undefined;
    const missing = try std.fmt.bufPrintSentinel(&missing_buf, "{s}/nope.bin", .{root[0..rlen]}, 0);

    try testing.expectError(error.FileNotFound, openUncachedFd(missing));

    const Hook = struct {
        var enabled: usize = 0;
        var disabled: usize = 0;
        fn on(_: c_int, enable: bool) void {
            if (enable) enabled += 1 else disabled += 1;
        }
    };
    const saved = test_hooks.on_fcntl_nocache;
    defer test_hooks.on_fcntl_nocache = saved;
    Hook.enabled = 0;
    Hook.disabled = 0;
    test_hooks.on_fcntl_nocache = Hook.on;

    const fd = try openUncachedFd(path);
    defer _ = std.c.close(fd);
    try testing.expectEqual(@as(usize, 1), Hook.enabled);
    try testing.expectEqual(@as(usize, 0), Hook.disabled);

    var out: [6]u8 = undefined;
    try testing.expect(preadExact(fd, &out, 4));
    try testing.expectEqualStrings("456789", &out);
    try testing.expect(!preadExact(fd, &out, 14));
    try testing.expect(!preadExact(fd, &out, std.math.maxInt(u64)));
    try testing.expect(!preadExact(fd, &out, @as(u64, @intCast(std.math.maxInt(std.c.off_t)))));
    try testing.expect(!preadExact(-1, &out, 0));
}

test "engram_store BatchPool: narrow and wide sorted dedup gathers integrate with RowCache and propagate errors" {
    const testing = std.testing;
    const a = testing.allocator;

    const FakeStore = struct {
        const N_ROWS = 128;
        const ROW_LEN = 8;

        fn readSite(_: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
            if (row_id < 0 or row_id >= N_ROWS or region >= 2) return false;
            const r: u32 = @intCast(row_id);
            const val: u32 = r *% 37 +% @as(u32, @intCast(region)) *% 1000 +% 7;
            std.mem.writeInt(u32, buf[region * 4 ..][0..4], val, .little);
            return true;
        }

        fn readSingle(_: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
            if (row_id < 0 or row_id >= N_ROWS or region != 0 or buf.len < ROW_LEN) return false;
            const r: u32 = @intCast(row_id);
            std.mem.writeInt(u32, buf[0..4], r ^ 0xA5A5_5A5A, .little);
            std.mem.writeInt(u32, buf[4..8], r *% 13 +% 1, .little);
            return true;
        }

        fn readSingleAwaitCondvar(raw_ctx: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
            const p: *const BatchPool = @ptrCast(@alignCast(raw_ctx));
            if (row_id == 0) {
                const io = std.Io.Threaded.global_single_threaded.io();
                // Ensure the caller thread enters `part_done_cv.wait` before the fast in-memory
                // workers finish all 40 rows (prevents ReleaseFast races on high-core hosts).
                var spins: usize = 0;
                while (p.condvar_waits.load(.acquire) == 0 and spins < 500) : (spins += 1) {
                    std.Io.sleep(io, .fromMicroseconds(100), .awake) catch {};
                }
            }
            return readSingle(raw_ctx, row_id, region, buf);
        }

        const EmitCtx = struct {
            out: []u8,
            fn emit(raw_ctx: *anyopaque, raw: []const u8, refs: []const BatchPool.RowRead) void {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                for (refs) |ref| @memcpy(self.out[ref.dst * ROW_LEN ..][0..ROW_LEN], raw[0..ROW_LEN]);
            }
        };
    };

    const pool = try BatchPool.create(a);
    defer pool.destroy();
    var cache = try RowCache.init(a, 128, FakeStore.ROW_LEN, 0);
    defer cache.deinit();
    var dummy: u8 = 0;

    // 1. Narrow 2-region batch with duplicates + RowCache hit on repeat.
    const narrow_ids = [_]i64{ 19, 3, 19, 50, 3, 7 };
    try testing.expect(pool.runNarrow(&dummy, FakeStore.readSite, 2, &cache, &narrow_ids));
    try testing.expectEqual(@as(u64, 1), pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u64, 4 * 2), pool.narrow_preads.load(.monotonic));
    for (narrow_ids, 0..) |rid, idx| {
        const r: u32 = @intCast(rid);
        const b = &pool.bufs[pool.slotOf(idx)];
        try testing.expectEqual(r *% 37 +% 7, std.mem.readInt(u32, b[0..4], .little));
        try testing.expectEqual(r *% 37 +% 1007, std.mem.readInt(u32, b[4..8], .little));
    }
    // Repeat narrow batch hits RowCache completely (0 new runs, 0 new preads).
    try testing.expect(pool.runNarrow(&dummy, FakeStore.readSite, 2, &cache, &narrow_ids));
    try testing.expectEqual(@as(u64, 1), pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u64, 8), pool.narrow_preads.load(.monotonic));
    // Invalid row fails cleanly.
    try testing.expect(!pool.runNarrow(&dummy, FakeStore.readSite, 2, null, &.{ 0, -1 }));

    // 2. Wide 1-region batch (> MAX_ROWS) with duplicates + RowCache hit on repeat + condvar wait path.
    var cache2 = try RowCache.init(a, 128, FakeStore.ROW_LEN, 0);
    defer cache2.deinit();
    var wide_ids: [100]i64 = undefined;
    for (&wide_ids, 0..) |*r, i| r.* = @intCast((i * 11 + 5) % 40);
    const out1 = try a.alloc(u8, wide_ids.len * FakeStore.ROW_LEN);
    defer a.free(out1);
    const out2 = try a.alloc(u8, wide_ids.len * FakeStore.ROW_LEN);
    defer a.free(out2);
    var emit1: FakeStore.EmitCtx = .{ .out = out1 };
    var emit2: FakeStore.EmitCtx = .{ .out = out2 };

    pool.caller_participates = false;
    try testing.expect(try pool.runWide(a, pool, FakeStore.readSingleAwaitCondvar, &cache2, FakeStore.ROW_LEN, &wide_ids, &emit1, FakeStore.EmitCtx.emit));
    try testing.expectEqual(@as(u64, 40), pool.wide_preads.load(.monotonic));
    try testing.expect(pool.condvar_waits.load(.monotonic) > 0);
    for (wide_ids, 0..) |rid, idx| {
        const r: u32 = @intCast(rid);
        const slice = out1[idx * FakeStore.ROW_LEN ..][0..FakeStore.ROW_LEN];
        try testing.expectEqual(r ^ 0xA5A5_5A5A, std.mem.readInt(u32, slice[0..4], .little));
        try testing.expectEqual(r *% 13 +% 1, std.mem.readInt(u32, slice[4..8], .little));
    }
    const runs_before_hit = pool.runs.load(.monotonic);
    try testing.expect(try pool.runWide(a, &dummy, FakeStore.readSingle, &cache2, FakeStore.ROW_LEN, &wide_ids, &emit2, FakeStore.EmitCtx.emit));
    try testing.expectEqual(runs_before_hit, pool.runs.load(.monotonic));
    try testing.expectEqual(@as(u64, 40), pool.wide_preads.load(.monotonic));
    try testing.expectEqualSlices(u8, out1, out2);

    // 3. Mismatched RowCache geometries (sl != 0, wl == 0, wl != row_bytes, wl > ROW_BUF) must be safely
    //    bypassed without panicking or corrupting the cache on both runNarrow and runWide.
    pool.caller_participates = true;
    {
        var cache_with_scales = try RowCache.init(a, 16, FakeStore.ROW_LEN, 2);
        defer cache_with_scales.deinit();
        var cache_zero_wl = try RowCache.init(a, 16, 0, 0);
        defer cache_zero_wl.deinit();
        var cache_oversized = try RowCache.init(a, 16, BatchPool.ROW_BUF + 16, 0);
        defer cache_oversized.deinit();
        var cache_smaller_wl = try RowCache.init(a, 16, 4, 0);
        defer cache_smaller_wl.deinit();

        const preads_narrow0 = pool.narrow_preads.load(.monotonic);
        try testing.expect(pool.runNarrow(&dummy, FakeStore.readSite, 2, &cache_with_scales, &.{ 1, 2 }));
        try testing.expect(pool.runNarrow(&dummy, FakeStore.readSite, 2, &cache_zero_wl, &.{ 1, 2 }));
        try testing.expect(pool.runNarrow(&dummy, FakeStore.readSite, 2, &cache_oversized, &.{ 1, 2 }));
        try testing.expectEqual(preads_narrow0 + 3 * 4, pool.narrow_preads.load(.monotonic));
        try testing.expect(!cache_with_scales.hasAll(&.{1}));
        try testing.expect(!cache_zero_wl.hasAll(&.{1}));
        try testing.expect(!cache_oversized.hasAll(&.{1}));

        var out_mis: [2 * FakeStore.ROW_LEN]u8 = undefined;
        var emit_mis: FakeStore.EmitCtx = .{ .out = &out_mis };
        const preads_wide0 = pool.wide_preads.load(.monotonic);
        try testing.expect(try pool.runWide(a, &dummy, FakeStore.readSingle, &cache_smaller_wl, FakeStore.ROW_LEN, &.{ 3, 4 }, &emit_mis, FakeStore.EmitCtx.emit));
        try testing.expect(try pool.runWide(a, &dummy, FakeStore.readSingle, &cache_with_scales, FakeStore.ROW_LEN, &.{ 3, 4 }, &emit_mis, FakeStore.EmitCtx.emit));
        try testing.expectEqual(preads_wide0 + 4, pool.wide_preads.load(.monotonic));
        // Neither mismatched cache may have received truncated/corrupted rows.
        try testing.expect(!cache_smaller_wl.hasAll(&.{3}));
        try testing.expect(!cache_smaller_wl.hasAll(&.{4}));
        try testing.expect(!cache_with_scales.hasAll(&.{3}));
    }
}

test "PoolCore, PartBatch, and BatchPool isolate contended atomics and independent lock groups on distinct cache lines" {
    const testing = std.testing;
    const cl = std.atomic.cache_line;

    try testing.expect(@alignOf(PoolCore) >= cl);
    const core_isolated = [_]usize{
        @offsetOf(PoolCore, "refs") / cl,
        @offsetOf(PoolCore, "pf_mu") / cl,
        @offsetOf(PoolCore, "part_mu") / cl,
    };
    for (core_isolated, 0..) |line_a, i| {
        for (core_isolated[i + 1 ..]) |line_b| try testing.expect(line_a != line_b);
        inline for (.{ "gpa", "quarantined", "pf_head", "batch", "batch_seq", "workers" }) |tail_field| {
            try testing.expect(line_a != @offsetOf(PoolCore, tail_field) / cl);
        }
    }

    try testing.expect(@alignOf(PoolCore.PartBatch) >= cl);
    const next_line = @offsetOf(PoolCore.PartBatch, "next_part") / cl;
    const failed_line = @offsetOf(PoolCore.PartBatch, "failed") / cl;
    try testing.expect(next_line != failed_line);
    inline for (.{ "ctx", "run_part", "is_stopped", "parts", "wake_budget", "active_workers" }) |field_name| {
        const line = @offsetOf(PoolCore.PartBatch, field_name) / cl;
        try testing.expect(next_line != line);
        try testing.expect(failed_line != line);
    }

    try testing.expect(@alignOf(BatchPool) >= cl);
    const bp_isolated = [_]usize{
        @offsetOf(BatchPool, "wide_preads") / cl,
        @offsetOf(BatchPool, "narrow_preads") / cl,
    };
    for (bp_isolated, 0..) |line_a, i| {
        for (bp_isolated[i + 1 ..]) |line_b| try testing.expect(line_a != line_b);
        inline for (.{ "read_pool", "gpa", "caller_participates", "condvar_waits", "failed", "runs", "unique_rows", "bufs" }) |tail_field| {
            try testing.expect(line_a != @offsetOf(BatchPool, tail_field) / cl);
        }
    }
}

test "ReadPool.submitPrefetch retries on replacement PoolCore when racing with quarantine" {
    const testing = std.testing;

    const DummyJob = struct {
        node: PrefetchNode,
        mu: std.Io.Mutex = .init,
        cv: std.Io.Condition = .init,
        refs: std.atomic.Value(u32) = .init(1),
        ran: std.atomic.Value(u32) = .init(0),
        ended: bool = false,
        stopped: std.atomic.Value(bool) = .init(false),
        ran_core: ?*PoolCore = null,

        const vtable: PrefetchVTable = .{
            .run_body = runBody,
            .retain = retain,
            .release = release,
            .mark_ended = markEnded,
            .request_stop = requestStop,
            .is_ended = isEnded,
        };

        fn fromNode(n: *PrefetchNode) *@This() {
            return @fieldParentPtr("node", n);
        }
        fn runBody(n: *PrefetchNode, core: *PoolCore) void {
            const self = fromNode(n);
            self.ran_core = core;
            _ = self.ran.fetchAdd(1, .acq_rel);
        }
        fn retain(n: *PrefetchNode) void {
            _ = fromNode(n).refs.fetchAdd(1, .monotonic);
        }
        fn release(n: *PrefetchNode) void {
            const self = fromNode(n);
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                if (self.node.core) |c| {
                    self.node.core = null;
                    c.release();
                }
            }
        }
        fn markEnded(n: *PrefetchNode) void {
            const io = std.Io.Threaded.global_single_threaded.io();
            const self = fromNode(n);
            self.mu.lockUncancelable(io);
            self.ended = true;
            self.cv.broadcast(io);
            self.mu.unlock(io);
        }
        fn requestStop(n: *PrefetchNode) void {
            fromNode(n).stopped.store(true, .release);
        }
        fn isEnded(n: *const PrefetchNode) bool {
            const self: *const @This() = @fieldParentPtr("node", n);
            return self.ended;
        }
        fn waitEnded(self: *@This()) void {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            while (!self.ended) self.cv.waitUncancelable(io, &self.mu);
        }
    };

    const Hook = struct {
        var fired: bool = false;
        var quarantined_core: ?*PoolCore = null;
        fn onBeforeSubmit(pool: *ReadPool, core: *PoolCore) void {
            if (!fired) {
                fired = true;
                quarantined_core = core;
                pool.quarantine(core);
            }
        }
    };
    Hook.fired = false;
    Hook.quarantined_core = null;
    const saved = test_hooks.on_before_submit_prefetch;
    defer test_hooks.on_before_submit_prefetch = saved;
    test_hooks.on_before_submit_prefetch = Hook.onBeforeSubmit;

    var job: DummyJob = .{ .node = .{ .vtable = &DummyJob.vtable } };
    defer DummyJob.release(&job.node);
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();

    try testing.expect(pool.submitPrefetch(&job.node));
    job.waitEnded();

    // The quarantine race must retry on the fresh replacement core rather than silently
    // marking the job ended with zero executions.
    try testing.expect(Hook.fired);
    try testing.expectEqual(@as(u32, 1), job.ran.load(.acquire));
    try testing.expect(job.ran_core != null);
    try testing.expect(job.ran_core != Hook.quarantined_core);
    try testing.expect(job.node.core == job.ran_core);

    // A non-quarantined stopped core must still mark the node ended and return `true`
    // (never `false`, which would trigger a standalone fallback thread on a stopped pool).
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        const cur = pool.core.?;
        cur.pf_mu.lockUncancelable(io);
        cur.pf_stop = true;
        cur.pf_mu.unlock(io);
        var stopped_job: DummyJob = .{ .node = .{ .vtable = &DummyJob.vtable } };
        defer DummyJob.release(&stopped_job.node);
        try testing.expect(pool.submitPrefetch(&stopped_job.node));
        try testing.expect(stopped_job.ended);
        try testing.expectEqual(@as(u32, 0), stopped_job.ran.load(.acquire));
        try testing.expect(stopped_job.node.core == null);
        try testing.expect(stopped_job.node.pool == null);
    }
}

test "engram_store E3 RowCache.insert differential parity across empty, cold, transition, and steady-state full wide batches" {
    const testing = std.testing;
    const a = testing.allocator;

    const Ref = struct {
        fn insertSerial(c: *RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
            c.lock();
            defer c.unlock();
            for (missed) |i| {
                const id = ids[i];
                const w_slice = if (c.wl > 0) w[i * c.wl ..][0..c.wl] else &.{};
                const s_slice = if (c.sl > 0) s[i * c.sl ..][0..c.sl] else &.{};
                c.insertPairLocked(id, w_slice, s_slice);
            }
        }
    };

    // 1. Empty batch, single-element, EMPTY sentinel, and steady-state full wide batch (including >= PREFETCH_MIN_KEYS).
    for ([_]struct { rows: u64, wl: u32, sl: u32 }{
        .{ .rows = 16 * RowCache.WAYS, .wl = 77, .sl = 3 }, // non-pow2 wl/sl (exercises fastCopy 64B+16B+scalar tail)
        .{ .rows = RowCache.PREFETCH_MIN_KEYS, .wl = 4, .sl = 0 }, // >= PREFETCH_MIN_KEYS (exercises @prefetch serial path)
    }) |cfg| {
        var got = try RowCache.init(a, cfg.rows, cfg.wl, cfg.sl);
        defer got.deinit();
        var ref = try RowCache.init(a, cfg.rows, cfg.wl, cfg.sl);
        defer ref.deinit();
        const n_slots: usize = @intCast(cfg.rows);
        try testing.expectEqual(n_slots, got.empty_slots);

        // Empty insert is a bit-exact no-op.
        got.insert(&.{}, &.{}, &.{}, &.{});
        try testing.expectEqual(n_slots, got.empty_slots);
        try testing.expectEqual(@as(u32, 0), got.tick);

        // Fill every slot via a wide batch (for small cache) or direct full population (for 32K cache).
        const n_fill = @max(n_slots, HOST_PART_ROWS * 2);
        const fill_ids = try a.alloc(u32, n_fill);
        defer a.free(fill_ids);
        const fill_pos = try a.alloc(u32, n_fill);
        defer a.free(fill_pos);
        const fill_w = try a.alloc(u8, n_fill * cfg.wl);
        defer a.free(fill_w);
        const fill_s = try a.alloc(u8, n_fill * cfg.sl);
        defer a.free(fill_s);
        const nsets_cfg = n_slots / RowCache.WAYS;
        const per_set_counts = try a.alloc(u8, nsets_cfg);
        defer a.free(per_set_counts);
        @memset(per_set_counts, 0);
        var filled_cnt: usize = 0;
        var next_id: u32 = 0;
        while (filled_cnt < n_slots) : (next_id += 1) {
            const si = got.setIndex(next_id);
            if (per_set_counts[si] < RowCache.WAYS) {
                per_set_counts[si] += 1;
                fill_ids[filled_cnt] = next_id;
                filled_cnt += 1;
            }
        }
        for (n_slots..n_fill) |i| fill_ids[i] = fill_ids[i % n_slots];
        for (0..n_fill) |i| {
            const id = fill_ids[i];
            fill_pos[i] = @intCast(i);
            for (0..cfg.wl) |b| fill_w[i * cfg.wl + b] = @truncate(id *% 31 +% b);
            for (0..cfg.sl) |b| fill_s[i * cfg.sl + b] = @truncate(id *% 17 +% b +% 5);
        }
        got.insert(fill_ids, fill_pos, fill_w, fill_s);
        Ref.insertSerial(&ref, fill_ids, fill_pos, fill_w, fill_s);
        try testing.expectEqual(@as(usize, 0), got.empty_slots);
        try testing.expectEqual(@as(usize, 0), ref.empty_slots);
        try testing.expectEqualSlices(u32, ref.keys, got.keys);
        try testing.expectEqualSlices(u8, ref.w, got.w);
        try testing.expectEqualSlices(u8, ref.s, got.s);

        // Sync tick/ages before steady-state full-cache wide insert so both start from identical full state.
        @memcpy(got.ages, ref.ages);
        got.tick = ref.tick;

        // Steady-state full-cache wide insert (empty_slots == 0 skips fanOut and runs insertSerialLocked + @prefetch):
        // must match Ref.insertSerial 100% bit-for-bit across keys, ages, w, s, tick, admit_rejects, and doorkeeper state.
        const n_wide: usize = HOST_PART_ROWS * 2;
        const w_ids = try a.alloc(u32, n_wide);
        defer a.free(w_ids);
        const w_pos = try a.alloc(u32, n_wide);
        defer a.free(w_pos);
        const w_buf = try a.alloc(u8, n_wide * cfg.wl);
        defer a.free(w_buf);
        const s_buf = try a.alloc(u8, n_wide * cfg.sl);
        defer a.free(s_buf);
        var prng = std.Random.DefaultPrng.init(0xE3_F011);
        const rnd = prng.random();
        for (0..n_wide) |i| {
            const id: u32 = if (i % 131 == 0) RowCache.EMPTY else @intCast(n_slots + rnd.uintLessThan(usize, n_slots * 2));
            w_ids[i] = id;
            w_pos[i] = @intCast(i);
            for (0..cfg.wl) |b| w_buf[i * cfg.wl + b] = @truncate(id *% 13 +% b +% 3);
            for (0..cfg.sl) |b| s_buf[i * cfg.sl + b] = @truncate(id *% 7 +% b +% 9);
        }
        got.insert(w_ids, w_pos, w_buf, s_buf);
        Ref.insertSerial(&ref, w_ids, w_pos, w_buf, s_buf);

        try testing.expectEqual(@as(usize, 0), got.empty_slots);
        try testing.expectEqual(ref.tick, got.tick);
        try testing.expectEqual(ref.admit_rejects, got.admit_rejects);
        try testing.expectEqual(ref.filter_bits_set, got.filter_bits_set);
        try testing.expectEqual(ref.filter_resets, got.filter_resets);
        try testing.expectEqualSlices(u64, ref.filter, got.filter);
        try testing.expectEqualSlices(u32, ref.keys, got.keys);
        try testing.expectEqualSlices(u32, ref.ages, got.ages);
        try testing.expectEqualSlices(u8, ref.w, got.w);
        try testing.expectEqualSlices(u8, ref.s, got.s);
    }
}

test "engram_store E4 tryLookupAllWithScales and tryLookupAllAllocWithScales differential parity across serial, stack-boundary, non-pow2 parallel, and no-slots fallback" {
    const testing = std.testing;
    const a = testing.allocator;

    const Ref = struct {
        fn lookup(
            c: *RowCache,
            ids: []const u32,
            w: []u8,
            s: []u8,
            scales_ram: ?[]const u8,
            sdim: u32,
        ) bool {
            if (sdim > 0 and c.sl == 0 and scales_ram == null) return false;
            for (ids) |id| {
                if (c.find(id) == null) return false;
                if (sdim > 0 and c.sl == 0) {
                    if ((@as(u64, id) + 1) * @as(u64, sdim) > scales_ram.?.len) return false;
                }
            }
            for (ids, 0..) |id, i| {
                const slot = c.find(id).?;
                c.bump(slot);
                if (c.wl > 0) @memcpy(w[i * c.wl ..][0..c.wl], c.w[slot * c.wl ..][0..c.wl]);
                if (c.sl > 0) {
                    @memcpy(s[i * c.sl ..][0..c.sl], c.s[slot * c.sl ..][0..c.sl]);
                } else if (sdim > 0) {
                    @memcpy(s[i * sdim ..][0..sdim], scales_ram.?[@as(usize, id) * sdim ..][0..sdim]);
                }
            }
            c.hits += ids.len;
            return true;
        }
    };

    const wl: u32 = 77; // exercises fastCopy 64B SIMD + 16B? no, 64B + 13B scalar; plus 256 in separate check
    const sl: u32 = 5;
    const n_resident: usize = 128;
    const ram_rows: usize = 512;

    for ([_]bool{ false, true }) |resident_scales| {
        const cache_sl: u32 = if (resident_scales) 0 else sl;
        var got_cache = try RowCache.init(a, 1024, wl, cache_sl);
        defer got_cache.deinit();
        var ref_cache = try RowCache.init(a, 1024, wl, cache_sl);
        defer ref_cache.deinit();

        const scales_ram: ?[]u8 = if (resident_scales) try a.alloc(u8, ram_rows * sl) else null;
        const sidecar: ?*const ScaleBuf = if (scales_ram) |buf| &.{ .data = buf, .rows = ram_rows, .gpa = std.testing.allocator } else null;
        defer if (scales_ram) |buf| a.free(buf);
        if (scales_ram) |buf| {
            for (0..ram_rows) |r| {
                for (0..sl) |b| buf[r * sl + b] = @truncate(r *% 29 +% b +% 1);
            }
        }

        // Seed identical resident rows into both caches.
        {
            const seed_ids = try a.alloc(u32, n_resident);
            defer a.free(seed_ids);
            const seed_pos = try a.alloc(u32, n_resident);
            defer a.free(seed_pos);
            const seed_w = try a.alloc(u8, n_resident * wl);
            defer a.free(seed_w);
            const seed_s = try a.alloc(u8, n_resident * sl);
            defer a.free(seed_s);
            for (0..n_resident) |i| {
                const id: u32 = @intCast(i * 3 + 2);
                seed_ids[i] = id;
                seed_pos[i] = @intCast(i);
                for (0..wl) |b| seed_w[i * wl + b] = @truncate(id *% 37 +% b);
                for (0..sl) |b| seed_s[i * sl + b] = @truncate(id *% 29 +% b +% 1);
            }
            got_cache.insert(seed_ids, seed_pos, seed_w, if (resident_scales) &.{} else seed_s);
            ref_cache.insert(seed_ids, seed_pos, seed_w, if (resident_scales) &.{} else seed_s);
        }

        // Test empty (0), small (24), exact stack boundary (4096), heap-slots serial (4097), and non-pow2 parallel (49152 -> parts=3).
        var prng = std.Random.DefaultPrng.init(0xE4_CAFE);
        const rnd = prng.random();
        for ([_]usize{ 0, 24, RowCache.TRY_LOOKUP_STACK_SLOTS, RowCache.TRY_LOOKUP_STACK_SLOTS + 1, HOST_PART_ROWS * 3 }) |n| {
            const ids = try a.alloc(u32, n);
            defer a.free(ids);
            for (ids) |*id| id.* = @intCast(rnd.uintLessThan(usize, n_resident) * 3 + 2);

            const ref_w = try a.alloc(u8, n * wl);
            defer a.free(ref_w);
            const ref_s = try a.alloc(u8, n * sl);
            defer a.free(ref_s);
            const got_w = try a.alloc(u8, n * wl);
            defer a.free(got_w);
            const got_s = try a.alloc(u8, n * sl);
            defer a.free(got_s);

            const start_tick: u32 = std.math.maxInt(u32) - 50;
            ref_cache.tick = start_tick;
            got_cache.tick = start_tick;
            @memcpy(got_cache.ages, ref_cache.ages);
            got_cache.hits = ref_cache.hits;
            got_cache.misses = ref_cache.misses;

            // 1. tryLookupAllWithScales bit-exact parity vs Ref.lookup.
            try testing.expect(Ref.lookup(&ref_cache, ids, ref_w, ref_s, scales_ram, sl));
            try testing.expect(got_cache.tryLookupAllWithScales(ids, got_w, got_s, sidecar, sl));
            try testing.expectEqualSlices(u8, ref_w, got_w);
            try testing.expectEqualSlices(u8, ref_s, got_s);
            try testing.expectEqual(ref_cache.tick, got_cache.tick);
            try testing.expectEqual(ref_cache.hits, got_cache.hits);
            try testing.expectEqual(ref_cache.misses, got_cache.misses);
            try testing.expectEqualSlices(u32, ref_cache.ages, got_cache.ages);

            // 2. tryLookupAllAllocWithScales bit-exact parity vs Ref.lookup.
            got_cache.tick = start_tick;
            @memset(got_cache.ages, 0);
            @memset(ref_cache.ages, 0);
            ref_cache.tick = start_tick;
            got_cache.hits = ref_cache.hits;
            try testing.expect(Ref.lookup(&ref_cache, ids, ref_w, ref_s, scales_ram, sl));
            const alloc_hit = (try got_cache.tryLookupAllAllocWithScales(a, ids, wl, sidecar, sl)) orelse return error.TestExpectedCacheHit;
            defer {
                a.free(alloc_hit.w);
                a.free(alloc_hit.s);
            }
            try testing.expectEqualSlices(u8, ref_w, alloc_hit.w);
            try testing.expectEqualSlices(u8, ref_s, alloc_hit.s);
            try testing.expectEqual(ref_cache.tick, got_cache.tick);
            try testing.expectEqual(ref_cache.hits, got_cache.hits);
            try testing.expectEqualSlices(u32, ref_cache.ages, got_cache.ages);

            // 3. No-slots OOM fallback (probeAllNoSlotsLocked + copyNoSlotsLocked) parity on small/boundary batch.
            if (n == 24) {
                got_cache.tick = start_tick;
                @memset(got_cache.ages, 0);
                @memset(got_w, 0);
                @memset(got_s, 0);
                got_cache.hits = ref_cache.hits - n;
                try testing.expect(got_cache.probeAllNoSlotsLocked(ids, sidecar, sl));
                got_cache.copyNoSlotsLocked(ids, got_w, got_s, sidecar, sl);
                try testing.expectEqualSlices(u8, ref_w, got_w);
                try testing.expectEqualSlices(u8, ref_s, got_s);
                try testing.expectEqual(ref_cache.tick, got_cache.tick);
                try testing.expectEqual(ref_cache.hits, got_cache.hits);
                try testing.expectEqualSlices(u32, ref_cache.ages, got_cache.ages);
            }

            // 4. Miss at middle/end leaves tick, hits, misses, ages untouched and returns null/false with zero leaks.
            if (n > 0) {
                const saved_tick = got_cache.tick;
                const saved_hits = got_cache.hits;
                const saved_misses = got_cache.misses;
                ids[n / 2] = 999_999;
                try testing.expect(!got_cache.tryLookupAllWithScales(ids, got_w, got_s, sidecar, sl));
                try testing.expect((try got_cache.tryLookupAllAllocWithScales(a, ids, wl, sidecar, sl)) == null);
                try testing.expectEqual(saved_tick, got_cache.tick);
                try testing.expectEqual(saved_hits, got_cache.hits);
                try testing.expectEqual(saved_misses, got_cache.misses);
            }
        }
    }
}

test "engram_store E6a BatchPool.sortRowReads and runWide radix parity across boundary, 64-bit, duplicate, negative, and OOM cases" {
    const testing = std.testing;
    const a = testing.allocator;

    // 1. BatchPool.sortRowReads exact stable parity vs std.mem.sort across boundary lengths and key distributions.
    var prng = std.Random.DefaultPrng.init(0xBA7C_4E6A);
    const rnd = prng.random();
    for ([_]usize{ 0, 1, 2, BatchPool.RADIX_SORT_MIN - 1, BatchPool.RADIX_SORT_MIN, BatchPool.RADIX_SORT_MIN + 1, 1024 }) |n| {
        const want = try a.alloc(BatchPool.RowRead, n);
        defer a.free(want);
        const buf = try a.alloc(BatchPool.RowRead, n);
        defer a.free(buf);
        const scratch = try a.alloc(BatchPool.RowRead, n);
        defer a.free(scratch);

        for ([_]u8{ 0, 1, 2, 3, 4 }) |mode| {
            for (0..n) |i| {
                const row: i64 = switch (mode) {
                    0 => @intCast(rnd.uintLessThan(u32, 384_006_168)), // realistic Engram u32 range (3 passes)
                    1 => 42, // all equal (0 passes)
                    2 => @as(i64, @intCast(rnd.uintLessThan(u32, 64))) << 22, // constant low bits (skip passes 0,1)
                    3 => if (i == 0) std.math.maxInt(i64) else if (i == 1) 0 else @as(i64, @intCast(rnd.int(u64) >> 1)), // full positive i64 (6 passes)
                    else => if (i == n / 2) std.math.minInt(i64) else if (i == 0) -1 else @intCast(rnd.uintLessThan(u32, 1000)), // negative fallback
                };
                want[i] = .{ .row = row, .dst = i };
                buf[i] = .{ .row = row, .dst = i };
            }
            std.mem.sort(BatchPool.RowRead, want, {}, BatchPool.RowRead.less);
            const got = BatchPool.sortRowReads(buf, scratch);
            try testing.expectEqualSlices(BatchPool.RowRead, want, got);
            if (mode == 0 and n >= BatchPool.RADIX_SORT_MIN) {
                for (want, 0..) |_, i| buf[i] = .{ .row = want[n - 1 - i].row, .dst = i };
                @memcpy(want, buf);
                std.mem.sort(BatchPool.RowRead, want, {}, BatchPool.RowRead.less);
                const got_oom = BatchPool.sortRowReads(buf, null);
                try testing.expectEqualSlices(BatchPool.RowRead, want, got_oom);
            }
        }
    }

    // 2. End-to-end BatchPool.runWide at N = 1024 (>= RADIX_SORT_MIN) with duplicates, cache hit, and negative rejection.
    const WideHarness = struct {
        const N_ROWS = 256;
        const ROW_LEN = 8;
        fn readSingle(_: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
            if (row_id < 0 or row_id >= N_ROWS or region != 0 or buf.len < ROW_LEN) return false;
            const r: u32 = @intCast(row_id);
            std.mem.writeInt(u32, buf[0..4], r ^ 0xDEAD_BEEF, .little);
            std.mem.writeInt(u32, buf[4..8], r *% 19 +% 3, .little);
            return true;
        }
        const EmitCtx = struct {
            out: []u8,
            fn emit(raw_ctx: *anyopaque, raw: []const u8, refs: []const BatchPool.RowRead) void {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                for (refs) |ref| @memcpy(self.out[ref.dst * ROW_LEN ..][0..ROW_LEN], raw[0..ROW_LEN]);
            }
        };
    };
    const pool = try BatchPool.create(a);
    defer pool.destroy();
    var cache = try RowCache.init(a, 512, WideHarness.ROW_LEN, 0);
    defer cache.deinit();
    var dummy: u8 = 0;

    var wide_rows: [1024]i64 = undefined;
    var present: [WideHarness.N_ROWS]bool = @splat(false);
    var distinct: u64 = 0;
    for (&wide_rows) |*r| {
        const id = rnd.uintLessThan(usize, WideHarness.N_ROWS);
        r.* = @intCast(id);
        if (!present[id]) {
            present[id] = true;
            distinct += 1;
        }
    }
    const out_cold = try a.alloc(u8, wide_rows.len * WideHarness.ROW_LEN);
    defer a.free(out_cold);
    const out_warm = try a.alloc(u8, wide_rows.len * WideHarness.ROW_LEN);
    defer a.free(out_warm);
    var emit_cold: WideHarness.EmitCtx = .{ .out = out_cold };
    var emit_warm: WideHarness.EmitCtx = .{ .out = out_warm };

    try testing.expect(try pool.runWide(a, &dummy, WideHarness.readSingle, &cache, WideHarness.ROW_LEN, &wide_rows, &emit_cold, WideHarness.EmitCtx.emit));
    try testing.expectEqual(distinct, pool.wide_preads.load(.monotonic));
    for (wide_rows, 0..) |rid, idx| {
        const r: u32 = @intCast(rid);
        const slice = out_cold[idx * WideHarness.ROW_LEN ..][0..WideHarness.ROW_LEN];
        try testing.expectEqual(r ^ 0xDEAD_BEEF, std.mem.readInt(u32, slice[0..4], .little));
        try testing.expectEqual(r *% 19 +% 3, std.mem.readInt(u32, slice[4..8], .little));
    }
    // Second call hits RowCache completely (0 additional preads) and matches cold output bit-for-bit.
    try testing.expect(try pool.runWide(a, &dummy, WideHarness.readSingle, &cache, WideHarness.ROW_LEN, &wide_rows, &emit_warm, WideHarness.EmitCtx.emit));
    try testing.expectEqual(distinct, pool.wide_preads.load(.monotonic));
    try testing.expectEqualSlices(u8, out_cold, out_warm);
}

test "C6: RowCache Fibonacci hash-mix eliminates strided set collapse (+91.7pp), dual-gen doorkeeper has zero amnesia cliff, and 24b/8b LFU protects hot rows" {
    const testing = std.testing;

    // 1. Strided IDs (`stride = 64`): 1,024 hot rows inside a 16,384-row power-of-2 cache (2,048 sets).
    //    Unmixed `id % 2048` collapses all 1,024 IDs into 32 sets (256 slots -> 25% hit rate max);
    //    Fibonacci hash-mix distributes uniformly across all 2,048 sets -> ~100% hit rate!
    {
        var cache = try RowCache.init(testing.allocator, 16384, 4, 0);
        defer cache.deinit();
        const hot_n: usize = 1024;
        var payload: [4]u8 = undefined;
        for (0..hot_n) |k| {
            const id: u32 = @intCast(k * 64);
            std.mem.writeInt(u32, &payload, id, .little);
            cache.insertRawLocked(id, &payload);
        }
        var hits: usize = 0;
        for (0..hot_n) |k| {
            const id: u32 = @intCast(k * 64);
            if (cache.lookupRawLocked(id)) |got| {
                try testing.expectEqual(id, std.mem.readInt(u32, got[0..4], .little));
                hits += 1;
            }
        }
        // Unmixed id%nsets hits <= 256/1024 (25%); Fibonacci mix must hit >= 99% (1014+/1024).
        try testing.expect(hits >= 1014);
    }

    // 2. Dual-generation doorkeeper: after rotation (`filter_resets >= 1`), a warm candidate sighted
    //    just before the rotation is STILL remembered in `prev` (zero amnesia cliff!).
    {
        var cache = try RowCache.init(testing.allocator, RowCache.WAYS, 4, 0);
        defer cache.deinit();
        const before_bytes = RowCache.doorkeeperBytesFor(RowCache.WAYS);
        try testing.expectEqual(before_bytes, cache.filter.len * @sizeOf(u64));

        // Fill active generation until right before rotation, then sight `probe_id`, then trigger rotation.
        var probe_id: u32 = 50_000;
        var next_id: u32 = 100;
        const resets_before = cache.filter_resets;
        const gen_bits: u64 = @as(u64, cache.filter.len / 2) * 64;
        while (cache.filter_bits_set * 3 + 12 < gen_bits) : (next_id += 1) {
            _ = cache.doorkeeperTestAndSet(next_id);
        }
        // First sighting of `probe_id` lands in current generation right before rotation.
        try testing.expect(!cache.doorkeeperTestAndSet(probe_id));
        // Push until rotation occurs.
        while (cache.filter_resets == resets_before) : (next_id += 1) {
            _ = cache.doorkeeperTestAndSet(next_id);
        }
        // Immediately after rotation, `probe_id` is STILL recognized via `prev` generation!
        try testing.expect(cache.doorkeeperTestAndSet(probe_id));
        probe_id += 1;
    }

    // 3. Packed 24-bit recency | 8-bit saturating LFU protects a hot n-gram from 1-hit eviction.
    {
        var cache = try RowCache.init(testing.allocator, RowCache.WAYS, 4, 0);
        defer cache.deinit();
        var payload: [4]u8 = .{ 1, 2, 3, 4 };
        // Populate 8 ways.
        for (0..RowCache.WAYS) |w| cache.insertRawLocked(@intCast(100 + w), &payload);
        // Hit row 100 twenty times (hot n-gram), then touch rows 101..107 once so row 100 is oldest by recency!
        for (0..20) |_| _ = cache.lookupRawLocked(100);
        for (1..RowCache.WAYS) |w| _ = cache.lookupRawLocked(@intCast(100 + w));
        // Even though row 100 has older recency than 101..107, its high LFU count protects it from eviction.
        const victim = cache.oldestVictim(0);
        try testing.expect(cache.keys[victim] != 100);
    }
}

test "engram_store RowCache division-free invariants: victimScore exactness, Lemire setIndex bounds, power-of-2 hostParts, and ScaleMode lookup parity" {
    const testing = std.testing;
    // 1. Exhaustive edge + random parity of victimScore vs `(dist << 8) / (freq + 1)`.
    for ([_]u32{ 0, 1, 2, 255, 256, 65535, RowCache.AGE_TICK_MASK - 1, RowCache.AGE_TICK_MASK }) |dist| {
        for (0..256) |freq| {
            const packed_age: u32 = (@as(u32, @intCast(freq)) << RowCache.AGE_FREQ_SHIFT);
            const want: u64 = (@as(u64, dist) << 8) / (@as(u64, freq) + 1);
            try testing.expectEqual(want, RowCache.victimScore(dist, packed_age));
        }
    }

    // 2. hostParts always returns a power of 2 in 1..HOST_PARTS_MAX.
    for ([_]usize{ 0, 1, HOST_PART_ROWS - 1, HOST_PART_ROWS, HOST_PART_ROWS * 2, HOST_PART_ROWS * 3, HOST_PART_ROWS * 5, HOST_PART_ROWS * 7, HOST_PART_ROWS * 8, HOST_PART_ROWS * 20 }) |rows| {
        const p = hostParts(rows);
        try testing.expect(p >= 1 and p <= HOST_PARTS_MAX);
        try testing.expect(std.math.isPowerOfTwo(p));
    }

    // 3. Division-free setIndex is bit-exact with `spread % nsets` for both power-of-2 and non-power-of-2 set counts.
    for ([_]usize{ 1, 3, 7, 16, 100, 5000 }) |nsets| {
        var cache = try RowCache.init(testing.allocator, nsets * RowCache.WAYS, 4, 0);
        defer cache.deinit();
        for (0..4096) |id_usize| {
            const id: u32 = @intCast(id_usize);
            const mixed: u32 = id *% 0x9E37_79B1;
            const spread: u32 = mixed ^ (mixed >> 16);
            try testing.expectEqual(@as(usize, spread) % nsets, cache.setIndex(id));
        }
    }

    // 4. ram_s ScaleMode with hoisted max_scale_id rejects out-of-range ids and copies in-range scales accurately.
    {
        const sdim: u32 = 2;
        var cache = try RowCache.init(testing.allocator, 64, 4, 0);
        defer cache.deinit();
        const ram = [_]u8{ 10, 11, 20, 21, 30, 31, 40, 41 }; // 4 rows of sdim=2 -> max_scale_id = 4
        const ins_ids = [_]u32{ 0, 2, 3, 5 };
        const ins_missed = [_]u32{ 0, 1, 2, 3 };
        const w_in = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        cache.insert(&ins_ids, &ins_missed, &w_in, &.{});

        var w_out: [16]u8 = @splat(0);
        var s_out: [8]u8 = @splat(0);
        var miss_out: [4]u32 = @splat(0);
        const query = [_]u32{ 0, 2, 5, 3 }; // id=5 exceeds ram.len/sdim=4 -> must miss
        const nm = cache.lookupWithScales(&query, &w_out, &s_out, &miss_out, &.{ .data = &ram, .rows = 4, .gpa = testing.allocator }, sdim);
        try testing.expectEqual(@as(usize, 1), nm);
        try testing.expectEqual(@as(u32, 2), miss_out[0]);
        try testing.expectEqualSlices(u8, &.{ 10, 11 }, s_out[0..2]);
        try testing.expectEqualSlices(u8, &.{ 30, 31 }, s_out[2..4]);
        try testing.expectEqualSlices(u8, &.{ 40, 41 }, s_out[6..8]);

        // tryLookupAllWithScales rejects when id=5 is present, succeeds for valid subset.
        try testing.expect(!cache.tryLookupAllWithScales(&query, &w_out, &s_out, &.{ .data = &ram, .rows = 4, .gpa = testing.allocator }, sdim));
        const valid_q = [_]u32{ 0, 2, 3 };
        try testing.expect(cache.tryLookupAllWithScales(&valid_q, w_out[0..12], s_out[0..6], &.{ .data = &ram, .rows = 4, .gpa = testing.allocator }, sdim));
        try testing.expectEqualSlices(u8, &.{ 10, 11, 30, 31, 40, 41 }, s_out[0..6]);
    }
}

test "RowCache setIndex worst-case u32 spread and exhaustive victimScore wrapping deltas" {
    const testing = std.testing;
    // 1. Test non-power-of-2 & power-of-2 nsets across edge & worst-case spreads.
    const test_nsets = [_]usize{ 1, 2, 3, 5, 6, 7, 9, 15, 16, 17, 31, 33, 63, 65, 127, 129, 255, 257, 1023, 1025, 4095, 4097, 65535, 65537 };
    for (test_nsets) |nsets| {
        var cache = try RowCache.init(testing.allocator, nsets * RowCache.WAYS, 4, 0);
        defer cache.deinit();
        const max32: u32 = std.math.maxInt(u32);
        const n32: u32 = @intCast(nsets);
        // Directly validate the exact reciprocal math for edge spreads including worst-case maxInt(u32) - (maxInt(u32) % nsets) - 1!
        const rem_max: u32 = max32 % n32;
        const edge_spreads = [_]u32{
            0,
            1,
            n32 -| 1,
            n32,
            n32 +% 1,
            (n32 *% 2) -% 1,
            n32 *% 2,
            (1 << 31) - 1,
            1 << 31,
            max32 - rem_max -| 1,
            max32 - rem_max,
            max32 - 1,
            max32,
        };
        for (edge_spreads) |sp| {
            const got: usize = if (cache.nsets_pow2)
                @as(usize, sp & cache.nsets_mask)
            else blk: {
                const q: u64 = ((@as(u64, sp) * cache.nsets_rcp) >> 32) >> cache.nsets_shift;
                const r: u64 = @as(u64, sp) - q * @as(u64, cache.nsets);
                break :blk @intCast(if (r >= cache.nsets) r - cache.nsets else r);
            };
            try testing.expectEqual(@as(usize, sp) % nsets, got);
        }
        // Also fuzz setIndex on random u32 ids.
        var rng: u32 = 0x1234_5678 ^ n32;
        for (0..1024) |_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            const mixed: u32 = rng *% 0x9E37_79B1;
            const spread: u32 = mixed ^ (mixed >> 16);
            try testing.expectEqual(@as(usize, spread) % nsets, cache.setIndex(rng));
        }
    }

    // 2. Exhaustive victimScore check across all 256 freq values and wrapping 24-bit tick pairs.
    const edge_ticks = [_]u32{ 0, 1, 2, 255, 256, 0x7FFFFF, 0x800000, 0xFFFFFE, 0xFFFFFF };
    for (edge_ticks) |now| {
        for (edge_ticks) |age_tick| {
            const dist: u64 = (now -% age_tick) & RowCache.AGE_TICK_MASK;
            for (0..256) |freq| {
                const packed_age: u32 = (@as(u32, @intCast(freq)) << RowCache.AGE_FREQ_SHIFT) | age_tick;
                const want: u64 = (dist << 8) / (@as(u64, freq) + 1);
                try testing.expectEqual(want, RowCache.victimScore(now, packed_age));
            }
        }
    }
    var rng64: u64 = 0xCAFE_BABE_DEAD_BEEF;
    for (0..10000) |_| {
        rng64 ^= rng64 << 13;
        rng64 ^= rng64 >> 7;
        rng64 ^= rng64 << 17;
        const now: u32 = @truncate(rng64 & RowCache.AGE_TICK_MASK);
        const packed_age: u32 = @truncate(rng64 >> 24);
        const dist: u64 = (now -% (packed_age & RowCache.AGE_TICK_MASK)) & RowCache.AGE_TICK_MASK;
        const freq: u64 = packed_age >> RowCache.AGE_FREQ_SHIFT;
        const want: u64 = (dist << 8) / (freq + 1);
        try testing.expectEqual(want, RowCache.victimScore(now, packed_age));
    }
}

test "engram_store page-cache guard: only a host with table + 32 GiB free keeps the table resident" {
    const gib: u64 = 1 << 30;
    const table: u64 = 20 * gib;
    // Small-RAM Mac: never warm (zero swap/pressure).
    try std.testing.expect(!pageCacheEligibleWithEnv(16 * gib, table, null));
    try std.testing.expect(!pageCacheEligibleWithEnv(32 * gib, table, null));
    // Exactly table + headroom is not enough: the guard wants room to spare.
    try std.testing.expect(!pageCacheEligibleWithEnv(table + WARM_HEADROOM_BYTES, table, null));
    try std.testing.expect(pageCacheEligibleWithEnv(table + WARM_HEADROOM_BYTES + 1, table, null));
    try std.testing.expect(pageCacheEligibleWithEnv(128 * gib, table, null));
    // An empty table never warms, whatever the host has free or whatever override asks.
    try std.testing.expect(!pageCacheEligibleWithEnv(128 * gib, 0, null));
    try std.testing.expect(!pageCacheEligibleWithEnv(128 * gib, 0, true));
    // The SUSHI_ENGRAM_WARM override wins in both directions for non-empty tables.
    try std.testing.expect(pageCacheEligibleWithEnv(0, table, true));
    try std.testing.expect(!pageCacheEligibleWithEnv(128 * gib, table, false));
    // Env parsing: 0/off disables, 1 forces, junk is not an override.
    try std.testing.expectEqual(@as(?bool, false), parseEnvBool("0"));
    try std.testing.expectEqual(@as(?bool, false), parseEnvBool("off"));
    try std.testing.expectEqual(@as(?bool, true), parseEnvBool("1"));
    try std.testing.expectEqual(@as(?bool, null), parseEnvBool("junk"));
}

test "engram_store page-cache guard: test seam override wins over the budget guard" {
    const gib: u64 = 1 << 30;
    const saved = engram_warm_override;
    defer engram_warm_override = saved;
    engram_warm_override = true;
    try std.testing.expect(pageCacheEligible(0, 20 * gib));
    engram_warm_override = false;
    try std.testing.expect(!pageCacheEligible(128 * gib, 20 * gib));
    engram_warm_override = null;
    try std.testing.expect(!pageCacheEligible(16 * gib, 20 * gib));
    try std.testing.expect(pageCacheEligible(128 * gib, 20 * gib));
}

test "engram_store mappedSlice: u128 overflow-safe bounds and OOB nulls" {
    const backing align(std.heap.page_size_min) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const map: MappedSlice = backing[0..];
    // In-bounds slice.
    try std.testing.expectEqualSlices(u8, &.{ 3, 4 }, mappedSlice(map, 2, 0, 2).?);
    try std.testing.expectEqualSlices(u8, &.{ 5, 6, 7, 8 }, mappedSlice(map, 0, 1, 4).?);
    // Exact-fit at the end is allowed; one past is not.
    try std.testing.expect(mappedSlice(map, 6, 0, 2) != null);
    try std.testing.expect(mappedSlice(map, 7, 0, 2) == null);
    // Stride larger than the whole map.
    try std.testing.expect(mappedSlice(map, 0, 0, 16) == null);
    // u128 overflow guard: huge row indices never wrap into a false in-bounds hit.
    try std.testing.expect(mappedSlice(map, 0, std.math.maxInt(u64), 512) == null);
    try std.testing.expect(mappedSlice(map, std.math.maxInt(u64), std.math.maxInt(u64), 512) == null);
    try std.testing.expect(mappedSlice(map, std.math.maxInt(u64), 1, 8) == null);
    // Unmapped never faults.
    try std.testing.expect(mappedSlice(null, 0, 0, 8) == null);
}

test "engram_store runMapGather: parallel mapped gather is bit-identical to serial pread" {
    if (!mmap_supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    // Tiny table: 128 rows of 8 weight bytes + 1 scale byte per row, one shard file.
    const rows: usize = 128;
    const wl: usize = 8;
    const sl: usize = 1;
    const file = try a.alloc(u8, rows * wl + rows * sl);
    defer a.free(file);
    for (file, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    try td.dir.writeFile(io, .{ .sub_path = "table.bin", .data = file });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var pbuf2: [std.fs.max_path_bytes + 1]u8 = undefined;
    const path = try std.fmt.bufPrint(&pbuf2, "{s}/table.bin", .{pbuf[0..root_len]});
    pbuf2[path.len] = 0;
    const fd = try openUncachedFd(pbuf2[0..path.len :0]);
    defer _ = std.c.close(fd);
    const map = tryMmap(fd, file.len) orelse return error.SkipZigTest;
    defer std.posix.munmap(map);

    const Ctx = struct {
        map: MappedSlice,
        rows: u64,
        w_off: u64,
        s_off: u64,
        const wl2: usize = 8;
        const sl2: usize = 1;
        fn copy(raw: *anyopaque, r: u64, dst: []u8) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (r >= self.rows) return false;
            const w = mappedSlice(self.map, self.w_off, r, wl2) orelse return false;
            const s = mappedSlice(self.map, self.s_off, r, sl2) orelse return false;
            @memcpy(dst[0..wl2], w);
            @memcpy(dst[wl2..][0..sl2], s);
            return true;
        }
    };
    var ctx: Ctx = .{ .map = map, .rows = rows, .w_off = 0, .s_off = rows * wl };

    const n = MAP_PAR_THREADS * WIDE_READ_ROWS + 3;
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i *% 1237) % rows);
    const got = try a.alloc(u8, n * (wl + sl));
    defer a.free(got);
    const want = try a.alloc(u8, n * (wl + sl));
    defer a.free(want);

    // Serial reference straight off the map (also the definition of correctness).
    for (ids, 0..) |id, i| {
        try std.testing.expect(Ctx.copy(&ctx, id, want[i * (wl + sl) ..][0 .. wl + sl]));
    }

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    var gather: MapGather = .{
        .ids = ids,
        .out = got,
        .dst_stride = wl + sl,
        .copy_ctx = &ctx,
        .copy_row = Ctx.copy,
    };
    // Fail in the uneven tail, then reuse the same pool and output immediately.
    const last = ids[n - 1];
    ids[n - 1] = rows;
    try std.testing.expect(!runMapGather(pool, &gather));
    ids[n - 1] = last;
    @memset(got, 0xaa);
    try std.testing.expect(runMapGather(pool, &gather));
    try std.testing.expectEqualSlices(u8, want, got);

    // Bad row id fails cleanly (never a fault on the mapping).
    var bad_ids = [_]u32{ 3, @intCast(rows) };
    var bad_gather: MapGather = .{
        .ids = &bad_ids,
        .out = got,
        .dst_stride = wl + sl,
        .copy_ctx = &ctx,
        .copy_row = Ctx.copy,
    };
    try std.testing.expect(!runMapGather(pool, &bad_gather));
    try std.testing.expect(!Ctx.copy(&ctx, std.math.maxInt(u64), got[0 .. wl + sl]));
}

test "PoolCore priority prefetch: priority jobs and multiple runners overlap (c=4 L1 head-of-line)" {
    const testing = std.testing;
    const a = testing.allocator;
    const GateJob = struct {
        node: PrefetchNode,
        gate: *std.atomic.Value(bool),
        ran: std.atomic.Value(u32) = .init(0),
        released: *std.atomic.Value(usize),
        ended: std.atomic.Value(bool) = .init(false),
        refs: std.atomic.Value(u32) = .init(1),

        const vtable: PrefetchVTable = .{
            .run_body = runBody,
            .retain = retain,
            .release = release,
            .mark_ended = markEnded,
            .request_stop = requestStop,
            .is_ended = isEnded,
        };

        fn fromNode(n: *PrefetchNode) *@This() {
            return @fieldParentPtr("node", n);
        }
        fn runBody(n: *PrefetchNode, _: *PoolCore) void {
            const self = fromNode(n);
            _ = self.ran.fetchAdd(1, .acq_rel);
            while (!self.gate.load(.acquire)) _ = std.c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
            _ = self.released.fetchAdd(1, .acq_rel);
        }
        fn retain(n: *PrefetchNode) void {
            _ = fromNode(n).refs.fetchAdd(1, .monotonic);
        }
        fn release(n: *PrefetchNode) void {
            const self = fromNode(n);
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                if (self.node.core) |c| {
                    self.node.core = null;
                    c.release();
                }
            }
        }
        fn markEnded(n: *PrefetchNode) void {
            fromNode(n).ended.store(true, .release);
        }
        fn requestStop(n: *PrefetchNode) void {
            _ = n;
        }
        fn isEnded(n: *const PrefetchNode) bool {
            const self: *const @This() = @fieldParentPtr("node", n);
            return self.ended.load(.acquire);
        }
        fn waitRan(self: *@This()) !void {
            var wait: @import("test_wait.zig").Bounded = .{ .what = "a gated prefetch job to start" };
            while (self.ran.load(.acquire) == 0) try wait.tick();
        }
        fn waitEnded(self: *@This()) !void {
            var wait: @import("test_wait.zig").Bounded = .{ .what = "a gated prefetch job to end", .limit_ms = 5000 };
            while (!self.ended.load(.acquire)) try wait.tick();
        }
    };

    const pool = try ReadPool.create(a);
    const core = pool.core.?;

    var gate = std.atomic.Value(bool).init(false);
    var released = std.atomic.Value(usize).init(0);

    var blocker: GateJob = .{ .node = .{ .vtable = &GateJob.vtable }, .gate = &gate, .released = &released };
    var normal: GateJob = .{ .node = .{ .vtable = &GateJob.vtable }, .gate = &gate, .released = &released };
    var prio: GateJob = .{ .node = .{ .vtable = &GateJob.vtable }, .gate = &gate, .released = &released };

    // Any failure below must open the gate before `pool.destroy()` joins the runners: a gated
    // runner still inside `runBody` would otherwise deadlock the join (its `pf_stop` broadcast
    // cannot wake a body that only polls `gate`). The bounded waits turn a real stall into a
    // named failure instead of a hung runner, and this cleanup lets that failure actually exit.
    defer {
        gate.store(true, .release);
        GateJob.release(&blocker.node);
        GateJob.release(&normal.node);
        GateJob.release(&prio.node);
        pool.destroy();
    }

    // Runner 1 blocks inside a normal job; a second submit (every runner busy) spawns runner 2.
    try testing.expect(pool.submitPrefetch(&blocker.node));
    try blocker.waitRan();

    try testing.expect(pool.submitPrefetch(&normal.node));
    // The queued normal job starts on the second runner despite the gate: no FIFO serialization.
    try normal.waitRan();
    try testing.expect(core.n_pf_workers >= 2);

    // Priority job queued while both runners are blocked starts on a third runner.
    ReadPool.markPriority(&prio.node);
    try testing.expect(pool.submitPrefetch(&prio.node));
    try prio.waitRan();

    gate.store(true, .release);
    try blocker.waitEnded();
    try normal.waitEnded();
    try prio.waitEnded();
    try testing.expectEqual(@as(u32, 1), blocker.ran.load(.acquire));
    try testing.expectEqual(@as(u32, 1), normal.ran.load(.acquire));
    try testing.expectEqual(@as(u32, 1), prio.ran.load(.acquire));
    try testing.expectEqual(@as(usize, 3), released.load(.acquire));
    try testing.expect(core.pf_started_for_test.load(.monotonic) >= 2);
}

test "engram_store wide mapped prefill scales beyond four readers within CPU and pool limits" {
    const old = par_threads_override;
    defer par_threads_override = old;
    par_threads_override = 16;
    const cpu = std.Thread.getCpuCount() catch 1;
    try std.testing.expectEqual(@as(usize, 1), mapChunkCount(MAP_PAR_MIN - 1));
    try std.testing.expectEqual(@min(cpu, 4), mapChunkCount(MAP_PAR_MIN));
    try std.testing.expectEqual(@min(cpu, 16), mapChunkCount(65536));
    par_threads_override = 3;
    try std.testing.expectEqual(@min(cpu, 3), mapChunkCount(65536));
}

test "engram_store wide mixed lookup preserves serial ages, repeated hits and ordered misses" {
    const n = 2 * HOST_PART_ROWS + 3;
    const a = std.testing.allocator;
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = ([_]u32{ 0, 1, 2, 0, RowCache.EMPTY, 3, 1 })[i % 7];
    const scratch = try a.alloc(u32, 2 * n);
    defer a.free(scratch);
    const bytes = try a.alloc(u8, 4 * n);
    defer a.free(bytes);
    for (0..3) |mode| {
        const sl: u32 = @intFromBool(mode == 1);
        const dim: u32 = @intFromBool(mode != 0);
        const ram: ?*const ScaleBuf = if (mode == 2) &.{ .data = &.{ 9, 8 }, .rows = 2, .gpa = a } else null;
        var cache = try RowCache.init(a, 8, 1, sl);
        defer cache.deinit();
        for (0..3) |i| cache.insertPairLocked(@intCast(i), &.{@intCast(i + 1)}, &.{@intCast(i + 4)});
        cache.tick = RowCache.AGE_TICK_MASK - 5;
        const initial = cache.ages[0..8].*;
        @memset(bytes, 0xaa);
        const k = cache.lookupWithScalesLocked(false, ids, bytes[0..n], bytes[n .. 2 * n], scratch[0..n], ram, dim);
        const ages = cache.ages[0..8].*;
        const tick = cache.tick;
        cache.ages[0..8].* = initial;
        cache.tick = RowCache.AGE_TICK_MASK - 5;
        cache.hits = 0;
        cache.misses = 0;
        try std.testing.expectEqual(k, cache.lookupWithScales(ids, bytes[2 * n .. 3 * n], bytes[3 * n ..], scratch[n..], ram, dim));
        try std.testing.expectEqualSlices(u32, scratch[0..k], scratch[n..][0..k]);
        try std.testing.expectEqualSlices(u8, bytes[0 .. 2 * n], bytes[2 * n ..]);
        try std.testing.expectEqualSlices(u32, &ages, cache.ages);
        try std.testing.expectEqual(tick, cache.tick);
        try std.testing.expectEqual(n - k, cache.hits);
        try std.testing.expectEqual(k, cache.misses);
    }
}

test "engram_store Auto uses 1M rows and disk scales at any headroom" {
    const t = std.testing;
    var label: [96]u8 = undefined;
    try t.expectEqualStrings("off (0 MB)", cacheLabel(&label, 0, 0));
    const e = Geometry{ .n = 2, .rows = .{ 384_006_168, 384_016_682, 0, 0 }, .head_dim = 256 };
    const gib: u64 = 1 << 30;
    const headroom = headroomBytesForBudget(256 * gib, 0);
    const billed = hostPlanWith(e, headroom, .{});
    try t.expectEqual(@as(u64, 1 << 20), billed.cache_rows_per_table);
    try t.expect(!billed.resident_scales);
    try t.expectEqual(@as(u64, 0), billed.scale_bytes);
    try t.expectEqual(2 * RowCache.bytesFor(1 << 20, 256, 8), billed.totalBytes());
    const only_scales = hostPlanWith(e, headroom, .{ .cache_rows = 0, .resident_scales = true });
    try t.expectEqual(@as(u64, 1_539_795_806 + 2 * @sizeOf(ScaleBuf)), only_scales.totalBytes());
    try t.expectEqual(@as(u64, 0), only_scales.row_cache_bytes);
    for ([_]u64{ 0, 11, 12, 23, 24, 40, 312 }) |free| {
        try t.expectEqualDeep(billed, hostPlanWith(e, free * gib, .{}));
        try t.expectEqualDeep(billed, hostPlanForLoadWith(e, headroom, free * gib, .{}));
    }
}

test "engram_store packed scales are lossless across byte codes, rare rows and budget fallback" {
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();
    const rows = 16384;
    const raw = try t.allocator.alloc(u8, rows * 64);
    defer t.allocator.free(raw);
    try t.expect((try ScaleBuf.load(t.allocator, -1, 0, 0, 8)) == null);
    const Case = struct { values: usize, dim: usize = 9, count: usize = rows, rare: bool = false };
    for ([_]Case{
        .{ .values = 1 },            .{ .values = 2 },                          .{ .values = 3 },                            .{ .values = 4 },
        .{ .values = 5 },            .{ .values = 6 },                          .{ .values = 7 },                            .{ .values = 8, .dim = 8 },
        .{ .values = 16, .dim = 2 }, .{ .values = 256, .dim = 64, .count = 4 }, .{ .values = 256, .dim = 64, .rare = true }, .{ .values = 256, .dim = 8 },
    }) |case| {
        const n = case.values;
        const dim = case.dim;
        const count = case.count;
        const bytes = raw[0 .. count * dim];
        const hot = if (n <= 8) @min(n, 4) else n;
        for (bytes, 0..) |*v, i| v.* = @intCast(i % hot);
        if (case.rare) @memset(bytes[256..], 118);
        if (n > 4 and n <= 8) {
            for (4..n) |k| bytes[k - 4] = @intCast(k);
            bytes[bytes.len - 1] = 4;
            if (n == 8) @memset(bytes[dim..][0..dim], 3);
        }
        try td.dir.writeFile(io, .{ .sub_path = "scales", .data = bytes });
        const file = try td.dir.openFile(io, "scales", .{});
        defer file.close(io);
        const opt = try ScaleBuf.load(t.allocator, file.handle, 0, count, @intCast(dim));
        if (n == 256 and dim == 8) {
            try t.expect(opt == null);
            continue;
        }
        const sb = opt orelse return error.MissingScales;
        defer sb.release();
        try t.expect(@sizeOf(ScaleBuf) + sb.data.len <= ScaleBuf.maxBilledBytes(count, dim));
        if (count == 4) try t.expect(sb.bits == .raw) else if (n == 16) try t.expect(sb.bits == .four) else try t.expect(sb.bits == .two);
        if (case.rare) try t.expectEqual(4 * (4 + dim), sb.exceptions.len);
        var dst: [64]u8 = undefined;
        for (0..count) |i| {
            sb.readRow(i, dst[0..dim]);
            try t.expectEqualSlices(u8, bytes[i * dim ..][0..dim], dst[0..dim]);
        }
    }
}

test "engram_store cache bills cover heap owners as well as their slices" {
    const t = std.testing;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "s", .data = &@as([8192]u8, @splat(123)) });
    const file = try dir.dir.openFile(t.io, "s", .{});
    defer file.close(t.io);
    try t.expect(try ScaleBuf.load(t.allocator, file.handle, 0, 1024, 0) == null);
    const sb = (try ScaleBuf.load(t.allocator, file.handle, 0, 1024, 8)).?;
    defer sb.release();
    try t.expectEqual(@sizeOf(ScaleBuf) + sb.data.len, ScaleBuf.maxBilledBytes(1024, 8));
    const rc = try RowCache.create(t.allocator, 8, 256, 0);
    defer rc.destroy();
    try t.expectEqual(@sizeOf(RowCache) + rc.keys.len * 8 + rc.w.len + rc.filter.len * 8, RowCache.bytesFor(8, 256, 0));
}
