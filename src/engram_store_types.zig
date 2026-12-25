//! Lightweight MLX-free types, layouts, and cross-unit dispatch facade for `engram_store.zig`.
//!
//! Kept strictly free of `@import("engram_store.zig")`, `@import("engram.zig")`, `mlx.zig`, and
//! heavy I/O / worker-pool / RowCache implementations so every caller unit (`host.o`, `engine.o`,
//! `qwen4.o`, `dsv41.o`, `mistral5.o`, `bento*`) compiles without cache-watching or
//! codegenning `src/engram_store.zig`.
//!
//! Under `-Dunits=true` (`unit_split.call_engram_extern`), runtime methods route via C-ABI
//! `sushi_engram_store_*` symbols into `engram.o`. Under `-Dunits=false`, tests, and inside
//! `engram.o`, they call `@import("module_root").engram_backend.store` directly with zero overhead.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const flag_value = @import("flag_value.zig");
const status = @import("status.zig");
const split = @import("unit_split.zig");
const shared_cell = @import("shared_cell.zig");
const store_call = @import("engram_store_call.zig");

pub const EngramStore = @This();

/// The most Engram modules a model carries, the longest n-gram and the most hash heads an n-gram size takes.
pub const max_modules = 4;
pub const max_ngram = 8;
pub const max_heads = 16;
pub const MAX_COLS = (max_ngram - 1) * max_heads;

/// Auto keeps 1M rows per table with inline scales below `expanded_min_mem_bytes` (256 GiB),
/// and 4M rows per table with RAM-resident packed e8m0 scales on >= 256 GiB hosts.
pub const cache_rows: u64 = 1 << 20;
pub const expanded_cache_rows: u64 = 4 << 20;
pub const large_cache_rows: u64 = 8 << 20;
pub const max_cache_rows: u64 = 16 << 20;
/// Minimum host RAM (`hw.memsize`) for Auto to default to `expanded_cache_rows` (4M) and resident e8m0 scales.
pub const expanded_min_mem_bytes: u64 = 256 * (@as(u64, 1) << 30);
/// Reserve the model footprint when checking headroom for whole-table mapping.
pub const assumed_model_bill_bytes: u64 = 200 << 30;
/// Minimum headroom above the table itself before leaving the OS page cache enabled.
pub const WARM_HEADROOM_BYTES: u64 = 32 << 30;

pub const WIDE_READ_ROWS = 4096;
pub const PAR_OPS_PER_THREAD = 6;
pub const PAR_THREADS_MAX = 64;
pub const DEFAULT_PAR_THREADS = 64;
pub const HOST_PARTS_MAX = 8;
pub const HOST_PART_ROWS = 16384;
pub const MAP_PAR_MIN: usize = 512;
pub const MAP_PAR_THREADS: usize = 16;
pub const PF_WORKERS_MAX: usize = 4;
pub const default_heartbeat_ns: u64 = 5 * std.time.ns_per_s;
pub const default_timeout_ns: u64 = 30 * std.time.ns_per_s;

pub const MappedSlice = []align(std.heap.page_size_min) const u8;
pub const mmap_supported = builtin.os.tag == .macos or builtin.os.tag == .linux;

inline fn localStore() type {
    return @import("module_root").engram_backend.store;
}

/// Comptime-verified value reinterpretation between layout-identical facade and impl structs.
pub inline fn bitReinterpret(comptime Dst: type, src: anytype) Dst {
    comptime assertIdenticalLayout(@TypeOf(src), Dst);
    var out: Dst = undefined;
    @memcpy(std.mem.asBytes(&out), std.mem.asBytes(&src));
    return out;
}

fn sentinelsMatch(comptime Child: type, comptime a_ptr: ?*const anyopaque, comptime b_ptr: ?*const anyopaque) bool {
    if (a_ptr == null and b_ptr == null) return true;
    if (a_ptr == null or b_ptr == null) return false;
    const a_val: Child = @as(*const Child, @ptrCast(@alignCast(a_ptr.?))).*;
    const b_val: Child = @as(*const Child, @ptrCast(@alignCast(b_ptr.?))).*;
    return std.meta.eql(a_val, b_val);
}

/// Comptime structural ABI compatibility predicate for mirrored Engram cross-unit types.
/// Enforces identical type kind, size, alignment, pointer attributes/sentinels (allowing `.one`
/// opaque handle mirrors of concrete structs), array lengths/sentinels, struct layout/tuple flags,
/// field names/offsets/alignments/comptime flags, packed bit offsets & backing integers, and fn sigs.
pub fn isCompatibleType(comptime A: type, comptime B: type) bool {
    if (A == B) return true;
    const ta = @typeInfo(A);
    const tb = @typeInfo(B);
    if (@intFromEnum(ta) != @intFromEnum(tb)) return false;
    if (ta == .@"fn") {
        const af = ta.@"fn";
        const bf = tb.@"fn";
        if (!std.meta.eql(af.attrs, bf.attrs) or af.param_types.len != bf.param_types.len) return false;
        inline for (af.param_types, bf.param_types) |pa, pb| {
            if ((pa == null) != (pb == null)) return false;
            if (pa != null and !isCompatibleType(pa.?, pb.?)) return false;
        }
        if ((af.return_type == null) != (bf.return_type == null)) return false;
        return af.return_type == null or isCompatibleType(af.return_type.?, bf.return_type.?);
    }
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    return switch (ta) {
        .@"struct" => hasIdenticalLayout(A, B),
        .array => |aa| blk: {
            const ba = tb.array;
            if (aa.len != ba.len) break :blk false;
            if (!isCompatibleType(aa.child, ba.child)) break :blk false;
            if ((aa.sentinel_ptr == null) != (ba.sentinel_ptr == null)) break :blk false;
            if (aa.sentinel_ptr != null and aa.child != ba.child) break :blk false;
            break :blk sentinelsMatch(aa.child, aa.sentinel_ptr, ba.sentinel_ptr);
        },
        .optional => |ao| isCompatibleType(ao.child, tb.optional.child),
        .pointer => |ap| blk: {
            const bp = tb.pointer;
            if (ap.size != bp.size or !std.meta.eql(ap.attrs, bp.attrs)) break :blk false;
            if ((ap.sentinel_ptr == null) != (bp.sentinel_ptr == null)) break :blk false;
            if (ap.sentinel_ptr != null) {
                if (ap.child != bp.child) break :blk false;
                break :blk sentinelsMatch(ap.child, ap.sentinel_ptr, bp.sentinel_ptr);
            }
            if (isCompatibleType(ap.child, bp.child)) break :blk true;
            // Allow single-item opaque handle mirrors (`*ReadPool` / `*MappedBuf`) paired with concrete structs.
            if (ap.size == .one) {
                const ca = @typeInfo(ap.child);
                const cb = @typeInfo(bp.child);
                const opaque_struct_pair = (ca == .@"opaque" and (cb == .@"struct" or cb == .@"opaque")) or
                    (cb == .@"opaque" and ca == .@"struct");
                if (opaque_struct_pair) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

pub fn hasIdenticalLayout(comptime A: type, comptime B: type) bool {
    if (@typeInfo(A) != .@"struct" or @typeInfo(B) != .@"struct") return false;
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.layout != bi.layout or ai.is_tuple != bi.is_tuple) return false;
    if (ai.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or ai.backing_integer != bi.backing_integer)) return false;
    if (ai.field_names.len != bi.field_names.len) return false;
    inline for (ai.field_names, ai.field_types, ai.field_attrs, bi.field_names, bi.field_types, bi.field_attrs) |a_name, a_type, a_attr, b_name, b_type, b_attr| {
        if (!std.mem.eql(u8, a_name, b_name)) return false;
        if (a_attr.@"comptime" != b_attr.@"comptime") return false;
        if (!a_attr.@"comptime") {
            const a_align = a_attr.@"align" orelse @alignOf(a_type);
            const b_align = b_attr.@"align" orelse @alignOf(b_type);
            if (a_align != b_align) return false;
            if (ai.layout == .@"packed") {
                if (@bitSizeOf(a_type) != @bitSizeOf(b_type)) return false;
                if (@bitOffsetOf(A, a_name) != @bitOffsetOf(B, b_name)) return false;
            } else {
                if (@sizeOf(a_type) != @sizeOf(b_type) or @alignOf(a_type) != @alignOf(b_type)) return false;
                if (@offsetOf(A, a_name) != @offsetOf(B, b_name)) return false;
            }
        }
        if (!isCompatibleType(a_type, b_type)) return false;
    }
    return true;
}

/// Verifies at comptime that two struct types have identical ABI layout.
pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (!hasIdenticalLayout(A, B)) {
        @compileError("engram ABI layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
}

/// Comptime self-check verifying `isCompatibleType` and `hasIdenticalLayout` catch pointer
/// constness/alignment/sentinel skew, struct layout, tuple, packed backing integer, and field align mismatches.
pub fn verifyCompatibilityPredicates() void {
    const AutoA = struct { a: u32, b: u32 };
    const AutoB = struct { a: u32, b: u32 };
    const ExternA = extern struct { a: u32, b: u32 };
    const TupleA = struct { u32, u32 };
    const NamedTuple = struct { @"0": u32, @"1": u32 };
    const PackedU16 = packed struct(u16) { a: u8, b: u8 };
    const PackedI16 = packed struct(i16) { a: u8, b: u8 };
    const Align4 = struct { a: u32 align(4), b: u32 };
    const Align8 = struct { a: u32 align(8), b: u32 };
    const OpaqueHandle = opaque {};

    std.debug.assert(isCompatibleType(AutoA, AutoB));
    std.debug.assert(hasIdenticalLayout(AutoA, AutoB));
    std.debug.assert(isCompatibleType(*OpaqueHandle, *AutoA));
    std.debug.assert(isCompatibleType(?*const OpaqueHandle, ?*const AutoA));

    std.debug.assert(!isCompatibleType(*u8, *const u8));
    std.debug.assert(!isCompatibleType(*OpaqueHandle, *const AutoA));
    std.debug.assert(!isCompatibleType(*u32, *f32));
    std.debug.assert(!isCompatibleType([*:0]const u8, [*]const u8));
    std.debug.assert(!isCompatibleType([4:0]u8, [4:1]u8));
    std.debug.assert(!isCompatibleType(AutoA, ExternA));
    std.debug.assert(!hasIdenticalLayout(AutoA, ExternA));
    std.debug.assert(!isCompatibleType(TupleA, NamedTuple));
    std.debug.assert(!isCompatibleType(PackedU16, PackedI16));
    std.debug.assert(!hasIdenticalLayout(PackedU16, PackedI16));
    std.debug.assert(!isCompatibleType(Align4, Align8));
}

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
    /// When true, `Hash.init` uses `primes[l][0..cols()]` verbatim instead of generating sequential primes from `vocab_size`.
    has_explicit_primes: bool = false,
    primes: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),

    pub fn cols(self: Geometry) u32 {
        return (self.max_ngram -| 1) * self.heads;
    }

    pub fn layerAt(self: Geometry, layer: usize) ?usize {
        for (self.layers[0..self.n], 0..) |l, i| if (l == layer) return i;
        return null;
    }
};

pub const ScaleBufBits = enum { raw, two, four };

/// Immutable after load. Detached prefetch workers retain the same packed sidecar.
pub const ScaleBuf = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    data: []const u8,
    rows: usize,
    stride: usize = 0,
    lut: [16]u8 = @splat(0),
    bits: ScaleBufBits = .raw,
    flags: []const u8 = &.{},
    exceptions: []const u8 = &.{},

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

    pub fn load(gpa: std.mem.Allocator, fd: std.c.fd_t, off: u64, rows: usize, dim: usize) anyerror!?*ScaleBuf {
        if (comptime split.call_engram_extern) return store_call.scaleBufLoad(gpa, fd, off, rows, dim);
        const res = try localStore().ScaleBuf.load(gpa, fd, off, rows, dim);
        return if (res) |p| @ptrCast(@alignCast(p)) else null;
    }

    pub fn readRow(self: *const ScaleBuf, row: usize, dst: []u8) void {
        if (comptime split.call_engram_extern) return store_call.scaleBufReadRow(self, row, dst);
        const impl: *const localStore().ScaleBuf = @ptrCast(@alignCast(self));
        impl.readRow(row, dst);
    }

    pub fn retain(self: *ScaleBuf) void {
        if (comptime split.call_engram_extern) return store_call.scaleBufRetain(self);
        const impl: *localStore().ScaleBuf = @ptrCast(@alignCast(self));
        impl.retain();
    }

    pub fn release(self: *ScaleBuf) void {
        if (comptime split.call_engram_extern) return store_call.scaleBufRelease(self);
        const impl: *localStore().ScaleBuf = @ptrCast(@alignCast(self));
        impl.release();
    }
};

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

/// Copyable sizing facts for a loaded model or a discovery stub.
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

    pub fn resolve(cli: flag_value.TableCacheFlags, saved: EnvOverrides, env: EnvOverrides) Options {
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
    if (comptime split.call_engram_extern) return store_call.envOverrides();
    return localStore().envOverrides();
}

pub fn defaultHeadroomBytes() u64 {
    if (comptime split.call_engram_extern) return store_call.defaultHeadroomBytes();
    return localStore().defaultHeadroomBytes();
}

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

fn maxTableRows(e: Geometry) u64 {
    var max_r: u64 = 0;
    for (e.rows[0..e.n]) |rows| max_r = @max(max_r, rows);
    return max_r;
}

pub const AutoDefaults = struct {
    cache_rows: u64,
    resident_scales: bool,
};

/// Default Engram row-cache cap and scale residency for a host with `total_mem` bytes of RAM.
pub fn autoDefaultsForMem(total_mem: u64) AutoDefaults {
    if (total_mem >= expanded_min_mem_bytes) {
        return .{ .cache_rows = expanded_cache_rows, .resident_scales = true };
    }
    return .{ .cache_rows = cache_rows, .resident_scales = false };
}

pub fn hostPlanForTotalMem(e: Geometry, total_mem: u64, env: EnvOverrides) HostPlan {
    if (e.n == 0) return .{};
    const auto = autoDefaultsForMem(total_mem);
    const chosen_cache_rows = env.cache_rows orelse auto.cache_rows;
    // Tiny tables whose rows all fit inside the cache skip automatic resident scales (still honoring explicit `on`).
    const auto_scales = auto.resident_scales and maxTableRows(e) > chosen_cache_rows;
    const s_bytes = if (env.resident_scales orelse auto_scales) scaleBytes(e) else 0;
    const resident_scales = s_bytes != 0;
    return .{
        .cache_rows_per_table = chosen_cache_rows,
        .resident_scales = resident_scales,
        .row_cache_bytes = computeRowCacheBytes(e, chosen_cache_rows, resident_scales),
        .scale_bytes = s_bytes,
    };
}

pub fn hostPlanWith(e: Geometry, _: u64, env: EnvOverrides) HostPlan {
    return hostPlanForTotalMem(e, status.getTotalMemBytes(), env);
}

pub fn hostPlanForHeadroom(e: Geometry, free_above_bill: u64) HostPlan {
    return hostPlanWith(e, free_above_bill, envOverrides());
}

pub fn hostPlan(e: Geometry) HostPlan {
    return hostPlanWith(e, defaultHeadroomBytes(), envOverrides());
}

pub fn hostPlanForLoadWith(e: Geometry, free_above_bill: u64, _: u64, env: EnvOverrides) HostPlan {
    return hostPlanWith(e, free_above_bill, env);
}

pub fn hostPlanForLoad(e: Geometry, live_avail: u64) HostPlan {
    return hostPlanForLoadWith(e, defaultHeadroomBytes(), live_avail, envOverrides());
}

pub fn cacheBytes(e: Geometry) u64 {
    return hostPlan(e).totalBytes();
}

pub const CacheTier = struct {
    min_ram_bytes: u64,
    cap_rows: u64,
};

pub const default_single_table_tiers = [_]CacheTier{
    .{ .min_ram_bytes = 32 << 30, .cap_rows = 256 << 10 },
    .{ .min_ram_bytes = 64 << 30, .cap_rows = 512 << 10 },
    .{ .min_ram_bytes = 128 << 30, .cap_rows = 1 << 20 },
};

pub fn effectiveRamBytes(total_mem: u64, budget_tenths_gib: u32) u64 {
    const budget: u64 = if (budget_tenths_gib > 0) (@as(u64, budget_tenths_gib) * (1 << 30)) / 10 else 0;
    if (budget == 0) return total_mem;
    return if (total_mem > 0) @min(total_mem, budget) else budget;
}

pub fn tieredCacheCapRows(ram_bytes: u64, tiers: []const CacheTier) u64 {
    var cap: u64 = 0;
    for (tiers) |tier| {
        if (ram_bytes >= tier.min_ram_bytes) cap = tier.cap_rows else break;
    }
    return cap;
}

pub fn tieredCacheCapRowsWithEnv(ram_bytes: u64, tiers: []const CacheTier, env: EnvOverrides) u64 {
    return env.cache_rows orelse tieredCacheCapRows(ram_bytes, tiers);
}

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

pub const RowCache = struct {
    pub const WAYS = 8;
    pub const EMPTY = std.math.maxInt(u32);
    pub const AGE_TICK_MASK: u32 = 0x00FF_FFFF;
    pub const AGE_FREQ_SHIFT: u5 = 24;
    pub const PREFETCH_MIN_KEYS: usize = 32768;
    pub const PREFETCH_DIST: usize = 8;
    pub const DOORKEEPER_MIN_BITS: u64 = 1024;
    pub const DOORKEEPER_MAX_BITS: u64 = 64 << 20;

    pub const CachedRaw = struct {
        w: []align(4) u8,
        s: []align(4) u8,
    };

    gpa: std.mem.Allocator,
    mu: std.Io.Mutex = .init,
    keys: []u32,
    ages: []u32,
    w: []u8,
    s: []u8,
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

    pub fn doorkeeperBitsFor(rows: u64) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        const clamped = std.math.clamp(n *| 4, DOORKEEPER_MIN_BITS, DOORKEEPER_MAX_BITS);
        return std.math.ceilPowerOfTwo(u64, clamped) catch DOORKEEPER_MAX_BITS;
    }

    pub fn doorkeeperBytesFor(rows: u64) u64 {
        return doorkeeperBitsFor(rows) / 8;
    }

    pub fn bytesFor(rows: u64, wl: u32, sl: u32) u64 {
        const n = rows / WAYS * WAYS;
        if (n == 0) return 0;
        return @sizeOf(RowCache) +| n *| (@as(u64, wl) + @as(u64, sl) + 8) +| doorkeeperBytesFor(n);
    }

    pub fn init(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!RowCache {
        if (comptime split.call_engram_extern) return store_call.rowCacheInit(gpa, rows, wl, sl);
        return bitReinterpret(RowCache, try localStore().RowCache.init(gpa, rows, wl, sl));
    }

    pub fn create(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!*RowCache {
        if (comptime split.call_engram_extern) return store_call.rowCacheCreate(gpa, rows, wl, sl);
        return @ptrCast(@alignCast(try localStore().RowCache.create(gpa, rows, wl, sl)));
    }

    pub fn destroy(self: *RowCache) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheDestroy(self);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.destroy();
    }

    pub fn deinit(self: *RowCache) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheDeinit(self);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.deinit();
    }

    pub fn lock(self: *RowCache) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheLock(self);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.lock();
    }

    pub fn unlock(self: *RowCache) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheUnlock(self);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.unlock();
    }

    pub fn hasAll(self: *RowCache, ids: []const u32) bool {
        if (comptime split.call_engram_extern) return store_call.rowCacheHasAll(self, ids);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        return impl.hasAll(ids);
    }

    pub fn tryLookupAll(self: *RowCache, ids: []const u32, w: []u8, s: []u8) bool {
        if (comptime split.call_engram_extern) return store_call.rowCacheTryLookupAll(self, ids, w, s);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        return impl.tryLookupAll(ids, w, s);
    }

    pub fn tryLookupAllWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?*const ScaleBuf, sdim: u32) bool {
        if (comptime split.call_engram_extern) return store_call.rowCacheTryLookupAllWithScales(self, ids, w, s, scales_ram, sdim);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const localStore().ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.tryLookupAllWithScales(ids, w, s, sc, sdim);
    }

    pub fn tryLookupAllAllocWithScales(self: *RowCache, gpa: std.mem.Allocator, ids: []const u32, w_row: u32, scales_ram: ?*const ScaleBuf, sdim: u32) anyerror!?CachedRaw {
        if (comptime split.call_engram_extern) return store_call.rowCacheTryLookupAllAllocWithScales(self, gpa, ids, w_row, scales_ram, sdim);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const localStore().ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.tryLookupAllAllocWithScales(gpa, ids, w_row, sc, sdim);
    }

    pub fn lookup(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
        if (comptime split.call_engram_extern) return store_call.rowCacheLookup(self, ids, w, s, missed);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        return impl.lookup(ids, w, s, missed);
    }

    pub fn lookupWithScales(self: *RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?*const ScaleBuf, sdim: u32) usize {
        if (comptime split.call_engram_extern) return store_call.rowCacheLookupWithScales(self, ids, w, s, missed, scales_ram, sdim);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const localStore().ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.lookupWithScales(ids, w, s, missed, sc, sdim);
    }

    pub fn insert(self: *RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheInsert(self, ids, missed, w, s);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.insert(ids, missed, w, s);
    }

    pub fn lookupRawLocked(self: *RowCache, id: u32) ?[]const u8 {
        if (comptime split.call_engram_extern) return store_call.rowCacheLookupRawLocked(self, id);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        return impl.lookupRawLocked(id);
    }

    pub fn lookupI64Locked(self: *RowCache, row: i64) ?[]const u8 {
        if (comptime split.call_engram_extern) return store_call.rowCacheLookupI64Locked(self, row);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        return impl.lookupI64Locked(row);
    }

    pub fn insertRawLocked(self: *RowCache, id: u32, raw: []const u8) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheInsertRawLocked(self, id, raw);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.insertRawLocked(id, raw);
    }

    pub fn insertI64Locked(self: *RowCache, row: i64, raw: []const u8) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheInsertI64Locked(self, row, raw);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.insertI64Locked(row, raw);
    }

    pub fn insertBatchI64(self: *RowCache, rows: []const i64, raw: []const u8, stride: usize) void {
        if (comptime split.call_engram_extern) return store_call.rowCacheInsertBatchI64(self, rows, raw, stride);
        const impl: *localStore().RowCache = @ptrCast(@alignCast(self));
        impl.insertBatchI64(rows, raw, stride);
    }
};

pub const TaskFn = *const fn (ctx: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) bool;
pub const StopFn = *const fn (ctx: *anyopaque) bool;

/// C-ABI equivalents of `TaskFn` and `StopFn` used across `sushi_engram_store_*` boundaries so
/// `callconv(.auto)` function pointers never cross `.o` units.
pub const CabiTaskFn = *const fn (ctx: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) callconv(.c) bool;
pub const CabiStopFn = *const fn (ctx: *anyopaque) callconv(.c) bool;

/// Synchronous caller-side adapter wrapping `(ctx, TaskFn, ?StopFn)` into `callconv(.c)` callbacks.
pub const TaskAdapter = struct {
    ctx: *anyopaque,
    run_part: TaskFn,
    is_stopped: ?StopFn,

    pub fn runPartCabi(raw: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) callconv(.c) bool {
        const self: *const TaskAdapter = @ptrCast(@alignCast(raw));
        return self.run_part(self.ctx, part_idx, parts, slot_idx);
    }

    pub fn isStoppedCabi(raw: *anyopaque) callconv(.c) bool {
        const self: *const TaskAdapter = @ptrCast(@alignCast(raw));
        return self.is_stopped.?(self.ctx);
    }
};

/// Synchronous callee-side bridge adapting `(ctx, CabiTaskFn, ?CabiStopFn)` back into local Zig callbacks.
pub const TaskBridge = struct {
    ctx: *anyopaque,
    run_part: CabiTaskFn,
    is_stopped: ?CabiStopFn,

    pub fn runPartLocal(raw: *anyopaque, part_idx: usize, parts: usize, slot_idx: usize) bool {
        const self: *const TaskBridge = @ptrCast(@alignCast(raw));
        return self.run_part(self.ctx, part_idx, parts, slot_idx);
    }

    pub fn isStoppedLocal(raw: *anyopaque) bool {
        const self: *const TaskBridge = @ptrCast(@alignCast(raw));
        return self.is_stopped.?(self.ctx);
    }
};

pub const PrefetchVTable = struct {
    run_body: *const fn (node: *PrefetchNode, core: *PoolCore) callconv(.c) void,
    retain: *const fn (node: *PrefetchNode) callconv(.c) void,
    release: *const fn (node: *PrefetchNode) callconv(.c) void,
    mark_ended: *const fn (node: *PrefetchNode) callconv(.c) void,
    request_stop: *const fn (node: *PrefetchNode) callconv(.c) void,
    is_ended: *const fn (node: *const PrefetchNode) callconv(.c) bool,
};

pub const PrefetchNode = struct {
    vtable: *const PrefetchVTable,
    next: ?*PrefetchNode = null,
    pool: ?*ReadPool = null,
    core: ?*PoolCore = null,
    priority: bool = false,
};

pub const PoolCore = opaque {
    pub fn create(gpa: std.mem.Allocator) anyerror!*PoolCore {
        if (comptime split.call_engram_extern) return store_call.poolCoreCreate(gpa);
        return @ptrCast(try localStore().PoolCore.create(gpa));
    }

    pub fn retain(self: *PoolCore) void {
        if (comptime split.call_engram_extern) return store_call.poolCoreRetain(self);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        impl.retain();
    }

    pub fn release(self: *PoolCore) void {
        if (comptime split.call_engram_extern) return store_call.poolCoreRelease(self);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        impl.release();
    }

    pub fn shutdownAndJoin(self: *PoolCore) void {
        if (comptime split.call_engram_extern) return store_call.poolCoreShutdownAndJoin(self);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        impl.shutdownAndJoin();
    }

    pub fn detachAndShutdown(self: *PoolCore) void {
        if (comptime split.call_engram_extern) return store_call.poolCoreDetachAndShutdown(self);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        impl.detachAndShutdown();
    }

    pub fn cancelOrWaitPrefetch(self: *PoolCore, node: *PrefetchNode, timeout_ns: u64) bool {
        if (comptime split.call_engram_extern) return store_call.poolCoreCancelOrWaitPrefetch(self, node, timeout_ns);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        return impl.cancelOrWaitPrefetch(node, timeout_ns);
    }

    pub fn runTasks(
        self: *PoolCore,
        ctx: *anyopaque,
        run_part: TaskFn,
        is_stopped: ?StopFn,
        parts: usize,
        caller_participates: bool,
        condvar_waits: ?*std.atomic.Value(u64),
    ) bool {
        if (comptime split.call_engram_extern) return store_call.poolCoreRunTasks(self, ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
        const impl: *localStore().PoolCore = @ptrCast(@alignCast(self));
        return impl.runTasks(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
    }
};

pub const ReadPool = opaque {
    pub fn create(gpa: std.mem.Allocator) anyerror!*ReadPool {
        if (comptime split.call_engram_extern) return store_call.readPoolCreate(gpa);
        return @ptrCast(try localStore().ReadPool.create(gpa));
    }

    pub fn destroy(self: *ReadPool) void {
        if (comptime split.call_engram_extern) return store_call.readPoolDestroy(self);
        const impl: *localStore().ReadPool = @ptrCast(@alignCast(self));
        impl.destroy();
    }

    pub fn quarantine(self: *ReadPool, expected: *PoolCore) void {
        if (comptime split.call_engram_extern) return store_call.readPoolQuarantine(self, expected);
        const impl: *localStore().ReadPool = @ptrCast(@alignCast(self));
        const c_impl: *localStore().PoolCore = @ptrCast(@alignCast(expected));
        impl.quarantine(c_impl);
    }

    pub fn markPriority(node: *PrefetchNode) void {
        node.priority = true;
    }

    pub fn submitPrefetch(self: *ReadPool, node: *PrefetchNode) bool {
        if (comptime split.call_engram_extern) return store_call.readPoolSubmitPrefetch(self, node);
        const impl: *localStore().ReadPool = @ptrCast(@alignCast(self));
        return impl.submitPrefetch(node);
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
        if (comptime split.call_engram_extern) return store_call.readPoolRunTasksIfActive(self, ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
        const impl: *localStore().ReadPool = @ptrCast(@alignCast(self));
        return impl.runTasksIfActive(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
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
        if (comptime split.call_engram_extern) return store_call.readPoolRunTasks(self, ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
        const impl: *localStore().ReadPool = @ptrCast(@alignCast(self));
        return impl.runTasks(ctx, run_part, is_stopped, parts, caller_participates, condvar_waits);
    }

    /// Test-only accessor for the concrete `engram_store.ReadPool` without statically importing `engram_store.zig`.
    pub fn testImpl(self: *ReadPool) *localStore().ReadPool {
        comptime std.debug.assert(build_options.test_seams);
        return @ptrCast(@alignCast(self));
    }
};

pub const BatchPool = struct {
    pub const MAX_ROWS = 64;
    pub const ROW_BUF = 512;
    pub const WIDE_INSERT_BATCH: usize = 32;

    pub const RowRead = extern struct {
        row: i64,
        dst: usize,

        pub fn less(_: void, a: RowRead, b: RowRead) bool {
            return a.row < b.row;
        }
    };

    pub const ReadSiteFn = *const fn (ctx: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool;
    pub const EmitRowFn = *const fn (ctx: *anyopaque, raw: []const u8, refs: []const RowRead) void;

    /// C-ABI equivalents of `ReadSiteFn` and `EmitRowFn` using explicit `(ptr, len)` buffers so
    /// Zig-ABI function pointers and slices never cross `.o` unit boundaries.
    pub const CabiReadSiteFn = *const fn (ctx: *const anyopaque, row_id: i64, region: usize, buf_ptr: [*]u8, buf_len: usize) callconv(.c) bool;
    pub const CabiEmitRowFn = *const fn (ctx: *anyopaque, raw_ptr: [*]const u8, raw_len: usize, refs_ptr: [*]const RowRead, refs_len: usize) callconv(.c) void;

    pub const ReadSiteAdapter = struct {
        ctx: *const anyopaque,
        read_site: ReadSiteFn,

        pub fn callCabi(raw: *const anyopaque, row_id: i64, region: usize, buf_ptr: [*]u8, buf_len: usize) callconv(.c) bool {
            const self: *const ReadSiteAdapter = @ptrCast(@alignCast(raw));
            return self.read_site(self.ctx, row_id, region, buf_ptr[0..buf_len]);
        }
    };

    pub const ReadSiteBridge = struct {
        ctx: *const anyopaque,
        read_site: CabiReadSiteFn,

        pub fn callLocal(raw: *const anyopaque, row_id: i64, region: usize, buf: []u8) bool {
            const self: *const ReadSiteBridge = @ptrCast(@alignCast(raw));
            return self.read_site(self.ctx, row_id, region, buf.ptr, buf.len);
        }
    };

    pub const EmitRowAdapter = struct {
        ctx: *anyopaque,
        emit_row: EmitRowFn,

        pub fn callCabi(raw: *anyopaque, raw_ptr: [*]const u8, raw_len: usize, refs_ptr: [*]const RowRead, refs_len: usize) callconv(.c) void {
            const self: *const EmitRowAdapter = @ptrCast(@alignCast(raw));
            self.emit_row(self.ctx, raw_ptr[0..raw_len], refs_ptr[0..refs_len]);
        }
    };

    pub const EmitRowBridge = struct {
        ctx: *anyopaque,
        emit_row: CabiEmitRowFn,

        pub fn callLocal(raw: *anyopaque, raw_bytes: []const u8, refs: []const RowRead) void {
            const self: *const EmitRowBridge = @ptrCast(@alignCast(raw));
            self.emit_row(self.ctx, raw_bytes.ptr, raw_bytes.len, refs.ptr, refs.len);
        }
    };

    wide_preads: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    narrow_preads: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    read_pool: *ReadPool align(std.atomic.cache_line),
    gpa: std.mem.Allocator,
    caller_participates: bool = true,
    condvar_waits: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(u32) = .init(0),
    runs: std.atomic.Value(u64) = .init(0),
    unique_rows: [MAX_ROWS]i64 = undefined,
    miss_rows: [MAX_ROWS]i64 = undefined,
    miss_slots: [MAX_ROWS]u8 = undefined,
    row_slot: [MAX_ROWS]u8 = undefined,
    bufs: [MAX_ROWS][ROW_BUF]u8 = undefined,

    pub fn slotOf(self: *const BatchPool, idx: usize) usize {
        return self.row_slot[idx];
    }

    /// Test-only helper for direct `BatchPool.planSortedUnique` unit checks without statically importing `engram_store.zig`.
    pub fn planSortedUnique(rows: []const i64, unique_out: []i64, slot_out: []u8) usize {
        comptime std.debug.assert(build_options.test_seams);
        return localStore().BatchPool.planSortedUnique(rows, unique_out, slot_out);
    }

    pub fn create(gpa: std.mem.Allocator) anyerror!*BatchPool {
        if (comptime split.call_engram_extern) return store_call.batchPoolCreate(gpa);
        return @ptrCast(@alignCast(try localStore().BatchPool.create(gpa)));
    }

    pub fn destroy(self: *BatchPool) void {
        if (comptime split.call_engram_extern) return store_call.batchPoolDestroy(self);
        const impl: *localStore().BatchPool = @ptrCast(@alignCast(self));
        impl.destroy();
    }

    pub fn runNarrow(
        self: *BatchPool,
        ctx: *const anyopaque,
        read_site: ReadSiteFn,
        regions: usize,
        cache: ?*RowCache,
        rows: []const i64,
    ) bool {
        if (comptime split.call_engram_extern) return store_call.batchPoolRunNarrow(self, ctx, read_site, regions, cache, rows);
        const impl: *localStore().BatchPool = @ptrCast(@alignCast(self));
        const rc: ?*localStore().RowCache = if (cache) |c| @ptrCast(@alignCast(c)) else null;
        return impl.runNarrow(ctx, read_site, regions, rc, rows);
    }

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
    ) anyerror!bool {
        if (comptime split.call_engram_extern) return store_call.batchPoolRunWide(self, allocator, ctx, read_site, cache, row_bytes, rows, emit_ctx, emit_row);
        const impl: *localStore().BatchPool = @ptrCast(@alignCast(self));
        const rc: ?*localStore().RowCache = if (cache) |c| @ptrCast(@alignCast(c)) else null;
        return impl.runWide(allocator, ctx, read_site, rc, row_bytes, rows, emit_ctx, emit_row);
    }
};

pub fn maxParThreads() usize {
    if (comptime split.call_engram_extern) return store_call.maxParThreads();
    return localStore().maxParThreads();
}

pub fn envEngramWarmOverride() ?bool {
    if (comptime split.call_engram_extern) return store_call.envEngramWarmOverride();
    return localStore().envEngramWarmOverride();
}

pub fn pageCacheEligibleWithEnv(free_bytes: u64, table_bytes: u64, override: ?bool) bool {
    if (comptime split.call_engram_extern) return store_call.pageCacheEligibleWithEnv(free_bytes, table_bytes, override);
    return localStore().pageCacheEligibleWithEnv(free_bytes, table_bytes, override);
}

pub fn pageCacheEligible(free_bytes: u64, table_bytes: u64) bool {
    if (comptime split.call_engram_extern) return store_call.pageCacheEligible(free_bytes, table_bytes);
    return localStore().pageCacheEligible(free_bytes, table_bytes);
}

pub fn tryMmap(fd: std.c.fd_t, file_len: u64) ?MappedSlice {
    if (comptime split.call_engram_extern) return store_call.tryMmap(fd, file_len);
    return localStore().tryMmap(fd, file_len);
}

pub fn fileLenOf(fd: std.c.fd_t) ?u64 {
    if (comptime split.call_engram_extern) return store_call.fileLenOf(fd);
    return localStore().fileLenOf(fd);
}

pub fn mappedSlice(map: ?MappedSlice, base: u64, r: u64, stride: usize) ?[]const u8 {
    const m = map orelse return null;
    const off128 = @as(u128, base) + @as(u128, r) * @as(u128, stride);
    const start = std.math.cast(usize, off128) orelse return null;
    if (stride > m.len or start > m.len - stride) return null;
    return m[start..][0..stride];
}

pub fn adviseRandomMapped(map: ?MappedSlice) void {
    if (comptime split.call_engram_extern) return store_call.adviseRandomMapped(map);
    return localStore().adviseRandomMapped(map);
}

pub fn setFdNoCache(fd: c_int, enable: bool) void {
    if (comptime split.call_engram_extern) return store_call.setFdNoCache(fd, enable);
    return localStore().setFdNoCache(fd, enable);
}

pub fn setFdReadahead(fd: c_int, enable: bool) void {
    if (comptime split.call_engram_extern) return store_call.setFdReadahead(fd, enable);
    return localStore().setFdReadahead(fd, enable);
}

pub fn openUncachedFd(path: [:0]const u8) error{FileNotFound}!std.c.fd_t {
    if (comptime split.call_engram_extern) return store_call.openUncachedFd(path);
    return localStore().openUncachedFd(path);
}

pub fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) bool {
    if (comptime split.call_engram_extern) return store_call.preadExact(fd, dst, offset);
    return localStore().preadExact(fd, dst, offset);
}

/// Cross-unit test-only hooks/overrides owned by `engram_test.o` under `build_options.test_seams`.
pub const TestState = struct {
    on_fcntl_nocache: ?*const fn (fd: c_int, enable: bool) callconv(.c) void = null,
    par_threads_override: ?usize = null,
    cache_rows_override: ?u64 = null,
};

comptime {
    @import("err_name.zig").assertNoRawErrors(TestState);
}

pub const test_state_cell = shared_cell.SharedOwned(.engram, TestState, "engram_store_test_state", .{});

/// Test-only accessor for cross-unit `engram_store` hooks without statically importing `engram_store.zig`.
pub fn testHooks() *TestState {
    comptime std.debug.assert(build_options.test_seams);
    return test_state_cell.get();
}

/// Test-only accessor for `engram_store.par_threads_override`.
pub fn parThreadsOverride() *?usize {
    comptime std.debug.assert(build_options.test_seams);
    return &test_state_cell.get().par_threads_override;
}

/// Test-only accessor for `engram_store.cache_rows_override`.
pub fn cacheRowsOverride() *?u64 {
    comptime std.debug.assert(build_options.test_seams);
    return &test_state_cell.get().cache_rows_override;
}
