//! The prefix cache's rules, apart from the arrays they act on: which checkpoint a thinning drops,
//! which entry a lookup picks, which one an eviction takes, and what a spec adoption may do.
//! Every function reads positions, lengths and byte counts only, so the host tier runs them
//! (`engine-prefix-cache.md`). `prefix_cache.zig`, `ssm_cache.zig` and the arch bodies keep their
//! old names for these through re-exports.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");

/// Monotonic generation counter for `ssm_cache.zig` member identity (owned by `.shared_cells`).
pub const ssm_cache_member_gen_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "ssm_cache_member_gen", .init(1));

/// Per-request prefix-cache policy for inference routes (`X-Sushi-Prefix-Cache` / `"cache_prompt"`).
/// - `read_write`: default — restore from and commit to RAM/SSD prefix cache and live seats.
/// - `read_only`: restore shared prefixes without checkout/donation or live-seat capture; skip checkpointing, write-through, and commit.
/// - `bypass`: skip lookup, respelling, admission credit, live-seat capture, checkpointing, write-through, and commit (`"cache_prompt": false`).
pub const PrefixCacheMode = enum(u8) {
    read_write,
    read_only,
    bypass,
};

/// Combines header-level `X-Sushi-Prefix-Cache` with body `"cache_prompt"` boolean.
/// `"cache_prompt": false` always forces `.bypass`; otherwise `header_mode` stands (so a proxy's
/// `read-only` or `bypass` header is not weakened by a client's `"cache_prompt": true`).
pub fn effectivePrefixCacheMode(header_mode: PrefixCacheMode, cache_prompt: ?bool) PrefixCacheMode {
    if (cache_prompt == false) return .bypass;
    return header_mode;
}

/// The unnamed SSD budget's default ceiling (20 GiB). Must match `disk_placement.DEFAULT_DISK_CAP`.
pub const DEFAULT_DISK_CAP: u64 = 20 * 1024 * 1024 * 1024;
pub const DEFAULT_DISK_SLACK: u64 = 2 * 1024 * 1024 * 1024;
pub const DISK_FREE_RESERVE: u64 = 4 * 1024 * 1024 * 1024;
pub const FLUSH_PIECE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_FLUSH_PIECES: usize = 64;
pub const DEFAULT_WRITER_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;
pub const MIN_WRITER_PERMIT_BYTES: u64 = 128 * 1024 * 1024;
pub const unlimited_cp_stride_floor: usize = 8192;
pub const ns_name_len = 16;

pub fn permitForRam(ram: u64) u64 {
    if (ram == 0) return DEFAULT_WRITER_PERMIT_BYTES;
    return std.math.clamp(ram / 128, MIN_WRITER_PERMIT_BYTES, DEFAULT_WRITER_PERMIT_BYTES);
}

pub fn freeDiskRoom(free_bytes: u64) u64 {
    return free_bytes -| DISK_FREE_RESERVE;
}

pub fn diskBudgetFromFreeSpace(operator_cap: u64, free_bytes: u64) ?u64 {
    const avail = freeDiskRoom(free_bytes);
    const budget = if (operator_cap == 0) avail else @min(operator_cap, avail);
    if (budget == 0) return null;
    return budget;
}

pub const DiskBound = enum {
    formula,
    cap,
    free_disk,
    flag,

    pub fn label(self: DiskBound) []const u8 {
        return switch (self) {
            .formula => "the formula",
            .cap => "20 GB cap",
            .free_disk => "free disk - 4 GB",
            .flag => "the flag",
        };
    }
};

pub const DefaultDiskBudget = struct { bytes: u64, bound: DiskBound, cap: u64 };

pub fn resolveDiskBudget(explicit: bool, ask: u64, entries: u32, context: u64, bytes_per_token: u64, free_bytes: u64, held_bytes: u64) ?DefaultDiskBudget {
    if (explicit) return if (ask == 0) null else .{ .bytes = ask, .bound = .flag, .cap = ask };
    const formula = @as(u64, entries) *| context *| bytes_per_token +| DEFAULT_DISK_SLACK;
    const room = freeDiskRoom(free_bytes +| held_bytes);
    if (room == 0) return null;
    const cap = @min(formula, DEFAULT_DISK_CAP);
    var out: DefaultDiskBudget = .{ .bytes = cap, .bound = if (DEFAULT_DISK_CAP < formula) .cap else .formula, .cap = cap };
    if (room < cap) out = .{ .bytes = room, .bound = .free_disk, .cap = cap };
    return out;
}

fn diskBytesToGb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

pub fn allocatingDiskLine(buf: []u8, plan: DefaultDiskBudget, entries: u32, context: u64, bytes_per_token: u64, dir: []const u8, ask_source: []const u8) []const u8 {
    const text = if (plan.bound == .flag)
        std.fmt.bufPrint(buf, "Allocating {d:.1} GB SSD for the prefix cache ({s}) at {s}", .{ diskBytesToGb(plan.bytes), ask_source, dir })
    else
        std.fmt.bufPrint(buf, "Allocating {d:.1} GB SSD for the prefix cache ({d} entries x {d} tokens x {d:.1} KB + 2 GB; bound: {s}) at {s}", .{ diskBytesToGb(plan.bytes), entries, context, @as(f64, @floatFromInt(bytes_per_token)) / 1024.0, plan.bound.label(), dir });
    return text catch buf[0..0];
}

pub fn diskUsageLine(buf: []u8, used: u64, budget: u64, entries: u64) []const u8 {
    return std.fmt.bufPrint(buf, "[disk-cache] usage {d:.2} / {d:.1} GB, {d} entries", .{ diskBytesToGb(used), diskBytesToGb(budget), entries }) catch buf[0..0];
}

pub fn diskOffLine(buf: []u8, free_bytes: u64, dir: []const u8, off_by: ?[]const u8) []const u8 {
    if (off_by) |source| return std.fmt.bufPrint(buf, "SSD prefix cache OFF: set to 0 by {s}", .{source}) catch buf[0..0];
    return std.fmt.bufPrint(buf, "SSD prefix cache OFF: {d:.1} GB free at {s} leaves nothing after the 4 GB reserve", .{ diskBytesToGb(free_bytes), dir }) catch buf[0..0];
}

pub const VolumeSpace = struct { free: u64, total: u64 };
pub const SpaceProbeFn = *const fn (path: []const u8) ?VolumeSpace;
pub const InodeSet = std.AutoHashMap(std.Io.File.INode, void);

pub const CacheVolume = struct {
    path: []u8,
    name: ?[]u8 = null,
    space: ?VolumeSpace = null,

    pub fn deinit(self: CacheVolume, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.name) |name| allocator.free(name);
    }
};

pub fn isEntryDirName(name: []const u8) bool {
    if (name.len < 2 or name[0] != 'e') return false;
    for (name[1..]) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

pub fn isPrivateRootName(name: []const u8) bool {
    if (name.len < 4 or name[0] != 'p') return false;
    const dash = std.mem.indexOfScalar(u8, name[1..], '-') orelse return false;
    if (dash == 0 or dash + 2 >= name.len) return false;
    for (name[1 .. 1 + dash]) |c| if (!std.ascii.isDigit(c)) return false;
    for (name[2 + dash ..]) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

pub fn isNamespaceName(name: []const u8) bool {
    if (name.len != ns_name_len) return false;
    for (name) |c| if (!std.ascii.isDigit(c) and (c < 'a' or c > 'f')) return false;
    return true;
}

pub fn namespaceId(name: []const u8) ?u64 {
    if (!isNamespaceName(name)) return null;
    return std.fmt.parseInt(u64, name, 16) catch null;
}

pub fn namespaceOfRoot(root: []const u8, private_root: bool) u64 {
    const dir = if (private_root) std.fs.path.dirname(root) orelse return 0 else root;
    return namespaceId(std.fs.path.basename(dir)) orelse 0;
}

/// 4-tier setting provenance (`flag > model_key > server_key > default`).
pub const TierSource = enum { flag, model_key, server_key, default };

/// Exact bytes for a GiB budget expressed in tenths (`floor(tenths * GiB / 10)`).
pub fn tenthsGbToBytes(tenths: u32) u64 {
    if (tenths == 0) return 0;
    if (tenths % 10 == 0) return @as(u64, tenths / 10) << 30;
    return (@as(u64, tenths) << 30) / 10;
}

/// Parse a size-style CLI argument: bare integer = bytes, suffix `KB`/`MB`/`GB` (case-insensitive)
/// multiplies by 1024^N, `"0"`/`"off"` = 0. Shared by `--prefix-cache-mem`, `--prefix-cache-disk`,
/// and `sushi memory-bill`.
pub fn parseSizeArg(s: []const u8) error{InvalidSize}!u64 {
    if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return 0;
    var end: usize = s.len;
    var mult: u64 = 1;
    // The suffix is case-insensitive in every mix (`1Gb`, `1gB`, `1GB`), as documented.
    if (std.ascii.endsWithIgnoreCase(s, "GB")) {
        end -= 2;
        mult = 1024 * 1024 * 1024;
    } else if (std.ascii.endsWithIgnoreCase(s, "MB")) {
        end -= 2;
        mult = 1024 * 1024;
    } else if (std.ascii.endsWithIgnoreCase(s, "KB")) {
        end -= 2;
        mult = 1024;
    } else if (std.ascii.endsWithIgnoreCase(s, "B")) {
        end -= 1;
    }
    if (end == 0) return error.InvalidSize;
    // Plain digits only: `std.fmt.parseInt` would also take `+1GB` and `1_0GB`.
    for (s[0..end]) |c| if (!std.ascii.isDigit(c)) return error.InvalidSize;
    const n = std.fmt.parseInt(u64, s[0..end], 10) catch return error.InvalidSize;
    return std.math.mul(u64, n, mult) catch error.InvalidSize;
}

test "prefix policy: parseSizeArg takes any case mix of its suffix and plain digits only" {
    const t = std.testing;
    const gib: u64 = 1024 * 1024 * 1024;
    for ([_][]const u8{ "1GB", "1gb", "1Gb", "1gB" }) |s| try t.expectEqual(gib, try parseSizeArg(s));
    for ([_][]const u8{ "2MB", "2mb", "2Mb", "2mB" }) |s| try t.expectEqual(@as(u64, 2 * 1024 * 1024), try parseSizeArg(s));
    for ([_][]const u8{ "3KB", "3kb", "3Kb", "3kB" }) |s| try t.expectEqual(@as(u64, 3 * 1024), try parseSizeArg(s));
    try t.expectEqual(@as(u64, 7), try parseSizeArg("7B"));
    try t.expectEqual(@as(u64, 7), try parseSizeArg("7b"));
    try t.expectEqual(@as(u64, 7), try parseSizeArg("7"));
    for ([_][]const u8{ "GB", "+1GB", "1_0GB", "-1GB", "1.5GB", "1TB" }) |s| try t.expectError(error.InvalidSize, parseSizeArg(s));
}

/// Resolved SSD prefix-cache ask for one model (`--prefix-cache-disk` > `<model>.prefix_cache_disk_gb` >
/// `server.prefix_cache_disk_gb` > auto 20 GiB cap).
pub const DiskCacheAsk = struct {
    pub const Mode = enum { auto, off, cap };

    mode: Mode = .auto,
    bytes: u64 = DEFAULT_DISK_CAP,
    source: TierSource = .default,

    pub fn explicit(self: DiskCacheAsk) bool {
        return self.mode != .auto;
    }

    pub fn enabled(self: DiskCacheAsk) bool {
        return self.mode != .off and self.bytes > 0;
    }

    pub fn sourceName(self: DiskCacheAsk) []const u8 {
        return switch (self.source) {
            .flag => "--prefix-cache-disk",
            .model_key, .server_key => "model-settings.json",
            .default => "default",
        };
    }
};

/// Resolved RAM prefix-cache ask for one model (`--prefix-cache-mem` > `<model>.prefix_cache_mem_gb` >
/// `server.prefix_cache_mem_gb` > off).
pub const RamCacheAsk = struct {
    enabled: bool = false,
    bytes: u64 = 0,
    source: TierSource = .default,

    pub fn explicit(self: RamCacheAsk) bool {
        return self.source != .default;
    }

    pub fn sourceName(self: RamCacheAsk) []const u8 {
        return switch (self.source) {
            .flag => "--prefix-cache-mem",
            .model_key, .server_key => "model-settings.json",
            .default => "default",
        };
    }
};

/// Complete resolved prefix-cache policy for one model across SSD and RAM tiers.
pub const PrefixCachePlan = struct {
    disk: DiskCacheAsk = .{},
    ram: RamCacheAsk = .{},

    pub fn anyEnabled(self: PrefixCachePlan) bool {
        return self.disk.enabled() or self.ram.enabled;
    }
};

/// Per-model prefix-cache policy and runtime state stamped onto `ModelConfig`.
/// Fields mutated live across threads (`/props`, `/v1/settings`, bills, `set_cap`, and `rearmDiskTier`)
/// use atomic accessors so `plan` and `ModelConfig.overrides` stay immutable after load and live
/// updates never tear or data-race.
pub const PrefixCacheState = struct {
    /// Sentinel: live per-model `prefix_cache_disk_gb` has not been published via `setModelDiskGb`;
    /// readers fall back to the immutable load-time `config.overrides.prefix_cache_disk_gb`.
    const model_disk_uninit: u32 = std.math.maxInt(u32);
    /// Sentinel: live per-model `prefix_cache_disk_gb` was explicitly set/cleared to `null` (inherit).
    const model_disk_none: u32 = std.math.maxInt(u32) - 1;

    /// Load-time stamped plan (immutable once published to the registry).
    plan: PrefixCachePlan = .{},
    /// True once `settings_resolve.resolvePrefixCache` stamped `plan` for this load.
    stamped: bool = false,
    /// Set at load when this model's SSD tier was wanted and could not come up (no room on the
    /// volume, unreadable fingerprint, failed init): re-armable between requests.
    disk_declined: bool = false,
    /// True once `setResolvedRamBytes` published a post-clamp RAM budget for this model (distinguishes
    /// a clamped/SSD-first `0` from "not yet resolved").
    ram_resolved: bool = false,
    /// Post-clamp RAM budget for this model (bytes).
    resolved_ram_bytes: u64 = 0,
    /// True once `attachPrefixCache` activates snapshot RAM or seat-RAM on this model.
    ram_active: bool = false,
    /// Sequence counter for torn-free cross-thread `setDiskAsk` / `diskAsk` updates.
    /// 0 = never published live (fall back to load-time `plan.disk`); odd = write in progress;
    /// even non-zero = consistent snapshot in `disk_live_bytes` + `disk_live_meta`.
    disk_seq: u32 = 0,
    /// Live SSD ask byte budget paired with `disk_live_meta` under `disk_seq`.
    disk_live_bytes: u64 = 0,
    /// Packed `(mode << 2) | source` for the live SSD ask paired with `disk_live_bytes`.
    disk_live_meta: u8 = 0,
    /// Atomic live per-model `prefix_cache_disk_gb` override (`model_disk_uninit` = fall back to
    /// load-time override, `model_disk_none` = explicit `null` inherit, else GiB cap).
    model_disk_gb: u32 = model_disk_uninit,

    fn encodeDiskMeta(ask: DiskCacheAsk) u8 {
        const m: u8 = switch (ask.mode) {
            .auto => 0,
            .off => 1,
            .cap => 2,
        };
        const s: u8 = switch (ask.source) {
            .flag => 0,
            .model_key => 1,
            .server_key => 2,
            .default => 3,
        };
        return (m << 2) | s;
    }

    fn decodeDiskMeta(meta: u8, bytes: u64) DiskCacheAsk {
        const mode: DiskCacheAsk.Mode = switch ((meta >> 2) & 0x3) {
            0 => .auto,
            1 => .off,
            else => .cap,
        };
        const source: TierSource = switch (meta & 0x3) {
            0 => .flag,
            1 => .model_key,
            2 => .server_key,
            else => .default,
        };
        return .{ .mode = mode, .bytes = bytes, .source = source };
    }

    /// Publishes an updated SSD ask atomically without mutating load-time `plan.disk`.
    pub fn setDiskAsk(self: *PrefixCacheState, ask: DiskCacheAsk) void {
        var seq = @atomicLoad(u32, &self.disk_seq, .seq_cst);
        while (true) {
            if (seq & 1 == 1) {
                std.atomic.spinLoopHint();
                seq = @atomicLoad(u32, &self.disk_seq, .seq_cst);
                continue;
            }
            if (@cmpxchgWeak(u32, &self.disk_seq, seq, seq +% 1, .seq_cst, .seq_cst)) |cur| {
                seq = cur;
                continue;
            }
            break;
        }
        @atomicStore(u64, &self.disk_live_bytes, ask.bytes, .seq_cst);
        @atomicStore(u8, &self.disk_live_meta, encodeDiskMeta(ask), .seq_cst);
        const next_even = seq +% 2;
        @atomicStore(u32, &self.disk_seq, if (next_even == 0) 2 else next_even, .seq_cst);
    }

    /// Reads the live SSD ask atomically, falling back to load-time `plan.disk` before any live publish.
    pub fn diskAsk(self: *const PrefixCacheState) DiskCacheAsk {
        while (true) {
            const before = @atomicLoad(u32, &self.disk_seq, .seq_cst);
            if (before == 0) return self.plan.disk;
            if (before & 1 == 1) {
                std.atomic.spinLoopHint();
                continue;
            }
            const bytes = @atomicLoad(u64, &self.disk_live_bytes, .seq_cst);
            const meta = @atomicLoad(u8, &self.disk_live_meta, .seq_cst);
            if (@atomicLoad(u32, &self.disk_seq, .seq_cst) == before) {
                return decodeDiskMeta(meta, bytes);
            }
        }
    }

    /// Atomically publishes this model's live `prefix_cache_disk_gb` override (`null` = inherit server/default).
    pub fn setModelDiskGb(self: *PrefixCacheState, gb: ?u32) void {
        const encoded: u32 = if (gb) |v| blk: {
            std.debug.assert(v < model_disk_none);
            break :blk v;
        } else model_disk_none;
        @atomicStore(u32, &self.model_disk_gb, encoded, .release);
    }

    /// Atomically reads this model's live `prefix_cache_disk_gb` override if published, falling back
    /// to the immutable load-time `fallback` (`config.overrides.prefix_cache_disk_gb`) otherwise.
    pub fn modelDiskGbOr(self: *const PrefixCacheState, fallback: ?u32) ?u32 {
        const v = @atomicLoad(u32, &self.model_disk_gb, .acquire);
        if (v == model_disk_uninit) return fallback;
        if (v == model_disk_none) return null;
        return v;
    }

    /// Returns a race-free value snapshot of every field via atomic loads (for copying `ModelConfig`
    /// on connection threads without racing against live inference-thread mutations).
    pub fn snapshot(self: *const PrefixCacheState) PrefixCacheState {
        const live_disk = self.diskAsk();
        const ram_res = self.hasResolvedRamBytes();
        const ram_bytes = if (ram_res) self.resolvedRamBytes() else 0;
        const model_gb_raw = @atomicLoad(u32, &self.model_disk_gb, .acquire);
        return .{
            .plan = .{ .disk = live_disk, .ram = self.plan.ram },
            .stamped = self.stamped,
            .disk_declined = self.diskDeclined(),
            .ram_resolved = ram_res,
            .resolved_ram_bytes = ram_bytes,
            .ram_active = self.isRamActive(),
            .disk_seq = 0,
            .disk_live_bytes = 0,
            .disk_live_meta = 0,
            .model_disk_gb = model_gb_raw,
        };
    }

    pub fn diskDeclined(self: *const PrefixCacheState) bool {
        return @atomicLoad(bool, &self.disk_declined, .monotonic);
    }

    pub fn setDiskDeclined(self: *PrefixCacheState, v: bool) void {
        @atomicStore(bool, &self.disk_declined, v, .monotonic);
    }

    pub fn hasResolvedRamBytes(self: *const PrefixCacheState) bool {
        return @atomicLoad(bool, &self.ram_resolved, .acquire);
    }

    pub fn resolvedRamBytes(self: *const PrefixCacheState) u64 {
        return @atomicLoad(u64, &self.resolved_ram_bytes, .monotonic);
    }

    pub fn setResolvedRamBytes(self: *PrefixCacheState, bytes: u64) void {
        @atomicStore(u64, &self.resolved_ram_bytes, bytes, .monotonic);
        @atomicStore(bool, &self.ram_resolved, true, .release);
    }

    pub fn clearResolvedRamBytes(self: *PrefixCacheState) void {
        @atomicStore(bool, &self.ram_resolved, false, .release);
        @atomicStore(u64, &self.resolved_ram_bytes, 0, .monotonic);
    }

    pub fn isRamActive(self: *const PrefixCacheState) bool {
        return @atomicLoad(bool, &self.ram_active, .monotonic);
    }

    pub fn setRamActive(self: *PrefixCacheState, active: bool) void {
        @atomicStore(bool, &self.ram_active, active, .monotonic);
    }
};

/// Rows below the prompt end a ring checkpoint keeps past its window: the
/// next turn's match lands a few tokens short of the prompt when the
/// template re-renders the generation suffix (`prefill_plan.SSM_SNAPSHOT_BACKOFF`).
pub const SWA_RING_CHECKPOINT_BACKOFF: u64 = 30;

/// Which retention policy a checkpoint list is thinned with. The span-preserving thin moves
/// where a warm turn restores from and was measured on the long-context archs only, so the policy is chosen
/// by `longCtxGated()` at each site and the ungated value names that site's previous
/// behaviour: `.oldest` (prefill capture, disk tier), `.min_span` (hot-cache merge/shed),
/// `.min_span_recency` (`.min_span` plus a dense newest quarter; the long-context archs).
pub const ThinPolicy = enum { oldest, min_span, min_span_recency };

/// Shortest list that reserves a dense newest quarter.
const RECENCY_DENSE_MIN: usize = 8;

/// The checkpoint index to drop when a retention list is over its cap: the interior position
/// whose removal widens the coverage gap least; index 0 and the last are always kept. One
/// selection for every retention site (#330: end-anchored survivors left no affordable trim point).
pub fn spanPreservingDropIndex(
    comptime T: type,
    items: []const T,
    comptime posOf: fn (*const T) usize,
    policy: ThinPolicy,
    /// An index the caller knows a later turn must restore from (a media boundary): never
    /// selected. When it is the only candidate the oldest goes instead — that one sits below
    /// it, so the protected position survives either way.
    protect: ?usize,
) usize {
    std.debug.assert(items.len > 0);
    if (policy == .oldest) return 0;
    if (items.len < 3) return 0;
    // Recency bias: the newest quarter stays at capture density (a warm turn that edits near
    // the end restores from there); everything below it is thinned span-preservingly.
    const scan_end = if (policy == .min_span_recency and items.len >= RECENCY_DENSE_MIN)
        items.len - items.len / 4
    else
        items.len;
    var best_at: usize = 1;
    var best_span: usize = std.math.maxInt(usize);
    var k: usize = 1;
    while (k + 1 < items.len and k < scan_end) : (k += 1) {
        if (protect) |p| if (k == p) continue;
        const span = posOf(&items[k + 1]) -| posOf(&items[k - 1]);
        if (span < best_span) {
            best_span = span;
            best_at = k;
        }
    }
    if (best_span == std.math.maxInt(usize)) return 0;
    return best_at;
}

fn fieldPosOf(comptime T: type) fn (*const T) usize {
    return struct {
        fn at(cp: *const T) usize {
            return cp.pos;
        }
    }.at;
}

fn u32PosOf(p: *const u32) usize {
    return p.*;
}

fn usizePosOf(p: *const usize) usize {
    return p.*;
}

/// `spanPreservingDropIndex` over any checkpoint list whose items carry a `pos`.
pub fn checkpointDropIndex(comptime T: type, cps: []const T, policy: ThinPolicy, protect: ?usize) usize {
    return spanPreservingDropIndex(T, cps, fieldPosOf(T), policy, protect);
}

/// `spanPreservingDropIndex` over a bare ascending position list.
pub fn positionDropIndex(positions: []const u32, policy: ThinPolicy) usize {
    return spanPreservingDropIndex(u32, positions, u32PosOf, policy, null);
}

pub fn positionDropIndexUsize(positions: []const usize, policy: ThinPolicy) usize {
    return spanPreservingDropIndex(usize, positions, usizePosOf, policy, null);
}

/// What a spec-snap adoption may do, decided before any mlx call.
pub const SpecAdopt = union(enum) {
    /// Nothing to adopt: no payload, or the snap does not cover the reused range.
    skip,
    /// A KV-only spec cache (sidecar MTP head).
    kv_only: usize,
    /// An in-checkpoint head: KV + QSA aux together.
    head: usize,
    /// A head target met a payload with no QSA half (pre-v5 sidecar). Head-only miss.
    decline_head_no_history,
};

pub fn specAdoptPlan(base_pos: usize, snap_step: usize, matched: usize, has_head_target: bool, has_head_aux: bool) SpecAdopt {
    if (base_pos > matched) return .skip;
    const want = matched - base_pos;
    if (want > snap_step) return .skip;
    if (!has_head_target) return .{ .kv_only = want };
    if (!has_head_aux) return .decline_head_no_history;
    return .{ .head = want };
}

/// Shortest prefix a ring-checkpoint restore reuses; below it the request cold-prefills.
pub const RING_RESTORE_MIN_TOKENS: usize = 64;

/// Message starts one prefill takes a ring checkpoint at (`ringMarkPositions`).
pub const RING_MARKS_MAX: usize = 4;

/// Where a prefill takes ring checkpoints: the message starts (`mark_id`) it forwards past the
/// `restored` prefix, from the restore floor up to where the prompt-end checkpoint reaches
/// (`backoff` tokens short of the prompt's end); thinned to `RING_MARKS_MAX` keeping the first
/// (a shared preamble's end) and the last.
pub fn ringMarkPositions(prompt: []const u32, restored: usize, mark_id: u32, backoff: usize, out: *[RING_MARKS_MAX]usize) []usize {
    var buf: [RING_MARKS_MAX + 1]usize = undefined;
    var n: usize = 0;
    const end = prompt.len -| backoff;
    var p = @max(restored +| 1, RING_RESTORE_MIN_TOKENS);
    if (p < end) {
        const W = 8;
        const V = @Vector(W, u32);
        const needle: V = @splat(mark_id);
        while (end - p >= W) : (p += W) {
            const chunk: V = prompt[p..][0..W].*;
            const hits = chunk == needle;
            if (!@reduce(.Or, hits)) continue;
            var mask: u8 = @bitCast(hits);
            while (mask != 0) {
                const lane: usize = @ctz(mask);
                mask &= mask - 1;
                buf[n] = p + lane;
                n += 1;
                if (n > RING_MARKS_MAX) {
                    const k = positionDropIndexUsize(buf[0..n], .min_span);
                    for (k..n - 1) |i| buf[i] = buf[i + 1];
                    n -= 1;
                }
            }
        }
        while (p < end) : (p += 1) {
            if (prompt[p] != mark_id) continue;
            buf[n] = p;
            n += 1;
            if (n > RING_MARKS_MAX) {
                const k = positionDropIndexUsize(buf[0..n], .min_span);
                for (k..n - 1) |i| buf[i] = buf[i + 1];
                n -= 1;
            }
        }
    }
    @memcpy(out[0..n], buf[0..n]);
    return out[0..n];
}

/// The longest candidate list a trim simulates the span-preserving shed over.
pub const SHED_SIM_MAX: usize = 192;

/// Bytes the checkpoints at or below a candidate trim point cost after the commit path's
/// span-preserving shed to `allowance`; null when even the last survivor is over.
pub fn shedSurvivorBytes(positions: []const usize, bytes: []const u64, allowance: u64, policy: ThinPolicy) ?u64 {
    var total: u64 = 0;
    for (bytes) |b| total += b;
    if (total <= allowance) return total;
    if (positions.len > SHED_SIM_MAX) return null;
    var pos_buf: [SHED_SIM_MAX]usize = undefined;
    var byte_buf: [SHED_SIM_MAX]u64 = undefined;
    @memcpy(pos_buf[0..positions.len], positions);
    @memcpy(byte_buf[0..bytes.len], bytes);
    var n = positions.len;
    while (total > allowance and n > 1) {
        const drop = positionDropIndexUsize(pos_buf[0..n], policy);
        total -= byte_buf[drop];
        var k = drop;
        while (k + 1 < n) : (k += 1) {
            pos_buf[k] = pos_buf[k + 1];
            byte_buf[k] = byte_buf[k + 1];
        }
        n -= 1;
    }
    return if (total <= allowance) total else null;
}

/// Tokens two sequences share from the start, capped at `max`.
pub fn commonPrefixLen(a: []const u32, b: []const u32, max: usize) usize {
    const n = @min(@min(a.len, b.len), max);
    if (a.ptr == b.ptr) return n;
    const W = 8;
    const V = @Vector(W, u32);
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        const va: V = a[i..][0..W].*;
        const vb: V = b[i..][0..W].*;
        const diff = va != vb;
        if (@reduce(.Or, diff)) return i + std.simd.firstTrue(diff).?;
    }
    while (i < n) : (i += 1) {
        if (a[i] != b[i]) return i;
    }
    return n;
}

/// What respelling asks of a tokenizer: which ids are specials, and the bytes a run of ids decodes to.
pub const Speller = struct {
    ctx: *const anyopaque,
    is_special: *const fn (ctx: *const anyopaque, id: u32) bool,
    /// The bytes `ids` decode to, appended to `out`. Token by token: two sequences decode to the bytes of the first
    /// then those of the second.
    decode: *const fn (ctx: *const anyopaque, a: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void,
    /// Optional non-zero token IDs treated as hard specials in addition to `is_special`
    /// (e.g. model media placeholder/delimiter IDs on vocabularies without `added_ids`).
    extra_specials: [16]u32 = @splat(0),

    /// True when `id` is a hard special token (either via `is_special` or a non-zero entry in `extra_specials`).
    pub fn isSpecial(self: Speller, id: u32) bool {
        if (id != 0) {
            for (self.extra_specials) |x| {
                if (x == id) return true;
            }
        }
        return self.is_special(self.ctx, id);
    }

    /// Returns a copy of `base` that also treats every non-zero, deduplicated ID in `extras` as a hard
    /// special, unioned onto any IDs `base` already carries.
    pub fn withExtraSpecials(base: Speller, extras: []const u32) Speller {
        var out = base;
        for (extras) |id| {
            if (id == 0) continue;
            var seen = false;
            var free: ?usize = null;
            for (&out.extra_specials, 0..) |*slot, i| {
                if (slot.* == id) {
                    seen = true;
                    break;
                }
                if (slot.* == 0 and free == null) free = i;
            }
            if (seen) continue;
            if (free) |i| out.extra_specials[i] = id;
        }
        return out;
    }
};

/// How far a prompt follows a stored token record once its text is read by bytes: `record` tokens matched, the
/// `prompt` tokens that match them, and whether any run was spelled differently.
pub const Respelled = struct { record: usize = 0, prompt: usize = 0, changed: bool = false };

/// How far a prompt follows a stored token record across text runs and opaque media spans.
pub const RespelledSegmented = struct {
    record: usize = 0,
    prompt: usize = 0,
    changed: bool = false,
    matched_spans: usize = 0,

    pub fn base(self: RespelledSegmented) Respelled {
        return .{ .record = self.record, .prompt = self.prompt, .changed = self.changed };
    }
};

/// Reusable scratch buffers across candidates in `respellMatchSegmented`: avoids per-candidate byte buffer churn
/// and double-buffers relocated media span starts so a later losing candidate never clobbers the running winner.
pub const RespellScratch = struct {
    pub const inline_span_cap: usize = 8;

    left: std.ArrayList(u8) = .empty,
    right: std.ArrayList(u8) = .empty,
    cand_inline: [inline_span_cap]usize = undefined,
    best_inline: [inline_span_cap]usize = undefined,
    cand_heap: std.ArrayList(usize) = .empty,
    best_heap: std.ArrayList(usize) = .empty,
    cand_on_heap: bool = false,
    best_on_heap: bool = false,

    pub fn deinit(self: *RespellScratch, a: std.mem.Allocator) void {
        self.left.deinit(a);
        self.right.deinit(a);
        self.cand_heap.deinit(a);
        self.best_heap.deinit(a);
    }

    pub fn prepareCand(self: *RespellScratch, a: std.mem.Allocator, span_count: usize) ![]usize {
        if (span_count <= inline_span_cap) {
            self.cand_on_heap = false;
            return self.cand_inline[0..span_count];
        }
        try self.cand_heap.resize(a, span_count);
        self.cand_on_heap = true;
        return self.cand_heap.items[0..span_count];
    }

    pub fn candStarts(self: *const RespellScratch, matched_spans: usize) []const usize {
        if (self.cand_on_heap) return self.cand_heap.items[0..matched_spans];
        return self.cand_inline[0..matched_spans];
    }

    pub fn commitBest(self: *RespellScratch, a: std.mem.Allocator, matched_spans: usize) !void {
        const src = self.candStarts(matched_spans);
        if (matched_spans <= inline_span_cap) {
            self.best_on_heap = false;
            @memcpy(self.best_inline[0..matched_spans], src);
        } else {
            try self.best_heap.resize(a, matched_spans);
            self.best_on_heap = true;
            @memcpy(self.best_heap.items[0..matched_spans], src);
        }
    }

    pub fn bestStarts(self: *const RespellScratch, matched_spans: usize) []const usize {
        if (self.best_on_heap) return self.best_heap.items[0..matched_spans];
        return self.best_inline[0..matched_spans];
    }
};

/// Result of splicing a respelled prompt along with its relocated media spans.
pub const RespelledWithSpans = struct {
    tokens: []u32,
    spans: []MediaSpan,

    pub fn deinit(self: RespelledWithSpans, a: std.mem.Allocator) void {
        a.free(self.tokens);
        if (self.spans.len > 0) a.free(self.spans);
    }
};

/// Tokens decoded at a time as two runs are compared: another conversation's record parts within a few bytes.
const respell_step: usize = 16;

const RunEnd = struct { x: usize, y: usize };

/// Whether the text runs starting at `x` and `y` (up to each side's next special or end) decode to the same bytes,
/// read a step at a time on whichever side is behind, so two runs cost the bytes they share and no more.
/// Returns the matched run lengths on each side, or null if they differ.
fn sameTextRun(a: std.mem.Allocator, sp: Speller, x: []const u32, y: []const u32, left: *std.ArrayList(u8), right: *std.ArrayList(u8)) !?RunEnd {
    left.clearRetainingCapacity();
    right.clearRetainingCapacity();
    var xi: usize = 0;
    var yi: usize = 0;
    var x_done = false;
    var y_done = false;
    var same: usize = 0;
    while (!x_done or !y_done) {
        if (!x_done and (left.items.len <= right.items.len or y_done)) {
            const cap = @min(xi + respell_step, x.len);
            var end = xi;
            while (end < cap and !sp.isSpecial(x[end])) end += 1;
            if (end > xi) try sp.decode(sp.ctx, a, x[xi..end], left);
            xi = end;
            if (end < cap or xi == x.len) x_done = true;
        } else {
            const cap = @min(yi + respell_step, y.len);
            var end = yi;
            while (end < cap and !sp.isSpecial(y[end])) end += 1;
            if (end > yi) try sp.decode(sp.ctx, a, y[yi..end], right);
            yi = end;
            if (end < cap or yi == y.len) y_done = true;
        }
        const both = @min(left.items.len, right.items.len);
        if (!std.mem.eql(u8, left.items[same..both], right.items[same..both])) return null;
        same = both;
        // A side that hit a special or ended cannot catch up with bytes the other already holds.
        if (x_done and right.items.len > left.items.len) return null;
        if (y_done and left.items.len > right.items.len) return null;
    }
    if (left.items.len != right.items.len) return null;
    return .{ .x = xi, .y = yi };
}

/// Segment-aware respell match of `prompt[0..p_cap]` against `record[0..r_cap]`, treating each span in
/// `prompt_spans` (`[span.start .. span.start + span.len)`) as an opaque token-exact media atom and matching
/// text segments between spans by bytes via `sameTextRun`. Relocated start offsets of matched spans are written
/// into `scratch`'s candidate buffer (`scratch.candStarts(got.matched_spans)`).
pub fn respellMatchSegmented(
    a: std.mem.Allocator,
    prompt: []const u32,
    p_cap_in: usize,
    record: []const u32,
    r_cap_in: usize,
    prompt_spans: []const MediaSpan,
    sp: Speller,
    scratch: *RespellScratch,
) !RespelledSegmented {
    const p_cap = @min(p_cap_in, prompt.len);
    const r_cap = @min(r_cap_in, record.len);

    // Validate spans are sorted, non-overlapping, and in bounds of `prompt`.
    for (prompt_spans, 0..) |sp_item, idx| {
        if (sp_item.start > prompt.len or sp_item.len > prompt.len - sp_item.start) return .{};
        if (idx > 0) {
            const prev = prompt_spans[idx - 1];
            if (sp_item.start < prev.start + prev.len) return .{};
        }
    }

    const cand_starts = try scratch.prepareCand(a, prompt_spans.len);
    var got: RespelledSegmented = .{};
    var safe_got: ?RespelledSegmented = null;
    var s_idx: usize = 0;

    while (true) {
        // Check caps BEFORE entering a media span so a span sitting at `p_cap` is never crossed.
        if (got.prompt >= p_cap or got.record >= r_cap) return safe_got orelse got;

        if (s_idx < prompt_spans.len and got.prompt == prompt_spans[s_idx].start) {
            const span = prompt_spans[s_idx];
            // Stop before legacy/unknown-length spans or any span not fully within both caps.
            if (span.len == 0 or span.len > p_cap - span.start) return safe_got orelse got;
            if (span.len > r_cap - got.record) return safe_got orelse got;
            const p_atom = prompt[span.start .. span.start + span.len];
            const r_atom = record[got.record .. got.record + span.len];
            if (!std.mem.eql(u32, p_atom, r_atom)) return safe_got orelse got;

            // Partial-run guard: never slice mid-placeholder-run if `record` continues with the same
            // special placeholder token while `prompt` moves on, hits `p_cap`, or fails to finish
            // the run with a matching adjacent media span.
            const r_next = got.record + span.len;
            const p_next = span.start + span.len;
            const record_continues_run = r_next < record.len and record[r_next] == p_atom[p_atom.len - 1] and sp.isSpecial(record[r_next]);
            if (record_continues_run) {
                const next_adjacent = s_idx + 1 < prompt_spans.len and prompt_spans[s_idx + 1].start == p_next;
                if (p_next >= p_cap or prompt[p_next] != record[r_next] or !next_adjacent) {
                    return safe_got orelse got;
                }
                if (safe_got == null) safe_got = got;
            } else {
                safe_got = null;
            }

            cand_starts[s_idx] = got.record;
            got.prompt += span.len;
            got.record += span.len;
            s_idx += 1;
            got.matched_spans = s_idx;
            continue;
        }

        const seg_end = if (s_idx < prompt_spans.len) @min(p_cap, prompt_spans[s_idx].start) else p_cap;
        const shared = commonPrefixLen(
            prompt[got.prompt..seg_end],
            record[got.record..r_cap],
            @min(seg_end - got.prompt, r_cap - got.record),
        );
        got.prompt += shared;
        got.record += shared;
        if (got.prompt == p_cap or got.record == r_cap) return got;
        if (got.prompt == seg_end) continue;
        if (sp.isSpecial(prompt[got.prompt]) or sp.isSpecial(record[got.record])) return got;
        // The run's tokens before the stop are equal, so its bytes are: the rest decides.
        const end = (try sameTextRun(a, sp, prompt[got.prompt..seg_end], record[got.record..r_cap], &scratch.left, &scratch.right)) orelse return got;
        got.prompt += end.x;
        got.record += end.y;
        got.changed = true;
    }
}

/// Follows `prompt` along `record`, an entry's own tokens. Where the two stop agreeing token for token, the rest of
/// the run of text (to the next special, or the sequence's end) is decoded on both sides: equal bytes are the same
/// text spelled with other tokens (a model writes `.` then two newlines where the tokenizer merges them), and the
/// match goes on past the run. A special is only ever matched as a token.
pub fn respellMatch(a: std.mem.Allocator, prompt: []const u32, record: []const u32, sp: Speller) !Respelled {
    var scratch: RespellScratch = .{};
    defer scratch.deinit(a);
    const got = try respellMatchSegmented(a, prompt, prompt.len, record, record.len, &.{}, sp, &scratch);
    return got.base();
}

/// `prompt` with what it shares with `record` spelled as the record spells it (`respellMatch`'s `m`): the record's
/// tokens, then the prompt's own from where the match ends. Caller owns the result.
pub fn respelled(a: std.mem.Allocator, prompt: []const u32, record: []const u32, m: Respelled) ![]u32 {
    const out = try a.alloc(u32, m.record + (prompt.len - m.prompt));
    @memcpy(out[0..m.record], record[0..m.record]);
    @memcpy(out[m.record..], prompt[m.prompt..]);
    return out;
}

/// Splices full `prompt` against `record` using `m` (`record[0..m.record] ++ prompt[m.prompt..]`) and relocates
/// `old_spans` into the spliced token coordinates: matched spans (`j < m.matched_spans`) take `matched_starts[j]`,
/// and tail spans (`j >= m.matched_spans`) shift by `old_spans[j].start - m.prompt + m.record`.
/// Caller owns both `tokens` and `spans` (`spans` is empty `&.{}` when `old_spans.len == 0`).
pub fn respelledWithSpans(
    a: std.mem.Allocator,
    prompt: []const u32,
    record: []const u32,
    m: RespelledSegmented,
    old_spans: []const MediaSpan,
    matched_starts: []const usize,
) !RespelledWithSpans {
    std.debug.assert(m.matched_spans <= old_spans.len);
    std.debug.assert(matched_starts.len >= m.matched_spans);
    const tokens = try respelled(a, prompt, record, m.base());
    errdefer a.free(tokens);
    if (old_spans.len == 0) return .{ .tokens = tokens, .spans = &.{} };
    const spans = try a.alloc(MediaSpan, old_spans.len);
    for (old_spans, 0..) |span, j| {
        const new_start = if (j < m.matched_spans)
            matched_starts[j]
        else blk: {
            std.debug.assert(span.start >= m.prompt);
            break :blk span.start - m.prompt + m.record;
        };
        spans[j] = .{
            .start = new_start,
            .len = span.len,
            .key = span.key,
        };
    }
    return .{ .tokens = tokens, .spans = spans };
}

/// The lookup's running winner: the candidate with the highest EFFECTIVE restorable length, the
/// longer raw match breaking a tie, the earlier entry breaking a full one.
pub const BestMatch = struct {
    idx: ?usize = null,
    shared: usize = 0,
    effective: usize = 0,

    pub fn offer(self: *BestMatch, idx: usize, effective: usize, shared: usize) void {
        if (effective > self.effective or (effective == self.effective and shared > self.shared)) {
            self.effective = effective;
            self.shared = shared;
            self.idx = idx;
        }
    }
};

/// SLRU victim selection: probationary entries (an entry `E.protected` unset, `hit_count == 0` for a stub
/// that lacks the flag, or all entries when `E` lacks both) are evicted LRU-first while protected entries
/// stay within the protected budget (75% of eligible entries, at least 1 when `eligible >= 2`). Once
/// protected exceeds its cap or no probationary entry remains, the oldest protected entry is evicted.
/// Ties break to the earlier index.
inline fn entryProtected(comptime E: type, e: *const E) bool {
    if (comptime @hasField(E, "protected")) return e.protected;
    return if (comptime @hasField(E, "hit_count")) e.hit_count > 0 else false;
}

inline fn slruPickVictim(
    n_eligible: usize,
    n_prot: usize,
    prob_best: ?usize,
    prot_best: ?usize,
) ?usize {
    if (n_eligible == 0) return null;
    if (prob_best) |pb| {
        const prot_cap: usize = if (n_eligible <= 1) 0 else @max(@as(usize, 1), (n_eligible * 3) / 4);
        if (n_prot <= prot_cap or prot_best == null) return pb;
    }
    return prot_best orelse prob_best;
}

/// SLRU eviction candidate index, skipping the entry whose `last_used` equals `protect`.
/// Scan-resistant: reused entries (`protected`, or `hit_count > 0` for a stub without the flag) sit in the
/// protected tier (up to 75% of eligible entries) so one-shot scan bursts evict their own probationary
/// entries rather than active sessions.
/// Checked-out entries own their buffers and are never candidates.
pub fn lruIndexExcluding(comptime E: type, entries: []const E, protect: ?u64, incoming_key: ?u64) ?usize {
    _ = incoming_key;
    var n_eligible: usize = 0;
    var n_prot: usize = 0;
    var prob_best: ?usize = null;
    var prob_used: u64 = std.math.maxInt(u64);
    var prot_best: ?usize = null;
    var prot_used: u64 = std.math.maxInt(u64);
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        if (protect) |p| if (e.last_used == p) continue;
        n_eligible += 1;
        if (entryProtected(E, e)) {
            n_prot += 1;
            if (prot_best == null or e.last_used < prot_used) {
                prot_used = e.last_used;
                prot_best = i;
            }
        } else {
            if (prob_best == null or e.last_used < prob_used) {
                prob_used = e.last_used;
                prob_best = i;
            }
        }
    }
    return slruPickVictim(n_eligible, n_prot, prob_best, prot_best);
}

/// SLRU eviction candidate index, skipping any entry whose immutable non-zero `id` is in `protect_ids`.
/// Checked-out entries are never candidates.
pub fn lruIndexExcludingIds(comptime E: type, entries: []const E, protect_ids: []const u64, incoming_key: ?u64) ?usize {
    _ = incoming_key;
    var n_eligible: usize = 0;
    var n_prot: usize = 0;
    var prob_best: ?usize = null;
    var prob_used: u64 = std.math.maxInt(u64);
    var prot_best: ?usize = null;
    var prot_used: u64 = std.math.maxInt(u64);
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        if (e.id != 0 and std.mem.indexOfScalar(u64, protect_ids, e.id) != null) continue;
        n_eligible += 1;
        if (entryProtected(E, e)) {
            n_prot += 1;
            if (prot_best == null or e.last_used < prot_used) {
                prot_used = e.last_used;
                prot_best = i;
            }
        } else {
            if (prob_best == null or e.last_used < prob_used) {
                prob_used = e.last_used;
                prob_best = i;
            }
        }
    }
    return slruPickVictim(n_eligible, n_prot, prob_best, prot_best);
}

/// Which of two entries tied on `last_used` is the newest.
pub const NewestTie = enum { first, last };

/// The most recently used entry (`last_used` is a strictly increasing counter, so a tie only
/// arises in a hand-built list).
pub fn newestIndex(comptime E: type, entries: []const E, tie: NewestTie) ?usize {
    if (entries.len == 0) return null;
    var best: usize = 0;
    for (entries[1..], 1..) |*e, i| {
        const newer = switch (tie) {
            .first => e.last_used > entries[best].last_used,
            .last => e.last_used >= entries[best].last_used,
        };
        if (newer) best = i;
    }
    return best;
}

/// Smallest eviction whose live/billed ratio is meaningful.
pub const SHARED_RATIO_MIN_BYTES: u64 = 1 << 20;

/// An eviction returning less than 1/Nth of what the entry was billed gave the allocator
/// nothing (refcount-shared with a live cache). A ratio, not a floor: a small exclusive
/// entry also returns little.
pub const SHARED_RETURN_DIVISOR: u64 = 4;

/// Did an eviction that was billed `billed` bytes hand back so little that the next one would too?
pub fn evictionWasShared(billed: u64, freed_live: u64) bool {
    return billed >= SHARED_RATIO_MIN_BYTES and freed_live * SHARED_RETURN_DIVISOR < billed;
}

/// A restore is a lien on the whole entry: `KVCache.restore` shares the entire allocation
/// and `truncate` frees nothing, so a slot that matched 11 tokens of a 524k entry held all
/// 11.5 GB and the admission pass could not touch it. A restore may not pin an entry that
/// hands back less than 1/`RESTORE_PIN_RATIO` of what it pins; small entries never reach the test.
pub const RESTORE_PIN_MIN_BYTES: u64 = 1 << 30;
pub const RESTORE_PIN_RATIO: usize = 64;

/// Would restoring `shared` rows from this entry be a lien rather than a hit?
pub fn restoreWouldPinEntry(kv_bytes: u64, min_bytes: u64, entry_tokens: usize, shared: usize) bool {
    if (kv_bytes < min_bytes) return false;
    if (shared == 0) return true;
    return entry_tokens > shared *| RESTORE_PIN_RATIO;
}

/// One media block of a prompt: where its placeholder rows start, its token span length,
/// and a key over that block and every block before it (pixels, dims, kind, rows, token_len, and block order).
pub const MediaSpan = struct {
    /// Start token index in the prompt (inclusive).
    start: usize,
    /// Token span length in the prompt: `[start .. start + len)` is an opaque media atom.
    /// 0 = legacy/unknown-length span (synthetic tests constructing `.{ .start = s, .key = k }`).
    len: usize = 0,
    /// Chained content key over blocks `0..=k` (pixels, dims, kind, rows, token_len, and block order).
    key: u64,
};

/// The key of a whole media chain: its last block's (0 = no media).
pub fn chainKey(chain: []const MediaSpan) u64 {
    return if (chain.len == 0) 0 else chain[chain.len - 1].key;
}

/// Maximum leading tokens an entry keyed `(entry_key, entry_start)` may share with a request
/// keyed `(req_key, req_start, req_chain)`, or null when nothing is provably shared.
///
/// Single owner of the media-sharing rule across RAM lookup/admission, SSD lookup/commit/donors,
/// and checkpoint inheritance:
/// - Both text-only (`0` and `0`): unbounded (`std.math.maxInt(usize)`).
/// - Equal non-zero keys: unbounded unless both starts are non-null and disagree, in which case
///   it falls through to the pre-media boundary (preserves legacy `null` `req_start` callers while
///   blocking shifted content-addressed keys).
/// - Prefix-`k` match (`entry_key == req_chain[k].key`, `k < req_chain.len - 1`): `req_chain[k + 1].start`
///   when `req_key != 0`, `eff_req_start == req_chain[0].start`, and `entry_start == null or entry_start.? == eff_req_start`.
/// - Otherwise: null if either media side lacks a known start, else `@min` of whichever starts are non-null.
pub fn mediaShareLimit(
    entry_key: u64,
    entry_start: ?usize,
    req_key: u64,
    req_start: ?usize,
    req_chain: []const MediaSpan,
) ?usize {
    if (entry_key == 0 and req_key == 0) return std.math.maxInt(usize);
    const eff_req_start: ?usize = req_start orelse if (req_key != 0 and req_chain.len > 0) req_chain[0].start else null;
    const starts_agree = entry_start == null or eff_req_start == null or entry_start.? == eff_req_start.?;
    if (entry_key == req_key and starts_agree) return std.math.maxInt(usize);
    if (entry_key != 0 and req_key != 0 and req_chain.len > 1 and starts_agree and eff_req_start.? == req_chain[0].start) {
        for (req_chain[0 .. req_chain.len - 1], req_chain[1..]) |span, next| {
            if (span.key == entry_key) return next.start;
        }
    }
    if ((entry_key != 0 and entry_start == null) or (req_key != 0 and eff_req_start == null)) return null;
    if (entry_start) |es| {
        return if (eff_req_start) |rs| @min(es, rs) else es;
    }
    return eff_req_start;
}

/// Rows an entry keyed `entry_key` may share with a request under a different
/// key. Thin delegate over `mediaShareLimit`; prefer `mediaShareLimit` directly when both keys are known.
pub fn crossKeyBoundary(entry_key: u64, entry_start: ?usize, request_start: ?usize, chain: []const MediaSpan) ?usize {
    const req_key: u64 = if (entry_key == 0) 1 else if (request_start != null) (if (entry_key == 1) 2 else 1) else 0;
    return mediaShareLimit(entry_key, entry_start, req_key, request_start, chain);
}

/// What a disk record claims about media: the chain's last covered key and the first placeholder,
/// in the tier's own width. `.{}` is a record with no media row.
pub const MediaStamp = struct {
    key: u64 = 0,
    start: ?u32 = null,

    pub fn of(vision_key: u64, media_start: ?usize) MediaStamp {
        const ms = media_start orelse return .{ .key = vision_key };
        // A boundary the tier's width cannot hold keeps the key and drops the boundary, which is
        // the shape `diskTextLen` persists nothing for. Stamping the text key instead would hand
        // a text prompt rows that only these pixels explain.
        const narrowed = std.math.cast(u32, ms) orelse return .{ .key = vision_key };
        return .{ .key = vision_key, .start = narrowed };
    }
};

/// The media identity a record covering `covered_len` of `chain`'s prompt may claim: the chain
/// truncated to the blocks whose placeholder rows are inside it. A record must never claim a block
/// it does not hold -- overclaiming is safe (an equal-key request is clamped by `kv_len`, a
/// differing one falls back to the pre-media text) but it costs the reuse of the blocks it does
/// hold. A record with no media row at all claims nothing, so a text request can share it whole.
pub fn truncatedMediaKey(
    chain: []const MediaSpan,
    vision_key: u64,
    media_start: ?usize,
    covered_len: usize,
) MediaStamp {
    const ms = media_start orelse return MediaStamp.of(vision_key, null);
    if (ms >= covered_len) return .{};
    if (chain.len == 0) return MediaStamp.of(vision_key, ms);
    var last: u64 = 0;
    for (chain) |span| {
        if (span.start >= covered_len) break;
        last = span.key;
    }
    return if (last == 0) .{} else MediaStamp.of(last, ms);
}

const testing = std.testing;

const CheckpointStub = struct { pos: usize };

test "ssm retention: the span-preserving thin keeps both ends and spreads the survivors" {
    // Drop-oldest survivors covered only the last `max * stride` tokens (#330).
    const t = std.testing;
    var positions: [94]usize = undefined;
    for (&positions, 0..) |*p, i| p.* = (i + 1) * 4096;
    var n: usize = positions.len;
    while (n > 16) {
        const drop = positionDropIndexUsize(positions[0..n], .min_span_recency);
        try t.expect(drop != 0);
        try t.expect(drop + 1 != n);
        var k = drop;
        while (k + 1 < n) : (k += 1) positions[k] = positions[k + 1];
        n -= 1;
    }
    try t.expectEqual(@as(usize, 16), n);
    try t.expectEqual(@as(usize, 4096), positions[0]);
    try t.expectEqual(@as(usize, 94 * 4096), positions[n - 1]);
    // Spread, but not evenly: the newest quarter stays at capture density.
    const ideal = (positions[n - 1] - positions[0]) / (n - 1);
    var i: usize = 1;
    while (i < n) : (i += 1) try t.expect(positions[i] - positions[i - 1] <= 2 * ideal);
    try t.expectEqual(@as(usize, 4096), positions[n - 1] - positions[n - 2]);
    try t.expectEqual(@as(usize, 4096), positions[n - 2] - positions[n - 3]);
    try t.expect(positions[1] - positions[0] > 4 * 4096);
    try t.expectEqual(@as(usize, 0), positionDropIndexUsize(positions[0..2], .min_span_recency));
    try t.expectEqual(@as(usize, 0), positionDropIndexUsize(positions[0..1], .min_span_recency));
    const clustered = [_]u32{ 0, 1000, 1010, 2000 };
    try t.expectEqual(@as(usize, 2), positionDropIndex(&clustered, .min_span_recency));

    // Every other arch keeps the previous policy of its own site: `.oldest` (prefill capture,
    // disk tier) and `.min_span` (hot-cache sites, no recency quarter).
    try t.expectEqual(@as(usize, 0), positionDropIndex(&clustered, .oldest));
    try t.expectEqual(@as(usize, 0), positionDropIndexUsize(positions[0..n], .oldest));
    {
        // 12 entries; the tightest pair is inside the newest quarter (starts at 9).
        var pos12: [12]usize = .{ 0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 9010, 10_000 };
        try t.expectEqual(@as(usize, 10), positionDropIndexUsize(&pos12, .min_span));
        try t.expect(positionDropIndexUsize(&pos12, .min_span_recency) < 9);
        try t.expectEqual(
            positionDropIndexUsize(pos12[0..7], .min_span),
            positionDropIndexUsize(pos12[0..7], .min_span_recency),
        );
    }
}

test "drop index: the recorded position lists drop the same index through every wrapper" {
    const recorded = [_][]const usize{
        &.{ 4096, 8192, 8200, 16384 },
        &.{ 100, 200, 300, 400, 500, 600, 700, 800, 810, 1000 },
        &.{ 0, 512, 1024, 1030, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120 },
    };
    const expect_oldest = [_]usize{ 0, 0, 0 };
    const expect_min_span = [_]usize{ 1, 7, 3 };
    for (recorded, 0..) |positions, r| {
        var wide: [12]u32 = undefined;
        var cps: [12]CheckpointStub = undefined;
        for (positions, 0..) |p, i| {
            wide[i] = @intCast(p);
            cps[i] = .{ .pos = p };
        }
        const n = positions.len;
        try testing.expectEqual(expect_oldest[r], positionDropIndexUsize(positions, .oldest));
        try testing.expectEqual(expect_min_span[r], positionDropIndexUsize(positions, .min_span));
        try testing.expectEqual(expect_min_span[r], positionDropIndex(wide[0..n], .min_span));
        try testing.expectEqual(expect_min_span[r], checkpointDropIndex(CheckpointStub, cps[0..n], .min_span, null));
    }
}

test "drop index: a protected position is never dropped, and the oldest goes when it is the only interior one" {
    const cps = [_]CheckpointStub{ .{ .pos = 100 }, .{ .pos = 110 }, .{ .pos = 5000 } };
    try testing.expectEqual(@as(usize, 1), checkpointDropIndex(CheckpointStub, &cps, .min_span, null));
    try testing.expectEqual(@as(usize, 0), checkpointDropIndex(CheckpointStub, &cps, .min_span, 1));
    const four = [_]CheckpointStub{ .{ .pos = 100 }, .{ .pos = 110 }, .{ .pos = 120 }, .{ .pos = 5000 } };
    try testing.expectEqual(@as(usize, 1), checkpointDropIndex(CheckpointStub, &four, .min_span, null));
    try testing.expectEqual(@as(usize, 2), checkpointDropIndex(CheckpointStub, &four, .min_span, 1));
}

test "spec adopt plan: skip, KV-only, head and the pre-v5 decline" {
    const A = SpecAdopt;
    try testing.expectEqual(A{ .kv_only = 21 }, specAdoptPlan(10, 40, 31, false, false));
    try testing.expectEqual(@as(A, .skip), specAdoptPlan(40, 40, 31, false, false));
    try testing.expectEqual(@as(A, .skip), specAdoptPlan(0, 20, 31, false, false));
    try testing.expectEqual(A{ .kv_only = 31 }, specAdoptPlan(0, 31, 31, false, false));
    try testing.expectEqual(A{ .head = 21 }, specAdoptPlan(10, 40, 31, true, true));
    try testing.expectEqual(@as(A, .decline_head_no_history), specAdoptPlan(10, 40, 31, true, false));
    try testing.expectEqual(@as(A, .skip), specAdoptPlan(40, 40, 31, true, false));
}

test "ring marks sit at the message starts a prefill forwards, thinned to RING_MARKS_MAX keeping the first and the last" {
    const im: u32 = 7;
    const backoff: usize = 30;
    var prompt: [2000]u32 = @splat(1);
    for ([_]usize{ 0, 40, 300, 500, 900, 1100, 1300, 1985 }) |p| prompt[p] = im;
    var buf: [RING_MARKS_MAX]usize = undefined;
    // Under the restore floor and inside the prompt end's own reach are skipped.
    try testing.expectEqualSlices(usize, &.{ 300, 500, 900, 1300 }, ringMarkPositions(&prompt, 0, im, backoff, &buf));
    // A restored prefix is already in the cache: only the tail past it is marked.
    try testing.expectEqualSlices(usize, &.{ 900, 1100, 1300 }, ringMarkPositions(&prompt, 500, im, backoff, &buf));
    try testing.expectEqual(@as(usize, 0), ringMarkPositions(&prompt, 0, 99, backoff, &buf).len);
    try testing.expectEqual(@as(usize, 0), ringMarkPositions(prompt[0..60], 0, im, backoff, &buf).len);
}

test "shed survivor bytes: the span-preserving shed prices what a trim keeps" {
    const positions = [_]usize{ 1000, 2000, 2010, 3000, 4000 };
    const bytes = [_]u64{ 10, 10, 10, 10, 10 };
    try testing.expectEqual(@as(?u64, 50), shedSurvivorBytes(&positions, &bytes, 50, .min_span));
    try testing.expectEqual(@as(?u64, 40), shedSurvivorBytes(&positions, &bytes, 45, .min_span));
    try testing.expectEqual(@as(?u64, 10), shedSurvivorBytes(&positions, &bytes, 10, .min_span));
    try testing.expectEqual(@as(?u64, null), shedSurvivorBytes(&positions, &bytes, 9, .min_span));
    var many: [SHED_SIM_MAX + 1]usize = undefined;
    var cost: [SHED_SIM_MAX + 1]u64 = @splat(1);
    for (&many, 0..) |*p, i| p.* = (i + 1) * 100;
    try testing.expectEqual(@as(?u64, null), shedSurvivorBytes(&many, &cost, 10, .min_span));
}

test "best match: the effective length decides, the raw match breaks a tie, the earlier entry a full one" {
    var best: BestMatch = .{};
    best.offer(0, 0, 0);
    try testing.expectEqual(@as(?usize, null), best.idx);
    best.offer(1, 100, 120);
    best.offer(2, 100, 110);
    try testing.expectEqual(@as(?usize, 1), best.idx);
    best.offer(3, 100, 130);
    try testing.expectEqual(@as(?usize, 3), best.idx);
    best.offer(4, 100, 130);
    try testing.expectEqual(@as(?usize, 3), best.idx);
    best.offer(5, 101, 101);
    try testing.expectEqual(@as(?usize, 5), best.idx);
    try testing.expectEqual(@as(usize, 101), best.shared);
}

test "common prefix: capped at the shorter side" {
    try testing.expectEqual(@as(usize, 3), commonPrefixLen(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 9 }, 4));
    try testing.expectEqual(@as(usize, 2), commonPrefixLen(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 4 }, 2));
    try testing.expectEqual(@as(usize, 0), commonPrefixLen(&.{5}, &.{6}, 1));
}

test "common prefix: bit-exact scalar parity across lengths, asymmetry, lane offsets, and extreme u32 values" {
    const Scalar = struct {
        fn ref(a: []const u32, b: []const u32, max: usize) usize {
            const n = @min(@min(a.len, b.len), max);
            for (a[0..n], b[0..n], 0..) |x, y, i| {
                if (x != y) return i;
            }
            return n;
        }
    };

    const max_len: usize = 1025;
    var buf_a: [max_len]u32 = undefined;
    var buf_b: [max_len]u32 = undefined;
    const extremes = [_]u32{ 0, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, 0xFFFF_FFFF };
    for (0..max_len) |i| {
        const v: u32 = if (i % 13 == 0) extremes[(i / 13) % extremes.len] else @truncate((i *% 2654435761) ^ 0x5A5A_A5A5);
        buf_a[i] = v;
        buf_b[i] = v;
    }

    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 1025 };
    for (lengths) |len| {
        const a = buf_a[0..len];
        const b = buf_b[0..len];

        // Full match (distinct buffers and aliased slices) and various `max` caps.
        try testing.expectEqual(Scalar.ref(a, b, len), commonPrefixLen(a, b, len));
        try testing.expectEqual(Scalar.ref(a, a, len), commonPrefixLen(a, a, len));
        for ([_]usize{ 0, 1, 3, 7, 8, 9, len / 2, len -| 1, len, len + 17 }) |cap| {
            try testing.expectEqual(Scalar.ref(a, b, cap), commonPrefixLen(a, b, cap));
            try testing.expectEqual(Scalar.ref(a, a, cap), commonPrefixLen(a, a, cap));
        }

        // Immediate mismatch at index 0.
        if (len > 0) {
            buf_b[0] ^= 1;
            try testing.expectEqual(@as(usize, 0), commonPrefixLen(a, b, len));
            try testing.expectEqual(Scalar.ref(a, b, len), commonPrefixLen(a, b, len));
            buf_b[0] ^= 1;
        }

        // Mismatch at every position for lengths <= 64; for 1025 check every lane offset 0..7 in
        // the first chunk, a middle chunk, the last full chunk, and the scalar tail.
        if (len <= 64) {
            for (0..len) |pos| {
                buf_b[pos] ^= 1;
                try testing.expectEqual(Scalar.ref(a, b, len), commonPrefixLen(a, b, len));
                if (pos > 0) {
                    try testing.expectEqual(Scalar.ref(a, b, pos), commonPrefixLen(a, b, pos));
                }
                buf_b[pos] ^= 1;
            }
        } else {
            const chunks = [_]usize{ 0, 512, 1016 };
            for (chunks) |base| {
                for (0..8) |lane| {
                    const pos = base + lane;
                    buf_b[pos] ^= 0x8000_0000;
                    try testing.expectEqual(Scalar.ref(a, b, len), commonPrefixLen(a, b, len));
                    try testing.expectEqual(Scalar.ref(a, b, pos), commonPrefixLen(a, b, pos));
                    try testing.expectEqual(Scalar.ref(a, b, pos + 1), commonPrefixLen(a, b, pos + 1));
                    buf_b[pos] ^= 0x8000_0000;
                }
            }
            // Scalar tail of length 1025 (index 1024).
            buf_b[1024] ^= 1;
            try testing.expectEqual(Scalar.ref(a, b, len), commonPrefixLen(a, b, len));
            buf_b[1024] ^= 1;
        }
    }

    // Asymmetric lengths (a.len < b.len, a.len > b.len, one empty).
    const asym_pairs = [_][2]usize{
        .{ 0, 0 },  .{ 0, 1 },   .{ 1, 0 },   .{ 0, 17 },    .{ 17, 0 },
        .{ 3, 19 }, .{ 19, 3 },  .{ 7, 8 },   .{ 8, 7 },     .{ 8, 33 },
        .{ 33, 8 }, .{ 16, 65 }, .{ 65, 16 }, .{ 31, 1025 }, .{ 1025, 31 },
    };
    for (asym_pairs) |pair| {
        const a = buf_a[0..pair[0]];
        const b = buf_b[0..pair[1]];
        const lim = @max(pair[0], pair[1]) + 5;
        try testing.expectEqual(Scalar.ref(a, b, lim), commonPrefixLen(a, b, lim));
        const shorter = @min(pair[0], pair[1]);
        if (shorter > 0) {
            for ([_]usize{ 0, shorter / 2, shorter - 1 }) |pos| {
                buf_b[pos] ^= 1;
                try testing.expectEqual(Scalar.ref(a, b, lim), commonPrefixLen(a, b, lim));
                buf_b[pos] ^= 1;
            }
        }
    }

    // Extreme u32 boundary values at every vector lane (0..7) and in the scalar tail (8..10).
    const boundary_pairs = [_][2]u32{
        .{ 0, 1 },
        .{ 0, 0x8000_0000 },
        .{ 0, 0xFFFF_FFFF },
        .{ 0x7FFF_FFFF, 0x8000_0000 },
        .{ 0x7FFF_FFFF, 0xFFFF_FFFF },
        .{ 0x8000_0000, 0xFFFF_FFFF },
    };
    var ext_a: [11]u32 = undefined;
    var ext_b: [11]u32 = undefined;
    for (boundary_pairs) |bp| {
        @memset(&ext_a, bp[0]);
        @memset(&ext_b, bp[0]);
        try testing.expectEqual(ext_a.len, commonPrefixLen(&ext_a, &ext_b, ext_a.len));
        for (0..ext_a.len) |pos| {
            ext_b[pos] = bp[1];
            try testing.expectEqual(pos, commonPrefixLen(&ext_a, &ext_b, ext_a.len));
            try testing.expectEqual(Scalar.ref(&ext_a, &ext_b, ext_a.len), commonPrefixLen(&ext_a, &ext_b, ext_a.len));
            ext_b[pos] = bp[0];
        }
    }
}

const EntryStub = struct { checkout: ?usize = null, cache_key: u64 = 0, last_used: u64 };

test "eviction order: SLRU evicts oldest probationary first, protects hit-promoted entries up to cap, and ignores cache_key max_cnt" {
    const SlruStub = struct { cache_key: u64 = 0, last_used: u64 = 0, hit_count: u32 = 0, checkout: ?u8 = null, id: u64 = 0 };
    const key_a: u64 = 0xa;
    const key_b: u64 = 0xb;
    // Active shared-key entries (key_b, hit_count > 0) must NOT be evicted ahead of cold 1-shot (key_a, hit_count == 0).
    var entries = [_]SlruStub{
        .{ .cache_key = key_a, .last_used = 10, .hit_count = 0, .id = 1 }, // cold 1-shot, newer last_used
        .{ .cache_key = key_b, .last_used = 2, .hit_count = 2, .id = 2 }, // hot protected
        .{ .cache_key = key_b, .last_used = 3, .hit_count = 1, .id = 3 }, // hot protected
        .{ .cache_key = key_b, .last_used = 4, .hit_count = 3, .id = 4 }, // hot protected
    };
    // 3 protected <= prot_cap (4*3/4 = 3), 1 probationary -> probationary entry 0 goes first!
    try testing.expectEqual(@as(?usize, 0), lruIndexExcluding(SlruStub, &entries, null, key_b));
    try testing.expectEqual(@as(?usize, 0), lruIndexExcluding(SlruStub, &entries, null, null));
    // Protect entry 0 by last_used: all remaining eligible are protected -> oldest protected (idx 1) goes.
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(SlruStub, &entries, 10, key_b));
    // Check out entry 0 and 1: oldest remaining protected (idx 2) goes.
    entries[0].checkout = 1;
    entries[1].checkout = 7;
    try testing.expectEqual(@as(?usize, 2), lruIndexExcluding(SlruStub, &entries, null, key_b));
    entries[0].checkout = null;
    entries[1].checkout = null;
    // When all entries are checked out, no victim exists.
    for (&entries) |*e| e.checkout = 1;
    try testing.expectEqual(@as(?usize, null), lruIndexExcluding(SlruStub, &entries, null, null));
}

test "eviction order: plain entries without hit_count follow global LRU with earlier-index tie break" {
    var entries = [_]EntryStub{
        .{ .cache_key = 1, .last_used = 9 },
        .{ .cache_key = 2, .last_used = 5 },
        .{ .cache_key = 1, .last_used = 8 },
        .{ .cache_key = 2, .last_used = 7 },
    };
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(EntryStub, &entries, null, null));
    entries[3].last_used = 5;
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(EntryStub, &entries, null, null));
}

test "newest entry: a tie goes to the side the caller names" {
    const entries = [_]EntryStub{ .{ .last_used = 3 }, .{ .last_used = 9 }, .{ .last_used = 9 }, .{ .last_used = 4 } };
    try testing.expectEqual(@as(?usize, 1), newestIndex(EntryStub, &entries, .first));
    try testing.expectEqual(@as(?usize, 2), newestIndex(EntryStub, &entries, .last));
    try testing.expectEqual(@as(?usize, null), newestIndex(EntryStub, entries[0..0], .first));
}

test "admission: an eviction that handed back under a quarter of its bill stops the pass, small ones never judge" {
    try testing.expect(evictionWasShared(8 << 20, (2 << 20) - 1));
    try testing.expect(!evictionWasShared(8 << 20, 2 << 20));
    try testing.expect(!evictionWasShared((1 << 20) - 1, 0));
}

test "restore pin: only a large entry whose share is a sliver of it is a lien" {
    try testing.expect(!restoreWouldPinEntry(RESTORE_PIN_MIN_BYTES - 1, RESTORE_PIN_MIN_BYTES, 1 << 20, 1));
    try testing.expect(restoreWouldPinEntry(RESTORE_PIN_MIN_BYTES, RESTORE_PIN_MIN_BYTES, 1 << 20, 0));
    try testing.expect(restoreWouldPinEntry(RESTORE_PIN_MIN_BYTES, RESTORE_PIN_MIN_BYTES, 6500, 100));
    try testing.expect(!restoreWouldPinEntry(RESTORE_PIN_MIN_BYTES, RESTORE_PIN_MIN_BYTES, 6400, 100));
}

test "lruIndexExcludingIds protects every listed entry id regardless of last_used bumps" {
    const IdStub = struct { id: u64, cache_key: u64 = 0, last_used: u64, checkout: ?u8 = null };
    const entries = [_]IdStub{
        .{ .id = 10, .last_used = 100 }, // bumped last_used
        .{ .id = 20, .last_used = 2 },
        .{ .id = 30, .last_used = 3 },
    };
    try testing.expectEqual(@as(?usize, 2), lruIndexExcludingIds(IdStub, &entries, &.{ 10, 20 }, null));
    try testing.expectEqual(@as(?usize, null), lruIndexExcludingIds(IdStub, &entries, &.{ 10, 20, 30 }, null));
}

test "lruIndexExcluding: SLRU scan-burst hit-rate parity (4 active shared-key sessions survive 20-req 1-shot bursts)" {
    const t = std.testing;
    const SimEntry = struct { id: u64, cache_key: u64 = 0, last_used: u64 = 0, hit_count: u32 = 0, checkout: ?u8 = null };
    const cap: usize = 16;
    var cache: std.ArrayList(SimEntry) = .empty;
    defer cache.deinit(t.allocator);

    var clock: u64 = 0;
    var active_hits: usize = 0;
    var active_lookups: usize = 0;
    var next_oneshot: u64 = 1000;

    // Warm 4 active sessions sharing one system-prompt cache_key (2 turns each so they promote to protected).
    for (0..2) |_| {
        for (1..5) |sid| {
            clock += 1;
            var found = false;
            for (cache.items) |*e| {
                if (e.id == sid) {
                    e.last_used = clock;
                    e.hit_count += 1;
                    found = true;
                    break;
                }
            }
            if (!found) try cache.append(t.allocator, .{ .id = sid, .cache_key = 0xAA, .last_used = clock, .hit_count = 0 });
        }
    }

    // Interleave 20-request 1-shot scan bursts between rounds of the 4 active sessions.
    for (0..5) |_| {
        for (0..20) |_| {
            clock += 1;
            if (cache.items.len >= cap) {
                const victim = lruIndexExcluding(SimEntry, cache.items, null, 0).?;
                _ = cache.swapRemove(victim);
            }
            next_oneshot += 1;
            try cache.append(t.allocator, .{ .id = next_oneshot, .cache_key = next_oneshot, .last_used = clock, .hit_count = 0 });
        }
        for (1..5) |sid| {
            active_lookups += 1;
            clock += 1;
            var found = false;
            for (cache.items) |*e| {
                if (e.id == sid) {
                    e.last_used = clock;
                    e.hit_count += 1;
                    active_hits += 1;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (cache.items.len >= cap) {
                    const victim = lruIndexExcluding(SimEntry, cache.items, null, 0xAA).?;
                    _ = cache.swapRemove(victim);
                }
                try cache.append(t.allocator, .{ .id = sid, .cache_key = 0xAA, .last_used = clock, .hit_count = 0 });
            }
        }
    }
    // Every single one of the 4 active sessions must survive all five 20-request scan bursts (100% hit rate).
    try t.expectEqual(active_lookups, active_hits);
}

test "lruIndexExcluding: protected-tier cap prevents stale protected entries from starving new sessions" {
    const t = std.testing;
    const Stub = struct { checkout: ?u8 = null, cache_key: u64 = 0, last_used: u64 = 0, hit_count: u32 = 0, id: u64 = 0 };
    // 13 protected + 3 probationary (n_eligible = 16, prot_cap = 12): protected exceeds cap -> oldest protected (idx 0) goes.
    var entries: [16]Stub = undefined;
    for (&entries, 0..) |*e, i| {
        e.* = .{
            .id = i + 1,
            .last_used = i + 1,
            .hit_count = if (i < 13) 5 else 0,
        };
    }
    try t.expectEqual(@as(?usize, 0), lruIndexExcluding(Stub, &entries, null, null));
    try t.expectEqual(@as(?usize, 0), lruIndexExcludingIds(Stub, &entries, &.{}, null));
    // Protecting id 1 skips idx 0: still 12 protected out of 15 eligible (prot_cap = 11) -> idx 1 goes.
    try t.expectEqual(@as(?usize, 1), lruIndexExcludingIds(Stub, &entries, &.{1}, null));
}

const TestWords = struct {
    // Ids 0-9 are specials; 10 + n spells the byte string `words[n]`.
    const words = [_][]const u8{ ".", "\n\n", ".\n\n", "a", "b", "`", "``", "ab", " " };
    fn special(_: *const anyopaque, id: u32) bool {
        return id < 10;
    }
    fn decode(_: *const anyopaque, a: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
        for (ids) |id| try out.appendSlice(a, if (id < 10) "<s>" else words[id - 10]);
    }
    const speller: Speller = .{ .ctx = undefined, .is_special = special, .decode = decode };
};

test "respelling: a reply the model wrote in two tokens where the tokenizer merges them is matched by its bytes, through to the reply's end" {
    const t = std.testing;
    const a = t.allocator;
    // Record: <s> a <s> b . \n\n a (the reply as generated, its end the record's end).
    const record = [_]u32{ 1, 13, 2, 14, 10, 11, 13 };
    // Next prompt: the same turn re-tokenized (`.\n\n` merged), then the end-of-turn special and a new turn.
    const prompt = [_]u32{ 1, 13, 2, 14, 12, 13, 3, 1, 14 };
    try t.expectEqual(@as(usize, 4), commonPrefixLen(&prompt, &record, 7));
    const m = try respellMatch(a, &prompt, &record, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 7, .prompt = 6, .changed = true }, m);
    const out = try respelled(a, &prompt, &record, m);
    defer a.free(out);
    try t.expectEqualSlices(u32, &.{ 1, 13, 2, 14, 10, 11, 13, 3, 1, 14 }, out);
    // The respelled prompt now holds the record token for token.
    try t.expectEqual(record.len, commonPrefixLen(out, &record, record.len));
}

test "respelling: one backtick token against two is the same text; other text, a special and a record cut inside a run stop the match where the tokens do" {
    const t = std.testing;
    const a = t.allocator;
    // `` as one token against two single backticks: the same bytes.
    const ticks = try respellMatch(a, &.{ 1, 13, 16, 14, 2 }, &.{ 1, 13, 15, 15, 14, 2 }, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 6, .prompt = 5, .changed = true }, ticks);
    // Other bytes in the run: the match is the plain token match, nothing changed.
    const other = try respellMatch(a, &.{ 1, 13, 12, 14 }, &.{ 1, 13, 10, 11, 13 }, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 2, .prompt = 2 }, other);
    // A special is matched as a token only: the same bytes behind another special are another text.
    const special = try respellMatch(a, &.{ 1, 13, 2, 12 }, &.{ 1, 13, 3, 10, 11 }, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 2, .prompt = 2 }, special);
    // Two runs respelled, a special between them matched as itself.
    const two = try respellMatch(a, &.{ 1, 12, 2, 16, 3 }, &.{ 1, 10, 11, 2, 15, 15, 3 }, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 7, .prompt = 5, .changed = true }, two);
    // A record that ends inside a run the prompt goes on in says other bytes: no match past the tokens.
    const cut = try respellMatch(a, &.{ 1, 12, 13 }, &.{ 1, 10, 11 }, TestWords.speller);
    try t.expectEqual(Respelled{ .record = 1, .prompt = 1 }, cut);
    // Runs longer than the probe: one respelled at its last token, one that says other text from its start, and one
    // spelled apart inside the probe whose bytes differ only past it.
    var long_p: [43]u32 = @splat(13);
    var long_r: [44]u32 = @splat(13);
    long_p[0] = 1;
    long_r[0] = 1;
    long_p[2] = 12;
    long_r[2] = 10;
    long_r[3] = 11;
    try t.expectEqual(Respelled{ .record = 44, .prompt = 43, .changed = true }, try respellMatch(a, &long_p, &long_r, TestWords.speller));
    long_r[43] = 14;
    try t.expectEqual(Respelled{ .record = 2, .prompt = 2 }, try respellMatch(a, &long_p, &long_r, TestWords.speller));
    long_r[43] = 13;
    long_r[3] = 14;
    try t.expectEqual(Respelled{ .record = 2, .prompt = 2 }, try respellMatch(a, &long_p, &long_r, TestWords.speller));
}

test "respelling: a mismatch at token 0 stops within one step without pre-scanning the run" {
    const t = std.testing;
    const a = t.allocator;
    const Counter = struct {
        special_calls: *usize,
        fn special(ctx: *const anyopaque, id: u32) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            self.special_calls.* += 1;
            return id < 10;
        }
        fn decode(_: *const anyopaque, alloc: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
            for (ids) |id| try out.appendSlice(alloc, if (id < 10) "<s>" else TestWords.words[id - 10]);
        }
    };
    var special_calls: usize = 0;
    const counter = Counter{ .special_calls = &special_calls };
    const sp: Speller = .{ .ctx = &counter, .is_special = Counter.special, .decode = Counter.decode };

    const prompt = try a.alloc(u32, 10_000);
    defer a.free(prompt);
    const record = try a.alloc(u32, 10_000);
    defer a.free(record);
    @memset(prompt, 13); // "a"
    @memset(record, 14); // "b" — diverges at token 0
    const m = try respellMatch(a, prompt, record, sp);
    try t.expectEqual(Respelled{ .record = 0, .prompt = 0, .changed = false }, m);
    try t.expect(special_calls <= 40);

    // Special right on the respell_step boundary (index 16) on both sides matches cleanly.
    var p_bound: [20]u32 = @splat(13);
    var r_bound: [21]u32 = @splat(13);
    p_bound[0] = 12; // ".\n\n"
    r_bound[0] = 10; // "."
    r_bound[1] = 11; // "\n\n"
    p_bound[respell_step] = 1; // special at exact step boundary
    r_bound[respell_step + 1] = 1;
    const mb = try respellMatch(a, &p_bound, &r_bound, TestWords.speller);
    try t.expectEqual(Respelled{ .record = r_bound.len, .prompt = p_bound.len, .changed = true }, mb);
}

test "PrefixCacheState: atomic diskAsk, modelDiskGbOr, and snapshot stay torn-free across threads" {
    const t = std.testing;
    // 1. Sequential round-trip + fallback + wraparound edge cases.
    var st: PrefixCacheState = .{
        .plan = .{
            .disk = .{ .mode = .cap, .bytes = 7 << 30, .source = .model_key },
            .ram = .{ .enabled = true, .bytes = 2 << 30, .source = .server_key },
        },
        .stamped = true,
    };
    // Before any live publish, diskAsk() falls back to load-time plan.disk and modelDiskGbOr falls back to fallback.
    try t.expectEqual(DiskCacheAsk{ .mode = .cap, .bytes = 7 << 30, .source = .model_key }, st.diskAsk());
    try t.expectEqual(@as(?u32, 7), st.modelDiskGbOr(7));
    try t.expectEqual(@as(?u32, null), st.modelDiskGbOr(null));

    // Explicit live null overrides a non-null load-time fallback; explicit 0 and positive caps round-trip cleanly.
    st.setModelDiskGb(null);
    try t.expectEqual(@as(?u32, null), st.modelDiskGbOr(7));
    st.setModelDiskGb(0);
    try t.expectEqual(@as(?u32, 0), st.modelDiskGbOr(7));
    st.setModelDiskGb(12);
    try t.expectEqual(@as(?u32, 12), st.modelDiskGbOr(null));

    // setDiskAsk updates live ask without mutating load-time plan.disk, including across u32 wraparound.
    const next_ask: DiskCacheAsk = .{ .mode = .off, .bytes = 0, .source = .server_key };
    st.setDiskAsk(next_ask);
    try t.expectEqual(next_ask, st.diskAsk());
    try t.expectEqual(@as(u64, 7 << 30), st.plan.disk.bytes);
    st.disk_seq = std.math.maxInt(u32) - 1;
    const wrapped_ask: DiskCacheAsk = .{ .mode = .cap, .bytes = 9 << 30, .source = .flag };
    st.setDiskAsk(wrapped_ask);
    try t.expectEqual(@as(u32, 2), st.disk_seq);
    try t.expectEqual(wrapped_ask, st.diskAsk());

    // Snapshot captures live atomic fields into a clean standalone copy.
    st.setDiskDeclined(true);
    st.setResolvedRamBytes(1 << 30);
    st.setRamActive(true);
    const snap = st.snapshot();
    try t.expectEqual(wrapped_ask, snap.diskAsk());
    try t.expectEqual(@as(?u32, 12), snap.modelDiskGbOr(null));
    try t.expect(snap.diskDeclined());
    try t.expect(snap.hasResolvedRamBytes());
    try t.expectEqual(@as(u64, 1 << 30), snap.resolvedRamBytes());
    try t.expect(snap.isRamActive());

    // 2. Concurrent multi-thread stress: distinct (mode, bytes, source) tuples must never tear.
    const asks = [_]DiskCacheAsk{
        .{ .mode = .auto, .bytes = DEFAULT_DISK_CAP, .source = .default },
        .{ .mode = .off, .bytes = 0, .source = .model_key },
        .{ .mode = .cap, .bytes = 0x1234_5678_9abc_def0, .source = .flag },
        .{ .mode = .cap, .bytes = 5 << 30, .source = .server_key },
    };
    const overrides = [_]?u32{ null, 0, 4, 500 };

    var shared: PrefixCacheState = .{ .stamped = true };
    var started = std.atomic.Value(u32).init(0);
    var stop = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u32).init(0);

    const Writer = struct {
        fn run(s: *PrefixCacheState, ready: *std.atomic.Value(u32), done: *const std.atomic.Value(bool), seed: usize) void {
            _ = ready.fetchAdd(1, .release);
            var i: usize = seed;
            while (!done.load(.acquire)) : (i +%= 1) {
                s.setDiskAsk(asks[i % asks.len]);
                s.setModelDiskGb(overrides[i % overrides.len]);
                s.setDiskDeclined((i & 1) == 0);
                s.setResolvedRamBytes(@as(u64, @intCast((i % 8) + 1)) << 20);
                s.setRamActive((i & 2) != 0);
            }
        }
    };
    const Reader = struct {
        fn validAsk(a: DiskCacheAsk) bool {
            for (asks) |want| {
                if (a.mode == want.mode and a.bytes == want.bytes and a.source == want.source) return true;
            }
            return false;
        }
        fn validOverride(v: ?u32) bool {
            for (overrides) |want| if (v == want) return true;
            return false;
        }
        fn run(s: *const PrefixCacheState, bad: *std.atomic.Value(u32)) void {
            for (0..20_000) |_| {
                if (!validAsk(s.diskAsk())) _ = bad.fetchAdd(1, .monotonic);
                if (!validOverride(s.modelDiskGbOr(null))) _ = bad.fetchAdd(1, .monotonic);
                const snap_i = s.snapshot();
                if (!validAsk(snap_i.diskAsk())) _ = bad.fetchAdd(1, .monotonic);
                if (!validOverride(snap_i.modelDiskGbOr(null))) _ = bad.fetchAdd(1, .monotonic);
            }
        }
    };

    const w1 = try std.Thread.spawn(.{}, Writer.run, .{ &shared, &started, &stop, 0 });
    const w2 = try std.Thread.spawn(.{}, Writer.run, .{ &shared, &started, &stop, 2 });
    while (started.load(.acquire) < 2) std.atomic.spinLoopHint();
    const r1 = try std.Thread.spawn(.{}, Reader.run, .{ &shared, &torn });
    const r2 = try std.Thread.spawn(.{}, Reader.run, .{ &shared, &torn });
    r1.join();
    r2.join();
    stop.store(true, .release);
    w1.join();
    w2.join();
    try t.expectEqual(@as(u32, 0), torn.load(.acquire));
}

// ── Lazy / on-eviction SSD persistence policy ──

/// Environment variable that forces eager write-through to the SSD prefix tier even when RAM caching is active.
pub const DISK_WRITE_THROUGH_ENV = "SUSHI_PREFIX_DISK_WRITE_THROUGH";

/// Parses a boolean-style env value (`"1"`, `"true"`, `"yes"`, `"on"`, case-insensitive -> true; else false).
pub fn parseWriteThroughEnv(val: ?[]const u8) bool {
    const raw = val orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return false;
    return std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on");
}

/// Reads `SUSHI_PREFIX_DISK_WRITE_THROUGH` from the process environment.
pub fn diskWriteThroughEnv() bool {
    const raw: ?[]const u8 = if (std.c.getenv(DISK_WRITE_THROUGH_ENV)) |v| std.mem.span(v) else null;
    return parseWriteThroughEnv(raw);
}

/// True when RAM-backed prefix entries should persist lazily to SSD (on RAM eviction, trim, idle timeout,
/// model unload, or graceful shutdown) instead of writing every intermediate turn eagerly on `flushPendingDisk`.
/// Disabled when:
/// - no SSD tier is attached (`!has_disk`),
/// - RAM prefix cache is disabled (`!ram_enabled`, e.g. `--prefix-cache-mem 0`, SSD-only write-through),
/// - SSD-first mode is active (`ssd_first`, which manages its own held-points and idle-spill lifecycle), or
/// - write-through was explicitly requested (`write_through`, e.g. `SUSHI_PREFIX_DISK_WRITE_THROUGH=1`).
pub fn lazyDiskPersistActive(has_disk: bool, ram_enabled: bool, ssd_first: bool, write_through: bool) bool {
    return has_disk and ram_enabled and !ssd_first and !write_through;
}

/// True when a RAM entry about to be evicted, trimmed, or declined should spill its dirty state to SSD first.
pub fn shouldSpillDirtyOnEvict(
    lazy_active: bool,
    disk_dirty: bool,
    checked_out: bool,
    tokens_len: usize,
    min_persist_tokens: usize,
) bool {
    return lazy_active and disk_dirty and !checked_out and tokens_len >= min_persist_tokens;
}

/// Whether an SSD-first RAM entry at `last_used` is eligible for idle SSD spill and eviction
/// outside the active `session_floor` (`keep_from` = `last_used` of the `session_floor`-th newest
/// entry). Entries at or above `keep_from` belong to active concurrent sessions kept resident in
/// RAM and must not be eagerly re-spilled on unrelated turns.
pub fn idleSpillEligible(last_used: u64, keep_from: u64, checked_out: bool, vision_key: u64) bool {
    return last_used < keep_from and !checked_out and vision_key == 0;
}

/// Tracks parent SSD entries (other than the committing entry) that hold an off-grid restore point
/// strictly below the commit's `top` extended by the committing tokens. Any higher non-extended held
/// point on that same parent entry is a superseded reply tip from a forked turn (e.g. stripped
/// thinking or regenerate) and can be pruned unwritten instead of flushing to SSD.
pub const ForkedHeldParents = struct {
    pub const Entry = struct { id: u64, min_ext_pos: u32 };

    buf: [16]Entry = undefined,
    len: usize = 0,

    pub fn record(self: *ForkedHeldParents, parent_id: u64, ext_pos: u32) void {
        for (self.buf[0..self.len]) |*e| {
            if (e.id == parent_id) {
                e.min_ext_pos = @min(e.min_ext_pos, ext_pos);
                return;
            }
        }
        if (self.len < self.buf.len) {
            self.buf[self.len] = .{ .id = parent_id, .min_ext_pos = ext_pos };
            self.len += 1;
        }
    }

    pub fn isSupersededTip(self: *const ForkedHeldParents, entry_id: u64, pos: u32) bool {
        for (self.buf[0..self.len]) |e| {
            if (e.id == entry_id and pos > e.min_ext_pos) return true;
        }
        return false;
    }
};

/// Whether `commit_tokens` genuinely diverged from `entry_tokens` before held point `pos` (given
/// media-sharing cap `share`), as opposed to being a shorter non-diverged prefix of `entry_tokens`.
pub fn heldTipDiverged(entry_tokens: []const u32, commit_tokens: []const u32, pos: u32, share: u32) bool {
    const common_limit = @min(@min(@as(usize, pos), entry_tokens.len), commit_tokens.len);
    if (common_limit > share) return true;
    if (!std.mem.eql(u32, entry_tokens[0..common_limit], commit_tokens[0..common_limit])) return true;
    if (commit_tokens.len >= pos and pos > share) return true;
    return false;
}

/// Whether a RAM entry's checkpoint at `pos` should be retained when keeping the newest `newest`
/// live checkpoints plus any live checkpoint past `text_len`. `live_after` is the number of live
/// checkpoints strictly after this index in the ascending list.
pub fn keepNewestCheckpointEntry(released: bool, pos: usize, text_len: usize, live_after: usize, newest: usize) bool {
    if (released) return false;
    return live_after < newest or pos > text_len;
}

/// Collects indices of non-checked-out entries with `disk_dirty == true` into `out` sorted in ascending
/// `last_used` order (oldest first, MRU last), so flushing them to SSD preserves RAM LRU order and keeps
/// the newest conversations safest under a tight SSD byte cap.
pub fn selectDirtyFlushOrder(comptime E: type, entries: []const E, out: []usize) usize {
    var n: usize = 0;
    for (entries, 0..) |*e, i| {
        const is_dirty = if (comptime @hasDecl(E, "isDiskDirty")) e.isDiskDirty() else e.disk_dirty;
        if (!is_dirty or e.checkout != null) continue;
        if (n >= out.len) break;
        out[n] = i;
        n += 1;
    }
    const Ctx = struct { items: []const E };
    std.sort.insertion(usize, out[0..n], Ctx{ .items = entries }, struct {
        fn lt(ctx: Ctx, a: usize, b: usize) bool {
            return ctx.items[a].last_used < ctx.items[b].last_used;
        }
    }.lt);
    return n;
}

test "prefix policy: parseWriteThroughEnv and lazyDiskPersistActive gate all modes" {
    const t = std.testing;
    try t.expect(!parseWriteThroughEnv(null));
    try t.expect(!parseWriteThroughEnv(""));
    try t.expect(!parseWriteThroughEnv("0"));
    try t.expect(!parseWriteThroughEnv("false"));
    try t.expect(!parseWriteThroughEnv("no"));
    try t.expect(!parseWriteThroughEnv("off"));
    for ([_][]const u8{ "1", "true", "TRUE", "True", "yes", "YES", "on", "ON", " 1 \n" }) |v| {
        try t.expect(parseWriteThroughEnv(v));
    }

    // Active only for RAM + SSD, non-SSD-first, non-write-through.
    try t.expect(lazyDiskPersistActive(true, true, false, false));
    // Disabled when SSD tier is absent.
    try t.expect(!lazyDiskPersistActive(false, true, false, false));
    // Disabled when RAM cache is off (prefix_cache_mem_gb == 0): SSD is sole tier -> write-through.
    try t.expect(!lazyDiskPersistActive(true, false, false, false));
    // Disabled under SSD-first (manages held points & idle spill directly).
    try t.expect(!lazyDiskPersistActive(true, true, true, false));
    // Disabled when SUSHI_PREFIX_DISK_WRITE_THROUGH=1 forces eager write-through.
    try t.expect(!lazyDiskPersistActive(true, true, false, true));

    // Eviction spill predicate.
    try t.expect(shouldSpillDirtyOnEvict(true, true, false, 512, 256));
    try t.expect(!shouldSpillDirtyOnEvict(false, true, false, 512, 256));
    try t.expect(!shouldSpillDirtyOnEvict(true, false, false, 512, 256));
    try t.expect(!shouldSpillDirtyOnEvict(true, true, true, 512, 256));
    try t.expect(!shouldSpillDirtyOnEvict(true, true, false, 128, 256));
}

test "prefix policy: lazy SSD lifecycle produces 0 writes while hot, spills bit-exact on eviction, writes through when ram_cap==0, and flushes dirty entries on shutdown" {
    const t = std.testing;
    const a = t.allocator;

    const MockEntry = struct {
        key: u64,
        cache_key: u64 = 0,
        tokens: []u32,
        payload: []u8,
        last_used: u64,
        disk_dirty: bool = false,
        checkout: ?usize = null,
    };
    const DiskRec = struct {
        key: u64,
        tokens: []u32,
        payload: []u8,
    };

    const Harness = struct {
        ram: std.ArrayList(MockEntry) = .empty,
        disk: std.ArrayList(DiskRec) = .empty,
        ram_cap: usize,
        write_through: bool = false,
        counter: u64 = 0,
        ssd_writes: usize = 0,
        min_persist: usize = 256,

        fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            for (self.ram.items) |e| {
                alloc.free(e.tokens);
                alloc.free(e.payload);
            }
            self.ram.deinit(alloc);
            for (self.disk.items) |d| {
                alloc.free(d.tokens);
                alloc.free(d.payload);
            }
            self.disk.deinit(alloc);
        }

        fn lazyActive(self: *const @This()) bool {
            return lazyDiskPersistActive(true, self.ram_cap > 0, false, self.write_through);
        }

        fn writeDisk(self: *@This(), alloc: std.mem.Allocator, key: u64, tokens: []const u32, payload: []const u8) !void {
            if (tokens.len < self.min_persist) return;
            self.ssd_writes += 1;
            for (self.disk.items) |*d| {
                if (d.key == key) {
                    alloc.free(d.tokens);
                    alloc.free(d.payload);
                    d.tokens = try alloc.dupe(u32, tokens);
                    d.payload = try alloc.dupe(u8, payload);
                    return;
                }
            }
            try self.disk.append(alloc, .{
                .key = key,
                .tokens = try alloc.dupe(u32, tokens),
                .payload = try alloc.dupe(u8, payload),
            });
        }

        fn commit(self: *@This(), alloc: std.mem.Allocator, key: u64, tokens: []const u32, payload: []const u8) !void {
            self.counter += 1;
            const lazy = self.lazyActive();
            if (self.ram_cap == 0) {
                try self.writeDisk(alloc, key, tokens, payload);
                return;
            }
            for (self.ram.items) |*e| {
                if (e.key == key and e.tokens.len <= tokens.len and std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                    alloc.free(e.tokens);
                    alloc.free(e.payload);
                    e.tokens = try alloc.dupe(u32, tokens);
                    e.payload = try alloc.dupe(u8, payload);
                    e.last_used = self.counter;
                    e.disk_dirty = lazy and tokens.len >= self.min_persist;
                    if (!lazy) try self.writeDisk(alloc, key, tokens, payload);
                    return;
                }
            }
            if (self.ram.items.len >= self.ram_cap) {
                const lru_idx = lruIndexExcluding(MockEntry, self.ram.items, null, null).?;
                const evicted = self.ram.swapRemove(lru_idx);
                if (shouldSpillDirtyOnEvict(lazy, evicted.disk_dirty, evicted.checkout != null, evicted.tokens.len, self.min_persist)) {
                    try self.writeDisk(alloc, evicted.key, evicted.tokens, evicted.payload);
                }
                alloc.free(evicted.tokens);
                alloc.free(evicted.payload);
            }
            try self.ram.append(alloc, .{
                .key = key,
                .tokens = try alloc.dupe(u32, tokens),
                .payload = try alloc.dupe(u8, payload),
                .last_used = self.counter,
                .disk_dirty = lazy and tokens.len >= self.min_persist,
            });
            if (!lazy) try self.writeDisk(alloc, key, tokens, payload);
        }

        fn flushShutdown(self: *@This(), alloc: std.mem.Allocator) !usize {
            var order_buf: [16]usize = undefined;
            const n = selectDirtyFlushOrder(MockEntry, self.ram.items, &order_buf);
            var flushed: usize = 0;
            for (order_buf[0..n]) |idx| {
                const e = &self.ram.items[idx];
                if (e.tokens.len >= self.min_persist) {
                    try self.writeDisk(alloc, e.key, e.tokens, e.payload);
                    flushed += 1;
                }
                e.disk_dirty = false;
            }
            return flushed;
        }

        fn restoreDisk(self: *const @This(), key: u64) ?[]const u8 {
            for (self.disk.items) |d| if (d.key == key) return d.payload;
            return null;
        }
    };

    var toks_a: [1024]u32 = undefined;
    var toks_b: [1024]u32 = undefined;
    var toks_c: [1024]u32 = undefined;
    for (0..1024) |i| {
        toks_a[i] = @intCast(100 + i);
        toks_b[i] = @intCast(2000 + i);
        toks_c[i] = @intCast(4000 + i);
    }

    // (1) Repeated turns extending the same prefix in RAM produce 0 redundant SSD writes while hot.
    var h: Harness = .{ .ram_cap = 2 };
    defer h.deinit(a);
    try h.commit(a, 1, toks_a[0..300], "convA-turn1");
    try h.commit(a, 1, toks_a[0..500], "convA-turn2");
    try h.commit(a, 1, toks_a[0..800], "convA-turn3");
    try h.commit(a, 2, toks_b[0..400], "convB-turn1");
    try h.commit(a, 2, toks_b[0..700], "convB-turn2");
    try t.expectEqual(@as(usize, 0), h.ssd_writes);
    try t.expectEqual(@as(usize, 0), h.disk.items.len);

    // (2) RAM eviction spills dirty LRU entry (convA at its latest turn3!) cleanly to SSD and restores bit-exact.
    try h.commit(a, 3, toks_c[0..350], "convC-turn1");
    try t.expectEqual(@as(usize, 1), h.ssd_writes);
    try t.expectEqualStrings("convA-turn3", h.restoreDisk(1).?);
    try t.expect(h.restoreDisk(2) == null);
    try t.expect(h.restoreDisk(3) == null);

    // (4) Shutdown flush persists remaining dirty hot entries in ascending last_used order (convB then convC).
    const flushed = try h.flushShutdown(a);
    try t.expectEqual(@as(usize, 2), flushed);
    try t.expectEqual(@as(usize, 3), h.ssd_writes);
    try t.expectEqualStrings("convB-turn2", h.restoreDisk(2).?);
    try t.expectEqualStrings("convC-turn1", h.restoreDisk(3).?);
    try t.expectEqual(@as(u64, 2), h.disk.items[1].key);
    try t.expectEqual(@as(u64, 3), h.disk.items[2].key);
    // Second shutdown flush is a no-op (entries are now clean).
    try t.expectEqual(@as(usize, 0), try h.flushShutdown(a));

    // (3) ram_cap == 0 still writes through immediately to SSD.
    var h_ssd_only: Harness = .{ .ram_cap = 0 };
    defer h_ssd_only.deinit(a);
    try h_ssd_only.commit(a, 1, toks_a[0..300], "ssd-only-turn1");
    try t.expectEqual(@as(usize, 1), h_ssd_only.ssd_writes);
    try t.expectEqualStrings("ssd-only-turn1", h_ssd_only.restoreDisk(1).?);
}

test "mediaShareLimit: single-source rules for equal keys, shifted starts, prefix-k chains, and null starts" {
    const t = std.testing;
    const max_u = std.math.maxInt(usize);
    const chain = [_]MediaSpan{
        .{ .start = 10, .len = 4, .key = 0xA1 },
        .{ .start = 24, .len = 4, .key = 0xB2 },
    };

    // Text-only pair: unbounded.
    try t.expectEqual(@as(?usize, max_u), mediaShareLimit(0, null, 0, null, &.{}));

    // Equal non-zero keys: unbounded when starts agree or either is legacy null; blocked when known starts disagree.
    try t.expectEqual(@as(?usize, max_u), mediaShareLimit(0xA1, 10, 0xA1, 10, &chain));
    try t.expectEqual(@as(?usize, max_u), mediaShareLimit(0xA1, 10, 0xA1, null, &.{}));
    try t.expectEqual(@as(?usize, max_u), mediaShareLimit(0xA1, null, 0xA1, 10, &chain));
    try t.expectEqual(@as(?usize, max_u), mediaShareLimit(0xA1, null, 0xA1, null, &.{}));
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xA1, 10, 0xA1, 14, &chain));
    try t.expectEqual(@as(?usize, 8), mediaShareLimit(0xA1, 14, 0xA1, 8, &chain));

    // Prefix-k match: shares up to chain[k + 1].start when starts agree (or either is null); blocked on start mismatch.
    try t.expectEqual(@as(?usize, 24), mediaShareLimit(0xA1, 10, 0xB2, 10, &chain));
    try t.expectEqual(@as(?usize, 24), mediaShareLimit(0xA1, null, 0xB2, 10, &chain));
    try t.expectEqual(@as(?usize, 24), mediaShareLimit(0xA1, 10, 0xB2, null, &chain));
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xA1, 10, 0xB2, 12, &chain));

    // Unrelated non-zero keys: null if either side lacks a known start, else min(starts).
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xC3, 10, 0xB2, 15, &chain));
    try t.expectEqual(@as(?usize, 12), mediaShareLimit(0xC3, 18, 0xB2, 12, &chain));
    try t.expectEqual(@as(?usize, null), mediaShareLimit(0xC3, null, 0xB2, 15, &chain));
    try t.expectEqual(@as(?usize, null), mediaShareLimit(0xC3, 10, 0xB2, null, &.{}));

    // Text entry vs media request, and media entry vs text request.
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0, null, 0xA1, 10, &chain));
    try t.expectEqual(@as(?usize, null), mediaShareLimit(0, null, 0xA1, null, &.{}));
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xA1, 10, 0, null, &.{}));
    try t.expectEqual(@as(?usize, null), mediaShareLimit(0xA1, null, 0, null, &.{}));

    // crossKeyBoundary delegate agrees and rejects null start on media entry.
    try t.expectEqual(@as(?usize, 24), crossKeyBoundary(0xA1, 10, 10, &chain));
    try t.expectEqual(@as(?usize, 10), crossKeyBoundary(0xA1, 10, 12, &chain));
    try t.expectEqual(@as(?usize, null), crossKeyBoundary(0xC3, null, 15, &chain));
    try t.expectEqual(@as(?usize, 10), crossKeyBoundary(0, null, 10, &chain));
}

test "Speller.withExtraSpecials treats non-zero extras as hard specials and ignores zero slots" {
    const t = std.testing;
    const a = t.allocator;
    // Base speller where id 0 is NOT special (verifies zero slots in `extras` are ignored).
    const NoZeroSpecial = struct {
        fn special(_: *const anyopaque, id: u32) bool {
            return id == 1;
        }
        fn decode(_: *const anyopaque, alloc: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
            for (ids) |id| try out.appendSlice(alloc, if (id < 10) "<s>" else TestWords.words[id - 10]);
        }
        const speller: Speller = .{ .ctx = undefined, .is_special = special, .decode = decode };
    };

    const base = NoZeroSpecial.speller;
    try t.expect(!base.isSpecial(0));
    try t.expect(base.isSpecial(1));
    try t.expect(!base.isSpecial(13));
    // Without extra specials, "ab" (17) respells against "a" (13), "b" (14).
    const plain = try respellMatch(a, &.{ 1, 17 }, &.{ 1, 13, 14 }, base);
    try t.expectEqual(Respelled{ .record = 3, .prompt = 2, .changed = true }, plain);

    // Mark id 13 ("a") as an extra special; zero slots remain non-special.
    const wrapped = base.withExtraSpecials(&.{ 13, 0, 15, 0 });
    try t.expect(!wrapped.isSpecial(0));
    try t.expect(wrapped.isSpecial(1));
    try t.expect(wrapped.isSpecial(13));
    try t.expect(!wrapped.isSpecial(14));
    try t.expect(wrapped.isSpecial(15));
    // Respell must stop before 13 because it is now a hard special on the record side.
    const blocked = try respellMatch(a, &.{ 1, 17 }, &.{ 1, 13, 14 }, wrapped);
    try t.expectEqual(Respelled{ .record = 1, .prompt = 1, .changed = false }, blocked);
}

test "Speller.withExtraSpecials unions chained calls without dropping IDs or duplicating entries" {
    const t = std.testing;
    const None = struct {
        fn special(_: *const anyopaque, _: u32) bool {
            return false;
        }
        fn decode(_: *const anyopaque, _: std.mem.Allocator, _: []const u32, _: *std.ArrayList(u8)) anyerror!void {}
    };
    const base: Speller = .{ .ctx = undefined, .is_special = None.special, .decode = None.decode };

    const first = base.withExtraSpecials(&.{ 100, 0, 101 });
    try t.expectEqualSlices(u32, &.{ 100, 101, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, &first.extra_specials);
    try t.expect(first.isSpecial(100));
    try t.expect(first.isSpecial(101));
    try t.expect(!first.isSpecial(0));

    // The second call unions 102/103 and repeats 101/100; no earlier ID is dropped and no duplicate takes a slot.
    const second = first.withExtraSpecials(&.{ 101, 102, 100, 103 });
    try t.expectEqualSlices(u32, &.{ 100, 101, 102, 103, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, &second.extra_specials);
    try t.expect(second.isSpecial(100) and second.isSpecial(101) and second.isSpecial(102) and second.isSpecial(103));

    // >8 distinct IDs (12) all fit without silently dropping delimiter IDs, and all 16 widened slots hold distinct IDs.
    const twelve = base.withExtraSpecials(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 });
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 0, 0 }, &twelve.extra_specials);
    for (1..13) |id| try t.expect(twelve.isSpecial(@intCast(id)));
    try t.expect(!twelve.isSpecial(13));

    const full = twelve.withExtraSpecials(&.{ 12, 13, 14, 15, 16 });
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }, &full.extra_specials);
    try t.expect(full.isSpecial(16));
}

test "respellMatchSegmented & respelledWithSpans: text-only, #640 pre-image cap, single/multi-image, partial-run guard, legacy len=0, double-buffer, and >8 heap fallback" {
    const t = std.testing;
    const a = t.allocator;
    const P: u32 = 9; // special placeholder token (< 10 in TestWords)

    // (1) Text-only matches respellMatch identically.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const record = [_]u32{ 1, 13, 10, 11, 14 };
        const prompt = [_]u32{ 1, 13, 12, 14, 2 };
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, record.len, &.{}, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 5, .prompt = 4, .changed = true, .matched_spans = 0 }, m);
    }

    // (2) p_cap == chain[0].start (#640 path): checks p_cap BEFORE span check, never crosses p_cap even when
    //     record also happens to hold matching placeholder tokens right at the boundary.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const record = [_]u32{ 1, 10, 11, 13, P, P, 14 };
        const prompt = [_]u32{ 1, 12, 13, P, P, 14, 2 };
        const spans = [_]MediaSpan{.{ .start = 3, .len = 2, .key = 0xA1 }};
        const m = try respellMatchSegmented(a, &prompt, spans[0].start, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 4, .prompt = 3, .changed = true, .matched_spans = 0 }, m);
        try scratch.commitBest(a, m.matched_spans);
        const out = try respelledWithSpans(a, &prompt, &record, m, &spans, scratch.bestStarts(m.matched_spans));
        defer out.deinit(a);
        try t.expectEqualSlices(u32, &.{ 1, 10, 11, 13, P, P, 14, 2 }, out.tokens);
        try t.expectEqual(@as(usize, 4), out.spans[0].start);
        try t.expectEqual(@as(usize, 2), out.spans[0].len);
        try t.expectEqual(@as(u64, 0xA1), out.spans[0].key);
    }

    // (3) Multi-image: crosses image 1 (with both pre-image and post-image text respell) and stops at p_cap == image 2.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        // record: <s> . \n\n P P ` ` a
        const record = [_]u32{ 1, 10, 11, P, P, 15, 15, 13 };
        // prompt: <s> .\n\n P P `` a P P b
        const prompt = [_]u32{ 1, 12, P, P, 16, 13, P, P, 14 };
        const spans = [_]MediaSpan{
            .{ .start = 2, .len = 2, .key = 0xA1 },
            .{ .start = 6, .len = 2, .key = 0xB2 },
        };
        const m = try respellMatchSegmented(a, &prompt, spans[1].start, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 8, .prompt = 6, .changed = true, .matched_spans = 1 }, m);
        try t.expectEqualSlices(usize, &.{3}, scratch.candStarts(m.matched_spans));
        try scratch.commitBest(a, m.matched_spans);
        const out = try respelledWithSpans(a, &prompt, &record, m, &spans, scratch.bestStarts(m.matched_spans));
        defer out.deinit(a);
        try t.expectEqualSlices(u32, &.{ 1, 10, 11, P, P, 15, 15, 13, P, P, 14 }, out.tokens);
        // Span 0 relocated via best_starts[0] = 3; span 1 relocated via tail shift 6 - 6 + 8 = 8.
        try t.expectEqual(@as(usize, 3), out.spans[0].start);
        try t.expectEqual(@as(usize, 8), out.spans[1].start);
        try t.expectEqualSlices(u32, &.{ P, P }, out.tokens[out.spans[0].start .. out.spans[0].start + out.spans[0].len]);
        try t.expectEqualSlices(u32, &.{ P, P }, out.tokens[out.spans[1].start .. out.spans[1].start + out.spans[1].len]);
    }

    // (4) Partial-run guard: never slices mid-placeholder-run when `record` continues with `P` while `prompt` moves on or ends.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const record = [_]u32{ 1, 10, 11, P, P, P, 13 };
        const prompt_more = [_]u32{ 1, 12, P, P, 13 };
        const spans_more = [_]MediaSpan{.{ .start = 2, .len = 2, .key = 0xA1 }};
        const m_more = try respellMatchSegmented(a, &prompt_more, prompt_more.len, &record, record.len, &spans_more, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 3, .prompt = 2, .changed = true, .matched_spans = 0 }, m_more);

        const prompt_end = [_]u32{ 1, 12, P, P };
        const m_end = try respellMatchSegmented(a, &prompt_end, prompt_end.len, &record, record.len, &spans_more, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 3, .prompt = 2, .changed = true, .matched_spans = 0 }, m_end);

        // Two adjacent spans of P in prompt matching record's [P, P, P, P] ARE allowed to match both spans.
        const record_adj = [_]u32{ 1, 10, 11, P, P, P, P, 13 };
        const prompt_adj = [_]u32{ 1, 12, P, P, P, P, 13 };
        const spans_adj = [_]MediaSpan{
            .{ .start = 2, .len = 2, .key = 0xA1 },
            .{ .start = 4, .len = 2, .key = 0xB2 },
        };
        const m_adj = try respellMatchSegmented(a, &prompt_adj, prompt_adj.len, &record_adj, record_adj.len, &spans_adj, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 8, .prompt = 7, .changed = true, .matched_spans = 2 }, m_adj);
        try t.expectEqualSlices(usize, &.{ 3, 5 }, scratch.candStarts(2));
    }

    // (5) Legacy span.len == 0: stops cleanly before span without crossing, and shifts span in respelledWithSpans.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const record = [_]u32{ 1, 10, 11, P, P, 13 };
        const prompt = [_]u32{ 1, 12, P, P, 13 };
        const spans = [_]MediaSpan{.{ .start = 2, .len = 0, .key = 0xA1 }};
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(RespelledSegmented{ .record = 3, .prompt = 2, .changed = true, .matched_spans = 0 }, m);
        const out = try respelledWithSpans(a, &prompt, &record, m, &spans, &.{});
        defer out.deinit(a);
        try t.expectEqual(@as(usize, 3), out.spans[0].start);
    }

    // (6) Malformed spans (unsorted, overlapping, OOB) return empty match safely.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const toks = [_]u32{ 1, 13, P, P, 14, P, P };
        const unsorted = [_]MediaSpan{ .{ .start = 5, .len = 2, .key = 1 }, .{ .start = 2, .len = 2, .key = 2 } };
        const overlap = [_]MediaSpan{ .{ .start = 2, .len = 3, .key = 1 }, .{ .start = 4, .len = 2, .key = 2 } };
        const oob = [_]MediaSpan{.{ .start = 6, .len = 2, .key = 1 }};
        try t.expectEqual(RespelledSegmented{}, try respellMatchSegmented(a, &toks, toks.len, &toks, toks.len, &unsorted, TestWords.speller, &scratch));
        try t.expectEqual(RespelledSegmented{}, try respellMatchSegmented(a, &toks, toks.len, &toks, toks.len, &overlap, TestWords.speller, &scratch));
        try t.expectEqual(RespelledSegmented{}, try respellMatchSegmented(a, &toks, toks.len, &toks, toks.len, &oob, TestWords.speller, &scratch));
    }

    // (7) Double-buffered starts: a later losing candidate that crosses span 0 at a different offset never clobbers the winner.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        // prompt: <s> .\n\n `` P P a b
        const prompt = [_]u32{ 1, 12, 16, P, P, 13, 14 };
        const spans = [_]MediaSpan{.{ .start = 3, .len = 2, .key = 0xA1 }};
        // Winner: splits .\n\n -> . \n\n (+1) and matches through end (span 0 at record offset 4, reaches prompt=7).
        const rec_win = [_]u32{ 1, 10, 11, 16, P, P, 13, 14 };
        // Loser: splits BOTH .\n\n and `` (+2, span 0 at record offset 5) but diverges at 'b' (reaches prompt=6 < 7).
        const rec_lose = [_]u32{ 1, 10, 11, 15, 15, P, P, 13, 13 };

        const m_win = try respellMatchSegmented(a, &prompt, prompt.len, &rec_win, rec_win.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 7), m_win.prompt);
        try t.expectEqual(@as(usize, 1), m_win.matched_spans);
        try scratch.commitBest(a, m_win.matched_spans);

        const m_lose = try respellMatchSegmented(a, &prompt, prompt.len, &rec_lose, rec_lose.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 6), m_lose.prompt);
        try t.expectEqual(@as(usize, 1), m_lose.matched_spans);
        try t.expectEqualSlices(usize, &.{5}, scratch.candStarts(1));
        // Winner buffer must still hold 4, not 5!
        try t.expectEqualSlices(usize, &.{4}, scratch.bestStarts(1));
    }

    // (8) Heap fallback for >8 spans (10 spans), including partial match (2 <= 8) while cand lives on heap.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        var prompt_buf: std.ArrayList(u32) = .empty;
        defer prompt_buf.deinit(a);
        var rec_full: std.ArrayList(u32) = .empty;
        defer rec_full.deinit(a);
        var rec_short: std.ArrayList(u32) = .empty;
        defer rec_short.deinit(a);
        var spans10: [10]MediaSpan = undefined;

        try prompt_buf.appendSlice(a, &.{ 1, 12 }); // <s> .\n\n
        try rec_full.appendSlice(a, &.{ 1, 10, 11 }); // <s> . \n\n (+1 shift)
        try rec_short.appendSlice(a, &.{ 1, 10, 11 });
        for (0..10) |j| {
            spans10[j] = .{ .start = prompt_buf.items.len, .len = 2, .key = @as(u64, j + 1) };
            try prompt_buf.appendSlice(a, &.{ P, P, 13 });
            try rec_full.appendSlice(a, &.{ P, P, 13 });
            if (j < 2) {
                try rec_short.appendSlice(a, &.{ P, P, 13 });
            } else if (j == 2) {
                try rec_short.appendSlice(a, &.{14}); // diverge before span 2
            }
        }
        // First match short candidate (2 spans matched while cand_on_heap == true).
        const m_short = try respellMatchSegmented(a, prompt_buf.items, prompt_buf.items.len, rec_short.items, rec_short.items.len, &spans10, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 2), m_short.matched_spans);
        try scratch.commitBest(a, m_short.matched_spans);
        try t.expectEqualSlices(usize, &.{ 3, 6 }, scratch.bestStarts(2));

        // Now match full candidate (10 spans -> best_on_heap == true).
        const m_full = try respellMatchSegmented(a, prompt_buf.items, prompt_buf.items.len, rec_full.items, rec_full.items.len, &spans10, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 10), m_full.matched_spans);
        try scratch.commitBest(a, m_full.matched_spans);
        for (0..10) |j| {
            try t.expectEqual(spans10[j].start + 1, scratch.bestStarts(10)[j]);
        }

        // Re-running short loser must not clobber heap bestStarts(10).
        _ = try respellMatchSegmented(a, prompt_buf.items, prompt_buf.items.len, rec_short.items, rec_short.items.len, &spans10, TestWords.speller, &scratch);
        for (0..10) |j| {
            try t.expectEqual(spans10[j].start + 1, scratch.bestStarts(10)[j]);
        }
    }
}

test "prefix policy: idleSpillEligible protects session_floor entries and skips checkouts/vision" {
    const t = std.testing;
    // Active session_floor entries (`last_used >= keep_from`) are never eligible for idle spill.
    try t.expect(!idleSpillEligible(100, 97, false, 0));
    try t.expect(!idleSpillEligible(97, 97, false, 0));
    // Older entries outside session_floor are eligible unless checked out or vision-keyed.
    try t.expect(idleSpillEligible(96, 97, false, 0));
    try t.expect(!idleSpillEligible(96, 97, true, 0));
    try t.expect(!idleSpillEligible(96, 97, false, 0xCAFE));
}

test "prefix policy: ForkedHeldParents prunes only higher tips on a forked parent, never unrelated conversations" {
    const t = std.testing;
    var parents: ForkedHeldParents = .{};
    parents.record(10, 970);
    parents.record(10, 800); // min_ext_pos lowers to 800
    // Diverged reply tip on parent 10 past its extended prompt-end is superseded.
    try t.expect(parents.isSupersededTip(10, 1300));
    try t.expect(parents.isSupersededTip(10, 970));
    // Points at or below min_ext_pos are not tips.
    try t.expect(!parents.isSupersededTip(10, 800));
    try t.expect(!parents.isSupersededTip(10, 512));
    // Unrelated conversation 20 is never treated as a superseded tip.
    try t.expect(!parents.isSupersededTip(20, 1300));
}

test "prefix policy: heldTipDiverged distinguishes true forks from shorter non-diverged prefixes" {
    const t = std.testing;
    const unbounded = std.math.maxInt(u32);
    const parent = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    // Shorter non-diverged prefix (len 6 < pos 8): NOT diverged, must preserve tip at 8.
    try t.expect(!heldTipDiverged(&parent, parent[0..6], 8, unbounded));
    // Non-diverged full continuation (len 8 >= pos 8): NOT diverged.
    try t.expect(!heldTipDiverged(&parent, &parent, 8, unbounded));
    // Diverged longer fork (diverges at index 4): diverged.
    const fork_long = [_]u32{ 1, 2, 3, 4, 99, 100, 101, 102, 103 };
    try t.expect(heldTipDiverged(&parent, &fork_long, 8, unbounded));
    // Diverged shorter fork (e.g. stripped long thinking block, len 6 < pos 8, diverges at index 4): diverged.
    const fork_short = [_]u32{ 1, 2, 3, 4, 99, 100 };
    try t.expect(heldTipDiverged(&parent, &fork_short, 8, unbounded));
    // Media divergence at share=5 when commit reaches past 5: diverged.
    try t.expect(heldTipDiverged(&parent, parent[0..6], 8, 5));
    // Non-diverged text-only prefix stopping at or before media share=5: NOT diverged.
    try t.expect(!heldTipDiverged(&parent, parent[0..5], 8, 5));
}

test "prefix policy: keepNewestCheckpointEntry drops released placeholders and keeps newest live checkpoints" {
    const t = std.testing;
    const text_len: usize = 2000;
    // Ascending list: [live@256, live@512, live@1024, released@1500] with newest=2.
    // Live entries after each index: 256 -> 2, 512 -> 1, 1024 -> 0, released@1500 -> 0.
    try t.expect(!keepNewestCheckpointEntry(false, 256, text_len, 2, 2));
    try t.expect(keepNewestCheckpointEntry(false, 512, text_len, 1, 2));
    try t.expect(keepNewestCheckpointEntry(false, 1024, text_len, 0, 2));
    try t.expect(!keepNewestCheckpointEntry(true, 1500, text_len, 0, 2));
    // Post-text_len live media checkpoint stays even when older live entries follow.
    try t.expect(keepNewestCheckpointEntry(false, 2500, text_len, 3, 2));
    // Released checkpoint past text_len is still dropped.
    try t.expect(!keepNewestCheckpointEntry(true, 2500, text_len, 0, 2));
}

test "S6 ringMarkPositions: SIMD @Vector(8, u32) matches scalar reference across all lane alignments and edge bounds" {
    const t = std.testing;
    const scalarRef = struct {
        fn run(prompt: []const u32, restored: usize, mark_id: u32, backoff: usize, out: *[RING_MARKS_MAX]usize) []usize {
            var buf: [RING_MARKS_MAX + 1]usize = undefined;
            var n: usize = 0;
            const end = prompt.len -| backoff;
            var p = @max(restored +| 1, RING_RESTORE_MIN_TOKENS);
            while (p < end) : (p += 1) {
                if (prompt[p] != mark_id) continue;
                buf[n] = p;
                n += 1;
                if (n > RING_MARKS_MAX) {
                    const k = positionDropIndexUsize(buf[0..n], .min_span);
                    for (k..n - 1) |i| buf[i] = buf[i + 1];
                    n -= 1;
                }
            }
            @memcpy(out[0..n], buf[0..n]);
            return out[0..n];
        }
    }.run;

    const mark: u32 = 151644;
    // Empty, short, backoff >= len, restored == maxInt
    var got_buf: [RING_MARKS_MAX]usize = undefined;
    var ref_buf: [RING_MARKS_MAX]usize = undefined;
    for ([_]usize{ 0, 1, 63, 64, 65, 71, 72, 73, 80, 128, 129, 257 }) |len| {
        const prompt = try t.allocator.alloc(u32, len);
        defer t.allocator.free(prompt);
        for (prompt, 0..) |*tok, i| tok.* = @intCast(i + 1);
        for ([_]usize{ 0, 1, 7, 8, 9, 64, 300 }) |backoff| {
            for ([_]usize{ 0, 63, 64, 65, 71, 72, 200, std.math.maxInt(usize) }) |restored| {
                const got = ringMarkPositions(prompt, restored, mark, backoff, &got_buf);
                const exp = scalarRef(prompt, restored, mark, backoff, &ref_buf);
                try t.expectEqualSlices(usize, exp, got);
            }
        }
    }

    // Hits at every lane 0..7, all-8 consecutive hits in one vector, hits at end-1/end-8/end-9, and random dense/sparse.
    var prng = std.Random.DefaultPrng.init(0x56_00_CAFE);
    const rnd = prng.random();
    var big: [2048]u32 = undefined;
    for (0..8) |lane| {
        @memset(&big, 42);
        big[RING_RESTORE_MIN_TOKENS + lane] = mark;
        big[RING_RESTORE_MIN_TOKENS + 64 + lane] = mark;
        big[2000 - 1] = mark;
        big[2000 - 8] = mark;
        big[2000 - 9] = mark;
        for ([_]usize{ 0, 1, 7, 8, 48 }) |backoff| {
            for ([_]usize{ 0, 63, 64, 70, 71 }) |restored| {
                const got = ringMarkPositions(&big, restored, mark, backoff, &got_buf);
                const exp = scalarRef(&big, restored, mark, backoff, &ref_buf);
                try t.expectEqualSlices(usize, exp, got);
            }
        }
    }
    // Consecutive 8-lane burst inside one SIMD chunk + dense random hits exercising thinning.
    @memset(&big, 7);
    for (128..136) |idx| big[idx] = mark;
    for (0..40) |_| big[rnd.uintLessThan(usize, big.len)] = mark;
    for ([_]usize{ 0, 3, 8, 17, 100 }) |backoff| {
        for ([_]usize{ 0, 64, 127, 130, 500 }) |restored| {
            const got = ringMarkPositions(&big, restored, mark, backoff, &got_buf);
            const exp = scalarRef(&big, restored, mark, backoff, &ref_buf);
            try t.expectEqualSlices(usize, exp, got);
        }
    }
}

test "repro: respellMatchSegmented partial-run guard bypassed by adjacent media spans" {
    const t = std.testing;
    const a = t.allocator;
    const P: u32 = 9; // special placeholder token (< 10 in TestWords)

    // Prompt: respellable text [12] ("ab") + two adjacent 2-token media spans [P, P] and [P, P].
    // Record: respelled text [10, 11] ("a"+"b") + ONE 3-token media placeholder run [P, P, P] + text [13].
    const prompt = [_]u32{ 12, P, P, P, P };
    const record = [_]u32{ 10, 11, P, P, P, 13 };
    const spans = [_]MediaSpan{
        .{ .start = 1, .len = 2, .key = 0x11 },
        .{ .start = 3, .len = 2, .key = 0x22 },
    };

    // Case A: p_cap == 3 (as set by respellCaps when record matches prefix span 0).
    // Matching span 0 [1..3) would slice record's 3-token run [2..5) at index 4; partial-run guard must stop before span 0.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const m = try respellMatchSegmented(a, &prompt, 3, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }

    // Case B: p_cap == prompt.len: prompt[3] belongs to span 1 (distinct image), NOT a continuation of span 0.
    // Partial-run guard must roll back span 0 instead of slicing mid-placeholder-run of record[2..5).
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }

    // Case C: two adjacent 2-token spans against a 5-token placeholder run in record must roll back BOTH spans.
    {
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const rec5 = [_]u32{ 10, 11, P, P, P, P, P, 13 };
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &rec5, rec5.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }
}

test "repro: mediaShareLimit leaks post-media rows when req_start is null with multi-span req_chain" {
    const t = std.testing;
    const chain = [_]MediaSpan{
        .{ .start = 50, .len = 10, .key = 0xAA },
        .{ .start = 80, .len = 10, .key = 0xBB },
    };

    // Case A: text-only commit/request (req_key = 0, req_start = null, e.g. commitImpl after ms >= tl)
    // against a media entry whose image starts at token 10. A text-only request must NEVER share past entry_start (10).
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xAA, 10, 0, null, &chain));
    try t.expectEqual(@as(?usize, null), mediaShareLimit(0xAA, null, 0, null, &chain));

    // Case B: shifted media request (req_key = 0xBB, req_start = null, chain[0].start = 50)
    // against an entry whose image starts at token 10 (disagrees with chain[0].start = 50).
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xAA, 10, 0xBB, null, &chain));

    // Case C: equal-key shifted media request with req_start = null and chain[0].start = 50 vs entry_start = 10.
    try t.expectEqual(@as(?usize, 10), mediaShareLimit(0xBB, 10, 0xBB, null, &chain));
}

test "respellMatchSegmented partial-run guard checks full record and span tail token" {
    const t = std.testing;
    const a = t.allocator;
    const opener: u32 = 8; // distinct special token
    const P: u32 = 9; // special placeholder token

    // 1-span run with r_cap < record.len: record[2] still continues the placeholder run past r_cap.
    {
        const prompt = [_]u32{ 12, P, P };
        const record = [_]u32{ 10, 11, P, P, P };
        const spans = [_]MediaSpan{.{ .start = 1, .len = 2, .key = 0x11 }};
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, 4, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }

    // 2-span adjacent run with r_cap < record.len: record[4] continues past r_cap, so both spans roll back.
    {
        const prompt = [_]u32{ 12, P, P, P, P };
        const record = [_]u32{ 10, 11, P, P, P, P, P };
        const spans = [_]MediaSpan{
            .{ .start = 1, .len = 2, .key = 0x11 },
            .{ .start = 3, .len = 2, .key = 0x22 },
        };
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, 6, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }

    // Non-uniform [opener, P, P] media atom: guard must compare against the atom's trailing token P, not opener.
    {
        const prompt = [_]u32{ 12, opener, P, P };
        const record = [_]u32{ 10, 11, opener, P, P, P };
        const spans = [_]MediaSpan{.{ .start = 1, .len = 3, .key = 0x33 }};
        var scratch: RespellScratch = .{};
        defer scratch.deinit(a);
        const m = try respellMatchSegmented(a, &prompt, prompt.len, &record, record.len, &spans, TestWords.speller, &scratch);
        try t.expectEqual(@as(usize, 0), m.matched_spans);
        try t.expectEqual(@as(usize, 1), m.prompt);
        try t.expectEqual(@as(usize, 2), m.record);
    }
}
