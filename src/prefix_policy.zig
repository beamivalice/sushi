//! The prefix cache's rules, apart from the arrays they act on: which checkpoint a thinning drops,
//! which entry a lookup picks, which one an eviction takes, and what a spec adoption may do.
//! Every function reads positions, lengths and byte counts only, so the host tier runs them
//! (`engine-prefix-cache.md`). `prefix_cache.zig`, `ssm_cache.zig` and the arch bodies keep their
//! old names for these through re-exports.

const std = @import("std");

/// The unnamed SSD budget's default ceiling (20 GiB). Must match `disk_placement.DEFAULT_DISK_CAP`.
pub const DEFAULT_DISK_CAP: u64 = 20 * 1024 * 1024 * 1024;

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
    /// A KV-only spec cache (dflash context, sidecar MTP head).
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
    var p = @max(restored + 1, RING_RESTORE_MIN_TOKENS);
    while (p + backoff < prompt.len) : (p += 1) {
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
    var shared: usize = 0;
    while (shared < max and a[shared] == b[shared]) shared += 1;
    return shared;
}

/// What respelling asks of a tokenizer: which ids are specials, and the bytes a run of ids decodes to.
pub const Speller = struct {
    ctx: *const anyopaque,
    is_special: *const fn (ctx: *const anyopaque, id: u32) bool,
    /// The bytes `ids` decode to, appended to `out`. Token by token: two sequences decode to the bytes of the first
    /// then those of the second.
    decode: *const fn (ctx: *const anyopaque, a: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void,
};

/// How far a prompt follows a stored token record once its text is read by bytes: `record` tokens matched, the
/// `prompt` tokens that match them, and whether any run was spelled differently.
pub const Respelled = struct { record: usize = 0, prompt: usize = 0, changed: bool = false };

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
            while (end < cap and !sp.is_special(sp.ctx, x[end])) end += 1;
            if (end > xi) try sp.decode(sp.ctx, a, x[xi..end], left);
            xi = end;
            if (end < cap or xi == x.len) x_done = true;
        } else {
            const cap = @min(yi + respell_step, y.len);
            var end = yi;
            while (end < cap and !sp.is_special(sp.ctx, y[end])) end += 1;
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

/// Follows `prompt` along `record`, an entry's own tokens. Where the two stop agreeing token for token, the rest of
/// the run of text (to the next special, or the sequence's end) is decoded on both sides: equal bytes are the same
/// text spelled with other tokens (a model writes `.` then two newlines where the tokenizer merges them), and the
/// match goes on past the run. A special is only ever matched as a token.
pub fn respellMatch(a: std.mem.Allocator, prompt: []const u32, record: []const u32, sp: Speller) !Respelled {
    var got: Respelled = .{};
    var left: std.ArrayList(u8) = .empty;
    defer left.deinit(a);
    var right: std.ArrayList(u8) = .empty;
    defer right.deinit(a);
    while (true) {
        while (got.prompt < prompt.len and got.record < record.len and prompt[got.prompt] == record[got.record]) {
            got.prompt += 1;
            got.record += 1;
        }
        if (got.prompt == prompt.len or got.record == record.len) return got;
        if (sp.is_special(sp.ctx, prompt[got.prompt]) or sp.is_special(sp.ctx, record[got.record])) return got;
        // The run's tokens before the stop are equal, so its bytes are: the rest decides.
        const end = (try sameTextRun(a, sp, prompt[got.prompt..], record[got.record..], &left, &right)) orelse return got;
        got.prompt += end.x;
        got.record += end.y;
        got.changed = true;
    }
}

/// `prompt` with what it shares with `record` spelled as the record spells it (`respellMatch`'s `m`): the record's
/// tokens, then the prompt's own from where the match ends. Caller owns the result.
pub fn respelled(a: std.mem.Allocator, prompt: []const u32, record: []const u32, m: Respelled) ![]u32 {
    const out = try a.alloc(u32, m.record + (prompt.len - m.prompt));
    @memcpy(out[0..m.record], record[0..m.record]);
    @memcpy(out[m.record..], prompt[m.prompt..]);
    return out;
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

/// Least-recently-used entry index, skipping the one whose `last_used` equals `protect`.
/// Workload-fair: only entries of the `cache_key` holding the most eligible entries
/// (`incoming_key` counts as one more) are candidates, so a sweep evicts its own
/// documents before another workload's conversation. One key = plain LRU.
/// `E` carries `checkout`, `cache_key` and `last_used`; a checked-out entry owns its buffers
/// (evicting it frees nothing) and is never a candidate.
pub fn lruIndexExcluding(comptime E: type, entries: []const E, protect: ?u64, incoming_key: ?u64) ?usize {
    var best: ?usize = null;
    var best_used: u64 = std.math.maxInt(u64);
    var max_count: usize = 0;
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        if (protect) |p| {
            if (e.last_used == p) continue;
        }
        var count: usize = if (incoming_key != null and incoming_key.? == e.cache_key) 1 else 0;
        for (entries) |*o| {
            if (o.checkout != null or o.cache_key != e.cache_key) continue;
            if (protect) |p| {
                if (o.last_used == p) continue;
            }
            count += 1;
        }
        if (count > max_count or (count == max_count and e.last_used < best_used)) {
            max_count = count;
            best_used = e.last_used;
            best = i;
        }
    }
    return best;
}

/// Least-recently-used entry index, skipping any entry whose immutable non-zero `id` is in `protect_ids`.
/// Workload-fair: only entries of the `cache_key` holding the most eligible entries (`incoming_key` counts as
/// one more) are candidates. Checked-out entries are never candidates.
pub fn lruIndexExcludingIds(comptime E: type, entries: []const E, protect_ids: []const u64, incoming_key: ?u64) ?usize {
    var best: ?usize = null;
    var best_used: u64 = std.math.maxInt(u64);
    var max_count: usize = 0;
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        if (e.id != 0 and std.mem.indexOfScalar(u64, protect_ids, e.id) != null) continue;
        var count: usize = if (incoming_key != null and incoming_key.? == e.cache_key) 1 else 0;
        for (entries) |*o| {
            if (o.checkout != null or o.cache_key != e.cache_key) continue;
            if (o.id != 0 and std.mem.indexOfScalar(u64, protect_ids, o.id) != null) continue;
            count += 1;
        }
        if (count > max_count or (count == max_count and e.last_used < best_used)) {
            max_count = count;
            best_used = e.last_used;
            best = i;
        }
    }
    return best;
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

/// One media block of a prompt: where its placeholder rows start, and a key
/// over that block and every block before it (pixels and positions).
pub const MediaSpan = struct { start: usize, key: u64 };

/// The key of a whole media chain: its last block's (0 = no media).
pub fn chainKey(chain: []const MediaSpan) u64 {
    return if (chain.len == 0) 0 else chain[chain.len - 1].key;
}

/// Rows an entry keyed `entry_key` may share with a request under a different
/// key. An entry whose media is the request's first k blocks shares up to the
/// request's block k+1; any other pair shares only the text before either
/// side's first media row. Null = nothing is provably shared.
pub fn crossKeyBoundary(entry_key: u64, entry_start: ?usize, request_start: ?usize, chain: []const MediaSpan) ?usize {
    if (entry_key != 0 and chain.len > 1) {
        for (chain[0 .. chain.len - 1], chain[1..]) |span, next| {
            if (span.key == entry_key) return next.start;
        }
    }
    const es = entry_start orelse return request_start;
    return if (request_start) |rs| @min(es, rs) else es;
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

const EntryStub = struct { checkout: ?usize = null, cache_key: u64 = 0, last_used: u64 };

test "eviction order: the LRU of the key holding the most eligible entries goes" {
    const key_a: u64 = 0xa;
    const key_b: u64 = 0xb;
    var entries = [_]EntryStub{
        .{ .cache_key = key_a, .last_used = 1 },
        .{ .cache_key = key_b, .last_used = 2 },
        .{ .cache_key = key_b, .last_used = 3 },
        .{ .cache_key = key_b, .last_used = 4 },
    };
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(EntryStub, &entries, null, key_b));
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(EntryStub, &entries, null, null));
    // The incoming key counts as one more: A (1 + 1) still loses to B (3 + 0).
    try testing.expectEqual(@as(?usize, 1), lruIndexExcluding(EntryStub, &entries, null, key_a));
    try testing.expectEqual(@as(?usize, 2), lruIndexExcluding(EntryStub, &entries, 2, key_b));
    entries[1].checkout = 7;
    try testing.expectEqual(@as(?usize, 2), lruIndexExcluding(EntryStub, &entries, null, key_b));
    entries[1].checkout = null;
    for (&entries) |*e| e.cache_key = 0;
    try testing.expectEqual(@as(?usize, 0), lruIndexExcluding(EntryStub, &entries, null, 0));
    for (&entries) |*e| e.checkout = 1;
    try testing.expectEqual(@as(?usize, null), lruIndexExcluding(EntryStub, &entries, null, null));
}

test "eviction order: a tie in count goes to the older entry, then to the earlier one" {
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
