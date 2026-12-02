//! Prefix-cache and SSD tier attachment / re-arming during model load and idle-loop recovery.
const std = @import("std");
const settings = @import("settings.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const trunk = @import("../trunk.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const prefix_arch = @import("../arch/prefix.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_config = @import("../arch/config.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const disk_placement = @import("../disk_placement.zig");
const bills_policy = @import("../bills_policy.zig");
const static_bill = @import("../static_bill.zig");
const server_state = @import("../server_state.zig");
const control_plane = @import("../scheduler/control_plane.zig");
const log = @import("../log.zig");

const ModelConfig = model_mod.ModelConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const BudgetRevise = control_plane.BudgetRevise;
const testing = std.testing;

/// Sizes the SSD budget for a model under a cache directory, null when the tier is off. `quiet` keeps the sizing
/// and refusal lines for a load: a re-arm check logs only when it arms.
pub const DiskResolver = *const fn (*ModelConfig, []const u8, u64, bool) ?disk_placement.DefaultDiskBudget;

/// What a model's prefix-cache attach is sized from: the launch's cache settings, read alike by the load and by a
/// later re-arm of a tier the load declined.
pub const CacheAttach = struct {
    capacity: u32,
    ram_enabled: bool,
    mem_bytes: u64,
    mem_resolver: ?*const fn (*ModelConfig, u64, BudgetRevise, *u64) u64,
    disk_resolver: ?DiskResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// How a re-arm reads the cache volume's free space.
    space_probe: disk_placement.SpaceProbeFn = disk_placement.volumeSpaceNear,
};

pub const AttachMode = enum { load, rearm };

/// The stored-state layout the SSD namespace is keyed by: the loaded arch's own key, else the config's tag.
fn diskLayoutKey(allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, xfm: ?*trunk.Trunk) !?[]u8 {
    if (xfm) |x| if (try prefix_arch.diskLayoutKey(allocator, config, model_dir, x)) |key| return key;
    return if (config.cacheLayoutNamespace()) |tag| try allocator.dupe(u8, tag) else null;
}

/// Brings up the model's SSD tier and the hot prefix cache hanging off it, and bills the tier on the config.
/// `entry` has its config, path and handle; `disk_bytes` is the SSD ask. Infallible, as the load calls it after the
/// entry took its pointers: a tier that fails to come up is declined. A re-arm of a declined tier logs nothing when it
/// fails and leaves the config declined; one that finds the cache built (a RAM tier) attaches the tier to it.
pub fn attachPrefixCache(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, disk_bytes: u64, mode: AttachMode) void {
    const config = entry.config.?;
    const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    const failed: log.Level = if (mode == .rearm) .debug else .warn;
    // Hybrid recurrent archs are accepted iff `ssm_checkpoint_stride > 0`: with per-stride SSM checkpoints we can
    // rewind both KV and SSM to a snapshotted prefix; without them we keep the single-slot path.
    const enable_ssm_cps = p.ssm_checkpoint_stride > 0;
    var ram_prefix_cache = p.ram_enabled;
    const has_ssm_layers = config.full_attention_interval > 0;
    const disk_ok = !has_ssm_layers or enable_ssm_cps;
    const cache_applies = p.capacity > 0 and
        prefix_cache_mod.HotPrefixCache.shouldUse(config, enable_ssm_cps);
    // The SSD tier comes up BEFORE anything is sized for it: whether this model has one decides its
    // RAM semantics (SSD-first or not), its bills and its checkpoint capture. A tier that was wanted
    // and did not come up (no room, an unreadable fingerprint, a failed init) is recorded on the config,
    // so every bill reads the same answer as `--prefix-cache-disk off`.
    var disk_tier: ?kv_disk_cache.DiskTier = null;
    if (mode == .load and p.capacity > 0 and disk_bytes == 0) {
        const ask = bills_policy.diskAsk();
        var off_buf: [96]u8 = undefined;
        if (ask.explicit()) log.info("{s}\n", .{disk_placement.diskOffLine(&off_buf, 0, "", ask.sourceName())});
    }
    if (cache_applies and disk_bytes > 0 and disk_ok) attach: {
        const layout = diskLayoutKey(allocator, config, entry.path, xfm) catch |err| {
            log.atLevel(failed, "[disk-cache] fingerprint failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        defer if (layout) |l| allocator.free(l);
        const fp = disk_placement.modelFingerprintFor(allocator, io, entry.path, layout, config.overrides.yarn_factor) catch |err| {
            log.atLevel(failed, "[disk-cache] fingerprint failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        defer allocator.free(fp);
        const base = disk_placement.defaultBaseDir(allocator) catch break :attach;
        defer allocator.free(base);
        const plan: disk_placement.DefaultDiskBudget = if (p.disk_resolver) |resolve|
            resolve(config, base, disk_placement.tierBytes(io, base, fp), mode == .rearm) orelse break :attach
        else
            .{ .bytes = disk_bytes, .bound = .flag, .cap = disk_bytes };
        disk_tier = kv_disk_cache.DiskTier.initWith(
            allocator,
            io,
            base,
            fp,
            plan.bytes,
            kv_disk_cache.DEFAULT_CHUNK_TOKENS,
            .{ .defer_budget = true },
        ) catch |err| {
            log.atLevel(failed, "[disk-cache] init failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        disk_tier.?.operator_cap = plan.cap;
    }
    var spec_failed = false;
    if (disk_tier) |*tier| {
        prefix_arch.setDiskGrownSpec(allocator, config, tier) catch |err| {
            log.atLevel(failed, "[disk-cache] init failed: {s} — persistence off for this model\n", .{@errorName(err)});
            tier.deinit();
            spec_failed = true;
        };
    }
    if (spec_failed) disk_tier = null;
    if (mode == .rearm and disk_tier == null) return;
    config.prefix_cache_disk_declined = disk_bytes > 0 and disk_tier == null;
    const disk_prefix_cache = disk_tier != null;
    if (cache_applies and ram_prefix_cache) if (xfm) |x| if (prefix_arch.ramHoldsNoState(x)) {
        if (!disk_prefix_cache) {
            log.info("[prefix-cache] {s} restores a prompt only from the SSD tier, which is off: it keeps no RAM prefix entries\n", .{config.model_type});
        }
        ram_prefix_cache = false;
    };
    const traits = prefix_arch.traits(config, ram_prefix_cache);
    if (disk_tier) |*tier| {
        tier.cp_thin = traits.disk_cp_thin;
        tier.ssm_max_per_entry = traits.disk_ssm_max_per_entry;
        if (prefix_cache_mod.ssdFirstActive(config, true, ram_prefix_cache)) {
            tier.hold_stride = settings.ssdHoldStride(config, p.ssm_checkpoint_stride);
        }
        // Now that `grown` (`setDiskGrownSpec`) and `hold_stride` are configured, enforce the startup cap so
        // off-grid points are thinned on the true grid before any whole conversation is evicted.
        tier.enforceBudget();
    }
    if (cache_applies and (ram_prefix_cache or disk_prefix_cache)) {
        if (entry.prefix_cache == null) {
            // The weights are resident here, so the resolver's active-memory read is honest.
            // Disk-only mode retains no reusable KV in RAM, so it asks for no RAM budget.
            var ssd_idle_mem: u64 = 0;
            const clamped_prefix_mem = control_plane.hotCacheMemForLoad(ram_prefix_cache, p.mem_resolver, config, p.mem_bytes, &ssd_idle_mem);
            if (ram_prefix_cache) {
                // On an SSD-first arch `--prefix-cache-mem` is the idle allowance beside the live session.
                const ram_bytes = if (prefix_cache_mod.ssdFirstActive(config, disk_prefix_cache, ram_prefix_cache)) ssd_idle_mem else clamped_prefix_mem;
                log.info("Allocating {d:.1} GB RAM for the prefix cache (--prefix-cache-mem)\n", .{@as(f64, @floatFromInt(ram_bytes)) / (1024.0 * 1024.0 * 1024.0)});
            }
            entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(
                allocator,
                if (ram_prefix_cache) config.max_concurrent else 0,
                clamped_prefix_mem,
            );
            entry.prefix_cache.?.qsa_history_required = traits.qsa_history_required;
            entry.prefix_cache.?.cp_thin = traits.ram_cp_thin;
            entry.prefix_cache.?.ssd_idle_mem = ssd_idle_mem;
        } else if (ram_prefix_cache and mode == .rearm) {
            // The RAM cache was built while the SSD tier was declined (so `ssd_idle_mem` resolved to 0 under
            // non-SSD-first semantics). Re-resolve now that `prefix_cache_disk_declined` is cleared so SSD-first
            // `spillIdleEntries` keeps the configured `--prefix-cache-mem` idle allowance.
            const hc = &entry.prefix_cache.?;
            var ssd_idle_mem: u64 = 0;
            const budget = if (p.mem_resolver) |resolve|
                resolve(config, p.mem_bytes, .{ .exclude_bytes = hc.residentBytes(), .quiet = true }, &ssd_idle_mem)
            else
                p.mem_bytes;
            hc.setBudget(budget);
            hc.ssd_idle_mem = ssd_idle_mem;
            hc.qsa_history_required = traits.qsa_history_required;
            hc.cp_thin = traits.ram_cp_thin;
            static_bill.syncParked(entry);
        }
        if (ram_prefix_cache) entry.prefix_cache.?.setMaxEntries(config.max_concurrent);
        // On the ledger a session a request stays in RAM for its next turn, as parked bytes admission takes back.
        entry.prefix_cache.?.session_floor = if (config.static_ledger != null) config.max_concurrent else 1;
        if (disk_tier) |tier| {
            entry.prefix_cache.?.disk = tier;
            // Published at attach: a model owns its namespace while it loads, before the publisher reads it ready.
            const d = &entry.prefix_cache.?.disk.?;
            entry.disk_stats.publish(.{ .budget = d.max_bytes, .namespace = disk_placement.namespaceOfRoot(d.root, d.private_root) });
        }
        entry.prefix_cache.?.arrays_on = prefix_arch.arraysOn(config);
        if (entry.prefix_cache.?.disk) |*d| d.arrays_on = entry.prefix_cache.?.arrays_on;
        // SSD-first: arch + env switch + a live disk tier (attached above); without one qwen4_exp takes the RAM arm.
        entry.prefix_cache.?.ssd_first = prefix_cache_mod.ssdFirstActive(
            config,
            entry.prefix_cache.?.disk != null,
            ram_prefix_cache,
        );
        // Every tier writes off the inference thread, so a commit lands whole after the response.
        if (entry.prefix_cache.?.disk) |*d| {
            d.writer_permit_bytes = server_state.disk_writer_permit_bytes;
            d.enableBackgroundWriter();
        }
        if (entry.prefix_cache.?.ssd_first) {
            entry.prefix_cache.?.disk.?.ssd_first = true;
            entry.prefix_cache.?.disk.?.hold_stride = settings.ssdHoldStride(config, p.ssm_checkpoint_stride);
            if (traits.holds_off_grid_points) {
                entry.prefix_cache.?.disk.?.held_cap = bills_policy.heldPointsBudget(config);
                entry.prefix_cache.?.disk.?.held_slack = bills_policy.heldPointBytes(config);
            }
            // Startup sweep of strays + root-wide LRU across sibling fingerprints.
            entry.prefix_cache.?.disk.?.sweepSiblings();
        }
        entry.ssm_checkpoint_stride = p.ssm_checkpoint_stride;
        const cp_max = prefix_arch.checkpointMax(config, p.ssm_checkpoint_max);
        entry.ssm_checkpoint_max = cp_max;
        // The cache re-applies the cap after a replace-path merge; without this
        // it defaults to 0 (unlimited) and multi-turn entries grow unbounded.
        entry.prefix_cache.?.ssm_checkpoint_max = cp_max;
    }
}

/// Attaches the SSD tier a load declined, on the inference thread with no request holding the model: the tier, the
/// cache that hangs off it if the load built none, and the bill, which reads `prefix_cache_disk_declined`. Quiet
/// until it arms; true when it did. A non-explicit ask waits for the volume to leave room above the reserve.
pub fn rearmDiskTier(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, why: []const u8) bool {
    const config = entry.config orelse return false;
    if (!config.prefix_cache_disk_declined) return false;
    const ask = bills_policy.diskAsk();
    if (ask.bytes == 0) return false;
    if (!ask.explicit()) {
        const base = disk_placement.defaultBaseDir(allocator) catch return false;
        defer allocator.free(base);
        if (p.space_probe(base)) |v| if (disk_placement.freeDiskRoom(v.free) == 0) return false;
    }
    attachPrefixCache(allocator, io, entry, p, ask.bytes, .rearm);
    if (config.prefix_cache_disk_declined) return false;
    const d = &entry.prefix_cache.?.disk.?;
    log.info("[disk-cache] re-armed ({s}): {d:.1} GB at {s}\n", .{ why, @as(f64, @floatFromInt(d.max_bytes)) / (1024.0 * 1024.0 * 1024.0), d.root });
    return true;
}

// ── Prefix-cache attach tests ──

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// A one-shard model dir and a private cache dir (`SUSHI_PREFIX_CACHE_DIR`) under a tmp dir, and a stub entry.
const AttachFixture = struct {
    tmp: std.testing.TmpDir,
    reg: *ModelRegistry,
    entry: *LoadedModel,
    config: ModelConfig = .{},
    cache_dir: [:0]u8,

    fn init(self: *AttachFixture) !void {
        const io = testing.io;
        const a = testing.allocator;
        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try self.tmp.dir.createDirPath(io, "m");
        try self.tmp.dir.createDirPath(io, "c");
        try self.tmp.dir.writeFile(io, .{ .sub_path = "m/w.safetensors", .data = "x" });
        var buf: [512]u8 = undefined;
        const root = buf[0..try self.tmp.dir.realPath(io, &buf)];
        const model_dir = try std.fmt.allocPrint(a, "{s}/m", .{root});
        defer a.free(model_dir);
        self.cache_dir = try std.fmt.allocPrintSentinel(a, "{s}/c", .{root}, 0);
        errdefer a.free(self.cache_dir);
        self.reg = try ModelRegistry.init(a, io, null, 3, 0, null);
        errdefer self.reg.deinit();
        self.entry = try self.reg.registerStub("m", model_dir, 1);
        self.config = .{};
        self.entry.config = &self.config;
        _ = setenv("SUSHI_PREFIX_CACHE_DIR", self.cache_dir.ptr, 1);
    }

    fn deinit(self: *AttachFixture) void {
        _ = unsetenv("SUSHI_PREFIX_CACHE_DIR");
        if (self.entry.prefix_cache) |*hc| hc.deinit();
        self.entry.prefix_cache = null;
        self.entry.config = null;
        self.reg.deinit();
        testing.allocator.free(self.cache_dir);
        self.tmp.cleanup();
    }

    fn settings(ram: bool) CacheAttach {
        return .{ .capacity = 4, .ram_enabled = ram, .mem_bytes = 0, .mem_resolver = null, .disk_resolver = null, .ssm_checkpoint_stride = 0, .ssm_checkpoint_max = 16 };
    }
};

test "attachPrefixCache: SSD-only builds a tier-only cache with the tier's policy and a started writer" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 1 << 30, .load);

    try testing.expect(!f.config.prefix_cache_disk_declined);
    const hc = &f.entry.prefix_cache.?;
    const disk = &hc.disk.?;
    try testing.expect(!hc.ram_enabled);
    try testing.expectEqual(@as(u64, 1 << 30), disk.max_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), disk.operator_cap);
    try testing.expectEqual(prefix_cache_mod.ssdFirstActive(&f.config, true, false), hc.ssd_first);
    try testing.expectEqual(hc.ssd_first, disk.ssd_first);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(server_state.disk_writer_permit_bytes, disk.writer_permit_bytes);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY), disk.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, disk.cp_thin);
    try testing.expectEqual(trunk.ThinPolicy.min_span, hc.cp_thin);
    try testing.expectEqual(@as(u32, 16), f.entry.ssm_checkpoint_max);
    try testing.expectEqual(@as(u32, 16), hc.ssm_checkpoint_max);
}

test "attachPrefixCache: at a load, an allocation that fails in the tier's grown-state spec leaves the tier declined, never an error after the load published its pointers" {
    const own = try arch_config.releaseOwn("dsv41") orelse return error.SkipZigTest;
    var induced: usize = 0;
    for (0..256) |fail_at| {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        f.config.dsv41 = own;
        var s = AttachFixture.settings(false);
        s.ssm_checkpoint_stride = 512;
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        attachPrefixCache(failing.allocator(), testing.io, f.entry, s, 1 << 30, .load);
        if (!failing.has_induced_failure) break;
        induced += 1;
        try testing.expectEqual(f.entry.prefix_cache == null, f.config.prefix_cache_disk_declined);
    }
    try testing.expect(induced > 0);
}

test "attachPrefixCache: a tier attached at a load publishes its namespace, so the loading model owns it before it is ready" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 1 << 30, .load);
    const disk = &f.entry.prefix_cache.?.disk.?;
    const ns = disk_placement.namespaceOfRoot(disk.root, disk.private_root);
    try testing.expect(ns != 0);
    try testing.expectEqual(ns, f.entry.disk_stats.snapshot().namespace);
}

test "attachPrefixCache: RAM beside the tier keeps the RAM cache and the legacy checkpoint cap" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 1 << 30, .load);

    try testing.expect(!f.config.prefix_cache_disk_declined);
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ram_enabled);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY_LEGACY), hc.disk.?.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.oldest, hc.disk.?.cp_thin);
    try testing.expect(!hc.ssd_first);
}

test "attachPrefixCache: the RAM cache keeps as many conversations as the model's max_concurrent, and a reload takes the new count" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var l: @import("../ledger.zig").Ledger = .{};
    f.config.static_ledger = &l;
    defer f.config.static_ledger = null;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.session_floor);

    f.config.max_concurrent = 3;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.session_floor);
}

fn retainAttachConversation(cache: *prefix_cache_mod.HotPrefixCache, id: u32) !bool {
    const tokens = [_]u32{ id, id + 100 };
    return cache.retainNewEntry(.{
        .tokens = try testing.allocator.dupe(u32, &tokens),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = id,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 20,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
}

test "attachPrefixCache: a reload with a smaller max_concurrent drops conversations past the new count and keeps the newest" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.max_concurrent = 4;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    try testing.expectEqual(@as(usize, 4), hc.entries.items.len);

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 4), hc.entries.items[0].tokens[0]);
}

test "attachPrefixCache: a shrink leaves a conversation a live slot has checked out" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.max_concurrent = 4;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    // The checked-out entry occupies the whole new count, so every evictable one goes.
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expect(hc.entries.items[0].checkout != null);
    try testing.expectEqual(@as(u32, 1), hc.entries.items[0].tokens[0]);
}

test "attachPrefixCache: a tier the resolver refuses is recorded as declined, and SSD-only then builds no cache" {
    const Refuse = struct {
        fn resolve(_: *ModelConfig, _: []const u8, _: u64, _: bool) ?disk_placement.DefaultDiskBudget {
            return null;
        }
    };
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var s = AttachFixture.settings(false);
    s.disk_resolver = Refuse.resolve;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    s.ram_enabled = true;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache.?.ram_enabled);
    try testing.expect(f.entry.prefix_cache.?.disk == null);
    try testing.expect(!f.entry.prefix_cache.?.ssd_first);
}

test "attachPrefixCache: an SSD ask of zero declines nothing and builds no SSD-only cache" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 0, .load);
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);
}

const RoomProbe = struct {
    var free: u64 = 0;
    fn probe(_: []const u8) ?disk_placement.VolumeSpace {
        return .{ .free = free, .total = 1 << 40 };
    }
    fn refuse(_: *ModelConfig, _: []const u8, _: u64, _: bool) ?disk_placement.DefaultDiskBudget {
        return null;
    }
};

/// A load that declined its SSD tier (the resolver refused), with the ask `source` and a volume probe of `free`.
fn declinedFixture(f: *AttachFixture, ram: bool, source: @import("../settings_resolve.zig").Source, free: u64) !CacheAttach {
    server_state.setDiskAsk(1 << 30, source);
    var s = AttachFixture.settings(ram);
    s.disk_resolver = RoomProbe.refuse;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    RoomProbe.free = free;
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    return s;
}

test "rearmDiskTier: a declined SSD tier stays off without room above the reserve and arms when it returns" {
    const saved = bills_policy.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var s = try declinedFixture(&f, false, .default, disk_placement.DISK_FREE_RESERVE);

    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = RoomProbe.refuse;
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    s.disk_resolver = null;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    const disk = &f.entry.prefix_cache.?.disk.?;
    try testing.expectEqual(@as(u64, 1 << 30), disk.max_bytes);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(f.entry.prefix_cache.?.ssd_first, disk.ssd_first);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
}

test "rearmDiskTier: an SSD size named in settings arms a declined tier on a full volume, a size of zero does not" {
    const saved = bills_policy.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, false, .default, 0);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));

    server_state.setDiskAsk(0, .model_settings);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);

    server_state.setDiskAsk(2 << 30, .model_settings);
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 2 << 30), f.entry.prefix_cache.?.disk.?.max_bytes);
}

test "rearmDiskTier: a RAM cache the load built keeps its object and entries when the tier joins it" {
    const saved = bills_policy.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, true, .default, disk_placement.DISK_FREE_RESERVE + (8 << 30));
    const before = &f.entry.prefix_cache.?;
    try testing.expect(before.disk == null);

    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expectEqual(before, &f.entry.prefix_cache.?);
    try testing.expect(before.ram_enabled);
    try testing.expect(before.disk != null);
    try testing.expectEqual(prefix_cache_mod.ssdFirstActive(&f.config, true, true), before.ssd_first);
}

test "rearmDiskTier: re-resolves ssd_idle_mem when SSD-first arms onto an existing RAM cache" {
    const saved = bills_policy.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    const Resolver = struct {
        fn resolve(cfg: *ModelConfig, asked: u64, _: BudgetRevise, ssd_idle_out: *u64) u64 {
            // Mirror production `resolvePrefixCacheMem`: idle allowance is only nonzero once SSD is active.
            ssd_idle_out.* = if (cfg.prefix_cache_disk_declined) 0 else asked;
            return asked;
        }
    };
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    if (@import("../arch/registry.zig").ofModelType("hy_v4_flash") != null) {
        f.config.model_type = "hy_v4_flash";
    }
    server_state.setDiskAsk(1 << 30, .default);
    var s = AttachFixture.settings(true);
    s.mem_bytes = 256 << 20;
    s.mem_resolver = Resolver.resolve;
    s.disk_resolver = RoomProbe.refuse;
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 0), f.entry.prefix_cache.?.ssd_idle_mem);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 256 << 20), f.entry.prefix_cache.?.ssd_idle_mem);
}

test "attachPrefixCache: hy4flash keeps disk_checkpoint_cap 160, min_span_recency, and ssd_first under --prefix-cache-mem > 0" {
    if (@import("../arch/registry.zig").ofModelType("hy_v4_flash") == null) return error.SkipZigTest;
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.model_type = "hy_v4_flash";
    var s = AttachFixture.settings(true);
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ssd_first);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, hc.cp_thin);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, hc.disk.?.cp_thin);
    try testing.expectEqual(@as(usize, 160), hc.disk.?.ssm_max_per_entry);
}
