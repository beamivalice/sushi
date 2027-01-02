//! Prefix-cache and SSD tier attachment / re-arming during model load and idle-loop recovery.
const std = @import("std");
const settings = @import("settings.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const trunk = @import("../trunk.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const prefix_arch = @import("../arch/prefix.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_config = @import("../arch/config.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const disk_placement = @import("../disk_placement_client.zig");
const bills_policy = @import("../billing/policy.zig");
const settings_resolve = @import("../settings_resolve.zig");
const static_bill = @import("../billing/static_bill.zig");
const server_state = @import("../runtime_state.zig");
const control_plane = @import("../scheduler/control_plane.zig");
const log = @import("../log.zig");

const ModelConfig = model_mod.ModelConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const BudgetRevise = control_plane.BudgetRevise;
const testing = std.testing;

/// Sizes the SSD budget for a model under a cache directory, null when the tier is off. `quiet` keeps the sizing
/// and refusal lines for a load: a re-arm check logs only when it arms.
pub const DiskResolver = @import("params.zig").DiskResolver;

/// What a model's prefix-cache attach is sized from: the resolvers and checkpoint limits, read alike
/// by the load and by a later re-arm of a tier the load declined. Per-model disk and RAM budgets live
/// on `config.prefix_cache.plan`.
pub const CacheAttach = struct {
    mem_resolver: ?control_plane.MemResolver,
    disk_resolver: ?DiskResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// How a re-arm reads the cache volume's free space.
    space_probe: disk_placement.SpaceProbeFn = disk_placement.volumeSpaceNear,
};

pub const AttachMode = enum { load, rearm };

/// The conversations a RAM-backed hot cache keeps (`control_plane.hotCacheMaxEntries`).
pub fn hotCacheMaxEntries(config: *const ModelConfig, max_kv_bytes: u64) u32 {
    return control_plane.hotCacheMaxEntries(max_kv_bytes, config.max_concurrent);
}

/// The stored-state layout the SSD namespace is keyed by: the loaded arch's own key, else the config's tag.
fn diskLayoutKey(allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, xfm: ?*trunk.Trunk) !?[]u8 {
    if (xfm) |x| if (try prefix_arch.diskLayoutKey(allocator, config, model_dir, x)) |key| return key;
    return if (config.cacheLayoutNamespace()) |tag| try allocator.dupe(u8, tag) else null;
}

/// The trunk takes a config copy before the cache budgets are resolved.
pub fn syncTrunkRam(x: *trunk.Trunk, config: *const ModelConfig) void {
    if (&x.config == config) return;
    const src = &config.prefix_cache;
    const dst = &x.config.prefix_cache;
    dst.plan.ram = src.plan.ram;
    if (src.hasResolvedRamBytes()) {
        dst.setResolvedRamBytes(src.resolvedRamBytes());
    } else {
        dst.clearResolvedRamBytes();
    }
    dst.setRamActive(src.isRamActive());
}

fn syncTrunkPrefixCache(entry: *LoadedModel, config: *const ModelConfig) void {
    const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    const x = xfm orelse return;
    if (&x.config == config) return;
    syncTrunkRam(x, config);
    x.config.prefix_cache.setDiskDeclined(config.prefix_cache.diskDeclined());
    x.config.prefix_cache.setDiskAsk(config.prefix_cache.diskAsk());
}

/// Brings up the model's SSD tier and the hot prefix cache hanging off it, and records tier state on
/// `config.prefix_cache`. `entry` has its config, path and handle. Infallible, as the load calls it
/// after the entry took its pointers: a tier that fails to come up is declined. A re-arm of a
/// declined tier logs nothing when it fails and leaves the config declined; one that finds the cache
/// built (a RAM tier) attaches the tier to it.
pub fn attachPrefixCache(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, mode: AttachMode) void {
    const config = entry.config.?;
    defer syncTrunkPrefixCache(entry, config);
    const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    const failed: log.Level = if (mode == .rearm) .debug else .warn;
    const disk_ask = bills_policy.diskAskFor(config);
    const ram_ask = bills_policy.ramAskFor(config);
    const disk_bytes = if (disk_ask.enabled()) disk_ask.bytes else 0;
    const plan_any = disk_ask.enabled() or ram_ask.enabled;
    const effective_stride = bills_policy.effectiveSsmCheckpointStride(p.ssm_checkpoint_stride, ram_ask.enabled, disk_bytes);
    // Hybrid recurrent archs are accepted iff `effective_stride > 0`: with per-stride SSM checkpoints we can
    // rewind both KV and SSM to a snapshotted prefix; without them we keep the single-slot path.
    const enable_ssm_cps = effective_stride > 0;
    const has_ssm_layers = config.full_attention_interval > 0;
    const disk_ok = !has_ssm_layers or enable_ssm_cps;
    const tp_slice = @import("../tp/slice_plan.zig");
    const tp_rs: tp_slice.RankSize = tp_slice.resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch .{ .rank = 0, .size = 1 };
    const tp_prefix_blocked = tp_rs.size > 1 and @import("../arch/config.zig").fact(config, "tp_prefix_cache_unsupported");
    const cache_applies = !tp_prefix_blocked and plan_any and
        prefix_arch.shouldUse(config, enable_ssm_cps);
    // The SSD tier comes up BEFORE anything is sized for it: whether this model has one decides its
    // RAM semantics (SSD-first or not), its bills and its checkpoint capture. A tier that was wanted
    // and did not come up (no room, an unreadable fingerprint, a failed init) is recorded on the config,
    // so every bill reads the same answer as `--prefix-cache-disk off`.
    var disk_tier: ?kv_disk_cache.DiskTier = null;
    if (mode == .load and disk_bytes == 0) {
        var off_buf: [96]u8 = undefined;
        if (disk_ask.explicit()) log.info("{s}\n", .{disk_placement.diskOffLine(&off_buf, 0, "", disk_ask.sourceName())});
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
            control_plane.callDiskResolver(resolve, config, base, disk_placement.tierBytes(io, base, fp), mode == .rearm) orelse break :attach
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
    config.prefix_cache.setDiskDeclined(disk_bytes > 0 and disk_tier == null);
    const disk_prefix_cache = disk_tier != null;
    const kvp_disk_only = if (disk_tier) |*tier| tier.kvp_required else false;
    const ram_backing: prefix_arch.RamBacking = if (xfm) |x| prefix_arch.ramBacking(x) else .snapshots;
    const snapshots_ram = cache_applies and ram_ask.enabled and ram_backing == .snapshots and !kvp_disk_only;
    const seats_ram = cache_applies and ram_ask.enabled and ram_backing == .seats;
    const ram_active = snapshots_ram or seats_ram;
    const traits = prefix_arch.traits(config, snapshots_ram);
    if (disk_tier) |*tier| {
        tier.cp_thin = traits.disk_cp_thin;
        tier.ssm_max_per_entry = traits.disk_ssm_max_per_entry;
        if (prefix_arch.ssdFirstActive(config, true, snapshots_ram)) {
            tier.hold_stride = settings.ssdHoldStride(config, effective_stride);
        }
        // Now that `grown` (`setDiskGrownSpec`) and `hold_stride` are configured: on cold load, defer
        // startup budget unlinks/thinning (`budget_deferred = true`) off the `/health 200` critical path
        // so the inference thread applies the cap cleanly on the first restore/store/refresh; on idle
        // `.rearm` (post-ready), enforce immediately.
        if (mode == .load and tier.entries.items.len > 0 and tier.max_bytes > 0) {
            tier.budget_deferred = true;
        } else {
            tier.enforceBudget();
        }
    }
    if (cache_applies and (ram_active or disk_prefix_cache)) {
        if (entry.prefix_cache == null) {
            // The weights are resident here, so the resolver's active-memory read is honest.
            // Disk-only mode retains no reusable KV in RAM, so it asks for no RAM budget.
            var ssd_idle_mem: u64 = 0;
            const clamped_prefix_mem = control_plane.hotCacheMemForLoad(ram_active, p.mem_resolver, config, ram_ask.bytes, &ssd_idle_mem);
            if (seats_ram) {
                log.info("Allocating {d:.1} GB RAM for the prefix cache ({s})\n", .{ @as(f64, @floatFromInt(clamped_prefix_mem)) / (1024.0 * 1024.0 * 1024.0), ram_ask.sourceName() });
                entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(allocator, 0, 0);
                entry.prefix_cache.?.seats_ram_enabled = true;
                entry.prefix_cache.?.seat_ram_cap = clamped_prefix_mem;
                config.prefix_cache.setResolvedRamBytes(clamped_prefix_mem);
                config.prefix_cache.setRamActive(true);
            } else {
                if (snapshots_ram) {
                    // On an SSD-first arch `--prefix-cache-mem` is the idle allowance beside the live session.
                    const ram_bytes = if (prefix_arch.ssdFirstActive(config, disk_prefix_cache, snapshots_ram)) ssd_idle_mem else clamped_prefix_mem;
                    log.info("Allocating {d:.1} GB RAM for the prefix cache ({s})\n", .{ @as(f64, @floatFromInt(ram_bytes)) / (1024.0 * 1024.0 * 1024.0), ram_ask.sourceName() });
                    if (!config.prefix_cache.hasResolvedRamBytes()) config.prefix_cache.setResolvedRamBytes(ram_bytes);
                    config.prefix_cache.setRamActive(true);
                } else {
                    config.prefix_cache.setRamActive(false);
                    config.prefix_cache.clearResolvedRamBytes();
                }
                entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(
                    allocator,
                    if (snapshots_ram) hotCacheMaxEntries(config, clamped_prefix_mem) else 0,
                    clamped_prefix_mem,
                );
            }
            entry.prefix_cache.?.qsa_history_required = traits.qsa_history_required;
            entry.prefix_cache.?.cp_thin = traits.ram_cp_thin;
            entry.prefix_cache.?.ssd_idle_mem = ssd_idle_mem;
        } else if (ram_active and mode == .rearm) {
            // The RAM cache was built while the SSD tier was declined (so `ssd_idle_mem` resolved to 0 under
            // non-SSD-first semantics). Re-resolve now that `disk_declined` is cleared so SSD-first
            // `spillIdleEntries` keeps the configured RAM idle allowance.
            const hc = &entry.prefix_cache.?;
            var ssd_idle_mem: u64 = 0;
            const budget = if (p.mem_resolver) |resolve|
                control_plane.callMemResolver(resolve, config, ram_ask.bytes, .{ .exclude_bytes = if (seats_ram) @import("../arch/sched_parked.zig").parkedBesideLive(entry) else hc.residentBytes(), .quiet = true }, &ssd_idle_mem)
            else
                ram_ask.bytes;
            if (seats_ram) {
                hc.seat_ram_cap = budget;
                config.prefix_cache.setResolvedRamBytes(budget);
            } else {
                hc.setBudget(budget);
                hc.ssd_idle_mem = ssd_idle_mem;
            }
            hc.qsa_history_required = traits.qsa_history_required;
            hc.cp_thin = traits.ram_cp_thin;
            if (!seats_ram) static_bill.syncParked(entry);
        } else if (mode == .rearm and kvp_disk_only) {
            const hc = &entry.prefix_cache.?;
            hc.clearRamEntries("offloaded KV now uses SSD sidecars");
            hc.ram_enabled = false;
            hc.max_entries = 0;
            hc.max_kv_bytes = 0;
            hc.ssd_idle_mem = 0;
            config.prefix_cache.setRamActive(false);
            config.prefix_cache.clearResolvedRamBytes();
            static_bill.syncParked(entry);
        }
        if (snapshots_ram) entry.prefix_cache.?.setMaxEntries(hotCacheMaxEntries(config, entry.prefix_cache.?.max_kv_bytes));
        // On the ledger a session a request stays in RAM for its next turn, as parked bytes admission takes back.
        entry.prefix_cache.?.session_floor = if (config.static_ledger != null) config.max_concurrent else 1;
        if (disk_tier) |tier| {
            entry.prefix_cache.?.disk = tier;
            // Published at attach: a model owns its namespace while it loads, before the publisher reads it ready.
            const d = &entry.prefix_cache.?.disk.?;
            entry.disk_stats.publish(.{
                .budget = d.max_bytes,
                .used = d.diskBytes(),
                .entries = @intCast(d.entryCount()),
                .namespace = disk_placement.namespaceOfRoot(d.root, d.private_root),
            });
        }
        entry.prefix_cache.?.arrays_on = prefix_arch.arraysOn(config);
        if (entry.prefix_cache.?.disk) |*d| {
            d.arrays_on = entry.prefix_cache.?.arrays_on;
            d.qsa_history_required = entry.prefix_cache.?.qsa_history_required;
        }
        // SSD-first: arch + env switch + a live disk tier (attached above); without one qwen4_exp takes the RAM arm.
        entry.prefix_cache.?.ssd_first = prefix_arch.ssdFirstActive(
            config,
            entry.prefix_cache.?.disk != null,
            snapshots_ram,
        );
        // Lazy / on-eviction SSD persistence for RAM-backed entries (disabled when RAM is off, under SSD-first,
        // or when SUSHI_PREFIX_DISK_WRITE_THROUGH=1 forces eager write-through).
        entry.prefix_cache.?.lazy_disk_persist = prefix_cache_mod.lazyDiskPersistActive(
            entry.prefix_cache.?.disk != null,
            entry.prefix_cache.?.ram_enabled,
            entry.prefix_cache.?.ssd_first,
        );
        if (mode == .rearm and entry.prefix_cache.?.lazyDiskPersist()) {
            const hc = &entry.prefix_cache.?;
            const d = &hc.disk.?;
            for (hc.entries.items) |*e| {
                if (e.isDiskDirty() or e.checkout != null) continue;
                const text_len = prefix_cache_mod.diskTextLen(e.tokens.len, e.vision_key, e.media_start);
                if (text_len < kv_disk_cache.MIN_PERSIST_TOKENS) continue;
                if (e.diskRestored()) |r| if (e.tokens.len <= r.rows) continue;
                const stamp = prefix_cache_mod.MediaStamp.of(e.vision_key, e.media_start);
                const media: kv_disk_cache.DiskTier.CommitMedia = .{ .key = stamp.key, .start = stamp.start };
                const covered_on_disk = d.fullPrefixEntryIdMedia(e.snapshot.entries, e.snapshot.step, e.tokens[0..text_len], e.has_tools, e.snapshot.config, media) != null;
                if (covered_on_disk) continue;
                e.disk_sync.markPending();
                hc.lazy_deferred_commits += 1;
            }
        }
        // Every tier writes off the inference thread, so a commit lands whole after the response.
        if (entry.prefix_cache.?.disk) |*d| {
            d.writer_permit_bytes = server_state.shared().disk_writer_permit_bytes;
            d.enableBackgroundWriter();
        }
        if (entry.prefix_cache.?.ssd_first) {
            entry.prefix_cache.?.disk.?.ssd_first = true;
            entry.prefix_cache.?.disk.?.hold_stride = settings.ssdHoldStride(config, effective_stride);
            if (traits.holds_off_grid_points) {
                entry.prefix_cache.?.disk.?.held_cap = bills_policy.heldPointsBudget(config);
                entry.prefix_cache.?.disk.?.held_slack = bills_policy.heldPointBytes(config);
            }
            // Startup sweep of strays + root-wide LRU across sibling fingerprints off `/health 200` on load.
            if (mode == .load) {
                entry.prefix_cache.?.disk.?.startBackgroundSiblingSweep();
            } else {
                entry.prefix_cache.?.disk.?.sweepSiblings();
            }
        }
        entry.ssm_checkpoint_stride = effective_stride;
        const cp_max = prefix_arch.checkpointMax(config, p.ssm_checkpoint_max);
        entry.ssm_checkpoint_max = cp_max;
        // The cache re-applies the cap after a replace-path merge; without this
        // it defaults to 0 (unlimited) and multi-turn entries grow unbounded.
        entry.prefix_cache.?.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(config, p.ssm_checkpoint_max);
        entry.prefix_cache.?.lean_points = prefix_arch.leanPoints(config);
        if (mode == .rearm and seats_ram) {
            // Evict only once the rearmed tier is fully armed (writer, ssd_first, checkpoint limits).
            const turn = arch_handle.turnFor(entry.handle, entry.config);
            defer turn.end();
            control_plane.enforceSeatBudget(entry);
            static_bill.syncParked(entry);
        }
    } else if (entry.prefix_cache == null) {
        entry.ssm_checkpoint_stride = 0;
        config.prefix_cache.setRamActive(false);
        config.prefix_cache.clearResolvedRamBytes();
    }
}

/// Attaches the SSD tier a load declined, on the inference thread with no request holding the model: the tier, the
/// cache that hangs off it if the load built none, and the bill, which reads `prefix_cache.disk_declined`. Quiet
/// until it arms; true when it did. A non-explicit ask waits for the volume to leave room above the reserve.
pub fn rearmDiskTier(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, why: []const u8) bool {
    const config = entry.config orelse return false;
    defer syncTrunkPrefixCache(entry, config);
    if (!config.prefix_cache.diskDeclined()) return false;
    if (config.prefix_cache.stamped) {
        config.prefix_cache.setDiskAsk(settings_resolve.diskCacheAsk(config));
    }
    const ask = bills_policy.diskAskFor(config);
    if (!ask.enabled()) {
        config.prefix_cache.setDiskDeclined(false);
        return false;
    }
    if (!ask.explicit()) {
        const base = disk_placement.defaultBaseDir(allocator) catch return false;
        defer allocator.free(base);
        if (p.space_probe(base)) |v| if (disk_placement.freeDiskRoom(v.free) == 0) return false;
    }
    attachPrefixCache(allocator, io, entry, p, .rearm);
    if (config.prefix_cache.diskDeclined()) return false;
    const d = &entry.prefix_cache.?.disk.?;
    log.info("[disk-cache] re-armed ({s}): {d:.1} GB at {s}\n", .{ why, @as(f64, @floatFromInt(d.max_bytes)) / (1024.0 * 1024.0 * 1024.0), d.root });
    return true;
}

// ── Prefix-cache attach tests ──

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// A one-shard model dir and a private cache dir (`SUSHI_PREFIX_CACHE_DIR`) under a tmp dir, and a stub entry.
pub const AttachFixture = struct {
    tmp: std.testing.TmpDir,
    reg: *ModelRegistry,
    entry: *LoadedModel,
    config: ModelConfig = .{},
    cache_dir: [:0]u8,

    pub fn init(self: *AttachFixture) !void {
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

    pub fn deinit(self: *AttachFixture) void {
        _ = unsetenv("SUSHI_PREFIX_CACHE_DIR");
        if (self.entry.prefix_cache) |*hc| hc.deinit();
        self.entry.prefix_cache = null;
        self.entry.config = null;
        self.reg.deinit();
        testing.allocator.free(self.cache_dir);
        self.tmp.cleanup();
    }

    pub fn settings() CacheAttach {
        return .{ .mem_resolver = null, .disk_resolver = null, .ssm_checkpoint_stride = 0, .ssm_checkpoint_max = 16 };
    }

    pub fn setPlan(self: *AttachFixture, ram_enabled: bool, ram_bytes: u64, disk_bytes: u64) void {
        const disk_ask: @import("../prefix_policy.zig").DiskCacheAsk = .{
            .mode = if (disk_bytes == 0) .off else .cap,
            .bytes = disk_bytes,
            .source = .flag,
        };
        self.config.prefix_cache.plan = .{
            .disk = disk_ask,
            .ram = .{
                .enabled = ram_enabled,
                .bytes = ram_bytes,
                .source = if (ram_enabled) .flag else .default,
            },
        };
        self.config.prefix_cache.setDiskAsk(disk_ask);
        self.config.prefix_cache.stamped = true;
    }
};

test "attachPrefixCache: SSD-only builds a tier-only cache with the tier's policy and a started writer" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.setPlan(false, 0, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);

    try testing.expect(!f.config.prefix_cache.diskDeclined());
    const hc = &f.entry.prefix_cache.?;
    const disk = &hc.disk.?;
    try testing.expect(!hc.ram_enabled);
    try testing.expectEqual(@as(u64, 1 << 30), disk.max_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), disk.operator_cap);
    try testing.expectEqual(prefix_arch.ssdFirstActive(&f.config, true, false), hc.ssd_first);
    try testing.expectEqual(hc.ssd_first, disk.ssd_first);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(server_state.shared().disk_writer_permit_bytes, disk.writer_permit_bytes);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY), disk.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, disk.cp_thin);
    try testing.expectEqual(trunk.ThinPolicy.min_span, hc.cp_thin);
    try testing.expectEqual(@as(u32, 16), f.entry.ssm_checkpoint_max);
    try testing.expectEqual(@as(u32, 16), hc.ssm_checkpoint_max);
}

test "attachPrefixCache: at a load, an allocation that fails in the tier's grown-state spec leaves the tier declined, never an error after the load published its pointers" {
    if (!@import("../arch/meta.zig").has("dsv41")) return error.SkipZigTest;
    var induced: usize = 0;
    for (0..256) |fail_at| {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        try arch_config.populateReleaseOwn(&f.config, "dsv41");
        f.setPlan(false, 0, 1 << 30);
        var s = AttachFixture.settings();
        s.ssm_checkpoint_stride = 512;
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        attachPrefixCache(failing.allocator(), testing.io, f.entry, s, .load);
        if (!failing.has_induced_failure) break;
        induced += 1;
        try testing.expectEqual(f.entry.prefix_cache == null, f.config.prefix_cache.diskDeclined());
    }
    try testing.expect(induced > 0);
}

test "attachPrefixCache: a tier attached at a load publishes its namespace, so the loading model owns it before it is ready" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.setPlan(false, 0, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    const disk = &f.entry.prefix_cache.?.disk.?;
    const ns = disk_placement.namespaceOfRoot(disk.root, disk.private_root);
    try testing.expect(ns != 0);
    try testing.expectEqual(ns, f.entry.disk_stats.snapshot().namespace);
}

test "attachPrefixCache: RAM beside the tier keeps the RAM cache and the legacy checkpoint cap" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.setPlan(true, 1 << 30, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);

    try testing.expect(!f.config.prefix_cache.diskDeclined());
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ram_enabled);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY_LEGACY), hc.disk.?.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.oldest, hc.disk.?.cp_thin);
    try testing.expect(!hc.ssd_first);
}

test "attachPrefixCache: without a RAM byte budget the count cap is the model's max_concurrent, and a reload takes the new count" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var l: @import("../billing/ledger.zig").Ledger = .{};
    f.config.static_ledger = &l;
    defer f.config.static_ledger = null;
    f.setPlan(true, 0, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.session_floor);

    f.config.max_concurrent = 3;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.session_floor);
}

test "attachPrefixCache: a RAM byte budget decouples the count cap from max_concurrent so the budget is the RAM ceiling" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.setPlan(true, 1 << 30, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    const hc = &f.entry.prefix_cache.?;
    try testing.expectEqual(@as(u64, 1 << 30), hc.max_kv_bytes);
    try testing.expectEqual(@as(u32, 128), hc.max_entries);
    try testing.expectEqual(@as(u32, 1), f.config.max_concurrent);

    f.config.max_concurrent = 8;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expectEqual(@as(u32, 128), hc.max_entries);

    f.config.max_concurrent = 64;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expectEqual(@as(u32, 256), hc.max_entries);
}

test "attachPrefixCache: hotCacheMaxEntries keeps a byte-budgeted cache above max_concurrent and a bare one at it" {
    var config = ModelConfig{ .max_concurrent = 8 };
    try testing.expectEqual(@as(u32, 8), hotCacheMaxEntries(&config, 0));
    try testing.expectEqual(@as(u32, 128), hotCacheMaxEntries(&config, 4 << 30));
    config.max_concurrent = 1;
    try testing.expectEqual(@as(u32, 1), hotCacheMaxEntries(&config, 0));
    try testing.expectEqual(@as(u32, 128), hotCacheMaxEntries(&config, 4 << 30));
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
    f.setPlan(true, 0, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    try testing.expectEqual(@as(usize, 4), hc.entries.items.len);

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 4), hc.entries.items[0].tokens[0]);
}

test "attachPrefixCache: a shrink leaves a conversation a live slot has checked out" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.max_concurrent = 4;
    f.setPlan(true, 0, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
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
    f.setPlan(false, 0, 1 << 30);
    var s = AttachFixture.settings();
    s.disk_resolver = control_plane.wrapDiskResolver(Refuse.resolve);
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expect(f.entry.prefix_cache == null);

    f.setPlan(true, 1 << 30, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expect(f.entry.prefix_cache.?.ram_enabled);
    try testing.expect(f.entry.prefix_cache.?.disk == null);
    try testing.expect(!f.entry.prefix_cache.?.ssd_first);
}

test "attachPrefixCache: an SSD ask of zero declines nothing and builds no SSD-only cache" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.setPlan(false, 0, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expect(!f.config.prefix_cache.diskDeclined());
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

/// A load that declined its SSD tier (the resolver refused), with a volume probe of `free`.
fn declinedFixture(f: *AttachFixture, ram: bool, ram_bytes: u64, free: u64) !CacheAttach {
    const disk_ask: @import("../prefix_policy.zig").DiskCacheAsk = .{ .mode = .auto, .bytes = 1 << 30, .source = .default };
    f.config.prefix_cache.plan = .{
        .disk = disk_ask,
        .ram = .{ .enabled = ram, .bytes = ram_bytes, .source = if (ram) .flag else .default },
    };
    f.config.prefix_cache.setDiskAsk(disk_ask);
    f.config.prefix_cache.stamped = true;
    var s = AttachFixture.settings();
    s.disk_resolver = control_plane.wrapDiskResolver(RoomProbe.refuse);
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    try testing.expect(f.config.prefix_cache.diskDeclined());
    RoomProbe.free = free;
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    return s;
}

test "rearmDiskTier: a declined SSD tier stays off without room above the reserve and arms when it returns" {
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var s = try declinedFixture(&f, false, 0, disk_placement.DISK_FREE_RESERVE);

    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expect(f.entry.prefix_cache == null);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = control_plane.wrapDiskResolver(RoomProbe.refuse);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expect(f.entry.prefix_cache == null);

    s.disk_resolver = null;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache.diskDeclined());
    const disk = &f.entry.prefix_cache.?.disk.?;
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, disk.max_bytes);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(f.entry.prefix_cache.?.ssd_first, disk.ssd_first);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
}

test "rearmDiskTier: an SSD size named in settings arms a declined tier on a full volume, a size of zero clears decline without arming" {
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        const s = try declinedFixture(&f, false, 0, 0);
        try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(f.config.prefix_cache.diskDeclined());

        server_state.setServerDiskCacheGb(0);
        try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(!f.config.prefix_cache.diskDeclined());
        try testing.expect(!bills_policy.diskAskFor(&f.config).enabled());
        try testing.expect(f.entry.prefix_cache == null);
    }

    {
        server_state.setServerDiskCacheGb(null);
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        const s = try declinedFixture(&f, false, 0, 0);
        server_state.setServerDiskCacheGb(2);
        try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(!f.config.prefix_cache.diskDeclined());
        try testing.expectEqual(@as(u64, 2 << 30), f.entry.prefix_cache.?.disk.?.max_bytes);
    }
}

test "rearmDiskTier: a RAM cache the load built keeps its object and entries when the tier joins it" {
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, true, 1 << 30, disk_placement.DISK_FREE_RESERVE + (8 << 30));
    const before = &f.entry.prefix_cache.?;
    try testing.expect(before.disk == null);

    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expectEqual(before, &f.entry.prefix_cache.?);
    try testing.expect(before.ram_enabled);
    try testing.expect(before.disk != null);
    try testing.expectEqual(prefix_arch.ssdFirstActive(&f.config, true, true), before.ssd_first);
}

test "rearmDiskTier: re-resolves ssd_idle_mem when SSD-first arms onto an existing RAM cache" {
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    const Resolver = struct {
        fn resolve(cfg: *ModelConfig, asked: u64, _: BudgetRevise, ssd_idle_out: *u64) u64 {
            // Mirror production `resolvePrefixCacheMem`: idle allowance is only nonzero once SSD is active.
            ssd_idle_out.* = if (cfg.prefix_cache.diskDeclined()) 0 else asked;
            return asked;
        }
    };
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    if (@import("../arch/meta.zig").ofModelType("deepseek_v41") != null) {
        f.config.model_type = "deepseek_v41";
    }
    f.config.prefix_cache.plan = .{
        .disk = .{ .mode = .auto, .bytes = 1 << 30, .source = .default },
        .ram = .{ .enabled = true, .bytes = 256 << 20, .source = .flag },
    };
    f.config.prefix_cache.stamped = true;
    var s = AttachFixture.settings();
    s.mem_resolver = control_plane.wrapMemResolver(Resolver.resolve);
    s.disk_resolver = control_plane.wrapDiskResolver(RoomProbe.refuse);
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expectEqual(@as(u64, 0), f.entry.prefix_cache.?.ssd_idle_mem);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache.diskDeclined());
    try testing.expectEqual(@as(u64, 256 << 20), f.entry.prefix_cache.?.ssd_idle_mem);
}

test "rearmDiskTier: per-model prefix_cache_disk_gb arms a declined auto tier on a full volume, and lowering or disabling a declined explicit cap stops retrying the old cap" {
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    // (a) Declined .auto model on a full volume given explicit per-model 4 GiB now arms cleanly.
    {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        const s = try declinedFixture(&f, false, 0, 0);
        try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        f.config.prefix_cache.setModelDiskGb(4);
        try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(!f.config.prefix_cache.diskDeclined());
        try testing.expectEqual(@as(u64, 4 << 30), f.entry.prefix_cache.?.disk.?.max_bytes);
        try testing.expectEqual(@as(u64, 4 << 30), bills_policy.diskAskFor(&f.config).bytes);
    }

    // (b1) Declined explicit 500 GiB model lowered to 5 GiB re-resolves and arms at 5 GiB instead of retrying 500 GiB.
    const CapGate = struct {
        var calls: u32 = 0;
        var last_bytes: u64 = 0;
        fn resolve(cfg: *ModelConfig, _: []const u8, _: u64, _: bool) ?disk_placement.DefaultDiskBudget {
            calls += 1;
            const ask = bills_policy.diskAskFor(cfg);
            last_bytes = ask.bytes;
            if (ask.bytes > (10 << 30)) return null;
            return .{ .bytes = ask.bytes, .bound = .flag, .cap = ask.bytes };
        }
    };
    {
        CapGate.calls = 0;
        CapGate.last_bytes = 0;
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.overrides.prefix_cache_disk_gb = 500;
        settings_resolve.resolvePrefixCache(&f.config);
        var s = AttachFixture.settings();
        s.disk_resolver = control_plane.wrapDiskResolver(CapGate.resolve);
        attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
        try testing.expect(f.config.prefix_cache.diskDeclined());
        try testing.expectEqual(@as(u64, 500 << 30), CapGate.last_bytes);

        f.config.prefix_cache.setModelDiskGb(5);
        try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(!f.config.prefix_cache.diskDeclined());
        try testing.expectEqual(@as(u64, 5 << 30), CapGate.last_bytes);
        try testing.expectEqual(@as(u64, 5 << 30), f.entry.prefix_cache.?.disk.?.max_bytes);
        // Load-time override stays immutable while live atomic override carries 5 GiB.
        try testing.expectEqual(@as(?u32, 500), f.config.overrides.prefix_cache_disk_gb);
        try testing.expectEqual(@as(?u32, 5), f.config.prefix_cache.modelDiskGbOr(f.config.overrides.prefix_cache_disk_gb));
    }

    // (b2) Declined explicit 500 GiB model set to 0 clears disk_declined and stops retrying 500 GiB.
    {
        CapGate.calls = 0;
        CapGate.last_bytes = 0;
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.overrides.prefix_cache_disk_gb = 500;
        settings_resolve.resolvePrefixCache(&f.config);
        var s = AttachFixture.settings();
        s.disk_resolver = control_plane.wrapDiskResolver(CapGate.resolve);
        attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
        try testing.expect(f.config.prefix_cache.diskDeclined());
        const calls_after_load = CapGate.calls;

        f.config.prefix_cache.setModelDiskGb(0);
        try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expect(!f.config.prefix_cache.diskDeclined());
        try testing.expect(!bills_policy.diskAskFor(&f.config).enabled());
        try testing.expectEqual(calls_after_load, CapGate.calls);
        try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
        try testing.expectEqual(calls_after_load, CapGate.calls);
    }
}

test "attachPrefixCache: lazy_disk_persist arms for RAM+SSD non-SSD-first, disables for SSD-only and write-through override" {
    const saved_wt = prefix_cache_mod.shared().disk_write_through_override;
    defer prefix_cache_mod.shared().disk_write_through_override = saved_wt;
    prefix_cache_mod.shared().disk_write_through_override = false;

    // 1. RAM + SSD, non-SSD-first -> lazy_disk_persist enabled.
    {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.setPlan(true, 1 << 30, 1 << 30);
        attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
        const hc = &f.entry.prefix_cache.?;
        try testing.expect(hc.ram_enabled);
        try testing.expect(!hc.ssd_first);
        try testing.expect(hc.lazy_disk_persist);
        try testing.expect(hc.lazyDiskPersist());
    }

    // 2. RAM off (prefix_cache_mem_gb == 0, SSD-only) -> lazy_disk_persist disabled (write-through).
    {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.setPlan(false, 0, 1 << 30);
        attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
        const hc = &f.entry.prefix_cache.?;
        try testing.expect(!hc.ram_enabled);
        try testing.expect(!hc.lazy_disk_persist);
        try testing.expect(!hc.lazyDiskPersist());
    }

    // 3. Explicit write-through override (`SUSHI_PREFIX_DISK_WRITE_THROUGH=1`) -> lazy_disk_persist disabled.
    {
        prefix_cache_mod.shared().disk_write_through_override = true;
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.setPlan(true, 1 << 30, 1 << 30);
        attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
        const hc = &f.entry.prefix_cache.?;
        try testing.expect(hc.ram_enabled);
        try testing.expect(!hc.ssd_first);
        try testing.expect(!hc.lazy_disk_persist);
        try testing.expect(!hc.lazyDiskPersist());
    }
}

test "rearmDiskTier: marks pre-existing eligible RAM entries disk_dirty when arming lazy_disk_persist" {
    const mlx = @import("../tensor.zig");
    const saved_wt = prefix_cache_mod.shared().disk_write_through_override;
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        prefix_cache_mod.shared().disk_write_through_override = saved_wt;
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    prefix_cache_mod.shared().disk_write_through_override = false;
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    const cpu = mlx.gpuStream();
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, true, 1 << 30, disk_placement.DISK_FREE_RESERVE + (8 << 30));
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ram_enabled);
    try testing.expect(hc.disk == null);
    try testing.expect(!hc.lazy_disk_persist);

    // Commit a >= 512 token entry into RAM while SSD tier is declined (`disk == null`).
    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(6000 + i);
    var kv = try trunk.KVCache.init(testing.allocator, 2);
    defer kv.deinit();
    try @import("../prefix_cache_helpers_test.zig").testFillCache(&kv, cpu, 2, toks.len);
    _ = try hc.commit(&kv, &toks, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());

    // Re-arm attaches SSD and enables lazy persistence.
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(hc.disk != null);
    try testing.expect(hc.lazyDiskPersist());

    // Shutdown/eviction flush must persist the pre-rearm RAM entry to the newly-attached SSD tier.
    hc.flushDirtyEntries(cpu, "shutdown");
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
}

test "attachPrefixCache: static-ledger SSD-first load preserves requested ssd_idle_mem and re-arms cleanly" {
    if (@import("../arch/meta.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const saved_over = prefix_cache_mod.shared().ssd_first_override;
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        prefix_cache_mod.shared().ssd_first_override = saved_over;
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    prefix_cache_mod.shared().ssd_first_override = true;
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    const LedgerResolver = struct {
        fn resolve(cfg: *ModelConfig, asked: u64, _: BudgetRevise, ssd_idle_out: *u64) u64 {
            ssd_idle_out.* = bills_policy.staticLedgerSsdIdleMem(cfg, asked);
            cfg.prefix_cache.setResolvedRamBytes(asked);
            return asked;
        }
    };

    const ask: u64 = 4 << 30;
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var l: @import("../billing/ledger.zig").Ledger = .{};
    f.config.static_ledger = &l;
    defer f.config.static_ledger = null;
    f.config.model_type = "qwen4_exp";
    f.config.max_concurrent = 4;

    // 1. Disk initially declined: ssd_idle_mem is 0 while disk is off.
    f.config.prefix_cache.plan = .{
        .disk = .{ .mode = .auto, .bytes = 20 << 30, .source = .default },
        .ram = .{ .enabled = true, .bytes = ask, .source = .flag },
    };
    f.config.prefix_cache.stamped = true;
    var s = AttachFixture.settings();
    s.mem_resolver = control_plane.wrapMemResolver(LedgerResolver.resolve);
    s.disk_resolver = control_plane.wrapDiskResolver(RoomProbe.refuse);
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    try testing.expect(f.config.prefix_cache.diskDeclined());
    try testing.expectEqual(@as(u64, 0), f.entry.prefix_cache.?.ssd_idle_mem);
    try testing.expectEqual(@as(u32, 4), f.entry.prefix_cache.?.session_floor);

    // 2. Re-arm attaches the SSD tier: ssd_idle_mem resolves to requested (4 GiB), not 0.
    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache.diskDeclined());
    try testing.expect(f.entry.prefix_cache.?.ssd_first);
    try testing.expectEqual(ask, f.entry.prefix_cache.?.ssd_idle_mem);
    try testing.expectEqual(ask, f.entry.prefix_cache.?.max_kv_bytes);
}

test "prefix attach: load mode defers startup enforceBudget and runs background sibling sweep with safe deinit join" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.model_type = "qwen4_exp";
    f.setPlan(false, 0, 1 << 30);

    // First attach to determine the real fingerprint directory and create an entry + stray sibling file.
    var s = AttachFixture.settings();
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    const tier_root = try testing.allocator.dupe(u8, f.entry.prefix_cache.?.disk.?.root);
    defer testing.allocator.free(tier_root);
    // Write a valid persisted entry via DiskTier so re-attaching scans >= 1 entry.
    {
        const d = &f.entry.prefix_cache.?.disk.?;
        const id = try d.claimEntryId();
        var ep = try @import("../kv_disk_types.zig").EntryPath.init(d.root, id);
        var tok_bytes: [16 * 4]u8 = @splat(0);
        try d.fs.writeInPlace(try ep.file("tokens.bin"), &tok_bytes, .meta);
        try d.fs.writeInPlace(try ep.chunk(0), "abcdefgh", .kv);
        var meta_buf: [256]u8 = undefined;
        const meta = try std.fmt.bufPrint(&meta_buf, "{{\"v\":2,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":{d},\"inherited_chunks\":0,\"bytes\":72,\"chunk_bytes\":[8],\"ssm\":[]}}", .{d.chunk_tokens});
        try d.fs.writeInPlace(try ep.file("meta.json"), meta, .meta);
        d.joinSiblingSweep();
    }
    f.entry.prefix_cache.?.deinit();
    f.entry.prefix_cache = null;

    // Re-attach on `.load`: scanned entry sets `budget_deferred = true` (avoiding synchronous unlinks before /health 200)
    // and spawns background sibling sweep cleanly joined on `deinit()`.
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);
    const d2 = &f.entry.prefix_cache.?.disk.?;
    try testing.expectEqual(@as(usize, 1), d2.entries.items.len);
    try testing.expect(d2.budget_deferred);
    d2.joinSiblingSweep();
    try testing.expectEqualStrings(tier_root, d2.root);
    // Calling `enforceBudget()` clears `budget_deferred`.
    d2.enforceBudget();
    try testing.expect(!d2.budget_deferred);
}

test "rearmDiskTier: media identity distinguishes foreign vision disk entries from text-only and same-vision RAM entries" {
    const mlx = @import("../tensor.zig");
    try mlx.requireGpu();
    const saved_wt = prefix_cache_mod.shared().disk_write_through_override;
    const saved_disk_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv_disk = server_state.serverDiskCacheGb();
    defer {
        prefix_cache_mod.shared().disk_write_through_override = saved_wt;
        server_state.shared().prefix_cache_disk_flag = saved_disk_flag;
        server_state.setServerDiskCacheGb(saved_srv_disk);
    }
    prefix_cache_mod.shared().disk_write_through_override = false;
    server_state.shared().prefix_cache_disk_flag = null;
    server_state.setServerDiskCacheGb(null);

    const s_gpu = mlx.gpuStream();
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();

    var toks_a: [512]u32 = undefined;
    var toks_b: [512]u32 = undefined;
    for (0..512) |i| {
        toks_a[i] = @intCast(7100 + i);
        toks_b[i] = @intCast(9100 + i);
    }
    var kv = try trunk.KVCache.init(testing.allocator, 2);
    defer kv.deinit();
    try @import("../prefix_cache_helpers_test.zig").testFillCache(&kv, s_gpu, 2, 512);

    // Seed the fingerprint's SSD tier with a vision entry for `toks_a` and a text-only entry for `toks_b`.
    f.setPlan(true, 1 << 30, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    {
        const d = &f.entry.prefix_cache.?.disk.?;
        try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, try d.appendCommitWith(.{
            .kv_entries = kv.entries,
            .step = kv.step,
            .config = kv.config,
            .tokens = &toks_a,
            .has_tools = false,
            .vision_key = 0xAAAA_BBBB_CCCC_DDDD,
            .media_start = 0,
        }, s_gpu, .{ .whole = true }));
        try testing.expectEqual(kv_disk_cache.PersistOutcome.persisted, try d.appendCommitWith(.{
            .kv_entries = kv.entries,
            .step = kv.step,
            .config = kv.config,
            .tokens = &toks_b,
            .has_tools = false,
            .vision_key = 0,
            .media_start = null,
        }, s_gpu, .{ .whole = true }));
        d.drainWriter();
    }
    f.entry.prefix_cache.?.deinit();
    f.entry.prefix_cache = null;

    // Reload with SSD declined, commit text-only `toks_a`, same-vision `toks_a`, and text-only `toks_b` into RAM.
    const cfg_s = try declinedFixture(&f, true, 1 << 30, disk_placement.DISK_FREE_RESERVE + (8 << 30));
    const hc = &f.entry.prefix_cache.?;
    _ = try hc.commit(&kv, &toks_a, false);
    _ = try hc.commitWithMediaState(&kv, &toks_a, false, 0xAAAA_BBBB_CCCC_DDDD, 0, 0, null, null, toks_a.len);
    _ = try hc.commit(&kv, &toks_b, false);
    try testing.expectEqual(@as(usize, 3), hc.entryCount());

    // Re-arming must mark text-only `toks_a` dirty (not covered by the foreign vision disk entry),
    // while keeping same-vision `toks_a` and text-only `toks_b` clean.
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, cfg_s, "test"));
    try testing.expect(hc.entries.items[0].isDiskDirty());
    try testing.expect(!hc.entries.items[1].isDiskDirty());
    try testing.expect(!hc.entries.items[2].isDiskDirty());
    try testing.expectEqual(@as(u64, 1), hc.lazy_deferred_commits);
}

test "attachPrefixCache mirrors tier state to a separate trunk config" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var xfm: trunk.Trunk = undefined;
    xfm.config = f.config;
    xfm.expert_stream = null;
    xfm.arch_state = .{};
    f.entry.handle = arch_handle.fixtureHandle(&xfm);
    defer f.entry.handle = null;

    // Decline disk before layout discovery: a stub trunk has no loaded weights.
    f.config.full_attention_interval = 1;
    f.setPlan(false, 0, 1 << 30);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    const cache = &xfm.config.prefix_cache;
    try testing.expect(cache.diskDeclined());
    try testing.expectEqual(f.config.prefix_cache.diskAsk(), cache.diskAsk());

    f.config.full_attention_interval = 0;
    f.setPlan(true, 1 << 30, 0);
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(), .load);
    try testing.expect(cache.isRamActive());
    try testing.expect(!cache.diskDeclined());
    try testing.expectEqual(f.config.prefix_cache.plan.ram, cache.plan.ram);
    try testing.expectEqual(@as(u64, 1 << 30), cache.resolvedRamBytes());
}
