//! Acyclic control-plane logic for the scheduler: unified `AdminCmd` queue (`load_model`, `unload_model`,
//! `prefix_admin`), hot-cache budget/residency/disk-stat publishing, declined SSD-tier re-arming,
//! idle GPU warming, and resident live-state / imatrix flushes.
//! Never imports `scheduler.zig`, `server.zig`, `model_load.zig`, `bills.zig`, or `static_bill.zig`.

const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const chat_mod = @import("../text_chat.zig").chat;
const catalog_mod = @import("../checkpoint_catalog.zig");
const disk_placement = @import("../disk_placement_client.zig");
const err_name = @import("../err_name.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const metrics_mod = @import("../metrics.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const sched_policy = @import("../sched_policy.zig");
const services_mod = @import("services.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const trunk = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

const LoadedModel = model_registry_mod.LoadedModel;
const ModelRegistry = model_registry_mod.ModelRegistry;

pub const load_refusal_cap = 2048;
pub const budget_revise_window_ns: u64 = 10 * std.time.ns_per_s;

/// How a budget resolve differs from the load-time one: the cache's own resident bytes
/// are excluded from the machine read, and the resolver keeps quiet (`setBudget` logs).
pub const BudgetRevise = struct {
    exclude_bytes: u64 = 0,
    quiet: bool = false,
};

/// Sizes the RAM prefix-cache budget for a model; C-ABI safe across `.o` units.
pub const MemResolver = *const fn (*model_mod.ModelConfig, u64, *const BudgetRevise, *u64) callconv(.c) u64;

pub fn wrapMemResolver(comptime f: fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64) MemResolver {
    return struct {
        fn call(cfg: *model_mod.ModelConfig, requested: u64, revise: *const BudgetRevise, ssd_idle_out: *u64) callconv(.c) u64 {
            return f(cfg, requested, revise.*, ssd_idle_out);
        }
    }.call;
}

pub fn callMemResolver(resolve: MemResolver, cfg: *model_mod.ModelConfig, requested: u64, revise: BudgetRevise, ssd_idle_out: *u64) u64 {
    return resolve(cfg, requested, &revise, ssd_idle_out);
}

/// Sizes the SSD budget for a model under a cache directory, false when the tier is off.
pub const DiskResolver = *const fn (*model_mod.ModelConfig, [*]const u8, usize, u64, bool, *disk_placement.DefaultDiskBudget) callconv(.c) bool;

pub fn wrapDiskResolver(comptime f: fn (*model_mod.ModelConfig, []const u8, u64, bool) ?disk_placement.DefaultDiskBudget) DiskResolver {
    return struct {
        fn call(cfg: *model_mod.ModelConfig, base_ptr: [*]const u8, base_len: usize, tier_bytes: u64, quiet: bool, out: *disk_placement.DefaultDiskBudget) callconv(.c) bool {
            const res = f(cfg, base_ptr[0..base_len], tier_bytes, quiet) orelse return false;
            out.* = res;
            return true;
        }
    }.call;
}

pub fn callDiskResolver(resolve: DiskResolver, cfg: *model_mod.ModelConfig, base: []const u8, tier_bytes: u64, quiet: bool) ?disk_placement.DefaultDiskBudget {
    var out: disk_placement.DefaultDiskBudget = undefined;
    return if (resolve(cfg, base.ptr, base.len, tier_bytes, quiet, &out)) out else null;
}

pub const ColdLoadDisk = struct {
    bytes: u64,
    stride: u32,
};

/// The SSD ask and checkpoint stride a cold load starts with for `config`: the model's resolved plan
/// as of now, since `POST /v1/settings` may have changed server or model settings since boot.
pub fn coldLoadDisk(storage: services_mod.StorageHooks, config: *const model_mod.ModelConfig, raw_stride: u32) ColdLoadDisk {
    const ask = storage.currentDiskAskFor(config);
    return .{ .bytes = ask.bytes, .stride = storage.ssmCheckpointStride(raw_stride, config.prefix_cache.plan.ram.enabled, ask.bytes) };
}

fn warnPastStore(len: usize) void {
    if (len > load_refusal_cap) log.warn("[load] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ len, load_refusal_cap });
}

/// What the caller's own cold load reports beside its error, handed back to that caller as a value (`ensureLoaded`'s
/// out-parameter), never left on the thread for a later reader.
pub const LoadReport = struct {
    /// The error name the load, or its files read, ended with (marshaled as a string across `-Dunits`).
    failed: model_registry_mod.FailureName = .{},
    /// The context a memory refusal names.
    context: ?model_registry_mod.MemoryContextRefusal = null,
    /// The stored failure the request was answered with fast, when it ran no load of its own.
    stored: model_registry_mod.FailureName = .{},
    text: [load_refusal_cap]u8 = undefined,
    text_len: usize = 0,

    pub fn setFailed(self: *LoadReport, err: anyerror) void {
        self.failed.set(err_name.format(err));
    }

    pub fn setFailedName(self: *LoadReport, name: []const u8) void {
        self.failed.set(name);
    }

    /// The text a setting, launch-flag or memory check wrote, which the client gets whole.
    pub fn record(self: *LoadReport, text: []const u8) void {
        warnPastStore(text.len);
        self.text_len = @min(text.len, self.text.len);
        @memcpy(self.text[0..self.text_len], text[0..self.text_len]);
    }

    pub fn refusalText(self: *const LoadReport) ?[]const u8 {
        return if (self.text_len == 0) null else self.text[0..self.text_len];
    }
};

/// Cold model-load work item posted from a connection thread to the inference thread.
/// Parameterized on `FitResolver` so `control_plane.zig` stays free of cyclic `bills.zig` / `model_load.zig` imports.
pub fn LoadRequestFor(comptime FitResolver: type) type {
    return struct {
        /// Target entry to populate. Already transitioned to `.loading` by the conn thread before posting.
        entry: *LoadedModel,
        /// Pre-parsed CPU state. Ownership transfers to `entry` on success; on failure conn thread frees it.
        config: *model_mod.ModelConfig,
        tok: *tokenizer_mod.Tokenizer,
        chat_config: *chat_mod.ChatConfig,

        /// Borrowed paths. Conn thread keeps the buffers alive until `done`.
        model_dir: []const u8,
        /// Optional single-pass catalog opened during the cold-load gate; borrowed until `done`.
        catalog: ?*const catalog_mod.CheckpointCatalog = null,
        mtp: ?bool = null,
        mtp_head_kv_quant: bool = false,
        mtp_depth: u32 = 0,

        load_vision: bool = false,
        warmup_eager: bool = true,
        kv_quant: ?trunk.KVQuantConfig = null,
        prefix_cache_mem_resolver: ?MemResolver = null,
        prefix_cache_disk_resolver: ?DiskResolver = null,
        memory_budget_tenths: u32 = 0,
        weight_budget_tenths: u32 = 0,
        ssd_budget_bytes: u64 = 0,
        expert_cache_fit_resolver: ?FitResolver = null,
        ssm_checkpoint_stride: u32 = 0,
        ssm_checkpoint_max: u32 = 16,
        tokenize_cache_entries: u32 = 32,

        /// Victims to evict before the load (already `.evicting`, refcount == 0).
        evict_entries: []*LoadedModel = &.{},

        /// Output, read once `done`.
        outcome: model_registry_mod.LoadAttempt.Outcome = .pending,
        /// Captured on the inference thread via `err_name.format(err)` before broadcasting `done`
        /// so connection threads never lose cross-unit `err_name.last_tls` names across threads.
        failed_name: model_registry_mod.FailureName = .{},
        memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
        refusal_text: [load_refusal_cap]u8 = undefined,
        refusal_text_len: usize = 0,

        /// Conn-thread synchronization. Inference thread broadcasts when done.
        done: bool = false,
        done_mu: std.Io.Mutex = .init,
        done_cond: std.Io.Condition = .init,

        pub fn outcomeErrorName(self: *const @This()) ?[]const u8 {
            return self.failed_name.get() orelse self.outcome.errorName();
        }

        pub fn recordRefusalText(self: *@This(), text: []const u8) void {
            warnPastStore(text.len);
            self.refusal_text_len = @min(text.len, self.refusal_text.len);
            @memcpy(self.refusal_text[0..self.refusal_text_len], text[0..self.refusal_text_len]);
        }
    };
}

/// Model-unload work item posted by `unloadModel` after marking `.evicting` and draining refcount.
pub const UnloadRequest = struct {
    entry: *LoadedModel,
    shutdown: bool = false,
    done: bool = false,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,
};

/// Unified inference-thread control-plane command queued under `queue_mu`.
/// Parameterized on `LoadReq` and `ClearReq` to preserve strict leaf acyclicity.
pub const InferenceWork = struct {
    ctx: *anyopaque,
    run: *const fn (*anyopaque) callconv(.c) void,
    cancel: *const fn (*anyopaque) callconv(.c) void,
};

pub fn AdminCmdFor(comptime LoadReq: type, comptime ClearReq: type) type {
    return union(enum) {
        load_model: *LoadReq,
        unload_model: *UnloadRequest,
        prefix_admin: *ClearReq,
        inference_work: InferenceWork,
    };
}

/// Concrete shutdown/drain gate checked under `queue_mu` before admitting admin commands.
pub const ShutdownGate = struct {
    draining: *const bool,
    shutdown: *const std.atomic.Value(bool),
    external_shutdown: ?*const std.atomic.Value(bool) = null,

    pub fn isRefusing(self: ShutdownGate) bool {
        return self.draining.* or self.shutdown.load(.acquire) or (if (self.external_shutdown) |flag| flag.load(.acquire) else false);
    }
};

/// Cohesive declined-SSD-tier re-arm probe state embedded on `Scheduler`.
pub const RearmState = struct {
    forced: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    sw: io_util.Stopwatch,
    wait_ns: u64 = 0,
};

pub const CommandResult = struct {
    worked: bool = false,
    unloaded: bool = false,
    budget_changed: bool = false,
};

/// Unified inference-thread control-plane command queue (`load_model`, `unload_model`, `prefix_admin`),
/// parameterized on `LoadReq` and `ClearReq` to preserve strict leaf acyclicity with zero `anytype`.
pub fn AdminQueueFor(comptime LoadReq: type, comptime ClearReq: type) type {
    const Cmd = AdminCmdFor(LoadReq, ClearReq);
    return struct {
        const Self = @This();
        pub const Command = Cmd;

        pub const Handlers = struct {
            ctx: *anyopaque,
            run_load: *const fn (*anyopaque, *LoadReq) bool,
            run_unload: *const fn (*anyopaque, *UnloadRequest) void,
            run_clear: *const fn (*anyopaque, *ClearReq) void,
        };

        items: std.ArrayList(Cmd) = .empty,

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.items.deinit(allocator);
        }

        pub fn len(self: *const Self) usize {
            return self.items.items.len;
        }

        /// Hands `cmd` to the inference thread through this queue, refused once a shutdown was asked.
        pub fn post(
            self: *Self,
            allocator: std.mem.Allocator,
            io: std.Io,
            queue_mu: *std.Io.Mutex,
            queue_cond: *std.Io.Condition,
            cmd: Cmd,
            gate: ShutdownGate,
        ) (error{Shutdown} || std.mem.Allocator.Error)!void {
            queue_mu.lockUncancelable(io);
            defer queue_mu.unlock(io);
            if (gate.isRefusing()) return error.Shutdown;
            try self.items.append(allocator, cmd);
            queue_cond.broadcast(io);
        }

        /// Pops the oldest queued `AdminCmd` only when `settled` (`cleanup_head == null and abandoned == null`)
        /// holds under `queue_mu` (`docs/server-lifecycle.md#threads`).
        pub fn popSettledLocked(self: *Self, settled: bool) ?Cmd {
            if (!settled or self.items.items.len == 0) return null;
            return self.items.orderedRemove(0);
        }

        /// Ends every queued admin waiter with the shutdown status so requesters roll back and free what they hold.
        pub fn failQueuedWaiters(self: *Self, io: std.Io) void {
            for (self.items.items) |cmd| switch (cmd) {
                .load_model => |req| finishLoadShutdown(io, req),
                .unload_model => |req| finishUnloadShutdown(io, req),
                .prefix_admin => |req| finishClearShutdown(io, req),
                .inference_work => |work| work.cancel(work.ctx),
            };
            self.items.clearRetainingCapacity();
        }

        /// Dispatches one popped `AdminCmd` to caller-provided inference-thread executors.
        pub fn runCommand(cmd: Cmd, handlers: Handlers) CommandResult {
            return switch (cmd) {
                .inference_work => |work| blk: {
                    work.run(work.ctx);
                    break :blk .{};
                },
                .load_model => |req| .{
                    .worked = handlers.run_load(handlers.ctx, req),
                    .budget_changed = true,
                },
                .unload_model => |req| blk: {
                    handlers.run_unload(handlers.ctx, req);
                    break :blk .{ .unloaded = true, .budget_changed = true };
                },
                .prefix_admin => |req| blk: {
                    handlers.run_clear(handlers.ctx, req);
                    break :blk .{};
                },
            };
        }

        fn finishLoadShutdown(io: std.Io, req: *LoadReq) void {
            req.done_mu.lockUncancelable(io);
            req.outcome = .shutdown;
            req.done = true;
            req.done_cond.broadcast(io);
            req.done_mu.unlock(io);
        }

        fn finishUnloadShutdown(io: std.Io, req: *UnloadRequest) void {
            req.done_mu.lockUncancelable(io);
            req.shutdown = true;
            req.done = true;
            req.done_cond.broadcast(io);
            req.done_mu.unlock(io);
        }

        fn finishClearShutdown(io: std.Io, req: *ClearReq) void {
            req.done_mu.lockUncancelable(io);
            req.shutdown = true;
            req.done = true;
            req.done_cond.broadcast(io);
            req.done_mu.unlock(io);
        }
    };
}

/// Resolves a loaded model's RAM prefix-cache budget through `resolver`, or returns `requested` when null.
pub fn hotCacheMemForLoad(
    ram_prefix_cache: bool,
    resolver: ?MemResolver,
    config: *model_mod.ModelConfig,
    requested: u64,
    ssd_idle_out: *u64,
) u64 {
    if (!ram_prefix_cache) return 0;
    const resolve = resolver orelse return requested;
    return callMemResolver(resolve, config, requested, .{}, ssd_idle_out);
}

/// The conversations a RAM-backed hot cache keeps. A byte budget (`max_kv_bytes > 0`) is the RAM ceiling, so the
/// count cap stays well above the load's `max_concurrent`: at a count cap of `max_concurrent` every commit at full
/// concurrency evicts the least recently used conversation (and lazily spills it to SSD) while the byte budget sits
/// idle. Without a byte budget the count is the only ceiling, so it is the load's `max_concurrent`.
pub fn hotCacheMaxEntries(max_kv_bytes: u64, max_concurrent: u32) u32 {
    if (max_kv_bytes == 0) return max_concurrent;
    return @max(128, max_concurrent *| 4);
}

pub const ParkedBytesFn = *const fn (*LoadedModel) callconv(.c) u64;
pub const AppendSeatedSessionsFn = *const fn (*LoadedModel, [*]metrics_mod.Session, usize, *usize) callconv(.c) void;

pub const ResidencyTarget = struct {
    io: std.Io,
    registry: *ModelRegistry,
    storage: services_mod.StorageHooks,
    tiers_declined: *std.atomic.Value(u32),
    metrics: ?*metrics_mod.Metrics,
    digest_mu: *std.Io.Mutex,
    cached_sessions: []metrics_mod.Session,
    cached_session_count: *usize,
    /// Optional arch callback reporting parked seat bytes on `.seats`-backed models (injected by scheduler.zig).
    parked_beside_live: ?ParkedBytesFn = null,
    /// Optional arch callback appending `.cached` session rows for parked seats (injected by scheduler.zig).
    append_seated_sessions: ?AppendSeatedSessionsFn = null,
};

pub const BudgetReviseTarget = struct {
    residency: ResidencyTarget,
    current_model: ?*LoadedModel,
    prefix_cache_mem_resolver: ?MemResolver,
    budget_revise_gen: *std.atomic.Value(u64),
    sync_parked: *const fn (*LoadedModel) callconv(.c) void,
};

pub fn enforceSeatBudget(entry: *LoadedModel) void {
    const hc = if (entry.prefix_cache) |*h| h else return;
    if (hc.seats_ram_enabled) _ = @import("../arch/prefix_controller.zig").enforceSeatBudget(@import("../arch/sched_parked.zig"), entry, hc.seat_ram_cap, .{});
}

/// Re-clamps every resident model's hot-cache budget after residency changed, using each model's own
/// resolved RAM ask and excluding its own resident snapshot or parked-seat bytes.
/// Snapshots ready models under `registry.mutex` and releases the lock before running `setBudget`
/// inside each model's `arch_handle.turnFor`, so lazy eviction spills never hold `registry.mutex`
/// or execute outside the model's Cooler/MLX engine turn.
pub fn reviseHotCacheBudgets(target: BudgetReviseTarget) void {
    defer _ = target.budget_revise_gen.fetchAdd(1, .release);
    const resolve = target.prefix_cache_mem_resolver orelse return;
    var picked: ReadyModelList = .{};
    defer picked.deinit();
    {
        const io = io_util.local(target.residency.io);
        target.residency.registry.mutex.lockUncancelable(io);
        defer target.residency.registry.mutex.unlock(io);
        picked.captureLocked(target.residency.registry, isReadyModel);
    }
    for ([_]bool{ false, true }) |current_pass| {
        for (picked.items) |entry| {
            if ((entry == target.current_model) != current_pass) continue;
            if (entry.state != .ready) continue;
            const hc = if (entry.prefix_cache) |*h| h else continue;
            if (!hc.ram_enabled and !hc.seats_ram_enabled) continue;
            const config = entry.config orelse continue;
            const turn = arch_handle.turnFor(entry.handle, entry.config);
            defer turn.end();
            const ram_ask = config.prefix_cache.plan.ram.bytes;
            var idle: u64 = 0;
            if (hc.seats_ram_enabled) {
                const seated = if (target.residency.parked_beside_live) |f| f(entry) else 0;
                const cap = callMemResolver(resolve, config, ram_ask, .{ .exclude_bytes = seated, .quiet = true }, &idle);
                hc.seat_ram_cap = cap;
                enforceSeatBudget(entry);
                config.prefix_cache.setResolvedRamBytes(cap);
            } else {
                hc.setBudget(callMemResolver(resolve, config, ram_ask, .{ .exclude_bytes = hc.residentBytes(), .quiet = true }, &idle));
                hc.setMaxEntries(hotCacheMaxEntries(hc.max_kv_bytes, config.max_concurrent));
                hc.ssd_idle_mem = idle;
            }
            target.sync_parked(entry);
        }
    }
    publishHotCacheResidency(target.residency);
}

/// Republishes RAM hot-cache gauges, SSD tier stats, and (when `--metrics` is active) cached session rows.
pub fn publishHotCacheResidency(target: ResidencyTarget) void {
    const io = io_util.local(target.io);
    cache_stats.shared().process.setHotBytes(publishModelGaugesWith(io, target.registry, target.parked_beside_live));
    publishDiskStats(io, target.registry, target.storage, target.tiers_declined);
    if (target.metrics != null) publishCachedSessionsWith(io, target.registry, target.digest_mu, target.cached_sessions, target.cached_session_count, target.append_seated_sessions);
}

/// Every model's `hot_gauge` from its own cache, none for a model that is not ready; returns ready models' sum.
/// Caller must not hold `registry.mutex`.
pub fn publishModelGaugesWith(io: std.Io, registry: *ModelRegistry, parked_beside_live: ?ParkedBytesFn) u64 {
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    var sum: u64 = 0;
    var it = registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        const hc: ?*prefix_cache_mod.HotPrefixCache = if (entry.state != .ready) null else if (entry.prefix_cache) |*h| h else null;
        const seated: u64 = if (hc) |h| (if (h.seats_ram_enabled) (if (parked_beside_live) |f| f(entry) else 0) else 0) else 0;
        entry.hot_gauge.publishWithExtra(entry.allocator, io, hc, seated);
        if (hc) |h| sum += h.residentBytes() +| seated;
    }
    return sum;
}

pub fn publishCachedSessionsWith(
    io: std.Io,
    registry: *ModelRegistry,
    digest_mu: *std.Io.Mutex,
    cached_sessions: []metrics_mod.Session,
    cached_session_count: *usize,
    append_seated_sessions: ?AppendSeatedSessionsFn,
) void {
    var rows: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined;
    var n: usize = 0;
    const cap = @min(rows.len, cached_sessions.len);
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        var it = registry.entries.valueIterator();
        outer: while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            const hc = if (entry.prefix_cache) |*h| h else continue;
            for (hc.entries.items) |*e| {
                if (n == cap) break :outer;
                const len: u32 = @intCast(@min(e.tokens.len, std.math.maxInt(u32)));
                rows[n] = .init(entry.id, .cached, len, len, 0, e.kv_bytes);
                rows[n].entry_id = e.id;
                n += 1;
            }
            if (hc.seats_ram_enabled) if (append_seated_sessions) |append| {
                append(entry, &rows, cap, &n);
                if (n == cap) break :outer;
            };
        }
    }
    digest_mu.lockUncancelable(io);
    defer digest_mu.unlock(io);
    @memcpy(cached_sessions[0..n], rows[0..n]);
    cached_session_count.* = n;
}

/// Publishes every resident model's SSD tier snapshot onto its own `LoadedModel`. Inference thread.
pub fn publishDiskStats(
    io: std.Io,
    registry: *ModelRegistry,
    storage: services_mod.StorageHooks,
    tiers_declined: *std.atomic.Value(u32),
) void {
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    var declined: u32 = 0;
    defer tiers_declined.store(declined, .release);
    var it = registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        // A loading model keeps its load's namespace snapshot, and an evicting one keeps its last until unloaded.
        if (entry.state == .loading or entry.state == .evicting) continue;
        var snap: model_registry_mod.DiskStats.Snapshot = .{};
        if (entry.state == .ready) {
            if (entry.config) |c| {
                if (c.prefix_cache.diskDeclined() and storage.currentDiskAskFor(c).enabled()) declined += 1;
            }
            if (entry.prefix_cache) |*hc| if (hc.disk) |*d| {
                snap = .{
                    .budget = d.max_bytes,
                    .used = d.diskBytes(),
                    .entries = d.entryCount(),
                    .written = d.stats.snapshot().totalWritten(),
                    .namespace = disk_placement.namespaceOfRoot(d.root, d.private_root),
                };
            };
        }
        entry.disk_stats.publish(snap);
    }
}

pub fn rearmCheckDue(
    rearm: *const RearmState,
    tiers_declined: *const std.atomic.Value(u32),
) bool {
    const declined = tiers_declined.load(.acquire);
    return sched_policy.rearmDue(rearm.forced.load(.acquire), declined, if (declined > 0) rearm.sw.read() else 0, rearm.wait_ns);
}

/// Builds the cache-attach settings used when re-arming declined SSD tiers.
pub fn cacheAttach(
    comptime Attach: type,
    mem_resolver: ?MemResolver,
    disk_resolver: ?DiskResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
) Attach {
    return .{
        .mem_resolver = mem_resolver,
        .disk_resolver = disk_resolver,
        .ssm_checkpoint_stride = ssm_checkpoint_stride,
        .ssm_checkpoint_max = ssm_checkpoint_max,
    };
}

/// Collects matching `*LoadedModel` pointers under `registry.mutex` using a 16-slot stack buffer
/// with heap fallback (`registry.allocator`) so fleets with >16 resident models are never truncated (`H2-01`).
const ReadyModelList = struct {
    const stack_cap = 16;
    stack: [stack_cap]*LoadedModel = undefined,
    heap: ?[]*LoadedModel = null,
    items: []*LoadedModel = &.{},
    truncated: bool = false,
    allocator: ?std.mem.Allocator = null,

    fn captureLocked(
        self: *ReadyModelList,
        registry: *ModelRegistry,
        predicate: *const fn (*LoadedModel) bool,
    ) void {
        var total: usize = 0;
        var count_it = registry.entries.valueIterator();
        while (count_it.next()) |entry_ptr| {
            if (predicate(entry_ptr.*)) total += 1;
        }
        if (total == 0) return;

        var buf: []*LoadedModel = self.stack[0..];
        if (total <= stack_cap) {
            buf = self.stack[0..total];
        } else if (registry.allocator.alloc(*LoadedModel, total)) |mem| {
            self.heap = mem;
            self.allocator = registry.allocator;
            buf = mem;
        } else |_| {
            self.truncated = true;
            buf = self.stack[0..];
        }

        var idx: usize = 0;
        var it = registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (!predicate(entry)) continue;
            if (idx >= buf.len) {
                self.truncated = true;
                break;
            }
            buf[idx] = entry;
            idx += 1;
        }
        self.items = buf[0..idx];
    }

    fn deinit(self: *ReadyModelList) void {
        if (self.allocator) |a| {
            if (self.heap) |mem| a.free(mem);
        }
        self.* = .{};
    }
};

fn isReadyModel(entry: *LoadedModel) bool {
    return entry.state == .ready;
}

fn isReadyDeclinedModel(entry: *LoadedModel) bool {
    const config = entry.config orelse return false;
    return entry.state == .ready and config.prefix_cache.diskDeclined();
}

/// Between requests: re-arms the SSD tiers loads declined, once the volume has room again or an SSD-cache setting
/// was saved. A model a request holds waits for the next look.
pub fn rearmDeclinedTiers(
    comptime Attach: type,
    allocator: std.mem.Allocator,
    rearm: *RearmState,
    tiers_declined: *std.atomic.Value(u32),
    attach: Attach,
    revise_target: BudgetReviseTarget,
    rearm_disk_tier: *const fn (std.mem.Allocator, std.Io, *LoadedModel, Attach, []const u8) bool,
) void {
    if (!rearmCheckDue(rearm, tiers_declined)) return;
    const forced = rearm.forced.swap(false, .acq_rel);
    const registry = revise_target.residency.registry;
    const io = io_util.local(revise_target.residency.io);
    var found: ReadyModelList = .{};
    defer found.deinit();
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        found.captureLocked(registry, isReadyDeclinedModel);
    }
    var busy = found.truncated;
    var armed = false;
    var cleared_decline = false;
    for (found.items) |entry| {
        if (entry.refcount.load(.acquire) > 0) {
            busy = true;
            continue;
        }
        if (!rearm_disk_tier(allocator, io, entry, attach, if (forced) "SSD-cache setting changed" else "free space returned")) {
            registry.mutex.lockUncancelable(io);
            const still_declined = isReadyDeclinedModel(entry);
            registry.mutex.unlock(io);
            if (!still_declined) cleared_decline = true;
            continue;
        }
        armed = true;
    }
    rearm.wait_ns = sched_policy.rearmWaitNs(busy);
    rearm.sw.reset();
    if (!armed) {
        if (cleared_decline or (found.items.len == 0 and !busy and tiers_declined.load(.acquire) > 0)) {
            publishDiskStats(io, registry, revise_target.residency.storage, tiers_declined);
        }
        return;
    }
    reviseHotCacheBudgets(revise_target);
    // `reviseHotCacheBudgets` already publishes residency when a resolver is present.
    if (revise_target.prefix_cache_mem_resolver == null) publishHotCacheResidency(revise_target.residency);
}

pub const SharedState = struct {
    /// `--gpu-warm-secs` (0 = off): how long after its last prefill or decode the idle inference
    /// thread keeps the GPU awake.
    gpu_warm_secs: u32 = 60,
    gpu_warm_tick_ns: u64 = sched_policy.GPU_WARM_TICK_NS,
};
pub const state_cell = shared_cell.SharedOwned(.scheduler, SharedState, "control_plane_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn gpuWarmSecs() u32 {
    return shared().gpu_warm_secs;
}

pub fn effectiveGpuWarmParkNs(idle_ns: ?u64, window_ns: u64) ?u64 {
    const park = sched_policy.gpuWarmParkNs(idle_ns, window_ns) orelse return null;
    return @min(park, shared().gpu_warm_tick_ns);
}

/// Inference thread only. Touches the GPU queue inside the Cooler engine's turn.
pub fn gpuWarmTick(_: std.Io, _: *ModelRegistry) void {
    const turn = mlx.engine.turnTo(true);
    defer turn.end();
    mlx.gpuTouch();
}

/// Writes the live restore points of one resident model that keeps any (DeepSeek/Mistral-5), and flushes any
/// dirty lazy-persisted RAM prefix entries to SSD (idle timeout, model unload, graceful shutdown). Inference thread.
pub fn flushLiveState(
    entry: *LoadedModel,
    why: []const u8,
    flush_resident: *const fn (*LoadedModel, []const u8) void,
    sync_parked: *const fn (*LoadedModel) void,
) void {
    const turn = arch_handle.turnFor(entry.handle, entry.config);
    defer turn.end();
    flush_resident(entry, why);
    if (entry.prefix_cache) |*hc| {
        if (entry.handle) |h| {
            hc.flushDirtyEntries(arch_handle.stream(h), why);
        }
    }
    sync_parked(entry);
}

/// `flushLiveState` for every resident model, the registry lock held only to list them.
pub fn flushLiveStates(
    io: std.Io,
    registry: *ModelRegistry,
    live_unflushed: *std.atomic.Value(bool),
    why: []const u8,
    flush_resident: *const fn (*LoadedModel, []const u8) void,
    sync_parked: *const fn (*LoadedModel) void,
) void {
    live_unflushed.store(false, .release);
    var picked: ReadyModelList = .{};
    defer picked.deinit();
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        picked.captureLocked(registry, isReadyModel);
    }
    var any_dirty = picked.truncated;
    for (picked.items) |entry| {
        flushLiveState(entry, why, flush_resident, sync_parked);
        if (entry.prefix_cache) |*hc| {
            if (hc.hasDirtyEntries()) any_dirty = true;
        }
    }
    if (any_dirty) live_unflushed.store(true, .release);
}

/// Shutdown exit: writes any armed activation capture while the inference thread is still alive.
pub fn flushImatrixCaptures(io: std.Io, registry: *ModelRegistry) void {
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    var it = registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        if (entry_ptr.*.handle) |h| arch_handle.flushImatrix(h);
    }
}

// ── Tests ──

const testing = std.testing;

test "control_plane: a cold load takes the SSD ask and checkpoint stride the settings hold now, not the boot snapshot" {
    const State = struct {
        var ask_bytes: u64 = 0;
        fn ask(_: *const model_mod.ModelConfig) services_mod.DiskAsk {
            return .{ .mode = if (ask_bytes == 0) .off else .cap, .bytes = ask_bytes, .source = .server_key };
        }
        fn stride(raw: u32, ram_enabled: bool, disk_bytes: u64) u32 {
            return if (ram_enabled or disk_bytes > 0) raw else 0;
        }
    };
    const storage: services_mod.StorageHooks = .{
        .disk_ask = services_mod.StorageHooks.wrapDiskAsk(State.ask),
        .effective_ssm_stride = services_mod.StorageHooks.wrapEffectiveSsmStride(State.stride),
    };
    var cfg: model_mod.ModelConfig = .{};

    State.ask_bytes = 0;
    const off = coldLoadDisk(storage, &cfg, 256);
    try testing.expectEqual(@as(u64, 0), off.bytes);
    try testing.expectEqual(@as(u32, 0), off.stride);

    State.ask_bytes = 40 << 30;
    const on = coldLoadDisk(storage, &cfg, 256);
    try testing.expectEqual(@as(u64, 40 << 30), on.bytes);
    try testing.expectEqual(@as(u32, 256), on.stride);
}

test "control_plane: a loaded model's hot-cache budget is the resolver's clamp, never the raw launch flag" {
    const Stub = struct {
        fn clamp(_: *model_mod.ModelConfig, requested: u64, _: BudgetRevise, idle_out: *u64) u64 {
            idle_out.* = 7;
            return requested / 4;
        }
    };
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    const forty_gb: u64 = 40 << 30;
    var idle: u64 = 0;
    const clamp_c = wrapMemResolver(Stub.clamp);
    try testing.expectEqual(forty_gb / 4, hotCacheMemForLoad(true, clamp_c, &cfg, forty_gb, &idle));
    try testing.expectEqual(@as(u64, 7), idle);
    try testing.expectEqual(@as(u64, 0), hotCacheMemForLoad(false, clamp_c, &cfg, forty_gb, &idle));
    try testing.expectEqual(forty_gb, hotCacheMemForLoad(true, null, &cfg, forty_gb, &idle));
}

test "control_plane: single AdminCmd queue preserves FIFO order, enforces drain barrier, and wakes shutdown waiters" {
    const DummyFit = *const fn (*const model_mod.ModelConfig, u64) ?u8;
    const ClearReq = struct {
        id: u32,
        shutdown: bool = false,
        done: bool = false,
        done_mu: std.Io.Mutex = .init,
        done_cond: std.Io.Condition = .init,
    };
    const LoadReq = LoadRequestFor(DummyFit);
    const Queue = AdminQueueFor(LoadReq, ClearReq);
    const Cmd = Queue.Command;

    var queue: Queue = .{};
    defer queue.deinit(testing.allocator);
    var mu: std.Io.Mutex = .init;
    var cond: std.Io.Condition = .init;
    var draining = false;
    var shutdown_flag = std.atomic.Value(bool).init(false);
    const gate: ShutdownGate = .{ .draining = &draining, .shutdown = &shutdown_flag };

    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/m", 1);

    var load_req = LoadReq{
        .entry = e,
        .config = undefined,
        .tok = undefined,
        .chat_config = undefined,
        .model_dir = "/m",
    };
    var unload_req = UnloadRequest{ .entry = e };
    var clear_req = ClearReq{ .id = 9 };

    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .load_model = &load_req }, gate);
    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .unload_model = &unload_req }, gate);
    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .prefix_admin = &clear_req }, gate);

    // Barrier: unsettled cleanup/abandoned refuses every admin pop.
    try testing.expect(queue.popSettledLocked(false) == null);
    try testing.expectEqual(@as(usize, 3), queue.len());

    // Settled: pops in strict FIFO order across all 3 variants and runs via runCommand.
    const Order = struct {
        calls: [3]u8 = .{ 0, 0, 0 },
        n: usize = 0,
        fn runLoad(raw: *anyopaque, _: *LoadReq) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls[self.n] = 'L';
            self.n += 1;
            return true;
        }
        fn runUnload(raw: *anyopaque, _: *UnloadRequest) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls[self.n] = 'U';
            self.n += 1;
        }
        fn runClear(raw: *anyopaque, _: *ClearReq) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls[self.n] = 'C';
            self.n += 1;
        }
    };
    var order: Order = .{};
    const handlers: Queue.Handlers = .{
        .ctx = &order,
        .run_load = Order.runLoad,
        .run_unload = Order.runUnload,
        .run_clear = Order.runClear,
    };
    const r1 = Queue.runCommand(queue.popSettledLocked(true).?, handlers);
    try testing.expect(r1.worked and r1.budget_changed and !r1.unloaded);
    const r2 = Queue.runCommand(queue.popSettledLocked(true).?, handlers);
    try testing.expect(!r2.worked and r2.budget_changed and r2.unloaded);
    const r3 = Queue.runCommand(queue.popSettledLocked(true).?, handlers);
    try testing.expect(!r3.worked and !r3.budget_changed and !r3.unloaded);
    try testing.expect(queue.popSettledLocked(true) == null);
    try testing.expectEqualStrings("LUC", &order.calls);

    // Shutdown: post refuses; failQueuedWaiters wakes and marks every variant.
    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .load_model = &load_req }, gate);
    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .unload_model = &unload_req }, gate);
    try queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .prefix_admin = &clear_req }, gate);
    draining = true;
    try expectError(error.Shutdown, queue.post(testing.allocator, testing.io, &mu, &cond, Cmd{ .unload_model = &unload_req }, gate));

    queue.failQueuedWaiters(testing.io);
    try testing.expectEqual(@as(usize, 0), queue.len());
    try testing.expect(load_req.done);
    try testing.expectEqual(model_registry_mod.LoadAttempt.Outcome.shutdown, load_req.outcome);
    try testing.expect(unload_req.done and unload_req.shutdown);
    try testing.expect(clear_req.done and clear_req.shutdown);
}

test "control_plane: hot-tier bytes gauge sums ready models and disk-stats preserves loading/evicting namespaces" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();

    var entries: [3]*LoadedModel = undefined;
    for ([_][]const u8{ "a", "b", "c" }, [_]u64{ 100, 20, 3 }, [_]model_registry_mod.LoadState{ .ready, .ready, .evicting }, &entries) |id, bytes, state, *e| {
        const entry = try reg.registerStub(id, id, 1);
        entry.state = state;
        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
        entry.prefix_cache.?.current_kv_bytes = bytes;
        e.* = entry;
    }
    try testing.expectEqual(@as(u64, 120), publishModelGaugesWith(testing.io, reg, null));
    for (entries, [_]u64{ 100, 20, 0 }) |e, bytes| try testing.expectEqual(bytes, e.hot_gauge.resident.load(.monotonic));
    for (entries) |e| e.state = .unloaded;

    const ns_entry = try reg.registerStub("m", "/m", 1);
    var tiers_declined = std.atomic.Value(u32).init(0);
    defer ns_entry.state = .unloaded;
    for ([_]model_registry_mod.LoadState{ .loading, .evicting }) |st| {
        ns_entry.state = st;
        ns_entry.disk_stats.publish(.{ .namespace = 0xa1, .budget = 1 });
        publishDiskStats(testing.io, reg, .{}, &tiers_declined);
        try testing.expectEqual(@as(u64, 0xa1), ns_entry.disk_stats.snapshot().namespace);
    }
    ns_entry.state = .unloaded;
    publishDiskStats(testing.io, reg, .{}, &tiers_declined);
    try testing.expectEqual(@as(u64, 0), ns_entry.disk_stats.snapshot().namespace);
}

test "control_plane: rearmCheckDue and gpuWarmSecs / effectiveGpuWarmParkNs" {
    var rearm: RearmState = .{
        .forced = std.atomic.Value(bool).init(false),
        .sw = io_util.Stopwatch.init(testing.io),
        .wait_ns = sched_policy.REARM_PROBE_NS,
    };
    var declined = std.atomic.Value(u32).init(1);
    try testing.expect(!rearmCheckDue(&rearm, &declined));
    rearm.forced.store(true, .release);
    try testing.expect(rearmCheckDue(&rearm, &declined));
    rearm.forced.store(false, .release);
    declined.store(0, .release);
    rearm.wait_ns = 0;
    try testing.expect(!rearmCheckDue(&rearm, &declined));

    try testing.expectEqual(shared().gpu_warm_secs, gpuWarmSecs());
    const was = shared().gpu_warm_tick_ns;
    shared().gpu_warm_tick_ns = 10 * std.time.ns_per_ms;
    defer shared().gpu_warm_tick_ns = was;
    try testing.expectEqual(@as(?u64, 10 * std.time.ns_per_ms), effectiveGpuWarmParkNs(0, 60 * std.time.ns_per_s));
    try testing.expectEqual(@as(?u64, null), effectiveGpuWarmParkNs(null, 60 * std.time.ns_per_s));
}

test "control_plane: reviseHotCacheBudgets orders current_model last, excludes resident bytes, and publishes cached sessions" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();

    var cfg_a: model_mod.ModelConfig = .{ .model_type = "qwen4_exp" };
    var cfg_b: model_mod.ModelConfig = .{ .model_type = "qwen4_exp" };
    cfg_a.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 1000, .source = .model_key };
    cfg_a.prefix_cache.stamped = true;
    cfg_b.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 1200, .source = .model_key };
    cfg_b.prefix_cache.stamped = true;
    const a = try reg.registerStub("a", "/a", 1);
    const b = try reg.registerStub("b", "/b", 1);
    a.state = .ready;
    b.state = .ready;
    a.config = &cfg_a;
    b.config = &cfg_b;
    defer {
        a.state = .unloaded;
        b.state = .unloaded;
        a.config = null;
        b.config = null;
    }

    a.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 1000);
    b.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 1000);
    a.prefix_cache.?.current_kv_bytes = 300;
    b.prefix_cache.?.current_kv_bytes = 500;
    try b.prefix_cache.?.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3, 4 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 500,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    const Hooks = struct {
        var order_configs: [2]*model_mod.ModelConfig = undefined;
        var order_excludes: [2]u64 = undefined;
        var calls: usize = 0;
        var synced: usize = 0;

        fn resolve(cfg: *model_mod.ModelConfig, requested: u64, revise: BudgetRevise, idle_out: *u64) u64 {
            order_configs[calls] = cfg;
            order_excludes[calls] = revise.exclude_bytes;
            calls += 1;
            idle_out.* = 42;
            return requested -| revise.exclude_bytes;
        }
        fn syncParked(_: *LoadedModel) callconv(.c) void {
            synced += 1;
        }
    };
    Hooks.calls = 0;
    Hooks.synced = 0;

    var tiers_declined = std.atomic.Value(u32).init(0);
    var gen = std.atomic.Value(u64).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined;
    var cached_count: usize = 0;
    var m = metrics_mod.Metrics.init();

    reviseHotCacheBudgets(.{
        .residency = .{
            .io = testing.io,
            .registry = reg,
            .storage = .{},
            .tiers_declined = &tiers_declined,
            .metrics = &m,
            .digest_mu = &digest_mu,
            .cached_sessions = &cached_sessions,
            .cached_session_count = &cached_count,
        },
        .current_model = b,
        .prefix_cache_mem_resolver = wrapMemResolver(Hooks.resolve),
        .budget_revise_gen = &gen,
        .sync_parked = Hooks.syncParked,
    });

    try testing.expectEqual(@as(u64, 1), gen.load(.acquire));
    try testing.expectEqual(@as(usize, 2), Hooks.calls);
    try testing.expectEqual(@as(usize, 2), Hooks.synced);
    try testing.expectEqual(&cfg_a, Hooks.order_configs[0]);
    try testing.expectEqual(&cfg_b, Hooks.order_configs[1]);
    try testing.expectEqual(@as(u64, 300), Hooks.order_excludes[0]);
    try testing.expectEqual(@as(u64, 500), Hooks.order_excludes[1]);
    try testing.expectEqual(@as(u64, 700), a.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 700), b.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 42), b.prefix_cache.?.ssd_idle_mem);
    try testing.expectEqual(@as(usize, 1), cached_count);
    try testing.expectEqual(@as(u32, 4), cached_sessions[0].context_tokens);
    try testing.expectEqual(metrics_mod.Session.Phase.cached, cached_sessions[0].phase);
}

test "control_plane: rearmDeclinedTiers skips held models, rearms idle ones, and flushLiveStates clears dirty flag" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();

    var cfg_busy: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .prefix_cache = .{ .disk_declined = true } };
    var cfg_idle: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .prefix_cache = .{ .disk_declined = true } };
    const busy = try reg.registerStub("busy", "/busy", 1);
    const idle = try reg.registerStub("idle", "/idle", 1);
    busy.state = .ready;
    idle.state = .ready;
    busy.config = &cfg_busy;
    idle.config = &cfg_idle;
    busy.refcount.store(1, .release);
    defer {
        busy.refcount.store(0, .release);
        busy.state = .unloaded;
        idle.state = .unloaded;
        busy.config = null;
        idle.config = null;
    }

    const StubAttach = struct { tag: u32 = 7 };
    const Hooks = struct {
        var rearmed_id: ?[]const u8 = null;
        var rearm_why: ?[]const u8 = null;
        var flushed: usize = 0;
        var synced: usize = 0;

        fn rearm(_: std.mem.Allocator, _: std.Io, entry: *LoadedModel, _: StubAttach, why: []const u8) bool {
            rearmed_id = entry.id;
            rearm_why = why;
            entry.config.?.prefix_cache.setDiskDeclined(false);
            return true;
        }
        fn flushResident(_: *LoadedModel, _: []const u8) void {
            flushed += 1;
        }
        fn syncParked(_: *LoadedModel) void {
            synced += 1;
        }
        fn syncParkedC(_: *LoadedModel) callconv(.c) void {
            synced += 1;
        }
    };
    Hooks.rearmed_id = null;
    Hooks.flushed = 0;
    Hooks.synced = 0;

    var rearm: RearmState = .{
        .forced = std.atomic.Value(bool).init(true),
        .sw = io_util.Stopwatch.init(testing.io),
        .wait_ns = sched_policy.REARM_PROBE_NS,
    };
    var declined = std.atomic.Value(u32).init(2);
    var gen = std.atomic.Value(u64).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [4]metrics_mod.Session = undefined;
    var cached_count: usize = 0;

    rearmDeclinedTiers(
        StubAttach,
        testing.allocator,
        &rearm,
        &declined,
        .{},
        .{
            .residency = .{
                .io = testing.io,
                .registry = reg,
                .storage = .{},
                .tiers_declined = &declined,
                .metrics = null,
                .digest_mu = &digest_mu,
                .cached_sessions = &cached_sessions,
                .cached_session_count = &cached_count,
            },
            .current_model = idle,
            .prefix_cache_mem_resolver = null,
            .budget_revise_gen = &gen,
            .sync_parked = Hooks.syncParkedC,
        },
        Hooks.rearm,
    );

    try testing.expect(!rearm.forced.load(.acquire));
    try testing.expectEqualStrings("idle", Hooks.rearmed_id.?);
    try testing.expectEqualStrings("SSD-cache setting changed", Hooks.rearm_why.?);
    try testing.expectEqual(sched_policy.rearmWaitNs(true), rearm.wait_ns);
    try testing.expectEqual(@as(u64, 1), gen.load(.acquire));
    try testing.expectEqual(@as(u32, 1), declined.load(.acquire));

    var live_unflushed = std.atomic.Value(bool).init(true);
    flushLiveStates(testing.io, reg, &live_unflushed, "idle", Hooks.flushResident, Hooks.syncParked);
    try testing.expect(!live_unflushed.load(.acquire));
    try testing.expectEqual(@as(usize, 2), Hooks.flushed);
    try testing.expectEqual(@as(usize, 2), Hooks.synced);
}

test "control_plane: reviseHotCacheBudgets isolates per-model RAM asks across snapshots, seats, and RAM-off models" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();

    var cfg_snap: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .prefix_cache = .{
            .stamped = true,
            .plan = .{
                .disk = .{ .mode = .off, .bytes = 0, .source = .model_key },
                .ram = .{ .enabled = true, .bytes = 2 << 30, .source = .model_key },
            },
        },
    };
    var cfg_seat: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .prefix_cache = .{
            .stamped = true,
            .plan = .{
                .disk = .{ .mode = .off, .bytes = 0, .source = .model_key },
                .ram = .{ .enabled = true, .bytes = 4 << 30, .source = .model_key },
            },
        },
    };
    var cfg_off: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .prefix_cache = .{
            .stamped = true,
            .plan = .{
                .disk = .{ .mode = .cap, .bytes = 10 << 30, .source = .model_key },
                .ram = .{ .enabled = false, .bytes = 0, .source = .model_key },
            },
        },
    };

    const e_snap = try reg.registerStub("snap", "/snap", 1);
    const e_seat = try reg.registerStub("seat", "/seat", 1);
    const e_off = try reg.registerStub("off", "/off", 1);
    e_snap.state = .ready;
    e_seat.state = .ready;
    e_off.state = .ready;
    e_snap.config = &cfg_snap;
    e_seat.config = &cfg_seat;
    e_off.config = &cfg_off;
    e_snap.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 10 << 30);
    e_seat.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    e_seat.prefix_cache.?.seats_ram_enabled = true;
    e_seat.prefix_cache.?.seat_ram_cap = 10 << 30;
    e_off.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer {
        e_snap.prefix_cache.?.deinit();
        e_seat.prefix_cache.?.deinit();
        e_off.prefix_cache.?.deinit();
        e_snap.prefix_cache = null;
        e_seat.prefix_cache = null;
        e_off.prefix_cache = null;
        e_snap.state = .unloaded;
        e_seat.state = .unloaded;
        e_off.state = .unloaded;
        e_snap.config = null;
        e_seat.config = null;
        e_off.config = null;
    }

    const Hooks = struct {
        fn resolve(config: *model_mod.ModelConfig, requested: u64, _: BudgetRevise, _: *u64) u64 {
            const clamped = requested / 2;
            config.prefix_cache.setResolvedRamBytes(clamped);
            return clamped;
        }
        fn syncParked(_: *LoadedModel) callconv(.c) void {}
    };

    var gen = std.atomic.Value(u64).init(0);
    var declined = std.atomic.Value(u32).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [4]metrics_mod.Session = undefined;
    var cached_count: usize = 0;

    reviseHotCacheBudgets(.{
        .residency = .{
            .io = testing.io,
            .registry = reg,
            .storage = .{},
            .tiers_declined = &declined,
            .metrics = null,
            .digest_mu = &digest_mu,
            .cached_sessions = &cached_sessions,
            .cached_session_count = &cached_count,
        },
        .current_model = e_snap,
        .prefix_cache_mem_resolver = wrapMemResolver(Hooks.resolve),
        .budget_revise_gen = &gen,
        .sync_parked = Hooks.syncParked,
    });

    try testing.expectEqual(@as(u64, 1 << 30), e_snap.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), cfg_snap.prefix_cache.resolvedRamBytes());
    try testing.expectEqual(@as(u64, 2 << 30), e_seat.prefix_cache.?.seat_ram_cap);
    try testing.expectEqual(@as(u64, 2 << 30), cfg_seat.prefix_cache.resolvedRamBytes());
    try testing.expect(!cfg_off.prefix_cache.hasResolvedRamBytes());
}

test "control_plane: reviseHotCacheBudgets syncs max_entries via hotCacheMaxEntries on 0 <-> positive transitions" {
    try testing.expectEqual(@as(u32, 1), hotCacheMaxEntries(0, 1));
    try testing.expectEqual(@as(u32, 8), hotCacheMaxEntries(0, 8));
    try testing.expectEqual(@as(u32, 128), hotCacheMaxEntries(4 << 30, 1));
    try testing.expectEqual(@as(u32, 128), hotCacheMaxEntries(4 << 30, 8));
    try testing.expectEqual(@as(u32, 128), hotCacheMaxEntries(4 << 30, 16));
    try testing.expectEqual(@as(u32, 256), hotCacheMaxEntries(4 << 30, 64));

    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();

    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .max_concurrent = 4 };
    cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 4 << 30, .source = .flag };
    cfg.prefix_cache.stamped = true;

    const e = try reg.registerStub("m-sync", "/m-sync", 1);
    e.state = .ready;
    e.config = &cfg;
    e.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, hotCacheMaxEntries(4 << 30, cfg.max_concurrent), 4 << 30);
    defer {
        e.prefix_cache.?.deinit();
        e.prefix_cache = null;
        e.state = .unloaded;
        e.config = null;
    }

    // Seed 6 resident entries under the 128-entry byte-budgeted cap.
    for (1..7) |i| {
        try e.prefix_cache.?.entries.append(testing.allocator, .{
            .id = i,
            .tokens = try testing.allocator.dupe(u32, &.{ @intCast(i), @intCast(i + 10) }),
            .has_tools = false,
            .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
            .last_used = i,
            .quant_config = trunk.KVQuantConfig.dense,
            .kv_bytes = 64 << 20,
        });
        e.prefix_cache.?.current_kv_bytes += 64 << 20;
    }
    try testing.expectEqual(@as(u32, 128), e.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(usize, 6), e.prefix_cache.?.entries.items.len);

    const Hooks = struct {
        var next_budget: u64 = 0;
        fn resolve(_: *model_mod.ModelConfig, _: u64, _: BudgetRevise, _: *u64) u64 {
            return next_budget;
        }
        fn syncParked(_: *LoadedModel) callconv(.c) void {}
    };

    var gen = std.atomic.Value(u64).init(0);
    var declined = std.atomic.Value(u32).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [4]metrics_mod.Session = undefined;
    var cached_count: usize = 0;

    // 1. Transition max_kv_bytes -> 0: max_entries reverts to max_concurrent (4) and excess LRU entries evict immediately.
    Hooks.next_budget = 0;
    reviseHotCacheBudgets(.{
        .residency = .{
            .io = testing.io,
            .registry = reg,
            .storage = .{},
            .tiers_declined = &declined,
            .metrics = null,
            .digest_mu = &digest_mu,
            .cached_sessions = &cached_sessions,
            .cached_session_count = &cached_count,
        },
        .current_model = e,
        .prefix_cache_mem_resolver = wrapMemResolver(Hooks.resolve),
        .budget_revise_gen = &gen,
        .sync_parked = Hooks.syncParked,
    });
    try testing.expectEqual(@as(u64, 0), e.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u32, 4), e.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(usize, 4), e.prefix_cache.?.entries.items.len);

    // 2. Transition max_kv_bytes -> 2 GiB: max_entries expands back to 128.
    Hooks.next_budget = 2 << 30;
    reviseHotCacheBudgets(.{
        .residency = .{
            .io = testing.io,
            .registry = reg,
            .storage = .{},
            .tiers_declined = &declined,
            .metrics = null,
            .digest_mu = &digest_mu,
            .cached_sessions = &cached_sessions,
            .cached_session_count = &cached_count,
        },
        .current_model = e,
        .prefix_cache_mem_resolver = wrapMemResolver(Hooks.resolve),
        .budget_revise_gen = &gen,
        .sync_parked = Hooks.syncParked,
    });
    try testing.expectEqual(@as(u64, 2 << 30), e.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u32, 128), e.prefix_cache.?.max_entries);
}

test "H2-01: flushLiveStates and rearmDeclinedTiers visit all >16 resident models without truncation" {
    const total: usize = 20;
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, total, 0, null);
    defer reg.deinit();

    var cfgs: [total]model_mod.ModelConfig = undefined;
    var entries: [total]*LoadedModel = undefined;
    for (0..total) |i| {
        cfgs[i] = .{ .model_type = "qwen4_exp", .prefix_cache = .{ .disk_declined = true } };
        var id_buf: [16]u8 = undefined;
        var path_buf: [24]u8 = undefined;
        const id = try std.fmt.bufPrint(&id_buf, "m-{d:0>2}", .{i});
        const path = try std.fmt.bufPrint(&path_buf, "/m-{d:0>2}", .{i});
        const e = try reg.registerStub(id, path, 1);
        e.state = .ready;
        e.config = &cfgs[i];
        entries[i] = e;
    }
    defer for (entries) |e| {
        e.state = .unloaded;
        e.config = null;
    };

    const StubAttach = struct {};
    const Hooks = struct {
        var rearmed: usize = 0;
        var flushed: usize = 0;
        var synced: usize = 0;
        fn rearm(_: std.mem.Allocator, _: std.Io, entry: *LoadedModel, _: StubAttach, _: []const u8) bool {
            rearmed += 1;
            entry.config.?.prefix_cache.setDiskDeclined(false);
            return true;
        }
        fn flushResident(_: *LoadedModel, _: []const u8) void {
            flushed += 1;
        }
        fn syncParked(_: *LoadedModel) void {
            synced += 1;
        }
        fn syncParkedC(_: *LoadedModel) callconv(.c) void {
            synced += 1;
        }
    };
    Hooks.rearmed = 0;
    Hooks.flushed = 0;
    Hooks.synced = 0;

    var rearm: RearmState = .{
        .forced = std.atomic.Value(bool).init(true),
        .sw = io_util.Stopwatch.init(testing.io),
        .wait_ns = sched_policy.REARM_PROBE_NS,
    };
    var declined = std.atomic.Value(u32).init(total);
    var gen = std.atomic.Value(u64).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [4]metrics_mod.Session = undefined;
    var cached_count: usize = 0;

    rearmDeclinedTiers(
        StubAttach,
        testing.allocator,
        &rearm,
        &declined,
        .{},
        .{
            .residency = .{
                .io = testing.io,
                .registry = reg,
                .storage = .{},
                .tiers_declined = &declined,
                .metrics = null,
                .digest_mu = &digest_mu,
                .cached_sessions = &cached_sessions,
                .cached_session_count = &cached_count,
            },
            .current_model = entries[0],
            .prefix_cache_mem_resolver = null,
            .budget_revise_gen = &gen,
            .sync_parked = Hooks.syncParkedC,
        },
        Hooks.rearm,
    );
    try testing.expectEqual(total, Hooks.rearmed);
    try testing.expectEqual(@as(u32, 0), declined.load(.acquire));
    for (0..total) |i| try testing.expect(!cfgs[i].prefix_cache.diskDeclined());

    var live_unflushed = std.atomic.Value(bool).init(true);
    flushLiveStates(testing.io, reg, &live_unflushed, "idle", Hooks.flushResident, Hooks.syncParked);
    try testing.expect(!live_unflushed.load(.acquire));
    try testing.expectEqual(total, Hooks.flushed);
    try testing.expectEqual(total, Hooks.synced);
}

test "flushLiveStates: preserves live_unflushed when dirty lazy RAM entry fails or skips on idle flush" {
    const cpu = mlx.gpuStream();
    const saved_wt = prefix_cache_mod.shared().disk_write_through_override;
    defer prefix_cache_mod.shared().disk_write_through_override = saved_wt;
    prefix_cache_mod.shared().disk_write_through_override = false;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();

    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp" };
    const entry = try reg.registerStub("m-dirty", "/m-dirty", 1);
    entry.state = .ready;
    entry.config = &cfg;
    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.state = .unloaded;
        entry.config = null;
    }
    const hc = &entry.prefix_cache.?;
    const kv_disk_cache = @import("../kv_disk_client.zig");
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "fp-cp-unflushed", 0, 128);
    hc.lazy_disk_persist = true;

    var toks: [512]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(7500 + i);
    var kv = try trunk.KVCache.init(testing.allocator, 2);
    defer kv.deinit();
    try @import("../prefix_cache_helpers_test.zig").testFillCache(&kv, cpu, 2, toks.len);
    _ = try hc.commit(&kv, &toks, false);
    try testing.expect(hc.hasDirtyEntries());

    const Hooks = struct {
        fn flushResident(m: *LoadedModel, why: []const u8) void {
            if (m.prefix_cache) |*cache| cache.flushDirtyEntries(mlx.gpuStream(), why);
        }
        fn syncParked(_: *LoadedModel) void {}
    };

    hc.disk.?.store_declined = true;
    var live_unflushed = std.atomic.Value(bool).init(true);
    flushLiveStates(testing.io, reg, &live_unflushed, "idle", Hooks.flushResident, Hooks.syncParked);
    try testing.expect(hc.hasDirtyEntries());
    try testing.expect(live_unflushed.load(.acquire));

    hc.disk.?.store_declined = false;
    flushLiveStates(testing.io, reg, &live_unflushed, "shutdown", Hooks.flushResident, Hooks.syncParked);
    try testing.expect(!hc.hasDirtyEntries());
    try testing.expect(!live_unflushed.load(.acquire));
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
}

test "rearmDeclinedTiers republishes tiers_declined when decline clears without arming or when none remain" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();

    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen4_exp", .prefix_cache = .{ .disk_declined = true } };
    const entry = try reg.registerStub("cleared", "/cleared", 1);
    entry.state = .ready;
    entry.config = &cfg;
    defer {
        entry.state = .unloaded;
        entry.config = null;
    }

    const StubAttach = struct {};
    const Hooks = struct {
        fn clearWithoutArm(_: std.mem.Allocator, _: std.Io, m: *LoadedModel, _: StubAttach, _: []const u8) bool {
            m.config.?.prefix_cache.setDiskDeclined(false);
            return false;
        }
        fn syncParkedC(_: *LoadedModel) callconv(.c) void {}
    };

    var rearm: RearmState = .{
        .forced = std.atomic.Value(bool).init(true),
        .sw = io_util.Stopwatch.init(testing.io),
        .wait_ns = sched_policy.REARM_PROBE_NS,
    };
    var declined = std.atomic.Value(u32).init(1);
    var gen = std.atomic.Value(u64).init(0);
    var digest_mu: std.Io.Mutex = .init;
    var cached_sessions: [2]metrics_mod.Session = undefined;
    var cached_count: usize = 0;

    const target: BudgetReviseTarget = .{
        .residency = .{
            .io = testing.io,
            .registry = reg,
            .storage = .{},
            .tiers_declined = &declined,
            .metrics = null,
            .digest_mu = &digest_mu,
            .cached_sessions = &cached_sessions,
            .cached_session_count = &cached_count,
        },
        .current_model = entry,
        .prefix_cache_mem_resolver = null,
        .budget_revise_gen = &gen,
        .sync_parked = Hooks.syncParkedC,
    };

    // Case 1: rearm_disk_tier clears disk_declined and returns false -> tiers_declined must drop to 0.
    rearmDeclinedTiers(StubAttach, testing.allocator, &rearm, &declined, .{}, target, Hooks.clearWithoutArm);
    try testing.expect(!cfg.prefix_cache.diskDeclined());
    try testing.expectEqual(@as(u32, 0), declined.load(.acquire));

    // Case 2: stale tiers_declined > 0 when no declined ready models remain -> tiers_declined must drop to 0.
    declined.store(2, .release);
    rearm.forced.store(true, .release);
    rearmDeclinedTiers(StubAttach, testing.allocator, &rearm, &declined, .{}, target, Hooks.clearWithoutArm);
    try testing.expectEqual(@as(u32, 0), declined.load(.acquire));
}
