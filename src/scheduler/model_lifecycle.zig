//! Acyclic leaf owning on-demand cold model loading, eviction planning, unload/idle-evict,
//! disk re-arm signaling, and prefix-cache admin RPCs for `Scheduler`.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../model_load.zig`, `../model_load/*`, `../static_bill.zig`, or
//! architecture modules. Concrete `Scheduler`, `LoadRequest`, and model-load/arch hooks
//! are supplied by `src/scheduler.zig` via `Deps`.
const std = @import("std");
const builtin = @import("builtin");
const bills_policy = @import("../billing/policy.zig");
const bills_refusal = @import("../billing/refusal.zig");
const control_plane = @import("control_plane.zig");
const cooler_side = @import("../cooler_side.zig");
const dflash_mod = @import("../dflash.zig");
const expert_plan = @import("../expert_plan.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const model_settings = @import("../model_settings.zig");
const model_weights = @import("../model_weights.zig");
const prefix_cache_admin = @import("../prefix_cache_admin.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const streaming_budget = @import("../billing/budget.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const trunk = @import("../trunk.zig");

const LoadedModel = model_registry_mod.LoadedModel;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadReport = control_plane.LoadReport;
const UnloadRequest = control_plane.UnloadRequest;
const coldLoadDisk = control_plane.coldLoadDisk;

/// How long an unload waits for the requests that hold its model, new requests to it waiting behind it meanwhile,
/// before it refuses with `error.ModelBusy` and the model serves on.
pub const UNLOAD_DRAIN_MS: i64 = 30_000;

pub const UnloadedIdle = struct { id: []const u8, bytes: u64 };

/// Per-loaded-model runtime mount owned by `Scheduler`.
///
/// Groups the active resident model pointer and per-load runtime fields that exist
/// strictly while a model is mounted so startup load, reload, unload/eviction, and
/// scheduler teardown reset every per-model field atomically in one `reset()` / `deinit()`
/// path with zero stale fields bleeding across loads.
pub const ModelRuntime = struct {
    /// Active (most recently loaded) resident model, null when headless or unloaded.
    entry: ?*LoadedModel = null,
    /// Active model's DFlash drafter block size (0 when no drafter is bound).
    drafter_block_size: u32 = 0,
    /// Borrowed drafter path from the active `LoadedModel` (empty when unbound).
    drafter_path: []const u8 = "",
    /// Monotonic counter incremented on every mount or reset transition.
    load_generation: u64 = 0,
    /// Set on unload: the OS hands freed pages back lazily, so the budget revise repeats
    /// before each prefill batch while this is armed and settles as the ceiling recovers.
    budget_revise_sw: ?io_util.Stopwatch = null,

    pub fn isLoaded(self: *const ModelRuntime) bool {
        return self.entry != null;
    }

    pub fn config(self: *const ModelRuntime) ?*const model_mod.ModelConfig {
        const m = self.entry orelse return null;
        return m.config;
    }

    pub fn tokenizer(self: *const ModelRuntime) ?*const tokenizer_mod.Tokenizer {
        const m = self.entry orelse return null;
        return m.tokenizer;
    }

    pub fn hotPrefixCache(self: *const ModelRuntime) ?*prefix_cache_mod.HotPrefixCache {
        const m = self.entry orelse return null;
        return if (m.prefix_cache) |*hc| hc else null;
    }

    pub fn currentDflash(self: *const ModelRuntime) ?*dflash_mod.DflashModel {
        const m = self.entry orelse return null;
        return m.dflash;
    }

    /// Atomically binds `entry` as the active loaded model and refreshes all per-load
    /// fields from `entry` so no stale state carries over from an earlier load.
    pub fn mount(self: *ModelRuntime, entry: *LoadedModel) void {
        self.entry = entry;
        self.drafter_block_size = entry.drafter_block_size;
        self.drafter_path = entry.drafter_path;
        self.load_generation +%= 1;
    }

    pub fn armBudgetRevise(self: *ModelRuntime, io: std.Io) void {
        self.budget_revise_sw = io_util.Stopwatch.init(io);
    }

    pub fn clearBudgetRevise(self: *ModelRuntime) void {
        self.budget_revise_sw = null;
    }

    /// Atomically clears every per-loaded-model field back to its unloaded baseline.
    /// Does not free the registry-owned `LoadedModel` itself (the registry owns it).
    pub fn reset(self: *ModelRuntime) void {
        self.entry = null;
        self.drafter_block_size = 0;
        self.drafter_path = "";
        self.budget_revise_sw = null;
        self.load_generation +%= 1;
    }

    /// Unloads every `.ready`/`.evicting` entry in `registry` and resets this runtime.
    pub fn deinit(self: *ModelRuntime, registry: *ModelRegistry, io: std.Io) void {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        var it = registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (e.state == .ready or e.state == .evicting) {
                e.unloadResident();
                registry.finalizeEvictionLocked(e);
            }
        }
        self.reset();
    }
};

pub fn ModelLifecycleFor(comptime Deps: type) type {
    const Scheduler = Deps.Scheduler;
    const LoadRequest = Deps.LoadRequest;

    return struct {
        /// Plan 05 Phase D: resolve `id_or_empty` ("" / "sushi" → default)
        /// to a refcounted, ready `*LoadedModel`. Cold-loads on demand: if the
        /// entry is `.unloaded`, parses CPU state, picks an LRU victim if
        /// over caps, and posts a `LoadRequest` to the inference thread,
        /// blocking until the load completes.
        ///
        /// Caller MUST call `release(lm)` once done.
        pub fn ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
            if (shutdownAsked(self)) return error.Shutdown;
            return refuseAfterShutdown(self, try ensureLoadedWith(self, id_or_empty, false, report));
        }

        /// `ensureLoaded` for an explicit load request: a model whose last load failed is tried again with the
        /// current settings and memory instead of answering from the stored failure.
        pub fn ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
            if (shutdownAsked(self)) return error.Shutdown;
            return refuseAfterShutdown(self, try ensureLoadedWith(self, id_or_empty, true, report));
        }

        /// Every route asked after a shutdown answers it, whatever the model's state: checked at the entry of every model
        /// call, and again on a model held or loaded as the shutdown came.
        pub fn shutdownAsked(self: *const Scheduler) bool {
            return self.registry.shutting_down.load(.acquire) or self.services.shutdownRequested();
        }

        pub fn refuseAfterShutdown(self: *Scheduler, lm: *LoadedModel) error{Shutdown}!*LoadedModel {
            if (!shutdownAsked(self)) return lm;
            self.registry.releaseStatus(lm);
            return error.Shutdown;
        }

        pub fn ensureLoadedWith(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
            // A rescan can retire the entry this load resolved before it claims it: resolve again, and find the entry the
            // registry lists under that id now (a folder moved back) or none.
            var tries: u8 = 0;
            while (true) : (tries += 1) {
                return ensureLoadedOnce(self, id_or_empty, retry_failed, report) catch |err| switch (err) {
                    error.EntryRetired => if (tries < 3) continue else error.UnknownModelId,
                    else => err,
                };
            }
        }

        pub fn ensureLoadedOnce(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
            var unread: LoadReport = .{};
            const rep = report orelse &unread;
            rep.* = .{};
            // Fast path: ready entries. registry.ensureLoaded handles waiting
            // out .loading / .evicting transitions by other callers.
            const fast_result = self.registry.ensureLoadedNaming(id_or_empty, retry_failed, &rep.stored);
            if (fast_result) |lm| return lm else |err| switch (err) {
                error.NotLoaded => {}, // fall through to slow path
                else => return err,
            }

            // Slow path: cold load. Resolve the entry. Re-acquire mutex and
            // re-check state — between the fast-path call and now another
            // caller could have completed the load.
            const entry = try self.registry.resolveEntry(id_or_empty);
            var gate_buf: [512]u8 = undefined;
            if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

            // CPU-only pre-load: parse config / load tokenizer / load chat
            // config. Cheap (~tens of ms); kept outside the mutex so other
            // requests on other models stay unblocked. On failure, the attempt
            // stores it so /v1/models surfaces the failure (and future
            // ensureLoaded calls fail fast instead of re-tripping the same parse
            // error). FileNotFound / parse errors land here.
            var attempt = self.registry.beginAttempt(entry);
            defer attempt.end();
            const settings = model_settings.overrideFor(self.allocator, self.io, entry.path);
            const cpu_state = Deps.preloadCpuState(self.allocator, self.io, entry.path) catch |err| {
                attempt.outcome = .{ .failed = err };
                rep.failed = err;
                return ModelRegistry.loadErrorFromName(@errorName(err));
            };
            // Ownership: on success transfers to the entry inside the
            // inference thread's `doLoadOnInferenceThread`; on any error from
            // here on, free them ourselves before returning.
            var owned = cpu_state;
            var owned_active: bool = true;
            defer if (owned_active) Deps.freeCpuState(self.allocator, &owned);
            Deps.applyModelSettings(owned.config, settings);
            Deps.stampLoopAvailability(self.io, owned.config, entry.path);
            if (comptime builtin.is_test) if (self.test_on_cooler) |on| cooler_side.forTest(owned.config, on);
            var launch_buf: [384]u8 = undefined;
            if (Deps.launchRefusal(&launch_buf, owned.config, self.kv_quant, self.ctx_size_flag, trunk.Trunk.mtp_head_kv_quant_flag)) |r| {
                log.err("{s}\n", .{r.line});
                rep.record(r.line);
                return r.err;
            }

            // Victims selected by the eviction planner (multi-victim: one load may
            // need to free several models to fit). Lives on this stack frame; the
            // slice handed to the LoadRequest stays valid while we block on `done`.
            var victims_buf: [16]*LoadedModel = undefined;
            var n_victims: usize = 0;

            if (self.memory_budget_tenths == 0 and self.ssd_budget_bytes == 0 and owned.config.overrides.budget_settings_conflict) {
                log.err("{s}\n", .{streaming_budget.budget_settings_conflict_msg});
                rep.record(streaming_budget.budget_settings_conflict_msg);
                return error.ConflictingBudgetSettings;
            }
            // Single-pass CheckpointCatalog opened ONCE across both the cold-load gate and the
            // inference-thread load (`req.catalog` borrows `&gate_catalog` until `req.done`).
            var gate_catalog = Deps.openLoadCatalog(self.io, self.allocator, entry.path, owned.config);
            defer if (gate_catalog) |*c| c.deinit();

            const settings_choice = streaming_budget.resolveBudget(
                self.memory_budget_tenths,
                self.ssd_budget_bytes,
                owned.config.overrides.memory_budget_tenths,
                owned.config.overrides.ssd_budget_gb,
                owned.config.supportsExpertStreaming(),
            );
            const settings_budget = settings_choice.bytes;
            const streaming_gate_bytes: ?u64 = blk_gate: {
                const gate_scope = if (gate_catalog) |*c| c.enter() else null;
                defer if (gate_scope) |s| s.end();
                break :blk_gate if (expert_plan.expertStreamingEngaged(
                    owned.config.supportsExpertStreaming(),
                    owned.config.expertStreamingRequired(),
                    settings_budget,
                )) blk: {
                    if (settings_budget == 0 and streaming_budget.ramDefaultTierFor(owned.config) == null) return error.ExpertStreamingRequired;
                    const mtp = Deps.mtpChoiceFor(self.mtp, owned.config);
                    const head_supported = if (gate_catalog) |*c|
                        Deps.streamedHeadSupportedFromCatalog(self.io, self.allocator, c, owned.config)
                    else
                        Deps.streamedHeadSupportedAt(self.io, self.allocator, owned.config, entry.path);
                    const verdict = Deps.mtpStreamingVerdict(mtp, head_supported);
                    switch (verdict) {
                        .keep => owned.config.stream_mtp_head = true,
                        .refuse => return error.ExpertStreamingMtpUnsupported,
                        .drop_settings => owned.config.overrides.mtp = false,
                        .drop_default, .off => {},
                    }
                    const assistant_bytes = try Deps.streamedAssistantBytes(self.io, self.allocator, owned.config, self.no_drafter, Deps.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path), entry.path);
                    const geom = if (gate_catalog) |*c|
                        try Deps.computeStreamingGeometry(self.io, self.allocator, c, owned.config)
                    else
                        try Deps.computeStreamingGeometryForDir(self.io, self.allocator, entry.path, owned.config);
                    const load_vision = Deps.coldLoadVision(owned.config, true);
                    // Stamp `--memory-budget-gb` / `memory_budget_gb` onto a planning copy BEFORE `packFromGeometry`
                    // so `admission.residentExtra` prices the exact host RowCache/scale tier runtime allocates.
                    var plan_cfg = owned.config.*;
                    if (settings_choice.mode == .total_memory) plan_cfg.expert_memory_budget_tenths = settings_choice.tenths;
                    const pack = streaming_budget.packFromGeometry(&geom, &plan_cfg, assistant_bytes);
                    const gate_budget: streaming_budget.SsdBudgetChoice = if (settings_choice.mode == .total_memory or settings_budget > 0)
                        settings_choice
                    else
                        .{ .bytes = Deps.ramDefaultFromGeometry(self.io, &plan_cfg, &geom, streaming_budget.ramDefaultTierFor(&plan_cfg).?, load_vision, assistant_bytes, null).bytes, .origin = .ram_default, .setting_ignored = false };
                    const gate_solved = streaming_budget.resolveStreamedColdLoadGate(&pack, gate_budget.mode, gate_budget.bytes, load_vision, mtp.on, true) catch |e| {
                        if (e == error.SsdBudgetBelowResident) {
                            var text_buf: [512]u8 = undefined;
                            const text = Deps.ssdBudgetBelowRefusalFromGeometry(&text_buf, &plan_cfg, &geom, entry.path, gate_budget, load_vision, assistant_bytes);
                            log.err("{s}\n", .{text});
                            rep.record(text);
                        }
                        return e;
                    };
                    switch (gate_solved) {
                        .too_small => |ts| {
                            const src: bills_refusal.BudgetSource = if (settings_choice.origin == .flag) .flag else .setting;
                            var text_buf: [640]u8 = undefined;
                            if (ts.below_vision) {
                                const text = streaming_budget.memoryBudgetVisionRefusal(&text_buf, settings_choice.tenths, pack.split.vision, ts.min_tenths, src);
                                log.err("{s}\n", .{text});
                                rep.record(text);
                                return error.SsdBudgetBelowVision;
                            }
                            const text = bills_refusal.memoryBudgetBelowText(&text_buf, settings_choice.tenths, .{
                                .min_tenths = ts.min_tenths,
                                .total_need_bytes = ts.floor.total_need_bytes,
                                .weights_and_scratch_bytes = ts.floor.weights_budget_bytes -| ts.floor.cache_bytes,
                                .cache_floor_bytes = ts.floor.cache_bytes,
                                .serving_bytes = ts.floor.serving_bytes,
                            }, src, false);
                            log.err("{s}\n", .{text});
                            rep.record(text);
                            return error.SsdBudgetBelowResident;
                        },
                        .gate_bytes => |bytes| break :blk bytes,
                    }
                } else if (try Deps.coldLoadBill(.{
                    .io = self.io,
                    .allocator = self.allocator,
                    .config = owned.config,
                    .path = entry.path,
                    .load_vision = Deps.coldLoadVision(owned.config, false),
                    .mtp_on = Deps.mtpChoiceFor(self.mtp, owned.config).on,
                    .no_drafter = self.no_drafter,
                    .drafter_dir = Deps.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                    .load_serving_bill = self.services.storage.load_serving_bill,
                })) |bill|
                    bill
                else if (model_weights.usesSushiQuantMemoryBill(owned.config))
                    try Deps.residentColdLoadBillBytes(
                        self.io,
                        self.allocator,
                        owned.config,
                        entry.path,
                        Deps.coldLoadVision(owned.config, false),
                        Deps.mtpChoiceFor(self.mtp, owned.config).on,
                        self.no_drafter,
                        Deps.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                        self.services.storage.load_serving_bill,
                    )
                else
                    null;
            };

            // ── Stage 1 (registry mutex): claim .loading, plan eviction.
            {
                self.registry.mutex.lockUncancelable(self.io);
                errdefer self.registry.mutex.unlock(self.io); // the one unlock of every error return

                // Wait out any concurrent .loading / .evicting state.
                wait_loop: while (true) {
                    switch (entry.state) {
                        .ready => {
                            _ = entry.refcount.fetchAdd(1, .acq_rel);
                            self.registry.mutex.unlock(self.io);
                            return entry;
                        },
                        .loading, .evicting => {
                            try self.registry.waitStateChangeLocked();
                            continue :wait_loop;
                        },
                        .unloaded, .error_state => {
                            if (entry.state == .error_state and !retry_failed) {
                                rep.stored.set(entry.error_name);
                                return ModelRegistry.loadErrorFromName(entry.error_name);
                            }
                            // Another model's load turns resident when it ends: plan after it, so a model switch queues
                            // behind it instead of loading past the count cap. A stored failure stays until the claim.
                            if (self.registry.otherLoadInFlightLocked(entry)) {
                                try self.registry.waitStateChangeLocked();
                                continue :wait_loop;
                            }
                            break :wait_loop;
                        },
                    }
                }
                // Checked again under the mutex a download start holds while it enqueues, so the two never overlap.
                if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

                try attempt.claimLocked();

                // Estimate post-load bytes (`gateEstimateBytes`).
                const estimated: u64 = streaming_gate_bytes orelse bills_policy.gateEstimateBytes(entry.bytes_on_disk, owned.config.num_hidden_layers, owned.config.hidden_size);

                // Reserve this load's estimate BEFORE planning eviction, so a
                // concurrent loader sees the pending allocation in its own gate.
                // Without this, two loads can both read a stale resident total
                // (one's bytes not yet committed at markReady), both skip eviction,
                // and oversubscribe GPU memory → Metal OOM → process crash.
                self.registry.reserveLoadWithLedgerLocked(entry, estimated, Deps.onLedger(owned.config, true));

                // Evict LRU victims until both caps hold for this reservation
                // (multi-victim). On failure — every other resident model is pinned
                // by an in-flight request — roll back and surface a 503 instead of
                // loading anyway and crashing.
                switch (self.registry.planEvictionsDetailedLocked(entry.id, &victims_buf)) {
                    .admit => |ad| {
                        n_victims = ad.victims_len;
                    },
                    .refuse => |r| {
                        // Name the numbers. A refusal that logs NOTHING sends the user
                        // hunting for a concurrent request that does not exist: on an
                        // idle server the cause is always the static cap (#126), and
                        // the flag that moves it is not otherwise discoverable.
                        if (r.reason == .count_cap) {
                            log.err("Refusing to load {s}: --max-resident-models is {d} and {d} model(s) are resident, none evictable (each is serving a request). Retry when one ends, or raise the cap.\n", .{
                                entry.id, self.registry.max_resident_models, self.registry.countLoadedLocked(),
                            });
                            return error.ResidentModelsCapReached;
                        }
                        var text_buf: [768]u8 = undefined;
                        const text = bills_refusal.residentBudgetRefusalText(&text_buf, estimated, r.bounds.cap, r.bounds.held, self.registry.countLoadedLocked());
                        log.err("Refusing to load {s}: {s}\n", .{ entry.id, text });
                        rep.record(text);
                        return error.NotEnoughMemory;
                    },
                }
                attempt.victims = victims_buf[0..n_victims];
                // Drain readers on each victim before the inference thread frees it.
                for (victims_buf[0..n_victims]) |v| try self.registry.waitForRefcountZeroLocked(v);
                self.registry.mutex.unlock(self.io);
            }

            // ── Stage 2: build + post LoadRequest, wait for completion.
            const cold_disk = coldLoadDisk(self.services.storage, owned.config, self.ssm_checkpoint_stride);
            if (comptime builtin.is_test) owned.config.test_skip_warm = self.test_skip_warm;
            var req = LoadRequest{
                .entry = entry,
                .config = owned.config,
                .tok = owned.tok,
                .chat_config = owned.chat_config,
                .model_dir = entry.path,
                .catalog = if (gate_catalog) |*c| c else null,
                // Every retained launch setting is re-applied from self.
                // `--no-drafter` / `--drafter` reach cold loads too; the path
                // itself is scoped by `coldLoadDrafterDir`.
                .drafter_dir = Deps.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                .no_drafter = self.no_drafter,
                .load_vision = Deps.coldLoadVision(owned.config, false),
                .warmup_eager = true,
                .kv_quant = self.kv_quant,
                .prefix_cache_mem_resolver = self.prefix_cache_mem_resolver,
                .prefix_cache_disk_resolver = self.prefix_cache_disk_resolver,
                .memory_budget_tenths = self.memory_budget_tenths,
                .ssd_budget_bytes = self.ssd_budget_bytes,
                .expert_cache_fit_resolver = self.expert_cache_fit_resolver,
                .ssm_checkpoint_stride = cold_disk.stride,
                .ssm_checkpoint_max = self.ssm_checkpoint_max,
                // Cold loads honor the launch-flag MTP settings too (same reason
                // as prefix-cache above) — pre-plumbing these were LoadRequest
                // defaults, so --no-mtp / --mtp-max-depth were silently dropped on
                // every on-demand load and model switch.
                .mtp = self.mtp,
                .mtp_head_kv_quant = self.mtp_head_kv_quant,
                .mtp_depth = self.mtp_depth,
                .evict_entries = victims_buf[0..n_victims],
            };

            try Deps.postAdmin(self, .{ .load_model = &req });
            attempt.posted();

            // Block until the inference thread signals done.
            req.done_mu.lockUncancelable(self.io);
            while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
            req.done_mu.unlock(self.io);

            // On success the inference thread took ownership of cpu_state; otherwise we still hold it.
            attempt.outcome = req.outcome;
            switch (req.outcome) {
                .pending => unreachable, // `done` comes with an outcome
                .ok => {},
                .shutdown => return error.Shutdown,
                .failed => |err| {
                    rep.failed = err;
                    rep.context = req.memory_context_refusal;
                    if (req.refusal_text_len > 0) rep.record(req.refusal_text[0..req.refusal_text_len]);
                    // Mapped to a typed error so a memory-preflight refusal surfaces as a
                    // named 503, not the generic "Model load failed" 500 (#144).
                    return ModelRegistry.loadErrorFromName(@errorName(err));
                },
            }

            // Success — inference thread installed cpu_state onto the entry.
            owned_active = false;
            Deps.logConcurrency(owned.config);

            // Already referenced since the claim, so no other load evicted it; only an explicit
            // unload can have claimed it since `markReady`, and that is a 503, not a failed load.
            self.registry.mutex.lockUncancelable(self.io);
            const ready = entry.state == .ready;
            self.registry.mutex.unlock(self.io);
            if (!ready) return error.NotLoaded;
            attempt.kept = true;
            return entry;
        }

        /// Release a borrowed pointer obtained from `ensureLoaded`. Forwards
        /// to the registry so the refcount decrement + LRU clock bump happen
        /// under registry.mutex.
        pub fn release(self: *Scheduler, lm: *LoadedModel) void {
            self.registry.release(lm);
        }

        /// `release` for a status read — same refcount protocol, no recency
        /// stamp. See `ModelRegistry.releaseStatus`.
        pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
            self.registry.releaseStatus(lm);
        }

        pub fn unloadModel(self: *Scheduler, id_or_empty: []const u8) !void {
            return unloadModelIfIdle(self, id_or_empty, null);
        }

        /// `unloadModel` with an optional idle precondition, re-checked under the
        /// registry mutex at the moment we commit.
        pub fn unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) !void {
            if (shutdownAsked(self)) return error.Shutdown;
            const entry = try self.registry.resolveEntry(id_or_empty);
            {
                self.registry.mutex.lockUncancelable(self.io);
                wait: while (true) {
                    switch (entry.state) {
                        // Already free (or failed-load stub) → nothing to do.
                        .unloaded, .error_state => {
                            self.registry.mutex.unlock(self.io);
                            return;
                        },
                        // Another caller is mid load/evict — wait it out, then
                        // re-check (it may end up resident or unloaded).
                        .loading, .evicting => {
                            self.registry.waitStateChangeLocked() catch |err| {
                                self.registry.mutex.unlock(self.io);
                                return err;
                            };
                            continue :wait;
                        },
                        .ready => break :wait,
                    }
                }
                if (idle_window_ms) |window_ms| {
                    const now_ms = io_util.nowMsMonotonic(self.io);
                    if (!model_registry_mod.ModelRegistry.idleEvictable(entry, now_ms, window_ms)) {
                        self.registry.mutex.unlock(self.io);
                        return;
                    }
                }
                self.registry.markEvictingLocked(entry);
                const drained = self.registry.waitForRefcountZeroWithinLocked(entry, Scheduler.unload_drain_ms) catch |err| {
                    self.registry.unmarkEvictingLocked(entry);
                    self.registry.mutex.unlock(self.io);
                    return err;
                };
                if (!drained) {
                    const held = entry.refcount.load(.acquire);
                    self.registry.unmarkEvictingLocked(entry);
                    self.registry.mutex.unlock(self.io);
                    // Never nest `queue_mu` inside `registry.mutex`: count the slots that name this model after unlocking,
                    // so a leaked refcount is told apart from live work.
                    var pending: u32 = 0;
                    var prefilling: u32 = 0;
                    var decoding: u32 = 0;
                    var ids: [4]u64 = @splat(0);
                    var ids_n: usize = 0;
                    {
                        self.queue_mu.lockUncancelable(self.io);
                        defer self.queue_mu.unlock(self.io);
                        for (self.pending.items) |slot| {
                            if (slot.model != entry) continue;
                            pending += 1;
                            if (ids_n < ids.len) {
                                ids[ids_n] = slot.request_id;
                                ids_n += 1;
                            }
                        }
                        for (self.prefilling.items) |slot| {
                            if (slot.model != entry) continue;
                            prefilling += 1;
                            if (ids_n < ids.len) {
                                ids[ids_n] = slot.request_id;
                                ids_n += 1;
                            }
                        }
                        for (self.decoding.items) |slot| {
                            if (slot.model != entry) continue;
                            decoding += 1;
                            if (ids_n < ids.len) {
                                ids[ids_n] = slot.request_id;
                                ids_n += 1;
                            }
                        }
                    }
                    log.warn("[registry] unload of {s} refused: {d} request(s) still hold it after {d} ms (pending={d}, prefilling={d}, decoding={d}, reqs={any})\n", .{ entry.id, held, Scheduler.unload_drain_ms, pending, prefilling, decoding, ids[0..ids_n] });
                    return error.ModelBusy;
                }
                self.registry.mutex.unlock(self.io);
            }

            var req = UnloadRequest{ .entry = entry };
            Deps.postAdmin(self, .{ .unload_model = &req }) catch |err| {
                // Refused at the queue: the model serves on, so a request waiting on it does not wait on a job that never runs.
                self.registry.mutex.lockUncancelable(self.io);
                defer self.registry.mutex.unlock(self.io);
                if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
                return err;
            };
            req.done_mu.lockUncancelable(self.io);
            while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
            const shut = req.shutdown;
            req.done_mu.unlock(self.io);
            if (shut) {
                self.registry.mutex.lockUncancelable(self.io);
                defer self.registry.mutex.unlock(self.io);
                if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
                return error.Shutdown;
            }
        }

        /// A saved SSD-cache setting: the loop tries the declined tiers again at its next turn.
        pub fn requestDiskRearm(self: *Scheduler) void {
            self.rearm.forced.store(true, .release);
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            self.queue_cond.broadcast(self.io);
        }

        /// Runs an SSD prefix-tier job (a clear, or a new byte ceiling) on the inference thread and waits for the answer.
        pub fn prefixAdmin(self: *Scheduler, req_in: prefix_cache_admin.ClearRequest) !prefix_cache_admin.ClearRequest {
            var req = req_in;
            try Deps.postAdmin(self, .{ .prefix_admin = &req });
            req.done_mu.lockUncancelable(self.io);
            while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
            const shut = req.shutdown;
            req.done_mu.unlock(self.io);
            if (shut) return error.Shutdown;
            return req;
        }

        /// Unloads the least recently used resident model nobody holds, other than `keep`, on the
        /// inference thread. Null when none was idle or a request took it before the commit.
        pub fn unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
            self.registry.mutex.lockUncancelable(self.io);
            const entry = self.registry.pickLruEvictable(keep) orelse {
                self.registry.mutex.unlock(self.io);
                return null;
            };
            const bytes = entry.bytes_resident;
            self.registry.mutex.unlock(self.io);

            unloadModelIfIdle(self, entry.id, 0) catch return null;

            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            if (entry.state == .ready) return null;
            return .{ .id = entry.id, .bytes = bytes };
        }
    };
}
