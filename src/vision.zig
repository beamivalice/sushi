const std = @import("std");
const build_options = @import("build_options");
const mlx = @import("tensor.zig");
const metal = @import("metal.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const arch_media = @import("arch/media.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const timeline = @import("timeline_trace.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;

/// Test seam: overrides `arch_media.Tower.attachDynamic` and `detachTower` teardown for host-tier unit tests
/// (zero GPU / disk I/O).
pub const DynamicTestHooks = struct {
    attach_calls: usize = 0,
    detach_calls: usize = 0,
    fail_attach: ?anyerror = null,
    on_attach: ?*const fn (ctx: *DynamicTestHooks) anyerror!void = null,
    on_detach: ?*const fn (ctx: *DynamicTestHooks) void = null,
};
pub var dynamic_test_hooks: ?*DynamicTestHooks = null;

/// Scoped RAII handle holding a refcounted dynamic-attach lease on a `VisionEncoder`.
/// For resident towers, holds no dynamic refcount (`enc == null`); `release()` is idempotent.
pub const TowerLease = struct {
    enc: ?*VisionEncoder = null,

    pub fn release(self: *TowerLease) void {
        const enc = self.enc orelse return;
        self.enc = null;
        enc.releaseLease();
    }
};

/// Resident or dynamic image tower of a served model: exactly one patch-grid ViT of the arch that claims the config,
/// owning its own weights and GPU stream. `mode` is a tagged union so `.resident` always holds a loaded tower and
/// `.dynamic` exclusively owns attach/detach state (0 B GPU RAM at rest, attaching on demand for uncached media).
pub const VisionEncoder = struct {
    pub const Mode = union(enum) {
        unloaded,
        resident: arch_media.Tower,
        dynamic: *Dynamic,
    };

    allocator: std.mem.Allocator,
    /// Stream the patch arrays are made for and the per-image embeddings are joined on: the tower's own when it
    /// brings one.
    s: mlx.mlx_stream,
    /// Per-model host-RAM LRU cache for encoded image soft-token rows (inference thread only; freed on unload).
    emb_cache: vision_emb_cache.VisionEmbCache = .{},
    /// Lifecycle mode (layout-matched with `media_types.VisionEncoder.Mode`).
    mode: Mode = .unloaded,

    pub const Dynamic = struct {
        mutex: std.Io.Mutex = .init,
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []u8,
        config: ModelConfig,
        /// Dynamically attached tower while `attached == true` (null at rest).
        tower: ?arch_media.Tower = null,
        /// Active `EncodeRun` leases sharing the currently attached tower.
        active_leases: u32 = 0,
        /// Lock-free status flag read by `/props` and `/v1/models` HTTP handlers.
        attached: std.atomic.Value(bool) = .init(false),
        /// Peak attach bytes billed on `Line.vision_attach`.
        attach_bytes: u64 = 0,
        /// True when `attachTower` acquired a `Line.vision_attach` hold on `config.static_ledger`.
        ledger_reserved: bool = false,
    };

    fn embCacheBudget(config: *const ModelConfig) u64 {
        if (!config.visionEnabled()) return 0;
        const total_ram = @import("status.zig").getTotalMemBytes();
        const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
            config.expert_memory_budget_tenths
        else
            config.overrides.memory_budget_tenths;
        var model_budget: u64 = if (tenths > 0) (@as(u64, tenths) * (1 << 30)) / 10 else 0;
        if (config.static_ledger) |l| {
            const lb = l.budget();
            if (lb > 0 and lb < std.math.maxInt(u64)) {
                model_budget = if (model_budget > 0) @min(model_budget, lb) else lb;
            }
        }
        return vision_emb_cache.budgetBytesFor(total_ram, true, model_budget);
    }

    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !VisionEncoder {
        const tower = try arch_media.Tower.init(allocator, config, weights);
        const s = tower.ownStream() orelse mlx.engine.stream();
        const budget = embCacheBudget(&config);
        return .{
            .allocator = allocator,
            .s = s,
            .emb_cache = vision_emb_cache.VisionEmbCache.init(allocator, budget),
            .mode = .{ .resident = tower },
        };
    }

    /// Initializes a dynamic-vision encoder with `dyn.tower == null` (0 B resident vision weights at rest).
    /// Owns a heap-allocated `Dynamic` state (including a copy of `model_dir`) freed in `deinit()`.
    pub fn initDynamic(
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: ModelConfig,
        attach_bytes: u64,
    ) !VisionEncoder {
        const dir_copy = try allocator.dupe(u8, model_dir);
        errdefer allocator.free(dir_copy);
        const dyn = try allocator.create(Dynamic);
        errdefer allocator.destroy(dyn);
        dyn.* = .{
            .io = io,
            .allocator = allocator,
            .model_dir = dir_copy,
            .config = config,
            .attach_bytes = attach_bytes,
        };
        const budget = embCacheBudget(&config);
        return .{
            .allocator = allocator,
            .s = mlx.engine.stream(),
            .emb_cache = vision_emb_cache.VisionEmbCache.init(allocator, budget),
            .mode = .{ .dynamic = dyn },
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.emb_cache.deinit();
        switch (self.mode) {
            .unloaded => {},
            .resident => |*t| {
                t.deinit();
                self.mode = .unloaded;
            },
            .dynamic => |dyn| {
                self.detachTower();
                const a = dyn.allocator;
                a.free(dyn.model_dir);
                a.destroy(dyn);
                self.mode = .unloaded;
            },
        }
    }

    /// Returns a pointer to the currently resident or attached tower, or null when unloaded/detached.
    pub fn activeTower(self: *VisionEncoder) ?*arch_media.Tower {
        return switch (self.mode) {
            .unloaded => null,
            .resident => |*t| t,
            .dynamic => |dyn| if (dyn.tower) |*t| t else null,
        };
    }

    /// Acquires a scoped RAII `TowerLease` for encoding (`defer lease.release()`).
    /// - `.resident`: returns a no-op lease.
    /// - `.dynamic`: acquires a refcounted attach lease (attaching on demand if detached).
    /// - `.unloaded`: returns `error.VisionEncoderNotLoaded`.
    pub fn acquireTower(self: *VisionEncoder) !TowerLease {
        return switch (self.mode) {
            .resident => .{},
            .dynamic => {
                try self.acquireLease();
                return .{ .enc = self };
            },
            .unloaded => error.VisionEncoderNotLoaded,
        };
    }

    pub fn isDynamic(self: *const VisionEncoder) bool {
        return self.mode == .dynamic;
    }

    /// Lock-free attachment query safe from HTTP handler threads (`/props`, `/v1/models`).
    pub fn isAttached(self: *const VisionEncoder) bool {
        return switch (self.mode) {
            .unloaded => false,
            .resident => true,
            .dynamic => |dyn| dyn.attached.load(.acquire),
        };
    }

    pub fn attachBytes(self: *const VisionEncoder) u64 {
        return switch (self.mode) {
            .dynamic => |dyn| dyn.attach_bytes,
            .resident, .unloaded => 0,
        };
    }

    /// Binds `ledger_ptr` once `openLedger` installs the live static ledger:
    /// - clamps `emb_cache.max_bytes` against `l.budget()` for both resident and dynamic encoders
    ///   (since `loadVisionEncoder` runs before `openLedger`, when `config.static_ledger == null`);
    /// - updates `Dynamic.config.static_ledger` so `attachTowerLocked` / `detachTowerLocked`
    ///   maintain `Line.vision_attach` refcounts directly.
    pub fn setStaticLedger(self: *VisionEncoder, ledger_ptr: ?*@import("billing/ledger.zig").Ledger) void {
        if (ledger_ptr) |l| {
            const lb = l.budget();
            if (lb > 0 and lb < std.math.maxInt(u64) and self.emb_cache.max_bytes > 0) {
                const capped = vision_emb_cache.budgetBytesFor(@import("status.zig").getTotalMemBytes(), true, lb);
                if (capped < self.emb_cache.max_bytes) {
                    self.emb_cache.max_bytes = capped;
                    if (self.emb_cache.total_bytes > capped) {
                        _ = self.emb_cache.evictBytes(self.emb_cache.total_bytes - capped);
                    }
                }
            }
        }
        switch (self.mode) {
            .dynamic => |dyn| {
                dyn.mutex.lockUncancelable(dyn.io);
                defer dyn.mutex.unlock(dyn.io);
                dyn.config.static_ledger = ledger_ptr;
            },
            .resident, .unloaded => {},
        }
    }

    /// Attaches the dynamic vision tower on demand if not already attached. No-op for resident towers
    /// or when already attached. Reserves `Line.vision_attach` on the static ledger if configured.
    pub fn attachTower(self: *VisionEncoder) !void {
        const dyn = switch (self.mode) {
            .dynamic => |d| d,
            .resident, .unloaded => return,
        };
        dyn.mutex.lockUncancelable(dyn.io);
        defer dyn.mutex.unlock(dyn.io);
        if (dyn.attached.load(.acquire)) return;
        if (dyn.tower != null) {
            dyn.attached.store(true, .release);
            return;
        }
        try self.attachTowerLocked(dyn);
    }

    fn attachTowerLocked(self: *VisionEncoder, dyn: *Dynamic) !void {
        const t0 = load_clock.now();
        var reserved_ledger = false;
        if (dyn.config.static_ledger) |l| {
            if (dyn.attach_bytes > 0) {
                try l.acquireVisionAttach(dyn.attach_bytes, null);
                reserved_ledger = true;
            }
        }
        errdefer if (reserved_ledger) {
            if (dyn.config.static_ledger) |l| {
                l.releaseVisionAttach();
                l.publish();
            }
        };

        if (comptime build_options.test_seams) {
            if (dynamic_test_hooks) |hooks| {
                if (hooks.fail_attach) |err| return err;
                if (hooks.on_attach) |cb| try cb(hooks);
                hooks.attach_calls += 1;
                dyn.ledger_reserved = reserved_ledger;
                dyn.attached.store(true, .release);
                emitVisionMemEvents("vision_attach", "alloc", dyn, dyn.attach_bytes, @returnAddress());
                return;
            }
        }

        const tower = try arch_media.Tower.attachDynamic(dyn.io, dyn.allocator, dyn.model_dir, dyn.config);
        dyn.tower = tower;
        self.s = tower.ownStream() orelse mlx.engine.stream();
        dyn.ledger_reserved = reserved_ledger;
        dyn.attached.store(true, .release);
        emitVisionMemEvents("vision_attach", "alloc", dyn, dyn.attach_bytes, @returnAddress());
        const ms = (load_clock.now() - t0) / std.time.ns_per_ms;
        log.info("[vision] dynamic tower attached ({d} MB) in {d} ms\n", .{ dyn.attach_bytes >> 20, ms });
    }

    fn emitVisionMemEvents(snap_tag: []const u8, life_op: []const u8, dyn: *const Dynamic, vision_bytes: u64, pc: usize) void {
        if (timeline.memTraceEnabled()) {
            timeline.recordMemLife(.{
                .op = life_op,
                .id = @intFromPtr(dyn),
                .bytes = dyn.attach_bytes,
                .tag = "vision_tower",
                .pc = pc,
            });
        }
        if (timeline.enabled()) {
            var extra: timeline.MemSnapshotExtra = .{ .vision_attach = vision_bytes };
            if (dyn.config.static_ledger) |l| {
                const snap = l.snapshot();
                extra.ledger_committed = snap.committed;
                extra.ledger_budget = snap.budget;
                extra.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
                extra.parked_bytes = snap.classBytes(.parked);
                if (extra.vision_attach == 0) extra.vision_attach = snap.of(.vision_attach);
            }
            timeline.recordMemSnapshotFull(snap_tag, extra);
        }
    }

    /// Deterministic zero-leak teardown of a dynamically attached tower:
    /// 1. Clear lock-free `attached` flag.
    /// 2. `mlx.engine.close()` FIRST so every vision tensor satisfies `store.seq <= s.sched.done` (zero stranded slabs).
    /// 3. `tower.deinit()` (destroys ViT arrays + arch-owned backing `Weights` inside the arch unit).
    /// 4. `metal.commitResident()` + `mlx.engine.trim()`.
    /// 5. Release `Line.vision_attach` on `static_ledger` if held.
    pub fn detachTower(self: *VisionEncoder) void {
        const dyn = switch (self.mode) {
            .dynamic => |d| d,
            .resident, .unloaded => return,
        };
        dyn.mutex.lockUncancelable(dyn.io);
        defer dyn.mutex.unlock(dyn.io);
        self.detachTowerLocked(dyn);
    }

    fn detachTowerLocked(self: *VisionEncoder, dyn: *Dynamic) void {
        if (!dyn.attached.load(.acquire) and dyn.tower == null and !dyn.ledger_reserved) return;
        dyn.attached.store(false, .release);

        if (comptime build_options.test_seams) {
            if (dynamic_test_hooks) |hooks| {
                hooks.detach_calls += 1;
                if (hooks.on_detach) |cb| cb(hooks);
                if (dyn.ledger_reserved) {
                    dyn.ledger_reserved = false;
                    if (dyn.config.static_ledger) |l| {
                        l.releaseVisionAttach();
                        l.publish();
                    }
                }
                emitVisionMemEvents("vision_detach", "unmap", dyn, 0, @returnAddress());
                return;
            }
        }

        const had_tower = dyn.tower != null;
        if (had_tower) {
            if (metal.deviceInitialized()) mlx.engine.close();
            if (dyn.tower) |*t| {
                t.deinit();
                dyn.tower = null;
            }
            if (metal.deviceInitialized()) {
                metal.commitResident();
                mlx.engine.trim();
            }
            self.s = mlx.engine.stream();
        }
        if (dyn.ledger_reserved) {
            dyn.ledger_reserved = false;
            if (dyn.config.static_ledger) |l| {
                l.releaseVisionAttach();
                l.publish();
            }
        }
        if (had_tower) {
            emitVisionMemEvents("vision_detach", "unmap", dyn, 0, @returnAddress());
            log.info("[vision] dynamic tower detached ({d} MB freed)\n", .{dyn.attach_bytes >> 20});
        }
    }

    /// Acquires a refcounted dynamic attach lease for an in-flight `EncodeRun`.
    /// Attaches the tower when `active_leases == 0`; concurrent runs reuse the attached tower.
    /// No-op for resident/unloaded encoders.
    pub fn acquireLease(self: *VisionEncoder) !void {
        const dyn = switch (self.mode) {
            .dynamic => |d| d,
            .resident, .unloaded => return,
        };
        dyn.mutex.lockUncancelable(dyn.io);
        defer dyn.mutex.unlock(dyn.io);
        if (!dyn.attached.load(.acquire)) {
            try self.attachTowerLocked(dyn);
        }
        dyn.active_leases += 1;
    }

    /// Releases a dynamic attach lease; detaches the tower deterministically when `active_leases` reaches 0.
    /// No-op for resident/unloaded encoders.
    pub fn releaseLease(self: *VisionEncoder) void {
        const dyn = switch (self.mode) {
            .dynamic => |d| d,
            .resident, .unloaded => return,
        };
        dyn.mutex.lockUncancelable(dyn.io);
        defer dyn.mutex.unlock(dyn.io);
        if (dyn.active_leases > 0) dyn.active_leases -= 1;
        if (dyn.active_leases == 0) {
            self.detachTowerLocked(dyn);
        }
    }

    /// Encode one image: `patches` is the processor's pixel_values [N, feat];
    /// `grid_h/grid_w` is the full patch grid. Returns [1, N/merge², out_hidden]
    /// (DeepSeek: the whole span, delimiters included).
    pub fn forwardPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (self.activeTower()) |t| return t.forward(patches, grid_h, grid_w);
        return error.NoPatchGridEncoder;
    }

    /// Whether the tower writes a request's image rows into the request's own buffer (`arch/media.zig` `writesMedia`).
    pub fn writesMedia(self: *const VisionEncoder) bool {
        return switch (self.mode) {
            .unloaded => false,
            .resident => |*t| t.writesMedia(),
            .dynamic => |dyn| if (dyn.tower) |*t| t.writesMedia() else arch_media.writesMediaForConfig(&dyn.config),
        };
    }

    /// Encode one VIDEO: `patches` holds `grid_t` temporal-patch groups'
    /// pixel_values concatenated (see `vision_common.buildPixelValuesVideo`).
    /// Only some towers have a video path.
    pub fn forwardVideoPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (self.activeTower()) |t| return t.forwardVideo(patches, grid_t, grid_h, grid_w);
        return error.NoVideoEncoder;
    }

    /// Whether the loaded vision tower supports video inputs.
    pub fn supportsVideo(self: *const VisionEncoder) bool {
        return switch (self.mode) {
            .unloaded => false,
            .resident => |*t| t.supportsVideo(),
            .dynamic => |dyn| if (dyn.tower) |*t| t.supportsVideo() else arch_media.supportsVideoForConfig(&dyn.config),
        };
    }
};
