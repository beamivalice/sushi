//! The engine's pipeline manifest for a Cooler load (`src/pipeline_manifest.zig`), for every arch: which manifest a load
//! starts from, what it makes ahead of the warm, and the manifest it leaves behind, rewritten after a request that made a
//! pipeline the warm did not. An arch names its scope (`coolerPipelineScope`: the pack and what selects its kernels).
//! Every case is one `[pipelines]` line.
const std = @import("std");
const build_options = @import("build_options");
const cooler_cells = @import("../cooler_cells.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const device = @import("sushi_device");
const load_clock = @import("../load_clock.zig");
const kv_quant = @import("../kv_quant.zig");
const manifest = @import("../pipeline_manifest.zig");
const expectError = @import("../test_expect.zig").expectError;
const engine_digest_abi = @import("../engine_digest_abi.zig");
const ModelConfig = @import("../model.zig").ModelConfig;

const cache = mlx.engine.pipeline_cache;
const registry = mlx.engine.pipeline_registry;

pub const RecipeEnv = struct {
    canonical: [*:0]const u8,
    legacy: ?[*:0]const u8 = null,
};

/// Shared-kernel environment switches that select which Metal kernels the engine makes or what their source says.
/// Canonical and legacy aliases resolve with canonical precedence and hash under the canonical key so either name
/// invalidates Cooler manifests identically.
pub const KernelEnv = enum {
    trellis_gemm_win,
    trellis_win_align,
    trellis_moe_shape_grid,
    trellis_swiglu_maxabs,
    trellis_int8_moe,
    trellis_routed_nax_off,
    trellis_m16_f16,
    trellis_pair_nsg,
    trellis_down_nsg,
    trellis_pair_nsplit,
    trellis_smat_min_rows,
    trellis_shared_smat_min_rows,
    m5u_kernel_opt,
    trellis_m5u_k6_trunk,
    hy4_horiz_front,
    force_gpu_family_fallback,
    router_pf_nax,
    enable_tf32,
    metal_xray_pick_cache,
};

pub const recipe_env = std.EnumArray(KernelEnv, RecipeEnv).init(.{
    .trellis_gemm_win = .{ .canonical = "SUSHI_TRELLIS_GEMM_WIN", .legacy = "SUSHI_EXL3_GEMM_WIN" },
    .trellis_win_align = .{ .canonical = "SUSHI_TRELLIS_WIN_ALIGN", .legacy = "SUSHI_EXL3_WIN_ALIGN" },
    .trellis_moe_shape_grid = .{ .canonical = "SUSHI_TRELLIS_MOE_SHAPE_GRID", .legacy = "SUSHI_EXL3_MOE_SHAPE_GRID" },
    .trellis_swiglu_maxabs = .{ .canonical = "SUSHI_TRELLIS_SWIGLU_MAXABS", .legacy = "SUSHI_EXL3_SWIGLU_MAXABS" },
    .trellis_int8_moe = .{ .canonical = "SUSHI_TRELLIS_INT8_MOE", .legacy = "SUSHI_EXL3_INT8_MOE" },
    .trellis_routed_nax_off = .{ .canonical = "SUSHI_TRELLIS_ROUTED_NAX_OFF", .legacy = "SUSHI_EXL3_ROUTED_NAX_OFF" },
    .trellis_m16_f16 = .{ .canonical = "SUSHI_TRELLIS_M16_F16", .legacy = "SUSHI_EXL3_M16_F16" },
    .trellis_pair_nsg = .{ .canonical = "SUSHI_TRELLIS_PAIR_NSG", .legacy = "SUSHI_EXL3_PAIR_NSG" },
    .trellis_down_nsg = .{ .canonical = "SUSHI_TRELLIS_DOWN_NSG", .legacy = "SUSHI_EXL3_DOWN_NSG" },
    .trellis_pair_nsplit = .{ .canonical = "SUSHI_TRELLIS_PAIR_NSPLIT", .legacy = "SUSHI_EXL3_PAIR_NSPLIT" },
    .trellis_smat_min_rows = .{ .canonical = "SUSHI_TRELLIS_SMAT_MIN_ROWS", .legacy = "SUSHI_EXL3_SMAT_MIN_ROWS" },
    .trellis_shared_smat_min_rows = .{ .canonical = "SUSHI_TRELLIS_SHARED_SMAT_MIN_ROWS", .legacy = "SUSHI_EXL3_SHARED_SMAT_MIN_ROWS" },
    .m5u_kernel_opt = .{ .canonical = "SUSHI_M5U_KERNEL_OPT" },
    .trellis_m5u_k6_trunk = .{ .canonical = "SUSHI_TRELLIS_M5U_K6_TRUNK" },
    .hy4_horiz_front = .{ .canonical = "SUSHI_HY4_HORIZ_FRONT" },
    .force_gpu_family_fallback = .{ .canonical = "SUSHI_FORCE_GPU_FAMILY_FALLBACK" },
    .router_pf_nax = .{ .canonical = "SUSHI_ROUTER_PF_NAX" },
    .enable_tf32 = .{ .canonical = "SUSHI_ENABLE_TF32", .legacy = "MLX_ENABLE_TF32" },
    .metal_xray_pick_cache = .{ .canonical = "METAL_XRAY_PICK_CACHE" },
});

/// Reads a manifest-tracked kernel environment switch with canonical-over-legacy precedence.
pub fn getEnv(comptime k: KernelEnv) ?[:0]const u8 {
    const entry = comptime recipe_env.get(k);
    const val = std.c.getenv(entry.canonical) orelse if (entry.legacy) |leg| std.c.getenv(leg) else null;
    return if (val) |v| std.mem.span(v) else null;
}

/// Normalized boolean for `SUSHI_HY4_HORIZ_FRONT` (default ON; `"0"/"false"/"off"/"no"` opts out).
pub fn hy4HorizFrontOn() bool {
    const v = getEnv(.hy4_horiz_front) orelse return true;
    if (v.len == 0) return true;
    if (std.mem.eql(u8, v, "0") or
        std.ascii.eqlIgnoreCase(v, "false") or
        std.ascii.eqlIgnoreCase(v, "off") or
        std.ascii.eqlIgnoreCase(v, "no")) return false;
    return true;
}

const gpu_arch_digest_key = "SUSHI_METAL_GPU_ARCH";

pub fn addRecipeEnv(d: *manifest.Digest) void {
    inline for (std.enums.values(KernelEnv)) |k| {
        if (k == .trellis_m5u_k6_trunk or k == .m5u_kernel_opt or k == .hy4_horiz_front) continue;
        if (getEnv(k)) |v| d.add(std.mem.span(comptime recipe_env.get(k).canonical), v);
    }
    if (device.gpuArchEnv()) |arch| d.add(gpu_arch_digest_key, arch);
    d.addInt("int8_prefill", @intFromBool(@import("sushi_trellis").kernels.int8PrefillActive()));
    d.addInt("int8_moe", @intFromBool(@import("sushi_trellis").kernels.int8MoeActive()));
    d.addInt("int8_moe_override", if (@import("sushi_trellis").kernels.int8MoeOverride()) |v| @as(u64, if (v) 2 else 1) else 0);
    d.addInt("routed_nax_off", @intFromBool(@import("sushi_trellis").kernels.routedNaxOff()));
    d.addInt("m5u_kernel_opt", @intFromBool(@import("sushi_trellis").policy.m5uOptEnvBool(std.c.getenv("SUSHI_M5U_KERNEL_OPT")) orelse true));
    d.addInt("m5u_k6_trunk", @intFromBool(@import("sushi_trellis").policy.m5uK6TrunkOn()));
    d.addInt("hy4_horiz_front", @intFromBool(hy4HorizFrontOn()));
}

/// Adds the KV quantization triple (`scheme`, `bits`, `group_size`) to a pipeline scope or warm-marker digest.
pub fn addKvQuantDigest(d: *manifest.Digest, kv: kv_quant.KVQuantConfig) void {
    d.addInt("kv scheme", @backingInt(kv.scheme));
    d.addInt("kv bits", kv.bits);
    d.addInt("kv group", kv.group_size);
}

/// Adds the common warm-marker preamble shared across Cooler arches: `scope`, `joined` row count,
/// optional `kv` quantization config, `keeps_tower` vision flag, and resolved expert-engine residency/drop.
pub fn addCommonWarmScope(
    d: *manifest.Digest,
    comptime scope_label: []const u8,
    scope: [16]u8,
    joined: usize,
    kv: ?kv_quant.KVQuantConfig,
    engine: ?*const @import("../expert_stream_types.zig").Engine,
    config: *const ModelConfig,
) void {
    d.add(scope_label, &scope);
    d.addInt("joined", joined);
    if (kv) |k| addKvQuantDigest(d, k);
    d.addInt("vision", @intFromBool(config.visionEnabled()));
    d.addInt("expert resident", @intFromBool(if (engine) |e| e.plan.resident else config.expert_resident));
    d.addInt("drop expert", if (engine) |e| e.geometry.drop_n else config.drop_expert);
}

/// Adds the common trunk/expert STQ quantization fields from `config` to a pipeline scope or warm-marker digest.
pub fn addQuantConfigDigest(d: *manifest.Digest, config: *const ModelConfig) void {
    const exp_rates = config.expert_quant_rates orelse 0;
    d.addInt("trunk quant rate", if (config.trunk_quant_rate) |r| r.n else 0);
    d.addInt("expert quant rate", config.expert_quant_rate.n);
    d.addInt("expert quant rates lo", @truncate(exp_rates));
    d.addInt("expert quant rates hi", @truncate(exp_rates >> 64));
    d.addInt("expert quant codebook", @backingInt(config.expert_quant_codebook));
    d.addInt("expert quant window", @backingInt(config.expert_quant_window));
    d.addInt("expert quant table", if (config.expert_quant_table) |t| @as(u64, t) + 1 else 0);
}

/// Checks whether `marker` is held by the settled manifest; if so, logs `skip_log` and returns true.
pub fn takeWarmMarker(marker: ?[16]u8, comptime skip_log: []const u8) bool {
    comptime std.debug.assert(std.mem.endsWith(u8, skip_log, "\n"));
    const mk = marker orelse return false;
    if (!registry.takeMarker(&mk)) return false;
    log.info(skip_log, .{});
    return true;
}

/// Records `marker` under `label` in the active pipeline registry when non-null.
pub fn recordWarmMarker(comptime label: []const u8, marker: ?[16]u8) void {
    const mk = marker orelse return;
    registry.recordMarker(label, &mk);
}

/// Returns true when `key` was already warmed in this process (persists across multi-model loads/unloads).
pub fn hasWarmedVisionKey(key: []const u8) bool {
    const st = shared();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.warmed_vision_mu.lockUncancelable(io);
    defer st.warmed_vision_mu.unlock(io);
    return st.warmed_vision_keys.contains(key);
}

/// Records `key` in the process-wide warmed vision key set (never cleared on model unload so dynamic runtime
/// `attachTower()` never triggers redundant warmups or contaminates another model's manifest).
pub fn markWarmedVisionKey(key: []const u8) void {
    const st = shared();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.warmed_vision_mu.lockUncancelable(io);
    defer st.warmed_vision_mu.unlock(io);
    if (st.warmed_vision_keys.contains(key)) return;
    const owned = std.heap.c_allocator.dupe(u8, key) catch return;
    st.warmed_vision_keys.put(std.heap.c_allocator, owned, {}) catch {
        std.heap.c_allocator.free(owned);
    };
}

/// Test-only: clears the process-wide `warmed_vision_keys` set.
pub fn clearWarmedVisionKeysForTest() void {
    comptime if (!build_options.test_seams) @compileError("clearWarmedVisionKeysForTest requires test_seams");
    const st = shared();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.warmed_vision_mu.lockUncancelable(io);
    defer st.warmed_vision_mu.unlock(io);
    var it = st.warmed_vision_keys.keyIterator();
    while (it.next()) |k| std.heap.c_allocator.free(k.*);
    st.warmed_vision_keys.clearRetainingCapacity();
}

/// Checks whether a vision tower warm marker `key` is already warm in this process or held by the settled manifest;
/// if so, populates the process-wide warmed set, logs the standard skip message, and returns true.
pub fn takeVisionWarmMarker(key: []const u8) bool {
    if (hasWarmedVisionKey(key)) {
        log.info("[vision] engine tower: pipelines already warm in process, no warm\n", .{});
        return true;
    }
    if (!registry.takeMarker(key)) return false;
    markWarmedVisionKey(key);
    log.info("[vision] engine tower: pipelines made from the manifest, no warm\n", .{});
    return true;
}

/// Records a completed vision tower warm marker `key` in both the process-wide set and (when a load manifest
/// is active or published) the active pipeline manifest. For dynamic runtime attaches after model load/switch,
/// use `markWarmedVisionKey(key)` directly so another model's published manifest is never contaminated.
pub fn recordVisionWarmMarker(key: []const u8) void {
    markWarmedVisionKey(key);
    registry.recordMarker("vision tower", key);
    rewriteLate();
}

const BuildKeySlot = struct {
    /// Canonical `engine_digest` slice (comptime static string from `engine_digest` options).
    digest: []const u8 = "",
    valid: bool = false,
    key: [16]u8 = undefined,

    fn matches(slot: BuildKeySlot, digest: []const u8) bool {
        return slot.valid and std.mem.eql(u8, slot.digest, digest);
    }
};

var build_key_mu: std.Io.Mutex = .init;
var cached_build_keys: [16]BuildKeySlot = @splat(.{});
var cached_archive_key: ?[16]u8 = null;

/// Deterministic build-time engine source digest for `arch_name` (or the combined fallback digest
/// when `arch_name` is null or unknown).
pub fn engineDigestFor(arch_name: ?[]const u8) []const u8 {
    return engine_digest_abi.forArch(arch_name);
}

/// Build digest for `arch_name` (`engine_digest(arch)` + `metallib` SHA-256 + GPU arch + OS build).
/// Independent of Mach-O `LC_UUID` so non-engine or other-arch rebuilds preserve `.same` hits.
pub fn buildKeyForArch(io: std.Io, arch_name: ?[]const u8) ![16]u8 {
    const digest = engineDigestFor(arch_name);
    if (!build_options.test_seams) {
        build_key_mu.lockUncancelable(io);
        defer build_key_mu.unlock(io);
        for (cached_build_keys) |slot| {
            if (slot.matches(digest)) return slot.key;
        }
    }
    var d: manifest.Digest = .{};
    var arch_buf: [64]u8 = undefined;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.addBuild(&d, io, digest, device.archName(&arch_buf), try mlx.engine.metallibPath(&path_buf));
    const key = d.hex();
    if (!build_options.test_seams) {
        build_key_mu.lockUncancelable(io);
        defer build_key_mu.unlock(io);
        for (cached_build_keys) |slot| {
            if (slot.matches(digest)) return slot.key;
        }
        for (&cached_build_keys) |*slot| {
            if (!slot.valid) {
                slot.* = .{ .digest = digest, .valid = true, .key = key };
                break;
            }
        }
    }
    return key;
}

pub fn buildKey(_: std.mem.Allocator, io: std.Io) ![16]u8 {
    return buildKeyForArch(io, null);
}

/// Build digest for `MTLBinaryArchive` (`metallib` SHA-256 + GPU arch + OS build, NO host `LC_UUID`),
/// so rebuilding `sushi` with an unchanged `sushi.metallib` hits the precompiled binary archive at 100%.
pub fn archiveBuildKey(io: std.Io) ![16]u8 {
    if (!build_options.test_seams) {
        build_key_mu.lockUncancelable(io);
        defer build_key_mu.unlock(io);
        if (cached_archive_key) |k| return k;
    }
    var d: manifest.Digest = .{};
    var arch_buf: [64]u8 = undefined;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.addArchiveBuild(&d, io, device.archName(&arch_buf), try mlx.engine.metallibPath(&path_buf));
    const key = d.hex();
    if (!build_options.test_seams) {
        build_key_mu.lockUncancelable(io);
        defer build_key_mu.unlock(io);
        cached_archive_key = key;
    }
    return key;
}

pub const Case = enum { off, none, unreadable, other_build, same };

/// A test's directory, in place of the process's root.
pub const SharedState = struct {
    root_hook: ?std.Io.Dir = null,
    state: LoadPipelines = .{},
    /// Process-scoped set of warmed vision tower keys (never cleared on `modelUnloaded()`).
    warmed_vision_mu: std.Io.Mutex = .init,
    warmed_vision_keys: std.StringHashMapUnmanaged(void) = .empty,
};
pub const state_cell = cooler_cells.arch_cooler_pipelines_state_ptr_cell;
pub fn shared() *SharedState {
    const slot = state_cell.get();
    if (slot.load(.acquire)) |p| return @ptrCast(@alignCast(p));
    const st = std.heap.c_allocator.create(SharedState) catch @panic("OOM");
    st.* = .{};
    if (slot.cmpxchgStrong(null, @ptrCast(st), .acq_rel, .acquire)) |existing| {
        std.heap.c_allocator.destroy(st);
        return @ptrCast(@alignCast(existing.?));
    }
    return st;
}

/// The root directory the process was given (`manifest.setRootFromHome`), made if it is missing. `reason` names why
/// there is none: nothing derives a default, so a process that was not given one keeps no manifest.
pub fn openRoot(io: std.Io, reason: *[]const u8) ?std.Io.Dir {
    if (shared().root_hook) |dir| return dir;
    const path = manifest.configuredRoot() orelse {
        reason.* = "no manifest root was given";
        return null;
    };
    return std.Io.Dir.cwd().createDirPathOpen(io, path, .{}) catch |e| {
        reason.* = @errorName(e);
        return null;
    };
}

pub fn threadCount() usize {
    return @min(std.Thread.getCpuCount() catch 4, 8);
}

/// The manifest of a completed warm, kept for post-load rewrites (`requestEnded` or a lazy vision warm).
/// A root opened from the process's path is reopened at each write so a directory removed and recreated is never stale.
pub const PublishedManifest = struct {
    a: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    from_path: bool,
    key: manifest.Key,
    archive_build: ?[16]u8 = null,
    written_gen: ?u64 = null,
    archive_loaded: bool = false,
    archive_recipes: usize = 0,
};

/// In-flight settled manifest context scoped strictly to its `Plan` (`Plan.deinit` clears it).
/// `trusted_warm` is true ONLY when `await()` succeeded on a `.same` manifest with zero failed pipelines.
/// While `in_flight` is true (between `await()` and `store()`/`deinit()`), `rewriteLate()` marks `dirty = true`
/// when `registry.generation != settled_gen` instead of writing `manifest.bin` mid-load so `store()` writes once.
pub const ActivePlan = struct {
    seq: u64,
    io: std.Io,
    root: ?std.Io.Dir,
    from_path: bool,
    key: manifest.Key,
    trusted_warm: bool,
    plan_identity: ?manifest.Key = null,
    previous: ?manifest.Key = null,
    missing_manifest: bool = false,
    settled_gen: u64 = 0,
    in_flight: bool = true,
    dirty: bool = false,
};

pub const Plan = struct {
    a: std.mem.Allocator,
    io: std.Io,
    root: ?std.Io.Dir,
    key: manifest.Key,
    key_ms: u64,
    plan_engine: ?[]const u8 = null,
    plan_identity: ?manifest.Key = null,
    found: manifest.Lookup,
    case: Case,
    why: []const u8 = "",
    threads: usize,
    /// Owning `LoadPipelines` instance (null = process-wide `shared().state`).
    owner: ?*LoadPipelines = null,
    /// Whether `root` came from the process's root path (`openRoot`), which a later write opens again.
    from_path: bool = false,
    /// Whether `root` is a handle this plan opened, which it closes.
    owns_root: bool = false,
    /// `LC_UUID`-independent `MTLBinaryArchive` build key (`metallib` SHA-256 + GPU + OS).
    archive_build: ?[16]u8 = null,
    /// What the last `settle` spent making pipelines ahead, and how many it made.
    made_ns: u64 = 0,
    made_count: u64 = 0,
    /// Whether `archive.bin` beside this key's manifest loaded cleanly and how many recipes it covered.
    archive_loaded: bool = false,
    archive_recipes: usize = 0,
    /// `pipeline_registry.recipes().len` captured at `begin` so non-marker recipes compiled before `await` are caught.
    begin_len: usize = 0,
    /// `pipeline_registry.generation` captured right after `await` settled, so warm loads with 0 new recipes skip disk rewrite.
    settled_gen: u64 = 0,
    /// True when `await` accepted an early marker or pre-await recipe not already present in the manifest on disk,
    /// or when a mid-load `rewriteLate()` deferred a dirty write to `store()`.
    manifest_dirty: bool = false,
    /// In-flight async preload state between `startAsync` and `await`.
    async_job: ?*cache.Job = null,
    async_archive: ?cache.Archive = null,
    async_t0: u64 = 0,
    async_started: bool = false,
    /// Sequence token linking this `Plan` to `owner.active` so `deinit()` clears it without clobbering a newer load.
    active_seq: u64 = 0,

    fn getOwner(p: *const Plan) *LoadPipelines {
        return p.owner orelse &shared().state;
    }

    pub fn deinit(p: *Plan) void {
        if (p.active_seq != 0) {
            const own = p.getOwner();
            if (own.active) |act| if (act.seq == p.active_seq) {
                own.active = null;
            };
            p.active_seq = 0;
        }
        if (p.async_job) |job| {
            cache.abort(job);
            p.async_job = null;
        }
        if (p.async_archive) |arch| {
            arch.release();
            p.async_archive = null;
        }
        p.found.deinit();
        // A path-made root is opened again by every later write and shape: this handle is the load's own.
        if (p.owns_root) {
            p.root.?.close(p.io);
            p.owns_root = false;
            p.root = null;
        }
    }

    pub fn bindPlanPack(p: *Plan, cat: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) void {
        p.plan_identity = null;
        const engine = p.plan_engine orelse return;
        if (p.root == null) return;
        const profile = device.current();
        var buf: [64]u8 = undefined;
        const pack = manifest.planPack(p.a, p.io, cat) catch return;
        p.plan_identity = manifest.planIdentity(p.key, engine, device.archName(&buf), profile, pack) catch null;
    }

    /// Launches pipeline creation on worker threads without blocking, so weight I/O can overlap with Metal pipeline loading.
    /// Must be paired with `await()` (or `deinit()` on error).
    pub fn startAsync(p: *Plan) void {
        if (p.async_started) return;
        p.async_started = true;
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        const recipes: []const manifest.Recipe = switch (p.found) {
            .same, .other => |l| l.recipes,
            else => &.{},
        };
        if (recipes.len == 0) return;
        if ((p.case == .same or p.case == .other_build) and p.from_path) {
            if (manifest.configuredRoot()) |root_path| {
                var path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const candidate: ?[:0]const u8 = blk: {
                    if (p.archive_build) |ab| {
                        if (manifest.archiveKeyPath(&path_buf, root_path, p.key.scope, ab)) |apath| {
                            if (std.c.access(apath.ptr, std.c.F_OK) == 0) break :blk apath;
                        } else |_| {}
                    }
                    if (p.case == .same) {
                        if (manifest.archivePath(&path_buf, root_path, p.key)) |legacy| {
                            if (std.c.access(legacy.ptr, std.c.F_OK) == 0) break :blk legacy;
                        } else |_| {}
                    }
                    break :blk null;
                };
                if (candidate) |apath| {
                    if (cache.openArchive(apath)) |a| {
                        p.async_archive = a;
                        p.archive_loaded = true;
                        p.archive_recipes = recipes.len;
                    } else |_| {
                        log.warn("[pipelines] binary archive {s} unreadable ({s}); building from sushi.metallib\n", .{ dir, cache.lastMetalError() });
                    }
                }
            }
        }
        p.async_t0 = load_clock.now();
        p.async_job = cache.startWithArchive(recipes, p.threads, p.async_archive) catch |e| {
            log.warn("[pipelines] manifest {s}: the workers did not start ({s}); the warm forwards run and rebuild it\n", .{ dir, @errorName(e) });
            if (p.async_archive) |a| {
                a.release();
                p.async_archive = null;
            }
            p.archive_loaded = false;
            p.archive_recipes = 0;
            p.case = .unreadable;
            return;
        };
    }

    /// Waits for `startAsync()` workers (calling `startAsync()` first if not yet started), installs preloaded
    /// pipelines into `stock`, and settles markers. True when every pipeline of this build's manifest succeeded.
    pub fn await(p: *Plan) bool {
        return p.getOwner().await(p);
    }

    /// Makes the pipelines of the manifest found, on worker threads. True when it made every pipeline of this build's
    /// manifest: an arch may then skip the warm forwards it runs only to make them.
    pub fn settle(p: *Plan) bool {
        return p.getOwner().settle(p);
    }

    /// After a complete warm: writes the manifest and binary archive synchronously when changed, and removes older
    /// builds of this scope. A failure is a warning, not a failed load.
    pub fn store(p: *Plan) void {
        p.getOwner().store(p);
    }

    /// After a complete warm on a serving boot: writes `manifest.bin` and prunes older builds synchronously, then
    /// offloads `MTLBinaryArchive` compilation/serialization onto a background thread managed by `p.owner`
    /// (joined cleanly on next load, unload, or teardown) so `markReadyLocked` / `/health 200` is never blocked.
    pub fn storeAsync(p: *Plan) void {
        p.getOwner().storeAsync(p);
    }
};

const ArchiveWriteJob = struct {
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    key: manifest.Key,
    total_recipes: usize,
    archives_dir: ?[]const u8,
    apath: [:0]const u8,
    dir: []const u8,
    recipes: []const manifest.Recipe,
    written: ?usize = null,

    fn create(
        io: std.Io,
        key: manifest.Key,
        archive_build: ?[16]u8,
        dir_label: []const u8,
        src_recipes: []const manifest.Recipe,
    ) !*ArchiveWriteJob {
        const root_path = manifest.configuredRoot() orelse return error.NoManifestRoot;
        const job = try std.heap.c_allocator.create(ArchiveWriteJob);
        errdefer std.heap.c_allocator.destroy(job);
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const raw_path = if (archive_build) |ab|
            try manifest.archiveKeyPath(&path_buf, root_path, key.scope, ab)
        else
            try manifest.archivePath(&path_buf, root_path, key);
        const apath = try a.allocSentinel(u8, raw_path.len, 0);
        @memcpy(apath, raw_path);
        const archives_dir: ?[]const u8 = if (archive_build != null)
            try std.fmt.allocPrint(a, "{s}/{s}", .{ root_path, manifest.archives_dir_name })
        else
            null;
        const dir_copy = try a.dupe(u8, dir_label);

        var list: std.ArrayList(manifest.Recipe) = .empty;
        for (src_recipes) |r| {
            if (r.kind != .stock and r.kind != .stock_flags) continue;
            const func = try a.dupe(u8, r.function);
            const rkey = try a.dupe(u8, r.key);
            const rflags = try a.dupe(@import("../metal.zig").Flag, r.flags);
            const rints = try a.dupe(@import("../metal.zig").IntConstant, r.ints);
            try list.append(a, .{
                .kind = r.kind,
                .function = func,
                .key = rkey,
                .flags = rflags,
                .ints = rints,
            });
        }
        job.* = .{
            .arena = arena,
            .io = io,
            .key = key,
            .total_recipes = src_recipes.len,
            .archives_dir = archives_dir,
            .apath = apath,
            .dir = dir_copy,
            .recipes = try list.toOwnedSlice(a),
        };
        return job;
    }

    fn run(job: *ArchiveWriteJob) void {
        if (job.archives_dir) |adir| {
            io_util.makeDirPath(job.io, adir) catch |e| {
                log.warn("[pipelines] binary archive dir {s} not created ({s})\n", .{ adir, @errorName(e) });
                return;
            };
        }
        const t0 = load_clock.now();
        if (cache.writeArchive(job.io, job.recipes, job.apath)) |n| {
            log.info("[pipelines] binary archive {s} written: {d} pipelines in {d} ms\n", .{ job.dir, n, (load_clock.now() - t0) / std.time.ns_per_ms });
            if (n < job.recipes.len) log.warn("[pipelines] binary archive {s}: {d} pipelines were not added; every load makes them from sushi.metallib and writes the archive again\n", .{ job.dir, job.recipes.len - n });
            job.written = n;
        } else |e| {
            log.warn("[pipelines] binary archive {s} not written ({s}: {s})\n", .{ job.dir, @errorName(e), cache.lastMetalError() });
        }
    }

    fn destroy(job: *ArchiveWriteJob) void {
        job.arena.deinit();
        std.heap.c_allocator.destroy(job);
    }
};

/// Value-owned state machine for Cooler pipeline manifests, plan-envelope context, and late-pipeline rewrites.
/// The process-wide serving path forwards through a single module-level `state` instance; callers and tests may
/// also instantiate isolated `LoadPipelines` values directly without touching global state.
pub const LoadPipelines = struct {
    active: ?ActivePlan = null,
    published: ?PublishedManifest = null,
    settled_scope: ?[16]u8 = null,
    late_written: u64 = 0,
    next_seq: u64 = 1,
    archive_thread: ?std.Thread = null,
    archive_job: ?*ArchiveWriteJob = null,

    /// Joins any in-flight background `archive.bin` writer thread and frees its owned snapshot.
    pub fn joinArchiveWrite(self: *LoadPipelines) void {
        if (self.archive_thread) |t| {
            t.join();
            self.archive_thread = null;
        }
        if (self.archive_job) |job| {
            if (job.written != null) {
                if (self.published) |*l| if (std.meta.eql(l.key, job.key)) {
                    l.archive_loaded = true;
                    l.archive_recipes = job.total_recipes;
                };
            }
            job.destroy();
            self.archive_job = null;
        }
    }

    /// Looks up this key's manifest bound to `self`. A problem with the directory or file is a case, never an error.
    pub fn begin(self: *LoadPipelines, a: std.mem.Allocator, io: std.Io, root: ?std.Io.Dir, why_no_root: []const u8, key: manifest.Key, key_ms: u64) Plan {
        var plan: Plan = .{
            .a = a,
            .io = io,
            .root = root,
            .key = key,
            .key_ms = key_ms,
            .found = .none,
            .case = .off,
            .why = why_no_root,
            .threads = threadCount(),
            .owner = self,
            .begin_len = registry.recipes().len,
        };
        const dir = root orelse return plan;
        plan.found = manifest.lookup(a, io, dir, key) catch |e| {
            plan.why = @errorName(e);
            plan.found = .none;
            return plan;
        };
        switch (plan.found) {
            .none => plan.case = .none,
            .unreadable => |u| {
                plan.case = .unreadable;
                plan.why = u.reason;
            },
            .same => plan.case = .same,
            .other => plan.case = .other_build,
        }
        return plan;
    }

    /// The plan of a load whose scope is `scope` (an arch's `coolerPipelineScope`), or none with the reason.
    pub fn beginScope(self: *LoadPipelines, a: std.mem.Allocator, io: std.Io, scope: anyerror![16]u8) Plan {
        return self.beginScopeForArch(a, io, null, scope);
    }

    /// Same as `beginScope`, scoping the build digest to `arch_name` so edits to other arches do not invalidate it.
    pub fn beginScopeForArch(self: *LoadPipelines, a: std.mem.Allocator, io: std.Io, arch_name: ?[]const u8, scope: anyerror![16]u8) Plan {
        const none: manifest.Key = .{ .scope = @splat('0'), .build = @splat('0') };
        const t0 = load_clock.now();
        const s = scope catch |e| return self.begin(a, io, null, @errorName(e), none, 0);
        const build = buildKeyForArch(io, arch_name) catch |e| return self.begin(a, io, null, @errorName(e), none, 0);
        const arch_build = archiveBuildKey(io) catch null;
        const key_ms = (load_clock.now() - t0) / std.time.ns_per_ms;
        var reason: []const u8 = "";
        const root = openRoot(io, &reason);
        var plan = self.begin(a, io, root, reason, .{ .scope = s, .build = build }, key_ms);
        plan.from_path = root != null;
        plan.owns_root = root != null and shared().root_hook == null;
        plan.archive_build = arch_build;
        return plan;
    }

    /// The plan of a load of `config` whose arch names its scope (`coolerPipelineScope`); null for an arch without one.
    pub fn beginFor(self: *LoadPipelines, a: std.mem.Allocator, io: std.Io, config: *const @import("../model.zig").ModelConfig) ?Plan {
        const tag = @import("config.zig").tagOf(config) orelse return null;
        const vt = @import("vtable.zig").get(tag);
        if (vt.billing.cooler_pipeline_scope) |f| {
            var p = self.beginScopeForArch(a, io, vt.name, f(config));
            if (vt.host_sized_plan) {
                if (engine_digest_abi.planForArch(vt.name)) |digest| p.plan_engine = digest;
            }
            return p;
        }
        return null;
    }

    /// Waits for `p`'s async workers (starting them if needed), installs preloaded pipelines, settles markers,
    /// clears any prior load's `published` manifest handle (since `pipeline_registry` and `settled_scope` now
    /// belong to this load), and marks `p` active in flight until `store()` commits a completed warm.
    pub fn await(self: *LoadPipelines, p: *Plan) bool {
        self.joinArchiveWrite();
        p.owner = self;
        if (!p.async_started) p.startAsync();
        // A later warm adds to a manifest only where a complete one stands: once this load settles `pipeline_registry`
        // and `settled_scope`, any prior model's `published` handle must not receive this load's recipes or markers.
        self.published = null;
        self.active = null;
        p.active_seq = 0;
        // Every way out settles the markers: this manifest's if it is trusted, and none of an earlier load's.
        var trusted = false;
        var previous: ?manifest.Key = null;
        const recipes: []const manifest.Recipe = switch (p.found) {
            .same, .other => |l| l.recipes,
            else => &.{},
        };
        if (p.case == .same) {
            const pre_await = registry.recipes();
            if (p.begin_len < pre_await.len) {
                for (pre_await[p.begin_len..]) |r| {
                    if (r.kind == .marker) continue;
                    var in_file = false;
                    for (recipes) |f| if (f.eql(r)) {
                        in_file = true;
                        break;
                    };
                    if (!in_file) {
                        p.manifest_dirty = true;
                        break;
                    }
                }
            }
        }
        defer {
            registry.settleMarkers(trusted);
            p.settled_gen = registry.generationCount();
            if (trusted) {
                for (registry.recipes()) |r| if (r.kind == .marker) {
                    var in_file = false;
                    for (recipes) |f| if (f.eql(r)) {
                        in_file = true;
                        break;
                    };
                    if (!in_file) {
                        p.manifest_dirty = true;
                        break;
                    }
                };
            } else if (p.case == .same and recipes.len == 0 and registry.recipes().len > 0) {
                p.manifest_dirty = true;
            }
            const seq = self.next_seq;
            self.next_seq +%= 1;
            if (self.next_seq == 0) self.next_seq = 1;
            p.active_seq = seq;
            self.active = .{
                .seq = seq,
                .io = p.io,
                .root = p.root,
                .from_path = p.from_path,
                .key = p.key,
                .trusted_warm = trusted and p.root != null,
                .plan_identity = p.plan_identity,
                .previous = previous,
                .missing_manifest = p.case == .none or p.case == .other_build,
                .settled_gen = p.settled_gen,
                .in_flight = true,
                .dirty = false,
            };
        }
        self.settled_scope = if (p.root != null) p.key.scope else null;
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        if (p.async_job) |job| {
            p.async_job = null;
            const archive_used = p.async_archive != null;
            defer if (p.async_archive) |a| {
                a.release();
                p.async_archive = null;
            };
            const report = cache.finish(job);
            // What the archive holds is what it served, never the manifest's count: a manifest a request wrote again
            // (`requestEnded`) names a recipe the archive was not written with, and `store` writes the archive whole.
            if (report.archive_missed > 0) p.archive_loaded = false;
            const wall = load_clock.now() - p.async_t0;
            p.made_ns = wall;
            p.made_count = report.made;
            const wall_ms = wall / std.time.ns_per_ms;
            if (report.failed > 0) {
                log.warn("[pipelines] manifest {s}: {d} of {d} recipes did not make ({s}); not trusted, the warm forwards run and rebuild it\n", .{ dir, report.failed, recipes.len, report.firstError() });
                p.archive_loaded = false;
                p.case = .unreadable;
                return false;
            }
            trusted = p.case == .same;
            // lookup checked the embedded directory name against the same-scope directory.
            if (p.case == .other_build and p.plan_identity != null) {
                previous = .{ .scope = p.key.scope, .build = p.found.other.key[17..][0..16].* };
            }
            var missed_buf: [64]u8 = undefined;
            const from: []const u8 = if (!archive_used) "" else if (report.archive_missed == 0) " (binary archive)" else std.fmt.bufPrint(&missed_buf, " (binary archive, {d} not in it)", .{report.archive_missed}) catch " (binary archive)";
            if (p.case == .same) {
                // Every recipe of the file made, so every one is a pipeline of this process: a manifest rewritten
                // after a late warm keeps the ones this load never launched.
                for (recipes) |r| registry.record(r);
                log.info("[pipelines] made {d} pipelines from the manifest {s}{s} on {d} threads in {d} ms; an arch may skip its warm forwards (key {d} ms)\n", .{ report.made, dir, from, p.threads, wall_ms, p.key_ms });
                return true;
            }
            log.info("[pipelines] manifest of another build, made {d}{s} on {d} threads in {d} ms; the warm forwards run and the manifest {s} is rewritten (key {d} ms)\n", .{ report.made, from, p.threads, wall_ms, dir, p.key_ms });
            return false;
        }
        if (recipes.len > 0) return false;
        switch (p.case) {
            .none => log.info("[pipelines] no manifest; the warm forwards run and write {s} (key {d} ms)\n", .{ dir, p.key_ms }),
            .unreadable => log.warn("[pipelines] manifest unreadable ({s}); the warm forwards run and rebuild it (key {d} ms)\n", .{ p.why, p.key_ms }),
            else => log.info("[pipelines] manifest off ({s}); the warm forwards run\n", .{p.why}),
        }
        return false;
    }

    /// Makes the pipelines of the manifest found, on worker threads. True when it made every pipeline of this build's
    /// manifest: an arch may then skip the warm forwards it runs only to make them.
    pub fn settle(self: *LoadPipelines, p: *Plan) bool {
        p.startAsync();
        return self.await(p);
    }

    /// After a complete warm: writes the manifest and binary archive at most once when changed (including any
    /// deferred mid-load `rewriteLate()` dirtiness), publishes `self.published`, clears the in-flight flag, and
    /// prunes older builds of this scope. A failure is a warning, not a failed load.
    pub fn store(self: *LoadPipelines, p: *Plan) void {
        self.storeImpl(p, false);
    }

    /// Same as `store`, but offloads `MTLBinaryArchive` serialization onto a background thread managed by `self`
    /// so post-load readiness (`/health 200`) never blocks on Metal archive compilation/disk I/O.
    pub fn storeAsync(self: *LoadPipelines, p: *Plan) void {
        self.storeImpl(p, true);
    }

    fn storeImpl(self: *LoadPipelines, p: *Plan, async_archive: bool) void {
        self.joinArchiveWrite();
        p.owner = self;
        defer {
            if (self.active) |*act| if (p.active_seq != 0 and act.seq == p.active_seq) {
                act.in_flight = false;
                act.dirty = false;
            };
        }
        if (self.active) |*act| if (p.active_seq != 0 and act.seq == p.active_seq) {
            if (act.dirty) p.manifest_dirty = true;
        };
        const root = p.root orelse {
            self.published = null;
            return;
        };
        const total = registry.recipes().len;
        const manifest_needed = p.case != .same or registry.generationCount() != p.settled_gen or p.manifest_dirty;
        const archive_needed = p.from_path and (!p.archive_loaded or total > p.archive_recipes);
        // A manifest found whole and left as it was still has the older builds of its scope removed.
        if (!manifest_needed and !archive_needed) {
            self.remember(p);
            return pruneOlder(p, root);
        }
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        if (manifest_needed) {
            if (!write(p.a, p.io, root, p.key)) {
                if (self.published) |*l| if (std.meta.eql(l.key, p.key)) {
                    l.written_gen = null;
                };
                return;
            }
            p.manifest_dirty = false;
            p.settled_gen = registry.generationCount();
            log.info("[pipelines] manifest {s} written: {d} recipes\n", .{ dir, total });
        }
        self.remember(p);
        pruneOlder(p, root);
        if (archive_needed) {
            if (async_archive) {
                if (ArchiveWriteJob.create(p.io, p.key, p.archive_build, dir, registry.recipes())) |job| {
                    if (std.Thread.spawn(.{ .stack_size = 512 * 1024 }, ArchiveWriteJob.run, .{job})) |th| {
                        self.archive_job = job;
                        self.archive_thread = th;
                        return;
                    } else |e| {
                        log.warn("[pipelines] background archive writer spawn failed ({s}); writing synchronously\n", .{@errorName(e)});
                        job.destroy();
                    }
                } else |_| {}
            }
            if (writeArchiveForKey(p.io, p.key, p.archive_build, dir)) |n| {
                p.archive_loaded = true;
                p.archive_recipes = total;
                if (self.published) |*l| {
                    l.archive_loaded = true;
                    l.archive_recipes = total;
                }
                _ = n;
            }
        }
    }

    fn remember(self: *LoadPipelines, p: *const Plan) void {
        self.published = if (p.root) |root| .{
            .a = p.a,
            .io = p.io,
            .root = root,
            .from_path = p.from_path,
            .key = p.key,
            .archive_build = p.archive_build,
            .written_gen = registry.generationCount(),
            .archive_loaded = p.archive_loaded,
            .archive_recipes = p.archive_recipes,
        } else null;
    }

    /// True while a settled `Plan` is still in flight between `await()` and `store()`/`deinit()`.
    pub fn isLoadInFlight(self: *const LoadPipelines) bool {
        return if (self.active) |act| act.in_flight else false;
    }

    /// Active manifest key of the load in progress (between `Plan.await()` and `Plan.deinit()`), or null when no load
    /// manifest is active. Never falls back to a previously loaded model's `published` manifest.
    pub fn activeManifestKey(self: *const LoadPipelines) ?manifest.Key {
        const act = self.active orelse return null;
        if (act.root == null) return null;
        return act.key;
    }

    /// True when a warm load may read a verified cached plan envelope (trusted `.same` manifest hit, `SUSHI_VERIFY_PLAN`
    /// not set, and outside `build_options.test_seams` unless explicitly opted in).
    pub fn planEnvelopeReadAllowed(self: *const LoadPipelines) bool {
        if (comptime build_options.test_seams) if (!planEnvelopeForTestPtr().*) return false;
        if (verifyPlanEnabled()) return false;
        const act = self.active orelse return false;
        return act.root != null and act.trusted_warm;
    }

    fn planEnvelopeWriteAllowed(self: *const LoadPipelines) bool {
        if (comptime build_options.test_seams) if (!planEnvelopeForTestPtr().*) return false;
        const act = self.active orelse return false;
        return act.root != null;
    }

    /// Loads and verifies a cached static-bill plan envelope for `(arch, envelope_key)` beside the active manifest.
    /// Returns null on cold loads, `SUSHI_VERIFY_PLAN=1`, default test builds, missing files, or any corruption/mismatch.
    pub fn loadPlanEnvelope(self: *const LoadPipelines, a: std.mem.Allocator, arch: []const u8, envelope_key: [32]u8) ?manifest.LoadedPlanEnvelope {
        if (!self.planEnvelopeReadAllowed()) return null;
        return self.readEnvelope(a, arch, envelope_key, self.active.?.key);
    }

    fn readEnvelope(self: *const LoadPipelines, a: std.mem.Allocator, arch: []const u8, envelope_key: [32]u8, directory: manifest.Key) ?manifest.LoadedPlanEnvelope {
        const act = self.active orelse return null;
        const active_root = act.root orelse return null;
        const opened: ?OpenedRoot = if (act.from_path) reopenRoot(act.io) else .{ .dir = active_root, .owned = false };
        const root = opened orelse return null;
        defer if (root.owned) root.dir.close(act.io);
        return manifest.readPlanEnvelope(a, act.io, root.dir, directory, arch, envelope_key) catch null;
    }

    /// Atomically writes `env` beside the active manifest. Failures are warnings, never fatal load errors.
    pub fn savePlanEnvelope(self: *const LoadPipelines, a: std.mem.Allocator, env: manifest.PlanEnvelope) void {
        if (!self.planEnvelopeWriteAllowed()) return;
        const act = self.active orelse return;
        const active_root = act.root orelse return;
        const opened: ?OpenedRoot = if (act.from_path) reopenRoot(act.io) else .{ .dir = active_root, .owned = false };
        const root = opened orelse return;
        defer if (root.owned) root.dir.close(act.io);
        manifest.writePlanEnvelope(a, act.io, root.dir, act.key, env) catch |e| {
            log.warn("[plan] cached envelope for {s} not written: {s}\n", .{ env.arch, @errorName(e) });
        };
    }

    pub fn settledScope(self: *const LoadPipelines) ?[16]u8 {
        return self.settled_scope;
    }

    /// The key the load's manifest is written under, once it holds a complete warm.
    pub fn writtenKey(self: *const LoadPipelines) ?manifest.Key {
        return if (self.published) |l| l.key else null;
    }

    /// The model whose manifest this is unloaded: no manifest is rewritten until a load settles the next, and a marker
    /// recorded meanwhile (a vision tower's) is that load's.
    pub fn modelUnloaded(self: *LoadPipelines) void {
        self.joinArchiveWrite();
        self.published = null;
        self.settled_scope = null;
        self.active = null;
        registry.manifestClosed();
    }

    /// A test's directory is gone with the test: nothing is rewritten after it.
    pub fn forget(self: *LoadPipelines) void {
        self.joinArchiveWrite();
        self.published = null;
        self.active = null;
    }

    /// Pipelines made after a load's manifest was published (`requestEnded` or a lazy post-load vision warm):
    /// rewrites the published manifest. While a `Plan` is still in flight (`isLoadInFlight()`), marks the active
    /// plan dirty only if `registry.generation` changed since `await()` and defers disk I/O to `store()` so
    /// `manifest.bin` + `archive.bin` are written at most once per load (and skipped on unchanged warm loads).
    pub fn rewriteLate(self: *LoadPipelines) void {
        if (self.active) |*act| if (act.in_flight) {
            if (registry.generationCount() != act.settled_gen) act.dirty = true;
            return;
        };
        self.rewriteLateImpl(false);
    }

    /// Called at the end of `warmLoadWith` when no `Plan` was supplied: skips disk I/O when nothing changed and
    /// `archive.bin` already covers every recipe; otherwise writes the complete manifest and binary archive once.
    pub fn finalizeLate(self: *LoadPipelines) void {
        if (self.isLoadInFlight()) return;
        self.rewriteLateImpl(true);
    }

    fn rewriteLateImpl(self: *LoadPipelines, with_archive: bool) void {
        if (with_archive) self.joinArchiveWrite();
        const l = &(self.published orelse return);
        const total = registry.recipes().len;
        const archive_needed = with_archive and l.from_path and (!l.archive_loaded or total > l.archive_recipes);
        const manifest_needed = l.written_gen == null or registry.generationCount() != l.written_gen.?;
        if (with_archive and !manifest_needed and !archive_needed) return;
        const opened: ?OpenedRoot = if (l.from_path) reopenRoot(l.io) else .{ .dir = l.root, .owned = false };
        const root = opened orelse {
            log.warn("[pipelines] manifest not written: the manifest root did not open\n", .{});
            return;
        };
        defer if (root.owned) root.dir.close(l.io);
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = l.key.dirName(&dir_buf);
        if (!with_archive or manifest_needed) {
            if (!write(l.a, l.io, root.dir, l.key)) return;
            l.written_gen = registry.generationCount();
            log.info("[pipelines] manifest {s} written again with a later warm: {d} recipes\n", .{ dir, total });
        }
        if (archive_needed) {
            if (writeArchiveForKey(l.io, l.key, l.archive_build, dir) != null) {
                l.archive_loaded = true;
                l.archive_recipes = total;
            }
        }
    }

    /// A request ended: the manifest takes what it compiled late.
    pub fn requestEnded(self: *LoadPipelines) void {
        const late = mlx.engine.latePipelines();
        if (late == self.late_written) return;
        self.late_written = late;
        self.rewriteLate();
    }
};

fn pruneOlder(p: *const Plan, root: std.Io.Dir) void {
    var removed: std.ArrayList([manifest.Key.dir_len]u8) = .empty;
    defer removed.deinit(p.a);
    manifest.prune(p.a, p.io, root, p.key, &removed) catch |e| log.warn("[pipelines] older manifests not removed: {s}\n", .{@errorName(e)});
    for (removed.items) |name| log.info("[pipelines] removed the manifest {s} of an older build\n", .{name});
}

fn writeArchiveForKey(io: std.Io, key: manifest.Key, archive_build: ?[16]u8, dir: []const u8) ?usize {
    const root_path = manifest.configuredRoot() orelse return null;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const apath = if (archive_build) |ab| blk: {
        var dir_path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const adir = std.fmt.bufPrint(&dir_path_buf, "{s}/{s}", .{ root_path, manifest.archives_dir_name }) catch return null;
        io_util.makeDirPath(io, adir) catch |e| {
            log.warn("[pipelines] binary archive dir {s} not created ({s})\n", .{ adir, @errorName(e) });
            return null;
        };
        break :blk manifest.archiveKeyPath(&path_buf, root_path, key.scope, ab) catch return null;
    } else (manifest.archivePath(&path_buf, root_path, key) catch return null);
    const t0 = load_clock.now();
    if (cache.writeArchive(io, registry.recipes(), apath)) |n| {
        log.info("[pipelines] binary archive {s} written: {d} pipelines in {d} ms\n", .{ dir, n, (load_clock.now() - t0) / std.time.ns_per_ms });
        var want: usize = 0;
        for (registry.recipes()) |r| want += @intFromBool(r.kind == .stock or r.kind == .stock_flags);
        if (n < want) log.warn("[pipelines] binary archive {s}: {d} pipelines were not added; every load makes them from sushi.metallib and writes the archive again\n", .{ dir, want - n });
        return n;
    } else |e| {
        log.warn("[pipelines] binary archive {s} not written ({s}: {s})\n", .{ dir, @errorName(e), cache.lastMetalError() });
        return null;
    }
}

pub fn joinArchiveWrite() void {
    shared().state.joinArchiveWrite();
}

const OpenedRoot = struct { dir: std.Io.Dir, owned: bool };

fn reopenRoot(io: std.Io) ?OpenedRoot {
    var reason: []const u8 = "";
    const dir = openRoot(io, &reason) orelse return null;
    return .{ .dir = dir, .owned = shared().root_hook == null };
}

const test_seam_cells = @import("../test_seam_cells.zig");

/// TEST-ONLY: in `build_options.test_seams` builds, cached plan envelopes stay disabled by default so dry-probe and
/// fault-injection tests never silently skip probes. Tests exercising envelope caching opt in explicitly.
pub inline fn planEnvelopeForTestPtr() *bool {
    return &test_seam_cells.state().cooler_plan_envelope;
}

/// TEST-ONLY: forces the `SUSHI_VERIFY_PLAN=1` bypass guard on in unit tests without mutating process env.
pub inline fn verifyPlanForTestPtr() *bool {
    return &test_seam_cells.state().cooler_verify_plan;
}

/// True when `SUSHI_VERIFY_PLAN=1` is set (forces full dry probes, never reading cached envelopes).
pub fn verifyPlanEnabled() bool {
    if (comptime build_options.test_seams) if (verifyPlanForTestPtr().*) return true;
    return io_util.diagEnvOn("SUSHI_VERIFY_PLAN");
}

pub fn isLoadInFlight() bool {
    return shared().state.isLoadInFlight();
}

/// Active manifest key of the load in progress (between `Plan.await()` and `Plan.deinit()`), or null when no load
/// manifest is active. Never falls back to a previously loaded model's `published` manifest.
pub fn activeManifestKey() ?manifest.Key {
    return shared().state.activeManifestKey();
}

pub fn hostPlanKey() ?manifest.Key {
    const act = shared().state.active orelse return null;
    if (act.root == null) return null;
    return act.plan_identity;
}

/// Prior-build reads never grant pipeline trust. The caller saves the hit forward before pruning.
pub fn loadHostPlan(a: std.mem.Allocator, arch: []const u8, key: ?[32]u8) ?manifest.LoadedPlanEnvelope {
    const ek = key orelse return null;
    const st = &shared().state;
    const act = st.active orelse return null;
    if (!act.missing_manifest) return loadPlanEnvelope(a, arch, ek);
    if (act.plan_identity == null) return null;
    if (verifyPlanEnabled() or ((comptime build_options.test_seams) and !planEnvelopeForTestPtr().*)) return null;
    // planBuild atomically publishes the envelope before warm forwards publish the
    // manifest. A retry can recover it by full host digest without trusting any PSOs.
    if (st.readEnvelope(a, arch, ek, act.key)) |hit| return hit;
    return st.readEnvelope(a, arch, ek, act.previous orelse return null);
}

/// True when a warm load may read a verified cached plan envelope (trusted `.same` manifest hit, `SUSHI_VERIFY_PLAN`
/// not set, and outside `build_options.test_seams` unless explicitly opted in).
pub fn planEnvelopeReadAllowed() bool {
    return shared().state.planEnvelopeReadAllowed();
}

/// Loads and verifies a cached static-bill plan envelope for `(arch, envelope_key)` beside the active manifest.
/// Returns null on cold loads, `SUSHI_VERIFY_PLAN=1`, default test builds, missing files, or any corruption/mismatch.
pub fn loadPlanEnvelope(a: std.mem.Allocator, arch: []const u8, envelope_key: [32]u8) ?manifest.LoadedPlanEnvelope {
    return shared().state.loadPlanEnvelope(a, arch, envelope_key);
}

/// Convenience wrapper around `loadPlanEnvelope` for optional envelope keys derived from `activeManifestKey()`.
pub fn loadCachedPlanEnvelope(a: std.mem.Allocator, arch: []const u8, env_key: ?[32]u8) ?manifest.LoadedPlanEnvelope {
    const ek = env_key orelse return null;
    return shared().state.loadPlanEnvelope(a, arch, ek);
}

/// Atomically writes `env` beside the active manifest. Failures are warnings, never fatal load errors.
pub fn savePlanEnvelope(a: std.mem.Allocator, env: manifest.PlanEnvelope) void {
    shared().state.savePlanEnvelope(a, env);
}

const WideCache = @import("../tensor/plan/probe_driver.zig").WideCache;

/// Collects a `wide_cache` map (`usize -> plan_region.Need`) into a deterministically sorted slice for serialization.
pub fn collectWideEntries(a: std.mem.Allocator, map: *const WideCache) ![]manifest.WideEntry {
    var list: std.ArrayList(manifest.WideEntry) = .empty;
    errdefer list.deinit(a);
    var it = map.iterator();
    while (it.next()) |e| {
        if (list.items.len >= manifest.max_envelope_wide_entries) break;
        try list.append(a, .{
            .rows = e.key_ptr.*,
            .need = .{ .scratch = e.value_ptr.scratch, .host = e.value_ptr.host },
        });
    }
    std.mem.sortUnstable(manifest.WideEntry, list.items, {}, struct {
        fn less(_: void, x: manifest.WideEntry, y: manifest.WideEntry) bool {
            return x.rows < y.rows;
        }
    }.less);
    return list.toOwnedSlice(a);
}

/// Populates a `wide_cache` map (`usize -> plan_region.Need`) from decoded envelope entries.
pub fn restoreWideEntries(a: std.mem.Allocator, map: *WideCache, entries: []const manifest.WideEntry) !void {
    for (entries) |w| {
        const rows = std.math.cast(usize, w.rows) orelse continue;
        try map.put(a, rows, .{ .scratch = w.need.scratch, .host = w.need.host });
    }
}

/// Encodes an optional STQ `Decode` descriptor into a stable `u32` for plan-envelope digest keys.
pub fn stqDecodeCode(dec: ?@import("sushi_trellis").format.Decode) u32 {
    const v = dec orelse return 0;
    const cb: u32 = @backingInt(v.codebook);
    const win: u32 = @backingInt(v.window);
    const tbl: u32 = if (v.table) |t| @as(u32, t) + 1 else 0;
    return 1 | (cb << 1) | (win << 9) | (tbl << 17);
}

/// Starts a plan-envelope digest with the common `(arch, version, manifest scope/build, reach, joined)` prefix.
pub fn beginEnvelopeDigest(
    arch: []const u8,
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    joined_max: usize,
) manifest.Digest {
    var d: manifest.Digest = .{};
    d.add("plan envelope arch", arch);
    d.addInt("plan envelope version", manifest.envelope_version);
    d.add("manifest scope", &manifest_key.scope);
    d.add("manifest build", &manifest_key.build);
    d.addInt("reach", reach);
    d.addInt("joined", if (joined > 1) @min(joined, joined_max) else 0);
    return d;
}

/// Comptime-exhaustive deterministic struct hasher for static-bill plan-envelope digests.
/// Re-exported from `tensor/plan/envelope_hash.zig` so all Cooler plan modules share one facade.
pub const hashStruct = @import("../tensor/plan/envelope_hash.zig").hashStruct;

/// Shared expert-streaming fields hashed into every Cooler architecture's plan-envelope key.
/// Embedded directly in each arch's `EnvelopeKeyInput` and populated via
/// `EnvelopeStreaming.fromEngine(streamed, engine)` so no arch can omit
/// `pick_tolerance_on`, `cache_bias_mode`, `borrow_from`, `resident_layer_hash`, or slot geometry.
pub const EnvelopeStreaming = struct {
    pub const bias_mode_off: u8 = 0;
    pub const bias_mode_unified_norm_v1: u8 = 1;

    streamed: bool = false,
    resident: bool = true,
    slots_per_layer: u16 = 0,
    drop_n: u16 = 0,
    /// `0 = off` (exact lossless), `1 = unified_norm_v1` (any active preset/raw/auto/env-profile).
    cache_bias_mode: u8 = bias_mode_off,
    pick_tolerance_on: bool = false,
    borrow_from: usize = std.math.maxInt(usize),
    /// Non-zero FNV-1a digest of active layer indices pinned via per-layer resident bypass on a streamed engine
    /// (`!plan.resident and layerResident(li)`). Always 0 on full-resident or all-streamed loads so their keys stay unchanged.
    resident_layer_hash: u64 = 0,

    /// True when `engine` applies expert cache bias via either `cache_bias > 0` or a locked `SUSHI_BIAS_PROFILE`
    /// (`isEnvLocked()` with a positive per-layer delta).
    pub fn engineBiasActive(engine: ?*const @import("../expert_stream_types.zig").Engine) bool {
        const e = engine orelse return false;
        if (e.cache_bias > 0 or e.bias_ctrl.target_delta > 0) return true;
        if (e.bias_ctrl.isEnvLocked()) {
            if (e.cache_bias_per_layer) |pl| {
                for (pl) |v| if (v > 0) return true;
            }
            if (e.bias_ctrl.per_layer) |pl| {
                for (pl) |v| if (v > 0) return true;
            }
            for (0..e.layers.len) |li| {
                if (e.layerDelta(li) > 0) return true;
            }
        }
        return false;
    }

    pub fn fromEngine(streamed: bool, engine: ?*const @import("../expert_stream_types.zig").Engine) EnvelopeStreaming {
        var res_hash: u64 = 0;
        if (engine) |e| if (!e.plan.resident) {
            var h: u64 = 0xcbf29ce484222325;
            var any = false;
            for (0..e.layers.len) |li| {
                if (e.layerResident(@intCast(li))) {
                    any = true;
                    h ^= @as(u64, li) + 1;
                    h *%= 0x100000001b3;
                }
            }
            if (any) res_hash = if (h == 0) 1 else h;
        };
        return .{
            .streamed = streamed,
            .resident = if (engine) |e| e.plan.resident else true,
            .slots_per_layer = if (engine) |e| e.plan.slots_per_layer else 0,
            .drop_n = if (engine) |e| e.geometry.drop_n else 0,
            .cache_bias_mode = if (engineBiasActive(engine)) bias_mode_unified_norm_v1 else bias_mode_off,
            .pick_tolerance_on = @import("../expert_plan_types.zig").shared().pick_tolerance > 0,
            .borrow_from = if (engine) |e| e.borrow_from else std.math.maxInt(usize),
            .resident_layer_hash = res_hash,
        };
    }
};

/// SSD KV-offload state hashed into every Cooler architecture's plan-envelope key (beside `EnvelopeStreaming`): offload
/// changes the tap/indirection kernels an arch plans, so a `.plan.bin` or `MTLBinaryArchive` made with offload off must
/// never be restored under offload on (or under a different page size, policy or slab pool). Value-typed and
/// zero-default (`enabled = false` hashes identically for every load that never offloads); an arch embeds it in its
/// `EnvelopeKeyInput` as `kv_offload: cooler_pipelines.EnvelopeKvOffload = .{}`.
pub const EnvelopeKvOffload = struct {
    enabled: bool = false,
    /// Bytes per KV page (`kv_offload.PageGeometry.page_bytes`); 0 when off.
    page_bytes: u32 = 0,
    /// `@intFromEnum(kv_offload.Policy)`; 0 when off.
    policy: u8 = 0,
    /// Slabs in the pool the plan's indirection tables are sized for; 0 when off.
    slab_count: u32 = 0,

    /// The off value, spelled out so call sites read as intent.
    pub const off: EnvelopeKvOffload = .{};

    pub fn on(page_bytes: u32, policy: u8, slab_count: u32) EnvelopeKvOffload {
        return .{ .enabled = true, .page_bytes = page_bytes, .policy = policy, .slab_count = slab_count };
    }
};

/// Logs the standard cached plan-envelope restoration summary.
pub fn logEnvelopeRestored(
    log_tag: []const u8,
    narrow: @import("../tensor/plan/plan_region.zig").Need,
    alignment: u64,
    wide_len: usize,
    t0: u64,
    suffix: []const u8,
) void {
    const narrow_layout = @import("../tensor/plan/plan_region.zig").withNarrowHeadroom(narrow, alignment);
    const ms = (load_clock.now() - t0) / std.time.ns_per_ms;
    log.info("{s} loaded cached envelope ({d} KB scratch, {d} KB host ring, {d} wide widths) in {d} ms{s}\n", .{
        log_tag,
        narrow_layout.scratch >> 10,
        narrow_layout.host >> 10,
        wide_len,
        ms,
        suffix,
    });
}

/// Persists a load's narrow, encode, and `wide_cache` envelopes (plus optional arch-specific `extra` payload)
/// beside the active manifest, clearing `dirty.*` once written.
pub fn saveCachedEnvelope(
    a: std.mem.Allocator,
    arch: []const u8,
    envelope_key: ?[32]u8,
    narrow: @import("../tensor/plan/plan_region.zig").Need,
    encode: @import("../tensor/plan/plan_region.zig").Need,
    wide_cache: *const WideCache,
    extra: []const u8,
    dirty: *bool,
) void {
    const key = envelope_key orelse return;
    const wide_entries = collectWideEntries(a, wide_cache) catch return;
    defer a.free(wide_entries);
    savePlanEnvelope(a, .{
        .arch = arch,
        .key = key,
        .narrow = .{ .scratch = narrow.scratch, .host = narrow.host },
        .encode = .{ .scratch = encode.scratch, .host = encode.host },
        .wide = wide_entries,
        .extra = extra,
    });
    dirty.* = false;
}

pub fn settledScope() ?[16]u8 {
    return shared().state.settledScope();
}

/// The key the load's manifest is written under, once it holds a complete warm.
pub fn writtenKey() ?manifest.Key {
    return shared().state.writtenKey();
}

fn write(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, key: manifest.Key) bool {
    if (registry.lostCount() > 0) {
        log.warn("[pipelines] manifest not written: {d} recipes could not be kept\n", .{registry.lostCount()});
        return false;
    }
    manifest.write(a, io, root, key, registry.recipes()) catch |e| {
        log.warn("[pipelines] manifest not written: {s}\n", .{@errorName(e)});
        return false;
    };
    return true;
}

/// The model whose manifest this is unloaded: no manifest is rewritten until a load settles the next, and a marker
/// recorded meanwhile (a vision tower's) is that load's.
pub fn modelUnloaded() void {
    shared().state.modelUnloaded();
}

/// A test's directory is gone with the test: nothing is rewritten after it.
pub fn forget() void {
    shared().state.forget();
}

/// Pipelines made after the load's manifest was settled or written: the manifest of the load's key, written again with
/// them. While a `Plan` is still in flight, marks it dirty and defers disk I/O until `Plan.store()`.
pub fn rewriteLate() void {
    shared().state.rewriteLate();
}

/// Called at the end of `warmLoadWith` when no `Plan` was supplied: skips disk I/O when nothing changed and
/// `archive.bin` already covers every recipe; otherwise writes the complete manifest and binary archive once.
pub fn finalizeLate() void {
    shared().state.finalizeLate();
}

/// Looks up this key's manifest. A problem with the directory or the file is a case, never an error.
pub fn begin(a: std.mem.Allocator, io: std.Io, root: ?std.Io.Dir, why_no_root: []const u8, key: manifest.Key, key_ms: u64) Plan {
    return shared().state.begin(a, io, root, why_no_root, key, key_ms);
}

/// The plan of a load whose scope is `scope` (an arch's `coolerPipelineScope`), or none with the reason.
pub fn beginScope(a: std.mem.Allocator, io: std.Io, scope: anyerror![16]u8) Plan {
    return shared().state.beginScope(a, io, scope);
}

/// The plan of a load of `config` whose arch names its scope (`coolerPipelineScope`); null for an arch without one.
pub fn beginFor(a: std.mem.Allocator, io: std.Io, config: *const @import("../model.zig").ModelConfig) ?Plan {
    return shared().state.beginFor(a, io, config);
}

/// A request ended: the manifest takes what it compiled late.
pub fn requestEnded() void {
    shared().state.requestEnded();
}

test "pipelines: a load that leaves its manifest as it found it still removes the older builds of its scope but the newest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const scope: [16]u8 = @splat('a');
    const mine: manifest.Key = .{ .scope = scope, .build = @splat('3') };
    const older: manifest.Key = .{ .scope = scope, .build = @splat('1') };
    const old: manifest.Key = .{ .scope = scope, .build = @splat('2') };
    for ([_]manifest.Key{ older, old, mine }, 1..) |k, second| {
        try manifest.write(a, io, tmp.dir, k, &.{});
        try manifest.setWrittenForTest(io, tmp.dir, k, @intCast(second * 1000));
    }
    var p = begin(a, io, tmp.dir, "", mine, 0);
    defer p.deinit();
    defer forget();
    try std.testing.expectEqual(Case.same, p.case);
    p.settled_gen = registry.generation;
    p.store();
    var buf: [manifest.Key.dir_len]u8 = undefined;
    try expectError(error.FileNotFound, tmp.dir.access(io, older.dirName(&buf), .{}));
    for ([_]manifest.Key{ old, mine }) |k| try tmp.dir.access(io, k.dirName(&buf), .{});
}

test "pipelines: a recipe a request compiled late and wrote into the manifest is in archive.bin once the next load has made it" {
    const t = std.testing;
    const metal = @import("../metal.zig");
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();
    const scope: [16]u8 = @splat('b');
    const early: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const late: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat16", .key = "rms_loopedfloat16" };

    // A cold load stores its warm's recipe; a request that compiles one late writes it into the manifest.
    registry.resetForTest();
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        registry.record(early);
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
        registry.record(late);
        rewriteLate();
    }

    // The next process's load: the manifest names both, and it leaves an archive that holds both.
    registry.resetForTest();
    for ([_]manifest.Recipe{ early, late }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());
        p.store();
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ab = try archiveBuildKey(t.io);
    const arch = try cache.openArchive(try manifest.archiveKeyPath(&path_buf, manifest.configuredRoot().?, key.scope, ab));
    defer arch.release();
    const dev = try metal.device();
    const lib = try stock.lib(dev);
    for ([_][:0]const u8{ "rms_loopedbfloat16", "rms_loopedfloat16" }) |function| {
        const held = dev.pipelineFromArchive(arch, lib, function, &.{}, &.{}, true) catch |e| {
            std.debug.print("archive.bin does not hold {s}\n", .{function});
            return e;
        };
        held.release();
    }
}

test "pipelines: unchanged warm reload skips manifest rewrite, while new recipes or markers rewrite it" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();

    const scope: [16]u8 = @splat('c');
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const r2: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat16", .key = "rms_loopedfloat16" };
    const sentinel_sec: i96 = 1_000_000;

    // 1. Cold load writes manifest.bin + archive.bin with r1 and marker m1.
    registry.resetForTest();
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        registry.record(r1);
        registry.recordMarker("warm", "m1");
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
    }

    var dir_buf: [manifest.Key.dir_len]u8 = undefined;
    var path_buf: [64]u8 = undefined;
    const rel_manifest = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key.dirName(&dir_buf), manifest.file_name });
    var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{ .iterate = true });
    defer root_dir.close(t.io);

    // 2. Unchanged warm reload: manifest.bin mtime stays at the sentinel (NOT rewritten).
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    const mtime_before = (try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds();
    try t.expectEqual(sentinel_sec, mtime_before);
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());
        p.store();
    }
    try t.expectEqual(sentinel_sec, (try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds());

    // 3. Adding a new recipe during warm DOES rewrite manifest.bin.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        registry.record(r2);
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_r2 = false;
        for (found.same.recipes) |r| if (r.eql(r2)) {
            has_r2 = true;
        };
        try t.expect(has_r2);
    }

    // 4. Adding a new warm marker after settle DOES rewrite manifest.bin.
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2 }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        registry.recordMarker("warm", "m2");
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);

    // 5. Adding an early marker BEFORE settle (unseen on disk) DOES rewrite manifest.bin.
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2 }) |r| stock.forget(r.key);
    registry.recordMarker("vision tower", "early-m3");
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_m3 = false;
        for (found.same.recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, "early-m3")) {
            has_m3 = true;
        };
        try t.expect(has_m3);
    }

    // 6. A non-marker recipe recorded between `beginScope` and `await` (unseen on disk) DOES rewrite manifest.bin.
    const r3: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat32", .key = "rms_loopedfloat32" };
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2, r3 }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        p.startAsync();
        registry.record(r3);
        try t.expect(p.await());
        try t.expect(p.manifest_dirty);
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_r3 = false;
        for (found.same.recipes) |r| if (r.eql(r3)) {
            has_r3 = true;
        };
        try t.expect(has_r3);
    }
}

test "pipelines: failed store write does not publish writtenKey, and empty same manifest with early marker marks dirty" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    defer registry.resetForTest();
    const key: manifest.Key = .{ .scope = @splat('e'), .build = @splat('1') };

    // 1. Cold load whose `write` fails (`registry.lost > 0`) must NOT remember `last` / publish `writtenKey()`.
    registry.resetForTest();
    registry.setLostForTest(1);
    {
        var p = begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expect(!p.settle());
        p.store();
        try t.expect(writtenKey() == null);
    }
    var missing = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
    defer missing.deinit();
    try t.expect(missing == .none);

    // 2. Empty `.same` manifest on disk: an early marker recorded before `await` marks `manifest_dirty` and writes.
    registry.resetForTest();
    try manifest.write(t.allocator, t.io, tmp.dir, key, &.{});
    registry.recordMarker("vision tower", "early-empty");
    {
        var p = begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(!p.settle());
        try t.expect(p.manifest_dirty);
        p.store();
    }
    var written = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
    defer written.deinit();
    try t.expect(written == .same);
    var has_early = false;
    for (written.same.recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, "early-empty")) {
        has_early = true;
    };
    try t.expect(has_early);
}

test "pipelines: plan survives interrupted warm with no matching manifest" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const current: manifest.Key = .{ .scope = @splat('a'), .build = @splat('b') };
    const prior: manifest.Key = .{ .scope = current.scope, .build = @splat('c') };
    const digest: [32]u8 = @splat(1);
    try manifest.writePlanEnvelope(t.allocator, t.io, tmp.dir, current, .{
        .arch = "test_arch",
        .key = digest,
        .narrow = .{ .scratch = 8192, .host = 1024 },
        .encode = .{ .scratch = 0, .host = 0 },
    });
    const saved = shared().state.active;
    defer shared().state.active = saved;
    shared().state.active = .{
        .seq = 1,
        .io = t.io,
        .root = tmp.dir,
        .from_path = false,
        .key = current,
        .trusted_warm = false,
        .plan_identity = current,
        .missing_manifest = true,
    };
    planEnvelopeForTestPtr().* = true;
    defer planEnvelopeForTestPtr().* = false;
    try t.expect(loadHostPlan(t.allocator, "test_arch", @as([32]u8, @splat(2))) == null);
    try t.expect(loadHostPlan(t.allocator, "wrong_arch", digest) == null);
    verifyPlanForTestPtr().* = true;
    defer verifyPlanForTestPtr().* = false;
    try t.expect(loadHostPlan(t.allocator, "test_arch", digest) == null);
    verifyPlanForTestPtr().* = false;
    var hit = loadHostPlan(t.allocator, "test_arch", digest) orelse return error.ExpectedEnvelopeHit;
    defer hit.deinit(t.allocator);
    try t.expectEqual(8192, hit.narrow.scratch);
    try t.expect(!planEnvelopeReadAllowed());
    shared().state.active.?.previous = prior;
    var retry = loadHostPlan(t.allocator, "test_arch", digest) orelse return error.ExpectedEnvelopeHit;
    defer retry.deinit(t.allocator);
    try t.expectEqual(8192, retry.narrow.scratch);
    shared().state.active.?.plan_identity = null;
    try t.expect(loadHostPlan(t.allocator, "test_arch", digest) == null);
}

test "pipelines: plan envelope cache obeys cold/warm trust, test default-off, verify-plan bypass, and corrupt fallback" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();
    defer registry.resetForTest();
    defer planEnvelopeForTestPtr().* = false;
    defer verifyPlanForTestPtr().* = false;

    const scope: [16]u8 = @splat('f');
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    var env_key: [32]u8 = undefined;
    for (&env_key, 0..) |*b, i| b.* = @intCast(i + 0x31);
    const wide = [_]manifest.WideEntry{.{ .rows = 2048, .need = .{ .scratch = 32 << 20, .host = 2 << 20 } }};
    const env: manifest.PlanEnvelope = .{
        .arch = "test_arch",
        .key = env_key,
        .narrow = .{ .scratch = 8 << 20, .host = 1 << 20 },
        .encode = .{ .scratch = 4 << 20, .host = 512 << 10 },
        .wide = &wide,
    };

    // 1. Cold load: read is disallowed even with opt-in, while write stores the envelope beside manifest.bin.
    registry.resetForTest();
    planEnvelopeForTestPtr().* = true;
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
        savePlanEnvelope(t.allocator, env);
        registry.record(r1);
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
    }

    // 2. Trusted warm load: test default-off returns null; opt-in hits; verify_plan bypass returns null; corrupt returns null.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());

        planEnvelopeForTestPtr().* = false;
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);

        planEnvelopeForTestPtr().* = true;
        try t.expect(planEnvelopeReadAllowed());
        var loaded = loadPlanEnvelope(t.allocator, "test_arch", env_key) orelse return error.ExpectedEnvelopeHit;
        defer loaded.deinit(t.allocator);
        try t.expectEqual(env.narrow, loaded.narrow);
        try t.expectEqual(env.encode, loaded.encode);
        try t.expectEqual(@as(usize, 1), loaded.wide.len);
        try t.expectEqual(wide[0], loaded.wide[0]);

        // SUSHI_VERIFY_PLAN bypass forces a miss.
        verifyPlanForTestPtr().* = true;
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
        verifyPlanForTestPtr().* = false;

        // Corrupt sidecar on disk cleanly returns null (silent fallback).
        var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{});
        defer root_dir.close(t.io);
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        var file_buf: [manifest.envelope_file_name_len]u8 = undefined;
        var rel_buf: [manifest.Key.dir_len + 1 + manifest.envelope_file_name_len]u8 = undefined;
        const rel = try std.fmt.bufPrint(&rel_buf, "{s}/{s}", .{ key.dirName(&dir_buf), manifest.planEnvelopeFileName(&file_buf, env_key) });
        try root_dir.writeFile(t.io, .{ .sub_path = rel, .data = "truncated" });
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
        p.store();
    }

    // 3. Once `Plan.deinit()` runs (even without `modelUnloaded()`/`forget()`, while `writtenKey()` stays live for
    // `rewriteLate()`), `active_envelope` and `activeManifestKey()` are cleared so a subsequent load without a
    // manifest Plan can never read or write into the previous model's envelope directory.
    try t.expect(writtenKey() != null);
    try t.expect(activeManifestKey() == null);
    try t.expect(!planEnvelopeReadAllowed());
    try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
    var env2 = env;
    env2.key[0] ^= 0xff;
    savePlanEnvelope(t.allocator, env2);
    {
        var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{});
        defer root_dir.close(t.io);
        try expectError(error.EnvelopeMissing, manifest.readPlanEnvelope(t.allocator, t.io, root_dir, key, "test_arch", env2.key));
    }
}

test "pipelines: isolated LoadPipelines value runs full lifecycle without touching module state" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    defer registry.resetForTest();
    forget();
    registry.resetForTest();

    var lp: LoadPipelines = .{};
    const key: manifest.Key = .{ .scope = @splat('1'), .build = @splat('a') };
    const late_recipe: manifest.Recipe = .{ .kind = .source, .function = "post_load_k", .text = "kernel void post_load_k() {}\n" };

    var p = lp.begin(t.allocator, t.io, tmp.dir, "", key, 0);
    defer p.deinit();
    try t.expectEqual(Case.none, p.case);
    try t.expect(!lp.settle(&p));
    try t.expect(lp.isLoadInFlight());
    try t.expectEqual(key, lp.activeManifestKey().?);
    try t.expectEqualSlices(u8, &key.scope, &lp.settledScope().?);
    try t.expect(lp.writtenKey() == null);
    // Module-level state stays untouched.
    try t.expect(!isLoadInFlight());
    try t.expect(activeManifestKey() == null);
    try t.expect(writtenKey() == null);

    // Mid-load vision warm marks dirty and defers disk write until store().
    registry.recordMarker("vision tower", "tower/isolated");
    lp.rewriteLate();
    try t.expect(lp.active.?.dirty);
    {
        var missing = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
        defer missing.deinit();
        try t.expect(missing == .none);
    }

    // Store writes manifest once, publishes key, and clears in-flight state.
    lp.store(&p);
    try t.expect(!lp.isLoadInFlight());
    try t.expectEqual(key, lp.writtenKey().?);
    try t.expect(writtenKey() == null);
    {
        var found = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_marker = false;
        for (found.same.recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, "tower/isolated")) {
            has_marker = true;
        };
        try t.expect(has_marker);
    }

    // Post-load rewriteLate writes immediately to the published manifest.
    registry.record(late_recipe);
    lp.rewriteLate();
    {
        var found = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_late = false;
        for (found.same.recipes) |r| if (r.eql(late_recipe)) {
            has_late = true;
        };
        try t.expect(has_late);
    }

    lp.modelUnloaded();
    try t.expect(lp.writtenKey() == null);
    try t.expect(lp.settledScope() == null);
    try t.expect(lp.activeManifestKey() == null);
}

test "pipelines: mid-load rewriteLate on warm same load defers disk write until store" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer registry.resetForTest();

    var lp: LoadPipelines = .{};
    const key: manifest.Key = .{ .scope = @splat('2'), .build = @splat('b') };
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const sentinel_sec: i96 = 1_000_000;

    // 1. Cold load writes manifest with r1.
    registry.resetForTest();
    {
        var p = lp.begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expect(!lp.settle(&p));
        registry.record(r1);
        lp.store(&p);
    }
    var dir_buf: [manifest.Key.dir_len]u8 = undefined;
    var path_buf: [64]u8 = undefined;
    const rel_manifest = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key.dirName(&dir_buf), manifest.file_name });
    try manifest.setWrittenForTest(t.io, tmp.dir, key, @intCast(sentinel_sec));
    try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds());

    // 2a. Warm .same load: mid-load rewriteLate() with 0 new recipes must NOT mark dirty or rewrite manifest.bin.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = lp.begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(lp.settle(&p));
        try t.expect(lp.isLoadInFlight());

        lp.rewriteLate();
        try t.expect(!lp.active.?.dirty);
        lp.store(&p);
        try t.expect(!lp.isLoadInFlight());
    }
    try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds());

    // 2b. Warm .same load: vision tower warms mid-load and calls rewriteLate() before store().
    // Disk mtime must remain untouched until store() writes the complete manifest once.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = lp.begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(lp.settle(&p));
        try t.expect(lp.isLoadInFlight());

        registry.recordMarker("vision tower", "tower/warm-deferred");
        lp.rewriteLate();
        try t.expect(lp.active.?.dirty);
        try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds());

        lp.store(&p);
        try t.expect(!lp.isLoadInFlight());
    }
    try t.expect((try tmp.dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    var found = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
    defer found.deinit();
    try t.expect(found == .same);
    var has_r1 = false;
    var has_tower = false;
    for (found.same.recipes) |r| {
        if (r.eql(r1)) has_r1 = true;
        if (r.kind == .marker and std.mem.eql(u8, r.key, "tower/warm-deferred")) has_tower = true;
    }
    try t.expect(has_r1 and has_tower);
}

test "pipelines: failed, off-root, or write-error second load never contaminates prior published manifest" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer registry.resetForTest();
    registry.resetForTest();

    var lp: LoadPipelines = .{};
    const key_a: manifest.Key = .{ .scope = @splat('3'), .build = @splat('a') };
    const key_b: manifest.Key = .{ .scope = @splat('4'), .build = @splat('b') };
    const sentinel_sec: i96 = 1_000_000;

    // 1. Resident model A completes load and publishes key_a.
    {
        var plan_a = lp.begin(t.allocator, t.io, tmp.dir, "", key_a, 0);
        defer plan_a.deinit();
        try t.expect(!lp.settle(&plan_a));
        lp.store(&plan_a);
    }
    try t.expectEqual(key_a, lp.writtenKey().?);
    try t.expect(lp.activeManifestKey() == null);
    try t.expect(!lp.isLoadInFlight());
    var dir_buf: [manifest.Key.dir_len]u8 = undefined;
    var path_buf: [64]u8 = undefined;
    const rel_a = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key_a.dirName(&dir_buf), manifest.file_name });
    try manifest.setWrittenForTest(t.io, tmp.dir, key_a, @intCast(sentinel_sec));

    // 2a. Second load B fails BEFORE settle()/await(): resident A's published manifest and settledScope stay intact.
    {
        var plan_early = lp.begin(t.allocator, t.io, tmp.dir, "", key_b, 0);
        defer plan_early.deinit();
    }
    try t.expectEqual(key_a, lp.writtenKey().?);
    try t.expectEqualSlices(u8, &key_a.scope, &lp.settledScope().?);

    // 2b. Second load B enters settle() (mutating pipeline_registry and settled_scope), triggers mid-load
    //     rewriteLate(), then fails before store(). Prior published key_a is cleared so a subsequent rewriteLate()
    //     cannot write B's marker into A's manifest on disk.
    {
        var plan_b = lp.begin(t.allocator, t.io, tmp.dir, "", key_b, 0);
        defer plan_b.deinit();
        try t.expect(!lp.settle(&plan_b));
        try t.expect(lp.isLoadInFlight());
        try t.expectEqual(key_b, lp.activeManifestKey().?);
        try t.expect(lp.writtenKey() == null);
        registry.recordMarker("vision tower", "tower/failed-b");
        lp.rewriteLate();
        try t.expect(lp.active.?.dirty);
        try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_a, .{})).mtime.toSeconds());
        var b_missing = try manifest.lookup(t.allocator, t.io, tmp.dir, key_b);
        defer b_missing.deinit();
        try t.expect(b_missing == .none);
    }
    try t.expect(lp.activeManifestKey() == null);
    try t.expect(!lp.isLoadInFlight());
    try t.expect(lp.writtenKey() == null);
    lp.rewriteLate();
    try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_a, .{})).mtime.toSeconds());

    // 3. Re-publish key_a, then run a Case.off (root == null) load B: store() must NOT leave key_a published.
    registry.resetForTest();
    {
        var plan_a2 = lp.begin(t.allocator, t.io, tmp.dir, "", key_a, 0);
        defer plan_a2.deinit();
        _ = lp.settle(&plan_a2);
        lp.store(&plan_a2);
    }
    try t.expectEqual(key_a, lp.writtenKey().?);
    try manifest.setWrittenForTest(t.io, tmp.dir, key_a, @intCast(sentinel_sec));
    {
        var plan_off = lp.begin(t.allocator, t.io, null, "off", key_b, 0);
        defer plan_off.deinit();
        try t.expect(!lp.settle(&plan_off));
        registry.recordMarker("vision tower", "tower/off-b");
        lp.store(&plan_off);
    }
    try t.expect(lp.writtenKey() == null);
    lp.rewriteLate();
    try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_a, .{})).mtime.toSeconds());

    // 4. Re-publish key_a, then run a load B whose store() write fails (registry.lost > 0): must NOT leave key_a published.
    registry.resetForTest();
    {
        var plan_a3 = lp.begin(t.allocator, t.io, tmp.dir, "", key_a, 0);
        defer plan_a3.deinit();
        _ = lp.settle(&plan_a3);
        lp.store(&plan_a3);
    }
    try t.expectEqual(key_a, lp.writtenKey().?);
    try manifest.setWrittenForTest(t.io, tmp.dir, key_a, @intCast(sentinel_sec));
    registry.setLostForTest(1);
    {
        var plan_fail = lp.begin(t.allocator, t.io, tmp.dir, "", key_b, 0);
        defer plan_fail.deinit();
        _ = lp.settle(&plan_fail);
        lp.store(&plan_fail);
    }
    try t.expect(lp.writtenKey() == null);
    lp.rewriteLate();
    try t.expectEqual(sentinel_sec, (try tmp.dir.statFile(t.io, rel_a, .{})).mtime.toSeconds());
}

test "pipelines: stqDecodeCode, beginEnvelopeDigest, and hashStruct distinguish codes, joined clamps, KV, streaming, optionals, and unions" {
    const t = std.testing;
    const format = @import("sushi_trellis").format;
    const kv_cfg = @import("../kv_quant_config.zig").KVQuantConfig;

    try t.expectEqual(@as(u32, 0), stqDecodeCode(null));
    const c_mul = stqDecodeCode(format.Decode.mul1);
    const c_mcg = stqDecodeCode(format.Decode.mcg);
    const c_tbl = stqDecodeCode(.{ .codebook = .mul1, .window = .w16, .table = 0 });
    try t.expect(c_mul != 0 and c_mul != c_mcg and c_mul != c_tbl);

    const key: manifest.Key = .{ .scope = @splat('a'), .build = @splat('1') };
    // joined <= 1 normalizes to 0; joined > joined_max clamps to joined_max.
    var d0 = beginEnvelopeDigest("arch_a", key, 4096, 0, 16);
    var d1 = beginEnvelopeDigest("arch_a", key, 4096, 1, 16);
    var d16 = beginEnvelopeDigest("arch_a", key, 4096, 16, 16);
    var d32 = beginEnvelopeDigest("arch_a", key, 4096, 32, 16);
    try t.expectEqualSlices(u8, &d0.final(), &d1.final());
    try t.expectEqualSlices(u8, &d16.final(), &d32.final());
    try t.expect(!std.mem.eql(u8, &d0.final(), &d16.final()));

    const SubMode = union(enum) { off, fast: u16, full: struct { depth: u32, tag: u8 } };
    const SampleInput = struct {
        kv: kv_cfg = kv_cfg.dense,
        streaming: EnvelopeStreaming = .{},
        kv_offload: EnvelopeKvOffload = .{},
        opt_val: ?u32 = null,
        mode: SubMode = .off,
        rates: [4]u8 = .{ '0', '1', '2', '3' },
    };
    const digestOf = struct {
        fn f(k: manifest.Key, in: SampleInput) [32]u8 {
            var d = beginEnvelopeDigest("arch_s", k, 4096, 8, 16);
            hashStruct(&d, in);
            return d.final();
        }
    }.f;

    const base: SampleInput = .{
        .streaming = .{
            .streamed = true,
            .resident = false,
            .slots_per_layer = 16,
            .drop_n = 2,
            .cache_bias_mode = EnvelopeStreaming.bias_mode_unified_norm_v1,
            .pick_tolerance_on = false,
            .borrow_from = 4,
        },
    };
    const h0 = digestOf(key, base);
    try t.expectEqualSlices(u8, &h0, &digestOf(key, base));

    var s_bias_off = base;
    s_bias_off.streaming.cache_bias_mode = EnvelopeStreaming.bias_mode_off;
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_bias_off)));

    // EnvelopeStreaming.fromEngine: cache_bias_mode is 0 for off, 1 for any positive delta or locked env profile.
    {
        const es_mod = @import("../expert_stream_types.zig");
        var eng = es_mod.Engine{
            .allocator = t.allocator,
            .geometry = .{ .layers = 2, .experts = 4, .hidden = 8, .intermediate = 8, .first_moe_layer = 0 },
            .plan = .{ .slots_per_layer = 2, .resident = false, .cache_bytes = 0, .expert_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
            .store = undefined,
            .layers = &.{},
            .s = .{},
            .forward_clock = undefined,
        };
        try t.expectEqual(EnvelopeStreaming.bias_mode_off, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        for ([_]f32{ 0.20, 0.40, 0.70, 1.20, 2.00 }) |delta| {
            eng.cache_bias = delta;
            try t.expectEqual(EnvelopeStreaming.bias_mode_unified_norm_v1, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        }
        eng.cache_bias = 0;
        var prof = [_]f32{ 0.0, 0.7 };
        eng.bias_ctrl.env_profile_locked = true;
        eng.cache_bias_per_layer = &prof;
        try t.expectEqual(EnvelopeStreaming.bias_mode_unified_norm_v1, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        var zero_prof = [_]f32{ 0.0, 0.0 };
        eng.cache_bias_per_layer = &zero_prof;
        try t.expectEqual(EnvelopeStreaming.bias_mode_off, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        // `-0.0` normalizes to off, and `bias_ctrl.target_delta > 0` activates even with `cache_bias == 0`.
        eng.bias_ctrl.env_profile_locked = false;
        eng.cache_bias_per_layer = null;
        eng.cache_bias = -0.0;
        try t.expectEqual(EnvelopeStreaming.bias_mode_off, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        eng.bias_ctrl.target_delta = 0.20;
        try t.expectEqual(EnvelopeStreaming.bias_mode_unified_norm_v1, EnvelopeStreaming.fromEngine(true, &eng).cache_bias_mode);
        // Padding-byte invariance: pre-filling backing storage with 0x00 vs 0xFF must hash identically.
        var raw0: [@sizeOf(SampleInput)]u8 align(@alignOf(SampleInput)) = @splat(0x00);
        var raw1: [@sizeOf(SampleInput)]u8 align(@alignOf(SampleInput)) = @splat(0xFF);
        const p0: *SampleInput = @ptrCast(&raw0);
        const p1: *SampleInput = @ptrCast(&raw1);
        p0.* = base;
        p1.* = base;
        try t.expectEqualSlices(u8, &digestOf(key, p0.*), &digestOf(key, p1.*));
    }

    var s_kv = base;
    s_kv.kv = kv_cfg.affine(8);
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_kv)));

    var s_tol = base;
    s_tol.streaming.pick_tolerance_on = true;
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_tol)));

    var s_bor = base;
    s_bor.streaming.borrow_from = 8;
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_bor)));

    var s_per_res = base;
    s_per_res.streaming.resident_layer_hash = 0xdeadbeef;
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_per_res)));

    // SSD KV-offload state keys the plan: on vs off, page size, policy and slab count each distinguish it.
    var s_off = base;
    s_off.kv_offload = EnvelopeKvOffload.off;
    try t.expectEqualSlices(u8, &h0, &digestOf(key, s_off));
    var s_kvo = base;
    s_kvo.kv_offload = EnvelopeKvOffload.on(16384, 1, 4096);
    const h_kvo = digestOf(key, s_kvo);
    try t.expect(!std.mem.eql(u8, &h0, &h_kvo));
    s_kvo.kv_offload.page_bytes = 32768;
    try t.expect(!std.mem.eql(u8, &h_kvo, &digestOf(key, s_kvo)));
    s_kvo.kv_offload = EnvelopeKvOffload.on(16384, 2, 4096);
    try t.expect(!std.mem.eql(u8, &h_kvo, &digestOf(key, s_kvo)));
    s_kvo.kv_offload = EnvelopeKvOffload.on(16384, 1, 8192);
    try t.expect(!std.mem.eql(u8, &h_kvo, &digestOf(key, s_kvo)));

    var s_opt = base;
    s_opt.opt_val = 0; // null vs Some(0) must differ
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_opt)));

    var s_fast = base;
    s_fast.mode = .{ .fast = 4 };
    var s_full = base;
    s_full.mode = .{ .full = .{ .depth = 3, .tag = 1 } };
    const hf = digestOf(key, s_fast);
    try t.expect(!std.mem.eql(u8, &h0, &hf));
    try t.expect(!std.mem.eql(u8, &hf, &digestOf(key, s_full)));

    var s_rates = base;
    s_rates.rates[2] = '9';
    try t.expect(!std.mem.eql(u8, &h0, &digestOf(key, s_rates)));
}

test "pipelines: storeAsync writes archive off-path and other_build hits archive via LC_UUID-independent key" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();

    const scope: [16]u8 = @splat('e');
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const r2: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat16", .key = "rms_loopedfloat16" };

    // 1. Cold load writes manifest + offloads archive serialization via `storeAsync`, joined cleanly via `modelUnloaded`.
    registry.resetForTest();
    const ab = try archiveBuildKey(t.io);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        registry.record(r1);
        registry.record(r2);
        p.storeAsync();
    }
    modelUnloaded();

    // 2. Simulate a binary rebuild (`key.build` changed -> `Case.other_build`) with the SAME `archive_build` (same metallib).
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2 }) |r| stock.forget(r.key);
    {
        var reason: []const u8 = "";
        const root = openRoot(t.io, &reason);
        var p = shared().state.begin(t.allocator, t.io, root, reason, .{ .scope = scope, .build = "ffffffffffffffff".* }, 0);
        p.from_path = root != null;
        p.owns_root = root != null and shared().root_hook == null;
        p.archive_build = ab;
        defer p.deinit();
        try t.expectEqual(Case.other_build, p.case);
        // `settle` returns false for `.other_build` (warm markers aren't trusted across binary rebuilds),
        // yet `p.archive_loaded` MUST be true with 0 archive misses because `archive.bin` is decoupled from LC_UUID.
        try t.expect(!p.settle());
        try t.expect(p.archive_loaded);
        try t.expectEqual(@as(u64, 2), p.made_count);
    }
}

test "pipelines: engineDigestFor is deterministic, distinct across arches, and falls back for null/unknown" {
    const t = std.testing;
    const all = engineDigestFor(null);
    try t.expectEqual(@as(usize, 64), all.len);
    try t.expectEqualStrings(all, engineDigestFor("__unknown_arch__"));

    try t.expect(engine_digest_abi.archCount() >= 2);
    const name0 = engine_digest_abi.archName(0);
    const name1 = engine_digest_abi.archName(1);
    const first = engineDigestFor(name0);
    const second = engineDigestFor(name1);
    try t.expectEqual(@as(usize, 64), first.len);
    try t.expectEqual(@as(usize, 64), second.len);
    try t.expectEqualStrings(first, engineDigestFor(name0));
    try t.expect(!std.mem.eql(u8, first, second));
    try t.expect(!std.mem.eql(u8, first, all));
}

test "pipelines: takeWarmMarker, recordWarmMarker, vision markers, and addCommonWarmScope" {
    const t = std.testing;
    registry.resetForTest();
    defer registry.resetForTest();

    // Null marker is a no-op.
    try t.expect(!takeWarmMarker(null, "[warm] skipped\n"));
    recordWarmMarker("test arch warm", null);
    try t.expectEqual(@as(usize, 0), registry.recipes().len);

    // recordWarmMarker records a marker recipe; takeWarmMarker matches markers settled from a trusted manifest.
    const mk: [16]u8 = "0123456789abcdef".*;
    const other: [16]u8 = "fedcba9876543210".*;
    registry.settleMarkers(false);
    recordWarmMarker("test arch warm", mk);
    try t.expectEqual(@as(usize, 1), registry.recipes().len);
    try t.expectEqual(manifest.Kind.marker, registry.recipes()[0].kind);
    try t.expectEqualStrings("test arch warm", registry.recipes()[0].function);
    try t.expectEqualStrings(&mk, registry.recipes()[0].key);

    try registry.putMarker(.{ .kind = .marker, .function = "test arch warm", .key = &mk });
    registry.settleMarkers(true);
    try t.expect(takeWarmMarker(mk, "[warm] test skipped\n"));
    try t.expect(!takeWarmMarker(other, "[warm] test skipped\n"));

    // Vision tower marker round-trip (no published manifest -> rewriteLate is a safe no-op).
    forget();
    recordVisionWarmMarker("bf16/test/w1");
    var found_vision = false;
    for (registry.recipes()) |r| {
        if (r.kind == .marker and std.mem.eql(u8, r.function, "vision tower") and std.mem.eql(u8, r.key, "bf16/test/w1")) {
            found_vision = true;
            break;
        }
    }
    try t.expect(found_vision);
    try registry.putMarker(.{ .kind = .marker, .function = "vision tower", .key = "bf16/test/w1" });
    registry.settleMarkers(true);
    try t.expect(takeVisionWarmMarker("bf16/test/w1"));
    try t.expect(!takeVisionWarmMarker("bf16/other/w1"));

    // loadCachedPlanEnvelope returns null cleanly when env_key is null.
    try t.expect(loadCachedPlanEnvelope(t.allocator, "test_arch", null) == null);

    // addCommonWarmScope perturbs digest on joined, kv, vision, and expert residency/drop.
    const scope: [16]u8 = @splat('a');
    const kv8 = kv_quant.KVQuantConfig.engine_default;
    const cfg: ModelConfig = .{ .keeps_tower = false, .expert_resident = false, .drop_expert = 0 };
    var d0: manifest.Digest = .{};
    addCommonWarmScope(&d0, "scope", scope, 1, kv8, null, &cfg);
    const h0 = d0.hex();

    var d_joined: manifest.Digest = .{};
    addCommonWarmScope(&d_joined, "scope", scope, 4, kv8, null, &cfg);
    try t.expect(!std.mem.eql(u8, &h0, &d_joined.hex()));

    var d_kv: manifest.Digest = .{};
    addCommonWarmScope(&d_kv, "scope", scope, 1, .dense, null, &cfg);
    try t.expect(!std.mem.eql(u8, &h0, &d_kv.hex()));

    var cfg_v = cfg;
    cfg_v.keeps_tower = true;
    var d_v: manifest.Digest = .{};
    addCommonWarmScope(&d_v, "scope", scope, 1, kv8, null, &cfg_v);
    try t.expect(!std.mem.eql(u8, &h0, &d_v.hex()));

    var cfg_res = cfg;
    cfg_res.expert_resident = true;
    var d_res: manifest.Digest = .{};
    addCommonWarmScope(&d_res, "scope", scope, 1, kv8, null, &cfg_res);
    try t.expect(!std.mem.eql(u8, &h0, &d_res.hex()));

    var cfg_drop = cfg;
    cfg_drop.drop_expert = 2;
    var d_drop: manifest.Digest = .{};
    addCommonWarmScope(&d_drop, "scope", scope, 1, kv8, null, &cfg_drop);
    try t.expect(!std.mem.eql(u8, &h0, &d_drop.hex()));
}

test "addRecipeEnv invalidates manifest digest when routed_nax_off toggles" {
    const t = std.testing;
    const kernels = @import("sushi_trellis").kernels;
    const prev = kernels.routedNaxOffOverridePtr().*;
    defer kernels.routedNaxOffOverridePtr().* = prev;

    kernels.routedNaxOffOverridePtr().* = false;
    var d_on: manifest.Digest = .{};
    addRecipeEnv(&d_on);
    const h_on = d_on.hex();

    kernels.routedNaxOffOverridePtr().* = true;
    var d_off: manifest.Digest = .{};
    addRecipeEnv(&d_off);
    try t.expect(!std.mem.eql(u8, &h_on, &d_off.hex()));

    try t.expect(!kernels.routedNaxOffFor(null));
    try t.expect(!kernels.routedNaxOffFor("0"));
    try t.expect(kernels.routedNaxOffFor("1"));
    try t.expect(kernels.routedNaxOffFor("true"));

    // Tri-state routed INT8 override (`null` auto vs `true` force vs `false` off) must produce three distinct digests
    // so Class.s manifests never collide between default F16 gating and `SUSHI_TRELLIS_INT8_MOE=1`.
    {
        const prev_moe = kernels.int8MoeForcePtr().*;
        defer kernels.int8MoeForcePtr().* = prev_moe;
        kernels.int8MoeForcePtr().* = null;
        var d_auto: manifest.Digest = .{};
        addRecipeEnv(&d_auto);
        const h_auto = d_auto.hex();
        kernels.int8MoeForcePtr().* = true;
        var d_force: manifest.Digest = .{};
        addRecipeEnv(&d_force);
        const h_force = d_force.hex();
        kernels.int8MoeForcePtr().* = false;
        var d_disable: manifest.Digest = .{};
        addRecipeEnv(&d_disable);
        const h_disable = d_disable.hex();
        try t.expect(!std.mem.eql(u8, &h_auto, &h_force));
        try t.expect(!std.mem.eql(u8, &h_auto, &h_disable));
        try t.expect(!std.mem.eql(u8, &h_force, &h_disable));
    }

    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const Pair = struct { canon: [*:0]const u8, legacy: [*:0]const u8, a: [*:0]const u8, b: [*:0]const u8 };
    for ([_]Pair{
        .{ .canon = "SUSHI_TRELLIS_INT8_MOE", .legacy = "SUSHI_EXL3_INT8_MOE", .a = "1", .b = "0" },
        .{ .canon = "SUSHI_TRELLIS_M16_F16", .legacy = "SUSHI_EXL3_M16_F16", .a = "1", .b = "8" },
        .{ .canon = "SUSHI_TRELLIS_PAIR_NSG", .legacy = "SUSHI_EXL3_PAIR_NSG", .a = "1", .b = "8" },
        .{ .canon = "SUSHI_TRELLIS_DOWN_NSG", .legacy = "SUSHI_EXL3_DOWN_NSG", .a = "1", .b = "8" },
        .{ .canon = "SUSHI_TRELLIS_PAIR_NSPLIT", .legacy = "SUSHI_EXL3_PAIR_NSPLIT", .a = "1", .b = "8" },
        .{ .canon = "SUSHI_ENABLE_TF32", .legacy = "MLX_ENABLE_TF32", .a = "0", .b = "1" },
        .{ .canon = "SUSHI_METAL_GPU_ARCH", .legacy = "MLX_METAL_GPU_ARCH", .a = "applegpu_g13s", .b = "applegpu_g17s" },
    }) |p| {
        const saved_c = if (std.c.getenv(p.canon)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_c) |v| t.allocator.free(v);
        defer _ = if (saved_c) |v| env.setenv(p.canon, v, 1) else env.unsetenv(p.canon);
        const saved_l = if (std.c.getenv(p.legacy)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved_l) |v| t.allocator.free(v);
        defer _ = if (saved_l) |v| env.setenv(p.legacy, v, 1) else env.unsetenv(p.legacy);

        // Canonical-only vs legacy-only produce the identical digest.
        _ = env.unsetenv(p.legacy);
        try t.expectEqual(@as(c_int, 0), env.setenv(p.canon, p.a, 1));
        var d_canon_a: manifest.Digest = .{};
        addRecipeEnv(&d_canon_a);
        const h_canon_a = d_canon_a.hex();

        _ = env.unsetenv(p.canon);
        try t.expectEqual(@as(c_int, 0), env.setenv(p.legacy, p.a, 1));
        var d_legacy_a: manifest.Digest = .{};
        addRecipeEnv(&d_legacy_a);
        try t.expectEqualStrings(&h_canon_a, &d_legacy_a.hex());

        // Canonical beats legacy when both are set.
        try t.expectEqual(@as(c_int, 0), env.setenv(p.canon, p.b, 1));
        var d_both: manifest.Digest = .{};
        addRecipeEnv(&d_both);
        const h_both = d_both.hex();
        try t.expect(!std.mem.eql(u8, &h_canon_a, &h_both));

        _ = env.unsetenv(p.legacy);
        var d_canon_b: manifest.Digest = .{};
        addRecipeEnv(&d_canon_b);
        try t.expectEqualStrings(&h_both, &d_canon_b.hex());

        // Empty canonical SUSHI_METAL_GPU_ARCH="" suppresses legacy fallback and matches unset.
        if (std.mem.eql(u8, std.mem.span(p.canon), gpu_arch_digest_key)) {
            _ = env.unsetenv(p.canon);
            _ = env.unsetenv(p.legacy);
            var d_unset: manifest.Digest = .{};
            addRecipeEnv(&d_unset);
            const h_unset = d_unset.hex();

            try t.expectEqual(@as(c_int, 0), env.setenv(p.canon, "", 1));
            try t.expectEqual(@as(c_int, 0), env.setenv(p.legacy, p.a, 1));
            var d_empty_canon: manifest.Digest = .{};
            addRecipeEnv(&d_empty_canon);
            try t.expectEqualStrings(&h_unset, &d_empty_canon.hex());
        }
    }
}

test "cooler_pipelines: process-scoped warmed_vision_keys persists across modelUnloaded" {
    const t = std.testing;
    clearWarmedVisionKeysForTest();
    defer clearWarmedVisionKeysForTest();

    const key = "dsv41:a8:vit32:d1024:m5u";
    try t.expect(!hasWarmedVisionKey(key));
    markWarmedVisionKey(key);
    try t.expect(hasWarmedVisionKey(key));
    try t.expect(takeVisionWarmMarker(key));

    // Unloading a model must NEVER clear the process-wide warmed vision key set.
    modelUnloaded();
    try t.expect(hasWarmedVisionKey(key));
    try t.expect(takeVisionWarmMarker(key));
}

test "cooler_pipelines: KernelEnv EnumArray and getEnv resolve canonical-over-legacy" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    try t.expectEqual(@as(usize, 19), std.enums.values(KernelEnv).len);
    inline for (std.enums.values(KernelEnv)) |k| {
        try t.expect(std.mem.span(recipe_env.get(k).canonical).len > 0);
    }

    const entry = recipe_env.get(.trellis_gemm_win);
    const saved_canon = if (std.c.getenv(entry.canonical)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved_canon) |s| {
            _ = env.setenv(entry.canonical, s.ptr, 1);
            t.allocator.free(s);
        } else {
            _ = env.unsetenv(entry.canonical);
        }
    }
    const leg = entry.legacy.?;
    const saved_leg = if (std.c.getenv(leg)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (saved_leg) |s| {
            _ = env.setenv(leg, s.ptr, 1);
            t.allocator.free(s);
        } else {
            _ = env.unsetenv(leg);
        }
    }

    _ = env.unsetenv(entry.canonical);
    _ = env.unsetenv(leg);
    try t.expectEqual(@as(?[:0]const u8, null), getEnv(.trellis_gemm_win));

    try t.expectEqual(@as(c_int, 0), env.setenv(leg, "32", 1));
    try t.expectEqualStrings("32", getEnv(.trellis_gemm_win).?);

    try t.expectEqual(@as(c_int, 0), env.setenv(entry.canonical, "64", 1));
    try t.expectEqualStrings("64", getEnv(.trellis_gemm_win).?);
}

test "addRecipeEnv normalizes m5u_k6_trunk default-ON boolean and =0 opt-out" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const k6_env: [*:0]const u8 = "SUSHI_TRELLIS_M5U_K6_TRUNK";
    const opt_env: [*:0]const u8 = "SUSHI_M5U_KERNEL_OPT";
    const saved_k6 = if (std.c.getenv(k6_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_k6) |v| t.allocator.free(v);
    defer _ = if (saved_k6) |v| env.setenv(k6_env, v, 1) else env.unsetenv(k6_env);
    const saved_opt = if (std.c.getenv(opt_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_opt) |v| t.allocator.free(v);
    defer _ = if (saved_opt) |v| env.setenv(opt_env, v, 1) else env.unsetenv(opt_env);

    _ = env.unsetenv(k6_env);
    _ = env.unsetenv(opt_env);
    var d_def: manifest.Digest = .{};
    addRecipeEnv(&d_def);
    const h_def = d_def.hex();

    // Explicit =1/true matches default-ON digest cleanly.
    _ = env.setenv(k6_env, "1", 1);
    var d_on1: manifest.Digest = .{};
    addRecipeEnv(&d_on1);
    try t.expectEqualStrings(&h_def, &d_on1.hex());
    _ = env.setenv(k6_env, "true", 1);
    var d_on2: manifest.Digest = .{};
    addRecipeEnv(&d_on2);
    try t.expectEqualStrings(&h_def, &d_on2.hex());

    // Explicit =0/false invalidates digest and normalizes together.
    _ = env.setenv(k6_env, "0", 1);
    var d_off1: manifest.Digest = .{};
    addRecipeEnv(&d_off1);
    const h_off1 = d_off1.hex();
    try t.expect(!std.mem.eql(u8, &h_def, &h_off1));
    _ = env.setenv(k6_env, "false", 1);
    var d_off2: manifest.Digest = .{};
    addRecipeEnv(&d_off2);
    try t.expectEqualStrings(&h_off1, &d_off2.hex());

    // Umbrella SUSHI_M5U_KERNEL_OPT=0 invalidates digest, and explicit K6_TRUNK=1 distinguishes it further.
    _ = env.unsetenv(k6_env);
    _ = env.setenv(opt_env, "0", 1);
    var d_uoff: manifest.Digest = .{};
    addRecipeEnv(&d_uoff);
    const h_uoff = d_uoff.hex();
    try t.expect(!std.mem.eql(u8, &h_def, &h_uoff));
    _ = env.setenv(k6_env, "1", 1);
    var d_uoff_k6on: manifest.Digest = .{};
    addRecipeEnv(&d_uoff_k6on);
    try t.expect(!std.mem.eql(u8, &h_uoff, &d_uoff_k6on.hex()));
}
