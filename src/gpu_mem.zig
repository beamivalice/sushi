//! The live GPU readings behind the bill: MLX's own counters and Metal's working-set limit.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const log = @import("log.zig");
const metrics = @import("status.zig");
const mlx = @import("tensor.zig");

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;

// The host test root links no MLX: a read of the live GPU there is a bug in the test, not a number.
const host_tier = @import("build_options").host_tier;

fn liveRead() noreturn {
    @panic("a host-tier test read the live GPU: it belongs in bills_live_test.zig");
}

/// Tests only: stand in for the bytes a loaded pack holds, which a test never loads.
pub const SharedState = struct {
    active_bytes_override: ?usize = null,
    cache_bytes_override: ?usize = null,
    engine_free_override: ?usize = null,
    working_set_at_start: std.atomic.Value(u64) = .init(0),
    gpu_floor_bytes: std.atomic.Value(u64) = .init(0),
    lent_total: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),
};
pub const state_cell = shared_cell.Shared(SharedState, "gpu_mem_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub inline fn gpuFloorBytes() *std.atomic.Value(u64) {
    return &shared().gpu_floor_bytes;
}

var wired_floor_logged_storage = std.atomic.Value(bool).init(false);
pub const wired_floor_logged: *std.atomic.Value(bool) = &wired_floor_logged_storage;

/// PURE: the floor from one idle reading; 0 when IOKit gave nothing.
pub fn gpuFloorFrom(in_use_system: u64, mlx_active: u64, mlx_cache: u64) u64 {
    if (in_use_system == 0) return 0;
    return in_use_system -| (mlx_active +| mlx_cache);
}

/// PURE: the stored floor after a reading with no model resident. It only lowers.
pub fn idleGpuFloor(stored: u64, in_use_system: u64, mlx_active: u64, mlx_cache: u64) u64 {
    if (in_use_system == 0) return stored;
    return @min(stored, gpuFloorFrom(in_use_system, mlx_active, mlx_cache));
}

/// PURE (unit-testable): the cap to put on MLX's reclaimable buffer pool for a machine with `total_ram` bytes.
pub fn poolFreeCapBytes(total_ram: u64) u64 {
    if (total_ram == 0) return 0;
    const GB: u64 = 1 << 30;
    return @max(2 * GB, @min(8 * GB, total_ram / 16));
}

/// Get the Metal max buffer allocation limit (~75% of system unified memory).
pub fn getMetalBufferLimit() u64 {
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    _ = sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0);
    if (mem == 0) return 8 * 1024 * 1024 * 1024; // fallback 8GB
    return mem * 75 / 100;
}

/// Bytes the Cooler engine has in use: its pool buffers bound to live tensors, the mappings it wraps (weights) and
/// the static bill's arena, held from a planned load's end.
/// Safe off the inference thread: the engine's counters are atomics.
pub fn activeBytes() usize {
    if (shared().active_bytes_override) |bytes| return bytes;
    if (host_tier) return liveRead();
    return engineInUse();
}

/// The engine's free pool buffers: held by the process, reusable only by the engine.
pub fn engineFree() usize {
    if (shared().engine_free_override) |bytes| return bytes;
    if (host_tier) return liveRead();
    return mlx.engine.poolFree();
}

/// The decoder pools lent out of the active bytes, which their lessee's read-back takes back (`lent_total`).
pub fn lentBytes() u64 {
    if (host_tier) return liveRead();
    return shared().lent_total.load(.monotonic);
}

/// Tests only: stand in for the pool `cacheBytes` reads, which GPU completions fill when no test is looking.


/// The Cooler engine's reclaimable free pool buffers: held by the process, reusable by the engine.
pub fn cacheBytes() usize {
    if (shared().cache_bytes_override) |bytes| return bytes;
    if (host_tier) return liveRead();
    return @intCast(mlx.engine.poolFree());
}

/// The high-water since `resetPeak`: the engine's pool at its fullest, free buffers held included (what Metal counts),
/// with the mappings and arena it wraps now.
pub fn peakBytes() usize {
    if (host_tier) return liveRead();
    return @intCast(mlx.engine.poolHeldPeak(.process) + mlx.engine.mappedTotal() + mlx.engine.arenaTotal());
}

pub fn resetPeak() void {
    if (host_tier) return liveRead();
    mlx.engine.resetPoolPeak(.process);
}

fn engineInUse() usize {
    return engineHeld().total();
}

/// The engine's own count of what it holds, by kind: its pool's buffers in use, the mappings it wraps, the arena;
/// the pool's free buffers, which Metal holds too; and `aliased`, the `MTLBuffer.allocatedSize()` of live
/// `wrapMappedAliased` buffers over already-counted backing pages (excluded from `mapped` and `total()`, tracked
/// separately so `MTLDevice.currentAllocatedSize` deltas can subtract Metal's double-count).
pub const EngineHeld = struct {
    pool: u64,
    mapped: u64,
    arena: u64,
    free: u64 = 0,
    aliased: u64 = 0,

    pub fn total(h: EngineHeld) u64 {
        return h.pool + h.mapped + h.arena;
    }
};

/// What Metal has allocated for the process on the default device, without querying MLX or initializing
/// Cooler's command queue / residency sets. Safe from HTTP connection threads (e.g. `/props`).
pub fn metalAllocatedBytes() u64 {
    if (host_tier) return liveRead();
    return @import("metal.zig").allocatedBytes();
}

/// What Metal has allocated for the process on the device, and what Cooler holds of it (active and cached).
pub fn metalAllocated() struct { metal: u64, tensor: u64 } {
    if (host_tier) return liveRead();
    return .{ .metal = @import("metal.zig").allocatedBytes(), .tensor = engineInUse() + mlx.engine.poolFree() };
}

pub fn engineHeld() EngineHeld {
    if (host_tier) return liveRead();
    return .{
        .pool = mlx.engine.poolTotal() -| mlx.engine.poolFree(),
        .mapped = mlx.engine.mappedTotal(),
        .arena = mlx.engine.arenaTotal(),
        .free = mlx.engine.poolFree(),
        .aliased = mlx.engine.aliasedMappedTotal(),
    };
}

/// Read once on the main thread in `initGpuMemory`: the limit is static per device, and a
/// connection thread asking for it must not call MLX.


/// Metal's recommended max working-set size for the default device — the real
/// ceiling whose breach throws `[METAL] … Insufficient Memory` from the
/// command-buffer completion handler (which terminates the process: ggml's
/// global std::terminate handler prints the backtrace, but the throw is MLX's).
/// `getMetalBufferLimit()` (75% of physical RAM) over-estimates this on
/// small-RAM Macs — a 16 GB Mac reports ~11.9 GB recommended vs the 12 GB that
/// hw.memsize×0.75 yields — so budgeting against hw.memsize lets auto-context
/// oversubscribe. Falls back to `getMetalBufferLimit()` when the device query
/// is unavailable (CI / non-Metal hosts).
pub fn getGpuWorkingSetLimit() u64 {
    const cached = shared().working_set_at_start.load(.monotonic);
    if (cached > 0) return cached;
    if (host_tier) return liveRead();
    const max_rec = mlx.maxRecommendedWorkingSet();
    if (max_rec > 0) return @as(u64, max_rec);
    return getMetalBufferLimit();
}

/// Read the floor once, at startup, before the engine holds a model: the only moment the counter is
/// clean both ways: right after a load it lags low while the weights are still being wired, and
/// after an unload it lags high while freed pages unwire.
pub fn measureGpuFloor() void {
    const active = activeBytes();
    const cache = cacheBytes();
    const in_use = metrics.getGpuInUseSystemMemBytes();
    const floor = gpuFloorFrom(in_use, active, cache);
    gpuFloorBytes().store(floor, .monotonic);
    log.info("[mem] GPU floor {d} MB (system GPU in use {d} MB, GPU active {d} MB + cache {d} MB)\n", .{
        floor >> 20,
        in_use >> 20,
        active >> 20,
        cache >> 20,
    });
}

/// Inference thread, no model resident: other processes may have released GPU memory since
/// startup. Lowers the floor, never raises it (`idleGpuFloor`).
pub fn refreshIdleGpuFloor() void {
    const active = activeBytes();
    const cache = cacheBytes();
    const in_use = metrics.getGpuInUseSystemMemBytes();
    const was = gpuFloorBytes().load(.monotonic);
    const floor = idleGpuFloor(was, in_use, active, cache);
    if (floor == was) return;
    gpuFloorBytes().store(floor, .monotonic);
    wired_floor_logged.store(false, .monotonic);
    log.info("[mem] GPU floor {d} MB (was {d} MB): system GPU in use {d} MB, GPU active {d} MB + cache {d} MB\n", .{
        floor >> 20,
        was >> 20,
        in_use >> 20,
        active >> 20,
        cache >> 20,
    });
}

/// Main thread, before other threads: measure the idle GPU floor and cache the working-set limit.
pub fn initGpuMemory() void {
    measureGpuFloor();
    shared().working_set_at_start.store(getGpuWorkingSetLimit(), .monotonic);
}

/// Impure wrapper: apply the free-buffer pool cap to the live Cooler allocator. Called ONCE from
/// `main()`, above every subcommand branch — not per serve path, because a
/// hand-rolled per-path config is exactly how `runHeadlessServe` (the mode the
/// app always launches) came to silently eat launch flags.
pub fn applyPoolFreeCap() void {
    const cap = poolFreeCapBytes(metrics.getTotalMemBytes());
    if (cap == 0) return;
    mlx.engine.setFreeCap(cap);
}
