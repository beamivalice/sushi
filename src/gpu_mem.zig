//! The live GPU readings behind the bill: MLX's own counters and Metal's working-set limit.
const std = @import("std");
const arch_serve = @import("arch/serve.zig");
const log = @import("log.zig");
const metrics = @import("status.zig");
const mlx = @import("mlx.zig");
const bills_machine = @import("bills_machine.zig");
const device = @import("sushi_exl3").device;

// The host test root links no MLX: a read of the live GPU there is a bug in the test, not a number.
const host_tier = @import("build_options").host_tier;

fn liveRead() noreturn {
    @panic("a host-tier test read the live GPU: it belongs in bills_live_test.zig");
}

/// Tests only: stand in for the bytes a loaded pack holds, which a test never loads.
pub var active_bytes_override: ?usize = null;

/// Bytes MLX has in use plus the engine's: its pool buffers bound to live tensors, the mappings it wraps (weights) and
/// the static bill's arena, held from a planned load's end.
/// Safe off the inference thread: the engine's side is atomics, and a tensor lent to MLX is in both counters, so the
/// sum errs high, never low.
pub fn activeBytes() usize {
    if (active_bytes_override) |bytes| return bytes;
    if (host_tier) return liveRead();
    var active: usize = 0;
    if (comptime mlx.enable_mlx) _ = mlx.mlx_get_active_memory(&active);
    return active + engineInUse();
}

/// The engine's free pool buffers: held by the process, reusable only by the engine.
pub fn engineFree() usize {
    if (host_tier) return liveRead();
    return mlx.engine.poolFree();
}

/// The decoder pools lent out of the active bytes, which their lessee's read-back takes back (`expert_stream.lent_total`).
pub fn lentBytes() u64 {
    if (host_tier) return liveRead();
    return @import("expert_stream.zig").lent_total.load(.monotonic);
}

/// Tests only: stand in for the pool `cacheBytes` reads, which GPU completions fill when no test is looking.
pub var cache_bytes_override: ?usize = null;

/// MLX's reclaimable pool plus the engine's free pool buffers: held by the process, reusable only by their owner.
pub fn cacheBytes() usize {
    if (cache_bytes_override) |bytes| return bytes;
    if (host_tier) return liveRead();
    var cache: usize = 0;
    if (comptime mlx.enable_mlx) _ = mlx.mlx_get_cache_memory(&cache);
    return cache + mlx.engine.poolFree();
}

/// The high-water since `resetPeak`: MLX's own peak, and beside it the engine's pool at its fullest, free buffers held
/// included (what Metal counts), with the mappings it wraps now. The two peaks need not have met, so the sum errs high. MLX starts its peak from zero at a reset, so
/// until it next allocates this reads below `activeBytes` by what MLX holds.
pub fn peakBytes() usize {
    if (host_tier) return liveRead();
    var peak: usize = 0;
    if (comptime mlx.enable_mlx) _ = mlx.mlx_get_peak_memory(&peak);
    return peak + mlx.engine.poolHeldPeak(.process) + mlx.engine.mappedTotal() + mlx.engine.arenaTotal();
}

pub fn resetPeak() void {
    if (host_tier) return liveRead();
    if (comptime mlx.enable_mlx) _ = mlx.mlx_reset_peak_memory();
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

/// What Metal has allocated for the process on the device, and what MLX holds of it (active and cached).
pub fn metalAllocated() struct { metal: u64, mlx: u64 } {
    if (host_tier) return liveRead();
    var active: usize = 0;
    var cache: usize = 0;
    if (comptime mlx.enable_mlx) {
        _ = mlx.mlx_get_active_memory(&active);
        _ = mlx.mlx_get_cache_memory(&cache);
    }
    return .{ .metal = @import("metal.zig").allocatedBytes(), .mlx = active + cache };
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

/// Read once on the main thread in `resolveMlxCadence`: the limit is static per device, and a
/// connection thread asking for it must not call MLX.
var working_set_at_start = std.atomic.Value(u64).init(0);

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
    const cached = working_set_at_start.load(.monotonic);
    if (cached > 0) return cached;
    if (host_tier) return liveRead();
    const max_rec = if (comptime mlx.enable_mlx) mlx.maxRecommendedWorkingSet() else @import("metal.zig").recommendedMaxWorkingSet();
    if (max_rec > 0) return @as(u64, max_rec);
    return bills_machine.getMetalBufferLimit();
}

/// Read the floor once, at startup, before MLX holds a model: the only moment the counter is
/// clean both ways: right after a load it lags low while the weights are still being wired, and
/// after an unload it lags high while freed pages unwire.
pub fn measureGpuFloor() void {
    const active = activeBytes();
    const cache = cacheBytes();
    const in_use = metrics.getGpuInUseSystemMemBytes();
    const floor = bills_machine.gpuFloorFrom(in_use, active, cache);
    bills_machine.gpu_floor_bytes.store(floor, .monotonic);
    log.info("[mem] GPU floor {d} MB (system GPU in use {d} MB, MLX active {d} MB + cache {d} MB)\n", .{
        floor >> 20,
        in_use >> 20,
        active >> 20,
        cache >> 20,
    });
}

/// Inference thread, no model resident: other processes may have released GPU memory since
/// startup. Lowers the floor, never raises it (`bills_machine.idleGpuFloor`).
pub fn refreshIdleGpuFloor() void {
    const active = activeBytes();
    const cache = cacheBytes();
    const in_use = metrics.getGpuInUseSystemMemBytes();
    const was = bills_machine.gpu_floor_bytes.load(.monotonic);
    const floor = bills_machine.idleGpuFloor(was, in_use, active, cache);
    if (floor == was) return;
    bills_machine.gpu_floor_bytes.store(floor, .monotonic);
    bills_machine.wired_floor_logged.store(false, .monotonic);
    log.info("[mem] GPU floor {d} MB (was {d} MB): system GPU in use {d} MB, MLX active {d} MB + cache {d} MB\n", .{
        floor >> 20,
        was >> 20,
        in_use >> 20,
        active >> 20,
        cache >> 20,
    });
}

/// Main thread, before other threads: resolve MLX's command-buffer cadence the way MLX does
/// and say what it is, since MLX reads the env once and reports nothing.
pub fn resolveMlxCadence() void {
    const class = device.current().class;
    var arch_buf: [64]u8 = undefined;
    const arch = device.archName(&arch_buf);
    const env_mb: ?[]const u8 = if (std.c.getenv("MLX_MAX_MB_PER_BUFFER")) |v| std.mem.span(v) else null;
    const env_ops: ?[]const u8 = if (std.c.getenv("MLX_MAX_OPS_PER_BUFFER")) |v| std.mem.span(v) else null;
    bills_machine.mlx_mb_per_buffer = bills_machine.mlxPerBufferFromEnv(env_mb, bills_machine.mlxDefaultMbPerBuffer(class));
    const ops = bills_machine.mlxPerBufferFromEnv(env_ops, bills_machine.mlxDefaultOpsPerBuffer(class));
    log.info("[mem] MLX command buffers: {d} ops / {d} MB ({s}, {s}); prefill bill +{d} MB in flight\n", .{
        ops,
        bills_machine.mlx_mb_per_buffer,
        if (env_mb != null or env_ops != null) "env" else "default",
        if (arch.len > 0) arch else "unknown arch",
        bills_machine.cadenceInflightBytes(bills_machine.mlx_mb_per_buffer) >> 20,
    });
    measureGpuFloor();
    working_set_at_start.store(getGpuWorkingSetLimit(), .monotonic);
}

/// Tracks Cooler's active free-pool cap under `-Dmlx=false` (where MLX has no `mlx_set_cache_limit` prev value).
var cooler_free_cap: u64 = std.math.maxInt(u64);

/// Impure wrapper: apply the cap to the live MLX allocator. Called ONCE from
/// `main()`, above every subcommand branch — not per serve path, because a
/// hand-rolled per-path config is exactly how `runHeadlessServe` (the mode the
/// app always launches) came to silently eat launch flags.
///
/// Never RAISES a tighter existing cap.
pub fn applyMlxCacheLimit() void {
    const cap = bills_machine.mlxCacheLimitBytes(metrics.getTotalMemBytes());
    if (cap == 0) return;
    if (comptime !mlx.enable_mlx) {
        if (cooler_free_cap < cap) {
            mlx.engine.setFreeCap(cooler_free_cap);
            return;
        }
        const prev = cooler_free_cap;
        cooler_free_cap = cap;
        mlx.engine.setFreeCap(cap);
        if (prev == std.math.maxInt(u64)) {
            log.info("[mem] Cooler buffer-pool cap {d} MB\n", .{cap >> 20});
        } else {
            log.info("[mem] Cooler buffer-pool cap {d} MB (was {d} MB)\n", .{ cap >> 20, prev >> 20 });
        }
        return;
    }
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(cap));
    if (prev < cap) {
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, prev);
        mlx.engine.setFreeCap(prev);
        return;
    }
    mlx.engine.setFreeCap(cap);
    log.info("[mem] MLX buffer-pool cap {d} MB (was {d} MB)\n", .{ cap >> 20, prev >> 20 });
}

/// Lowers MLX's buffer-pool cap and the engine's free cap to a per-model ledger term; never raises the RAM-wide cap.
/// True when it lowered them: the model's arch holds them from then (`arch_serve.poolCapped`), and its unload hook gives
/// them back (`restoreMlxPool`), on a failed load as on an unload.
pub fn capMlxPool(bytes: u64) bool {
    if (comptime !mlx.enable_mlx) {
        const prev = cooler_free_cap;
        if (prev < bytes) return false;
        cooler_free_cap = bytes;
        mlx.engine.setFreeCap(bytes);
        arch_serve.poolCapped(prev);
        log.info("[mem] Cooler buffer-pool cap {d} MB from the ssd-budget ledger (was {d} MB)\n", .{ bytes >> 20, if (prev == std.math.maxInt(u64)) 0 else prev >> 20 });
        return true;
    }
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(bytes));
    if (prev < bytes) {
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, prev);
        return false;
    }
    mlx.engine.setFreeCap(bytes);
    arch_serve.poolCapped(prev);
    log.info("[mem] MLX buffer-pool cap {d} MB from the ssd-budget ledger (was {d} MB)\n", .{ bytes >> 20, prev >> 20 });
    return true;
}

/// Gives MLX's buffer pool and the engine's free buffers the process-wide cap `bytes` back.
pub fn restoreMlxPool(bytes: u64) void {
    if (comptime !mlx.enable_mlx) {
        cooler_free_cap = bytes;
        mlx.engine.setFreeCap(bytes);
        return;
    }
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(bytes));
    mlx.engine.setFreeCap(bytes);
}
