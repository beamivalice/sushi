const std = @import("std");
const builtin = @import("builtin");
const is_macos = builtin.os.tag == .macos;

// ── macOS Mach externs ──

extern "c" var mach_task_self_: u32;
extern "c" fn mach_host_self() u32;
extern "c" fn task_info(task: u32, flavor: u32, info: [*]i32, cnt: *u32) i32;
extern "c" fn host_statistics(host: u32, flavor: u32, info: [*]i32, cnt: *u32) i32;
extern "c" fn host_statistics64(host: u32, flavor: u32, info: [*]i32, cnt: *u32) i32;
extern "c" fn host_page_size(host: u32, out: *usize) i32;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;

// ── IOKit / CoreFoundation externs ──

extern "c" fn IOServiceMatching(name: [*:0]const u8) ?*anyopaque;
extern "c" fn IOServiceGetMatchingServices(port: u32, matching: ?*anyopaque, iter: *u32) i32;
extern "c" fn IOIteratorNext(iter: u32) u32;
extern "c" fn IORegistryEntryCreateCFProperty(entry: u32, key: ?*const anyopaque, alloc: ?*anyopaque, opts: u32) ?*anyopaque;
extern "c" fn IOObjectRelease(obj: u32) i32;
extern "c" fn CFGetTypeID(cf: ?*const anyopaque) usize;
extern "c" fn CFDictionaryGetTypeID() usize;
extern "c" fn CFNumberGetTypeID() usize;
extern "c" fn CFDictionaryGetValue(dict: ?*const anyopaque, key: ?*const anyopaque) ?*const anyopaque;
extern "c" fn CFStringCreateWithCString(alloc: ?*anyopaque, s: [*:0]const u8, enc: u32) ?*const anyopaque;
extern "c" fn CFNumberGetValue(num: ?*const anyopaque, typ: u32, out: *anyopaque) u8;
extern "c" fn CFRelease(cf: ?*const anyopaque) void;

// ── Mach struct layouts (extern = C ABI) ──

const TaskBasicInfo = extern struct {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time_sec: i32,
    user_time_usec: i32,
    sys_time_sec: i32,
    sys_time_usec: i32,
    policy: i32,
    suspend_count: i32,
};

/// task_vm_info truncated through phys_footprint (rev1). Field order matches
/// <mach/task_info.h> exactly; @sizeOf(TaskVmInfo)/@sizeOf(i32) == 38 ==
/// TASK_VM_INFO_REV1_COUNT, so the kernel fills through phys_footprint without
/// overrunning the buffer.
const TaskVmInfo = extern struct {
    virtual_size: u64,
    region_count: i32,
    page_size: i32,
    resident_size: u64,
    resident_size_peak: u64,
    device: u64,
    device_peak: u64,
    internal: u64,
    internal_peak: u64,
    external: u64,
    external_peak: u64,
    reusable: u64,
    reusable_peak: u64,
    purgeable_volatile_pmap: u64,
    purgeable_volatile_resident: u64,
    purgeable_volatile_virtual: u64,
    compressed: u64,
    compressed_peak: u64,
    compressed_lifetime: u64,
    phys_footprint: u64,
};

const CpuLoadInfo = extern struct {
    ticks: [4]u32, // user, system, idle, nice
};

const VmStats64 = extern struct {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
};

// ── CPU delta tracking (module-level state) ──
var prev_ticks: [4]u64 = @splat(0);

// ── Public metric helpers ──

pub fn getAppRssMb() u32 {
    var info = std.mem.zeroes(TaskBasicInfo);
    var count: u32 = @sizeOf(TaskBasicInfo) / @sizeOf(i32);
    if (task_info(mach_task_self_, 20, @ptrCast(&info), &count) != 0) return 0;
    return @intCast(info.resident_size / (1024 * 1024));
}

/// Process physical memory footprint in MB (TASK_VM_INFO flavor 22). Unlike
/// resident_size, this includes MLX's Metal/IOKit + compressed memory — the
/// only figure that reflects a loaded model's true footprint on Apple Silicon.
pub fn getAppMemFootprintMb() u32 {
    var info = std.mem.zeroes(TaskVmInfo);
    var count: u32 = @sizeOf(TaskVmInfo) / @sizeOf(i32); // 38 = TASK_VM_INFO_REV1_COUNT
    if (task_info(mach_task_self_, 22, @ptrCast(&info), &count) != 0) return 0;
    return @intCast(info.phys_footprint / (1024 * 1024));
}

/// macOS VM pressure level (`kern.memorystatus_vm_pressure_level`): 1 = normal, 2 = warning, 4 = critical.
/// Returns `synthetic = true` with level 2 (conservative) if the sysctl is unavailable or fails.
pub const VmPressureReading = struct {
    level: u32,
    synthetic: bool,
};

pub fn readVmPressure() VmPressureReading {
    var level: u32 = 0;
    var len: usize = @sizeOf(u32);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", @ptrCast(&level), &len, null, 0) != 0 or len != @sizeOf(u32)) {
        return .{ .level = 2, .synthetic = true };
    }
    return .{ .level = level, .synthetic = false };
}

fn readVmPressureLevel() u32 {
    return readVmPressure().level;
}

/// Net compressor-velocity sample over a >= 2 s window:
/// `max(0, Δtotal_uncompressed_pages_in_compressor) + Δswapouts`.
pub const CompressorVelocity = struct {
    net_pages: u64,
    delta_uncompressed_pages: u64,
    delta_swapouts: u64,
    window_ns: u64,
};

pub const CompressorTracker = struct {
    pub const min_window_ns: u64 = 2 * std.time.ns_per_s;

    initialized: bool = false,
    prev_ns: u64 = 0,
    prev_uncompressed_pages: u64 = 0,
    prev_swapouts: u64 = 0,

    /// Lazily updates the baseline on read and returns a velocity sample once at least
    /// `min_window_ns` (2 s) has elapsed since the previous baseline.
    pub fn sample(self: *CompressorTracker, now_ns: u64, uncompressed_pages: u64, swapouts: u64) ?CompressorVelocity {
        if (!self.initialized) {
            self.initialized = true;
            self.prev_ns = now_ns;
            self.prev_uncompressed_pages = uncompressed_pages;
            self.prev_swapouts = swapouts;
            return null;
        }
        const elapsed = now_ns -| self.prev_ns;
        if (elapsed < min_window_ns) return null;
        const delta_uncompressed = uncompressed_pages -| self.prev_uncompressed_pages;
        const delta_swapouts = swapouts -| self.prev_swapouts;
        self.prev_ns = now_ns;
        self.prev_uncompressed_pages = uncompressed_pages;
        self.prev_swapouts = swapouts;
        return .{
            .net_pages = delta_uncompressed +| delta_swapouts,
            .delta_uncompressed_pages = delta_uncompressed,
            .delta_swapouts = delta_swapouts,
            .window_ns = elapsed,
        };
    }
};

var compressor_tracker_mu: std.atomic.Mutex = .unlocked;
var compressor_tracker: CompressorTracker = .{};

/// Reads current `VmStats64` and lazily computes a 2 s net compressor-velocity sample.
/// Returns `null` on query failure, first call, or within the 2 s window.
pub fn sampleCompressorVelocity(now_ns: u64) ?CompressorVelocity {
    var vm = std.mem.zeroes(VmStats64);
    var count: u32 = @sizeOf(VmStats64) / @sizeOf(i32);
    if (host_statistics64(mach_host_self(), 4, @ptrCast(&vm), &count) != 0) return null;
    while (!compressor_tracker_mu.tryLock()) std.atomic.spinLoopHint();
    defer compressor_tracker_mu.unlock();
    return compressor_tracker.sample(now_ns, vm.total_uncompressed_pages_in_compressor, vm.swapouts);
}

/// Bytes the OS will grant a new wiring:
///   - `base`: free (less speculative, which `external` carries back), file-backed, and purgeable pages
///     (volatile anonymous memory the OS drops on demand), capped by `outside = total_mem - (wired + compressor)`.
///   - Under normal macOS VM pressure (`vm_pressure == 1`), XNU's VM compressor (~2.5-3x ratio) reclaims
///     unwired anonymous app memory (`outside - reclaimable`), so we credit 70% of it up to `outside - os_reserve`
///     (`os_reserve = clamp(total_mem / 16, 2 GiB, 6 GiB)`), floored at `base` so clean/idle boxes lose 0 bytes.
///   - Under Warning/Critical pressure (`vm_pressure != 1`), falls back to strict `base`.
/// Mach's page classes overlap: a resident model's GPU-wired pages sit in `wired` AND in the anonymous set,
/// so subtracting `wired + compressor + internal` charges them twice; `outside` avoids that double-count.
/// 0 on a failed query.
fn computeAvailableBytes(total_mem: u64, free_pages: u64, speculative_pages: u64, external_pages: u64, wire_pages: u64, compressor_pages: u64, purgeable_pages: u64, page: u64, vm_pressure: u32) u64 {
    if (total_mem == 0) return 0;
    const reclaimable: u64 = ((free_pages -| speculative_pages) +| external_pages +| purgeable_pages) *| page;
    const outside: u64 = total_mem -| (wire_pages +| compressor_pages) *| page;
    const base: u64 = @min(reclaimable, outside);
    if (vm_pressure != 1) return base;
    const gib: u64 = 1024 * 1024 * 1024;
    const os_reserve: u64 = @min(6 * gib, @max(2 * gib, total_mem / 16));
    const cap: u64 = outside -| os_reserve;
    const unwired_anon: u64 = outside -| reclaimable;
    const compressible: u64 = reclaimable +| (unwired_anon / 10) *| 7 +| (unwired_anon % 10) * 7 / 10;
    return @max(base, @min(compressible, cap));
}

extern "c" fn os_proc_available_memory() usize;

/// Per-process memory headroom before jetsam (iOS only — the entitlement-
/// aware figure that actually governs whether a big allocation survives).
/// Returns 0 on macOS, where the concept doesn't apply; the symbol is only
/// referenced on iOS builds so macOS links are unaffected.
pub fn getProcAvailableMemBytes() u64 {
    if (comptime builtin.os.tag != .ios) return 0;
    return @intCast(os_proc_available_memory());
}

/// Test seam: the RAM `getTotalMemBytes` reads, for a machine of another size.
pub var total_mem_override: ?u64 = null;

var cached_total_mem = std.atomic.Value(u64).init(0);
var cached_page_size = std.atomic.Value(usize).init(0);

fn totalMemBytesRaw() u64 {
    const cached = cached_total_mem.load(.monotonic);
    if (cached != 0) return cached;
    var total_mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname("hw.memsize", @ptrCast(&total_mem), &len, null, 0) != 0) return 0;
    if (total_mem != 0) cached_total_mem.store(total_mem, .monotonic);
    return total_mem;
}

fn hostPageSize() usize {
    const cached = cached_page_size.load(.monotonic);
    if (cached != 0) return cached;
    var page: usize = 0;
    if (host_page_size(mach_host_self(), &page) != 0) return 0;
    if (page != 0) cached_page_size.store(page, .monotonic);
    return page;
}

/// Total physical RAM (hw.memsize; works on macOS and iOS). 0 on failure.
pub fn getTotalMemBytes() u64 {
    if (total_mem_override) |bytes| return bytes;
    return totalMemBytesRaw();
}

/// Bytes the kernel holds wired right now (Metal's resident buffers among them). 0 on failure.
pub fn getWiredMemBytes() u64 {
    const page = hostPageSize();
    if (page == 0) return 0;
    var vm = std.mem.zeroes(VmStats64);
    var count: u32 = @sizeOf(VmStats64) / @sizeOf(i32);
    if (host_statistics64(mach_host_self(), 4, @ptrCast(&vm), &count) != 0) return 0;
    return @as(u64, vm.wire_count) * page;
}

/// Test seam: the reclaimable bytes `getAvailableMemBytes` reads, in place of the machine's, which other processes move
/// between two reads.
pub var available_mem_override: ?u64 = null;

pub fn getAvailableMemBytes() u64 {
    if (available_mem_override) |bytes| return bytes;
    const total_mem = totalMemBytesRaw();
    if (total_mem == 0) return 0;

    const page = hostPageSize();
    if (page == 0) return 0;

    var vm = std.mem.zeroes(VmStats64);
    var count: u32 = @sizeOf(VmStats64) / @sizeOf(i32);
    if (host_statistics64(mach_host_self(), 4, @ptrCast(&vm), &count) != 0) return 0;

    return computeAvailableBytes(total_mem, vm.free_count, vm.speculative_count, vm.external_page_count, vm.wire_count, vm.compressor_page_count, vm.purgeable_count, page, readVmPressureLevel());
}

test "computeAvailableBytes sums the reclaimable classes, capped by wired headroom" {
    const GB: u64 = 1024 * 1024 * 1024;
    const page: u64 = 16384;
    const ppg: u64 = GB / page; // pages per GB

    // Under VM warning pressure (level 2), only strictly reclaimable classes count (no compressible anonymous credit).
    // free_count already contains the speculative pages, which are file-backed inside external.
    try std.testing.expectEqual(@as(u64, 32 * GB), computeAvailableBytes(128 * GB, 8 * ppg, 2 * ppg, 26 * ppg, 83 * ppg, ppg, 0, page, 2));

    // The cap: wired + compressor bound the figure.
    try std.testing.expectEqual(@as(u64, 6 * GB), computeAvailableBytes(16 * GB, 6 * ppg, 0, 6 * ppg, 9 * ppg, ppg, 0, page, 2));

    // Under pressure, a 7 GB model resident in the anonymous set consumed the free and file pages of a 16 GB
    // box (9 GB anonymous, 3 wired, 1 compressed), so a second 7 GB load is still refused.
    try std.testing.expectEqual(@as(u64, 3 * GB), computeAvailableBytes(16 * GB, 2 * ppg, 0, 1 * ppg, 3 * ppg, 1 * ppg, 0, page, 2));

    // Disagreeing counters never underflow; a failed query or a box with no headroom reports 0.
    try std.testing.expectEqual(@as(u64, 4 * GB), computeAvailableBytes(16 * GB, ppg, 5 * ppg, 4 * ppg, 0, 0, 0, page, 2));
    try std.testing.expectEqual(@as(u64, 0), computeAvailableBytes(0, 1, 1, 1, 1, 1, 0, page, 1));
    try std.testing.expectEqual(@as(u64, 0), computeAvailableBytes(16 * GB, 6 * ppg, 0, 6 * ppg, 16 * ppg, 0, 0, page, 1));
}

test "computeAvailableBytes counts purgeable pages as reclaimable, still capped by wired headroom" {
    const GB: u64 = 1024 * 1024 * 1024;
    const page: u64 = 16384;
    const ppg: u64 = GB / page;
    try std.testing.expectEqual(@as(u64, 5 * GB), computeAvailableBytes(64 * GB, 2 * ppg, 0, 1 * ppg, 8 * ppg, ppg, 2 * ppg, page, 2));
    try std.testing.expectEqual(@as(u64, 4 * GB), computeAvailableBytes(16 * GB, 2 * ppg, 0, 1 * ppg, 12 * ppg, 0, 3 * ppg, page, 2));
}

test "computeAvailableBytes: a resident model's wired pages are not charged a second time" {
    // Counters read on a 128 GiB Mac with GLM-5.3-Flash resident (a 93 GB process). Wired,
    // anonymous, free and file-backed pages sum to 9,376,543 pages of 8,388,608: the classes overlap.
    const page: u64 = 16384;
    const free_count: u64 = 924_691; // vm_stat prints it less the 19,860 speculative pages
    const speculative: u64 = 19_860;
    const external: u64 = 356_617;
    const wired: u64 = 6_259_311;
    const compressor: u64 = 32_238;
    // What the OS grants a new wiring: the free and file-backed pages, 19.25 GiB. Charging the
    // anonymous pages (1,823,546) on top of `wired` left 4.54 GiB.
    const base = (free_count - speculative + external) * page;
    try std.testing.expectEqual(base, computeAvailableBytes(8_388_608 * page, free_count, speculative, external, wired, compressor, 0, page, 2));
    // Under normal VM pressure, compressor credit is strictly >= base and stays below outside - 6 GiB.
    const normal = computeAvailableBytes(8_388_608 * page, free_count, speculative, external, wired, compressor, 0, page, 1);
    try std.testing.expect(normal >= base);
    try std.testing.expect(normal <= (8_388_608 - wired - compressor) * page - 6 * (1024 * 1024 * 1024));
}

test "computeAvailableBytes credits 70% of compressible anonymous RAM under normal pressure, floored at base and capped by OS reserve" {
    const GB: u64 = 1024 * 1024 * 1024;
    const page: u64 = 16384;
    const ppg: u64 = GB / page;

    // 64 GB desktop: 12 wired, 2 compressed, 25 anon, 10 free, 15 external -> base 25 GB, outside 50 GB, reserve 4 GB (cap 46 GB).
    // 70% of 25 GB unwired anon = +17.5 GB -> 42.5 GB under normal pressure; falls back to 25 GB under Warn/Critical/unknown.
    const desktop64 = computeAvailableBytes(64 * GB, 10 * ppg, 0, 15 * ppg, 12 * ppg, 2 * ppg, 0, page, 1);
    try std.testing.expectEqual(42 * GB + GB / 2, desktop64);
    try std.testing.expectEqual(25 * GB, computeAvailableBytes(64 * GB, 10 * ppg, 0, 15 * ppg, 12 * ppg, 2 * ppg, 0, page, 2));
    try std.testing.expectEqual(25 * GB, computeAvailableBytes(64 * GB, 10 * ppg, 0, 15 * ppg, 12 * ppg, 2 * ppg, 0, page, 4));
    try std.testing.expectEqual(25 * GB, computeAvailableBytes(64 * GB, 10 * ppg, 0, 15 * ppg, 12 * ppg, 2 * ppg, 0, page, 0));

    // Clean idle 64 GB box (base 52 GB > cap 51 GB): floored at base, zero regression vs previous formula.
    try std.testing.expectEqual(52 * GB, computeAvailableBytes(64 * GB, 30 * ppg, 0, 22 * ppg, 8 * ppg, 1 * ppg, 0, page, 1));

    // 128 GB desktop: 5 wired, 2 compressed, 52 anon, 9 free, 60 external -> base 69 GB, outside 121 GB, reserve 6 GB (cap 115 GB).
    // 70% of 52 GB = 36.4 GB -> 105.4 GB.
    const desktop128 = computeAvailableBytes(128 * GB, 9 * ppg, 0, 60 * ppg, 5 * ppg, 2 * ppg, 0, page, 1);
    try std.testing.expectEqual(69 * GB + (52 * GB / 10) * 7 + (52 * GB % 10) * 7 / 10, desktop128);

    // 16 GB desktop: 3 wired, 1 compressed, 6 anon, 2 free, 4 external -> base 6 GB, outside 12 GB, reserve 2 GB (cap 10 GB).
    // 6 + 70% * 6 = 10.2 GB, capped by os_reserve at 10 GB.
    try std.testing.expectEqual(10 * GB, computeAvailableBytes(16 * GB, 2 * ppg, 0, 4 * ppg, 3 * ppg, 1 * ppg, 0, page, 1));
}

pub fn getSysMemPct() u32 {
    const total_mem = totalMemBytesRaw();
    if (total_mem == 0) return 0;

    const page = hostPageSize();
    if (page == 0) return 0;

    var vm = std.mem.zeroes(VmStats64);
    var count: u32 = @sizeOf(VmStats64) / @sizeOf(i32);
    if (host_statistics64(mach_host_self(), 4, @ptrCast(&vm), &count) != 0) return 0;

    const used: u64 = (@as(u64, vm.active_count) + vm.wire_count + vm.compressor_page_count) * page;
    return @intCast(used * 100 / total_mem);
}

pub fn getCpuPct() u32 {
    var info = std.mem.zeroes(CpuLoadInfo);
    var count: u32 = 4;
    if (host_statistics(mach_host_self(), 3, @ptrCast(&info), &count) != 0) return 0;

    var total: u64 = 0;
    var idle: u64 = 0;
    for (0..4) |i| {
        const cur: u64 = info.ticks[i];
        const delta = cur -| prev_ticks[i];
        total += delta;
        if (i == 2) idle = delta;
        prev_ticks[i] = cur;
    }
    if (total == 0) return 0;
    return @intCast((total - idle) * 100 / total);
}

// Cached AGXAccelerator service port and immortal CFString keys so each GPU read
// fetches only PerformanceStatistics instead of serializing the full IORegistry dictionary.
var agx_state = std.atomic.Value(u8).init(0); // 0=uninit, 1=initing, 2=ready, 3=unavailable
var agx_entry = std.atomic.Value(u32).init(0);
var agx_gpu_cores = std.atomic.Value(u32).init(0);
var agx_key_perf = std.atomic.Value(?*const anyopaque).init(null);
var agx_key_util = std.atomic.Value(?*const anyopaque).init(null);
var agx_key_in_use = std.atomic.Value(?*const anyopaque).init(null);

/// Test seam: forces `getGpuCoreCount()` to return a specific core count.
pub var gpu_core_count_override: ?u32 = null;

fn ensureAgx() u32 {
    if (comptime !is_macos) return 0;
    while (true) {
        switch (agx_state.load(.acquire)) {
            2 => return agx_entry.load(.acquire),
            3 => return 0,
            1 => std.atomic.spinLoopHint(),
            else => {
                if (agx_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) continue;
                const matching = IOServiceMatching("AGXAccelerator") orelse {
                    agx_state.store(3, .release);
                    return 0;
                };
                var iter: u32 = 0;
                if (IOServiceGetMatchingServices(0, matching, &iter) != 0) {
                    agx_state.store(3, .release);
                    return 0;
                }
                defer _ = IOObjectRelease(iter);
                const entry = IOIteratorNext(iter);
                if (entry == 0) {
                    agx_state.store(3, .release);
                    return 0;
                }
                const utf8: u32 = 0x08000100;
                const k_perf = CFStringCreateWithCString(null, "PerformanceStatistics", utf8);
                const k_util = CFStringCreateWithCString(null, "Device Utilization %", utf8);
                const k_in_use = CFStringCreateWithCString(null, "In use system memory", utf8);
                if (k_perf == null or k_util == null or k_in_use == null) {
                    if (k_perf) |p| CFRelease(p);
                    if (k_util) |p| CFRelease(p);
                    if (k_in_use) |p| CFRelease(p);
                    _ = IOObjectRelease(entry);
                    agx_state.store(3, .release);
                    return 0;
                }
                agx_key_perf.store(k_perf, .release);
                agx_key_util.store(k_util, .release);
                agx_key_in_use.store(k_in_use, .release);
                if (CFStringCreateWithCString(null, "gpu-core-count", utf8)) |k_cores| {
                    defer CFRelease(k_cores);
                    if (IORegistryEntryCreateCFProperty(entry, k_cores, null, 0)) |prop| {
                        defer CFRelease(prop);
                        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                            var cores_i64: i64 = 0;
                            if (CFNumberGetValue(prop, 4, @ptrCast(&cores_i64)) != 0 and cores_i64 > 0 and cores_i64 <= 4096) {
                                agx_gpu_cores.store(@intCast(cores_i64), .release);
                            }
                        }
                    }
                }
                agx_entry.store(entry, .release);
                agx_state.store(2, .release);
                return entry;
            },
        }
    }
}

fn readAgxPerfStat(key: *const std.atomic.Value(?*const anyopaque)) ?i64 {
    if (comptime !is_macos) return null;
    const entry = ensureAgx();
    if (entry == 0) return null;
    const perf_key = agx_key_perf.load(.acquire) orelse return null;
    const stat_key = key.load(.acquire) orelse return null;

    const perf = IORegistryEntryCreateCFProperty(entry, perf_key, null, 0) orelse return null;
    defer CFRelease(perf);
    if (CFGetTypeID(perf) != CFDictionaryGetTypeID()) return null;
    const num = CFDictionaryGetValue(perf, stat_key) orelse return null;
    if (CFGetTypeID(num) != CFNumberGetTypeID()) return null;

    var value: i64 = 0;
    if (CFNumberGetValue(num, 4, @ptrCast(&value)) == 0) return null;
    return value;
}

pub fn getGpuPct() u32 {
    // IOKit's IOServiceMatching/AGXAccelerator path is macOS-only; the symbols
    // aren't in the public iOS SDK (and apps are sandboxed from the GPU service
    // registry anyway). On iOS we report 0 — the value is only a log-line stat.
    const value = readAgxPerfStat(&agx_key_util) orelse return 0;
    return if (value >= 0 and value <= 100) @intCast(value) else 0;
}

/// System-wide GPU memory in use (`AGXAccelerator` "In use system memory"): every process's
/// Metal allocations plus the driver's, the quantity `iogpu.wired_limit_mb` is enforced on.
/// 0 when IOKit is unavailable.
pub fn getGpuInUseSystemMemBytes() u64 {
    const value = readAgxPerfStat(&agx_key_in_use) orelse return 0;
    return if (value > 0) @intCast(value) else 0;
}

/// Physical Apple Silicon GPU core count from `AGXAccelerator` (`gpu-core-count`), cached once on first
/// query. Returns 0 when unavailable (e.g. non-macOS or unsupported driver).
pub fn getGpuCoreCount() u32 {
    if (gpu_core_count_override) |forced| return forced;
    if (comptime !is_macos) return 0;
    _ = ensureAgx();
    return agx_gpu_cores.load(.acquire);
}

test "getAppMemFootprintMb returns a plausible nonzero footprint" {
    const fp = getAppMemFootprintMb();
    // The test process itself footprints several MB; a wrong flavor/offset
    // would yield 0 or absurd garbage.
    try std.testing.expect(fp > 0);
    try std.testing.expect(fp < 1024 * 1024); // < 1 TB sanity bound
}

test "cached AGX property reads and total_mem_override remain valid across repeated calls" {
    const prev = total_mem_override;
    defer total_mem_override = prev;
    total_mem_override = null;
    const real_mem = getTotalMemBytes();
    try std.testing.expect(real_mem > 0);
    total_mem_override = 16 * 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024 * 1024), getTotalMemBytes());
    total_mem_override = null;
    try std.testing.expectEqual(real_mem, getTotalMemBytes());

    if (comptime is_macos) {
        const cores = getGpuCoreCount();
        try std.testing.expect(cores <= 1024);
        const prev_cores = gpu_core_count_override;
        defer gpu_core_count_override = prev_cores;
        gpu_core_count_override = 40;
        try std.testing.expectEqual(@as(u32, 40), getGpuCoreCount());
        gpu_core_count_override = null;
        try std.testing.expectEqual(cores, getGpuCoreCount());
        for (0..4) |_| {
            try std.testing.expect(getGpuPct() <= 100);
            try std.testing.expect(getGpuInUseSystemMemBytes() <= real_mem);
        }
    }
}

test "CompressorTracker computes 2s net compressor velocity with saturating deltas" {
    const t = std.testing;
    var tr: CompressorTracker = .{};

    // First sample seeds baseline without emitting a startup spike.
    try t.expectEqual(@as(?CompressorVelocity, null), tr.sample(10 * std.time.ns_per_s, 1000, 50));

    // Inside the 2s window, baseline holds and returns null.
    try t.expectEqual(@as(?CompressorVelocity, null), tr.sample(11 * std.time.ns_per_s, 1200, 55));

    // At 2s, delta counts both compressor growth and swapouts.
    const s1 = tr.sample(12 * std.time.ns_per_s, 1500, 62).?;
    try t.expectEqual(@as(u64, 500), s1.delta_uncompressed_pages);
    try t.expectEqual(@as(u64, 12), s1.delta_swapouts);
    try t.expectEqual(@as(u64, 512), s1.net_pages);
    try t.expectEqual(@as(u64, 2 * std.time.ns_per_s), s1.window_ns);

    // Compressor shrinkage saturates to 0 while active swapouts still register.
    const s2 = tr.sample(15 * std.time.ns_per_s, 900, 70).?;
    try t.expectEqual(@as(u64, 0), s2.delta_uncompressed_pages);
    try t.expectEqual(@as(u64, 8), s2.delta_swapouts);
    try t.expectEqual(@as(u64, 8), s2.net_pages);

    // Counter reset/wrap saturates cleanly without underflow.
    const s3 = tr.sample(17 * std.time.ns_per_s, 10, 1).?;
    try t.expectEqual(@as(u64, 0), s3.net_pages);
}
