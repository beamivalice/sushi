//! Machine limits, declared wired ceiling, GPU floor, command-buffer cadence, raw/fit memory readings,
//! promised active bytes, available bytes, and settle waits (MLX-free, host tier).
const std = @import("std");
const sushi_exl3 = @import("sushi_exl3");
const device = sushi_exl3.device;
const model_mod = @import("model.zig");
const log = @import("log.zig");
const model_settings = @import("model_settings.zig");
const metrics = @import("status.zig");
const testing = std.testing;
const gpu_mem = @import("gpu_mem.zig");
const ledger_mod = @import("ledger.zig");
const launch_state = @import("server_state.zig");

/// PURE (unit-testable): the real ceiling a NEW MLX allocation must fit under.
///
/// `working_set_limit` (Metal's `max_recommended_working_set_size`) is a STATIC
/// device maximum — it assumes the whole GPU working set is MLX's to claim and
/// is BLIND to memory held by anything else on the machine. `mlx_footprint`
/// (MLX active + reclaimable cache) + `free_system` (physically free RAM) is
/// what MLX can actually reach RIGHT NOW; when another process holds a big
/// chunk of unified memory the second term binds and the ceiling collapses.
///
/// #64 (2026-07): a Claude Code session on a 128 GB Mac ran a docker-compose
/// stack (firecrawl/rabbitmq/postgres/playwright) holding tens of GB. The guard
/// budgeted against the static 115 GB max, admitted a 90 K-token MoE prefill,
/// and Metal threw `Insufficient Memory` from the command-buffer completion
/// handler — an UNCATCHABLE async C++ throw that terminates the process.
/// Capping by real free RAM makes the two prefill guards
/// reject/clamp before that allocation is ever submitted.
/// With no wired limit declared there is no user contract to respect, so free RAM bounds the ceiling (the #64 guard).
/// When `free_system == 0` (OS query failed / unread), falls back to `working_set_limit` (matching `sushiAvailable`).
pub fn physicalMemoryCeiling(working_set_limit: u64, mlx_footprint: u64, free_system: u64) u64 {
    if (free_system == 0) return working_set_limit;
    return @min(working_set_limit, mlx_footprint +| free_system);
}

/// PURE: the ceiling a declared `iogpu.wired_limit_mb` (`wired_limit`; null when none is declared) sets: the limit, at
/// most the RAM, less `margin`, what stays unplanned under it (other processes' wired GPU memory, the allocator cache and
/// the estimator's slack; past the limit Metal returns zeros). Any declared value is the user's, whatever its size.
pub fn wiredLimitFloor(wired_limit: ?u64, total_ram: u64, margin: u64) ?u64 {
    const limit = wired_limit orelse return null;
    return (if (total_ram > 0) @min(limit, total_ram) else limit) -| margin;
}

const wired_margin_refusal_fmt = "iogpu.wired_limit_mb={d} leaves the GPU no memory: {s} keeps {d} MB unplanned under it (--wired-margin-gib {d} GiB, GPU memory other processes hold {d} MB), at or past the limit or the {d} MB of RAM; lower the margin or raise the limit";

/// The longest `wiredMarginRefusal` text: its format at every number's widest and the longest `unplannedName`.
pub const WIRED_MARGIN_REFUSAL_MAX = blk: {
    const w = std.math.maxInt(u64);
    var name: []const u8 = "";
    for (Ceiling.unplanned_names) |n| if (n.len > name.len) {
        name = n;
    };
    break :blk std.fmt.count(wired_margin_refusal_fmt, .{ w, name, w, w, w, w });
};

/// The refusal of a declared ceiling the unplanned bytes leave nothing of (`--wired-margin-gib`, the GPU memory other
/// processes hold, or the 512 MB slack, at or past the limit or the RAM); null when it has room.
pub fn wiredMarginRefusal(buf: *[WIRED_MARGIN_REFUSAL_MAX]u8, c: Ceiling) ?[]const u8 {
    const declared = c.declared orelse return null;
    if (c.floor().? > 0) return null;
    return std.fmt.bufPrint(buf, wired_margin_refusal_fmt, .{
        declared >> 20, c.unplannedName(), c.unplanned >> 20, c.margin >> 30, c.gpu_floor >> 20, c.total_ram >> 20,
    }) catch unreachable;
}

pub fn parseWiredMarginGib(raw: []const u8) error{InvalidWiredMargin}!u64 {
    const n = @import("flag_value.zig").parseDigits(u32, raw) orelse return error.InvalidWiredMargin;
    if (n < model_settings.wired_margin_gib_min or n > model_settings.wired_margin_gib_max) return error.InvalidWiredMargin;
    return @as(u64, n) << 30;
}

/// GPU memory the wired limit counts that MLX does not own: other processes' Metal allocations
/// (WindowServer, every app with a layer) and the driver's. `AGXAccelerator` "In use system
/// memory" is system-wide, so this is that counter less MLX's active + cache, read once at
/// startup before MLX holds a model (`measureGpuFloor`), and lowered at a load with no model
/// resident (`refreshIdleGpuFloor`). A command buffer fails once MLX's peak
/// passes the wired limit less this floor; above it the counter is elastic.
pub var gpu_floor_bytes = std.atomic.Value(u64).init(0);

/// What the bill may still be wrong by once the floor is planned, including sushi's own non-MLX
/// Metal objects that arrive after the startup reading.
pub const GPU_FLOOR_SLACK_BYTES: u64 = 512 << 20;

/// PURE: what stays unplanned under a declared wired limit: the operator's margin, or the
/// measured floor plus the bill's slack when that is larger. The slack stays with a floor of 0
/// (no reading yet), so a margin of 0 never plans to the limit itself.
pub fn wiredUnplannedBytes(margin: u64, gpu_floor: u64) u64 {
    return @max(margin, gpu_floor +| GPU_FLOOR_SLACK_BYTES);
}

/// PURE: the floor from one idle reading; 0 when IOKit gave nothing.
pub fn gpuFloorFrom(in_use_system: u64, mlx_active: u64, mlx_cache: u64) u64 {
    if (in_use_system == 0) return 0;
    return in_use_system -| (mlx_active +| mlx_cache);
}

/// PURE: the stored floor after a reading with no model resident. It only lowers: a reading just
/// after an unload runs high while freed pages unwire, and a higher floor would make contexts
/// differ from boot to boot.
pub fn idleGpuFloor(stored: u64, in_use_system: u64, mlx_active: u64, mlx_cache: u64) u64 {
    if (in_use_system == 0) return stored;
    return @min(stored, gpuFloorFrom(in_use_system, mlx_active, mlx_cache));
}

/// The MB-per-buffer the prefill terms were measured at (`prefillStreamBytesPerToken` on an
/// M4 Max, MLX's Max/Ultra default). MLX commits a command buffer once its distinct inputs pass
/// `MLX_MAX_MB_PER_BUFFER`, and every op's inputs live until its buffer completes, up to 10
/// buffers in flight (`mlx/backend/metal/eval.cpp`, `MAX_ACTIVE_TASKS`).
pub const BILL_FIT_MB_PER_BUFFER: u64 = 50;

/// MLX's per-buffer defaults by architecture suffix (`mlx/backend/metal/device.cpp`).
pub fn mlxDefaultMbPerBuffer(class: device.Class) u64 {
    return switch (class) {
        .s, .d => 50,
        else => 40,
    };
}

pub fn mlxDefaultOpsPerBuffer(class: device.Class) u64 {
    return switch (class) {
        .p => 20,
        .s, .d => 50,
        else => 40,
    };
}

/// PURE: MLX's reading of its env override (a positive integer replaces the default).
pub fn mlxPerBufferFromEnv(raw: ?[]const u8, default: u64) u64 {
    const s = raw orelse return default;
    const n = std.fmt.parseInt(u64, std.mem.trim(u8, s, " \t"), 10) catch return default;
    return if (n > 0) n else default;
}

/// PURE: prefill bytes the command-buffer cadence keeps alive beyond what the bill's fitted
/// terms already hold; ops per buffer does not move the peak. A narrower cap is not credited.
pub fn cadenceInflightBytes(mb_per_buffer: u64) u64 {
    return (mb_per_buffer -| BILL_FIT_MB_PER_BUFFER) *| (1 << 20) *| 9 / 8;
}

/// The effective `MLX_MAX_MB_PER_BUFFER`, resolved once at startup.
pub var mlx_mb_per_buffer: u64 = BILL_FIT_MB_PER_BUFFER;

/// PURE: the ceiling with the wired-limit floor applied. No floor (null) returns
/// `physicalMemoryCeiling` byte for byte. A declared limit IS the ceiling, its margin included:
/// the working-set term is the limit itself, so on a quiet box it would plan into the margin.
pub fn gpuCeilingWithWiredFloor(
    working_set_limit: u64,
    mlx_footprint: u64,
    free_system: u64,
    wired_floor: ?u64,
) u64 {
    if (wired_floor) |f| return f;
    return physicalMemoryCeiling(working_set_limit, mlx_footprint, free_system);
}

/// Test seam: `iogpu.wired_limit_mb` in MB; `null` reads the machine.
pub var wired_limit_mb_override: ?u64 = null;

var wired_limit_bytes_cached: u64 = 0;

var wired_limit_read: bool = false;

/// `iogpu.wired_limit_mb` in bytes, read ONCE per process: re-reading it per admission would
/// let the ceiling move under a live request. 0 when the OID is absent. Read through `ceilingNow`.
fn wiredLimitBytes() u64 {
    if (wired_limit_mb_override) |mb| return mb *| (1024 * 1024);
    if (wired_limit_read) return wired_limit_bytes_cached;
    var v: u32 = 0;
    var len: usize = @sizeOf(u32);
    wired_limit_bytes_cached = if (sysctlbyname("iogpu.wired_limit_mb", @ptrCast(&v), &len, null, 0) == 0)
        @as(u64, v) * 1024 * 1024
    else
        0;
    wired_limit_read = true;
    return wired_limit_bytes_cached;
}

/// `iogpu.wired_limit_mb` as declared, in bytes; null when it is unset (the sysctl reads 0). Read through `ceilingNow`.
fn declaredWiredLimit() ?u64 {
    const bytes = wiredLimitBytes();
    return if (bytes > 0) bytes else null;
}

/// The GPU ceiling of every load, one value per reading (#110).
/// The only public source of the declared limit, the margin and the working set: their raw readers are private to it.
pub const Ceiling = struct {
    /// `iogpu.wired_limit_mb` as declared; null when it is unset.
    declared: ?u64 = null,
    total_ram: u64 = 0,
    /// `--wired-margin-gib`, read once for the whole value.
    margin: u64 = 0,
    /// The GPU memory other processes held at startup (`gpu_floor_bytes`).
    gpu_floor: u64 = 0,
    /// What stays unplanned under a declared limit (`wiredUnplannedBytes` of the margin and the GPU floor).
    unplanned: u64 = 0,
    /// Metal's recommended working set.
    working_set: u64 = 0,

    /// The declared limit, at most the RAM; null when none is declared.
    pub fn limit(c: Ceiling) ?u64 {
        const d = c.declared orelse return null;
        return if (c.total_ram > 0) @min(d, c.total_ram) else d;
    }

    /// The plan's ceiling under a declared limit (`wiredLimitFloor`); null when none is declared.
    pub fn floor(c: Ceiling) ?u64 {
        return wiredLimitFloor(c.declared, c.total_ram, c.unplanned);
    }

    /// What sets the unplanned bytes, for a text that names it.
    pub const unplanned_names = [_][]const u8{ "--wired-margin-gib", "the 512 MB slack", "the GPU memory other processes hold, plus 512 MB," };

    pub fn unplannedName(c: Ceiling) []const u8 {
        if (c.unplanned <= c.margin) return unplanned_names[0];
        return if (c.gpu_floor == 0) unplanned_names[1] else unplanned_names[2];
    }

    /// What a live check reads: a declared limit's floor, else the working set capped at MLX's `footprint` plus the
    /// `free` RAM (`physicalMemoryCeiling`).
    pub fn runtime(c: Ceiling, footprint: u64, free: u64) u64 {
        return gpuCeilingWithWiredFloor(c.working_set, footprint, free, c.floor());
    }

    /// Like `runtime`, taking an optional free-RAM reading so a known exhausted `0` (e.g. `os_free` saturated to 0
    /// after subtracting unseen ledger reservations) still caps the ceiling at `footprint`, while an unread `null`
    /// falls back to `working_set` (matching `sushiAvailableWithFree`).
    pub fn runtimeWithFree(c: Ceiling, footprint: u64, free: ?u64) u64 {
        if (c.floor()) |f| return f;
        const f = free orelse return c.working_set;
        return @min(c.working_set, footprint +| f);
    }

    /// What a load-time budget plans against (the hot cache, the SSD-first allowance): a declared limit's floor, else
    /// the working set, never the free RAM of the moment, so a budget is the same boot to boot.
    pub fn planning(c: Ceiling) u64 {
        return c.floor() orelse c.working_set;
    }
};

/// The ceiling at this reading; the first reading under a declared limit logs it.
pub fn ceilingNow() Ceiling {
    const margin = launch_state.wiredMarginBytes();
    const gpu_floor = gpu_floor_bytes.load(.monotonic);
    const c: Ceiling = .{
        .declared = declaredWiredLimit(),
        .total_ram = metrics.getTotalMemBytes(),
        .margin = margin,
        .gpu_floor = gpu_floor,
        .unplanned = wiredUnplannedBytes(margin, gpu_floor),
        .working_set = staticGpuMemoryCeiling(),
    };
    if (c.floor()) |f| if (wired_floor_logged.cmpxchgStrong(false, true, .monotonic, .monotonic) == null) {
        log.info("[mem] ceiling {d} MB from iogpu.wired_limit_mb={d} (working set {d} MB, margin {d} MB, GPU floor {d} MB, unplanned {d} MB)\n", .{
            f >> 20,
            c.declared.? >> 20,
            c.working_set >> 20,
            c.margin >> 20,
            c.gpu_floor >> 20,
            c.unplanned >> 20,
        });
    };
    return c;
}

/// The ceiling for a static-bill load (resolves via `staticWiredMarginBytes`, matching `ceilingNow()`'s 0 GiB auto default).
pub fn ceilingNowStatic() Ceiling {
    var c = ceilingNow();
    c.margin = launch_state.staticWiredMarginBytes();
    c.unplanned = wiredUnplannedBytes(c.margin, c.gpu_floor);
    return c;
}

/// PURE: assemble a `Ceiling` from explicit machine parameters (used by offline tools such as `sushi memory-bill`
/// and unit tests without touching MLX or live GPU counters).
pub fn ceilingOffline(declared: ?u64, total_ram: u64, working_set: u64, margin: u64, gpu_floor: u64) Ceiling {
    return .{
        .declared = declared,
        .total_ram = total_ram,
        .margin = margin,
        .gpu_floor = gpu_floor,
        .unplanned = wiredUnplannedBytes(margin, gpu_floor),
        .working_set = working_set,
    };
}

/// Conservative static-bill Metal margin (256 MiB): retained for unmeasured GPU generations/classes,
/// untested future chips, and `<= 32 GiB` Macs (so 32 GB M1 headroom is never weakened).
pub const DEFAULT_BILL_MARGIN_BYTES: u64 = 256 << 20;

/// S6-measured Metal driver/command-buffer margin for generation-17 Max/Ultra (`applegpu_g17s` / `applegpu_g17d`)
/// with `> 32 GiB` unified memory (128 MiB):
/// - M5 Ultra (`applegpu_g17d`, 64-core / 256 GB) probe: 0 KB `MTLDevice.currentAllocatedSize` overhead across
///   2,048 untracked shared buffers; ~31.5 MiB one-time queue/Metal init footprint; 2.2 MiB peak / 3.5 MiB retained
///   at `execution_pass_bounds.passes = 16` (512 dispatches/pass) and 42.9 MiB peak / 64.1 MiB retained at the hard
///   ceiling `max_flying_cb = 254` (130,048 queued dispatches).
/// - M5 Max (`applegpu_g17s`) D109 real-pack matrix (101 request ends): 1–3 MiB rest delta.
/// 128 MiB holds >2x the worst-case 254-CB burst and >35x the steady-state 16-CB bound.
pub const MEASURED_G17_BILL_MARGIN_BYTES: u64 = 128 << 20;

/// RAM ceiling at or below which `billMarginFor` always keeps `DEFAULT_BILL_MARGIN_BYTES` (256 MiB).
pub const TIGHT_RAM_FLOOR_BYTES: u64 = 32 << 30;

pub const BillMarginSource = enum {
    measured_g17d,
    measured_g17s,
    conservative_tight_ram,
    conservative_unmeasured,
    override,

    pub fn label(self: BillMarginSource) []const u8 {
        return switch (self) {
            .measured_g17d => "S6 measured applegpu_g17d",
            .measured_g17s => "S6 measured applegpu_g17s",
            .conservative_tight_ram => "conservative <=32 GiB RAM",
            .conservative_unmeasured => "conservative default",
            .override => "override",
        };
    }
};

pub const BillMargin = struct {
    bytes: u64,
    source: BillMarginSource,
};

/// PURE (unit-testable): S6 per-GPU static-bill margin for `profile` on a machine with `total_ram` bytes.
/// Unmeasured generations, base/mobile classes, untested future chips, and `<= 32 GiB` Macs keep 256 MiB.
pub fn billMarginFor(profile: device.Profile, total_ram: u64) BillMargin {
    if (total_ram == 0) {
        return .{ .bytes = DEFAULT_BILL_MARGIN_BYTES, .source = .conservative_unmeasured };
    }
    if (total_ram <= TIGHT_RAM_FLOOR_BYTES) {
        return .{ .bytes = DEFAULT_BILL_MARGIN_BYTES, .source = .conservative_tight_ram };
    }
    if (profile.generation == 17 and !profile.untested()) {
        return switch (profile.class) {
            .d => .{ .bytes = MEASURED_G17_BILL_MARGIN_BYTES, .source = .measured_g17d },
            .s => .{ .bytes = MEASURED_G17_BILL_MARGIN_BYTES, .source = .measured_g17s },
            else => .{ .bytes = DEFAULT_BILL_MARGIN_BYTES, .source = .conservative_unmeasured },
        };
    }
    return .{ .bytes = DEFAULT_BILL_MARGIN_BYTES, .source = .conservative_unmeasured };
}

pub fn billMarginBytesFor(profile: device.Profile, total_ram: u64) u64 {
    return billMarginFor(profile, total_ram).bytes;
}

/// Test seam: override `billMarginNow()` / `billMarginBytes()`; `null` uses the host GPU profile and RAM.
pub var bill_margin_override: ?u64 = null;

/// Current host's S6 static-bill margin and its provenance (MLX-free, host-tier safe).
pub fn billMarginNow() BillMargin {
    if (bill_margin_override) |v| return .{ .bytes = v, .source = .override };
    return billMarginFor(device.current(), metrics.getTotalMemBytes());
}

/// Current host's S6 static-bill margin in bytes (`billMarginNow().bytes`).
pub fn billMarginBytes() u64 {
    return billMarginNow().bytes;
}

/// Bytes MLX wires beside the owned weights and slabs: the decode buffer pool (`dsv41_pool_bytes`), the one
/// ledger term the owned-bytes count lacks.
pub const USER_WIRE_MARGIN_BYTES: u64 = 1 << 30;

/// RAM a suggested user-wire limit leaves to the rest of the system.
const USER_WIRE_RAM_FLOOR_BYTES: u64 = 12_000_000_000;

/// PURE: the one-line warning for a load whose wired bytes pass macOS's user-wire cap, else null.
/// The one way sushi tells a user to raise the GPU limit: the two user-wire limits move with it, or the lower of them
/// binds and prefill slows. `iogpu.wired_limit_mb` counts MiB, so the user-wire limits get `mb` MiB in bytes.
pub fn wireLimitsCommand(buf: []u8, mb: u64) []const u8 {
    const bytes = mb *| (1 << 20);
    return std.fmt.bufPrint(buf, "sudo sysctl iogpu.wired_limit_mb={d} vm.global_user_wire_limit={d} vm.user_wire_limit={d}", .{ mb, bytes, bytes }) catch "";
}

/// The three limits `wireLimitsCommand` sets, as the sysctls read now (0 = unreadable, or the GPU limit undeclared).
pub const WireLimits = struct { iogpu_mb: u64 = 0, global_user_bytes: u64 = 0, user_bytes: u64 = 0 };

/// Read fresh on every call, unlike `wiredLimitBytes`: the model page shows a limit raised since sushi started.
pub fn wireLimitsNow() WireLimits {
    var mb: u32 = 0;
    var len: usize = @sizeOf(u32);
    return .{
        .iogpu_mb = if (sysctlbyname("iogpu.wired_limit_mb", @ptrCast(&mb), &len, null, 0) == 0) mb else 0,
        .global_user_bytes = readSysctlU64("vm.global_user_wire_limit"),
        .user_bytes = readSysctlU64("vm.user_wire_limit"),
    };
}

/// PURE: the standard `iogpu.wired_limit_mb` the model page offers: all of `total_ram` but 4 GiB for macOS and
/// other apps. 0 when the RAM is unknown.
pub fn standardWiredLimitMb(total_ram: u64) u64 {
    return if (total_ram == 0) 0 else (total_ram >> 20) -| 4096;
}

/// The GPU limit, in MB, that holds `bytes`: rounded up to 100 so the command reads cleanly.
pub fn wireLimitMbFor(bytes: u64) u64 {
    const step: u64 = 100 << 20;
    return (bytes +| (step - 1)) / step * 100;
}

/// The `iogpu.wired_limit_mb` (MB) that holds `needed` beside `beside`, or null past what this Mac may wire (its RAM
/// less `USER_WIRE_RAM_FLOOR_BYTES`; `total_ram` 0 is unread). Every sysctl a refusal or warning suggests comes from it.
pub fn wiredLimitMbThatFits(needed: u64, beside: u64, total_ram: u64) ?u64 {
    const mb = wireLimitMbFor(needed +| beside);
    if (total_ram > 0 and mb << 20 > total_ram -| USER_WIRE_RAM_FLOOR_BYTES) return null;
    return mb;
}

pub fn readSysctlU64(name: [*:0]const u8) u64 {
    var v: u64 = 0;
    var len: usize = @sizeOf(u64);
    return if (sysctlbyname(name, @ptrCast(&v), &len, null, 0) == 0 and len == @sizeOf(u64)) v else 0;
}

/// What bounds a default budget: the residency limit and the user-wire cap, each with the bytes kept unplanned under it.
pub const BudgetLimits = struct {
    /// `iogpu.wired_limit_mb` in bytes; 0 = unset, the macOS default.
    wired_limit: u64 = 0,
    ceiling: u64,
    ceiling_name: []const u8,
    margin: u64,
    user_wire: u64,
    user_wire_name: []const u8,
    user_wire_margin: u64,
    /// What the planner's need at the default must fit (`streaming_budget.ramDefaultBudget`): the free RAM for a preflight's need, 0 for a
    /// `LoadPlanner`'s, which is 0 where every check admits; null = unread.
    free: ?u64 = null,
    /// What a step-down by `free` is said to fit (`RamDefault.bound_by`).
    free_name: []const u8 = "free RAM",
};

/// The limits a default `--ssd-budget-gb` must fit: the residency limit (the declared wired limit, else Metal's working
/// set) and the lower user-wire sysctl, each less what stays unplanned under it.
pub fn defaultBudgetLimitsFor(static_bill: bool) BudgetLimits {
    const wire = [2]u64{ readSysctlU64("vm.global_user_wire_limit"), readSysctlU64("vm.user_wire_limit") };
    const wire_bind: usize = if (wire[0] == 0 or (wire[1] != 0 and wire[1] < wire[0])) 1 else 0;
    const c = if (static_bill) ceilingNowStatic() else ceilingNow();
    // Under a declared limit the ceiling less its margin is the Ceiling's floor.
    return .{
        .wired_limit = c.declared orelse 0,
        .ceiling = c.limit() orelse c.working_set,
        .ceiling_name = if (c.declared != null) "iogpu.wired_limit_mb" else "the GPU working-set limit",
        .margin = if (c.declared != null) c.unplanned else c.margin,
        .user_wire = wire[wire_bind],
        .user_wire_name = if (wire_bind == 0) "vm.global_user_wire_limit" else "vm.user_wire_limit",
        .user_wire_margin = USER_WIRE_MARGIN_BYTES,
    };
}

pub fn defaultBudgetLimits() BudgetLimits {
    return defaultBudgetLimitsFor(false);
}

pub var wired_floor_logged = std.atomic.Value(bool).init(false);

/// The next reading logs its `[mem] ceiling` line again, after an input of the ceiling (the margin) moved.
pub fn relogCeiling() void {
    wired_floor_logged.store(false, .monotonic);
}

/// PURE (unit-testable): the cap to put on MLX's reclaimable buffer pool for a
/// machine with `total_ram` bytes of physical memory. 0 when the RAM query
/// failed — never clamp on bad data.
///
/// MLX's own default is `min(1.5 x working_set, 0.95 x RAM)` with a GC limit at
/// `0.95 x working_set` (`backend/metal/allocator.cpp`) — ~121 GB / ~91 GB on a
/// 128 GB Mac, i.e. it does not trim until the machine is already dead. Freed
/// buffers are parked in that pool instead of going back to the OS, so anything
/// that frees never-repeating sizes in a loop (KV growth, decode transients)
/// grows the process footprint without moving `active_bytes` at all. Issue #110:
/// 81.4 GB in Activity Monitor against 19.6 GB in the panel.
///
/// RAM/16 is big enough for the step-to-step buffer reuse the pool exists for
/// (8 GB on a 128 GB Mac) and small enough that it can never be the footprint.
/// The 2 GB floor keeps 8/16 GB machines from thrashing the allocator.
pub fn mlxCacheLimitBytes(total_ram: u64) u64 {
    if (total_ram == 0) return 0;
    const GB: u64 = 1 << 30;
    return @max(2 * GB, @min(8 * GB, total_ram / 16));
}

/// Metal's recommended working set, the ceiling's term that does not move with free RAM.
/// Tests only: stand in for the machine's working-set limit (CI runners have 7 GB).
pub var static_ceiling_override: ?u64 = null;

fn staticGpuMemoryCeiling() u64 {
    return static_ceiling_override orelse gpu_mem.getGpuWorkingSetLimit();
}

/// The user's declared wired limit is the ceiling, not instantaneous free RAM: room for other apps is the user's call
/// (`iogpu.wired_limit_mb`, `--wired-margin-gib`), and macOS compresses or swaps their pages, as on 1.6.0 (#110).
/// `available`, `/props`, the hot-cache clamp, the auto-context pin and the
/// admission bill all read it, so the wired-limit floor cannot reach some of them and not others.
pub fn currentGpuMemoryCeiling(active_mem: u64) u64 {
    const proc = metrics.getProcAvailableMemBytes();
    const os = metrics.getAvailableMemBytes();
    const free: ?u64 = if (proc > 0) proc else if (os > 0) os else null;
    return ceilingNow().runtimeWithFree(active_mem +| @as(u64, gpu_mem.cacheBytes()), free);
}

/// Raw pre-cede memory readings shared by `FitReadings.nowForWithCedable` and donor-cede shortfall math.
/// Pure projection (`project`, `cedeShortfall`, `feasibleWithCedable`) avoids pre-cede clamping so saturation
/// deficits (e.g. D91 active donor pushing `promised_active > ceiling`, or `os_free < lent + unseen`) are never dropped.
pub const RawMemoryReadings = struct {
    ceiling: Ceiling = .{},
    promised_active: u64 = 0,
    cache: u64 = 0,
    unseen: u64 = 0,
    lent: u64 = 0,
    os_free: u64 = 0,
    proc_free: u64 = 0,

    pub fn nowFor(static_bill: bool) RawMemoryReadings {
        return .{
            .ceiling = if (static_bill) ceilingNowStatic() else ceilingNow(),
            .promised_active = promisedActive(gpu_mem.activeBytes(), null),
            .cache = gpu_mem.cacheBytes(),
            .unseen = ledger_mod.unseenBeside(null),
            .lent = gpu_mem.lentBytes(),
            .os_free = metrics.getAvailableMemBytes(),
            .proc_free = metrics.getProcAvailableMemBytes(),
        };
    }

    /// Projects `FitReadings` once ready ledger donors cede `cedable` bytes above their seal floors (D90 amendment).
    /// Idle room (`<= unseen`) reduces `unseen`; excess (`cedable -| unseen`) reclaims flushed donor parked pages.
    pub fn project(raw: RawMemoryReadings, cedable: u64) FitReadings {
        const parked_reclaim = cedable -| raw.unseen;
        const held = raw.lent +| (raw.unseen -| cedable);
        return .{
            .ceiling = raw.ceiling,
            .active = raw.promised_active -| cedable,
            .cache = raw.cache,
            .free = if (raw.os_free > 0) (raw.os_free +| parked_reclaim) -| held else 0,
            .proc_free = if (raw.proc_free > 0) (raw.proc_free +| parked_reclaim) -| held else 0,
            .free_known = raw.os_free > 0,
            .proc_free_known = raw.proc_free > 0,
        };
    }

    /// Exact unsigned bytes donors must cede so every active GPU/RAM bound (plus `extra_others` such as
    /// `mlx_cache + engine_before.held.free` for `static_bill.budgetFor`) leaves `>= target`.
    pub fn cedeShortfall(raw: RawMemoryReadings, target: u64, extra_others: u64) u64 {
        var need: u64 = 0;
        if (raw.ceiling.working_set > 0) {
            need = @max(need, (raw.promised_active +| target) -| raw.ceiling.working_set);
        }
        if (raw.ceiling.floor()) |f| {
            need = @max(need, (raw.promised_active +| target) -| f);
        }
        if (extra_others > 0) {
            const plan_ceil = raw.ceiling.planning();
            if (plan_ceil > 0) {
                need = @max(need, (raw.promised_active +| extra_others +| target) -| plan_ceil);
            }
        }
        const held_now = raw.lent +| raw.unseen;
        if (raw.proc_free > 0) {
            need = @max(need, (held_now +| target) -| raw.proc_free);
        } else if (raw.os_free > 0) {
            need = @max(need, (held_now +| target) -| raw.os_free);
        }
        return need;
    }

    /// True when ceding `cedable` bytes makes `min_want` feasible against `preflightAvailable()` (and, when
    /// `check_fit_ceiling` is true, `ceiling.runtime(...) - active`), with no pre-cede clamping.
    pub fn feasibleWithCedable(raw: RawMemoryReadings, min_want: u64, cedable: u64, check_fit_ceiling: bool) bool {
        const proj = raw.project(cedable);
        if (proj.preflightAvailable().bytes) |av| {
            if (av < min_want) return false;
        }
        if (check_fit_ceiling) {
            const ceil_proj = proj.ceiling.runtimeWithFree(proj.active +| proj.cache, proj.effectiveFree());
            if (ceil_proj -| proj.active < min_want) return false;
        }
        return true;
    }
};

/// What the streamed load's fit checks read, once, so a refusal and the budget it names price the same figures.
pub const FitReadings = struct {
    /// The one Ceiling every check of this reading reads.
    ceiling: Ceiling = .{},
    /// MLX's active buffers, and its pool beside them.
    active: u64 = 0,
    cache: u64 = 0,
    free: u64 = 0,
    /// The per-process headroom (iOS's jetsam limit; 0 elsewhere), which the preflight trusts over `free`.
    proc_free: u64 = 0,
    /// True when `free` / `proc_free` came from a valid OS reading that may have saturated to 0 after subtracting
    /// held/unseen reservations, distinguishing exhausted 0 from an unread 0 query.
    free_known: bool = false,
    proc_free_known: bool = false,

    pub fn now() FitReadings {
        return nowFor(false);
    }

    pub fn nowFor(static_bill: bool) FitReadings {
        return nowForWithCedable(static_bill, 0);
    }

    /// Readings projected when ready ledger donors can cede `cedable` bytes above their seal floors (D90 amendment).
    pub fn nowForWithCedable(static_bill: bool, cedable: u64) FitReadings {
        return RawMemoryReadings.nowFor(static_bill).project(cedable);
    }

    /// Effective free RAM reading shared by `preflightAvailable`, `feasibleWithCedable`, and `expertCacheRefusal`:
    /// prefers per-process jetsam headroom (`proc_free`, iOS) over host `free`, returning `null` when unread.
    pub fn effectiveFree(r: FitReadings) ?u64 {
        if (r.proc_free_known or r.proc_free > 0) return r.proc_free;
        if (r.free_known or r.free > 0) return r.free;
        return null;
    }

    /// What every load's preflight compares its need with, whichever engine loads it: the least of the free RAM, the
    /// working set and the declared floor, each GPU bound less the active buffers.
    pub fn preflightAvailable(r: FitReadings) SushiAvailable {
        return sushiAvailableWithFree(r.effectiveFree(), r.ceiling.working_set, r.active, r.ceiling.floor());
    }
};

/// What a reading whose promise outlives a lease counts in use: the active bytes, the decoder pools lent out of
/// them, which their lessee's read-back takes back, and each load on the ledger at its whole budget but `reader`'s own
/// (D90: `ledger.unseenBeside`). Only the lessee's own reading (`leaseHolderHeadroomNow`) counts the lent pools free.
/// The ceiling is read from the active bytes alone: the lent pages are the system's until the read-back.
pub fn promisedActive(active: u64, reader: ?*const model_mod.ModelConfig) u64 {
    const lent: u64 = if (gpu_mem.active_bytes_override != null) 0 else gpu_mem.lentBytes();
    return active +| lent +| ledger_mod.unseenBeside(if (reader) |c| c.static_ledger else null);
}

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;
extern "c" fn MTLCreateSystemDefaultDevice() ?*anyopaque;
extern "c" fn objc_msgSend() void;
extern "c" fn sel_registerName(name: [*:0]const u8) ?*anyopaque;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

/// Get the Metal max buffer allocation limit (~75% of system unified memory).
pub fn getMetalBufferLimit() u64 {
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    _ = sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0);
    if (mem == 0) return 8 * 1024 * 1024 * 1024; // fallback 8GB
    return mem * 75 / 100;
}

/// Metal's `recommendedMaxWorkingSetSize` queried directly from the default `MTLDevice` without
/// initializing MLX or Cooler's command queue. Falls back to `getMetalBufferLimit()` when unavailable.
pub fn metalRecommendedWorkingSet() u64 {
    if (comptime @import("builtin").os.tag != .macos) return getMetalBufferLimit();
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    const gpu = MTLCreateSystemDefaultDevice() orelse return getMetalBufferLimit();
    defer {
        const rel: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) void = @ptrCast(&objc_msgSend);
        rel(gpu, sel_registerName("release"));
    }
    const get_ws: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u64 = @ptrCast(&objc_msgSend);
    const ws = get_ws(gpu, sel_registerName("recommendedMaxWorkingSetSize"));
    return if (ws > 0) ws else getMetalBufferLimit();
}

/// Which "available memory" figure the preflight should trust. On iOS the
/// host-wide number is meaningless — the OS keeps RAM full (file cache,
/// jetsam-evictable background apps) and will evict on our behalf, so the
/// per-PROCESS jetsam headroom (`os_proc_available_memory`, nonzero only on
/// iOS) is the figure that decides whether the load survives. Live bug: an
/// 8 GB iPhone reported ~4 GB host-free and the preflight refused a 3.6 GB
/// model that fit comfortably inside the ~6.4 GB process limit.
/// `gpu_limit` = Metal's working-set limit (0 = unknown): a lowered `iogpu.wired_limit_mb` binds
/// below free RAM, and weights past it OOM in warmup instead of refusing by name. Null when neither was read.
pub fn effectiveAvailableBytes(host_avail: u64, proc_avail: u64, gpu_limit: u64) ?u64 {
    return sushiAvailable(host_avail, proc_avail, gpu_limit, 0, null).bytes;
}

/// What a load's preflight compares its need with now: one reading of the Ceiling (`FitReadings.preflightAvailable`).
pub fn preflightAvailableNow() ?u64 {
    return FitReadings.now().preflightAvailable().bytes;
}

/// The preflight's wait for a just-exited process's memory polls this often.
pub const settle_poll_ms: u64 = 500;
/// The wait ends once free memory has not risen for this long. A teardown of tens of GB of wired Metal memory returns it
/// in bursts with flat stretches between (a wait that ends inside one refuses a load that would have fit), so the bound
/// is a time that outlasts a stretch, not a count of reads.
pub const settle_stall_ms: u64 = 10_000;
/// All the waits of one load never outlast this, however slowly the reading keeps creeping up: a boot that waits longer
/// is hung (`SettleBudget`).
pub const settle_total_ms: u64 = 60_000;

/// What one load has spent waiting for memory to come back: its default budget's check and its preflight share the
/// `settle_total_ms` of the load, never one each.
pub const SettleBudget = struct { spent_ms: u64 = 0 };

/// Why `settleAvailableBytes` stopped.
pub const SettleEnd = enum {
    /// The reading reached the need (or was never short).
    enough,
    /// Free memory stopped rising for `settle_stall_ms`.
    stalled,
    /// The load's `settle_total_ms` passed (this wait's or an earlier one's) with the reading still creeping up.
    capped,
    /// A GPU limit binds the reading, which waiting cannot raise.
    limit,
    /// A read failed: the last figure read stands.
    unread,
    /// A shutdown was asked: the wait ends within a poll and the load is refused as the shutdown.
    shutdown,
};

pub const Settled = struct {
    avail: ?u64,
    end: SettleEnd,
    /// Slept in all by this wait, and since the reading last rose.
    waited_ms: u64 = 0,
    flat_ms: u64 = 0,
    /// The reading the wait began on, and the figure it waited for.
    first: ?u64 = null,
    needed: u64 = 0,
    /// What the load has waited in all, this wait included.
    spent_ms: u64 = 0,

    /// The one line a wait that gave up logs: what it read, and for how long. Empty for a wait that ended `enough`, and
    /// for one that never slept and was not the budget's end.
    pub fn giveUpLine(s: Settled, buf: []u8) []const u8 {
        if (s.end == .enough or (s.waited_ms == 0 and s.end != .capped)) return "";
        const gb: f64 = 1024.0 * 1024.0 * 1024.0;
        const reason = switch (s.end) {
            .stalled => "free memory stopped rising",
            .capped => "the wait reached its limit while free memory was still rising",
            .limit => "a GPU limit binds",
            .unread => "a read failed",
            .shutdown => "a shutdown was asked",
            .enough => unreachable,
        };
        return std.fmt.bufPrint(buf, "waited {d:.1} s ({d:.1} s in all this load) while memory was released: {d:.2} GB read of {d:.2} GB needed (began at {d:.2} GB), {s} ({d:.1} s without a rise)", .{
            @as(f64, @floatFromInt(s.waited_ms)) / 1000.0,
            @as(f64, @floatFromInt(s.spent_ms)) / 1000.0,
            @as(f64, @floatFromInt(s.avail orelse 0)) / gb,
            @as(f64, @floatFromInt(s.needed)) / gb,
            @as(f64, @floatFromInt(s.first orelse 0)) / gb,
            reason,
            @as(f64, @floatFromInt(s.flat_ms)) / 1000.0,
        }) catch "waited for memory to be released, and it did not come back";
    }
};

/// A just-exited process returns its Metal memory over seconds, in bursts: while a short reading is still rising, poll
/// every `settle_poll_ms`; stop at enough, after `settle_stall_ms` without a rise, or when the load's waits (`budget`)
/// reach `settle_total_ms`; the time slept is added to `budget`. An unread
/// figure ends the wait on the last figure read, which still refuses. Only free RAM comes back: a reading a GPU limit
/// binds (`reader.freeRamBinds()` false) is final. The wait's time is the polls it slept (`reader.sleep(ms)`). A shutdown
/// (`reader.shutdownAsked()`) ends it at the next poll: a load's wait never holds the server past its drain.
pub fn settleAvailableBytes(first: ?u64, needed: u64, budget: *SettleBudget, reader: anytype) Settled {
    var out = Settled{ .avail = first, .end = .enough, .first = first, .needed = needed };
    while (out.avail) |now| {
        if (now >= needed) break;
        if (reader.shutdownAsked()) {
            out.end = .shutdown;
            break;
        }
        if (!reader.freeRamBinds()) {
            out.end = .limit;
            break;
        }
        if (out.flat_ms >= settle_stall_ms) {
            out.end = .stalled;
            break;
        }
        if (budget.spent_ms + out.waited_ms >= settle_total_ms) {
            out.end = .capped;
            break;
        }
        reader.sleep(settle_poll_ms);
        out.waited_ms += settle_poll_ms;
        const next = @as(?u64, reader.read()) orelse {
            out.end = .unread;
            break;
        };
        out.flat_ms = if (next > now) 0 else out.flat_ms + settle_poll_ms;
        out.avail = next;
    }
    budget.spent_ms += out.waited_ms;
    out.spent_ms = budget.spent_ms;
    return out;
}

/// What a resident Sushi load may have: the least of the RAM free now (`effectiveAvailableBytes`'s reading, the one the
/// streamed preflight takes), the GPU working set less the already active model buffers, and under a declared wired
/// limit (`wired_floor`, 0 = none) that limit's floor less them. Owner rule: free RAM under the limit is the figure.
pub const SushiAvailable = struct {
    /// The least of the bounds read; null when none was: a bound read as exhausted is 0, never unknown.
    bytes: ?u64,
    /// The RAM free now; null when neither reading gave one.
    free: ?u64,
    /// The working set less the active buffers; null when Metal gave no working set.
    gpu: ?u64 = null,
    /// The declared limit's floor less the active buffers; null without one.
    declared: ?u64 = null,

    pub const Bound = enum { free_ram, gpu_limit, wired_limit };

    /// Of a figure that was read (`bytes` not null).
    pub fn bound(self: SushiAvailable) Bound {
        const bytes = self.bytes.?;
        if (self.free) |f| if (f <= bytes) return .free_ram;
        if (self.declared) |d| if (d <= bytes) return .wired_limit;
        return .gpu_limit;
    }

    /// What the GPU limit alone would allow.
    pub fn gpuAllows(self: SushiAvailable) ?u64 {
        const gpu = self.gpu orelse return self.declared;
        return @min(gpu, self.declared orelse gpu);
    }
};

fn sushiAvailableWithFree(free: ?u64, gpu_limit: u64, active: u64, wired_floor: ?u64) SushiAvailable {
    const gpu: ?u64 = if (gpu_limit > 0) gpu_limit -| active else null;
    const declared: ?u64 = if (wired_floor) |f| f -| active else null;
    var bytes: ?u64 = null;
    for ([_]?u64{ free, gpu, declared }) |b| if (b) |v| {
        bytes = @min(v, bytes orelse v);
    };
    return .{ .bytes = bytes, .free = free, .gpu = gpu, .declared = declared };
}

pub fn sushiAvailable(host_avail: u64, proc_avail: u64, gpu_limit: u64, active: u64, wired_floor: ?u64) SushiAvailable {
    // A reading of 0 is a query that failed; a bound less the active buffers is read, down to 0.
    const free: ?u64 = if (proc_avail > 0) proc_avail else if (host_avail > 0) host_avail else null;
    return sushiAvailableWithFree(free, gpu_limit, active, wired_floor);
}

pub fn effectiveSushiAvailableBytes(host_avail: u64, proc_avail: u64, gpu_limit: u64, active: u64, wired_floor: ?u64) ?u64 {
    return sushiAvailable(host_avail, proc_avail, gpu_limit, active, wired_floor).bytes;
}

/// Unknown figures (a failed memory query, an unmeasurable size) never block a load.
/// A figure that was not read (null) never blocks a load; one read as exhausted (0) does.
pub fn memInsufficientForLoad(weights_bytes: u64, avail_bytes: ?u64, required_bytes: u64) bool {
    const avail = avail_bytes orelse return false;
    return weights_bytes > 0 and avail < required_bytes;
}

test "a load with no model resident lowers a GPU floor other processes have released, never raises it" {
    const t = std.testing;
    const mb: u64 = 1 << 20;
    try t.expectEqual(16 * mb, idleGpuFloor(98_355 * mb, 16 * mb, 0, 0));
    try t.expectEqual(620 * mb, idleGpuFloor(620 * mb, 4_000 * mb, 0, 0));
    try t.expectEqual(98_355 * mb, idleGpuFloor(98_355 * mb, 0, 0, 0));
}

test "the declared ceiling reads the safety margin at call time: the saved value, the default, and the launch flag over both" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override = 120_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    launch_state.wired_margin_flag_bytes = null;
    const status = @import("status.zig");
    const total_was = status.total_mem_override;
    const static_was = static_ceiling_override;
    defer {
        status.total_mem_override = total_was;
        static_ceiling_override = static_was;
    }
    status.total_mem_override = 128 * gib;
    static_ceiling_override = 100 * gib;
    const limit = wiredLimitBytes();
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(8);
    try t.expectEqual(limit - 8 * gib, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(2);
    try t.expectEqual(limit - 2 * gib, ceilingNow().floor().?);
    // An explicit saved margin of 0 resolves to 0 (auto: GPU floor + 512 MiB slack).
    launch_state.setWiredMarginFile(0);
    try t.expectEqual(@as(u64, 0), launch_state.wiredMarginBytes());
    launch_state.wired_margin_flag_bytes = 4 * gib;
    try t.expectEqual(limit - 4 * gib, ceilingNow().floor().?);
}

test "static and default ceilings both default wired margin to 0 GiB (auto: floor + 512 MB slack), unless overridden" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override = 123_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    launch_state.wired_margin_flag_bytes = null;
    launch_state.setWiredMarginFile(null);
    const status = @import("status.zig");
    const total_was = status.total_mem_override;
    const static_was = static_ceiling_override;
    defer {
        status.total_mem_override = total_was;
        static_ceiling_override = static_was;
    }
    status.total_mem_override = 128 * gib;
    static_ceiling_override = 123_000 << 20;
    const limit = wiredLimitBytes();

    const dyn = ceilingNow();
    const st = ceilingNowStatic();
    try t.expectEqual(@as(u64, 0), dyn.margin);
    try t.expectEqual(@as(u64, 0), st.margin);
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, dyn.planning());
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, st.planning());

    // Explicit flag overrides both.
    launch_state.wired_margin_flag_bytes = 2 * gib;
    try t.expectEqual(limit - 2 * gib, ceilingNow().planning());
    try t.expectEqual(limit - 2 * gib, ceilingNowStatic().planning());
}

test "a margin of 0 plans to the declared limit less the floor and the 512 MB slack" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override = 120_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    const status = @import("status.zig");
    const total_was = status.total_mem_override;
    const static_was = static_ceiling_override;
    defer {
        status.total_mem_override = total_was;
        static_ceiling_override = static_was;
    }
    status.total_mem_override = 128 * gib;
    static_ceiling_override = 100 * gib;
    const limit = wiredLimitBytes();

    launch_state.setWiredMarginFile(8);
    launch_state.wired_margin_flag_bytes = 0;
    const c = ceilingNow();
    try t.expectEqual(@as(u64, 0), c.margin);
    try t.expectEqual(GPU_FLOOR_SLACK_BYTES, c.unplanned);
    try t.expectEqualStrings("the 512 MB slack", c.unplannedName());
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    try t.expect(wiredMarginRefusal(&buf, c) == null);

    gpu_floor_bytes.store(620 << 20, .monotonic);
    const c2 = ceilingNow();
    try t.expectEqual(@as(u64, (620 << 20) + GPU_FLOOR_SLACK_BYTES), c2.unplanned);
    try t.expectEqual(limit - ((620 << 20) + GPU_FLOOR_SLACK_BYTES), c2.floor().?);

    launch_state.wired_margin_flag_bytes = null;
    try t.expectEqual(@as(u64, 8 * gib), launch_state.wiredMarginBytes());
}

test "the wired-margin refusal reaches the operator whole, the 512 MB slack's case included" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    const c: Ceiling = .{
        .declared = 300 * mib,
        .total_ram = 32 << 30,
        .margin = 0,
        .gpu_floor = 0,
        .unplanned = GPU_FLOOR_SLACK_BYTES,
        .working_set = 24 << 30,
    };
    try t.expectEqual(@as(u64, 0), c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    const why = wiredMarginRefusal(&buf, c) orelse return error.TestExpectedRefusal;
    errdefer std.debug.print("the boot refusal: {s}\n", .{why});
    try t.expect(std.mem.indexOf(u8, why, "the 512 MB slack keeps 512 MB unplanned") != null);
    try t.expect(std.mem.endsWith(u8, why, "raise the limit"));
}

test "the wired-margin refusal's longest case fits the buffer its callers hold" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    const declared = 999_999 * mib;
    const c: Ceiling = .{
        .declared = declared,
        .total_ram = declared,
        .margin = 32 << 30,
        .gpu_floor = declared - GPU_FLOOR_SLACK_BYTES,
        .unplanned = declared,
        .working_set = 24 << 30,
    };
    try t.expectEqual(@as(u64, 0), c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    const why = wiredMarginRefusal(&buf, c) orelse return error.TestExpectedRefusal;
    errdefer std.debug.print("the longest boot refusal: {d} bytes: {s}\n", .{ why.len, why });
    try t.expect(WIRED_MARGIN_REFUSAL_MAX > 192);
    try t.expect(std.mem.indexOf(u8, why, "the GPU memory other processes hold, plus 512 MB, keeps 999999 MB unplanned") != null);
    try t.expect(std.mem.endsWith(u8, why, "raise the limit"));
}

test "a GPU floor of 0 still keeps the 512 MB slack unplanned" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const mb: u64 = 1 << 20;
    const cases = [_]struct { margin: u64, floor: u64, unplanned: u64 }{
        .{ .margin = 0, .floor = 0, .unplanned = 512 * mb },
        .{ .margin = 0, .floor = 300 * mb, .unplanned = 812 * mb },
        .{ .margin = 0, .floor = 2 * gib, .unplanned = 2 * gib + 512 * mb },
        .{ .margin = gib, .floor = 0, .unplanned = gib },
        .{ .margin = gib, .floor = 300 * mb, .unplanned = gib },
        .{ .margin = gib, .floor = 2 * gib, .unplanned = 2 * gib + 512 * mb },
        .{ .margin = 8 * gib, .floor = 0, .unplanned = 8 * gib },
        .{ .margin = 8 * gib, .floor = 2 * gib, .unplanned = 8 * gib },
    };
    for (cases) |c| try t.expectEqual(c.unplanned, wiredUnplannedBytes(c.margin, c.floor));
}

test "the bill plans the non-MLX GPU floor and the command-buffer size" {
    const t = std.testing;
    const mb: u64 = 1 << 20;
    // An idle reading: 28.96 GB in use, 28.28 active + 0.06 cache -> a 0.62 GB floor.
    try t.expectEqual(@as(u64, 620 * mb), gpuFloorFrom(28_960 * mb, 28_280 * mb, 60 * mb));
    try t.expectEqual(@as(u64, 0), gpuFloorFrom(0, 28_280 * mb, 0));
    try t.expectEqual(@as(u64, 0), gpuFloorFrom(100 * mb, 200 * mb, 0));
    // Default margin (0 = auto) leaves floor + 512 MiB slack; an explicit margin keeps at least that margin.
    const gib: u64 = 1 << 30;
    try t.expectEqual(GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 0));
    try t.expectEqual(256 * mb + GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 256 * mb));
    try t.expectEqual(gib, wiredUnplannedBytes(gib, 0));
    try t.expectEqual(gib, wiredUnplannedBytes(gib, 256 * mb));
    try t.expectEqual(620 * mb + GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(gib, 620 * mb));
    // The default cadence bills nothing extra; 1000 MB bills about 1.07 GB.
    try t.expectEqual(@as(u64, 0), cadenceInflightBytes(BILL_FIT_MB_PER_BUFFER));
    try t.expectEqual(@as(u64, 0), cadenceInflightBytes(40));
    try t.expectEqual(@as(u64, 950 * mb * 9 / 8), cadenceInflightBytes(1000));
    // MLX's table and env reading.
    try t.expectEqual(@as(u64, 50), mlxDefaultMbPerBuffer(.s));
    try t.expectEqual(@as(u64, 50), mlxDefaultMbPerBuffer(.d));
    try t.expectEqual(@as(u64, 40), mlxDefaultMbPerBuffer(.g));
    try t.expectEqual(@as(u64, 20), mlxDefaultOpsPerBuffer(.p));
    try t.expectEqual(@as(u64, 1000), mlxPerBufferFromEnv("1000", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv("0", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv("lots", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv(null, 50));
}

test "the wire limits read now from this Mac's sysctls" {
    const now = wireLimitsNow();
    // Every Apple-silicon Mac has both user-wire limits; the GPU limit reads 0 until declared.
    try std.testing.expect(now.global_user_bytes > 0 and now.user_bytes > 0);
}

test "the standard GPU limit is the Mac's RAM less 4 GiB, in MiB" {
    try std.testing.expectEqual(@as(u64, 45056), standardWiredLimitMb(48 << 30));
    try std.testing.expectEqual(@as(u64, 126976), standardWiredLimitMb(128 << 30));
    try std.testing.expectEqual(@as(u64, 0), standardWiredLimitMb(0));
}

test "raising the GPU limit always raises both user-wire limits to match, never below the need" {
    var buf: [192]u8 = undefined;
    // iogpu.wired_limit_mb counts MiB: the user-wire limits get the same amount in bytes.
    try std.testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000", wireLimitsCommand(&buf, 125000));
    try std.testing.expectEqual(@as(u64, 86100), wireLimitMbFor(84 << 30));
    try std.testing.expectEqual(@as(u64, 125000), wireLimitMbFor(125000 << 20));
}

test "parseWiredMarginGib accepts 0..32 and names a bad value" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 1) << 30, try parseWiredMarginGib("1"));
    try t.expectEqual(@as(u64, 8) << 30, try parseWiredMarginGib("8"));
    try t.expectEqual(@as(u64, 6) << 30, try parseWiredMarginGib("6"));
    try t.expectEqual(@as(u64, 2) << 30, try parseWiredMarginGib("2"));
    try t.expectEqual(@as(u64, 32) << 30, try parseWiredMarginGib("32"));
    try t.expectEqual(@as(u64, 0), try parseWiredMarginGib("0"));
    try t.expectError(error.InvalidWiredMargin, parseWiredMarginGib("33"));
    try t.expectError(error.InvalidWiredMargin, parseWiredMarginGib("nope"));
    try t.expectError(error.InvalidWiredMargin, parseWiredMarginGib(""));
}

test "physicalMemoryCeiling caps the static GPU max by real free RAM (#64 docker OOM)" {
    const GB: u64 = 1 << 30;
    const static_max: u64 = 115 * GB; // Metal max_recommended_working_set_size, 128 GB Mac

    // Idle: MLX holds 26 GB (active) + 5 GB (reclaimable cache), ~84 GB free.
    // 31 + 84 = 115 ⇒ the static device max still binds — NO regression when the
    // machine is uncontended (auto-context stays generous).
    try testing.expectEqual(static_max, physicalMemoryCeiling(static_max, 31 * GB, 84 * GB));

    // #64: a docker-compose stack (firecrawl/rabbitmq/postgres/playwright) holds
    // ~45 GB. MLX holds 26 GB, only ~35 GB is physically free. The static max is
    // BLIND to docker, but the ceiling must collapse to 26 + 35 = 61 GB — otherwise
    // a large MoE prefill is admitted and Metal throws an uncatchable OOM.
    try testing.expectEqual(@as(u64, 61 * GB), physicalMemoryCeiling(static_max, 26 * GB, 35 * GB));

    // Saturating add: a bogus/huge footprint reading can never wrap to a tiny ceiling.
    try testing.expectEqual(static_max, physicalMemoryCeiling(static_max, std.math.maxInt(u64), GB));
}

test "mlxCacheLimitBytes: RAM-proportional cap, 2 GB floor, 8 GB ceiling" {
    const GB: u64 = 1 << 30;
    // MLX's own default is min(1.5 x working_set, 0.95 x RAM) — ~121 GB on a
    // 128 GB Mac (`backend/metal/allocator.cpp`), i.e. it will not trim until
    // the machine is already dead. RAM/16 keeps the pool big enough for
    // step-to-step buffer reuse without letting it become the footprint.
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(128 * GB));
    try testing.expectEqual(4 * GB, mlxCacheLimitBytes(64 * GB));
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(32 * GB)); // 2 GB exactly
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(16 * GB)); // floor
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(8 * GB)); // floor
    // Ceiling holds above 128 GB (Mac Studio / M3 Ultra 512 GB).
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(512 * GB));
    // A failed `hw.memsize` read is 0 — never clamp on bad data.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitBytes(0));
}

test "the MLX buffer pool is inside `available` by construction, so a refusal cannot buy it back" {
    // `currentGpuMemoryCeiling` adds the pool to the footprint before the physical minimum, so on
    // the physical arm `available` is `cache_bytes + free_system` and a clear moves it by zero.
    const t = std.testing;
    const wired: u64 = 120 << 30;
    const active: u64 = 71_310 << 20;
    const pool: u64 = 8_268 << 20;
    const free_system: u64 = 12_546 << 20;
    const ceiling = physicalMemoryCeiling(wired, active + pool, free_system);
    try t.expect(ceiling < wired); // the physical arm, as on the box
    try t.expectEqual(pool + free_system, ceiling - active);
    const cleared = physicalMemoryCeiling(wired, active, free_system + pool);
    try t.expectEqual(ceiling, cleared);
}

/// One wait of a load that has waited before for nothing.
fn settleFresh(first: ?u64, needed: u64, reader: anytype) Settled {
    var budget: SettleBudget = .{};
    return settleAvailableBytes(first, needed, &budget, reader);
}

test "the settle wait is bounded on every reading shape, and a figure that was read short is never dropped for an unread one" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        seq: []const ?u64,
        i: usize = 0,
        fn read(f: *@This()) ?u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        fn sleep(_: *@This(), _: u64) void {}
        fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    const stall_polls = settle_stall_ms / settle_poll_ms;
    const total_polls = settle_total_ms / settle_poll_ms;
    // A reading that drops stalls the wait, which ends on the last (lowest) reading.
    var drop_seq: [stall_polls + 2]?u64 = undefined;
    for (&drop_seq, 0..) |*v, i| v.* = if (i < stall_polls) 60 * gib else 200 * gib;
    var drop = Fake{ .seq = &drop_seq };
    const dropped = settleFresh(69 * gib, 100 * gib, &drop);
    try testing.expectEqual(@as(?u64, 60 * gib), dropped.avail);
    try testing.expectEqual(SettleEnd.stalled, dropped.end);
    try testing.expectEqual(@as(usize, stall_polls), drop.i);
    // A reading that swings up and down rises at every other poll and never stalls: the total cap ends it.
    var swing_seq: [total_polls + 8]?u64 = undefined;
    for (&swing_seq, 0..) |*v, i| v.* = if (i % 2 == 0) 60 * gib else 70 * gib;
    var swing = Fake{ .seq = &swing_seq };
    const swung = settleFresh(69 * gib, 100 * gib, &swing);
    try testing.expectEqual(SettleEnd.capped, swung.end);
    try testing.expectEqual(settle_total_ms, swung.waited_ms);
    try testing.expectEqual(@as(usize, total_polls), swing.i);
    // A short figure, then a read that fails: the preflight still refuses on the figure it read.
    var lost = Fake{ .seq = &.{ 80 * gib, null } };
    const after = settleFresh(69 * gib, 100 * gib, &lost);
    try testing.expectEqual(@as(?u64, 80 * gib), after.avail);
    try testing.expectEqual(SettleEnd.unread, after.end);
    try testing.expect(memInsufficientForLoad(10 * gib, after.avail, 100 * gib));
}

test "the waits one load makes for memory together never outlast settle_total_ms" {
    const gib: u64 = 1 << 30;
    // Memory that creeps up a byte a poll and never reaches the need: each wait ends only at the total cap.
    const Creep = struct {
        at: u64 = 20 * (1 << 30),
        fn read(f: *@This()) ?u64 {
            f.at += 1;
            return f.at;
        }
        fn sleep(_: *@This(), _: u64) void {}
        fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    var reader = Creep{};
    var budget: SettleBudget = .{};
    const first = settleAvailableBytes(reader.at, 100 * gib, &budget, &reader);
    const second = settleAvailableBytes(reader.at, 90 * gib, &budget, &reader);
    errdefer std.debug.print("a load's two waits: {d} ms then {d} ms, {d} ms spent against {d}\n", .{ first.waited_ms, second.waited_ms, budget.spent_ms, settle_total_ms });
    try testing.expectEqual(SettleEnd.capped, first.end);
    try testing.expectEqual(settle_total_ms, first.waited_ms);
    // The second wait begins with the budget spent: it sleeps no more, and says it is the load's limit, for the figure it waited for.
    try testing.expectEqual(SettleEnd.capped, second.end);
    try testing.expectEqual(@as(u64, 0), second.waited_ms);
    try testing.expectEqual(settle_total_ms, budget.spent_ms);
    var buf: [320]u8 = undefined;
    try testing.expectEqualStrings(
        "waited 0.0 s (60.0 s in all this load) while memory was released: 20.00 GB read of 90.00 GB needed (began at 20.00 GB), the wait reached its limit while free memory was still rising (0.0 s without a rise)",
        second.giveUpLine(&buf),
    );
}

test "load preflight waits for a prior process's memory to come back, and only while it does" {
    const gib: u64 = 1 << 30;
    const stall_polls = settle_stall_ms / settle_poll_ms;
    const Fake = struct {
        seq: []const u64,
        i: usize = 0,
        slept_ms: u64 = 0,
        free_binds: bool = true,
        fn read(f: *@This()) u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        fn sleep(f: *@This(), ms: u64) void {
            f.slept_ms += ms;
        }
        fn freeRamBinds(f: *@This()) bool {
            return f.free_binds;
        }
        fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    var rising = Fake{ .seq = &.{ 80 * gib, 95 * gib, 110 * gib } };
    const rose = settleFresh(69 * gib, 100 * gib, &rising);
    try testing.expectEqual(@as(?u64, 110 * gib), rose.avail);
    try testing.expectEqual(SettleEnd.enough, rose.end);
    try testing.expectEqual(3 * settle_poll_ms, rising.slept_ms);
    // A reading flat from the first poll waits `settle_stall_ms`, then gives up on it.
    var short_seq: [stall_polls + 1]u64 = undefined;
    for (&short_seq, 0..) |*v, i| v.* = if (i < stall_polls) 70 * gib else 200 * gib;
    var short = Fake{ .seq = &short_seq };
    const flat = settleFresh(70 * gib, 100 * gib, &short);
    try testing.expectEqual(@as(?u64, 70 * gib), flat.avail);
    try testing.expectEqual(SettleEnd.stalled, flat.end);
    try testing.expectEqual(settle_stall_ms, short.slept_ms);
    // A bound read as exhausted waits as any short figure does; an unread one ends the wait.
    var exhausted = Fake{ .seq = &.{0} };
    const spent = settleFresh(0, 100 * gib, &exhausted);
    try testing.expectEqual(@as(?u64, 0), spent.avail);
    try testing.expectEqual(settle_stall_ms, exhausted.slept_ms);
    try testing.expectEqual(@as(?u64, null), settleFresh(null, 100 * gib, &exhausted).avail);
    var never = Fake{ .seq = &.{200 * gib} };
    try testing.expectEqual(@as(?u64, 120 * gib), settleFresh(120 * gib, 100 * gib, &never).avail);
    try testing.expectEqual(@as(usize, 0), never.i);
    // A reading a GPU limit binds (the working set, a declared wired limit) cannot rise by waiting.
    var limit = Fake{ .seq = &.{200 * gib}, .free_binds = false };
    const bound = settleFresh(70 * gib, 100 * gib, &limit);
    try testing.expectEqual(@as(?u64, 70 * gib), bound.avail);
    try testing.expectEqual(SettleEnd.limit, bound.end);
    try testing.expectEqual(@as(usize, 0), limit.i);
}

test "load preflight's wait ends within a poll of a shutdown, however the reading keeps rising" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        reads: u64 = 0,
        slept_ms: u64 = 0,
        /// The poll whose read a shutdown request lands on; a request already asked is 0.
        asked_at: u64,
        fn read(f: *@This()) u64 {
            f.reads += 1;
            return 40 * gib + f.reads * gib / 8;
        }
        fn sleep(f: *@This(), ms: u64) void {
            f.slept_ms += ms;
        }
        fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        fn shutdownAsked(f: *@This()) bool {
            return f.reads >= f.asked_at;
        }
    };
    var mid = Fake{ .asked_at = 3 };
    const ended = settleFresh(40 * gib, 100 * gib, &mid);
    try testing.expectEqual(SettleEnd.shutdown, ended.end);
    try testing.expectEqual(3 * settle_poll_ms, mid.slept_ms);
    try testing.expectEqual(@as(?u64, 40 * gib + 3 * gib / 8), ended.avail);
    // Asked before the wait began: it never sleeps.
    var first = Fake{ .asked_at = 0 };
    const none = settleFresh(40 * gib, 100 * gib, &first);
    try testing.expectEqual(SettleEnd.shutdown, none.end);
    try testing.expectEqual(@as(u64, 0), first.slept_ms);
    // A reading that already reached the need is not a shutdown's to refuse.
    var enough = Fake{ .asked_at = 0 };
    try testing.expectEqual(SettleEnd.enough, settleFresh(120 * gib, 100 * gib, &enough).end);
}

test "load preflight keeps waiting through the flat stretches of a release that comes back in bursts" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        seq: []const u64,
        i: usize = 0,
        fn read(f: *@This()) u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        fn sleep(_: *@This(), _: u64) void {}
        fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    // 28 GB read, flat for 8 s (16 polls), a burst to 40, flat for 6 s (12 polls), then the last burst past the 51 GB need.
    var seq: [31]u64 = undefined;
    for (&seq, 0..) |*v, i| v.* = if (i < 16) 28 * gib else if (i < 29) 40 * gib else 52 * gib;
    var release = Fake{ .seq = &seq };
    const settled = settleFresh(28 * gib, 51 * gib, &release);
    try testing.expectEqual(@as(?u64, 52 * gib), settled.avail);
    try testing.expectEqual(SettleEnd.enough, settled.end);
    // A flat stretch past the bound is where it gives up, and the line says what it read and for how long.
    var flat_seq: [64]u64 = undefined;
    for (&flat_seq) |*v| v.* = 28 * gib;
    var flat = Fake{ .seq = &flat_seq };
    const gave_up = settleFresh(28 * gib, 51 * gib, &flat);
    try testing.expectEqual(SettleEnd.stalled, gave_up.end);
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "waited 10.0 s (10.0 s in all this load) while memory was released: 28.00 GB read of 51.00 GB needed (began at 28.00 GB), free memory stopped rising (10.0 s without a rise)",
        gave_up.giveUpLine(&buf),
    );
    try testing.expectEqualStrings("", settled.giveUpLine(&buf));
}

test "a load beside buffers past a bound reads that bound as 0 and is refused; only a figure never read admits it" {
    const gib: u64 = 1 << 30;
    // 12 GiB active past a declared floor of 8 GiB, under a 94 GiB working set, with 88 GiB of RAM free.
    const past_floor = sushiAvailable(88 * gib, 0, 94 * gib, 12 * gib, 8 * gib);
    try testing.expectEqual(@as(?u64, 0), past_floor.bytes);
    try testing.expectEqual(SushiAvailable.Bound.wired_limit, past_floor.bound());
    try testing.expect(memInsufficientForLoad(gib, past_floor.bytes, 2 * gib));
    // Past Metal's working set with no declared limit: the GPU bound.
    const past_gpu = sushiAvailable(88 * gib, 0, 40 * gib, 40 * gib, null);
    try testing.expectEqual(SushiAvailable.Bound.gpu_limit, past_gpu.bound());
    try testing.expect(memInsufficientForLoad(gib, past_gpu.bytes, 2 * gib));
    // No RAM reading, no working set, no declared limit: nothing to refuse by.
    const unread = sushiAvailable(0, 0, 0, 12 * gib, null);
    try testing.expectEqual(@as(?u64, null), unread.bytes);
    try testing.expect(!memInsufficientForLoad(gib, unread.bytes, 2 * gib));
    // A failed RAM query leaves the working set to bound the load.
    try testing.expectEqual(@as(?u64, 28 * gib), sushiAvailable(0, 0, 40 * gib, 12 * gib, null).bytes);
}

test "Sushi quant memory subtracts existing resident buffers from the GPU limit" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(@as(?u64, 54 * gib), effectiveSushiAvailableBytes(88 * gib, 0, 94 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 30 * gib), effectiveSushiAvailableBytes(30 * gib, 0, 94 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 0), effectiveSushiAvailableBytes(88 * gib, 0, 40 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 88 * gib), effectiveSushiAvailableBytes(88 * gib, 0, 0, 40 * gib, null));
}

test "under a declared wired limit the load preflight reads the free RAM when it is below the limit's floor, never past the working set" {
    const gib: u64 = 1 << 30;
    // 32 GB box, iogpu.wired_limit_mb raised, other apps holding RAM: the free RAM is what a load can have now.
    try testing.expectEqual(@as(?u64, 25 * gib), effectiveSushiAvailableBytes(25 * gib, 0, 29 * gib, 0, 28 * gib));
    try testing.expectEqual(@as(?u64, 15 * gib), effectiveSushiAvailableBytes(15 * gib, 0, 29 * gib, 10 * gib, 28 * gib));
    // A resident load of 20 GB that today's floor reading admitted with 12 GB free, to fail its warm, is refused.
    try testing.expect(memInsufficientForLoad(18 * gib, effectiveSushiAvailableBytes(12 * gib, 0, 29 * gib, 0, 28 * gib), 20 * gib));
    // More free RAM than the floor does not raise it: the declared limit is the ceiling, resident buffers off it.
    try testing.expectEqual(@as(?u64, 28 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 0, 28 * gib));
    try testing.expectEqual(@as(?u64, 18 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib));
    // A floor above the working set never raises the cap.
    try testing.expectEqual(@as(?u64, 29 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 0, 31 * gib));
}

test "the load preflight never reads more than the wired-limit ceiling its requests are admitted under" {
    const mb: u64 = 1 << 20;
    // 128 GB box, iogpu.wired_limit_mb=125000, a 98,355 MB GPU floor: the ceiling is 26,133 MB.
    // Free RAM above it is not GPU room, or a 46 GB load passes and pins a 1-token context.
    const ceiling = wiredLimitFloor(125_000 * mb, 128 << 30, wiredUnplannedBytes(1 << 30, 98_355 * mb)).?;
    try testing.expectEqual(@as(u64, 26_133 * mb), ceiling);
    try testing.expectEqual(@as(?u64, ceiling), effectiveSushiAvailableBytes(118 << 30, 0, 125_000 * mb, 0, ceiling));
}

test "effectiveAvailableBytes is capped by the GPU working-set limit" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 36 * GB), effectiveAvailableBytes(98 * GB, 0, 36 * GB));
    try std.testing.expect(memInsufficientForLoad(70 * GB, effectiveAvailableBytes(98 * GB, 0, 36 * GB), 71 * GB));
}

test "an MLX load whose free-RAM query failed is bounded by the working set; only no figure at all admits it" {
    const GB: u64 = 1024 * 1024 * 1024;
    // The two calls GLM's BF16 DFlash2 fallback makes: the figure, then the rule.
    try std.testing.expectEqual(@as(?u64, 36 * GB), effectiveAvailableBytes(0, 0, 36 * GB));
    try std.testing.expect(memInsufficientForLoad(30 * GB, effectiveAvailableBytes(0, 0, 36 * GB), 40 * GB));
    try std.testing.expectEqual(@as(?u64, null), effectiveAvailableBytes(0, 0, 0));
    try std.testing.expect(!memInsufficientForLoad(30 * GB, effectiveAvailableBytes(0, 0, 0), 40 * GB));
}

test "effectiveAvailableBytes prefers the per-process jetsam headroom when present" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 6 * GB), effectiveAvailableBytes(4 * GB, 6 * GB, 0)); // iOS: proc wins
    try std.testing.expectEqual(@as(?u64, 4 * GB), effectiveAvailableBytes(4 * GB, 0, 0)); // macOS: proc query = 0 → host
}

test "owner ruling: any declared iogpu.wired_limit_mb keeps the unplanned margin under it, at, under and over 75% of RAM, and raising it never lowers the ceiling" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const ram: u64 = 32 << 30;
    const margin: u64 = 1 << 30;
    const default_mb: u64 = ram * 75 / 100 / MiB; // 24,576 MiB on a 32 GB Mac
    const footprint: u64 = 2 << 30;
    var prev_quiet: u64 = 0;
    for ([_]u64{ 20_000, default_mb - 1, default_mb, default_mb + 1, 28_000 }) |mb| {
        const limit = mb * MiB;
        const floor = wiredLimitFloor(limit, ram, margin).?;
        // The working set tracks the sysctl (`[mem] ceiling 26976 MB from iogpu.wired_limit_mb=28000 (working set 28000 MB`).
        const quiet = gpuCeilingWithWiredFloor(limit, footprint, 28 << 30, floor);
        const busy = gpuCeilingWithWiredFloor(limit, footprint, 3 << 30, floor);
        errdefer std.debug.print("limit {d} MiB: floor {d} MiB, quiet ceiling {d} MiB, busy ceiling {d} MiB (prev quiet {d} MiB)\n", .{ mb, floor / MiB, quiet / MiB, busy / MiB, prev_quiet / MiB });
        // engine-memory-admission #61: a command buffer fails past the limit less the GPU memory MLX does not own;
        // flags.md: --wired-margin-gib is the headroom under iogpu.wired_limit_mb.
        try t.expect(quiet <= limit - margin);
        // #110 / CHANGELOG: under a declared limit other apps' memory no longer shrinks what a request may use.
        try t.expectEqual(quiet, busy);
        // Raising the declared limit never lowers what a request may use.
        try t.expect(quiet >= prev_quiet);
        prev_quiet = quiet;
    }
}

test "a --wired-margin-gib at or past the declared limit never gives back the whole limit, and is refused at boot" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const ram: u64 = 32 * GiB;
    const limit: u64 = 28_000 * MiB; // this M1's iogpu.wired_limit_mb
    const footprint: u64 = 2 * GiB;
    var prev: u64 = std.math.maxInt(u64);
    for ([_]u64{ 1, 26, 27, 28, 32 }) |margin_gib| {
        const margin = margin_gib * GiB;
        const floor = wiredLimitFloor(limit, ram, margin).?;
        const ceiling = gpuCeilingWithWiredFloor(limit, footprint, 28 * GiB, floor);
        errdefer std.debug.print("--wired-margin-gib {d} under iogpu.wired_limit_mb=28000: floor {d} MiB, ceiling {d} MiB (prev {d} MiB)\n", .{ margin_gib, floor / MiB, ceiling / MiB, prev / MiB });
        // engine-memory-admission: under a declared limit the ceiling IS the limit less the margin.
        try t.expect(ceiling <= limit -| margin);
        // A larger margin never leaves a request more room.
        try t.expect(ceiling <= prev);
        prev = ceiling;
        // One at or past the limit leaves none, and the launch refuses it by name.
        var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
        const c: Ceiling = .{ .declared = limit, .total_ram = ram, .margin = margin, .unplanned = margin, .working_set = limit };
        try t.expectEqual(margin >= limit, wiredMarginRefusal(&buf, c) != null);
    }
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    try t.expect(wiredMarginRefusal(&buf, .{ .declared = null, .total_ram = ram, .margin = 32 * GiB, .unplanned = 32 * GiB, .working_set = limit }) == null);
}

test "RawMemoryReadings: cedeShortfall captures D91/OS-free saturation deficits and Pass 1 extra_others" {
    const t = std.testing;

    // 1. D91 saturation: donor has B=120, floor=60, seen=50, active state=10 -> gpu_active=60, unseen=70,
    //    promised_active=130 > ceiling=120 (saturation deficit D=10). Cedable=60, incoming needs 50.
    const d91: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 130,
        .unseen = 70,
        .os_free = 120,
    };
    // Before ceding, preflight room clamps to 0; naive `target - room_now` would ask 50 and fail by 10!
    try t.expectEqual(@as(u64, 0), d91.project(0).preflightAvailable().bytes.?);
    try t.expect(d91.feasibleWithCedable(50, 60, true));
    const ask_d91 = d91.cedeShortfall(50, 0);
    try t.expectEqual(@as(u64, 60), ask_d91);
    const after_d91 = d91.project(ask_d91);
    try t.expectEqual(@as(u64, 50), after_d91.preflightAvailable().bytes.?);
    try t.expect(after_d91.ceiling.runtime(after_d91.active, after_d91.free) -| after_d91.active >= 50);

    // 2. OS-free saturation: os_free=100 < unseen=110 (saturation deficit D=10), cedable=60, target=50.
    const os_sat: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 120,
        .unseen = 110,
        .os_free = 100,
    };
    try t.expectEqual(@as(u64, 0), os_sat.project(0).preflightAvailable().bytes.?);
    try t.expect(os_sat.feasibleWithCedable(50, 60, false));
    const ask_os = os_sat.cedeShortfall(50, 0);
    try t.expectEqual(@as(u64, 60), ask_os);
    try t.expectEqual(@as(u64, 50), os_sat.project(ask_os).preflightAvailable().bytes.?);

    // 3. Pass 1 extra_others (`mlx_cache + engine_before.held.free = 5`): shortfall rises by 5 so
    //    parked flush runs BEFORE weight allocation instead of under-budgeting `static_bill.open`.
    const with_pool: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 100,
        .unseen = 50,
        .os_free = 120,
    };
    try t.expectEqual(@as(u64, 30), with_pool.cedeShortfall(50, 0));
    try t.expectEqual(@as(u64, 35), with_pool.cedeShortfall(50, 5));
}

test "cadenceInflightBytes saturates instead of overflowing on huge MLX_MAX_MB_PER_BUFFER" {
    const t = std.testing;
    const sat = std.math.maxInt(u64) / 8;
    try t.expectEqual(sat, cadenceInflightBytes(std.math.maxInt(u64)));
    // Past 2^64 / (9 * 2^20) (~1.95e12) where `* 9` overflows, and past 2^44 where `* (1 << 20)` overflows.
    try t.expectEqual(sat, cadenceInflightBytes(2_000_000_000_000));
    try t.expectEqual(sat, cadenceInflightBytes(20_000_000_000_000));
    try t.expect(sat >= cadenceInflightBytes(1_000_000_000_000));
}

test "S6 billMarginFor: measured G17 Max/Ultra drops to 128 MiB while <=32 GiB and unmeasured GPUs keep 256 MiB" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const os: device.Os = .{ .major = 27, .minor = 0 };

    // Measured M5 Ultra (applegpu_g17d, 256 GiB) and M5 Max (applegpu_g17s, 64 / 128 GiB).
    const g17d = billMarginFor(device.Profile.from("applegpu_g17d", os, false), 256 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17d.bytes);
    try t.expectEqual(BillMarginSource.measured_g17d, g17d.source);

    const g17s_128 = billMarginFor(device.Profile.from("applegpu_g17s", os, false), 128 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17s_128.bytes);
    try t.expectEqual(BillMarginSource.measured_g17s, g17s_128.source);

    const g17s_64 = billMarginFor(device.Profile.from("applegpu_g17s", os, false), 64 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17s_64.bytes);
    try t.expectEqual(BillMarginSource.measured_g17s, g17s_64.source);

    // 32 GiB and smaller Macs ALWAYS keep conservative 256 MiB (even if paired with G17).
    for ([_][]const u8{ "applegpu_g13c", "applegpu_g14s", "applegpu_g16s", "applegpu_g17s", "applegpu_g17d" }) |arch| {
        for ([_]u64{ 16 * GiB, 24 * GiB, 32 * GiB }) |ram| {
            const m = billMarginFor(device.Profile.from(arch, os, false), ram);
            try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, m.bytes);
            try t.expectEqual(BillMarginSource.conservative_tight_ram, m.source);
        }
    }

    // Unmeasured generations (M1/M2/M3/M4, future untested G18, unknown arch), base/mobile G17 classes, and unread RAM (0) keep 256 MiB.
    for ([_][]const u8{ "applegpu_g13c", "applegpu_g13d", "applegpu_g14s", "applegpu_g15d", "applegpu_g16s", "applegpu_g16d", "applegpu_g17g", "applegpu_g17p", "applegpu_g17c", "applegpu_g17", "applegpu_g18d", "" }) |arch| {
        const m = billMarginFor(device.Profile.from(arch, os, false), 128 * GiB);
        try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, m.bytes);
        try t.expectEqual(BillMarginSource.conservative_unmeasured, m.source);
    }
    const zero_ram = billMarginFor(device.Profile.from("applegpu_g17d", os, false), 0);
    try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, zero_ram.bytes);
    try t.expectEqual(BillMarginSource.conservative_unmeasured, zero_ram.source);

    // Override seam works and restores cleanly.
    const saved = bill_margin_override;
    defer bill_margin_override = saved;
    bill_margin_override = 192 << 20;
    try t.expectEqual(@as(u64, 192 << 20), billMarginBytes());
    try t.expectEqual(BillMarginSource.override, billMarginNow().source);
    bill_margin_override = null;
    try t.expect(billMarginBytes() == MEASURED_G17_BILL_MARGIN_BYTES or billMarginBytes() == DEFAULT_BILL_MARGIN_BYTES);
}

test "ceilingOffline matches wired limit floor and working set without live GPU reads" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const c_decl = ceilingOffline(240 * GiB, 256 * GiB, 240 * GiB, 0, 0);
    try t.expectEqual(@as(?u64, 240 * GiB - GPU_FLOOR_SLACK_BYTES), c_decl.floor());
    try t.expectEqual(240 * GiB - GPU_FLOOR_SLACK_BYTES, c_decl.planning());

    const c_undecl = ceilingOffline(null, 32 * GiB, 24 * GiB, 0, 0);
    try t.expectEqual(@as(?u64, null), c_undecl.floor());
    try t.expectEqual(24 * GiB, c_undecl.planning());
}

test "RawMemoryReadings.project preserves exhausted-to-0 OS/process free RAM without treating it as unread" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;

    // 1. OS free RAM succeeds (25 GiB) while unseen ledger holds 30 GiB and GPU working set still has 80 GiB room:
    //    projected free RAM saturates to 0 and MUST bind preflightAvailable() to 0 (never jump to 80 GiB!).
    const sat_os: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB, .declared = 90 * GiB, .total_ram = 128 * GiB, .unplanned = GiB },
        .promised_active = 20 * GiB,
        .unseen = 30 * GiB,
        .os_free = 25 * GiB,
    };
    const proj_sat = sat_os.project(0);
    try t.expectEqual(@as(u64, 0), proj_sat.free);
    try t.expect(proj_sat.free_known);
    const av_sat = proj_sat.preflightAvailable();
    try t.expectEqual(@as(?u64, 0), av_sat.free);
    try t.expectEqual(@as(?u64, 0), av_sat.bytes);
    try t.expectEqual(SushiAvailable.Bound.free_ram, av_sat.bound());
    try t.expect(!sat_os.feasibleWithCedable(10 * GiB, 0, false));
    try t.expect(!sat_os.feasibleWithCedable(10 * GiB, 0, true));

    // Monotonic boundary: 1 byte above held gives 1 byte available; at held gives 0 (never jumps to GPU room).
    var edge = sat_os;
    edge.os_free = 30 * GiB + 1;
    try t.expectEqual(@as(?u64, 1), edge.project(0).preflightAvailable().bytes);
    edge.os_free = 30 * GiB;
    try t.expectEqual(@as(?u64, 0), edge.project(0).preflightAvailable().bytes);

    // 2. Per-process jetsam headroom (`proc_free > 0`) saturating to 0 MUST NOT fall through to host `os_free`.
    const sat_proc: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB },
        .promised_active = 20 * GiB,
        .unseen = 30 * GiB,
        .os_free = 50 * GiB,
        .proc_free = 25 * GiB,
    };
    const av_proc = sat_proc.project(0).preflightAvailable();
    try t.expectEqual(@as(?u64, 0), av_proc.free);
    try t.expectEqual(@as(?u64, 0), av_proc.bytes);
    try t.expectEqual(SushiAvailable.Bound.free_ram, av_proc.bound());

    // 3. Unread OS free query (`os_free == 0`) stays unread (`free == null`) even when donor parked_reclaim > 0.
    const unread_os: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB },
        .promised_active = 20 * GiB,
        .unseen = 10 * GiB,
        .os_free = 0,
    };
    const proj_unread = unread_os.project(15 * GiB);
    try t.expectEqual(@as(u64, 0), proj_unread.free);
    try t.expect(!proj_unread.free_known);
    const av_unread = proj_unread.preflightAvailable();
    try t.expectEqual(@as(?u64, null), av_unread.free);
    try t.expectEqual(@as(?u64, 95 * GiB), av_unread.bytes);

    // 4. Hand-built FitReadings omitting `.free` preserves unread `.free == null` default behavior.
    const literal: FitReadings = .{ .ceiling = .{ .working_set = 40 * GiB }, .active = 12 * GiB };
    try t.expectEqual(@as(?u64, null), literal.preflightAvailable().free);
    try t.expectEqual(@as(?u64, 28 * GiB), literal.preflightAvailable().bytes);
}

test "physicalMemoryCeiling and feasibleWithCedable treat unread free_system == 0 as unknown working_set" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // Unread OS query (free_system == 0) falls back to working_set_limit instead of collapsing to mlx_footprint.
    try t.expectEqual(@as(u64, 96 * GiB), physicalMemoryCeiling(96 * GiB, 16 * GiB, 0));
    try t.expectEqual(@as(u64, 96 * GiB), (Ceiling{ .working_set = 96 * GiB }).runtimeWithFree(16 * GiB, null));
    // Known exhausted 0 (free_known == true after subtracting unseen) still caps at footprint.
    try t.expectEqual(@as(u64, 16 * GiB), (Ceiling{ .working_set = 96 * GiB }).runtimeWithFree(16 * GiB, 0));

    const unread: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 96 * GiB, .total_ram = 128 * GiB },
        .promised_active = 0,
        .cache = 0,
        .unseen = 0,
        .os_free = 0,
    };
    try t.expect(unread.feasibleWithCedable(30 * GiB, 0, true));
}

test "RawMemoryReadings: iOS proc_free > os_free stays consistent across cedeShortfall, feasibleWithCedable, and runtimeWithFree" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const raw: RawMemoryReadings = .{
        .ceiling = .{ .declared = null, .total_ram = 512 * GiB, .unplanned = 16 * GiB, .working_set = 154 * GiB },
        .promised_active = 99 * GiB,
        .cache = 9 * GiB,
        .unseen = 11 * GiB,
        .lent = 3 * GiB,
        .os_free = 5 * GiB,
        .proc_free = 56 * GiB,
    };
    const target = 75 * GiB;
    const cedable = 83 * GiB;
    try t.expect(raw.feasibleWithCedable(target, cedable, true));
    const ask = raw.cedeShortfall(target, 0);
    const after = raw.project(@min(ask, cedable));
    const fit_room = after.ceiling.runtimeWithFree(after.active +| after.cache, after.effectiveFree()) -| after.active;
    try t.expect(fit_room >= target);
    try t.expect(after.preflightAvailable().bytes.? >= target);
}

test "promisedActive avoids double-counting physically-allocated static-ledger .state once live_seen is published" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const base_unseen = ledger_mod.unseenBeside(null);
    var l_a: ledger_mod.Ledger = .{};
    defer l_a.letGo();

    l_a.setBudget(80 * GiB);
    try l_a.reserve(.weights, 40 * GiB, null);
    l_a.terms = .{ .per_token = 1024 };
    l_a.sealFloor(40 * GiB, 1024, 65536, 60 * GiB);
    l_a.holdWhole(40 * GiB);
    try l_a.reserve(.state, 20 * GiB, null);
    // Before physical allocation, unallocated .state stays protected in unseen.
    try t.expectEqual(@as(u64, 40 * GiB), l_a.unseenNow());

    const saved_active = gpu_mem.active_bytes_override;
    const saved_cache = gpu_mem.cache_bytes_override;
    const saved_ceil = static_ceiling_override;
    const saved_wired = wired_limit_mb_override;
    const saved_avail = metrics.available_mem_override;
    defer {
        gpu_mem.active_bytes_override = saved_active;
        gpu_mem.cache_bytes_override = saved_cache;
        static_ceiling_override = saved_ceil;
        wired_limit_mb_override = saved_wired;
        metrics.available_mem_override = saved_avail;
    }

    // Once Model A allocates 20 GiB of live KV/state (already in gpu_mem.activeBytes()), live_seen deducts it from unseen.
    l_a.setLiveSeen(20 * GiB);
    try t.expectEqual(@as(u64, 20 * GiB), l_a.unseenNow());

    gpu_mem.active_bytes_override = 80 * GiB; // Model A weights (40) + Model A live KV (20) + Model B weights (20)
    gpu_mem.cache_bytes_override = 0;
    static_ceiling_override = 115 * GiB;
    wired_limit_mb_override = 0;
    metrics.available_mem_override = 35 * GiB;

    var cfg_b = model_mod.ModelConfig{ .model_type = "mimo_v2" };
    const promised = promisedActive(gpu_mem.activeBytes(), &cfg_b);
    const ceil = currentGpuMemoryCeiling(gpu_mem.activeBytes());
    const avail_b = ceil -| promised;
    try t.expectEqual(@as(u64, 100 * GiB), promised);
    try t.expectEqual(@as(u64, 15 * GiB), avail_b);
    l_a.letGo();
    try t.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}
