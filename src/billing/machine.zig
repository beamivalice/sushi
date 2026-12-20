//! Machine limits, declared wired ceiling, GPU floor, command-buffer cadence, raw/fit memory readings,
//! promised active bytes, available bytes, and settle waits (MLX-free, host tier).
const std = @import("std");
const device = @import("sushi_device");
const model_mod = @import("../model.zig");
const log = @import("../log.zig");
const model_settings = @import("../model_settings.zig");
const metrics = @import("../status.zig");
const gpu_mem = @import("../gpu_mem.zig");
const ledger_mod = @import("ledger.zig");
const launch_state = @import("../server_state.zig");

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
    const n = @import("../flag_value.zig").parseDigits(u32, raw) orelse return error.InvalidWiredMargin;
    if (n < model_settings.wired_margin_gib_min or n > model_settings.wired_margin_gib_max) return error.InvalidWiredMargin;
    return @as(u64, n) << 30;
}

/// GPU memory the wired limit counts that MLX does not own: other processes' Metal allocations
/// (WindowServer, every app with a layer) and the driver's. `AGXAccelerator` "In use system
/// memory" is system-wide, so this is that counter less MLX's active + cache, read once at
/// startup before MLX holds a model (`measureGpuFloor`), and lowered at a load with no model
/// resident (`refreshIdleGpuFloor`). A command buffer fails once MLX's peak
/// passes the wired limit less this floor; above it the counter is elastic.
var gpu_floor_bytes_storage = std.atomic.Value(u64).init(0);
pub const gpu_floor_bytes: *std.atomic.Value(u64) = &gpu_floor_bytes_storage;

/// Bytes reserved for active cache-transfer staging outside any model's static ledger.
/// Hosted here (rank 1) so `RawMemoryReadings`/`FitReadings`/`preflightAvailableNow`,
/// `policy.transferHeadroomNow`/`admissionAvailableFor`, and `static_bill.othersBytes`
/// all deduct the exact same reservation counter without double-lending or DAG cycles.
var transfer_bytes_storage: std.atomic.Value(u64) = .init(0);
pub const transfer_bytes: *std.atomic.Value(u64) = &transfer_bytes_storage;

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
var wired_limit_mb_override_storage: ?u64 = null;
pub const wired_limit_mb_override: *?u64 = &wired_limit_mb_override_storage;

var wired_limit_bytes_cached: std.atomic.Value(u64) = std.atomic.Value(u64).init(0);

var wired_limit_read: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

/// `iogpu.wired_limit_mb` in bytes, read ONCE per process: re-reading it per admission would
/// let the ceiling move under a live request. 0 when the OID is absent. Read through `ceilingNow`.
pub fn wiredLimitBytes() u64 {
    if (wired_limit_mb_override.*) |mb| return mb *| (1024 * 1024);
    if (wired_limit_read.load(.acquire)) return wired_limit_bytes_cached.load(.monotonic);
    var v: u32 = 0;
    var len: usize = @sizeOf(u32);
    const bytes: u64 = if (sysctlbyname("iogpu.wired_limit_mb", @ptrCast(&v), &len, null, 0) == 0)
        @as(u64, v) * 1024 * 1024
    else
        0;
    wired_limit_bytes_cached.store(bytes, .monotonic);
    wired_limit_read.store(true, .release);
    return bytes;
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

/// Test seam: override `billMarginNow()` / `billMarginBytes()`; `null` uses the host GPU profile and RAM.
var bill_margin_override_storage: ?u64 = null;
pub const bill_margin_override: *?u64 = &bill_margin_override_storage;

/// Current host's S6 static-bill margin and its provenance (MLX-free, host-tier safe).
pub fn billMarginNow() BillMargin {
    if (bill_margin_override.*) |v| return .{ .bytes = v, .source = .override };
    return billMarginFor(device.current(), metrics.getTotalMemBytes());
}

/// Current host's S6 static-bill margin in bytes (`billMarginNow().bytes`).
pub fn billMarginBytes() u64 {
    return billMarginNow().bytes;
}

/// Bytes MLX wires beside the owned weights and slabs: the decode buffer pool (`dsv41_pool_bytes`), the one
/// ledger term the owned-bytes count lacks.
pub const USER_WIRE_MARGIN_BYTES: u64 = 1 << 30;

/// RAM a suggested user-wire limit leaves to the rest of the system on Macs over 36 GiB.
const USER_WIRE_RAM_FLOOR_BYTES: u64 = 12_000_000_000;
/// RAM a suggested user-wire limit leaves on <= 36 GiB Macs (matches `standardWiredLimitMb`).
const USER_WIRE_SMALL_RAM_FLOOR_BYTES: u64 = 4 << 30;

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
/// less `USER_WIRE_RAM_FLOOR_BYTES`, or 4 GiB on `<= 36 GiB` Macs; `total_ram` 0 is unread). Every sysctl a refusal or warning suggests comes from it.
pub fn wiredLimitMbThatFits(needed: u64, beside: u64, total_ram: u64) ?u64 {
    const mb = wireLimitMbFor(needed +| beside);
    const floor: u64 = if (total_ram <= 36 << 30) USER_WIRE_SMALL_RAM_FLOOR_BYTES else USER_WIRE_RAM_FLOOR_BYTES;
    if (total_ram > 0 and mb << 20 > total_ram -| floor) return null;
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

    /// The user-wire cap a default budget holds, less its margin. A declared GPU limit at or above the user-wire sysctl
    /// outranks it: Metal keeps pages past that cap resident, only unwired, so `ceiling_cap` governs without subtracting
    /// `user_wire_margin` or blaming `vm.*_user_wire_limit`.
    pub fn wireCap(self: BudgetLimits) u64 {
        if (self.user_wire == 0) return std.math.maxInt(u64);
        if (self.wired_limit > 0 and self.wired_limit >= self.user_wire) return std.math.maxInt(u64);
        return self.user_wire -| self.user_wire_margin;
    }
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

var wired_floor_logged_storage = std.atomic.Value(bool).init(false);
pub const wired_floor_logged: *std.atomic.Value(bool) = &wired_floor_logged_storage;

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
var static_ceiling_override_storage: ?u64 = null;
pub const static_ceiling_override: *?u64 = &static_ceiling_override_storage;

fn staticGpuMemoryCeiling() u64 {
    return static_ceiling_override.* orelse gpu_mem.getGpuWorkingSetLimit();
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
    transfer: u64 = 0,
    os_free: u64 = 0,
    proc_free: u64 = 0,

    pub fn nowFor(static_bill: bool) RawMemoryReadings {
        return .{
            .ceiling = if (static_bill) ceilingNowStatic() else ceilingNow(),
            .promised_active = promisedActive(gpu_mem.activeBytes(), null),
            .cache = gpu_mem.cacheBytes(),
            .unseen = ledger_mod.unseenBeside(null),
            .lent = gpu_mem.lentBytes(),
            .transfer = transfer_bytes.load(.acquire),
            .os_free = metrics.getAvailableMemBytes(),
            .proc_free = metrics.getProcAvailableMemBytes(),
        };
    }

    /// Projects `FitReadings` once ready ledger donors cede `cedable` bytes above their seal floors (D90 amendment).
    /// Idle room (`<= unseen`) reduces `unseen`; excess (`cedable -| unseen`) reclaims flushed donor parked pages.
    /// Active cache-transfer staging (`transfer`) cannot be ceded by ledger donors, so it stays reserved on top.
    pub fn project(raw: RawMemoryReadings, cedable: u64) FitReadings {
        const parked_reclaim = cedable -| raw.unseen;
        const held = raw.lent +| (raw.unseen -| cedable) +| raw.transfer;
        return .{
            .ceiling = raw.ceiling,
            .active = (raw.promised_active -| cedable) +| raw.transfer,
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
        const active_now = raw.promised_active +| raw.transfer;
        var need: u64 = 0;
        if (raw.ceiling.working_set > 0) {
            need = @max(need, (active_now +| target) -| raw.ceiling.working_set);
        }
        if (raw.ceiling.floor()) |f| {
            need = @max(need, (active_now +| target) -| f);
        }
        if (extra_others > 0) {
            const plan_ceil = raw.ceiling.planning();
            if (plan_ceil > 0) {
                need = @max(need, (active_now +| extra_others +| target) -| plan_ceil);
            }
        }
        const held_now = raw.lent +| raw.unseen +| raw.transfer;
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
