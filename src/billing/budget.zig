//! Pure host-tier streaming budget parsers, conflict/deprecation messages, fit checks,
//! RAM-tier defaults, and total-memory budget solver (MLX-free, zero `model_load.zig`).
const std = @import("std");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const ModelConfig = model_mod.ModelConfig;
const model_settings = @import("../model_settings.zig");
const settings_resolve = @import("../settings_resolve.zig");
const log = @import("../log.zig");
const status = @import("../status.zig");
const expert_plan = @import("../expert_plan_types.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const bills_machine = @import("machine.zig");
const bills_refusal = @import("refusal.zig");
const ledger_mod = @import("ledger.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const arch_serve = @import("../arch/handle.zig");
const arch_media = @import("../arch/media.zig");
const arch_kv_offload = @import("../arch/kv_offload.zig");

pub fn parseSsdBudgetGb(raw: []const u8) error{InvalidSsdBudgetGb}!u64 {
    const gb = @import("../flag_value.zig").parseDigits(u64, raw) orelse return error.InvalidSsdBudgetGb;
    if (gb == 0 or gb > 512) return error.InvalidSsdBudgetGb;
    return std.math.mul(u64, gb, 1 << 30) catch return error.InvalidSsdBudgetGb;
}

/// Strict 1-decimal-digit parser for `--memory-budget-gb <N[.d]>`: accepts positive integers (`1..512`)
/// or 1-decimal-digit numbers (`0.1..512.0`), strictly rejecting `<= 0`, `> 512.0`, `> 1` decimal digit,
/// trailing dot (`45.`), leading dot (`.5`), signs (`+`, `-`), underscores, or non-numeric input.
/// Returns exact tenths of GiB (`1..5120`).
pub fn parseMemoryBudgetGbTenths(raw: []const u8) error{InvalidMemoryBudgetGb}!u32 {
    if (raw.len == 0) return error.InvalidMemoryBudgetGb;
    const dot = std.mem.indexOfScalar(u8, raw, '.');
    const whole_slice: []const u8 = if (dot) |d| blk: {
        // Must have at least one digit before '.' and exactly one digit after '.'.
        if (d == 0 or d + 2 != raw.len) return error.InvalidMemoryBudgetGb;
        break :blk raw[0..d];
    } else raw;
    var whole: u64 = 0;
    for (whole_slice) |c| {
        if (c < '0' or c > '9') return error.InvalidMemoryBudgetGb;
        whole = whole * 10 + (c - '0');
        if (whole > 512) return error.InvalidMemoryBudgetGb;
    }
    var frac: u64 = 0;
    if (dot) |d| {
        const fc = raw[d + 1];
        if (fc < '0' or fc > '9') return error.InvalidMemoryBudgetGb;
        frac = fc - '0';
    }
    const tenths = whole * 10 + frac;
    if (tenths == 0 or tenths > bills_refusal.memory_budget_max_tenths) return error.InvalidMemoryBudgetGb;
    return @intCast(tenths);
}

/// Exact bytes for a budget expressed in tenths of GiB: `floor(tenths * GiB / 10)`.
/// Strict 1-decimal-digit parser for `--weight-budget-gb <N[.d]>`, sharing exact tenths semantics with
/// `--memory-budget-gb`.
pub fn parseWeightBudgetGbTenths(raw: []const u8) error{InvalidWeightBudgetGb}!u32 {
    return parseMemoryBudgetGbTenths(raw) catch return error.InvalidWeightBudgetGb;
}

pub fn memoryBudgetTenthsToBytes(tenths: u32) u64 {
    if (tenths == 0) return 0;
    return (@as(u64, tenths) * (1 << 30)) / 10;
}

pub fn parseMemoryBudgetGb(raw: []const u8) error{InvalidMemoryBudgetGb}!u64 {
    return memoryBudgetTenthsToBytes(try parseMemoryBudgetGbTenths(raw));
}

/// Exact smallest tenths of GiB `t` such that `memoryBudgetTenthsToBytes(t) >= bytes`.
pub fn bytesToMemoryBudgetTenthsCeil(bytes: u64) u32 {
    if (bytes == 0) return 0;
    const num: u128 = @as(u128, bytes) * 10;
    const t = std.math.divCeil(u128, num, 1 << 30) catch unreachable;
    return @intCast(@min(t, std.math.maxInt(u32)));
}

pub const budget_flags_conflict_msg = "pass only one of --weight-budget-gb or --ssd-budget-gb";
pub const budget_settings_conflict_msg = "model-settings.json sets both weight_budget_gb and ssd_budget_gb for this model; keep weight_budget_gb and remove ssd_budget_gb";
pub const ssd_budget_flag_deprecated_msg = "warning: --ssd-budget-gb is an alias for --weight-budget-gb; prefer --weight-budget-gb";
pub const ssd_budget_setting_deprecated_msg = "warning: model-settings.json ssd_budget_gb is an alias for weight_budget_gb; prefer weight_budget_gb";
pub const weight_exceeds_memory_msg = "weight budget (--weight-budget-gb / weight_budget_gb) cannot exceed memory budget (--memory-budget-gb / memory_budget_gb)";

/// Rejects duplicate weight budget flags (`--weight-budget-gb` and its legacy alias `--ssd-budget-gb`).
pub fn checkBudgetFlagConflict(weight_budget: u64, ssd_budget_bytes: u64) error{ConflictingBudgetFlags}!void {
    if (weight_budget > 0 and ssd_budget_bytes > 0) return error.ConflictingBudgetFlags;
}

pub fn ssdBudgetAdmits(budget_bytes: u64, kv_bytes: u64, limit: u64) bool {
    return budget_bytes +| kv_bytes <= limit;
}

/// PURE: the `iogpu.wired_limit_mb` value that would admit this plan — quoted by the refusal.
pub fn wiredLimitMbForBudget(budget_bytes: u64, kv_bytes: u64) u64 {
    const MB: u64 = 1024 * 1024;
    return (budget_bytes +| kv_bytes +| (MB - 1)) / MB;
}

pub fn expertStreamingLoadFits(ceiling: u64, active_mem: u64, resident_bytes: u64, cache_bytes: u64, bounce_bytes: u64, fill_peak_bytes: u64, serving_bytes: u64) bool {
    const needed = active_mem +| resident_bytes +| cache_bytes +| bounce_bytes +| fill_peak_bytes +| serving_bytes;
    return needed <= ceiling;
}

/// Transient GPU floor required so at least one image request fits dynamic vision attach + encode:
/// `B_attach + min_img_state_bytes` on D97 ledger arches, or `B_attach + worst_img_encode_scratch + min_img_state_bytes`
/// off-ledger; 0 when dynamic vision is off. Enforced as `@max(serving_floor, vision_transient_floor)` so normal
/// serving budgets convert 100% of freed tower GB into extra expert cache slots while tight boxes hold back the shortfall.
pub fn visionTransientFloorBytes(config: *const model_mod.ModelConfig) u64 {
    return visionTransientFloorBytesImpl(config, null);
}

/// Pure `BillingEnv` variant of `visionTransientFloorBytes`.
pub fn visionTransientFloorBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    return visionTransientFloorBytesImpl(config, env);
}

fn visionTransientFloorBytesImpl(config: *const model_mod.ModelConfig, env_opt: ?bills_policy.BillingEnv) u64 {
    if (!config.vision_dynamic or config.vision_attach_bytes == 0) return 0;
    const min_img_tokens: u64 = @max(@as(u64, 512), @as(u64, arch_media.maxImageRows(arch_media.preproc(config))) +| 256);
    const min_img_state: u64 = if (if (env_opt) |env| bills_ledger.ledgerRequestBeforeLoadEnv(config, min_img_tokens, env) else bills_ledger.ledgerRequestBeforeLoad(config, min_img_tokens)) |bill|
        bill
    else blk: {
        const kv_bits = if (env_opt) |env| bills_policy.defaultKvBitsEnv(config, env) else bills_policy.defaultKvBits(config);
        const sess = if (env_opt) |env| bills_policy.sessionBytesPerTokenEnv(config, kv_bits, env) else bills_policy.sessionBytesPerToken(config, kv_bits);
        break :blk sess *| min_img_tokens +| bills_policy.slotRingBytes(config, kv_bits);
    };
    if (bills_ledger.ledgerArch(config)) {
        return config.vision_attach_bytes +| min_img_state;
    }
    const encode = if (config.expert_vision_encode_bytes > 0)
        config.expert_vision_encode_bytes
    else
        arch_media.largestImageEncodeBytes(config);
    return config.vision_attach_bytes +| encode +| min_img_state;
}

/// What a streamed load must leave under its ceiling beside what it holds: a request's working set at the planned
/// context, the served warm's narrowest chunk (which lends no decoder pool), an image encode, any dynamic-vision
/// transient floor (`@max(serving_floor, vision_transient_floor)`), and the static KV-offload slab pool.
fn expertStreamingBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    const warm = if (bills_ledger.ledgerArch(config)) 0 else bills_policy.warmFloorChunkBytes(config);
    const base_serving = @max(@max(bills_ledger.expertStreamingServingBytes(config), warm), config.expert_vision_encode_bytes);
    return @max(base_serving, visionTransientFloorBytes(config)) +| config.kv_offload_slab_bytes;
}

fn expertStreamingBesideLoadBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    const warm = if (bills_ledger.ledgerArch(config)) 0 else bills_policy.warmFloorChunkBytesEnv(config, env);
    const base_serving = @max(@max(bills_ledger.expertStreamingServingBytesEnv(config, env), warm), config.expert_vision_encode_bytes);
    return @max(base_serving, visionTransientFloorBytesEnv(config, env)) +| config.kv_offload_slab_bytes;
}

/// What a streamed load holds beside its ssd budget: the planned KV, its largest image encode under `--vision`,
/// any dynamic-vision transient floor, and the static KV-offload slab pool (`kv_offload_slab_bytes`) when active.
pub fn expertStreamingBesideBudgetBytes(config: *const model_mod.ModelConfig) u64 {
    const base_serving = bills_ledger.expertStreamingPlannedKvBytes(config) +| config.expert_vision_encode_bytes;
    return @max(base_serving, visionTransientFloorBytes(config)) +| config.kv_offload_slab_bytes;
}

/// Pure `BillingEnv` variant of `expertStreamingBesideBudgetBytes`.
pub fn expertStreamingBesideBudgetBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    const base_serving = bills_ledger.expertStreamingPlannedKvBytesEnv(config, env) +| config.expert_vision_encode_bytes;
    return @max(base_serving, visionTransientFloorBytesEnv(config, env)) +| config.kv_offload_slab_bytes;
}

pub const ExpertCacheRefusal = struct {
    err: error{ SsdBudgetExceedsWiredLimit, ExpertCacheDoesNotFit },
    refusal: bills_refusal.LoadMemoryRefusal,
    /// What it was read against, which the budget it names is priced on.
    readings: bills_machine.FitReadings,
};

/// PURE: the refusal of a streamed load whose ssd budget and planned KV pass the GPU limit as a whole, or whose expert
/// cache, workspace and serving state do not fit the ceiling beside what is loaded; null when it fits.
pub fn expertCacheRefusal(config: *const model_mod.ModelConfig, resident_bytes: u64, r: bills_machine.FitReadings) ?ExpertCacheRefusal {
    if (!config.expert_streaming) return null;
    const c = r.ceiling;
    const declared = c.floor() != null;
    const budget = config.expert_ssd_budget_bytes;
    if (budget > 0) {
        const beside = expertStreamingBesideBudgetBytes(config);
        // The ceiling the preflight and admission read: a declared limit's floor, else Metal's working set.
        const limit = c.planning();
        if (!ssdBudgetAdmits(budget, beside, limit)) return .{
            .err = error.SsdBudgetExceedsWiredLimit,
            .refusal = .{
                .needed = budget +| beside,
                .avail = .{ .bytes = limit, .free = null, .gpu = if (declared) null else limit, .declared = if (declared) limit else null },
                .wired_limit_mb = (c.declared orelse 0) >> 20,
                // The budget is admitted against the limit as a whole, less what stays unplanned under it.
                .wired_beside = c.unplanned,
                .total_ram = c.total_ram,
                .check = .budget,
            },
            .readings = r,
        };
    }
    const eff_free = r.effectiveFree();
    const ceiling = c.runtimeWithFree(r.active +| r.cache, eff_free);
    if (expertStreamingConfigFits(config, ceiling, r.active, resident_bytes)) return null;
    const room = ceiling -| r.active;
    const avail: bills_machine.SushiAvailable = if (declared)
        .{ .bytes = room, .free = null, .declared = room }
    else
        .{ .bytes = room, .free = if (eff_free) |f| r.cache +| f else null, .gpu = c.working_set -| r.active };
    // When the static GPU ceiling (`c.planning()`) holds the load and only transient free RAM binds,
    // classify as `.preflight` so `model_load` runs `settleAvailableBytes` first and honors `--skip-mem-preflight`.
    const static_fits = !declared and expertStreamingConfigFits(config, c.planning(), r.active, resident_bytes);
    const check: bills_refusal.LoadMemoryRefusal.Check = if (static_fits and avail.bound() == .free_ram) .preflight else .fit;
    return .{ .err = error.ExpertCacheDoesNotFit, .refusal = .{
        .needed = expertStreamingFitNeed(config, 0, resident_bytes),
        .avail = avail,
        .wired_limit_mb = (c.declared orelse 0) >> 20,
        .wired_beside = r.active +| c.unplanned,
        .total_ram = c.total_ram,
        .check = check,
    }, .readings = r };
}

/// The live check a streamed load runs once its plan is applied (`FitResolver`).
pub fn expertCacheFitForLoad(config: *const model_mod.ModelConfig, resident_bytes: u64) ?ExpertCacheRefusal {
    return expertCacheRefusal(config, resident_bytes, bills_machine.FitReadings.nowFor(bills_ledger.ledgerArch(config)));
}

/// What the streamed load's fit check holds under its ceiling: `active` and the load's resident, cache, workspace,
/// bounce and the request or warm beside it.
pub fn expertStreamingFitNeed(config: *const model_mod.ModelConfig, active_mem: u64, resident_bytes: u64) u64 {
    return active_mem +| resident_bytes +| config.expert_cache_bytes +| config.expert_bounce_bytes +|
        bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes) +| expertStreamingBesideLoadBytes(config);
}

/// Pure `BillingEnv` variant of `expertStreamingFitNeed`.
pub fn expertStreamingFitNeedEnv(config: *const model_mod.ModelConfig, active_mem: u64, resident_bytes: u64, env: bills_policy.BillingEnv) u64 {
    return active_mem +| resident_bytes +| config.expert_cache_bytes +| config.expert_bounce_bytes +|
        bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes) +| expertStreamingBesideLoadBytesEnv(config, env);
}

pub fn expertStreamingConfigFits(config: *const model_mod.ModelConfig, ceiling: u64, active_mem: u64, resident_bytes: u64) bool {
    return expertStreamingLoadFits(
        ceiling,
        active_mem,
        resident_bytes,
        config.expert_cache_bytes,
        config.expert_bounce_bytes,
        bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes),
        expertStreamingBesideLoadBytes(config),
    );
}

pub fn rowSsdBudgetGb(effective_bytes: u64, setting_gb: u32) u32 {
    if (effective_bytes > 0) return @intCast(effective_bytes >> 30);
    return setting_gb;
}

/// Concrete callback interface for evaluating a streamed load's memory requirement at a candidate budget.
pub const NeedPlanner = struct {
    ctx: ?*const anyopaque = null,
    need_at: *const fn (?*const anyopaque, u64) ?u64,

    pub fn needAt(self: NeedPlanner, budget_bytes: u64) ?u64 {
        return self.need_at(self.ctx, budget_bytes);
    }

    pub fn from(comptime T: type, ptr: *const T) NeedPlanner {
        const Adapter = struct {
            fn call(ctx: ?*const anyopaque, budget_bytes: u64) ?u64 {
                const self: *const T = @ptrCast(@alignCast(ctx.?));
                return self.needAt(budget_bytes);
            }
        };
        return .{ .ctx = @ptrCast(ptr), .need_at = Adapter.call };
    }

    pub fn fromStateless(comptime f: fn (u64) ?u64) NeedPlanner {
        const Adapter = struct {
            fn call(_: ?*const anyopaque, budget_bytes: u64) ?u64 {
                return f(budget_bytes);
            }
        };
        return .{ .ctx = null, .need_at = Adapter.call };
    }
};

/// Concrete callback interface for planning a streamed load's applied config & resident bytes at a candidate budget.
pub const BudgetPlanSource = struct {
    ctx: *const anyopaque,
    plan_at: *const fn (*const anyopaque, u64) ?PlannedBudget,
    beside: u64,
    mtp_on: bool,

    pub fn planAt(self: BudgetPlanSource, budget_bytes: u64) ?PlannedBudget {
        return self.plan_at(self.ctx, budget_bytes);
    }

    pub fn from(comptime T: type, ptr: *const T) BudgetPlanSource {
        const Adapter = struct {
            fn call(ctx: *const anyopaque, budget_bytes: u64) ?PlannedBudget {
                const self: *const T = @ptrCast(@alignCast(ctx));
                return self.planAt(budget_bytes);
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .plan_at = Adapter.call,
            .beside = ptr.beside,
            .mtp_on = ptr.mtp_on,
        };
    }
};

/// PURE: the largest whole-GiB ssd budget below `budget` whose streamed load fits `avail`, priced by the load's own
/// planner (`planner.needAt(budget_bytes)`, null where it refuses the budget); 0 when none does. Past the planner's
/// smallest budget the need only grows with the budget, so the search halves.
pub fn streamedBudgetThatFitsNeed(budget: u64, avail: u64, planner: NeedPlanner) u64 {
    var lo: u64 = 0;
    const whole: u64 = budget >> 30;
    var hi: u64 = if ((budget & ((1 << 30) - 1)) != 0) whole +| 1 else whole;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const need = planner.needAt(mid << 30);
        if (need == null or need.? <= avail) lo = mid else hi = mid;
    }
    if (lo == 0 or planner.needAt(lo << 30) == null) return 0;
    return lo;
}

/// Compatibility entry point preserving source compatibility for callers passing a planner struct directly.
pub fn streamedBudgetThatFits(budget: u64, avail: u64, planner: anytype) u64 {
    const active = if (comptime @hasDecl(@TypeOf(planner), "prepared")) planner.prepared() else planner;
    return streamedBudgetThatFitsNeed(budget, avail, NeedPlanner.from(@TypeOf(active), &active));
}

/// PURE: the largest weight budget (in tenths of GiB) strictly below `upper_tenths` whose streamed load fits `avail`,
/// priced by the load's own planner (`planner.needAt(budget_bytes)`, null where it refuses the budget); 0 when none does.
pub fn streamedWeightBudgetTenthsThatFitsNeed(upper_tenths: u32, avail: u64, planner: NeedPlanner) u32 {
    if (upper_tenths <= 1) return 0;
    var lo: u32 = 0;
    var hi: u32 = @min(upper_tenths, bills_refusal.memory_budget_max_tenths + 1);
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const need = planner.needAt(memoryBudgetTenthsToBytes(mid));
        if (need == null or need.? <= avail) lo = mid else hi = mid;
    }
    if (lo == 0 or planner.needAt(memoryBudgetTenthsToBytes(lo)) == null) return 0;
    return lo;
}

pub fn streamedWeightBudgetTenthsThatFits(upper_tenths: u32, avail: u64, planner: anytype) u32 {
    const active = if (comptime @hasDecl(@TypeOf(planner), "prepared")) planner.prepared() else planner;
    return streamedWeightBudgetTenthsThatFitsNeed(upper_tenths, avail, NeedPlanner.from(@TypeOf(active), &active));
}

pub const BudgetMode = enum {
    /// Legacy `--ssd-budget-gb` / `ssd_budget_gb` / RAM default: `bytes` is the weights-only budget.
    weights_only,
    /// Canonical `--memory-budget-gb` / `memory_budget_gb`: `bytes` is the total RAM budget (weights + cache + scratch + serving).
    total_memory,
};

pub const SsdBudgetOrigin = enum { none, flag, model_settings, ram_default };

pub const SsdBudgetChoice = struct {
    bytes: u64,
    origin: SsdBudgetOrigin,
    setting_ignored: bool,
    mode: BudgetMode = .weights_only,
    /// Requested tenths of GiB when `mode == .total_memory` (e.g. 455 = 45.5 GiB); 0 otherwise.
    tenths: u32 = 0,
    /// The `iogpu.wired_limit_mb` that earned a 128 GB Mac the larger default; 0 = none did.
    wired_limit_mb: u64 = 0,
    /// The RAM default holds every routed expert resident (a 32, 36, 48, 64, 192, 256 or 512 GB Mac where it fits).
    resident: bool = false,
    /// When non-null, `kv_offload_slab_bytes` was shrunk (never below `min_slab`) so resident
    /// experts stay resident instead of spilling to SSD expert streaming.
    kv_offload_slab_bytes: ?u64 = null,
    /// Weight budget cap in tenths of GiB (`--weight-budget-gb`, `weight_budget_gb`, or legacy `--ssd-budget-gb`/`ssd_budget_gb`); 0 = uncapped.
    weight_cap_tenths: u32 = 0,
    /// Exact byte equivalent of `weight_cap_tenths` (`memoryBudgetTenthsToBytes`); 0 = uncapped.
    weight_cap_bytes: u64 = 0,
    /// Origin of the active weight budget cap.
    weight_origin: SsdBudgetOrigin = .none,
    /// True when the active weight budget cap came from legacy `--ssd-budget-gb` or `ssd_budget_gb`.
    weight_from_legacy_ssd: bool = false,
};

pub const SolveConstraints = struct {
    max_weights_bytes: ?u64 = null,
    machine_room_bytes: ?u64 = null,
    /// Optional explicit billing environment (null = snapshot live process globals).
    env: ?bills_policy.BillingEnv = null,
};

/// Resolve composable total-memory (`M`) and weight-cap (`W`) budgets across CLI flags and model-settings.json.
/// Each axis resolves independently with CLI > model-settings precedence. Rejects `W > M`.
pub fn resolveBudgetDual(
    cli_mem_tenths: u32,
    cli_weight_tenths: u32,
    cli_ssd_bytes: u64,
    file_mem_tenths: u32,
    file_weight_tenths: u32,
    file_ssd_gb: u32,
    supports_streaming: bool,
) error{WeightBudgetExceedsMemoryBudget}!SsdBudgetChoice {
    const any_setting = file_mem_tenths > 0 or file_weight_tenths > 0 or file_ssd_gb > 0;
    if (!supports_streaming) return .{ .bytes = 0, .origin = .none, .setting_ignored = any_setting };

    const eff_m: u32 = if (cli_mem_tenths > 0) cli_mem_tenths else file_mem_tenths;
    const m_origin: SsdBudgetOrigin = if (cli_mem_tenths > 0) .flag else if (file_mem_tenths > 0) .model_settings else .none;

    var eff_w: u32 = 0;
    var w_bytes: u64 = 0;
    var w_origin: SsdBudgetOrigin = .none;
    var w_legacy = false;
    if (cli_weight_tenths > 0) {
        eff_w = cli_weight_tenths;
        w_bytes = memoryBudgetTenthsToBytes(cli_weight_tenths);
        w_origin = .flag;
    } else if (cli_ssd_bytes > 0) {
        w_bytes = cli_ssd_bytes;
        eff_w = bytesToMemoryBudgetTenthsCeil(cli_ssd_bytes);
        w_origin = .flag;
        w_legacy = true;
    } else if (file_weight_tenths > 0) {
        eff_w = file_weight_tenths;
        w_bytes = memoryBudgetTenthsToBytes(file_weight_tenths);
        w_origin = .model_settings;
    } else if (file_ssd_gb > 0) {
        eff_w = file_ssd_gb *| 10;
        w_bytes = memoryBudgetTenthsToBytes(eff_w);
        w_origin = .model_settings;
        w_legacy = true;
    }

    const m_bytes = memoryBudgetTenthsToBytes(eff_m);
    if (eff_m > 0 and w_bytes > 0 and w_bytes > m_bytes) {
        return error.WeightBudgetExceedsMemoryBudget;
    }

    if (eff_m > 0) {
        return .{
            .bytes = m_bytes,
            .origin = m_origin,
            .setting_ignored = false,
            .mode = .total_memory,
            .tenths = eff_m,
            .weight_cap_tenths = eff_w,
            .weight_cap_bytes = w_bytes,
            .weight_origin = w_origin,
            .weight_from_legacy_ssd = w_legacy,
        };
    }
    if (w_bytes > 0) {
        return .{
            .bytes = w_bytes,
            .origin = w_origin,
            .setting_ignored = false,
            .mode = .weights_only,
            .tenths = eff_w,
            .weight_cap_tenths = eff_w,
            .weight_cap_bytes = w_bytes,
            .weight_origin = w_origin,
            .weight_from_legacy_ssd = w_legacy,
        };
    }
    return .{ .bytes = 0, .origin = .none, .setting_ignored = false };
}

/// Resolve the streaming budget with strict precedence:
/// explicit CLI flag (`--memory-budget-gb` or `--ssd-budget-gb`) overrides any model-settings entry
/// (switching modes cleanly), then model-settings (`memory_budget_gb` or `ssd_budget_gb`), else none (RAM default).
pub fn resolveBudget(
    memory_flag_tenths: u32,
    ssd_flag_bytes: u64,
    memory_setting_tenths: u32,
    ssd_setting_gb: u32,
    streaming: bool,
) SsdBudgetChoice {
    const any_setting = memory_setting_tenths > 0 or ssd_setting_gb > 0;
    if (!streaming) return .{ .bytes = 0, .origin = .none, .setting_ignored = any_setting };
    if (memory_flag_tenths > 0) return .{
        .bytes = memoryBudgetTenthsToBytes(memory_flag_tenths),
        .origin = .flag,
        .setting_ignored = false,
        .mode = .total_memory,
        .tenths = memory_flag_tenths,
    };
    if (ssd_flag_bytes > 0) return .{
        .bytes = ssd_flag_bytes,
        .origin = .flag,
        .setting_ignored = false,
        .mode = .weights_only,
    };
    if (memory_setting_tenths > 0) return .{
        .bytes = memoryBudgetTenthsToBytes(memory_setting_tenths),
        .origin = .model_settings,
        .setting_ignored = false,
        .mode = .total_memory,
        .tenths = memory_setting_tenths,
    };
    if (ssd_setting_gb > 0) return .{
        .bytes = @as(u64, ssd_setting_gb) << 30,
        .origin = .model_settings,
        .setting_ignored = false,
        .mode = .weights_only,
    };
    return .{ .bytes = 0, .origin = .none, .setting_ignored = false };
}

/// The launch flag wins over the per-model setting; a non-streaming model ignores the
/// setting (warned once). 0 bytes with origin `none` leaves the RAM default to the load.
pub fn resolveSsdBudget(flag_bytes: u64, setting_gb: u32, streaming: bool) SsdBudgetChoice {
    return resolveBudget(0, flag_bytes, 0, setting_gb, streaming);
}

pub fn writeRefusalText(buf: ?*[640]u8, len_out: ?*usize, text: []const u8) void {
    const dst = buf orelse return;
    const out = len_out orelse return;
    const n = @min(text.len, dst.len);
    @memcpy(dst[0..n], text[0..n]);
    out.* = n;
}

pub const CheckedBudget = struct {
    budget: SsdBudgetChoice,
    streamed: bool,
};

/// Validates conflicting budget settings, resolves the active streaming budget (CLI > model-settings > none),
/// emits deprecation warnings for legacy `ssd_budget_gb` model settings, and determines whether streaming engages.
pub fn resolveBudgetChecked(
    config: *const ModelConfig,
    memory_budget_tenths: u32,
    ssd_budget_bytes: u64,
    refusal_buf: ?*[640]u8,
    refusal_len: ?*usize,
) error{ConflictingBudgetSettings}!CheckedBudget {
    if (memory_budget_tenths == 0 and ssd_budget_bytes == 0 and config.overrides.budget_settings_conflict) {
        log.err("{s}\n", .{budget_settings_conflict_msg});
        writeRefusalText(refusal_buf, refusal_len, budget_settings_conflict_msg);
        return error.ConflictingBudgetSettings;
    }
    const streaming_budget = resolveBudget(
        memory_budget_tenths,
        ssd_budget_bytes,
        config.overrides.memory_budget_tenths,
        config.overrides.ssd_budget_gb,
        config.supportsExpertStreaming(),
    );
    if (streaming_budget.mode == .weights_only and streaming_budget.origin == .model_settings) {
        log.warnYellow(ssd_budget_setting_deprecated_msg);
    }
    const streamed = expert_plan.expertStreamingEngaged(
        config.supportsExpertStreaming(),
        config.expertStreamingRequired(),
        streaming_budget.bytes,
    );
    return .{ .budget = streaming_budget, .streamed = streamed };
}

/// Validates duplicate weight-budget settings (only when CLI did not override the weight axis), resolves
/// composable `M` and `W` budgets via `resolveBudgetDual`, warns on legacy `ssd_budget_gb` model settings,
/// and determines whether streaming engages.
pub fn resolveBudgetCheckedDual(
    config: *const ModelConfig,
    cli_mem_tenths: u32,
    cli_weight_tenths: u32,
    cli_ssd_bytes: u64,
    refusal_buf: ?*[640]u8,
    refusal_len: ?*usize,
) error{ ConflictingBudgetSettings, WeightBudgetExceedsMemoryBudget }!CheckedBudget {
    if (cli_weight_tenths == 0 and cli_ssd_bytes == 0 and config.overrides.budget_settings_conflict) {
        log.err("{s}\n", .{budget_settings_conflict_msg});
        writeRefusalText(refusal_buf, refusal_len, budget_settings_conflict_msg);
        return error.ConflictingBudgetSettings;
    }
    const streaming_budget = resolveBudgetDual(
        cli_mem_tenths,
        cli_weight_tenths,
        cli_ssd_bytes,
        config.overrides.memory_budget_tenths,
        config.overrides.weight_budget_tenths,
        config.overrides.ssd_budget_gb,
        config.supportsExpertStreaming(),
    ) catch {
        var w_buf: [16]u8 = undefined;
        var m_buf: [16]u8 = undefined;
        var msg_buf: [640]u8 = undefined;
        const eff_m = if (cli_mem_tenths > 0) cli_mem_tenths else config.overrides.memory_budget_tenths;
        const eff_w: u32 = if (cli_weight_tenths > 0)
            cli_weight_tenths
        else if (cli_ssd_bytes > 0)
            bytesToMemoryBudgetTenthsCeil(cli_ssd_bytes)
        else if (config.overrides.weight_budget_tenths > 0)
            config.overrides.weight_budget_tenths
        else
            config.overrides.ssd_budget_gb *| 10;
        const msg = std.fmt.bufPrint(
            &msg_buf,
            "{s}: weight budget {s} GiB exceeds memory budget {s} GiB",
            .{
                weight_exceeds_memory_msg,
                bills_refusal.formatTenthsGb(&w_buf, eff_w),
                bills_refusal.formatTenthsGb(&m_buf, eff_m),
            },
        ) catch weight_exceeds_memory_msg;
        log.err("{s}\n", .{msg});
        writeRefusalText(refusal_buf, refusal_len, msg);
        return error.WeightBudgetExceedsMemoryBudget;
    };
    if (streaming_budget.weight_from_legacy_ssd and streaming_budget.weight_origin == .model_settings) {
        log.warnYellow(ssd_budget_setting_deprecated_msg);
    }
    const streamed = expert_plan.expertStreamingEngaged(
        config.supportsExpertStreaming(),
        config.expertStreamingRequired(),
        streaming_budget.bytes,
    );
    return .{ .budget = streaming_budget, .streamed = streamed };
}

/// The Macs a load picks its own `--ssd-budget-gb` on, by physical RAM.
pub const RamTier = enum {
    gb32,
    gb36,
    gb48,
    gb64,
    gb96,
    gb128,
    gb192,
    gb256,
    gb512,

    fn gib(self: RamTier) u64 {
        return switch (self) {
            .gb32 => 32,
            .gb36 => 36,
            .gb48 => 48,
            .gb64 => 64,
            .gb96 => 96,
            .gb128 => 128,
            .gb192 => 192,
            .gb256 => 256,
            .gb512 => 512,
        };
    }

    /// Whether the tier wants the pack's whole resident need as its default: a Mac that can hold the pack loads it
    /// resident, one that cannot streams at the largest budget its limits and preflight admit.
    fn wantsResident(self: RamTier) bool {
        return switch (self) {
            .gb32, .gb36, .gb48, .gb64, .gb192, .gb256, .gb512 => true,
            .gb96, .gb128 => false,
        };
    }
};

/// The tier `ram_bytes` belongs to, within 3% of its nominal size, or null.
pub fn ramTier(ram_bytes: u64) ?RamTier {
    for (std.enums.values(RamTier)) |tier| {
        const nominal = tier.gib() << 30;
        if (ram_bytes *| 100 >= nominal * 97 and ram_bytes <= nominal * 103 / 100) return tier;
    }
    return null;
}

/// The tier a load with no flag and no setting takes its default budget from: a model that asks for one, on a tiered Mac.
pub fn ramDefaultTierFor(config: *const ModelConfig) ?RamTier {
    if (!config.serve_defaults.ram_budget) return null;
    return ramTier(status.getTotalMemBytes());
}

/// A 128 GB Mac takes the larger default only with the wired limit raised to at least this (`iogpu.wired_limit_mb`).
const wired_limit_for_108: u64 = 120_000 << 20;

pub const RamDefault = struct {
    wired_limit_mb: u64 = 0,
    bytes: u64,
    resident: bool,
    /// What the tier asked for, 0 when the pack cannot load resident on a resident tier.
    wanted_bytes: u64,
    /// The limit that stepped the budget down, empty when nothing did.
    bound_by: []const u8,
    /// When non-null, `kv_offload_slab_bytes` was shrunk (never below `min_slab`) so resident
    /// experts stay resident instead of spilling to SSD expert streaming.
    kv_offload_slab_bytes: ?u64 = null,
};

fn stepDownByFree(d: RamDefault, limits: bills_machine.BudgetLimits, preflight: NeedPlanner) RamDefault {
    const free = limits.free orelse return d;
    if (d.bytes == 0) return d;
    const need = preflight.needAt(d.bytes) orelse return d;
    if (need <= free) return d;
    const fits = streamedBudgetThatFitsNeed(d.bytes, free, preflight);
    if (fits == 0) return d;
    return .{ .bytes = fits << 30, .resident = false, .wanted_bytes = if (d.wanted_bytes > 0) d.wanted_bytes else d.bytes, .bound_by = limits.free_name };
}

/// PURE: the budget a load takes with no flag and no setting. A 96 GB Mac streams at 80 GiB and a 128 GB Mac at
/// 96, or 108 once `iogpu.wired_limit_mb` is at least 120000;
/// 32, 36, 48, 64, 192, 256 and 512 GB Macs load fully resident (`resident_need`, the planner's bytes for it, 0 = the pack cannot)
/// where the limits and the preflight hold it, else at the largest streamed budget they do.
/// A budget the limits cannot hold beside `beside` (the 1M request bill and the image encode) steps down to the
/// largest whole-GiB streamed budget they do, and one whose load needs more than `limits.free` (`preflight.needAt`,
/// the load preflight's need) to the largest the preflight admits; none admitted leaves the preflight to refuse it.
pub fn ramDefaultBudget(tier: RamTier, resident_need: u64, beside: u64, limits: bills_machine.BudgetLimits, preflight: NeedPlanner) RamDefault {
    return stepDownByFree(limitsDefault(tier, resident_need, beside, limits), limits, preflight);
}

/// The default a load takes: the limits' default, stepped down to the largest budget every check the load runs admits
/// on `readings` (`LoadPlannerOf(BudgetPlanSource)`); none admitted leaves it to the load, whose refusal names the budget that fits.
pub fn ramDefaultAtLoad(tier: RamTier, resident_need: u64, beside: u64, limits: bills_machine.BudgetLimits, plan: BudgetPlanSource, readings: bills_machine.FitReadings) RamDefault {
    var at = limits;
    at.free = 0;
    at.free_name = "the memory free at the load";
    const lp = LoadPlannerOf(BudgetPlanSource){ .plan = plan, .readings = readings };
    return ramDefaultBudget(tier, resident_need, beside, at, NeedPlanner.from(LoadPlannerOf(BudgetPlanSource), &lp));
}

/// What a RAM-default load reserves beside a candidate weights budget `B`:
/// - when `--ctx-size` / `ctx_size` is set, the candidate plan's exact concurrent KV + vision encode
///   (`expertStreamingBesideBudgetBytes`);
/// - otherwise (auto context), one full default-context request and `max(1, max_concurrent)` concurrent
///   requests at `min(default_context, AUTO_CONC_FLOOR_TOKENS)` (matching `chooseLedgerPrefillChunk`),
///   plus vision encode, floored at `expertStreamingBesideBudgetBytes`.
/// Reads `config.max_concurrent` after `applyStreamingPlan` so streamed candidates honor `streamedRowsCap`.
pub fn plannedRamDefaultBeside(config: *const ModelConfig) u64 {
    const streamed_cooler: u64 = if (bills_ledger.ledgerArch(config) and bills_ledger.isStreamedExperts(config) and config.expert_cache_bytes > 0)
        bills_ledger.ledgerBesideLoadBytes(config)
    else
        0;
    const budget_beside = expertStreamingBesideBudgetBytes(config);
    if (bills_policy.manualContext(config) > 0) return budget_beside +| streamed_cooler;
    const def_ctx = config.defaultContext();
    const conc: u64 = bills_policy.billedConcurrency(config);
    const auto_conc_floor: u64 = @min(@as(u64, def_ctx), bills_ledger.AUTO_CONC_FLOOR_TOKENS);
    const chunk: u64 = if (config.static_prefill_chunk != 0)
        config.static_prefill_chunk
    else switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| if (b.max_given and !b.raised_by_min)
            @min(b.max, arch_config.staticChunkMax(config))
        else if (b.raised_by_min)
            @min(bills_ledger.effectiveLedgerChunkMax(config, b), arch_config.staticChunkMax(config))
        else
            @min(arch_config.staticChunkMax(config), settings_resolve.chunk_rung_top),
        .refused => @min(arch_config.staticChunkMax(config), settings_resolve.chunk_rung_top),
    };
    const kv_bits = bills_policy.defaultKvBits(config);
    const reqs: u64 = if (bills_ledger.ledgerTermsAt(config, kv_bits, chunk)) |terms|
        if (conc > 1) @max(terms.at(def_ctx), conc *| terms.at(auto_conc_floor)) else terms.at(def_ctx)
    else blk: {
        var probe = config.*;
        probe.expert_streaming = false;
        probe.expert_borrow_bytes = std.math.maxInt(u64) / 2;
        const floor_chunk = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
        const one = bills_ledger.prefillNeededAtChunk(
            &probe,
            def_ctx,
            0,
            kv_bits,
            floor_chunk,
            .{},
        );
        const slot_floor = bills_policy.sessionBytesPerToken(config, kv_bits) *| auto_conc_floor +| bills_policy.slotRingBytes(config, kv_bits);
        const conc_floor = if (conc > 1)
            bills_ledger.prefillNeededAtChunk(&probe, auto_conc_floor, 0, kv_bits, floor_chunk, .{}) +| (conc -| 1) *| slot_floor
        else
            0;
        break :blk @max(one, conc_floor);
    };
    return @max(reqs +| config.expert_vision_encode_bytes +| config.kv_offload_slab_bytes, budget_beside) +| streamed_cooler;
}

/// Plan-aware `ramDefaultBudget`: evaluates `plannedRamDefaultBeside` at each candidate weights budget so
/// streamed step-downs honor `streamedRowsCap` and explicit `--ctx-size` rather than subtracting resident
/// max concurrency at full default context across every tier.
pub fn ramDefaultBudgetForPlan(
    tier: RamTier,
    resident_need: u64,
    resident_beside: u64,
    limits: bills_machine.BudgetLimits,
    plan: BudgetPlanSource,
    preflight: NeedPlanner,
) RamDefault {
    return stepDownByFree(limitsDefaultForPlan(tier, resident_need, resident_beside, limits, plan), limits, preflight);
}

/// Plan-aware `ramDefaultAtLoad`: pairs `limitsDefaultForPlan` with `LoadPlannerOf(BudgetPlanSource)` on `readings`.
pub fn ramDefaultAtLoadForPlan(
    tier: RamTier,
    resident_need: u64,
    resident_beside: u64,
    limits: bills_machine.BudgetLimits,
    plan: BudgetPlanSource,
    readings: bills_machine.FitReadings,
) RamDefault {
    var at = limits;
    at.free = 0;
    at.free_name = "the memory free at the load";
    const lp = LoadPlannerOf(BudgetPlanSource){ .plan = plan, .readings = readings };
    return ramDefaultBudgetForPlan(tier, resident_need, resident_beside, at, plan, NeedPlanner.from(LoadPlannerOf(BudgetPlanSource), &lp));
}

fn evalRamDefaultForConfig(
    cfg: *const ModelConfig,
    geom: *const StreamingGeometry,
    tier: RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    limits: bills_machine.BudgetLimits,
    readings: ?bills_machine.FitReadings,
) RamDefault {
    // A streamed plan's requirement does not read `mtp_on`.
    const plan = PreparedBudgetPlanner{
        .config = cfg,
        .geom = geom.*,
        .vision = load_vision,
        .assistant = assistant_bytes,
        .beside = 0,
        .mtp_on = false,
    };
    const plan_src = BudgetPlanSource.from(PreparedBudgetPlanner, &plan);
    var resident_need: u64 = 0;
    var resident_beside: u64 = 0;
    const unbounded: u64 = 1 << 50;
    if (planFromGeometry(geom, cfg, unbounded, load_vision, assistant_bytes, false) catch null) |p| {
        var probe_cfg = cfg.*;
        applyStreamingPlan(&probe_cfg, p, unbounded);
        resident_beside = plannedRamDefaultBeside(&probe_cfg);
        if (p.resolved.ledger) |led| if (led.resident) {
            resident_need = led.trunk_bytes +| led.mtp_bytes +| led.vision_bytes +| led.pool_bytes +| led.cache_bytes;
        };
    } else {
        resident_beside = plannedRamDefaultBeside(cfg);
    }
    if (readings) |r| {
        return ramDefaultAtLoadForPlan(tier, resident_need, resident_beside, limits, plan_src, r);
    }
    return ramDefaultBudgetForPlan(tier, resident_need, resident_beside, limits, plan_src, NeedPlanner.from(PreparedBudgetPlanner, &plan));
}

fn ramDefaultResidentFits(
    d: RamDefault,
    cfg: *const ModelConfig,
    geom: *const StreamingGeometry,
    load_vision: bool,
    assistant_bytes: u64,
    limits: bills_machine.BudgetLimits,
    readings: ?bills_machine.FitReadings,
) bool {
    if (!d.resident or d.bytes == 0) return false;
    const plan = PreparedBudgetPlanner{
        .config = cfg,
        .geom = geom.*,
        .vision = load_vision,
        .assistant = assistant_bytes,
        .beside = 0,
        .mtp_on = false,
    };
    if (readings) |r| {
        const lp = LoadPlannerOf(BudgetPlanSource){ .plan = BudgetPlanSource.from(PreparedBudgetPlanner, &plan), .readings = r };
        return (lp.needAt(d.bytes) orelse return false) == 0;
    }
    if (limits.free) |free| {
        const need = plan.needAt(d.bytes) orelse return false;
        return need <= free;
    }
    return true;
}

/// Dynamic GPU headroom preserved beside a shrunk resident-priority auto KV slab pool
/// so big-context DSA index keys and `[chunk, visible]` score buffers never crowd the wired ceiling.
pub const resident_kv_slab_headroom_reserve_bytes: u64 = 384 << 20;

fn cappedResidentKvSlab(fit_slab: u64, min_slab: u64, page_bytes: u64) u64 {
    const raw = @max(min_slab, @min(fit_slab / 2, fit_slab -| resident_kv_slab_headroom_reserve_bytes));
    const aligned = raw -| (raw % page_bytes);
    return @max(min_slab, @min(aligned, fit_slab));
}

/// Pure RAM-default solver with resident-expert priority over auto KV-offload slab sizing:
/// evaluates `ramDefaultBudgetForPlan` (or `ramDefaultAtLoadForPlan` when `readings != null`) on
/// `config`. If `tier.wantsResident()` stepped down from resident experts while
/// `config.kv_offload_active and !config.kv_offload_slab_pinned`, shrinks `kv_offload_slab_bytes`
/// to the largest page-aligned size in `[min_slab, planned_slab]` that keeps all experts resident
/// under both `limits` (`hard_cap`) and live `readings` (if provided). Leaves `d` unchanged when
/// resident already fits or cannot fit even at `min_slab`.
pub fn resolveRamDefaultWithKvOffload(
    config: *const ModelConfig,
    geom: *const StreamingGeometry,
    tier: RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    limits: bills_machine.BudgetLimits,
    readings: ?bills_machine.FitReadings,
) RamDefault {
    const base = evalRamDefaultForConfig(config, geom, tier, load_vision, assistant_bytes, limits, readings);
    if (ramDefaultResidentFits(base, config, geom, load_vision, assistant_bytes, limits, readings)) return base;
    if (!tier.wantsResident() or !config.kv_offload_active or config.kv_offload_slab_pinned or config.kv_offload_slab_bytes == 0) return base;
    const floor = arch_kv_offload.minSlabPool(config, @intCast(bills_policy.defaultKvBits(config))) orelse return base;
    const planned_slab = config.kv_offload_slab_bytes;
    if (planned_slab <= floor.min_bytes) return base;

    var probe_cfg = config.*;
    probe_cfg.kv_offload_slab_bytes = floor.min_bytes;
    const at_min = evalRamDefaultForConfig(&probe_cfg, geom, tier, load_vision, assistant_bytes, limits, readings);
    if (!ramDefaultResidentFits(at_min, &probe_cfg, geom, load_vision, assistant_bytes, limits, readings)) return base;

    var lo: u64 = floor.min_bytes / floor.page_bytes;
    var hi: u64 = planned_slab / floor.page_bytes;
    var best = at_min;
    best.kv_offload_slab_bytes = lo * floor.page_bytes;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        probe_cfg.kv_offload_slab_bytes = mid * floor.page_bytes;
        const cand = evalRamDefaultForConfig(&probe_cfg, geom, tier, load_vision, assistant_bytes, limits, readings);
        if (ramDefaultResidentFits(cand, &probe_cfg, geom, load_vision, assistant_bytes, limits, readings)) {
            lo = mid;
            best = cand;
            best.kv_offload_slab_bytes = mid * floor.page_bytes;
        } else {
            hi = mid;
        }
    }
    const target_slab = cappedResidentKvSlab(lo * floor.page_bytes, floor.min_bytes, floor.page_bytes);
    if (target_slab < lo * floor.page_bytes) {
        probe_cfg.kv_offload_slab_bytes = target_slab;
        const capped = evalRamDefaultForConfig(&probe_cfg, geom, tier, load_vision, assistant_bytes, limits, readings);
        if (ramDefaultResidentFits(capped, &probe_cfg, geom, load_vision, assistant_bytes, limits, readings)) {
            var out = capped;
            out.kv_offload_slab_bytes = target_slab;
            return out;
        }
    }
    return best;
}

fn limitsDefaultForPlan(
    tier: RamTier,
    resident_need: u64,
    resident_beside: u64,
    limits: bills_machine.BudgetLimits,
    plan: BudgetPlanSource,
) RamDefault {
    const GiB: u64 = 1 << 30;
    const wanted: u64 = switch (tier) {
        .gb96 => 80 * GiB,
        .gb128 => if (limits.wired_limit >= wired_limit_for_108) 108 * GiB else 96 * GiB,
        .gb32, .gb36, .gb48, .gb64, .gb192, .gb256, .gb512 => resident_need,
    };
    const ceiling_cap = limits.ceiling -| limits.margin;
    const wire_cap = limits.wireCap();
    const hard_cap = @min(ceiling_cap, wire_cap);
    const bound_name = if (wanted == 0) "" else if (wire_cap < ceiling_cap) limits.user_wire_name else limits.ceiling_name;

    if (wanted > 0) {
        if (tier.wantsResident()) {
            if (wanted +| resident_beside <= hard_cap) {
                return .{
                    .bytes = wanted,
                    .resident = true,
                    .wanted_bytes = wanted,
                    .bound_by = "",
                };
            }
        } else {
            const wanted_beside: u64 = if (plan.planAt(wanted)) |at|
                plannedRamDefaultBeside(&at.config)
            else
                resident_beside;
            if (wanted +| wanted_beside <= hard_cap) {
                return .{
                    .bytes = wanted,
                    .resident = false,
                    .wanted_bytes = wanted,
                    .bound_by = "",
                    .wired_limit_mb = if (tier == .gb128 and wanted == 108 * GiB) limits.wired_limit >> 20 else 0,
                };
            }
        }
    }

    const LimitsNeed = struct {
        plan: BudgetPlanSource,
        pub fn needAt(self: @This(), budget_bytes: u64) ?u64 {
            const at = self.plan.planAt(budget_bytes) orelse return null;
            return budget_bytes +| plannedRamDefaultBeside(&at.config);
        }
    };
    const ln = LimitsNeed{ .plan = plan };
    const search_cap = if (wanted > 0 and !tier.wantsResident()) @min(wanted, hard_cap) else hard_cap;
    const max_gib: u64 = (std.math.maxInt(u64) / GiB) - 1;
    const top_gib = @min(search_cap / GiB, max_gib);
    // `plannedRamDefaultBeside` includes `ledgerBesideLoadBytes` only while streamed (`isStreamedExperts`),
    // so `LimitsNeed.needAt` drops across the streamed -> resident transition at `resident_need`. Split the
    // binary search at `res_gib` so each sub-interval is strictly monotonic (#1156).
    var stream_top: u64 = top_gib;
    const res_gib: u64 = if (resident_need > 0)
        @min(std.math.divCeil(u64, resident_need, GiB) catch max_gib, max_gib)
    else
        0;
    if (res_gib > 0 and res_gib <= top_gib) {
        if (plan.planAt(res_gib * GiB)) |at_res| {
            if (at_res.config.expert_resident) {
                if (!tier.wantsResident()) {
                    const res_need_at = res_gib * GiB +| plannedRamDefaultBeside(&at_res.config);
                    if (res_need_at <= hard_cap) {
                        var lo: u64 = res_gib;
                        var hi: u64 = top_gib + 1;
                        while (hi - lo > 1) {
                            const mid = lo + (hi - lo) / 2;
                            const need = ln.needAt(mid * GiB);
                            if (need != null and need.? <= hard_cap) lo = mid else hi = mid;
                        }
                        return .{
                            .bytes = lo * GiB,
                            .resident = false,
                            .wanted_bytes = wanted,
                            .bound_by = bound_name,
                        };
                    }
                }
                stream_top = res_gib - 1;
            }
        }
    }
    const fits_gib = if (stream_top > 0)
        streamedBudgetThatFitsNeed((stream_top + 1) * GiB, hard_cap, NeedPlanner.from(LimitsNeed, &ln))
    else
        0;
    return .{
        .bytes = fits_gib * GiB,
        .resident = false,
        .wanted_bytes = wanted,
        .bound_by = bound_name,
    };
}

fn limitsDefault(tier: RamTier, resident_need: u64, beside: u64, limits: bills_machine.BudgetLimits) RamDefault {
    const GiB: u64 = 1 << 30;
    const wanted: u64 = switch (tier) {
        .gb96 => 80 * GiB,
        .gb128 => if (limits.wired_limit >= wired_limit_for_108) 108 * GiB else 96 * GiB,
        .gb32, .gb36, .gb48, .gb64, .gb192, .gb256, .gb512 => resident_need,
    };
    const by_ceiling = limits.ceiling -| limits.margin -| beside;
    const by_wire = limits.wireCap() -| beside;
    const room = @min(by_ceiling, by_wire);
    if (wanted > 0 and wanted <= room)
        return .{
            .bytes = wanted,
            .resident = tier.wantsResident(),
            .wanted_bytes = wanted,
            .bound_by = "",
            .wired_limit_mb = if (tier == .gb128 and wanted == 108 * GiB) limits.wired_limit >> 20 else 0,
        };
    return .{
        .bytes = room / GiB * GiB,
        .resident = false,
        .wanted_bytes = wanted,
        .bound_by = if (wanted == 0) "" else if (by_wire < by_ceiling) limits.user_wire_name else limits.ceiling_name,
    };
}

/// The load line naming the arm and where the budget came from.
pub fn budgetOriginLine(buf: []u8, choice: SsdBudgetChoice, resident: bool) []const u8 {
    if (choice.mode == .total_memory) {
        var tbuf: [16]u8 = undefined;
        var wbuf: [16]u8 = undefined;
        const ts = bills_refusal.formatTenthsGb(&tbuf, choice.tenths);
        if (choice.weight_cap_tenths > 0) {
            const ws = bills_refusal.formatTenthsGb(&wbuf, choice.weight_cap_tenths);
            const wsrc: []const u8 = switch (choice.weight_origin) {
                .model_settings => "model-settings.json",
                .flag, .ram_default, .none => if (choice.weight_from_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb",
            };
            return (switch (choice.origin) {
                .flag => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (--memory-budget-gb), weight cap {s} GiB ({s})", .{ ts, ws, wsrc }),
                .model_settings => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (model-settings.json), weight cap {s} GiB ({s})", .{ ts, ws, wsrc }),
                .ram_default, .none => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB, weight cap {s} GiB", .{ ts, ws }),
            }) catch "[expert-stream] memory budget";
        }
        return (switch (choice.origin) {
            .flag => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (--memory-budget-gb)", .{ts}),
            .model_settings => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (model-settings.json)", .{ts}),
            .ram_default, .none => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB", .{ts}),
        }) catch "[expert-stream] memory budget";
    }
    const gib = choice.bytes >> 30;
    const is_legacy_ssd = choice.weight_from_legacy_ssd or (choice.tenths == 0 and choice.weight_cap_tenths == 0);
    var tbuf: [16]u8 = undefined;
    const ts: []const u8 = if (choice.tenths > 0)
        bills_refusal.formatTenthsGb(&tbuf, choice.tenths)
    else
        (std.fmt.bufPrint(&tbuf, "{d}", .{gib}) catch "?");
    const label: []const u8 = if (is_legacy_ssd) "ssd budget" else "weight budget";
    const wflag: []const u8 = if (is_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb";
    return (switch (choice.origin) {
        .flag => std.fmt.bufPrint(buf, "[expert-stream] {s} {s} GiB ({s})", .{ label, ts, wflag }),
        .model_settings => std.fmt.bufPrint(buf, "[expert-stream] {s} {s} GiB (model-settings.json)", .{ label, ts }),
        .ram_default => if (resident)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: resident (RAM default)", .{})
        else if (choice.wired_limit_mb > 0)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default, iogpu.wired_limit_mb {d})", .{ gib, choice.wired_limit_mb })
        else
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default)", .{gib}),
        .none => std.fmt.bufPrint(buf, "[expert-stream] {s} {s} GiB", .{ label, ts }),
    }) catch "[expert-stream] ssd budget";
}

/// Why a step-down happened, naming the default, what was chosen and the limit that bound it.
pub fn stepDownLine(buf: []u8, d: RamDefault) []const u8 {
    return std.fmt.bufPrint(buf, "[expert-stream] default ssd budget {d} GiB does not fit {s}; using {d} GiB streamed", .{
        d.wanted_bytes >> 30,
        d.bound_by,
        d.bytes >> 30,
    }) catch "[expert-stream] default ssd budget stepped down";
}

/// The refusal for a load that needs a budget and has no default: names the flag, the setting and the tiered defaults.
pub const budget_required_message = "This checkpoint streams its experts from SSD and needs --memory-budget-gb <n[.d]> or \"memory_budget_gb\" in model-settings.json; with neither, a 32, 36, 48, 64, 192, 256 or 512 GB Mac loads the pack fully resident where its memory holds it and else takes the largest budget that fits, a 96 GB Mac takes 80, and a 128 GB Mac 96 (108 with iogpu.wired_limit_mb at 120000 or more); a Mac of another memory size has no default.";

/// The refusal of a streamed load with no flag, no setting and no RAM tier to take a default from.
pub fn requireBudgetSource(choice: SsdBudgetChoice, tier: ?RamTier) error{ExpertStreamingRequired}!void {
    if (choice.bytes == 0 and tier == null) {
        log.err("{s}\n", .{budget_required_message});
        return error.ExpertStreamingRequired;
    }
}

pub const StreamingPlan = struct {
    layout: expert_plan.quant.Layout,
    /// `vision` is the tower only when the load keeps it.
    split: model_weights.ResidentSplit,
    resolved: ExpertCacheResolution,
    cache: expert_plan.CachePlan,
    vision: VisionCost,
};

/// What the pack's tower costs a streamed load: its weights in the budget, its largest image
/// encode beside it. Slot counts come from the ssd-budget ledger: `slots_without` 0 = no
/// ledger, `slots_with` null = the budget cannot hold the tower.
pub const VisionCost = struct {
    on: bool = false,
    dynamic: bool = false,
    tower_bytes: u64 = 0,
    attach_bytes: u64 = 0,
    encode_bytes: u64 = 0,
    slots_without: u16 = 0,
    slots_with: ?u16 = null,
};

/// Disk-inspected streaming metadata of a pack, built once so any number of budget candidates can be evaluated in memory.
pub const StreamingPack = struct {
    streamed: ModelConfig,
    split: model_weights.ResidentSplit,
    per_expert: u64,
};

/// Budget-invariant streaming geometry computed ONCE from a `CheckpointCatalog` so every
/// `planFromGeometry`, `packFromGeometry`, `solveMemoryBudgetForPack`, `memoryBudgetThatFits`,
/// `streamedBudgetThatFits`, and `bills_refusal.smallestBudgetGb` step is pure O(1) in-memory
/// arithmetic with zero syscalls and zero allocations.
pub const StreamingGeometry = struct {
    layout: expert_plan.quant.Layout,
    raw_split: model_weights.ResidentSplit,
    bill: expert_plan.ExpertBill,
};

/// PURE O(1) in-memory construction of a `StreamingPack` from precomputed `StreamingGeometry` (zero syscalls).
pub fn packFromGeometry(
    geom: *const StreamingGeometry,
    config: *const ModelConfig,
    assistant_bytes: u64,
) StreamingPack {
    const geometry = config.expertGeometry();
    var streamed = config.*;
    // Dynamic-slot reserve: when SUSHI_BILL_CONCURRENT is set, plan worst-case KV
    // for at most that many slots so the expert cache stays resident while the
    // scheduler may admit up to config.max_concurrent requests on actual headroom.
    const billed = bills_policy.billedConcurrency(&streamed);
    if (billed < streamed.max_concurrent) streamed.max_concurrent = @intCast(billed);
    streamed.expert_layout = geom.layout;
    var split = geom.raw_split;
    if (!config.has_vision) split.vision = 0;
    if (!config.stream_mtp_head) split.mtp = 0;
    split.trunk +|= bills_policy.coarseHeadBytes(&streamed) +| bills_policy.streamedRerankCoarseBill(split, &streamed) +|
        bills_policy.fp8ExpertScratchBytes(geom.layout, geometry) +| assistant_bytes +|
        admission.residentExtra(&streamed);
    streamed.expert_shape = geom.bill.shape;
    streamed.expert_shape.all_bytes = split.expertCharge(false, geom.bill.shape.all_bytes);
    streamed.expert_shape.pool_bytes = config.expertPoolBytes();
    streamed.expert_shape.kept_bytes = if (config.expertKeepsScales()) geom.bill.shape.scale_bytes else 0;
    return .{ .streamed = streamed, .split = split, .per_expert = geom.bill.expert_bytes };
}

/// PURE (zero disk I/O): build the `StreamingPlan` for `pack` at weights budget `budget_bytes`.
pub fn planFromPack(pack: *const StreamingPack, budget_bytes: u64, vision: bool) !StreamingPlan {
    var split = pack.split;
    const picked = try resolveStreamedVision(budget_bytes, &pack.streamed, split, pack.per_expert, vision);
    const resident_vision = picked.cost.on and !picked.cost.dynamic;
    if (!resident_vision) split.vision = 0;
    // A budget of 0 (a RAM default the GPU memory limit left no room for) holds no expert cache.
    if (budget_bytes == 0) return error.SsdBudgetBelowResident;
    var geometry = try pack.streamed.checkedExpertGeometry();
    geometry.shape.all_bytes = split.expertCharge(resident_vision, geometry.shape.all_bytes);
    const cache = try expert_plan.cachePlanBytesForGeometry(picked.resolved.cache_bytes, geometry, pack.per_expert);
    return .{ .layout = pack.streamed.expert_layout, .split = split, .resolved = picked.resolved, .cache = cache, .vision = picked.cost };
}

/// PURE O(1) in-memory streaming plan from precomputed `StreamingGeometry` (zero syscalls, zero allocations).
pub fn planFromGeometry(
    geom: *const StreamingGeometry,
    config: *const ModelConfig,
    budget_bytes: u64,
    vision: bool,
    assistant_bytes: u64,
    log_errors: bool,
) !StreamingPlan {
    const pack = packFromGeometry(geom, config, assistant_bytes);
    return planFromPack(&pack, budget_bytes, vision) catch |err| {
        if (log_errors and err == error.SsdBudgetBelowVision) {
            var tbuf: [16]u8 = undefined;
            const ts = bills_refusal.formatTenthsGb(&tbuf, bytesToMemoryBudgetTenthsCeil(budget_bytes));
            log.err("[vision] --ssd-budget-gb {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
                ts,
                @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
            });
        }
        return err;
    };
}

/// Breakdown of a load planned under `--memory-budget-gb` (total RAM budget).
pub const TotalMemoryBreakdown = struct {
    /// Exact weights/cache/scratch budget `W` handed to `applyStreamingPlan` (`expert_ssd_budget_bytes`).
    weights_budget_bytes: u64,
    /// Resident weights (trunk + mtp + vision + beside drafter).
    resident_bytes: u64,
    /// Expert LRU cache bytes (or all routed experts when resident).
    cache_bytes: u64,
    /// Streaming scratch (workspace + selected + bounce + pool + kept scales).
    scratch_bytes: u64,
    /// Non-weight serving/KV/vision/warm overhead (`total_need_bytes -| weights_budget_bytes`).
    serving_bytes: u64,
    /// What a load on the ledger commits beside its weights that is known before it loads
    /// (`bills.ledgerBesideLoadBytes`); 0 off the ledger.
    cooler_bytes: u64 = 0,
    /// Exact binding load requirement: `@max(budget_need, @max(fit_need, preflight_need))` and `cooler_bytes`.
    total_need_bytes: u64,
    budget_need_bytes: u64,
    fit_need_bytes: u64,
    preflight_need_bytes: u64,
    slots_per_layer: u16,
    resident: bool,
    /// Prefill chunk rung reserved in `cooler_bytes` (`bills_ledger.streamedLedgerArenaChunk`); 0 off the ledger.
    reserved_chunk: u32 = 0,
    /// Actual arena bytes billed inside `cooler_bytes` (aliased floor or unaliased mount fallback); 0 off the ledger.
    reserved_arena_bytes: u64 = 0,
    /// Marginal expert slots/layer traded relative to a bare `b.min` arena floor to preserve `reserved_chunk` (#1156).
    slots_traded_for_chunk: u16 = 0,
};

pub const TotalMemoryEval = struct {
    plan: StreamingPlan,
    config: ModelConfig,
    resident: u64,
    breakdown: TotalMemoryBreakdown,
};

pub const TotalMemorySolve = union(enum) {
    fits: TotalMemoryEval,
    too_small: struct {
        /// True when text-only (`--no-vision`) fits `total_budget_bytes`, so the vision tower pushed it over.
        below_vision: bool,
        floor: TotalMemoryBreakdown,
        min_tenths: u32,
        below_weight_budget: bool = false,
        min_weight_tenths: u32 = 0,
    },
};

/// PURE: evaluate a candidate weights budget `W` against all three load checks (budget check, fit check without active,
/// and preflight check) with optional solver constraints (dual weight cap, machine room for tail-aliasing mount guard).
/// Returns null if `W` cannot plan the minimum expert cache / tower.
pub fn evaluateWeightsBudgetWith(
    pack: *const StreamingPack,
    weights_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    constraints: SolveConstraints,
) ?TotalMemoryEval {
    const plan = planFromPack(pack, weights_budget_bytes, vision) catch return null;
    const led = plan.resolved.ledger orelse return null;
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, weights_budget_bytes);
    const env = constraints.env orelse bills_policy.BillingEnv.fromProcess();
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const weights = resident +| beside_drafter;
    const budget_need = weights_budget_bytes +| expertStreamingBesideBudgetBytesEnv(&planned, env);
    const fit_need = expertStreamingFitNeedEnv(&planned, 0, resident, env);
    const preflight_need = bills_ledger.loadRequirementBytesEnv(&planned, weights, mtp_on, 0, env);
    const is_ledger = bills_ledger.ledgerArch(&planned);
    const reserved_c: u32 = if (is_ledger) bills_ledger.streamedLedgerArenaChunkEnv(&planned, env) else 0;
    var reserved_arena_bytes: u64 = 0;
    const cooler: u64 = if (is_ledger) blk: {
        var arena_bytes = bills_ledger.ledgerArenaFloorBytesForChunkEnv(&planned, reserved_c, env);
        if (constraints.machine_room_bytes) |room| {
            if (bills_ledger.canTailAliasNow(&planned)) {
                const kv = bills_policy.defaultKvBitsEnv(&planned, env);
                // Guard the reserved chunk rung (`<= 4096` by default, or `b.min` when `--prefill-chunk-min`
                // asks higher) against tail-alias mount-room inversions as M approaches `room`.
                const unaliased_arena = bills_policy.warmChunkPeakBytesEnv(&planned, kv, reserved_c, env);
                const est_open_mount_room = room -| weights_budget_bytes -| planned.kv_offload_slab_bytes;
                if (unaliased_arena > est_open_mount_room) {
                    arena_bytes = @max(arena_bytes, unaliased_arena);
                }
            }
        }
        reserved_arena_bytes = arena_bytes;
        break :blk bills_ledger.ledgerBesideLoadBytesForEnv(&planned, arena_bytes, env);
    } else 0;
    const off_ledger_chunk: u32 = if (!is_ledger and planned.expert_streaming)
        bills_ledger.streamedOffLedgerArenaChunkEnv(&planned, env)
    else
        0;
    const off_ledger_delta: u64 = if (off_ledger_chunk > 0) blk: {
        var bbuf: [256]u8 = undefined;
        const billed_base: u32 = switch (bills_ledger.prefillChunkBoundsEnv(&bbuf, &planned, env)) {
            .bounds => |b| bills_ledger.perRequestFloorWidthEnv(&planned, env) orelse (if (b.max_given) b.max else b.min),
            .refused => bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
        };
        if (off_ledger_chunk <= billed_base) break :blk 0;
        const kv = bills_policy.defaultKvBitsEnv(&planned, env);
        break :blk bills_policy.warmChunkPeakBytesEnv(&planned, kv, off_ledger_chunk, env) -| bills_policy.warmChunkPeakBytesEnv(&planned, kv, billed_base, env);
    } else 0;
    const reserved_chunk: u32 = if (is_ledger)
        reserved_c
    else
        off_ledger_chunk;
    const total_need = @max(budget_need, @max(fit_need, preflight_need)) +| cooler +| off_ledger_delta;
    const scratch = led.workspace_bytes +| led.selected_bytes +| led.bounce_bytes +| led.pool_bytes +| led.kept_bytes;
    return .{
        .plan = plan,
        .config = planned,
        .resident = resident,
        .breakdown = .{
            .weights_budget_bytes = weights_budget_bytes,
            .resident_bytes = weights,
            .cache_bytes = led.cache_bytes,
            .scratch_bytes = scratch,
            .serving_bytes = total_need -| weights_budget_bytes,
            .cooler_bytes = cooler,
            .total_need_bytes = total_need,
            .budget_need_bytes = budget_need,
            .fit_need_bytes = fit_need,
            .preflight_need_bytes = preflight_need,
            .slots_per_layer = plan.cache.slots_per_layer,
            .resident = led.resident,
            .reserved_chunk = reserved_chunk,
            .reserved_arena_bytes = reserved_arena_bytes,
        },
    };
}

/// PURE: evaluate a candidate weights budget `W` against all three load checks (budget check, fit check without active,
/// and preflight check). Returns null if `W` cannot plan the minimum expert cache / tower.
pub fn evaluateWeightsBudget(
    pack: *const StreamingPack,
    weights_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
) ?TotalMemoryEval {
    return evaluateWeightsBudgetWith(pack, weights_budget_bytes, vision, beside_drafter, mtp_on, .{});
}

fn fitResidentKvSlabForBudget(
    pack: *const StreamingPack,
    w_resident: u64,
    total_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    constraints: SolveConstraints,
) ?TotalMemoryEval {
    const env = constraints.env orelse bills_policy.BillingEnv.fromProcess();
    var pinned_constraints = constraints;
    pinned_constraints.env = env;
    const floor = arch_kv_offload.minSlabPool(&pack.streamed, @intCast(bills_policy.defaultKvBitsEnv(&pack.streamed, env))) orelse return null;
    const planned_slab = pack.streamed.kv_offload_slab_bytes;
    if (planned_slab <= floor.min_bytes) return null;

    var probe = pack.*;
    probe.streamed.kv_offload_slab_bytes = floor.min_bytes;
    const min_ev = evaluateWeightsBudgetWith(&probe, w_resident, vision, beside_drafter, mtp_on, pinned_constraints) orelse return null;
    if (min_ev.breakdown.total_need_bytes > total_budget_bytes) return null;

    var lo: u64 = floor.min_bytes / floor.page_bytes;
    var hi: u64 = planned_slab / floor.page_bytes;
    var best = min_ev;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        probe.streamed.kv_offload_slab_bytes = mid * floor.page_bytes;
        if (evaluateWeightsBudgetWith(&probe, w_resident, vision, beside_drafter, mtp_on, pinned_constraints)) |ev| {
            if (ev.breakdown.total_need_bytes <= total_budget_bytes) {
                lo = mid;
                best = ev;
                continue;
            }
        }
        hi = mid;
    }
    const target_slab = cappedResidentKvSlab(lo * floor.page_bytes, floor.min_bytes, floor.page_bytes);
    if (target_slab < lo * floor.page_bytes) {
        probe.streamed.kv_offload_slab_bytes = target_slab;
        if (evaluateWeightsBudgetWith(&probe, w_resident, vision, beside_drafter, mtp_on, pinned_constraints)) |ev| {
            if (ev.breakdown.total_need_bytes <= total_budget_bytes) return ev;
        }
    }
    return best;
}

/// PURE: given total RAM budget `total_budget_bytes` (`--memory-budget-gb`) and optional `constraints`
/// (composable `--weight-budget-gb` cap and `machine_room_bytes` tail-aliasing mount guard), find the largest
/// whole-slot weights budget `W <= min(total_budget_bytes, max_weights_bytes)` whose full load requirement is
/// `<= total_budget_bytes`. Stops at the exact resident cap when all experts + serving fit.
pub fn solveMemoryBudgetForPackWith(
    pack: *const StreamingPack,
    total_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    constraints_in: SolveConstraints,
) !TotalMemorySolve {
    const env = constraints_in.env orelse bills_policy.BillingEnv.fromProcess();
    var constraints = constraints_in;
    constraints.env = env;
    const layers = std.math.cast(u16, pack.streamed.expertLayerCount()) orelse return error.InvalidExpertGeometry;
    const experts = std.math.cast(u16, pack.streamed.keptExperts()) orelse return error.InvalidExpertGeometry;
    const top_k = std.math.cast(u16, pack.streamed.num_experts_per_tok) orelse return error.InvalidExpertGeometry;
    const per_expert: u64 = pack.per_expert;
    if (layers == 0 or experts == 0 or top_k == 0 or per_expert == 0) return error.InvalidExpertGeometry;
    var shape = expert_plan.servedShape(try pack.streamed.checkedExpertGeometry(), pack.streamed.expert_shape);
    const resident_vision = vision and !pack.streamed.vision_dynamic;
    shape.all_bytes = pack.split.expertCharge(resident_vision, shape.all_bytes);
    const vision_bytes: u64 = if (resident_vision) pack.split.vision else 0;
    const mtp_bytes: u64 = if (pack.streamed.stream_mtp_head) pack.split.mtp else 0;
    const trunk_bytes: u64 = pack.split.trunk;

    // 1. Resident cap: eligible only if uncapped or `w_resident <= max_weights_bytes`.
    const resident_beside = trunk_bytes +| mtp_bytes +| vision_bytes +| shape.pool_bytes;
    const w_resident: ?u64 = if (shape.all_bytes > 0) resident_beside +| shape.all_bytes else null;
    const res_eligible = if (w_resident) |wr|
        (constraints.max_weights_bytes == null or wr <= constraints.max_weights_bytes.?)
    else
        false;
    const res_eval: ?TotalMemoryEval = if (res_eligible)
        evaluateWeightsBudgetWith(pack, w_resident.?, vision, beside_drafter, mtp_on, constraints)
    else
        null;
    if (res_eval) |re| {
        if (re.breakdown.total_need_bytes <= total_budget_bytes) {
            return .{ .fits = re };
        }
        // Resident-expert priority over oversized auto KV slab pool: never evict resident MoE experts
        // to SSD solely to grow `kv_offload_slab_bytes` above its static admission floor (`min_slab`).
        if (pack.streamed.kv_offload_active and !pack.streamed.kv_offload_slab_pinned and pack.streamed.kv_offload_slab_bytes > 0) {
            if (fitResidentKvSlabForBudget(pack, w_resident.?, total_budget_bytes, vision, beside_drafter, mtp_on, constraints)) |shrunk| {
                return .{ .fits = shrunk };
            }
        }
    }

    // PAIR1 reads directly into page-rounded per-layer slabs, without staging.
    const workspace_bytes = try expert_plan.workspaceBytes(experts, per_expert, shape);
    const staging = if (shape.pair1_slabs != null) 0 else @as(u64, @min(top_k, experts)) *| per_expert +| expert_plan.BOUNCE_BYTES;
    const fixed = trunk_bytes +| mtp_bytes +| vision_bytes +| workspace_bytes +| staging +| shape.pool_bytes +| shape.kept_bytes;
    const ladder = expert_plan.SlotLadder{ .shape = shape, .experts = experts, .per_slot = @as(u64, layers) *| per_expert };
    const min_slots: u64 = @max(@as(u64, 2), std.math.divCeil(u64, shape.layer_floor_bytes, per_expert) catch unreachable);
    const min_streamed_w = fixed +| ladder.bytes(min_slots);
    var max_slots: u64 = experts;
    var has_streamed_floor = min_slots <= max_slots;
    var weight_cap_blocked = false;
    var min_weight_tenths: u32 = 0;

    if (constraints.max_weights_bytes) |cap| {
        if (cap <= fixed) {
            has_streamed_floor = false;
            weight_cap_blocked = true;
            min_weight_tenths = bytesToMemoryBudgetTenthsCeil(min_streamed_w);
        } else {
            max_slots = @min(max_slots, ladder.fit(cap - fixed));
            if (min_slots > max_slots) {
                has_streamed_floor = false;
                weight_cap_blocked = true;
                min_weight_tenths = bytesToMemoryBudgetTenthsCeil(min_streamed_w);
            }
        }
    }

    if (has_streamed_floor) {
        if (w_resident) |wr| {
            if (fixed >= wr) {
                has_streamed_floor = false;
            } else {
                const under_res = ladder.fit(wr - 1 - fixed);
                max_slots = @min(max_slots, under_res);
                has_streamed_floor = min_slots <= max_slots;
            }
        }
    }

    const floor_eval: ?TotalMemoryEval = if (has_streamed_floor)
        evaluateWeightsBudgetWith(pack, min_streamed_w, vision, beside_drafter, mtp_on, constraints)
    else
        null;

    if (floor_eval) |fe| {
        if (fe.breakdown.total_need_bytes <= total_budget_bytes) {
            var lo: u64 = min_slots;
            var hi: u64 = max_slots;
            var best = fe;
            if (hi > lo) {
                if (evaluateWeightsBudgetWith(pack, fixed +| ladder.bytes(hi), vision, beside_drafter, mtp_on, constraints)) |top_eval| {
                    if (top_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                        return .{ .fits = top_eval };
                    }
                }
                while (hi - lo > 1) {
                    const mid = lo + (hi - lo) / 2;
                    if (evaluateWeightsBudgetWith(pack, fixed +| ladder.bytes(mid), vision, beside_drafter, mtp_on, constraints)) |mid_eval| {
                        if (mid_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                            lo = mid;
                            best = mid_eval;
                            continue;
                        }
                    }
                    hi = mid;
                }
            }
            if (!best.breakdown.resident and bills_ledger.ledgerArch(&best.config)) {
                const floor_min: u32 = switch (settings_resolve.chunkBoundsWith(&best.config, env.resolve_env)) {
                    .bounds => |b| b.min,
                    .refused => bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
                };
                if (best.breakdown.reserved_chunk > floor_min) {
                    var s_floor: u64 = best.breakdown.slots_per_layer;
                    while (s_floor < max_slots) : (s_floor += 1) {
                        const probe_ev = evaluateWeightsBudgetWith(pack, fixed +| ladder.bytes(s_floor + 1), vision, beside_drafter, mtp_on, constraints) orelse break;
                        const floor_cooler = bills_ledger.ledgerBesideLoadBytesForEnv(&probe_ev.config, bills_policy.warmFloorChunkBytesEnv(&probe_ev.config, env), env);
                        const bare_dearest = @max(probe_ev.breakdown.budget_need_bytes, @max(probe_ev.breakdown.fit_need_bytes, probe_ev.breakdown.preflight_need_bytes));
                        if (bare_dearest +| floor_cooler > total_budget_bytes) break;
                    }
                    best.breakdown.slots_traded_for_chunk = @intCast(s_floor -| best.breakdown.slots_per_layer);
                }
            }
            return .{ .fits = best };
        }
    }

    // 3. Even the minimum viable plan exceeds B (or `max_weights_bytes` is below the streamed floor).
    const min_eval: TotalMemoryEval = blk: {
        if (floor_eval) |fe| {
            if (res_eval) |re| {
                break :blk if (re.breakdown.total_need_bytes < fe.breakdown.total_need_bytes) re else fe;
            }
            break :blk fe;
        }
        if (res_eval) |re| break :blk re;
        if (weight_cap_blocked) {
            break :blk evaluateWeightsBudgetWith(pack, min_streamed_w, vision, beside_drafter, mtp_on, constraints) orelse
                return error.SsdBudgetBelowResident;
        }
        return error.SsdBudgetBelowResident;
    };
    const min_tenths = bytesToMemoryBudgetTenthsCeil(min_eval.breakdown.total_need_bytes);
    const below_vision = if (resident_vision and pack.split.vision > 0) blk: {
        const text_only = solveMemoryBudgetForPackWith(pack, total_budget_bytes, false, beside_drafter, mtp_on, constraints) catch break :blk false;
        break :blk text_only == .fits;
    } else false;
    return .{ .too_small = .{
        .below_vision = below_vision,
        .floor = min_eval.breakdown,
        .min_tenths = min_tenths,
        .below_weight_budget = weight_cap_blocked,
        .min_weight_tenths = min_weight_tenths,
    } };
}

/// PURE: given total RAM budget `total_budget_bytes` (`--memory-budget-gb`), find the largest whole-slot weights
/// budget `W <= total_budget_bytes` whose full load requirement (budget check, fit check without active, AND preflight
/// check) is `<= total_budget_bytes`. Stops at the exact resident cap when all experts + serving fit.
pub fn solveMemoryBudgetForPack(
    pack: *const StreamingPack,
    total_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
) !TotalMemorySolve {
    return solveMemoryBudgetForPackWith(pack, total_budget_bytes, vision, beside_drafter, mtp_on, .{});
}

pub const StreamedGateSolve = union(enum) {
    gate_bytes: u64,
    too_small: @FieldType(TotalMemorySolve, "too_small"),
};

pub fn resolveStreamedColdLoadGateWith(
    pack: *const StreamingPack,
    budget: SsdBudgetChoice,
    load_vision: bool,
    mtp_on: bool,
    log_errors: bool,
    machine_room_bytes: ?u64,
) !StreamedGateSolve {
    if (budget.mode == .total_memory) {
        const constraints: SolveConstraints = .{
            .max_weights_bytes = if (budget.weight_cap_bytes > 0) budget.weight_cap_bytes else null,
            .machine_room_bytes = machine_room_bytes,
        };
        return switch (try solveMemoryBudgetForPackWith(pack, budget.bytes, load_vision, 0, mtp_on, constraints)) {
            .too_small => |ts| .{ .too_small = ts },
            .fits => |ev| .{ .gate_bytes = ev.breakdown.total_need_bytes },
        };
    }
    return resolveStreamedColdLoadGate(pack, budget.mode, budget.bytes, load_vision, mtp_on, false) catch |err| {
        if (log_errors and err == error.SsdBudgetBelowVision) {
            const is_legacy_ssd = budget.weight_from_legacy_ssd or (budget.tenths == 0 and budget.weight_cap_tenths == 0);
            const wflag: []const u8 = if (is_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb";
            var tbuf: [16]u8 = undefined;
            const w_tenths = if (budget.tenths > 0) budget.tenths else bytesToMemoryBudgetTenthsCeil(budget.bytes);
            log.err("[vision] {s} {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
                wflag,
                bills_refusal.formatTenthsGb(&tbuf, w_tenths),
                @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
            });
        }
        return err;
    };
}

/// PURE: Stage-1 registry eviction estimate for a streamed cold load (`pack` already includes `assistant_bytes`).
/// Under `.total_memory` returns `solveMemoryBudgetForPack`'s `ev.breakdown.total_need_bytes` directly (keeping
/// `ev.config` and `cooler_bytes = bills.ledgerBesideLoadBytes(&ev.config)`). Under `.weights_only` / RAM-default
/// applies `plan` onto a planned `ModelConfig` copy and returns `loadRequirementBytes` + `bills.ledgerBesideLoadBytes`.
pub fn resolveStreamedColdLoadGate(
    pack: *const StreamingPack,
    mode: BudgetMode,
    budget_bytes: u64,
    load_vision: bool,
    mtp_on: bool,
    log_errors: bool,
) !StreamedGateSolve {
    if (mode == .total_memory) {
        return switch (try solveMemoryBudgetForPack(pack, budget_bytes, load_vision, 0, mtp_on)) {
            .too_small => |ts| .{ .too_small = ts },
            .fits => |ev| .{ .gate_bytes = ev.breakdown.total_need_bytes },
        };
    }
    const plan = planFromPack(pack, budget_bytes, load_vision) catch |err| {
        if (log_errors and err == error.SsdBudgetBelowVision) {
            var tbuf: [16]u8 = undefined;
            const ts = bills_refusal.formatTenthsGb(&tbuf, bytesToMemoryBudgetTenthsCeil(budget_bytes));
            log.err("[vision] --ssd-budget-gb {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
                ts,
                @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
            });
        }
        return err;
    };
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, budget_bytes);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    return .{ .gate_bytes = bills_ledger.loadRequirementBytes(&planned, resident, mtp_on, 0) +| bills_ledger.ledgerBesideLoadBytes(&planned) };
}

/// PURE: returns true if a solved total-RAM plan passes all three live checks on `readings`, with room for what a load
/// on the ledger commits beside its weights (`cooler_bytes`).
fn totalMemoryPlanFitsReadings(eval: TotalMemoryEval, beside_drafter: u64, mtp_on: bool, readings: bills_machine.FitReadings) bool {
    if (expertCacheRefusal(&eval.config, eval.resident, readings) != null) return false;
    const weights = eval.resident +| beside_drafter;
    const avail = readings.preflightAvailable().bytes;
    if (bills_machine.memInsufficientForLoad(weights, avail, bills_ledger.loadRequirementBytes(&eval.config, weights, mtp_on, 0))) return false;
    // What a load on the ledger (or off-ledger chunk delta) commits beside its weights stands under the same reading.
    const dearest = @max(eval.breakdown.budget_need_bytes, @max(eval.breakdown.fit_need_bytes, eval.breakdown.preflight_need_bytes));
    if (eval.breakdown.total_need_bytes > dearest) if (avail) |a| if (eval.breakdown.total_need_bytes > a) return false;
    return true;
}

/// PURE: largest `--memory-budget-gb` (in tenths of GiB) strictly below `upper_tenths` whose solved plan
/// under `constraints` passes all three checks on `readings`; 0 when none does (or when
/// `constraints.max_weights_bytes` is below the streamed floor). Pass
/// `bills_refusal.memory_budget_max_tenths + 1` to include `512.0`.
pub fn memoryBudgetThatFitsWith(
    upper_tenths: u32,
    pack: *const StreamingPack,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    readings: bills_machine.FitReadings,
    constraints: SolveConstraints,
) u32 {
    if (upper_tenths <= 1) return 0;
    const cap_tenths: u32 = @min(upper_tenths - 1, bills_refusal.memory_budget_max_tenths);
    const probe = solveMemoryBudgetForPackWith(pack, 1, vision, beside_drafter, mtp_on, constraints) catch return 0;
    if (probe == .too_small and probe.too_small.below_weight_budget) return 0;
    const min_tenths: u32 = switch (probe) {
        .fits => 1,
        .too_small => |ts| ts.min_tenths,
    };
    if (min_tenths == 0 or min_tenths > cap_tenths) return 0;
    const floor_solve = solveMemoryBudgetForPackWith(pack, memoryBudgetTenthsToBytes(min_tenths), vision, beside_drafter, mtp_on, constraints) catch return 0;
    switch (floor_solve) {
        .too_small => return 0,
        .fits => |fe| if (!totalMemoryPlanFitsReadings(fe, beside_drafter, mtp_on, readings)) return 0,
    }
    if (cap_tenths > min_tenths) {
        const top_solve = solveMemoryBudgetForPackWith(pack, memoryBudgetTenthsToBytes(cap_tenths), vision, beside_drafter, mtp_on, constraints) catch return min_tenths;
        if (top_solve == .fits and totalMemoryPlanFitsReadings(top_solve.fits, beside_drafter, mtp_on, readings)) return cap_tenths;
    }
    var lo: u32 = min_tenths;
    var hi: u32 = cap_tenths;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const solved = solveMemoryBudgetForPackWith(pack, memoryBudgetTenthsToBytes(mid), vision, beside_drafter, mtp_on, constraints) catch {
            hi = mid;
            continue;
        };
        if (solved == .fits and totalMemoryPlanFitsReadings(solved.fits, beside_drafter, mtp_on, readings)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/// PURE: largest `--memory-budget-gb` (in tenths of GiB) strictly below `upper_tenths` whose solved plan passes all
/// three checks on `readings`; 0 when none does. Pass `bills_refusal.memory_budget_max_tenths + 1` to include `512.0`.
pub fn memoryBudgetThatFits(
    upper_tenths: u32,
    pack: *const StreamingPack,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    readings: bills_machine.FitReadings,
) u32 {
    return memoryBudgetThatFitsWith(upper_tenths, pack, vision, beside_drafter, mtp_on, readings, .{});
}

/// Transparent boot line for `--memory-budget-gb` (and optional `--weight-budget-gb` cap) showing
/// weights/cache + serving/KV/arena breakdown against both caps.
pub fn memoryBudgetBreakdownLineDual(buf: []u8, choice: SsdBudgetChoice, plan: StreamingPlan, b: TotalMemoryBreakdown) []const u8 {
    if (choice.mode != .total_memory or choice.weight_cap_tenths == 0) {
        return memoryBudgetBreakdownLine(buf, choice.tenths, plan, b);
    }
    const led = plan.resolved.ledger orelse return "[expert-stream] memory budget";
    var tbuf: [16]u8 = undefined;
    var wbuf: [16]u8 = undefined;
    var kept_buf: [48]u8 = undefined;
    const ms = bills_refusal.formatTenthsGb(&tbuf, choice.tenths);
    const ws = bills_refusal.formatTenthsGb(&wbuf, choice.weight_cap_tenths);
    return std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB -> weights {d:.2} GB (cap {s} GiB) (trunk {d:.2} GB, mtp {d:.2} GB, vision {d:.2} GB, workspace {d:.2} GB, selected {d:.2} GB, bounce {d:.2} GB, mlx pool {d:.2} GB{s}, expert cache {d:.2} GB = {d} slots/layer{s}) + serving {d:.2} GB = {d:.2} GB <= {s} GiB", .{
        ms,
        @as(f64, @floatFromInt(b.weights_budget_bytes)) / 1e9,
        ws,
        @as(f64, @floatFromInt(led.trunk_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.mtp_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.vision_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.workspace_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.selected_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.bounce_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.pool_bytes)) / 1e9,
        if (led.kept_bytes > 0) std.fmt.bufPrint(&kept_buf, ", kept scales {d:.2} GB", .{@as(f64, @floatFromInt(led.kept_bytes)) / 1e9}) catch "" else "",
        @as(f64, @floatFromInt(led.cache_bytes)) / 1e9,
        plan.cache.slots_per_layer,
        if (led.resident) ", every routed expert resident" else "",
        @as(f64, @floatFromInt(b.serving_bytes)) / 1e9,
        @as(f64, @floatFromInt(b.total_need_bytes)) / 1e9,
        ms,
    }) catch "[expert-stream] memory budget";
}

/// Transparent boot line for `--memory-budget-gb` showing total budget -> weights/cache + serving/KV/arena breakdown.
pub fn memoryBudgetBreakdownLine(buf: []u8, asked_tenths: u32, plan: StreamingPlan, b: TotalMemoryBreakdown) []const u8 {
    const led = plan.resolved.ledger orelse return "[expert-stream] memory budget";
    var tbuf: [16]u8 = undefined;
    var kept_buf: [48]u8 = undefined;
    return std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB -> weights/cache {d:.2} GB (trunk {d:.2} GB, mtp {d:.2} GB, vision {d:.2} GB, workspace {d:.2} GB, selected {d:.2} GB, bounce {d:.2} GB, mlx pool {d:.2} GB{s}, expert cache {d:.2} GB = {d} slots/layer{s}) + serving/KV/arena {d:.2} GB = {d:.2} GB total", .{
        bills_refusal.formatTenthsGb(&tbuf, asked_tenths),
        @as(f64, @floatFromInt(b.weights_budget_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.trunk_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.mtp_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.vision_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.workspace_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.selected_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.bounce_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.pool_bytes)) / 1e9,
        if (led.kept_bytes > 0) std.fmt.bufPrint(&kept_buf, ", kept scales {d:.2} GB", .{@as(f64, @floatFromInt(led.kept_bytes)) / 1e9}) catch "" else "",
        @as(f64, @floatFromInt(led.cache_bytes)) / 1e9,
        plan.cache.slots_per_layer,
        if (led.resident) ", every routed expert resident" else "",
        @as(f64, @floatFromInt(b.serving_bytes)) / 1e9,
        @as(f64, @floatFromInt(b.total_need_bytes)) / 1e9,
    }) catch "[expert-stream] memory budget";
}

/// Boot notice emitted when a streamed static-bill load traded marginal expert slots to reserve a wider
/// prefill chunk arena (#1156). Null for resident loads, explicit chunk pins, or when no slots were traded.
pub fn streamedChunkTradeLine(buf: []u8, ev: TotalMemoryEval) ?[]const u8 {
    if (ev.breakdown.resident or ev.breakdown.slots_traded_for_chunk == 0 or ev.breakdown.reserved_chunk == 0) return null;
    const billed_arena = if (ev.breakdown.reserved_arena_bytes > 0) ev.breakdown.reserved_arena_bytes else bills_ledger.ledgerArenaFloorBytes(&ev.config);
    const arena_mb = billed_arena >> 20;
    const bare_slots: u32 = @as(u32, ev.breakdown.slots_per_layer) + @as(u32, ev.breakdown.slots_traded_for_chunk);
    return std.fmt.bufPrint(buf, "[expert-stream] reserved prefill chunk {d} arena ({d} MB; {d} -> {d} slots/layer) to avoid extra SSD prefill forwards", .{
        ev.breakdown.reserved_chunk,
        arena_mb,
        bare_slots,
        ev.breakdown.slots_per_layer,
    }) catch null;
}

/// Boot notice emitted when resident mode inside `--memory-budget-gb` trades down unpinned auto context
/// below the model's default context rather than demoting to expert streaming. Null when streamed, pinned,
/// or when the budget holds the full default context.
pub fn residentContextTradeDownLine(buf: []u8, asked_tenths: u32, budget_bytes: u64, ev: TotalMemoryEval) ?[]const u8 {
    if (!ev.breakdown.resident or bills_ledger.expertStreamingPinnedContext(&ev.config) > 0) return null;
    var tbuf: [16]u8 = undefined;
    const budget_s = bills_refusal.formatTenthsGb(&tbuf, asked_tenths);
    const default_ctx = bills_ledger.ledgerAutoWindow(&ev.config);
    if (bills_ledger.ledgerArch(&ev.config)) {
        const min_chunk = bills_ledger.chunkBoundsOf(&ev.config).min;
        const terms = bills_ledger.ledgerTermsAt(&ev.config, bills_policy.defaultKvBits(&ev.config), min_chunk) orelse return null;
        const room = budget_bytes -| ev.breakdown.weights_budget_bytes -| ev.breakdown.cooler_bytes;
        const est = ledger_mod.contextFor(room, terms, default_ctx);
        if (est >= default_ctx) return null;
        return std.fmt.bufPrint(buf, "[expert-stream] keeping all routed experts resident inside --memory-budget-gb {s} GiB (trades down context from {d} default to ~{d} tokens; exact context fixed at seal)", .{ budget_s, default_ctx, est }) catch null;
    }
    const conc: u64 = @max(1, ev.config.max_concurrent);
    const full_seq = @min(ev.config.contextCap(), @as(u64, 65_536));
    const kv_bits = bills_policy.defaultKvBits(&ev.config);
    const full_kv = conc *| (bills_policy.sessionBytesPerToken(&ev.config, kv_bits) *| full_seq +| bills_policy.slotRingBytes(&ev.config, kv_bits));
    if (ev.breakdown.weights_budget_bytes +| full_kv +| ev.config.expert_vision_encode_bytes <= budget_bytes) return null;
    return std.fmt.bufPrint(buf, "[expert-stream] keeping all routed experts resident inside --memory-budget-gb {s} GiB with reduced context headroom (vs {d} default)", .{ budget_s, default_ctx }) catch null;
}

/// Refusal text when `--memory-budget-gb` fits text-only but cannot hold the vision tower + encode reserve.
pub fn memoryBudgetVisionRefusal(buf: []u8, asked_tenths: u32, tower_bytes: u64, min_tenths: u32, source: bills_refusal.BudgetSource) []const u8 {
    var asked_buf: [16]u8 = undefined;
    var min_buf: [16]u8 = undefined;
    const asked_s = bills_refusal.formatTenthsGb(&asked_buf, asked_tenths);
    const min_s = bills_refusal.formatTenthsGbDecimal(&min_buf, min_tenths);
    const tower_gb = @as(f64, @floatFromInt(tower_bytes)) / 1e9;
    return (switch (source) {
        .flag => std.fmt.bufPrint(buf, "[vision] --memory-budget-gb {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer and serving; raise to --memory-budget-gb {s} or pass --no-vision", .{ asked_s, tower_gb, min_s }),
        .setting, .ram_default => std.fmt.bufPrint(buf, "[vision] Memory budget (GiB) ({s}) cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer and serving; raise memory_budget_gb (--memory-budget-gb) to {s} or pass --no-vision", .{ asked_s, tower_gb, min_s }),
    }) catch "[vision] --memory-budget-gb cannot hold the vision tower; raise the budget or pass --no-vision";
}

/// PURE: the expert cache with the pack's tower (`split.vision`) kept or left off, and what
/// keeping it costs. Asked for on a budget that cannot hold it, it is refused by name.
pub fn resolveStreamedVision(budget_bytes: u64, config: *const ModelConfig, split: model_weights.ResidentSplit, per_expert: u64, want: bool) !struct { resolved: ExpertCacheResolution, cost: VisionCost } {
    var text = split;
    text.vision = 0;
    const without = try resolveExpertCache(budget_bytes, config, text, config.stream_mtp_head, per_expert);
    if (split.vision == 0 and (!want or !config.vision_dynamic or config.vision_attach_bytes == 0)) return .{ .resolved = without, .cost = .{} };
    const is_dynamic = want and config.vision_dynamic;
    if (is_dynamic) {
        const attach_bytes = if (config.vision_attach_bytes > 0) config.vision_attach_bytes else split.vision;
        const cost = VisionCost{
            .on = true,
            .dynamic = true,
            .tower_bytes = 0,
            .attach_bytes = attach_bytes,
            .encode_bytes = arch_media.largestImageEncodeBytes(config),
            .slots_without = if (without.ledger) |l| l.slots_per_layer else 0,
            .slots_with = if (without.ledger) |l| l.slots_per_layer else null,
        };
        return .{ .resolved = without, .cost = cost };
    }
    const with: ?ExpertCacheResolution = resolveExpertCache(budget_bytes, config, split, config.stream_mtp_head, per_expert) catch |err| switch (err) {
        error.SsdBudgetBelowResident => null,
        else => return err,
    };
    if (want and with == null) return error.SsdBudgetBelowVision;
    const cost = VisionCost{
        .on = want,
        .dynamic = false,
        .tower_bytes = split.vision,
        .attach_bytes = 0,
        .encode_bytes = arch_media.largestImageEncodeBytes(config),
        .slots_without = if (without.ledger) |l| l.slots_per_layer else 0,
        .slots_with = if (with) |w| (if (w.ledger) |l| l.slots_per_layer else null) else null,
    };
    return .{ .resolved = if (want) with.? else without, .cost = cost };
}

/// One `[vision]` line per load: its choice and source, and on a streamed or dynamic load what the tower costs.
pub fn visionLoadLine(buf: []u8, choice: model_settings.VisionChoice, streamed: bool, cost: VisionCost) []const u8 {
    const tower = @as(f64, @floatFromInt(cost.tower_bytes)) / 1e9;
    const encode = @as(f64, @floatFromInt(cost.encode_bytes)) / 1e9;
    if (cost.dynamic and cost.on) {
        const attach = @as(f64, @floatFromInt(cost.attach_bytes)) / 1e9;
        const src: []const u8 = if (choice.source == .flag) "--vision-dynamic" else choice.sourceName();
        return std.fmt.bufPrint(buf, "[vision] dynamic ({s}): 0 B resident at rest, ~{d:.2} GB on demand (encode up to {d:.2} GB)", .{
            src, attach, encode,
        }) catch "[vision] dynamic";
    }
    if (!streamed or (!choice.on and choice.source != .default))
        return std.fmt.bufPrint(buf, "[vision] {s} ({s})", .{ if (choice.on) "on" else "off", choice.sourceName() }) catch "[vision]";
    if (cost.tower_bytes == 0) return "[vision] off: this checkpoint ships no vision tower weights";
    const lost = cost.slots_without -| (cost.slots_with orelse 0);
    return (if (cost.on and cost.slots_without == 0)
        std.fmt.bufPrint(buf, "[vision] on ({s}): tower {d:.2} GB resident beside the expert cache; an image encode up to {d:.2} GB is billed per request", .{ choice.sourceName(), tower, encode })
    else if (cost.on)
        std.fmt.bufPrint(buf, "[vision] on ({s}): tower {d:.2} GB in the ssd budget (-{d} slots/layer); an image encode up to {d:.2} GB is billed per request", .{ choice.sourceName(), tower, lost, encode })
    else if (cost.slots_without == 0)
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB resident)", .{tower})
    else if (cost.slots_with == null)
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB: more than this ssd budget holds)", .{tower})
    else
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB, -{d} slots/layer)", .{ tower, lost })) catch "[vision]";
}

/// C-ABI refusal discriminant returned by `FitResolver` so no per-CU Zig error ID crosses `.o` units.
pub const FitRefusalKind = enum(u8) {
    none = 0,
    ssd_budget_exceeds_wired_limit = 1,
    expert_cache_does_not_fit = 2,
};

/// Error-free payload written by `FitResolver` when it returns a non-`.none` `FitRefusalKind`.
pub const FitRefusalOut = struct {
    refusal: bills_refusal.LoadMemoryRefusal,
    readings: bills_machine.FitReadings,
};

/// A streamed load's fit check once its plan is applied (`expertCacheFitForLoad`): returns `.none` when it fits,
/// or populates `out` and returns the corresponding `FitRefusalKind` when refused.
pub const FitResolver = *const fn (*const model_mod.ModelConfig, u64, *FitRefusalOut) callconv(.c) FitRefusalKind;

pub fn wrapFitResolver(comptime f: fn (*const model_mod.ModelConfig, u64) ?ExpertCacheRefusal) FitResolver {
    return struct {
        fn call(cfg: *const model_mod.ModelConfig, resident_bytes: u64, out: *FitRefusalOut) callconv(.c) FitRefusalKind {
            const res = f(cfg, resident_bytes) orelse return .none;
            out.* = .{ .refusal = res.refusal, .readings = res.readings };
            return switch (res.err) {
                error.SsdBudgetExceedsWiredLimit => .ssd_budget_exceeds_wired_limit,
                error.ExpertCacheDoesNotFit => .expert_cache_does_not_fit,
            };
        }
    }.call;
}

pub fn callFitResolver(resolve: FitResolver, cfg: *const model_mod.ModelConfig, resident_bytes: u64) ?ExpertCacheRefusal {
    var out: FitRefusalOut = undefined;
    const err: error{ SsdBudgetExceedsWiredLimit, ExpertCacheDoesNotFit } = switch (resolve(cfg, resident_bytes, &out)) {
        .none => return null,
        .ssd_budget_exceeds_wired_limit => error.SsdBudgetExceedsWiredLimit,
        .expert_cache_does_not_fit => error.ExpertCacheDoesNotFit,
    };
    return .{ .err = err, .refusal = out.refusal, .readings = out.readings };
}

/// `Plan` gives the config a load at a budget applies and its resident bytes (`planAt`), and the `beside` and `mtp_on`
/// its preflight bills: `model_load.BudgetPlanner`, or a test's stand-in for a pack's planner.
pub fn LoadPlannerOf(comptime Plan: type) type {
    return struct {
        plan: Plan,
        readings: bills_machine.FitReadings,

        pub fn prepared(p: @This()) if (@hasDecl(Plan, "prepared")) LoadPlannerOf(@TypeOf(p.plan.prepared())) else @This() {
            if (comptime @hasDecl(Plan, "prepared")) {
                return .{ .plan = p.plan.prepared(), .readings = p.readings };
            }
            return p;
        }

        pub fn needAt(p: @This(), budget_bytes: u64) ?u64 {
            const at = p.plan.planAt(budget_bytes) orelse return null;
            const r = p.readings;
            if (expertCacheRefusal(&at.config, at.resident, r) != null) return std.math.maxInt(u64);
            const weights = at.resident +| p.plan.beside;
            const avail = r.preflightAvailable().bytes;
            if (bills_machine.memInsufficientForLoad(weights, avail, bills_ledger.loadRequirementBytes(&at.config, weights, p.plan.mtp_on, 0))) return std.math.maxInt(u64);
            return 0;
        }
    };
}

pub const PreparedPlanFloor = struct {
    config: *const ModelConfig,
    geom: ?StreamingGeometry,
    vision: bool,
    assistant: u64,

    pub fn heldAt(p: PreparedPlanFloor, budget_bytes: u64) ?u64 {
        const g = p.geom orelse return null;
        const plan = planFromGeometry(&g, p.config, budget_bytes, p.vision, p.assistant, false) catch return null;
        const led = plan.resolved.ledger orelse return null;
        return led.trunk_bytes +| led.mtp_bytes +| led.vision_bytes +| led.workspace_bytes +| led.selected_bytes +| led.bounce_bytes +| led.pool_bytes +| led.kept_bytes;
    }
};

pub const PlannedBudget = struct { config: ModelConfig, resident: u64 };

/// Zero-syscall O(1) budget planner holding precomputed `StreamingGeometry` by value.
pub const PreparedBudgetPlanner = struct {
    config: *const ModelConfig,
    geom: ?StreamingGeometry,
    vision: bool,
    assistant: u64,
    beside: u64,
    mtp_on: bool,

    pub fn planAt(p: PreparedBudgetPlanner, budget_bytes: u64) ?PlannedBudget {
        const g = p.geom orelse return null;
        const plan = planFromGeometry(&g, p.config, budget_bytes, p.vision, p.assistant, false) catch return null;
        var planned = p.config.*;
        applyStreamingPlan(&planned, plan, budget_bytes);
        return .{ .config = planned, .resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision };
    }

    pub fn needAt(p: PreparedBudgetPlanner, budget_bytes: u64) ?u64 {
        const at = p.planAt(budget_bytes) orelse return null;
        return bills_ledger.loadRequirementBytes(&at.config, at.resident +| p.beside, p.mtp_on, 0);
    }
};

/// Marks the config streamed: the fields every streamed forward and bill reads.
pub fn applyStreamingPlan(config: *ModelConfig, plan: StreamingPlan, budget_bytes: u64) void {
    config.expert_layout = plan.layout;
    config.expert_streaming = true;
    config.expert_resident = plan.cache.resident;
    config.expert_cache_slots = plan.cache.slots_per_layer;
    arch_config.adoptPlan(config);
    settings_resolve.resolveConcurrency(config);
    config.expert_cache_bytes = plan.cache.cache_bytes;
    config.expert_ssd_budget_bytes = if (plan.resolved.ledger != null and !plan.cache.resident) budget_bytes else 0;
    config.expert_workspace_bytes = plan.cache.workspace_bytes;
    config.expert_bounce_bytes = plan.cache.bounce_bytes;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(config, plan.cache.prefill_peak_bytes);
    config.expert_borrow_bytes = arch_serve.plannedBorrowBytes(config, plan.layout == .trellis_k4, plan.cache.cache_bytes);
    config.expert_vision_tower_bytes = if (plan.vision.dynamic) 0 else plan.split.vision;
    config.expert_vision_encode_bytes = if (plan.vision.on) plan.vision.encode_bytes else 0;
    config.keeps_tower = plan.vision.on and !plan.vision.dynamic and config.has_vision;
    config.vision_dynamic = plan.vision.on and plan.vision.dynamic and config.has_vision;
    if (config.vision_dynamic and config.vision_attach_bytes == 0) config.vision_attach_bytes = plan.vision.attach_bytes;
}

pub const ExpertCacheResolution = struct {
    cache_bytes: u64,
    ledger: ?expert_plan.BudgetLedger,
};

/// PURE: the expert-cache byte budget for this load. `--ssd-budget-gb` is the weights budget (KV and prefill beside it) and the cache is what is left of it
/// after the resident trunk, the MTP head (only when it stays resident), the vision tower the
/// split carries, the whole-layer prefill union, the selected-expert slab and the fill bounce buffers.
pub fn resolveExpertCache(
    budget_bytes: u64,
    config: *const model_mod.ModelConfig,
    split: model_weights.ResidentSplit,
    mtp_resident: bool,
    per_expert: u64,
) !ExpertCacheResolution {
    if (budget_bytes == 0) return .{ .cache_bytes = 0, .ledger = null };
    const layers = std.math.cast(u16, config.expertLayerCount()) orelse return error.InvalidExpertGeometry;
    const experts = std.math.cast(u16, config.keptExperts()) orelse return error.InvalidExpertGeometry;
    const top_k = std.math.cast(u16, config.num_experts_per_tok) orelse return error.InvalidExpertGeometry;
    const geom = try config.checkedExpertGeometry();
    var shape = expert_plan.servedShape(geom, config.expert_shape);
    shape.all_bytes = split.expertCharge(split.vision != 0, shape.all_bytes);
    const ledger = try expert_plan.budgetLedger(
        budget_bytes,
        split.trunk,
        if (mtp_resident) split.mtp else 0,
        split.vision,
        layers,
        experts,
        top_k,
        per_expert,
        expert_plan.BOUNCE_BYTES,
        shape,
    );
    return .{ .cache_bytes = ledger.cache_bytes, .ledger = ledger };
}
