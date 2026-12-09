//! Pure host-tier streaming budget parsers, conflict/deprecation messages, fit checks,
//! RAM-tier defaults, and total-memory budget solver (MLX-free, zero `model_load.zig`).
const std = @import("std");
const test_note = @import("test_note.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights = @import("model_weights.zig");
const ModelConfig = model_mod.ModelConfig;
const model_settings = @import("model_settings.zig");
const settings_resolve = @import("settings_resolve.zig");
const log = @import("log.zig");
const status = @import("status.zig");
const expert_plan = @import("expert_plan.zig");
const bills_policy = @import("bills_policy.zig");
const bills_ledger = @import("bills_ledger.zig");
const bills_mlx = @import("bills_mlx.zig");
const bills_server_state = @import("server_state.zig");
const bills_machine = @import("bills_machine.zig");
const bills_refusal = @import("bills_refusal.zig");
const ledger_mod = @import("ledger.zig");
const admission = @import("arch/admission.zig");
const arch_config = @import("arch/config.zig");
const arch_serve = @import("arch/serve.zig");
const arch_media = @import("arch/media.zig");
const fixtures = @import("bills_fixtures_test.zig");
const testing = std.testing;

pub fn parseSsdBudgetGb(raw: []const u8) error{InvalidSsdBudgetGb}!u64 {
    const gb = @import("flag_value.zig").parseDigits(u64, raw) orelse return error.InvalidSsdBudgetGb;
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

pub const budget_flags_conflict_msg = "cannot pass both --memory-budget-gb and --ssd-budget-gb; use --memory-budget-gb <n[.d]> (--ssd-budget-gb is deprecated)";
pub const budget_settings_conflict_msg = "cannot set both memory_budget_gb and ssd_budget_gb in model-settings.json; remove ssd_budget_gb and use memory_budget_gb (--memory-budget-gb)";
pub const ssd_budget_flag_deprecated_msg = "warning: --ssd-budget-gb is deprecated and will be removed in Sushi 2.0 (it budgets weights only); switch to --memory-budget-gb <n[.d]> for total RAM budgeting";
pub const ssd_budget_setting_deprecated_msg = "warning: model-settings.json \"ssd_budget_gb\" is deprecated and will be removed in Sushi 2.0 (it budgets weights only); switch to \"memory_budget_gb\" (--memory-budget-gb) for total RAM budgeting";

pub fn checkBudgetFlagConflict(memory_budget_bytes: u64, ssd_budget_bytes: u64) error{ConflictingBudgetFlags}!void {
    if (memory_budget_bytes > 0 and ssd_budget_bytes > 0) return error.ConflictingBudgetFlags;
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

/// What a streamed load must leave under its ceiling beside what it holds: a request's working set at the planned
/// context, the served warm's narrowest chunk (which lends no decoder pool), and an image encode.
fn expertStreamingBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    const warm = if (bills_ledger.ledgerArch(config)) 0 else bills_mlx.warmFloorChunkBytes(config);
    return @max(@max(bills_mlx.expertStreamingServingBytes(config), warm), config.expert_vision_encode_bytes);
}

/// What a streamed load holds beside its ssd budget: the planned KV and, under `--vision`, its largest image encode.
pub fn expertStreamingBesideBudgetBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_mlx.expertStreamingPlannedKvBytes(config) +| config.expert_vision_encode_bytes;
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
    /// The RAM default holds every routed expert resident (a 48, 64, 192, 256 or 512 GB Mac where it fits).
    resident: bool = false,
};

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

/// The Macs a load picks its own `--ssd-budget-gb` on, by physical RAM.
pub const RamTier = enum {
    gb48,
    gb64,
    gb96,
    gb128,
    gb192,
    gb256,
    gb512,

    fn gib(self: RamTier) u64 {
        return switch (self) {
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
            .gb48, .gb64, .gb192, .gb256, .gb512 => true,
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
/// 48, 64, 192, 256 and 512 GB Macs load fully resident (`resident_need`, the planner's bytes for it, 0 = the pack cannot)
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
/// - otherwise (auto context), `max(1, max_concurrent)` requests at the model's default context plus
///   vision encode, floored at `expertStreamingBesideBudgetBytes`.
/// Reads `config.max_concurrent` after `applyStreamingPlan` so streamed candidates honor `streamedRowsCap`.
pub fn plannedRamDefaultBeside(config: *const ModelConfig) u64 {
    const budget_beside = expertStreamingBesideBudgetBytes(config);
    if (bills_policy.manualContext(config) > 0) return budget_beside;
    const def_ctx = config.defaultContext();
    const conc: u64 = @max(1, config.max_concurrent);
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
    const reqs: u64 = if (bills_ledger.ledgerTermsAt(config, bills_policy.defaultKvBits(config), chunk)) |terms|
        conc *| terms.at(def_ctx)
    else blk: {
        var probe = config.*;
        probe.expert_streaming = false;
        probe.expert_borrow_bytes = std.math.maxInt(u64) / 2;
        const one = bills_mlx.prefillNeededAtChunk(
            &probe,
            def_ctx,
            0,
            16,
            bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
            .{},
        );
        const kv_bits = bills_policy.defaultKvBits(config);
        const extra = (conc -| 1) *| (bills_policy.sessionBytesPerToken(config, kv_bits) *| def_ctx +| bills_policy.slotRingBytes(config, kv_bits));
        break :blk one +| extra;
    };
    return @max(reqs +| config.expert_vision_encode_bytes, budget_beside);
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
        .gb48, .gb64, .gb192, .gb256, .gb512 => resident_need,
    };
    const ceiling_cap = limits.ceiling -| limits.margin;
    const wire_cap = if (limits.user_wire > 0) limits.user_wire -| limits.user_wire_margin else std.math.maxInt(u64);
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
    const fits_gib = if (top_gib > 0)
        streamedBudgetThatFitsNeed((top_gib + 1) * GiB, hard_cap, NeedPlanner.from(LimitsNeed, &ln))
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
        .gb48, .gb64, .gb192, .gb256, .gb512 => resident_need,
    };
    const by_ceiling = limits.ceiling -| limits.margin -| beside;
    const by_wire = if (limits.user_wire > 0) limits.user_wire -| limits.user_wire_margin -| beside else std.math.maxInt(u64);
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
        const ts = bills_refusal.formatTenthsGb(&tbuf, choice.tenths);
        return (switch (choice.origin) {
            .flag => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (--memory-budget-gb)", .{ts}),
            .model_settings => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (model-settings.json)", .{ts}),
            .ram_default, .none => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB", .{ts}),
        }) catch "[expert-stream] memory budget";
    }
    const gib = choice.bytes >> 30;
    return (switch (choice.origin) {
        .flag => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB (--ssd-budget-gb)", .{gib}),
        .model_settings => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB (model-settings.json)", .{gib}),
        .ram_default => if (resident)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: resident (RAM default)", .{})
        else if (choice.wired_limit_mb > 0)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default, iogpu.wired_limit_mb {d})", .{ gib, choice.wired_limit_mb })
        else
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default)", .{gib}),
        .none => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB", .{gib}),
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

/// The refusal for a load that needs a budget and has no default: names the flag, the setting and the two tiers' defaults.
pub const budget_required_message = "This checkpoint streams its experts from SSD and needs --memory-budget-gb <n[.d]> or \"memory_budget_gb\" in model-settings.json; with neither, a 48, 64, 192, 256 or 512 GB Mac loads the pack fully resident where its memory holds it and else takes the largest budget that fits, a 96 GB Mac takes 80, and a 128 GB Mac 96 (108 with iogpu.wired_limit_mb at 120000 or more); a Mac of another memory size has no default.";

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
    tower_bytes: u64 = 0,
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
    streamed.expert_layout = geom.layout;
    var split = geom.raw_split;
    if (!config.has_vision) split.vision = 0;
    if (!config.stream_mtp_head) split.mtp = 0;
    split.trunk +|= bills_policy.coarseHeadBytes(&streamed) +| bills_policy.streamedRerankCoarseBill(split, &streamed) +|
        bills_policy.fp8ExpertScratchBytes(geom.layout, geometry) +| assistant_bytes +|
        admission.residentExtra(&streamed);
    streamed.expert_shape = geom.bill.shape;
    streamed.expert_shape.pool_bytes = config.expertPoolBytes();
    streamed.expert_shape.kept_bytes = if (config.expertKeepsScales()) geom.bill.shape.scale_bytes else 0;
    return .{ .streamed = streamed, .split = split, .per_expert = geom.bill.expert_bytes };
}

/// PURE (zero disk I/O): build the `StreamingPlan` for `pack` at weights budget `budget_bytes`.
pub fn planFromPack(pack: *const StreamingPack, budget_bytes: u64, vision: bool) !StreamingPlan {
    var split = pack.split;
    const picked = try resolveStreamedVision(budget_bytes, &pack.streamed, split, pack.per_expert, vision);
    if (!picked.cost.on) split.vision = 0;
    // A budget of 0 (a RAM default the GPU memory limit left no room for) holds no expert cache.
    if (budget_bytes == 0) return error.SsdBudgetBelowResident;
    const cache = try expert_plan.cachePlanBytesForGeometry(picked.resolved.cache_bytes, try pack.streamed.checkedExpertGeometry(), pack.per_expert);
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
        if (log_errors and err == error.SsdBudgetBelowVision) log.err("[vision] --ssd-budget-gb {d} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
            budget_bytes >> 30,
            @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
        });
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
    },
};

/// PURE: evaluate a candidate weights budget `W` against all three load checks (budget check, fit check without active,
/// and preflight check). Returns null if `W` cannot plan the minimum expert cache / tower.
pub fn evaluateWeightsBudget(
    pack: *const StreamingPack,
    weights_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
) ?TotalMemoryEval {
    const plan = planFromPack(pack, weights_budget_bytes, vision) catch return null;
    const led = plan.resolved.ledger orelse return null;
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, weights_budget_bytes);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const weights = resident +| beside_drafter;
    const budget_need = weights_budget_bytes +| expertStreamingBesideBudgetBytes(&planned);
    const fit_need = expertStreamingFitNeed(&planned, 0, resident);
    const preflight_need = bills_mlx.loadRequirementBytes(&planned, weights, mtp_on, 0);
    const cooler = bills_mlx.ledgerBesideLoadBytes(&planned);
    const total_need = @max(budget_need, @max(fit_need, preflight_need)) +| cooler;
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
        },
    };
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
    const layers = std.math.cast(u16, pack.streamed.expertLayerCount()) orelse return error.InvalidExpertGeometry;
    const experts = std.math.cast(u16, pack.streamed.keptExperts()) orelse return error.InvalidExpertGeometry;
    const top_k = std.math.cast(u16, pack.streamed.num_experts_per_tok) orelse return error.InvalidExpertGeometry;
    const per_expert: u64 = pack.per_expert;
    if (layers == 0 or experts == 0 or top_k == 0 or per_expert == 0) return error.InvalidExpertGeometry;
    const shape = expert_plan.servedShape(try pack.streamed.checkedExpertGeometry(), pack.streamed.expert_shape);
    const vision_bytes: u64 = if (vision) pack.split.vision else 0;
    const mtp_bytes: u64 = if (pack.streamed.stream_mtp_head) pack.split.mtp else 0;
    const trunk_bytes: u64 = pack.split.trunk;

    // 1. Resident cap: if all routed experts fit resident beside trunk/mtp/vision/pool + serving inside B,
    // stop at the exact resident weights need so no workspace/bounce is billed and leftover room goes to context.
    // When `ctx_size` is unpinned (`expertStreamingPinnedContext == 0`), `evaluateWeightsBudget` prices the resident
    // arm at model bill + one request at the narrowest chunk, preferring resident-at-smaller-context over streamed;
    // when pinned (`--ctx-size` / `ctx_size` / `pinned_context`), full-context pricing is kept so D89 is honored.
    const resident_beside = trunk_bytes +| mtp_bytes +| vision_bytes +| shape.pool_bytes;
    const w_resident: ?u64 = if (shape.all_bytes > 0) resident_beside +| shape.all_bytes else null;
    const res_eval: ?TotalMemoryEval = if (w_resident) |wr|
        evaluateWeightsBudget(pack, wr, vision, beside_drafter, mtp_on)
    else
        null;
    if (res_eval) |re| {
        if (re.breakdown.total_need_bytes <= total_budget_bytes) {
            return .{ .fits = re };
        }
    }

    // 2. Streamed slot ladder: W(s) = fixed + s * per_slot for s in [min_slots .. max_slots].
    const workspace_bytes = try expert_plan.workspaceBytes(experts, per_expert, shape);
    const selected_bytes = @as(u64, @min(top_k, experts)) *| per_expert;
    const fixed = trunk_bytes +| mtp_bytes +| vision_bytes +| workspace_bytes +| selected_bytes +| expert_plan.BOUNCE_BYTES +| shape.pool_bytes +| shape.kept_bytes;
    const per_slot = @as(u64, layers) *| per_expert;
    const min_slots: u64 = @max(@as(u64, 2), std.math.divCeil(u64, shape.layer_floor_bytes, per_expert) catch unreachable);
    var max_slots: u64 = experts;
    var has_streamed_floor = min_slots <= max_slots;
    if (w_resident) |wr| {
        if (fixed >= wr) {
            has_streamed_floor = false;
        } else {
            const under_res = (wr - 1 - fixed) / per_slot;
            max_slots = @min(max_slots, under_res);
            has_streamed_floor = min_slots <= max_slots;
        }
    }

    const floor_eval: ?TotalMemoryEval = if (has_streamed_floor)
        evaluateWeightsBudget(pack, fixed +| min_slots *| per_slot, vision, beside_drafter, mtp_on)
    else
        null;

    if (floor_eval) |fe| {
        if (fe.breakdown.total_need_bytes <= total_budget_bytes) {
            var lo: u64 = min_slots;
            var hi: u64 = max_slots;
            var best = fe;
            if (hi > lo) {
                if (evaluateWeightsBudget(pack, fixed +| hi *| per_slot, vision, beside_drafter, mtp_on)) |top_eval| {
                    if (top_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                        return .{ .fits = top_eval };
                    }
                }
                while (hi - lo > 1) {
                    const mid = lo + (hi - lo) / 2;
                    if (evaluateWeightsBudget(pack, fixed +| mid *| per_slot, vision, beside_drafter, mtp_on)) |mid_eval| {
                        if (mid_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                            lo = mid;
                            best = mid_eval;
                            continue;
                        }
                    }
                    hi = mid;
                }
            }
            return .{ .fits = best };
        }
    }

    // 3. Even the minimum viable plan exceeds B: pick the smallest total need between streamed floor and resident cap.
    const min_eval: TotalMemoryEval = blk: {
        if (floor_eval) |fe| {
            if (res_eval) |re| {
                break :blk if (re.breakdown.total_need_bytes < fe.breakdown.total_need_bytes) re else fe;
            }
            break :blk fe;
        }
        break :blk res_eval orelse return error.SsdBudgetBelowResident;
    };
    const min_tenths = bytesToMemoryBudgetTenthsCeil(min_eval.breakdown.total_need_bytes);
    const below_vision = if (vision and pack.split.vision > 0) blk: {
        const text_only = solveMemoryBudgetForPack(pack, total_budget_bytes, false, beside_drafter, mtp_on) catch break :blk false;
        break :blk text_only == .fits;
    } else false;
    return .{ .too_small = .{
        .below_vision = below_vision,
        .floor = min_eval.breakdown,
        .min_tenths = min_tenths,
    } };
}

pub const StreamedGateSolve = union(enum) {
    gate_bytes: u64,
    too_small: @FieldType(TotalMemorySolve, "too_small"),
};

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
        if (log_errors and err == error.SsdBudgetBelowVision) log.err("[vision] --ssd-budget-gb {d} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
            budget_bytes >> 30,
            @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
        });
        return err;
    };
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, budget_bytes);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    return .{ .gate_bytes = bills_mlx.loadRequirementBytes(&planned, resident, mtp_on, 0) +| bills_mlx.ledgerBesideLoadBytes(&planned) };
}

/// PURE: returns true if a solved total-RAM plan passes all three live checks on `readings`, with room for what a load
/// on the ledger commits beside its weights (`cooler_bytes`).
fn totalMemoryPlanFitsReadings(eval: TotalMemoryEval, beside_drafter: u64, mtp_on: bool, readings: bills_machine.FitReadings) bool {
    if (expertCacheRefusal(&eval.config, eval.resident, readings) != null) return false;
    const weights = eval.resident +| beside_drafter;
    const avail = readings.preflightAvailable().bytes;
    if (bills_machine.memInsufficientForLoad(weights, avail, bills_mlx.loadRequirementBytes(&eval.config, weights, mtp_on, 0))) return false;
    // What a load on the ledger commits beside its weights stands under the same reading as its dearest check.
    const dearest = @max(eval.breakdown.budget_need_bytes, @max(eval.breakdown.fit_need_bytes, eval.breakdown.preflight_need_bytes));
    if (eval.breakdown.cooler_bytes > 0) if (avail) |a| if (dearest +| eval.breakdown.cooler_bytes > a) return false;
    return true;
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
    if (upper_tenths <= 1) return 0;
    const cap_tenths: u32 = @min(upper_tenths - 1, bills_refusal.memory_budget_max_tenths);
    const probe = solveMemoryBudgetForPack(pack, 1, vision, beside_drafter, mtp_on) catch return 0;
    const min_tenths: u32 = switch (probe) {
        .fits => 1,
        .too_small => |ts| ts.min_tenths,
    };
    if (min_tenths == 0 or min_tenths > cap_tenths) return 0;
    const floor_solve = solveMemoryBudgetForPack(pack, memoryBudgetTenthsToBytes(min_tenths), vision, beside_drafter, mtp_on) catch return 0;
    switch (floor_solve) {
        .too_small => return 0,
        .fits => |fe| if (!totalMemoryPlanFitsReadings(fe, beside_drafter, mtp_on, readings)) return 0,
    }
    if (cap_tenths > min_tenths) {
        const top_solve = solveMemoryBudgetForPack(pack, memoryBudgetTenthsToBytes(cap_tenths), vision, beside_drafter, mtp_on) catch return min_tenths;
        if (top_solve == .fits and totalMemoryPlanFitsReadings(top_solve.fits, beside_drafter, mtp_on, readings)) return cap_tenths;
    }
    var lo: u32 = min_tenths;
    var hi: u32 = cap_tenths;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const solved = solveMemoryBudgetForPack(pack, memoryBudgetTenthsToBytes(mid), vision, beside_drafter, mtp_on) catch {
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
    if (split.vision == 0) return .{ .resolved = without, .cost = .{} };
    const with: ?ExpertCacheResolution = resolveExpertCache(budget_bytes, config, split, config.stream_mtp_head, per_expert) catch |err| switch (err) {
        error.SsdBudgetBelowResident => null,
        else => return err,
    };
    if (want and with == null) return error.SsdBudgetBelowVision;
    const cost = VisionCost{
        .on = want,
        .tower_bytes = split.vision,
        .encode_bytes = arch_media.largestImageEncodeBytes(config),
        .slots_without = if (without.ledger) |l| l.slots_per_layer else 0,
        .slots_with = if (with) |w| (if (w.ledger) |l| l.slots_per_layer else null) else null,
    };
    return .{ .resolved = if (want) with.? else without, .cost = cost };
}

/// One `[vision]` line per load: its choice and source, and on a streamed load what the tower costs.
pub fn visionLoadLine(buf: []u8, choice: model_settings.VisionChoice, streamed: bool, cost: VisionCost) []const u8 {
    const tower = @as(f64, @floatFromInt(cost.tower_bytes)) / 1e9;
    const encode = @as(f64, @floatFromInt(cost.encode_bytes)) / 1e9;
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

/// A streamed load's fit check once its plan is applied (`expertCacheFitForLoad`): its refusal, or null.
pub const FitResolver = *const fn (*const model_mod.ModelConfig, u64) ?ExpertCacheRefusal;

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
            if (bills_machine.memInsufficientForLoad(weights, avail, bills_mlx.loadRequirementBytes(&at.config, weights, p.plan.mtp_on, 0))) return std.math.maxInt(u64);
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
        return bills_mlx.loadRequirementBytes(&at.config, at.resident +| p.beside, p.mtp_on, 0);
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
    config.expert_ssd_budget_bytes = if (plan.resolved.ledger != null) budget_bytes else 0;
    config.expert_workspace_bytes = plan.cache.workspace_bytes;
    config.expert_bounce_bytes = plan.cache.bounce_bytes;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(config, plan.cache.prefill_peak_bytes);
    config.expert_borrow_bytes = arch_serve.plannedBorrowBytes(config, plan.layout == .exl3_k4, plan.cache.cache_bytes);
    config.expert_vision_tower_bytes = plan.split.vision;
    config.expert_vision_encode_bytes = if (plan.vision.on) plan.vision.encode_bytes else 0;
    config.keeps_tower = plan.vision.on and config.has_vision;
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
        expert_plan.servedShape(geom, config.expert_shape),
    );
    return .{ .cache_bytes = ledger.cache_bytes, .ledger = ledger };
}

test "bf16 expert cache admission bills cache workspace bounce and resident trunk" {
    const gb: u64 = 1_000_000_000;
    const fill_peak: u64 = 2 * 5_033_164_800 + 127 * 9_830_400 + 536_870_912;
    const serving: u64 = 9 * gb;
    const needed = 10 * gb + 16 * gb + 60 * gb + 536_870_912 + fill_peak + serving;
    try std.testing.expect(expertStreamingLoadFits(needed, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
    try std.testing.expect(!expertStreamingLoadFits(needed - 1, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
}

test "a loaded streamed row reports its effective budget, an unloaded one the setting" {
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 0));
    try std.testing.expectEqual(@as(u32, 48), rowSsdBudgetGb(0, 48));
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 48));
    try std.testing.expectEqual(@as(u32, 0), rowSsdBudgetGb(0, 0));
}

test "ssd budget parses GiB and admits against the wired limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(100 * GiB, try parseSsdBudgetGb("100"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("0"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("513"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("100.5"));
    // The sysctl is the limit when it is set; otherwise Metal's recommended working set.
    try t.expectEqual(120 * GiB, (bills_machine.Ceiling{ .declared = 120 * GiB, .working_set = 96 * GiB }).planning());
    try t.expectEqual(96 * GiB, (bills_machine.Ceiling{ .working_set = 96 * GiB }).planning());
    try t.expect(ssdBudgetAdmits(80 * GiB, 8 * GiB, 96 * GiB));
    try t.expect(!ssdBudgetAdmits(100 * GiB, 8 * GiB, 96 * GiB));
    try t.expectEqual(@as(u64, 110_592), wiredLimitMbForBudget(100 * GiB, 8 * GiB));
    try t.expectEqual(@as(u64, 1), wiredLimitMbForBudget(1, 0));
}

test "bill pin: expertStreamingLoadFits" {
    var got = fixtures.PinGot{};
    got.add(expertStreamingLoadFits(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    got.add(expertStreamingLoadFits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    try fixtures.pinEq("expertStreamingLoadFits", &.{ 1, 0 }, got.slice());
}

test "the ssd budget a refused streamed load names is the largest the planner itself fits, never one it refuses" {
    const gib: u64 = 1 << 30;
    // The planner's cache is whole slots of 0.385 GB past fixed terms, and it refuses a budget below those and two slots.
    const Planner = struct {
        fixed: u64,
        pub fn needAt(p: @This(), budget: u64) ?u64 {
            const slot: u64 = 385_000_000;
            if (budget < p.fixed + 2 * slot) return null;
            return p.fixed + (budget - p.fixed) / slot * slot + (3 * gib);
        }
    };
    const planner = Planner{ .fixed = 9 * gib };
    var avail: u64 = 10 * gib;
    while (avail < 40 * gib) : (avail += 100 << 20) {
        const fits = streamedBudgetThatFits(18 * gib, avail, planner);
        if (fits == 0) {
            var b: u64 = 1;
            while (b < 18) : (b += 1) if (planner.needAt(b * gib)) |need| try testing.expect(need > avail);
            continue;
        }
        try testing.expect(fits < 18);
        try testing.expect(planner.needAt(fits * gib).? <= avail);
        if (fits + 1 < 18) try testing.expect(planner.needAt((fits + 1) * gib).? > avail);
    }
}

test "streamedBudgetThatFits: fractional-GiB budget includes the integer GiB below it" {
    const gib: u64 = 1 << 30;
    const Planner = struct {
        pub fn needAt(_: @This(), budget: u64) ?u64 {
            if (budget < 10 * gib) return null;
            return budget;
        }
    };
    const planner = Planner{};
    try testing.expectEqual(@as(u64, 46), streamedBudgetThatFits(47 * gib, 47 * gib, planner));
    const fractional = 47 * gib + (gib / 5);
    try testing.expectEqual(@as(u64, 47), streamedBudgetThatFits(fractional, 47 * gib, planner));
    try testing.expectEqual(@as(u64, 46), streamedBudgetThatFits(fractional, 46 * gib + (gib / 2), planner));
    try testing.expectEqual(@as(u64, 0), streamedBudgetThatFits(0, 47 * gib, planner));
    try testing.expectEqual(@as(u64, 0), streamedBudgetThatFits(gib / 2, 47 * gib, planner));
}

test "a streamed load whose ssd budget passes the GPU limit is refused in the load refusal's one text, its GPU limit capped by RAM" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_ssd_budget_bytes = 150 * gib;
    var buf: [2048]u8 = undefined;
    // A 128 GB Mac at macOS's default limit: no raise can hold 150 GB.
    const small = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib } }).?;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, small.err);
    const text = bills_refusal.loadMemoryRefusalText(&buf, small.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 150.0 GB for SSD streaming and the context it plans, and the GPU memory limit (macOS's default) is 96.0 GB: about 54.0 GB short.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    // The preflight's skip does not skip this check, so it is not offered.
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // A 256 GB Mac can raise its limit to hold it.
    // Its declared limit's floor is the limit less what stays unplanned under it, which the raise holds too.
    const big = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 192 * gib, .declared = 141 * gib, .total_ram = 256 * gib, .margin = gib, .unplanned = gib } }).?;
    const raised = bills_refusal.loadMemoryRefusalText(&buf, big.refusal);
    try testing.expect(std.mem.indexOf(u8, raised, "the GPU memory limit (iogpu.wired_limit_mb = 144384 MB) leaves 140.0 GB once 1.0 GB stays unplanned under it: about 10.0 GB short.") != null);
    try testing.expect(std.mem.indexOf(u8, raised, "sudo sysctl iogpu.wired_limit_mb=154700 ") != null);
}

test "a streamed load whose expert cache does not fit its ceiling is refused with the figures, the bound and its actions" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_cache_bytes = gib;
    var buf: [2048]u8 = undefined;
    // 2 GiB loaded under a 3 GiB working set leaves 1 GiB; the load needs its 1 GiB cache and 0.5 GiB resident beside the rest.
    const readings = bills_machine.FitReadings{ .ceiling = .{ .working_set = 3 * gib, .total_ram = 64 * gib, .margin = gib, .unplanned = gib }, .active = 2 * gib, .free = 10 * gib };
    const r = expertCacheRefusal(&cfg, gib / 2, readings).?;
    try testing.expectEqual(error.ExpertCacheDoesNotFit, r.err);
    try testing.expectEqual(expertStreamingFitNeed(&cfg, 0, gib / 2), r.refusal.needed);
    const text = bills_refusal.loadMemoryRefusalText(&buf, r.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "and the GPU memory limit (macOS's default) leaves 1.0 GB beside what is already loaded: about ") != null);
    try testing.expect(std.mem.indexOf(u8, text, " 10.0 GB of RAM is free.\n") != null);
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, bills_machine.wireLimitsCommand(&cmd, bills_machine.wiredLimitMbThatFits(r.refusal.needed, 3 * gib, 64 * gib).?)) != null);
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // Under a declared limit the ceiling is its floor, and the refusal names that limit.
    var floored = readings;
    floored.ceiling.declared = 2048 << 20;
    const f = expertCacheRefusal(&cfg, gib / 2, floored).?;
    try testing.expect(std.mem.indexOf(u8, bills_refusal.loadMemoryRefusalText(&buf, f.refusal), "the GPU memory limit (iogpu.wired_limit_mb = 2048 MB) leaves 0.0 GB beside what is already loaded") != null);
    try testing.expect(expertCacheRefusal(&cfg, gib / 2, .{ .ceiling = .{ .working_set = 64 * gib }, .free = 64 * gib }) == null);
}

test "the ssd budget is admitted against the ceiling the preflight and admission read: a declared limit's floor" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    // M1's 32 GB Mac: iogpu.wired_limit_mb 28000, its floor 26976 MB under the 1 GiB margin, the ceiling it logs.
    const m1 = bills_machine.FitReadings{ .ceiling = .{ .declared = 28000 * mib, .working_set = 21 * gib, .total_ram = 32 * gib, .margin = gib, .unplanned = gib } };
    cfg.expert_ssd_budget_bytes = 27 * gib;
    const r = expertCacheRefusal(&cfg, 0, m1) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, r.err);
    try testing.expectEqual(@as(?u64, 26976 * mib), r.refusal.avail.bytes);
    // M1's --ssd-budget-gb 30: no GPU limit this Mac can wire holds it, so none is offered.
    cfg.expert_ssd_budget_bytes = 30 * gib;
    var buf: [2048]u8 = undefined;
    const text = bills_refusal.loadMemoryRefusalText(&buf, expertCacheRefusal(&cfg, 0, m1).?.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
}

test "expertCacheRefusal treats unread os_free == 0 as unknown, honors iOS proc_free, and marks pure free_ram refusal as preflight" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_cache_bytes = 20 * gib;
    cfg.expert_workspace_bytes = 2 * gib;
    cfg.expert_bounce_bytes = 512 * mib;

    // 1. Unread os_free == 0 (free_known == false): falls back to working_set (96 GiB) and admits 30 GiB.
    const raw_unread: bills_machine.RawMemoryReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .os_free = 0,
    };
    try testing.expectEqual(@as(?ExpertCacheRefusal, null), expertCacheRefusal(&cfg, 10 * gib, raw_unread.project(0)));

    // 2. Pure transient free_ram refusal (working_set 96 GiB holds it, free RAM 15 GiB does not):
    //    classified as `.check = .preflight` so `model_load` settles first, honors `--skip-mem-preflight`, and names the flag.
    const low_free: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .free = 15 * gib,
        .free_known = true,
    };
    const refused = expertCacheRefusal(&cfg, 10 * gib, low_free) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ExpertCacheDoesNotFit, refused.err);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, refused.refusal.avail.bound());
    try testing.expectEqual(bills_refusal.LoadMemoryRefusal.Check.preflight, refused.refusal.check);
    var buf: [2048]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, bills_refusal.loadMemoryRefusalText(&buf, refused.refusal), "--skip-mem-preflight") != null);

    // 3. Static GPU working-set refusal (working_set 20 GiB < need) stays `.check = .fit` even when free RAM is also low.
    const too_small_gpu: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 20 * gib, .total_ram = 128 * gib },
        .free = 10 * gib,
        .free_known = true,
    };
    const gpu_refused = expertCacheRefusal(&cfg, 10 * gib, too_small_gpu) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(bills_refusal.LoadMemoryRefusal.Check.fit, gpu_refused.refusal.check);

    // 4. iOS proc_free > os_free: trusts proc_free (60 GiB) over host os_free (5 GiB) and admits.
    const ios_ok: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .free = 5 * gib,
        .free_known = true,
        .proc_free = 60 * gib,
        .proc_free_known = true,
    };
    try testing.expectEqual(@as(?ExpertCacheRefusal, null), expertCacheRefusal(&cfg, 10 * gib, ios_ok));
}

test "parseMemoryBudgetGbTenths: strict 1-decimal-digit parser and exact GiB bytes" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(@as(u32, 460), try parseMemoryBudgetGbTenths("46"));
    try t.expectEqual(@as(u32, 455), try parseMemoryBudgetGbTenths("45.5"));
    try t.expectEqual(@as(u32, 460), try parseMemoryBudgetGbTenths("46.0"));
    try t.expectEqual(@as(u32, 5), try parseMemoryBudgetGbTenths("0.5"));
    try t.expectEqual(@as(u32, 1), try parseMemoryBudgetGbTenths("0.1"));
    try t.expectEqual(@as(u32, 5120), try parseMemoryBudgetGbTenths("512"));
    try t.expectEqual(@as(u32, 5120), try parseMemoryBudgetGbTenths("512.0"));

    try t.expectEqual(@as(u64, 46) * GiB, try parseMemoryBudgetGb("46"));
    try t.expectEqual((@as(u64, 455) * GiB) / 10, try parseMemoryBudgetGb("45.5"));
    try t.expectEqual((@as(u64, 5) * GiB) / 10, try parseMemoryBudgetGb("0.5"));
    try t.expectEqual(@as(u64, 512) * GiB, try parseMemoryBudgetGb("512.0"));

    for ([_][]const u8{
        "",    "0",    "0.0",    "45.25", "45.00", "45.", ".5",
        "-1",  "-0.5", "+46",    "45_0",  "512.1", "513", "abc",
        " 46", "46 ",  "45.5.0", "1e2",
    }) |bad| {
        try t.expectError(error.InvalidMemoryBudgetGb, parseMemoryBudgetGbTenths(bad));
        try t.expectError(error.InvalidMemoryBudgetGb, parseMemoryBudgetGb(bad));
    }

    // Exact rounding invariant: passing the rounded-up tenths always yields >= bytes, and tenths-1 yields < bytes.
    for ([_]u64{
        1,
        memoryBudgetTenthsToBytes(1),
        memoryBudgetTenthsToBytes(1) + 1,
        memoryBudgetTenthsToBytes(455) - 1,
        memoryBudgetTenthsToBytes(455),
        memoryBudgetTenthsToBytes(455) + 1,
        46 * GiB,
        46 * GiB + 1,
        512 * GiB,
    }) |bytes| {
        const ceil_t = bytesToMemoryBudgetTenthsCeil(bytes);
        try t.expect(memoryBudgetTenthsToBytes(ceil_t) >= bytes);
        if (ceil_t > 1) try t.expect(memoryBudgetTenthsToBytes(ceil_t - 1) < bytes);
    }

    var buf: [16]u8 = undefined;
    try t.expectEqualStrings("46", bills_refusal.formatTenthsGb(&buf, 460));
    try t.expectEqualStrings("45.5", bills_refusal.formatTenthsGb(&buf, 455));
    try t.expectEqualStrings("0.5", bills_refusal.formatTenthsGb(&buf, 5));
    try t.expectEqualStrings("46.0", bills_refusal.formatTenthsGbDecimal(&buf, 460));
    try t.expectEqualStrings("45.5", bills_refusal.formatTenthsGbDecimal(&buf, 455));
}

test "budget flags: mutual exclusion and Sushi 2.0 deprecation messages" {
    const t = std.testing;
    try checkBudgetFlagConflict(0, 0);
    try checkBudgetFlagConflict(460, 0);
    try checkBudgetFlagConflict(0, 41 << 30);
    try t.expectError(error.ConflictingBudgetFlags, checkBudgetFlagConflict(460, 41 << 30));
    try t.expect(std.mem.indexOf(u8, budget_flags_conflict_msg, "--memory-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, budget_flags_conflict_msg, "--ssd-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_flag_deprecated_msg, "--memory-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_flag_deprecated_msg, "Sushi 2.0") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_setting_deprecated_msg, "memory_budget_gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_setting_deprecated_msg, "Sushi 2.0") != null);
}

test "resolveStreamedColdLoadGate: total_memory keeps ev.breakdown.total_need_bytes (including cooler_bytes) and weights_only uses planned config plus ledgerBesideLoadBytes" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = t.allocator;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_parse.parseConfig(io, a, root);
    defer cfg.deinit(a);
    cfg.expert_quant_codebook = .spec1;
    @import("cooler_side.zig").forTest(&cfg, true);

    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    const assistant_bytes: u64 = 750 * 1024 * 1024;
    const geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 12 * gib, .mtp = 0, .vision = 0 },
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{
                .all_bytes = layers * experts * per_expert,
                .pool_bytes = cfg.expertPoolBytes(),
            },
        },
    };
    const pack = packFromGeometry(&geom, &cfg, assistant_bytes);
    try t.expect(bills_ledger.ledgerArch(&pack.streamed));
    const total_budget: u64 = 48 * gib;
    const ev = (try solveMemoryBudgetForPack(&pack, total_budget, false, 0, false)).fits;
    try t.expect(ev.breakdown.cooler_bytes >= bills_machine.billMarginBytes());
    try t.expectEqual(bills_mlx.ledgerBesideLoadBytes(&ev.config), ev.breakdown.cooler_bytes);

    // (a) Under .total_memory: Stage-1 eviction estimate MUST equal ev.breakdown.total_need_bytes (including cooler_bytes).
    const gate_total = (try resolveStreamedColdLoadGate(&pack, .total_memory, total_budget, false, false, false)).gate_bytes;
    try t.expectEqual(ev.breakdown.total_need_bytes, gate_total);

    // (b) Under .weights_only: Stage-1 eviction estimate MUST apply plan to a config copy and include ledgerBesideLoadBytes + assistant_bytes.
    const w_budget = ev.breakdown.weights_budget_bytes;
    const plan = try planFromPack(&pack, w_budget, false);
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, w_budget);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const want_weights = bills_mlx.loadRequirementBytes(&planned, resident, false, 0) +| bills_mlx.ledgerBesideLoadBytes(&planned);
    const gate_weights = (try resolveStreamedColdLoadGate(&pack, .weights_only, w_budget, false, false, false)).gate_bytes;
    try t.expectEqual(want_weights, gate_weights);
    try t.expect(gate_weights >= resident +| bills_mlx.ledgerBesideLoadBytes(&planned));
}

test "the expert cache resolves from --ssd-budget-gb" {
    const t = testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;

    const from_budget = try resolveExpertCache(60 * GiB, &cfg, split, false, fused);
    try t.expect(from_budget.ledger != null);
    try t.expectEqual(@as(u16, 102), from_budget.ledger.?.slots_per_layer);
    try t.expectEqual(from_budget.ledger.?.cache_bytes, from_budget.cache_bytes);

    const with_mtp = try resolveExpertCache(60 * GiB, &cfg, split, true, fused);
    try t.expectEqual(@as(u16, 91), with_mtp.ledger.?.slots_per_layer);

    const no_budget = try resolveExpertCache(0, &cfg, split, false, fused);
    try t.expectEqual(@as(u64, 0), no_budget.cache_bytes);
    try t.expect(no_budget.ledger == null);

    try t.expectError(error.SsdBudgetBelowResident, resolveExpertCache(14 * GiB, &cfg, split, false, fused));
}

test "streamed vision: the tower comes out of the ssd budget only when asked, refused by name when it does not fit" {
    const t = testing;
    const cfg = model_mod.ModelConfig{
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2560,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 0, .vision = 897_862_112 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;
    const encode = arch_media.largestImageEncodeBytes(&cfg);
    try t.expect(encode > 0);

    const off = try resolveStreamedVision(60 * GiB, &cfg, split, fused, false);
    try t.expect(!off.cost.on);
    try t.expectEqual(@as(u64, 0), off.resolved.ledger.?.vision_bytes);
    const on = try resolveStreamedVision(60 * GiB, &cfg, split, fused, true);
    try t.expect(on.cost.on);
    try t.expectEqual(split.vision, on.resolved.ledger.?.vision_bytes);
    try t.expectEqual(encode, on.cost.encode_bytes);
    try t.expectEqual(off.resolved.ledger.?.slots_per_layer, on.cost.slots_without);
    try t.expectEqual(on.resolved.ledger.?.slots_per_layer, on.cost.slots_with.?);
    try t.expect(on.cost.slots_with.? < on.cost.slots_without);
    // Off, the plan still prices what --vision would take.
    try t.expectEqual(on.cost.slots_with, off.cost.slots_with);

    const fixed = split.trunk + 522 * fused + expert_plan.BOUNCE_BYTES;
    const tight = fixed + 2 * 48 * fused;
    try t.expectEqual(@as(?u16, null), (try resolveStreamedVision(tight, &cfg, split, fused, false)).cost.slots_with);
    try t.expectError(error.SsdBudgetBelowVision, resolveStreamedVision(tight, &cfg, split, fused, true));
    try t.expectError(error.SsdBudgetBelowResident, resolveStreamedVision(14 * GiB, &cfg, split, fused, true));

    var bare = split;
    bare.vision = 0;
    try t.expect(!(try resolveStreamedVision(60 * GiB, &cfg, bare, fused, true)).cost.on);
}

test "the vision load line names its source, and what --vision would cost a streamed load" {
    const t = testing;
    var buf: [256]u8 = undefined;
    const cost = VisionCost{ .tower_bytes = 900_000_000, .encode_bytes = 1_700_000_000, .slots_without = 103, .slots_with = 101 };
    const off = visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cost);
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB, -2 slots/layer)", off);
    var on_cost = cost;
    on_cost.on = true;
    try t.expectEqualStrings("[vision] on (--vision): tower 0.90 GB in the ssd budget (-2 slots/layer); an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .flag }, true, on_cost));
    var cache_cost = cost;
    cache_cost.slots_with = null;
    cache_cost.slots_without = 0;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB resident)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    cache_cost.on = true;
    try t.expectEqualStrings("[vision] on (model-settings.json): tower 0.90 GB resident beside the expert cache; an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .model_settings }, true, cache_cost));
    cache_cost.on = false;
    cache_cost.slots_without = 103;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB: more than this ssd budget holds)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    try t.expectEqualStrings("[vision] off (--no-vision)", visionLoadLine(&buf, .{ .on = false, .source = .flag }, true, cost));
    try t.expectEqualStrings("[vision] on (default)", visionLoadLine(&buf, .{ .on = true, .source = .default }, false, .{}));
    try t.expectEqualStrings("[vision] off (model-settings.json)", visionLoadLine(&buf, .{ .on = false, .source = .model_settings }, false, .{}));
}

test "a load with no flag and no setting takes its RAM tier's budget" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // Tiers read from physical RAM within a few percent, never from exact bytes.
    try t.expectEqual(RamTier.gb96, ramTier(96 * GiB).?);
    try t.expectEqual(RamTier.gb128, ramTier(137_438_953_472).?);
    try t.expectEqual(RamTier.gb128, ramTier(127 * GiB).?);
    try t.expectEqual(RamTier.gb192, ramTier(192 * GiB).?);
    try t.expectEqual(RamTier.gb256, ramTier(256 * GiB).?);
    try t.expectEqual(RamTier.gb512, ramTier(512 * GiB).?);
    // Any other size has no default: the budget stays required.
    try t.expectEqual(@as(?RamTier, null), ramTier(1024 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(0));

    // Roomy limits: 96 GB takes 80; 128 GB takes 108 only with the wired limit raised to 120000 MB or more.
    const roomy = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB };
    const beside = 5 * GB;
    const tp0: TestPreflight = .{};
    const d128 = ramDefaultBudget(.gb128, 0, beside, roomy, tp0.needPlanner());
    try t.expectEqual(108 * GiB, d128.bytes);
    try t.expectEqual(@as(u64, 125_000), d128.wired_limit_mb);
    try t.expect(!d128.resident);
    try t.expectEqualStrings("", d128.bound_by);
    try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, roomy, tp0.needPlanner()).bytes);
    var at = roomy;
    at.wired_limit = 120_000 << 20;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, beside, at, tp0.needPlanner()).bytes);
    for ([_]u64{ 0, 119_999 << 20 }) |below| {
        var unset = roomy;
        unset.wired_limit = below;
        const d = ramDefaultBudget(.gb128, 0, beside, unset, tp0.needPlanner());
        try t.expectEqual(96 * GiB, d.bytes);
        try t.expectEqual(@as(u64, 0), d.wired_limit_mb);
        // The 96 GB tier does not read the wired limit.
        try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, unset, tp0.needPlanner()).bytes);
    }

    // The flag wins, and the setting outranks the default; neither reaches `ramDefaultBudget`.
    try t.expectEqual(60 * GiB, resolveSsdBudget(60 * GiB, 40, true).bytes);
    const settings = resolveSsdBudget(0, 40, true);
    try t.expectEqual(40 * GiB, settings.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, settings.origin);
    // A 64 GB Mac has no tier: the choice stays unset and the load refuses by name.
    try t.expectEqual(SsdBudgetOrigin.none, resolveSsdBudget(0, 0, true).origin);

    // A low wire limit steps the default down to the largest whole GiB the limit holds, and names the limit.
    const low = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 100 * GB, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const stepped = ramDefaultBudget(.gb128, 0, beside, low, tp0.needPlanner());
    const room = 100 * GB - GiB - beside;
    try t.expectEqual(room / GiB * GiB, stepped.bytes);
    try t.expect(stepped.bytes < 108 * GiB);
    try t.expectEqual(108 * GiB, stepped.wanted_bytes);
    try t.expectEqualStrings("the GPU working set", stepped.bound_by);
    // The user-wire cap binds when it is the lower one, and holds what stands beside the weights as the ceiling does.
    const wired = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 100 * GB, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const by_wire = ramDefaultBudget(.gb128, 0, beside, wired, tp0.needPlanner());
    try t.expect(beside > 0);
    try t.expectEqual((100 * GB - GiB - beside) / GiB * GiB, by_wire.bytes);
    try t.expectEqualStrings("vm.global_user_wire_limit", by_wire.bound_by);
    // The step-down never lands on a budget the wired-limit preflight refuses.
    try t.expect(by_wire.bytes + beside + GiB <= 125 * GB);
}

test "192, 256 and 512 GB Macs load the shipped pack fully resident, a pack too big for the limits streams instead" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // The shipped STQ pack: trunk 4.25 + DSpark 3.92 + tower 0.50 + Engram rows 0.57, the 1 GiB decode pool, 119.6 GB of experts.
    const shipped: u64 = 9_240_000_000 + GiB + 119_600_000_000;
    const beside = 3_400_000_000 + 1_600_000_000;
    const tp0: TestPreflight = .{};
    for ([_]struct { tier: RamTier, ceiling: u64, wire: u64 }{
        .{ .tier = .gb192, .ceiling = 172 * GB, .wire = 175 * GB },
        .{ .tier = .gb256, .ceiling = 230 * GB, .wire = 233 * GB },
        .{ .tier = .gb512, .ceiling = 460 * GB, .wire = 466 * GB },
    }) |c| {
        const limits = bills_machine.BudgetLimits{ .ceiling = c.ceiling, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = c.wire, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
        const d = ramDefaultBudget(c.tier, shipped, beside, limits, tp0.needPlanner());
        try t.expect(d.resident);
        try t.expectEqual(shipped, d.bytes);
        try t.expectEqualStrings("", d.bound_by);
        // A pack that cannot be resident here streams at the largest budget that fits.
        const big = ramDefaultBudget(c.tier, c.ceiling, beside, limits, tp0.needPlanner());
        try t.expect(!big.resident);
        try t.expect(big.bytes < c.ceiling);
        try t.expectEqual(c.ceiling, big.wanted_bytes);
        try t.expectEqualStrings("the GPU working set", big.bound_by);
        // A pack with no resident layout (need 0) streams with nothing to warn about.
        const none = ramDefaultBudget(c.tier, 0, beside, limits, tp0.needPlanner());
        try t.expect(!none.resident);
        try t.expectEqualStrings("", none.bound_by);
    }
    // 128 and 96 GB never take the resident arm, whatever the pack.
    const roomy = bills_machine.BudgetLimits{ .ceiling = 400 * GB, .ceiling_name = "x", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    try t.expect(!ramDefaultBudget(.gb128, shipped, beside, roomy, tp0.needPlanner()).resident);
    try t.expect(!ramDefaultBudget(.gb96, shipped, beside, roomy, tp0.needPlanner()).resident);
    // The flag still wins on any tier.
    try t.expectEqual(50 * GiB, resolveSsdBudget(50 * GiB, 0, true).bytes);
}

/// The load preflight's need at a budget, as `BudgetPlanner.needAt` gives it: the budget plus what it bills past it.
const TestPreflight = struct {
    over: u64 = 0,

    pub fn needAt(p: TestPreflight, budget: u64) ?u64 {
        return budget + p.over;
    }

    fn needPlanner(p: *const TestPreflight) NeedPlanner {
        return NeedPlanner.from(TestPreflight, p);
    }
};

test "a default budget the load's free RAM cannot hold steps down to the largest its preflight admits; 128 GB keeps 96 and 108 where free RAM holds them" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // 256 GB, the FP8-trunk FP4-expert release checkpoint: too big to be resident, so the 248 GB wired limit steps the
    // default down to 237; the preflight then needs 239.8 GB against 217.3 GB free.
    const preflight = TestPreflight{ .over = 28 * GiB / 10 };
    var limits = bills_machine.BudgetLimits{ .wired_limit = 248 << 30, .ceiling = 248 * GiB, .ceiling_name = "iogpu.wired_limit_mb", .margin = 8 * GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const release_resident: u64 = 300 * GiB;
    try t.expectEqual(237 * GiB, ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight.needPlanner()).bytes);
    limits.free = 2173 * GiB / 10;
    const d = ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight.needPlanner());
    try t.expectEqual(214 * GiB, d.bytes);
    try t.expect(preflight.needAt(d.bytes).? <= limits.free.?);
    try t.expect(preflight.needAt(d.bytes + GiB).? > limits.free.?);
    try t.expect(!d.resident);
    try t.expectEqualStrings("free RAM", d.bound_by);
    // A resident default free RAM cannot hold streams at the largest budget it does.
    var roomy256 = limits;
    roomy256.free = 120 * GiB;
    const shipped = ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight.needPlanner());
    try t.expect(!shipped.resident);
    try t.expectEqual(117 * GiB, shipped.bytes);
    roomy256.free = 140 * GiB;
    try t.expect(ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight.needPlanner()).resident);

    // 128 GB: an idle Mac's free RAM holds 108 (wired limit raised) and 96 (not): both kept, as with no reading.
    const GB: u64 = 1_000_000_000;
    var at = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB, .free = 118 * GiB };
    const d108 = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner());
    try t.expectEqual(108 * GiB, d108.bytes);
    try t.expectEqual(@as(u64, 125_000), d108.wired_limit_mb);
    try t.expectEqualStrings("", d108.bound_by);
    var unset = at;
    unset.wired_limit = 0;
    try t.expectEqual(96 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, unset, preflight.needPlanner()).bytes);
    // Other apps holding RAM step it down instead of a refused load; an unread reading never does.
    at.free = 100 * GiB;
    const held = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner());
    try t.expectEqual(97 * GiB, held.bytes);
    try t.expectEqual(@as(u64, 0), held.wired_limit_mb);
    try t.expectEqualStrings("free RAM", held.bound_by);
    at.free = null;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner()).bytes);
    // Free RAM too short for any budget leaves the default to the preflight, which refuses it by name.
    at.free = GiB;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner()).bytes);
}

test "the 96, 128, 192 and 256 GB tiers choose what they chose before the 48 and 64 GB tiers joined" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const roomy = bills_machine.BudgetLimits{ .ceiling = 400 * GiB, .ceiling_name = "the GPU working-set limit", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    var raised = roomy;
    raised.wired_limit = 125_000 << 20;
    var tight = roomy;
    tight.ceiling = 60 * GiB;
    const cases = [_]struct { tier: RamTier, limits: bills_machine.BudgetLimits, need: u64, bytes: u64, resident: bool, wanted: u64, bound: []const u8 }{
        .{ .tier = .gb96, .limits = roomy, .need = 90 * GiB, .bytes = 80 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "" },
        .{ .tier = .gb96, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb128, .limits = roomy, .need = 0, .bytes = 96 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = raised, .need = 0, .bytes = 108 * GiB, .resident = false, .wanted = 108 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb192, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb192, .limits = tight, .need = 130 * GiB, .bytes = 52 * GiB, .resident = false, .wanted = 130 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb256, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb256, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 0, .bound = "" },
    };
    const tp0: TestPreflight = .{};
    for (cases) |c| {
        const d = ramDefaultBudget(c.tier, c.need, 7 * GiB, c.limits, tp0.needPlanner());
        errdefer std.debug.print("{s}: {d} GiB resident {}, wanted {d} GiB, bound by '{s}'\n", .{ @tagName(c.tier), d.bytes >> 30, d.resident, d.wanted_bytes >> 30, d.bound_by });
        try t.expectEqual(c.bytes, d.bytes);
        try t.expectEqual(c.resident, d.resident);
        try t.expectEqual(c.wanted, d.wanted_bytes);
        try t.expectEqualStrings(c.bound, d.bound_by);
    }
}

test "a 48 and a 64 GB Mac are RAM tiers within 3% of their size; a 32 or 36 GB Mac has none and its load refuses by name" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB));
    try t.expectEqual(@as(?RamTier, .gb48), ramTier(48 * GiB));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB * 103 / 100));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(621 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(614 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(32 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(36 * GiB));
    // A model that asks for a RAM default takes it on the Mac the machine reports, and a load with no budget source on a
    // Mac with no tier refuses.
    const asks = ModelConfig{ .serve_defaults = .{ .ram_budget = true } };
    const was = status.total_mem_override;
    defer status.total_mem_override = was;
    status.total_mem_override = 64 * GiB;
    try t.expectEqual(@as(?RamTier, .gb64), ramDefaultTierFor(&asks));
    try requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks));
    status.total_mem_override = 512 * GiB;
    try t.expectEqual(@as(?RamTier, .gb512), ramDefaultTierFor(&asks));
    try requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks));
    status.total_mem_override = 36 * GiB;
    try t.expectError(error.ExpertStreamingRequired, requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks)));
}

/// A streamed plan's preflight need as the user's 64 GB Mac read it: a budget holds the pack resident from 46 GiB (47.2
/// GiB needed in all) and, streamed, adds 4.2 GiB of warmup and context to the budget.
const SixtyFourPreflight = struct {
    pub fn needAt(_: SixtyFourPreflight, budget: u64) ?u64 {
        const GiB: u64 = 1 << 30;
        return @min(budget + 42 * GiB / 10, 472 * GiB / 10);
    }

    fn needPlanner() NeedPlanner {
        const p: SixtyFourPreflight = .{};
        return NeedPlanner.fromStateless(struct {
            fn call(budget: u64) ?u64 {
                return p.needAt(budget);
            }
        }.call);
    }
};

test "a 64 GB Mac with no budget flag loads the pack resident where it fits, else at the largest streamed budget its preflight admits, never a refusal while one fits" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // `iogpu.wired_limit_mb=60000` and both user-wire limits raised.
    const wired: u64 = 60_000 << 20;
    const limits = bills_machine.BudgetLimits{ .wired_limit = wired, .ceiling = wired, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const resident_need = 472 * GiB / 10;
    const beside = 3 * GiB;
    const pf = SixtyFourPreflight.needPlanner();
    // 45.2 GiB free: the resident default does not fit it, so it steps down to what does.
    var idle = limits;
    idle.free = 452 * GiB / 10;
    const d = ramDefaultBudget(.gb64, resident_need, beside, idle, pf);
    errdefer std.debug.print("64 GB: {d} GiB resident {}, wanted {d} B, bound by '{s}'\n", .{ d.bytes >> 30, d.resident, d.wanted_bytes, d.bound_by });
    try t.expectEqual(41 * GiB, d.bytes);
    try t.expect(!d.resident);
    try t.expectEqual(resident_need, d.wanted_bytes);
    try t.expectEqualStrings("free RAM", d.bound_by);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes).? <= idle.free.?);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes + GiB).? > idle.free.?);
    // Free RAM that holds the pack loads it resident, and the load line names no limit.
    idle.free = 50 * GiB;
    const resident = ramDefaultBudget(.gb64, resident_need, beside, idle, pf);
    try t.expect(resident.resident);
    try t.expectEqual(resident_need, resident.bytes);
    try t.expectEqualStrings("", resident.bound_by);
    // A pack the limits cannot hold resident, or one with no resident layout, streams at the largest budget they admit.
    const big = ramDefaultBudget(.gb64, 90 * GiB, beside, limits, pf);
    try t.expect(!big.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, big.bytes);
    const none = ramDefaultBudget(.gb64, 0, beside, limits, pf);
    try t.expect(!none.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, none.bytes);
    // The 48 GB Mac reads the same rule at its own limits.
    const wired48: u64 = 36_000 << 20;
    var lim48 = bills_machine.BudgetLimits{ .wired_limit = wired48, .ceiling = wired48, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired48, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    lim48.free = 30 * GiB;
    const small = ramDefaultBudget(.gb48, 20 * GiB, beside, lim48, pf);
    try t.expect(small.resident);
    try t.expectEqual(20 * GiB, small.bytes);
    const stepped = ramDefaultBudget(.gb48, resident_need, beside, lim48, pf);
    try t.expect(!stepped.resident);
    try t.expect(stepped.bytes > 0 and stepped.bytes <= 25 * GiB);
    try t.expect(SixtyFourPreflight.needAt(.{}, stepped.bytes).? <= lim48.free.?);
}

test "only a model with serve defaults takes a RAM-tier default, and the load lines name the arm" {
    const t = testing;
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "qwen4_exp" }));
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "glm5_next" }));
    var buf: [160]u8 = undefined;
    const GiB: u64 = 1 << 30;
    try t.expectEqualStrings("[expert-stream] ssd budget: resident (RAM default)", budgetOriginLine(&buf, .{ .bytes = 130 * GiB, .origin = .ram_default, .setting_ignored = false }, true));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default, iogpu.wired_limit_mb 125000)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = 125_000 }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 60 GiB (--ssd-budget-gb)", budgetOriginLine(&buf, .{ .bytes = 60 * GiB, .origin = .flag, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 40 GiB (model-settings.json)", budgetOriginLine(&buf, .{ .bytes = 40 * GiB, .origin = .model_settings, .setting_ignored = false }, false));
    const d = RamDefault{ .bytes = 102 * GiB, .resident = false, .wanted_bytes = 108 * GiB, .bound_by = "the GPU working-set limit" };
    try t.expectEqualStrings("[expert-stream] default ssd budget 108 GiB does not fit the GPU working-set limit; using 102 GiB streamed", stepDownLine(&buf, d));
}

test "the ssd budget falls back to the per-model setting, and a non-streaming model ignores it" {
    const t = testing;
    const GiB: u64 = 1 << 30;

    const flag_wins = resolveSsdBudget(60 * GiB, 40, true);
    try t.expectEqual(60 * GiB, flag_wins.bytes);
    try t.expectEqual(SsdBudgetOrigin.flag, flag_wins.origin);
    try t.expect(!flag_wins.setting_ignored);

    const from_setting = resolveSsdBudget(0, 60, true);
    try t.expectEqual(60 * GiB, from_setting.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, from_setting.origin);
    try t.expect(!from_setting.setting_ignored);

    const neither = resolveSsdBudget(0, 0, true);
    try t.expectEqual(@as(u64, 0), neither.bytes);
    try t.expectEqual(SsdBudgetOrigin.none, neither.origin);

    const not_streaming = resolveSsdBudget(0, 60, false);
    try t.expectEqual(@as(u64, 0), not_streaming.bytes);
    try t.expect(not_streaming.setting_ignored);
    try t.expect(!resolveSsdBudget(0, 0, false).setting_ignored);

    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const via_setting = try resolveExpertCache(resolveSsdBudget(0, 60, true).bytes, &cfg, split, false, 9_830_400);
    try t.expectEqual(@as(u16, 102), via_setting.ledger.?.slots_per_layer);
}

test "EXL3 streaming CPU settings budget engages the EXL3 loader" {
    try test_note.needArchs(&.{"qwen4"});
    // The streamed load refuses an EXL3 layout by name; the budget used to engage it anyway, so a
    // settings-file budget made the pack unloadable with a "re-convert the pack" 503.
    const t = std.testing;
    var q4 = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 4,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .hidden_size = 128,
        .moe_intermediate_size = 128,
        .expert_layout = .exl3_k4,
    };
    q4.overrides.ssd_budget_gb = 60;
    try t.expect(q4.supportsExpertStreaming());
    const budget = resolveSsdBudget(0, q4.overrides.ssd_budget_gb, q4.supportsExpertStreaming());
    try t.expect(!budget.setting_ignored);
    try t.expectEqual(@as(u64, 60 << 30), budget.bytes);
    try t.expect(expert_plan.expertStreamingEngaged(q4.supportsExpertStreaming(), q4.expertStreamingRequired(), budget.bytes));
}

test "resolveBudget: explicit CLI flag overrides settings and switches modes cleanly; legacy ssd_budget_gb preserved" {
    const GiB: u64 = 1 << 30;
    // CLI --memory-budget-gb overrides saved ssd_budget_gb (switches mode cleanly).
    const cli_mem = resolveBudget(455, 0, 0, 40, true);
    try testing.expectEqual(BudgetMode.total_memory, cli_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_mem.origin);
    try testing.expectEqual(@as(u32, 455), cli_mem.tenths);
    try testing.expectEqual((@as(u64, 455) * GiB) / 10, cli_mem.bytes);

    // CLI --ssd-budget-gb overrides saved memory_budget_gb (preserves weights-only 1.x behavior).
    const cli_ssd = resolveBudget(0, 41 * GiB, 455, 0, true);
    try testing.expectEqual(BudgetMode.weights_only, cli_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, cli_ssd.bytes);

    // Model-settings memory_budget_gb when no CLI flag.
    const set_mem = resolveBudget(0, 0, 460, 0, true);
    try testing.expectEqual(BudgetMode.total_memory, set_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_mem.origin);
    try testing.expectEqual(@as(u32, 460), set_mem.tenths);
    try testing.expectEqual(@as(u64, 46) * GiB, set_mem.bytes);

    // Model-settings ssd_budget_gb when no CLI flag (weights-only preserved).
    const set_ssd = resolveBudget(0, 0, 0, 41, true);
    try testing.expectEqual(BudgetMode.weights_only, set_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, set_ssd.bytes);

    // Non-streaming model ignores either setting.
    try testing.expect(resolveBudget(0, 0, 455, 0, false).setting_ignored);
    try testing.expect(resolveBudget(0, 0, 0, 41, false).setting_ignored);
    try testing.expect(!resolveBudget(0, 0, 0, 0, false).setting_ignored);
}

fn syntheticQwenPack(io: std.Io, allocator: std.mem.Allocator, on_cooler: bool, with_all_bytes: bool, vision_bytes: u64) !StreamingPack {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_parse.parseConfig(io, allocator, root);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    @import("cooler_side.zig").forTest(&cfg, on_cooler);
    cfg.has_vision = vision_bytes > 0;
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    cfg.expert_shape = .{
        .all_bytes = if (with_all_bytes) layers * experts * per_expert else 0,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const GiB: u64 = 1 << 30;
    return .{
        .streamed = cfg,
        .split = .{ .trunk = 12 * GiB, .mtp = 0, .vision = vision_bytes },
        .per_expert = per_expert,
    };
}

test "solveMemoryBudgetForPack: unpinned resident arm prices heldPointsBill and --prefill-chunk-min with zero gap and no double-count" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    var pack = try syntheticQwenPack(io, a, true, true, 0);
    defer pack.streamed.deinit(a);
    const layers: u64 = pack.streamed.expertLayerCount();
    const experts: u64 = pack.streamed.keptExperts();
    pack.per_expert = 1_450_000;
    pack.streamed.expert_shape.all_bytes = layers * experts * pack.per_expert;
    pack.streamed.overrides.max_concurrent = 4;
    pack.streamed.max_concurrent = 4;

    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_stride = bills_server_state.ssm_checkpoint_stride;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.ssm_checkpoint_stride = saved_stride;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }

    // 1. Enable SSD-first tier with max_concurrent=4 so heldPointsBill > 0 (committed on `bill.host` at seal).
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 64 * GiB, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.ssm_checkpoint_stride = 8192;
    settings_resolve.launch.prefill_chunk_min = null;

    const ev_512 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_512.breakdown.resident);
    const held_pts = bills_policy.heldPointsBill(&ev_512.config);
    try testing.expect(held_pts > 0);
    const margin = bills_machine.billMarginBytes();
    const warm_512 = bills_mlx.warmFloorChunkBytes(&ev_512.config);
    try testing.expectEqual(margin +| held_pts +| warm_512, ev_512.breakdown.cooler_bytes);

    // At the exact solved budget `B = ev_512.breakdown.total_need_bytes`, `static_bill.open` subtracts
    // `weights + billMarginBytes + heldPointsBill`; remaining room must still hold `warm_512` + one 512-tok request.
    const terms_512 = bills_ledger.ledgerTermsAt(&ev_512.config, bills_policy.defaultKvBits(&ev_512.config), 512).?;
    const open_room_512 = ev_512.breakdown.total_need_bytes -| ev_512.breakdown.weights_budget_bytes -| margin -| held_pts;
    try testing.expect(open_room_512 >= warm_512 +| terms_512.at(512));

    // Verify `ledgerDesiredBudget` does NOT double-count `heldPointsBill` (both at resolved concurrency and at max_concurrent=4).
    const conc: u64 = @max(1, ev_512.config.max_concurrent);
    const desired = bills_mlx.ledgerDesiredBudget(&ev_512.config, ev_512.breakdown.weights_budget_bytes);
    const full_req = bills_ledger.ledgerRequestBeforeLoad(&ev_512.config, bills_ledger.ledgerWindow(&ev_512.config)).?;
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| margin +| held_pts +| warm_512 +| conc *| full_req,
        desired,
    );
    var cfg_4 = ev_512.config;
    cfg_4.max_concurrent = 4;
    const held_pts_4 = bills_policy.heldPointsBill(&cfg_4);
    try testing.expect(held_pts_4 > held_pts);
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| margin +| held_pts_4 +| warm_512 +| 4 *| full_req,
        bills_mlx.ledgerDesiredBudget(&cfg_4, ev_512.breakdown.weights_budget_bytes),
    );

    // `residentContextTradeDownLine` subtracts `cooler_bytes` (including `heldPointsBill`): at `B = total_need_bytes`
    // it reports a reduced context below default rather than overestimating room by `heldPointsBill`.
    var td_buf: [256]u8 = undefined;
    const tight_tenths = bytesToMemoryBudgetTenthsCeil(ev_512.breakdown.total_need_bytes);
    const td = residentContextTradeDownLine(&td_buf, tight_tenths, ev_512.breakdown.total_need_bytes, ev_512);
    try testing.expect(td != null);

    // 2. Pin `--prefill-chunk-min 2048`: `warmFloorChunkBytes` and `cooler_bytes` must price at 2048 (not 512)
    //    so `static_bill.open` + `seal` still hold the 2048-row arena floor + one 2048-tok request with zero gap!
    settings_resolve.launch.prefill_chunk_min = 2048;
    const ev_2048 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_2048.breakdown.resident);
    const warm_2048 = bills_mlx.warmFloorChunkBytes(&ev_2048.config);
    try testing.expect(warm_2048 > warm_512);
    try testing.expectEqual(margin +| held_pts +| warm_2048, ev_2048.breakdown.cooler_bytes);
    const terms_2048 = bills_ledger.ledgerTermsAt(&ev_2048.config, bills_policy.defaultKvBits(&ev_2048.config), 2048).?;
    const open_room_2048 = ev_2048.breakdown.total_need_bytes -| ev_2048.breakdown.weights_budget_bytes -| margin -| held_pts;
    try testing.expect(open_room_2048 >= warm_2048 +| terms_2048.at(2048));
    try testing.expect(ev_2048.breakdown.total_need_bytes > ev_512.breakdown.total_need_bytes);
}

test "solveMemoryBudgetForPack: streamed Hy4 fills slabs in place with zero fill peak, matching resident warm floor, and billing capture workspace" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{"hy4flash"});
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;

    var cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = true,
        .has_vision = true,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("cooler_side.zig").forTest(&cfg, true);

    // 2.25bpw release pack geometry: ~2.009 MB/expert, 41 MoE layers x 512 experts, 671 KiB union_meta_bytes.
    const per_expert: u64 = 2_009_000;
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const union_meta: u64 = layers * experts * 32;
    cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = union_meta,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pack: StreamingPack = .{
        .streamed = cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 492_000_000, .vision = 933_000_000 },
        .per_expert = per_expert,
    };

    const saved_kv = bills_server_state.configured_kv_quant;
    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.configured_kv_quant = saved_kv;
        bills_server_state.server_config.max_context_size = saved_ctx;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }
    bills_server_state.configured_kv_quant = @import("trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.server_config.max_context_size = 500_000;
    settings_resolve.launch.prefill_chunk_min = null;

    // 1. Legacy --ssd-budget-gb 41 plan: raw prefill_peak_bytes is > 3 GB, yet billed expert_fill_peak_bytes is 0,
    //    loadStagingBytes equals workspace_bytes (union_meta_bytes only), and warmFloorChunkBytes matches resident.
    const plan_41 = try planFromPack(&pack, 41 * GiB, true);
    try testing.expect(!plan_41.cache.resident);
    try testing.expect(plan_41.cache.prefill_peak_bytes > 3_000_000_000);
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan_41, 41 * GiB);
    try testing.expectEqual(@as(u64, 0), planned.expert_fill_peak_bytes);
    try testing.expectEqual(union_meta, planned.expert_workspace_bytes);
    const staging = bills_policy.loadStagingBytes(&planned, planned.expert_fill_peak_bytes, planned.expert_workspace_bytes);
    try testing.expectEqual(union_meta, staging);

    const resident_weights = plan_41.split.trunk + plan_41.split.mtp + plan_41.split.vision;
    const req_bytes = bills_mlx.loadRequirementBytes(&planned, resident_weights, true, 0);
    const warmup_and_ctx = req_bytes -| resident_weights -| planned.expert_cache_bytes;
    try testing.expectEqual(staging +| planned.expert_bounce_bytes +| bills_mlx.warmNeedBytes(&planned), warmup_and_ctx);
    // Warmup + bounce + union_meta stays well under 1.5 GiB (was ~4+ GiB with phantom fill_peak).
    try testing.expect(warmup_and_ctx < GiB + GiB / 2);

    var res_cfg = planned;
    res_cfg.expert_streaming = false;
    res_cfg.expert_resident = true;
    try testing.expectEqual(bills_mlx.warmFloorChunkBytes(&res_cfg), bills_mlx.warmFloorChunkBytes(&planned));

    // 2. Canonical --memory-budget-gb 48 solver:
    //    - vision=on: keeps_tower is propagated, warmFloorChunkBytes honestly covers the D97 vision encode
    //      wide+narrow arena (~2.74 GiB measured on release at 9,216 patches, bounded tightly < 3.1 GiB),
    //      preventing PrefillChunkDoesNotFit at openLedger while still saving the ~3.4 GiB phantom fill_peak.
    //    - vision=off: keeps_tower is false and warmFloorChunkBytes drops to the text-only chunk-512 floor
    //      (~1.57 GiB), matching resident text-only and freeing > 1 GiB for additional cached expert slots.
    const solved_48 = try solveMemoryBudgetForPack(&pack, 48 * GiB, true, 0, true);
    const ev = switch (solved_48) {
        .fits => |e| e,
        .too_small => return error.TestUnexpectedResult,
    };
    try testing.expect(!ev.breakdown.resident);
    try testing.expect(ev.config.keeps_tower);
    try testing.expectEqual(@as(u64, 0), ev.config.expert_fill_peak_bytes);
    const warm_vis = bills_mlx.warmFloorChunkBytes(&ev.config);
    try testing.expect(warm_vis >= 2_792 * (1 << 20));
    try testing.expect(warm_vis < 3_100 * (1 << 20));
    try testing.expectEqual(
        bills_machine.billMarginBytes() +| bills_policy.heldPointsBill(&ev.config) +| warm_vis,
        ev.breakdown.cooler_bytes,
    );
    try testing.expect(ev.breakdown.slots_per_layer >= 380);

    const solved_48_novis = try solveMemoryBudgetForPack(&pack, 48 * GiB, false, 0, true);
    const ev_novis = switch (solved_48_novis) {
        .fits => |e| e,
        .too_small => return error.TestUnexpectedResult,
    };
    try testing.expect(!ev_novis.config.keeps_tower);
    var res_novis = ev_novis.config;
    res_novis.expert_streaming = false;
    res_novis.expert_resident = true;
    const warm_novis = bills_mlx.warmFloorChunkBytes(&ev_novis.config);
    try testing.expectEqual(bills_mlx.warmFloorChunkBytes(&res_novis), warm_novis);
    try testing.expect(warm_novis < 1_700 * (1 << 20));
    try testing.expect(ev.breakdown.cooler_bytes >= ev_novis.breakdown.cooler_bytes + GiB);
    try testing.expect(ev_novis.breakdown.slots_per_layer > ev.breakdown.slots_per_layer);

    // 3. Offline layer-major capture disables union_within_cache: loadStagingBytes honestly bills the full union workspace.
    var cap_pack = pack;
    cap_pack.streamed.expert_union_within_cache = false;
    const cap_plan = try planFromPack(&cap_pack, 20 * GiB, false);
    var cap_cfg = cap_pack.streamed;
    applyStreamingPlan(&cap_cfg, cap_plan, 20 * GiB);
    try testing.expectEqual(@as(u64, 0), cap_cfg.expert_fill_peak_bytes);
    const expected_union: u64 = experts * per_expert + union_meta;
    try testing.expectEqual(expected_union, cap_cfg.expert_workspace_bytes);
    try testing.expectEqual(
        expected_union,
        bills_policy.loadStagingBytes(&cap_cfg, cap_cfg.expert_fill_peak_bytes, cap_cfg.expert_workspace_bytes),
    );
}

test "bill pin: the machine-limit arithmetic" {
    var got = fixtures.PinGot{};
    const mb: u64 = 1 << 20;
    got.add(bills_machine.physicalMemoryCeiling(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(bills_machine.physicalMemoryCeiling(100 * fixtures.pin_gib, 90 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(120_000 * mb, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(90 * fixtures.pin_gib, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(null, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add((bills_machine.Ceiling{ .working_set = 100 * fixtures.pin_gib }).planning());
    got.add((bills_machine.Ceiling{ .declared = 110 * fixtures.pin_gib, .working_set = 100 * fixtures.pin_gib }).planning());
    got.add(ssdBudgetAdmits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(ssdBudgetAdmits(95 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(wiredLimitMbForBudget(80 * fixtures.pin_gib, 10 * fixtures.pin_gib));
    got.add(bills_machine.wiredUnplannedBytes(fixtures.pin_gib, 0));
    got.add(bills_machine.wiredUnplannedBytes(fixtures.pin_gib, 900 * mb));
    got.add(bills_machine.gpuFloorFrom(28_960 * mb, 28_280 * mb, 60 * mb));
    got.add(bills_machine.gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, null));
    got.add(bills_machine.gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, 90 * fixtures.pin_gib));
    got.add(bills_machine.cadenceInflightBytes(50));
    got.add(bills_machine.cadenceInflightBytes(1000));
    got.add(bills_machine.mlxDefaultMbPerBuffer(.s));
    got.add(bills_machine.mlxDefaultOpsPerBuffer(.p));
    got.add(bills_machine.mlxPerBufferFromEnv("1000", 50));
    got.add(bills_machine.mlxCacheLimitBytes(128 * fixtures.pin_gib));
    got.add(bills_machine.mlxCacheLimitBytes(16 * fixtures.pin_gib));
    got.add(bills_machine.wireLimitMbFor(100 * fixtures.pin_gib));
    got.add(rowSsdBudgetGb(96 * fixtures.pin_gib, 80));
    got.add(rowSsdBudgetGb(0, 80));
    got.add(bills_policy.effectiveSsmCheckpointStride(256, false, 4 * fixtures.pin_gib));
    got.add(bills_policy.effectiveSsmCheckpointStride(256, false, 0));
    try fixtures.pinEq("machineLimits", &.{
        32212254720, 107374182400, 124755378176, 95563022336, 0,          107374182400, 118111600640, 1,
        0,           92160,        1073741824,   1480589312,  650117120,  32212254720,  96636764160,  0,
        1120665600,  50,           20,           1000,        8589934592, 2147483648,   102400,       96,
        80,          256,          0,
    }, got.slice());
}

test "bill pin: the streamed-load fit" {
    try fixtures.pinConfigs("expertStreaming", &.{
        262144,     4026630144, 9885911552, 6174113792, 1,          0,          262144,     3384765312,
        8682114400, 5532248960, 1,          0,          262144,     1900855808, 6803941080, 4048339456,
        1,          0,          262144,     239611904,  6731210565, 2387095552, 1,          0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var s = c.*;
            s.expert_streaming = true;
            s.expert_cache_bytes = 10 * fixtures.pin_gib;
            s.expert_bounce_bytes = fixtures.pin_gib;
            s.expert_workspace_bytes = fixtures.pin_gib;
            s.expert_vision_encode_bytes = 2 * fixtures.pin_gib;
            g.add(bills_ledger.expertStreamingPlannedSeq(&s));
            g.add(bills_mlx.expertStreamingPlannedKvBytes(&s));
            g.add(bills_mlx.expertStreamingServingBytes(&s));
            g.add(expertStreamingBesideBudgetBytes(&s));
            g.add(expertStreamingConfigFits(&s, 100 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
            g.add(expertStreamingConfigFits(&s, 20 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
        }
    }.run);
}

test "R4M-08: resolveExpertCache, solveMemoryBudgetForPack, and checkedExpertGeometry reject counts exceeding u16 max" {
    const t = std.testing;
    const raw =
        \\{"model_type":"qwen3_5_moe","num_hidden_layers":4,"num_experts":70000,"num_experts_per_tok":2,"hidden_size":128,"moe_intermediate_size":128}
    ;
    var cfg = try @import("model_parse.zig").parseConfigFromJson(t.allocator, raw);
    defer cfg.deinit(t.allocator);

    try t.expectError(error.InvalidExpertGeometry, cfg.checkedExpertGeometry());
    try t.expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &cfg, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    const pack = StreamingPack{ .streamed = cfg, .split = .{ .trunk = 0, .mtp = 0 }, .per_expert = 1024 };
    try t.expectError(error.InvalidExpertGeometry, solveMemoryBudgetForPack(&pack, 1 << 30, false, 0, false));

    // Also verify layers and top_k exceeding maxInt(u16) return InvalidExpertGeometry cleanly, and expertGeometry clamps without panic.
    var hi_layers = model_mod.ModelConfig{ .num_hidden_layers = 70_000, .num_experts = 8, .num_experts_per_tok = 2 };
    try t.expectError(error.InvalidExpertGeometry, hi_layers.checkedExpertGeometry());
    try t.expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &hi_layers, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    try t.expectEqual(std.math.maxInt(u16), hi_layers.expertGeometry().layers);

    var hi_topk = model_mod.ModelConfig{ .num_hidden_layers = 4, .num_experts = 8, .num_experts_per_tok = 70_000 };
    try t.expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &hi_topk, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    const pack_topk = StreamingPack{ .streamed = hi_topk, .split = .{ .trunk = 0, .mtp = 0 }, .per_expert = 1024 };
    try t.expectError(error.InvalidExpertGeometry, solveMemoryBudgetForPack(&pack_topk, 1 << 30, false, 0, false));
}

test "solveMemoryBudgetForPack: --max-concurrent scales planned KV and serving across Cooler and off-ledger MLX with zero gap at min_tenths" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{ "hy4flash", "qwen4" });
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_kv = bills_server_state.configured_kv_quant;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.max_concurrent_flag = saved_conc;
        bills_server_state.configured_kv_quant = saved_kv;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }
    bills_server_state.configured_kv_quant = @import("trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.server_config.max_context_size = 262_144;
    settings_resolve.launch.prefill_chunk_min = null;

    // 1. Cooler static-bill pack (joined rows supported resident & streamed):
    //    resident cap respects max_concurrent, demoting to streamed when resident + 4 slots exceeds B
    //    and staying resident when resident + 4 slots fits.
    var hy_cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = false,
        .has_vision = false,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("cooler_side.zig").forTest(&hy_cfg, true);
    const hy_per_expert: u64 = 2_009_000;
    const hy_layers: u64 = hy_cfg.expertLayerCount();
    const hy_experts: u64 = hy_cfg.keptExperts();
    hy_cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = hy_layers * hy_experts * 32,
        .all_bytes = hy_layers * hy_experts * hy_per_expert,
        .pool_bytes = hy_cfg.expertPoolBytes(),
    };
    const cooler_pack: StreamingPack = .{
        .streamed = hy_cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 0, .vision = 0 },
        .per_expert = hy_per_expert,
    };

    bills_server_state.max_concurrent_flag = 1;
    const res1 = (try solveMemoryBudgetForPack(&cooler_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(res1.breakdown.resident);
    try testing.expectEqual(@as(u32, 1), res1.config.max_concurrent);
    const kv1 = bills_mlx.expertStreamingPlannedKvBytes(&res1.config);

    bills_server_state.max_concurrent_flag = 4;
    const res4 = (try solveMemoryBudgetForPack(&cooler_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(res4.breakdown.resident);
    try testing.expectEqual(@as(u32, 4), res4.config.max_concurrent);
    try testing.expectEqual(4 *| kv1, bills_mlx.expertStreamingPlannedKvBytes(&res4.config));
    try testing.expect(res4.breakdown.total_need_bytes > res1.breakdown.total_need_bytes);

    // Budget right at res1.breakdown.total_need_bytes: fits resident for conc=1, demotes to streamed for conc=4.
    const tight_res_b = res1.breakdown.total_need_bytes;
    const tight4 = (try solveMemoryBudgetForPack(&cooler_pack, tight_res_b, false, 0, false)).fits;
    try testing.expect(!tight4.breakdown.resident);
    try testing.expectEqual(@as(u32, 4), tight4.config.max_concurrent);
    try testing.expect(tight4.breakdown.total_need_bytes <= tight_res_b);

    // 2. Single-row-capped streamed Cooler pack: --max-concurrent 4 clamps to 1 via rowCap, never over-billing 4 slots.
    var qwen_pack = try syntheticQwenPack(io, a, true, true, 0);
    defer qwen_pack.streamed.deinit(a);
    bills_server_state.max_concurrent_flag = 1;
    const cap1 = (try solveMemoryBudgetForPack(&qwen_pack, 120 * GiB, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 4;
    const cap4 = (try solveMemoryBudgetForPack(&qwen_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expectEqual(@as(u32, 1), cap4.config.max_concurrent);
    try testing.expectEqual(cap1.breakdown.total_need_bytes, cap4.breakdown.total_need_bytes);

    // 3. Off-ledger MLX streamed pack (reuses parsed config above with Cooler turned off): planned KV and serving
    //    scale with max_concurrent, shrinking expert slots and keeping zero gap at min_tenths.
    bills_server_state.server_config.max_context_size = 131_072;
    var mlx_pack = qwen_pack;
    @import("cooler_side.zig").forTest(&mlx_pack.streamed, false);
    const layers: u64 = mlx_pack.streamed.expertLayerCount();
    const experts: u64 = mlx_pack.streamed.keptExperts();
    mlx_pack.per_expert = 1_450_000;
    mlx_pack.streamed.expert_shape.all_bytes = layers * experts * mlx_pack.per_expert;
    mlx_pack.streamed.expert_shape.pool_bytes = mlx_pack.streamed.expertPoolBytes();

    bills_server_state.max_concurrent_flag = 1;
    const mlx1 = (try solveMemoryBudgetForPack(&mlx_pack, 40 * GiB, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 3;
    const mlx3 = (try solveMemoryBudgetForPack(&mlx_pack, 40 * GiB, false, 0, false)).fits;
    try testing.expectEqual(@as(u32, 3), mlx3.config.max_concurrent);
    try testing.expect(mlx3.breakdown.slots_per_layer < mlx1.breakdown.slots_per_layer);
    try testing.expect(mlx3.breakdown.total_need_bytes <= 40 * GiB);
    try testing.expectEqual(
        3 *| bills_mlx.expertStreamingPlannedKvBytes(&mlx1.config),
        bills_mlx.expertStreamingPlannedKvBytes(&mlx3.config),
    );
    try testing.expect(bills_mlx.expertStreamingServingBytes(&mlx3.config) > bills_mlx.expertStreamingServingBytes(&mlx1.config));

    // Zero gap at min_tenths for max_concurrent = 3.
    const tiny = try solveMemoryBudgetForPack(&mlx_pack, 1 * GiB, false, 0, false);
    const min_t = tiny.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&mlx_pack, memoryBudgetTenthsToBytes(min_t - 1), false, 0, false)) == .too_small);
    try testing.expect((try solveMemoryBudgetForPack(&mlx_pack, memoryBudgetTenthsToBytes(min_t), false, 0, false)) == .fits);
}

test "issue #469: packFromGeometry bills streamedRerankCoarseBill for Qwen4 MTP and reserves Cooler ledger floor across 12-25 GiB" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_kvq = bills_server_state.configured_kv_quant;
    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_conc = bills_server_state.max_concurrent_flag;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.configured_kv_quant = saved_kvq;
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.max_concurrent_flag = saved_conc;
    }

    // Reproduce issue #469 settings: Qwen4 Cooler STQ pack, ctx_size=200000, kv_quant=6, mtp=true, vision=off.
    bills_server_state.server_config.max_context_size = 200_000;
    bills_server_state.configured_kv_quant = .{ .scheme = .affine, .bits = 6, .group_size = 64 };
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.max_concurrent_flag = 1;

    var base = try syntheticQwenPack(io, a, true, true, 0);
    defer base.streamed.deinit(a);
    base.streamed.stream_mtp_head = true;
    const layers: u64 = base.streamed.expertLayerCount();
    const experts: u64 = base.streamed.keptExperts();
    const per_expert: u64 = 1_240_000;
    const geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 3_790 * MiB, .mtp = 1_300 * MiB, .vision = 0 },
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{
                .union_sets = 1,
                .union_meta_bytes = layers * experts * 32,
                .all_bytes = layers * experts * per_expert,
                .pool_bytes = base.streamed.expertPoolBytes(),
            },
        },
    };

    // 1. packFromGeometry must bill streamedRerankCoarseBill on Qwen4 when stream_mtp_head=true and split.mtp>0.
    const pack_mtp = packFromGeometry(&geom, &base.streamed, 0);
    const rerank_bill = bills_policy.streamedRerankCoarseBill(geom.raw_split, &base.streamed);
    try testing.expect(rerank_bill > 200 * MiB);
    try testing.expect(pack_mtp.split.trunk >= geom.raw_split.trunk + rerank_bill);
    try testing.expectEqual(geom.raw_split.mtp, pack_mtp.split.mtp);

    // When MTP is off (stream_mtp_head=false), streamedRerankCoarseBill must be 0 and split.mtp zeroed.
    var cfg_no_mtp = base.streamed;
    cfg_no_mtp.stream_mtp_head = false;
    const pack_no_mtp = packFromGeometry(&geom, &cfg_no_mtp, 0);
    try testing.expectEqual(@as(u64, 0), bills_policy.streamedRerankCoarseBill(geom.raw_split, &cfg_no_mtp));
    try testing.expectEqual(@as(u64, 0), pack_no_mtp.split.mtp);
    try testing.expectEqual(pack_mtp.split.trunk - rerank_bill, pack_no_mtp.split.trunk);

    // Other streamed archs without buildDraftRerank must bill 0 for streamedRerankCoarseBill.
    for ([_][]const u8{ "deepseek_v41", "hy_v4_flash", "step5_vl", "mimo_v2" }) |mt| {
        var other = ModelConfig{ .model_type = mt, .vocab_size = 248_320, .hidden_size = 2560, .stream_mtp_head = true };
        try testing.expectEqual(@as(u64, 0), bills_policy.streamedRerankCoarseBill(geom.raw_split, &other));
    }

    // 2. Too-small budget must be rejected BEFORE load with an exact min_tenths that fits with zero gap.
    const too_small = try solveMemoryBudgetForPack(&pack_mtp, 8 * GiB, false, 0, true);
    try testing.expect(too_small == .too_small);
    const min_t = too_small.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&pack_mtp, memoryBudgetTenthsToBytes(min_t - 1), false, 0, true)) == .too_small);

    // 3. Every fitting budget (exact min_tenths, 15 GiB, 20 GiB, 25 GiB) must reserve the exact Cooler floor
    //    so expert-cache slots never steal room needed by static_bill.open + chooseLedgerPrefillChunk.
    const budgets = [_]u64{ memoryBudgetTenthsToBytes(min_t), 15 * GiB, 20 * GiB, 25 * GiB };
    var prev_slots: u16 = 0;
    for (budgets) |budget| {
        const res = try solveMemoryBudgetForPack(&pack_mtp, budget, false, 0, true);
        try testing.expect(res == .fits);
        const ev = res.fits;
        try testing.expect(!ev.breakdown.resident);
        try testing.expect(ev.breakdown.total_need_bytes <= budget);
        try testing.expect(ev.breakdown.slots_per_layer >= prev_slots);
        prev_slots = ev.breakdown.slots_per_layer;

        const margin = bills_machine.billMarginBytes();
        const held_pts = bills_policy.heldPointsBill(&ev.config);
        const warm_floor = bills_mlx.warmFloorChunkBytes(&ev.config);
        const bounds = bills_ledger.chunkBoundsOf(&ev.config);
        const terms_min = bills_ledger.ledgerTermsAt(&ev.config, 6, bounds.min).?;
        const open_room = budget -| ev.breakdown.weights_budget_bytes -| margin -| held_pts;
        try testing.expect(open_room >= warm_floor +| terms_min.at(200_000));

        const ArenaStub = struct {
            cfg: *const ModelConfig,
            pub fn of(self: @This(), rows: u32) anyerror!u64 {
                return bills_mlx.warmChunkPeakBytes(self.cfg, 6, rows);
            }
        };
        const choice = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
            .room = open_room,
            .arena = ArenaStub{ .cfg = &ev.config },
        });
        try testing.expect(choice == .chunk);
        try testing.expect(choice.chunk >= bounds.min);
    }
}

test "issue #469: multi-slot Cooler (--max-concurrent > 1, pinned_context, --prefill-chunk-max) and Qwen4 MLX+MTP reserve slots before expert cache" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{ "hy4flash", "qwen4" });
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_kvq = bills_server_state.configured_kv_quant;
    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_max_chunk = settings_resolve.launch.prefill_chunk_max;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.configured_kv_quant = saved_kvq;
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.max_concurrent_flag = saved_conc;
        settings_resolve.launch.prefill_chunk_max = saved_max_chunk;
    }

    bills_server_state.server_config.max_context_size = 0;
    bills_server_state.configured_kv_quant = @import("trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    settings_resolve.launch.prefill_chunk_max = 1024;

    // 1. Multi-row Cooler arch (hy_v4_flash): session-pinned reload up to max_position_embeddings (#420),
    //    explicit --prefill-chunk-max=1024, and --max-concurrent > 1 (#418/#450) under tight --memory-budget-gb.
    var hy_cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = false,
        .has_vision = false,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("cooler_side.zig").forTest(&hy_cfg, true);
    // Pin context to full model window (max_position_embeddings) without --ctx-size (D89 reload + #420).
    hy_cfg.pinned_context = hy_cfg.contextCap();
    const hy_per_expert: u64 = 2_009_000;
    const hy_layers: u64 = hy_cfg.expertLayerCount();
    const hy_experts: u64 = hy_cfg.keptExperts();
    hy_cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = hy_layers * hy_experts * 32,
        .all_bytes = hy_layers * hy_experts * hy_per_expert,
        .pool_bytes = hy_cfg.expertPoolBytes(),
    };
    const hy_pack: StreamingPack = .{
        .streamed = hy_cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 0, .vision = 0 },
        .per_expert = hy_per_expert,
    };

    const kv_bits = bills_policy.defaultKvBits(&hy_cfg);
    for ([_]u32{ 2, 4 }) |conc_flag| {
        bills_server_state.max_concurrent_flag = conc_flag;
        const too_small = try solveMemoryBudgetForPack(&hy_pack, 1 * GiB, false, 0, false);
        try testing.expect(too_small == .too_small);
        const min_t = too_small.too_small.min_tenths;
        try testing.expect((try solveMemoryBudgetForPack(&hy_pack, memoryBudgetTenthsToBytes(min_t - 1), false, 0, false)) == .too_small);

        const min_b = memoryBudgetTenthsToBytes(min_t);
        for ([_]u64{ min_b, min_b + 8 * GiB, min_b + 24 * GiB }) |budget| {
            const res = try solveMemoryBudgetForPack(&hy_pack, budget, false, 0, false);
            try testing.expect(res == .fits);
            const ev = res.fits;
            try testing.expect(ev.breakdown.total_need_bytes <= budget);
            try testing.expect(ev.config.max_concurrent >= 1 and ev.config.max_concurrent <= conc_flag);

            const conc: u64 = @max(1, ev.config.max_concurrent);
            const margin = bills_machine.billMarginBytes();
            const held_pts = bills_policy.heldPointsBill(&ev.config);
            const warm_floor = bills_mlx.warmFloorChunkBytes(&ev.config);
            const bounds = bills_ledger.chunkBoundsOf(&ev.config);
            try testing.expectEqual(@as(u32, 1024), bounds.max);
            const terms_min = bills_ledger.ledgerTermsAt(&ev.config, kv_bits, bounds.min).?;
            const open_room = budget -| ev.breakdown.weights_budget_bytes -| margin -| held_pts;
            try testing.expect(open_room >= warm_floor +| conc *| terms_min.at(hy_cfg.pinned_context));

            const ArenaStub = struct {
                cfg: *const ModelConfig,
                bits: u64,
                pub fn of(self: @This(), rows: u32) anyerror!u64 {
                    return bills_mlx.warmChunkPeakBytes(self.cfg, self.bits, rows);
                }
            };
            const choice = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
                .room = open_room,
                .arena = ArenaStub{ .cfg = &ev.config, .bits = kv_bits },
            });
            try testing.expect(choice == .chunk);
            try testing.expect(choice.chunk >= bounds.min and choice.chunk <= 1024);
        }
    }

    // At a mid-range streamed budget where slots allow streamedRowsCap >= 4, conc=4 must trade down expert cache slots
    // relative to conc=1 so all 4 concurrent slots are reserved before filling expert cache (#418).
    const streamed_mid: u64 = 48 * GiB;
    bills_server_state.max_concurrent_flag = 1;
    const hy_c1 = (try solveMemoryBudgetForPack(&hy_pack, streamed_mid, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 4;
    const hy_c4 = (try solveMemoryBudgetForPack(&hy_pack, streamed_mid, false, 0, false)).fits;
    try testing.expect(!hy_c1.breakdown.resident and !hy_c4.breakdown.resident);
    try testing.expect(hy_c4.config.max_concurrent > 1);
    try testing.expect(hy_c4.breakdown.slots_per_layer < hy_c1.breakdown.slots_per_layer);
    try testing.expect(hy_c4.breakdown.total_need_bytes <= streamed_mid);

    // 2. Qwen4 MLX + MTP (cooler_side=false, stream_mtp_head=true) with --max-concurrent=3:
    //    must reserve streamedRerankCoarseBill AND all 3 concurrent slots before expert cache with zero gap at min_tenths.
    settings_resolve.launch.prefill_chunk_max = null;
    bills_server_state.server_config.max_context_size = 131_072;
    var qwen_base = try syntheticQwenPack(io, a, false, true, 0);
    defer qwen_base.streamed.deinit(a);
    @import("cooler_side.zig").forTest(&qwen_base.streamed, false);
    qwen_base.streamed.stream_mtp_head = true;
    const q_layers: u64 = qwen_base.streamed.expertLayerCount();
    const q_experts: u64 = qwen_base.streamed.keptExperts();
    const q_per_expert: u64 = 1_450_000;
    const q_geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 3_790 * MiB, .mtp = 1_300 * MiB, .vision = 0 },
        .bill = .{
            .expert_bytes = q_per_expert,
            .shape = .{
                .union_sets = 1,
                .union_meta_bytes = q_layers * q_experts * 32,
                .all_bytes = q_layers * q_experts * q_per_expert,
                .pool_bytes = qwen_base.streamed.expertPoolBytes(),
            },
        },
    };
    const q_mlx_mtp = packFromGeometry(&q_geom, &qwen_base.streamed, 0);
    const mlx_rerank = bills_policy.streamedRerankCoarseBill(q_geom.raw_split, &qwen_base.streamed);
    try testing.expect(mlx_rerank > 200 * MiB);
    try testing.expect(q_mlx_mtp.split.trunk >= q_geom.raw_split.trunk + mlx_rerank);

    bills_server_state.max_concurrent_flag = 1;
    const mlx_c1 = (try solveMemoryBudgetForPack(&q_mlx_mtp, 40 * GiB, false, 0, true)).fits;
    bills_server_state.max_concurrent_flag = 3;
    const mlx_c3 = (try solveMemoryBudgetForPack(&q_mlx_mtp, 40 * GiB, false, 0, true)).fits;
    try testing.expectEqual(@as(u32, 3), mlx_c3.config.max_concurrent);
    try testing.expect(mlx_c3.breakdown.slots_per_layer < mlx_c1.breakdown.slots_per_layer);
    try testing.expect(mlx_c3.breakdown.resident_bytes >= q_geom.raw_split.trunk + q_geom.raw_split.mtp + mlx_rerank);
    try testing.expect(mlx_c3.breakdown.total_need_bytes <= 40 * GiB);
    try testing.expectEqual(
        3 *| bills_mlx.expertStreamingPlannedKvBytes(&mlx_c1.config),
        bills_mlx.expertStreamingPlannedKvBytes(&mlx_c3.config),
    );

    const mlx_tiny = try solveMemoryBudgetForPack(&q_mlx_mtp, 1 * GiB, false, 0, true);
    try testing.expect(mlx_tiny == .too_small);
    const mlx_min_t = mlx_tiny.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&q_mlx_mtp, memoryBudgetTenthsToBytes(mlx_min_t - 1), false, 0, true)) == .too_small);
    try testing.expect((try solveMemoryBudgetForPack(&q_mlx_mtp, memoryBudgetTenthsToBytes(mlx_min_t), false, 0, true)) == .fits);
}

test "issue #483: streamed --loop memory-budget-gb bills loop weights and extra looped layers before loadTrunk" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_chunk_max = settings_resolve.launch.prefill_chunk_max;
    const saved_chunk_min = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.max_concurrent_flag = saved_conc;
        settings_resolve.launch.prefill_chunk_max = saved_chunk_max;
        settings_resolve.launch.prefill_chunk_min = saved_chunk_min;
    }
    bills_server_state.server_config.max_context_size = 131_072;
    bills_server_state.max_concurrent_flag = 1;
    settings_resolve.launch.prefill_chunk_max = null;
    settings_resolve.launch.prefill_chunk_min = null;

    var pack_off = try syntheticQwenPack(io, a, true, true, 0);
    defer pack_off.streamed.deinit(a);
    pack_off.streamed.pinned_context = 131_072;

    // Pre-load state after `stampLoopAvailability` probes a depth-3 adapter (core [16, 32), 400 MiB weights),
    // while `loop.active` is still false before `loadTrunk`.
    var pack_loop_preload = try syntheticQwenPack(io, a, true, true, 0);
    defer pack_loop_preload.streamed.deinit(a);
    pack_loop_preload.streamed.pinned_context = 131_072;
    const loop_adapter_weights: u64 = 400 * MiB;
    pack_loop_preload.streamed.loop = .{
        .spec = .{ .enabled = true, .depth = 3 },
        .baked_available = true,
        .active = false,
        .planned_active = true,
        .depth = 3,
        .trained_passes = 3,
        .core_start = 16,
        .core_end = 32,
        .resident_bytes = loop_adapter_weights,
        .source = .model,
    };
    const ple_cache_bytes = admission.residentExtra(&pack_off.streamed);
    pack_off.split.trunk +|= ple_cache_bytes;
    pack_loop_preload.split.trunk +|= admission.residentExtra(&pack_loop_preload.streamed);
    try testing.expect(!pack_loop_preload.streamed.loop.active);
    try testing.expectEqual(ple_cache_bytes + loop_adapter_weights, admission.residentExtra(&pack_loop_preload.streamed));

    // 1. At 24 GiB with 131k context, stock fits while depth-3 looped reasoning honestly returns `.too_small`
    //    (previously the solver ignored loop weights & extra layers, promised `.fits`, and crashed at `open`/`seal`).
    const tight_budget: u64 = 24 * GiB;
    const tight_off = try solveMemoryBudgetForPack(&pack_off, tight_budget, false, 0, false);
    const tight_loop = try solveMemoryBudgetForPack(&pack_loop_preload, tight_budget, false, 0, false);
    try testing.expect(tight_off == .fits);
    try testing.expect(tight_loop == .too_small);

    // 2. At a budget that fits looped reasoning (32 GiB), the pre-load solver reserves loop adapter weights
    //    and extra looped KV/GDN/QSA layers, shrinking expert slots so post-load `chooseLedgerPrefillChunk` fits.
    const budget: u64 = 32 * GiB;
    const res_off = (try solveMemoryBudgetForPack(&pack_off, budget, false, 0, false)).fits;
    const res_preload = (try solveMemoryBudgetForPack(&pack_loop_preload, budget, false, 0, false)).fits;

    try testing.expect(res_preload.breakdown.resident_bytes >= res_off.breakdown.resident_bytes + loop_adapter_weights);
    try testing.expect(res_preload.breakdown.slots_per_layer < res_off.breakdown.slots_per_layer);
    try testing.expect(res_preload.breakdown.weights_budget_bytes < res_off.breakdown.weights_budget_bytes);

    // After `loadTrunk` activates the exact same depth-3 loop adapter, pre-load and post-load ledger terms match
    // and `chooseLedgerPrefillChunk` succeeds inside the solved `budget`.
    var post_load_cfg = res_preload.config;
    post_load_cfg.loop.active = true;

    const kv_bits = bills_policy.defaultKvBits(&post_load_cfg);
    const bounds = bills_ledger.chunkBoundsOf(&post_load_cfg);
    const terms_preload = bills_ledger.ledgerTermsAt(&res_preload.config, kv_bits, bounds.min).?;
    const terms_post = bills_ledger.ledgerTermsAt(&post_load_cfg, kv_bits, bounds.min).?;
    try testing.expectEqual(terms_preload.at(131_072), terms_post.at(131_072));

    const margin = bills_machine.billMarginBytes();
    const held_pts = bills_policy.heldPointsBill(&post_load_cfg);
    const open_room = budget -| res_preload.breakdown.weights_budget_bytes -| margin -| held_pts;

    const ArenaStub = struct {
        cfg: *const ModelConfig,
        bits: u64,
        pub fn of(self: @This(), rows: u32) anyerror!u64 {
            return bills_mlx.warmChunkPeakBytes(self.cfg, self.bits, rows);
        }
    };
    const choice_post = try bills_ledger.chooseLedgerPrefillChunk(&post_load_cfg, bounds, .{
        .room = open_room,
        .arena = ArenaStub{ .cfg = &post_load_cfg, .bits = kv_bits },
    });
    try testing.expect(choice_post == .chunk);
}

test "plannedRamDefaultBeside: min-only prefill_chunk_min = 16384 matches explicit prefill_chunk_max = 16384" {
    const server_state = @import("server_state.zig");
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    const saved_min = settings_resolve.launch.prefill_chunk_min;
    const saved_ctx = server_state.server_config.max_context_size;
    defer {
        settings_resolve.launch.prefill_chunk_max = saved_max;
        settings_resolve.launch.prefill_chunk_min = saved_min;
        server_state.server_config.max_context_size = saved_ctx;
    }
    server_state.server_config.max_context_size = 0;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .serve_defaults = .{ .context = 262_144 },
        .expert_streaming = true,
        .cooler = .{ .for_test = true },
    };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .ram = .{ .enabled = true, .bytes = 1 << 30, .source = .flag },
    };

    settings_resolve.launch.prefill_chunk_max = 16384;
    settings_resolve.launch.prefill_chunk_min = null;
    const explicit_16k = plannedRamDefaultBeside(&cfg);

    settings_resolve.launch.prefill_chunk_max = null;
    settings_resolve.launch.prefill_chunk_min = 16384;
    const min_only_16k = plannedRamDefaultBeside(&cfg);

    try testing.expectEqual(@as(u64, 16384), bills_ledger.chunkBeforeLoad(&cfg));
    try testing.expectEqual(explicit_16k, min_only_16k);
}
