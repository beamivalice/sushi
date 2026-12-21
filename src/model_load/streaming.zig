//! Streaming expert geometry inspection, RAM-default & total-memory budget solving, preflight
//! memory settling, and resident/assistant cold-load billing.
const std = @import("std");
const settings = @import("settings.zig");
const test_note = @import("../test_note.zig");
const server_state = @import("../server_state.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const model_settings = @import("../model_settings.zig");
const model_discovery = @import("../model_discovery.zig");
const dflash_mod = @import("../dflash.zig");
const mtp_mod = @import("../mtp.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_store_mod = @import("../expert_store.zig");
const expert_usage = @import("../expert_usage.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const cooler_side = @import("../cooler_side.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_mlx = @import("../billing/legacy_mlx.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_refusal = @import("../billing/refusal.zig");
const streaming_budget_mod = @import("../billing/budget.zig");
const services_mod = @import("../scheduler/services.zig");
const arch_config = @import("../arch/config.zig");
const arch_load = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");
const admission = @import("../arch/config.zig");
const load_clock = @import("../load_clock.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const expectError = @import("../test_expect.zig").expectError;

const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const testing = std.testing;

pub fn streamedHeadSupportedFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) bool {
    const scope = catalog.enter();
    defer scope.end();
    const geometry = config.expertGeometry();
    const layout = expert_store_mod.streamingLayoutOfCatalogRange(catalog, config.model_type, geometry.layers, geometry.first_moe_layer, geometry.last_moe_layer_excl) catch return false;
    if (!settings.headLayoutSupported(config, layout)) return false;
    return arch_load.shipsHead(io, allocator, config, catalog.dir_path) orelse true;
}

pub fn streamedHeadSupportedAt(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamedHeadSupportedFromCatalog(io, allocator, cat, config);
    }
    const span = load_clock.beginCatalog();
    defer span.end();
    const geometry = config.expertGeometry();
    const layout = expert_plan.quant.streamingLayoutOfDirRange(allocator, io, config.model_type, model_dir, geometry.layers, geometry.first_moe_layer, geometry.last_moe_layer_excl) catch return false;
    if (!settings.headLayoutSupported(config, layout)) return false;
    return arch_load.shipsHead(io, allocator, config, model_dir) orelse true;
}

/// The load preflight's readings, polled by `bills_machine.settleAvailableBytes` while memory still being released comes back:
/// each read takes `bills_machine.FitReadings.nowFor` (using the resolved wired margin, default 0 GiB auto) and the bound the
/// preflight compares its need with.
pub const PreflightReader = struct {
    io: std.Io,
    config: *const ModelConfig,
    /// Bytes ready ledger donors can cede above their seal floors (projected into readings before actual cede).
    cedable_bytes: u64 = 0,
    /// The readings last taken, which a refusal and the budgets it names are priced on, and their bounds.
    readings: bills_machine.FitReadings = .{},
    last: ?bills_machine.SushiAvailable = null,

    pub fn read(r: *PreflightReader) ?u64 {
        const readings = bills_machine.FitReadings.nowForWithCedable(bills_ledger.ledgerArch(r.config), r.cedable_bytes);
        const got = readings.preflightAvailable();
        // An unread figure keeps the last one read, which the wait returns and a refusal is priced on.
        if (got.bytes == null and r.last != null) return null;
        r.readings = readings;
        r.last = got;
        return got.bytes;
    }
    pub fn sleep(r: *PreflightReader, ms: u64) void {
        std.Io.sleep(r.io, .fromMilliseconds(@intCast(ms)), .real) catch {};
    }
    pub fn freeRamBinds(r: *PreflightReader) bool {
        return r.last.?.bound() == .free_ram;
    }
    pub fn shutdownAsked(_: *PreflightReader) bool {
        return server_state.shutdown_requested.load(.acquire);
    }
};

/// Zero-syscall RAM-default resolution operating purely on a precomputed `streaming_budget_mod.StreamingGeometry`.
pub fn ramDefaultFromGeometry(
    io: std.Io,
    config: *const ModelConfig,
    geom: ?*const streaming_budget_mod.StreamingGeometry,
    tier: streaming_budget_mod.RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    settle: ?*bills_machine.SettleBudget,
) streaming_budget_mod.RamDefault {
    return ramDefaultFromGeometryWithCedable(io, config, geom, tier, load_vision, assistant_bytes, settle, 0);
}

pub fn ramDefaultFromGeometryWithCedable(
    io: std.Io,
    config: *const ModelConfig,
    geom: ?*const streaming_budget_mod.StreamingGeometry,
    tier: streaming_budget_mod.RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    settle: ?*bills_machine.SettleBudget,
    cedable_bytes: u64,
) streaming_budget_mod.RamDefault {
    // A streamed plan's requirement does not read `mtp_on`.
    const limits = bills_machine.defaultBudgetLimitsFor(bills_ledger.ledgerArch(config));
    const unbound = blk: {
        if (geom) |g| {
            break :blk streaming_budget_mod.resolveRamDefaultWithKvOffload(config, g, tier, load_vision, assistant_bytes, limits, null);
        }
        const plan = streaming_budget_mod.PreparedBudgetPlanner{
            .config = config,
            .geom = null,
            .vision = load_vision,
            .assistant = assistant_bytes,
            .beside = 0,
            .mtp_on = false,
        };
        const resident_beside = streaming_budget_mod.plannedRamDefaultBeside(config);
        break :blk streaming_budget_mod.ramDefaultBudget(tier, 0, resident_beside, limits, streaming_budget_mod.NeedPlanner.from(streaming_budget_mod.PreparedBudgetPlanner, &plan));
    };
    const budget = settle orelse return unbound;
    var settle_cfg = config.*;
    if (unbound.kv_offload_slab_bytes) |shrunk| settle_cfg.kv_offload_slab_bytes = shrunk;
    const settle_plan = streaming_budget_mod.PreparedBudgetPlanner{
        .config = &settle_cfg,
        .geom = if (geom) |g| g.* else null,
        .vision = load_vision,
        .assistant = assistant_bytes,
        .beside = 0,
        .mtp_on = false,
    };
    var reader = PreflightReader{ .io = io, .config = &settle_cfg, .cedable_bytes = cedable_bytes };
    const first = reader.read();
    const needed = settle_plan.needAt(unbound.bytes) orelse 0;
    if (first) |f| if (f < needed and reader.freeRamBinds()) log.info("[expert-stream] {d:.2} GB available of {d:.2} GB needed at the default ssd budget; waiting while memory is still being released\n", .{
        @as(f64, @floatFromInt(f)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(needed)) / (1024.0 * 1024.0 * 1024.0),
    });
    const settled = bills_machine.settleAvailableBytes(first, needed, budget, &reader);
    var give_up_buf: [320]u8 = undefined;
    const gave_up = settled.giveUpLine(&give_up_buf);
    if (gave_up.len > 0) log.info("[expert-stream] {s}\n", .{gave_up});
    if (geom) |g| {
        return streaming_budget_mod.resolveRamDefaultWithKvOffload(config, g, tier, load_vision, assistant_bytes, limits, reader.readings);
    }
    const resident_beside = streaming_budget_mod.plannedRamDefaultBeside(config);
    const plan_src = streaming_budget_mod.BudgetPlanSource.from(streaming_budget_mod.PreparedBudgetPlanner, &settle_plan);
    return streaming_budget_mod.ramDefaultAtLoad(tier, 0, resident_beside, limits, plan_src, reader.readings);
}

/// The budget a DeepSeek load takes from its Mac's RAM tier. The planner is asked what holding every routed expert
/// resident needs (a budget no pack exhausts), and the limits then decide whether that, or a streamed budget, fits.
/// A `settle` budget (the load's `bills_machine.SettleBudget`) steps it down to what every check the load runs admits on the
/// readings at the load, once memory still being released has come back, and charges the wait to that budget; none
/// (the registry gate, before its evictions) bills the default without them (never less). It calls no MLX.
pub fn ramDefaultFor(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, tier: streaming_budget_mod.RamTier, load_vision: bool, assistant_bytes: u64, settle: ?*bills_machine.SettleBudget) streaming_budget_mod.RamDefault {
    const geom_opt: ?streaming_budget_mod.StreamingGeometry = blk: {
        const span = load_clock.beginCatalog();
        defer span.end();
        break :blk computeStreamingGeometryForDir(io, allocator, model_dir, config) catch null;
    };
    return ramDefaultFromGeometry(io, config, if (geom_opt) |*g| g else null, tier, load_vision, assistant_bytes, settle);
}

pub fn withRamDefaultFromGeometryWithCedable(io: std.Io, config: *const ModelConfig, geom: ?*const streaming_budget_mod.StreamingGeometry, choice: streaming_budget_mod.SsdBudgetChoice, tier: ?streaming_budget_mod.RamTier, load_vision: bool, assistant_bytes: u64, settle: *bills_machine.SettleBudget, cedable_bytes: u64) error{ExpertStreamingRequired}!streaming_budget_mod.SsdBudgetChoice {
    try streaming_budget_mod.requireBudgetSource(choice, tier);
    if (choice.bytes > 0) return choice;
    const d = ramDefaultFromGeometryWithCedable(io, config, geom, tier.?, load_vision, assistant_bytes, settle, cedable_bytes);
    var buf: [256]u8 = undefined;
    if (d.bound_by.len > 0) log.warn("{s}\n", .{streaming_budget_mod.stepDownLine(&buf, d)});
    return .{ .bytes = d.bytes, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = d.wired_limit_mb, .resident = d.resident, .kv_offload_slab_bytes = d.kv_offload_slab_bytes };
}

/// The one place a streamed load with no flag and no setting takes its budget: every load path that takes `--ssd-budget-gb`
/// (serve, `kld`) resolves it here, so a box whose tier defaults to fully resident loads resident on each.
pub fn withRamDefault(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, choice: streaming_budget_mod.SsdBudgetChoice, tier: ?streaming_budget_mod.RamTier, load_vision: bool, assistant_bytes: u64, settle: *bills_machine.SettleBudget) error{ExpertStreamingRequired}!streaming_budget_mod.SsdBudgetChoice {
    try streaming_budget_mod.requireBudgetSource(choice, tier);
    if (choice.bytes > 0) return choice;
    const d = ramDefaultFor(io, allocator, config, model_dir, tier.?, load_vision, assistant_bytes, settle);
    var buf: [256]u8 = undefined;
    if (d.bound_by.len > 0) log.warn("{s}\n", .{streaming_budget_mod.stepDownLine(&buf, d)});
    return .{ .bytes = d.bytes, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = d.wired_limit_mb, .resident = d.resident, .kv_offload_slab_bytes = d.kv_offload_slab_bytes };
}

/// Computes `StreamingGeometry` once from an already-opened `CheckpointCatalog` (zero shard FDs opened).
pub fn computeStreamingGeometry(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
) !streaming_budget_mod.StreamingGeometry {
    const scope = catalog.enter();
    defer scope.end();
    var geometry = config.expertGeometry();
    if (config.drop_expert != 0 and !admission.expertStream(config).drop_expert) return error.LaunchFlagUnsupported;
    var streamed = config.*;
    streamed.expert_layout = try expert_store_mod.streamingLayoutOfCatalogRange(catalog, config.model_type, geometry.layers, geometry.first_moe_layer, geometry.last_moe_layer_excl);
    var drop: ?expert_usage.Drop = if (config.drop_expert == 0) null else expert_store_mod.loadDropFromCatalog(allocator, catalog, geometry, streamed.expert_layout, config.expertDropRequest()) catch |err| {
        log.err("{s}\n", .{expert_usage.describe(err)});
        return error.ExpertDropRefused;
    };
    defer if (drop) |*d| d.deinit();
    if (drop) |*d| geometry.drop = d;
    if (config.stream_mtp_head and !admission.streamedMtpHead(config, streamed.expert_layout)) {
        log.err("[expert-stream] {s}; drop --mtp\n", .{expert_plan.MTP_UNSUPPORTED});
        return error.ExpertStreamingMtpUnsupported;
    }
    const raw_split = try model_weights.streamingResidentSplitFromCatalog(io, allocator, catalog, &streamed);
    const bill = expert_plan.expertBillFromCatalog(allocator, catalog, geometry, streamed.expert_layout) catch |err| {
        if (err == error.DropEmptiesRateGroup) log.err("--drop-expert {d} would leave a rate group of some layer with no expert; use a smaller n\n", .{config.drop_expert});
        return err;
    };
    return .{
        .layout = streamed.expert_layout,
        .raw_split = raw_split,
        .bill = bill,
    };
}

/// Computes `StreamingGeometry` once for `model_dir`, reusing `CheckpointCatalog.currentFor(model_dir)` if active.
pub fn computeStreamingGeometryForDir(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
) !streaming_budget_mod.StreamingGeometry {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return computeStreamingGeometry(io, allocator, cat, config);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return computeStreamingGeometry(io, allocator, &cat, config);
}

/// Inspect a streaming checkpoint's headers/spans once from an already-opened `CheckpointCatalog` (zero shard FDs).
pub fn inspectStreamingPackFromCatalog(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    assistant_bytes: u64,
) !streaming_budget_mod.StreamingPack {
    const geom = try computeStreamingGeometry(io, allocator, catalog, config);
    return streaming_budget_mod.packFromGeometry(&geom, config, assistant_bytes);
}

/// Inspect a streaming checkpoint's headers/spans once from disk (reuses active `CheckpointCatalog` when scoped).
pub fn inspectStreamingPack(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, assistant_bytes: u64) !streaming_budget_mod.StreamingPack {
    const span = load_clock.beginCatalog();
    defer span.end();
    const geom = try computeStreamingGeometryForDir(io, allocator, model_dir, config);
    return streaming_budget_mod.packFromGeometry(&geom, config, assistant_bytes);
}

/// The ONE streamed-load plan, read by the serving load, its registry gate and `kld`: the
/// on-disk layout, what stays resident, and the expert cache the budget leaves.
pub fn planExpertStreaming(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget_bytes: u64, vision: bool) !streaming_budget_mod.StreamingPlan {
    return planExpertStreamingWith(io, allocator, config, model_dir, budget_bytes, vision, 0);
}

/// `assistant_bytes` is a resident DFlash2 drafter: it comes out of the budget the expert cache is cut from.
pub fn planExpertStreamingWith(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget_bytes: u64, vision: bool, assistant_bytes: u64) !streaming_budget_mod.StreamingPlan {
    const span = load_clock.beginCatalog();
    defer span.end();
    const geom = try computeStreamingGeometryForDir(io, allocator, model_dir, config);
    return streaming_budget_mod.planFromGeometry(&geom, config, budget_bytes, vision, assistant_bytes, true);
}

/// The one planner every ssd budget a load refusal names comes from: `needAt` is 0 where every check a streamed load
/// runs, in its order (the budget against the GPU limit and the fit under the ceiling, then the preflight), admits the
/// budget's plan on `readings`, and past any figure where one refuses, so `streaming_budget_mod.streamedBudgetThatFits(budget, 0, ...)`
/// finds the largest the load admits.
pub const LoadPlanner = streaming_budget_mod.LoadPlannerOf(BudgetPlanner);

/// Zero-syscall refusal text over a precomputed `StreamingGeometry` (`bills_refusal.smallestBudgetGb` runs purely in memory).
pub fn ssdBudgetBelowRefusalFromGeometry(
    buf: []u8,
    config: *const ModelConfig,
    geom: ?*const streaming_budget_mod.StreamingGeometry,
    model_dir: []const u8,
    budget: streaming_budget_mod.SsdBudgetChoice,
    vision: bool,
    assistant: u64,
) []const u8 {
    const floor_plan = streaming_budget_mod.PreparedPlanFloor{
        .config = config,
        .geom = if (geom) |g| g.* else null,
        .vision = vision,
        .assistant = assistant,
    };
    const src: bills_refusal.BudgetSource = switch (budget.origin) {
        .flag => .flag,
        .ram_default => .ram_default,
        .model_settings, .none => .setting,
    };
    const is_weight_budget = !budget.weight_from_legacy_ssd and budget.origin != .ram_default and (budget.tenths > 0 or budget.weight_cap_tenths > 0);
    if (is_weight_budget) {
        const asked_tenths: u32 = if (budget.weight_cap_tenths > 0) budget.weight_cap_tenths else budget.tenths;
        const floor_t: u32 = blk_floor: {
            const top: u32 = bills_refusal.memory_budget_max_tenths;
            if (asked_tenths >= top or floor_plan.heldAt(streaming_budget_mod.memoryBudgetTenthsToBytes(top)) == null) break :blk_floor 0;
            var lo: u32 = asked_tenths;
            var hi: u32 = top;
            while (hi - lo > 1) {
                const mid = lo + (hi - lo) / 2;
                if (floor_plan.heldAt(streaming_budget_mod.memoryBudgetTenthsToBytes(mid)) == null) lo = mid else hi = mid;
            }
            break :blk_floor hi;
        };
        if (floor_t > 0) {
            return bills_refusal.weightBudgetBelowText(buf, asked_tenths, floor_t, src);
        }
        var asked_buf: [16]u8 = undefined;
        const asked_s = bills_refusal.formatTenthsGb(&asked_buf, asked_tenths);
        return std.fmt.bufPrint(buf, "weight budget {s} GiB is too small to load this model, and no setting up to 512.0 holds this pack beside its expert cache.", .{asked_s}) catch
            "This model's weight budget is below its minimum streamed weights floor.";
    }
    const floor = bills_refusal.smallestBudgetGb(budget.bytes >> 30, bills_refusal.FloorPlanner.from(streaming_budget_mod.PreparedPlanFloor, &floor_plan));
    return bills_refusal.ssdBudgetBelowText(buf, budget.bytes >> 30, floor, src, settings.smallerPackOf(model_dir) == .exists);
}

/// The refusal of a streamed load whose ssd budget holds less than its pack beside two cache slots per layer, naming
/// the smallest budget its planner makes; in `buf`. The load and its registry gate refuse in this one text.
pub fn ssdBudgetBelowRefusal(buf: []u8, io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget: streaming_budget_mod.SsdBudgetChoice, vision: bool, assistant: u64) []const u8 {
    const geom_opt: ?streaming_budget_mod.StreamingGeometry = computeStreamingGeometryForDir(io, allocator, model_dir, config) catch null;
    return ssdBudgetBelowRefusalFromGeometry(buf, config, if (geom_opt) |*g| g else null, model_dir, budget, vision, assistant);
}

pub const BudgetPlanner = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    model_dir: []const u8,
    vision: bool,
    assistant: u64,
    /// Resident bytes the preflight bills beside the plan's (a staged drafter).
    beside: u64,
    mtp_on: bool,
    /// Optional precomputed `StreamingGeometry`; when set, `prepared()` / `planAt()` perform zero syscalls.
    geom: ?*const streaming_budget_mod.StreamingGeometry = null,

    pub fn prepared(p: BudgetPlanner) streaming_budget_mod.PreparedBudgetPlanner {
        const g: ?streaming_budget_mod.StreamingGeometry = if (p.geom) |ptr|
            ptr.*
        else
            computeStreamingGeometryForDir(p.io, p.allocator, p.model_dir, p.config) catch null;
        return .{
            .config = p.config,
            .geom = g,
            .vision = p.vision,
            .assistant = p.assistant,
            .beside = p.beside,
            .mtp_on = p.mtp_on,
        };
    }

    /// The config a load at `budget_bytes` applies and the resident bytes its fit check holds; null where the planner
    /// refuses the budget.
    pub fn planAt(p: BudgetPlanner, budget_bytes: u64) ?streaming_budget_mod.PlannedBudget {
        return p.prepared().planAt(budget_bytes);
    }

    /// The preflight's need at `budget_bytes` (the RAM default steps down by it); null where the planner refuses it.
    pub fn needAt(p: BudgetPlanner, budget_bytes: u64) ?u64 {
        const at = p.planAt(budget_bytes) orelse return null;
        return bills_mlx.loadRequirementBytes(&at.config, at.resident +| p.beside, p.mtp_on, 0);
    }
};

/// Sum of `*.safetensors` bytes in `model_dir` — the MLX weight footprint used
/// by the load pre-flight. Returns 0 if the dir can't be read (treated as
/// "unknown" by the caller, which then skips the check). Symlinked weights
/// count (statFile follows links) — an HF hub-cache snapshot is ALL symlinks.
pub fn modelDiskBytes(io: std.Io, model_dir: []const u8) u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return settings.modelDiskBytesFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    // A pack's index names the shards the loader reads; a stray shard beside
    // them (issue #274) is dead weight and must not be billed.
    var referenced: ?std.StringHashMapUnmanaged(void) = model_discovery.indexShardSet(io, dir);
    defer if (referenced) |*r| model_discovery.freeShardSet(r);
    var it = dir.iterate();
    var total: u64 = 0;
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        total += @intCast(st.size);
    }
    return total;
}

/// The drafter is quantized at load, so it stays resident at its quantized bytes, not its file bytes.
pub fn sushiAssistantLoadBytes(io: std.Io, allocator: std.mem.Allocator, directory: []const u8) !u64 {
    if (directory.len == 0) return 0;
    const catalog = load_clock.beginCatalog();
    defer catalog.end();
    return (try dflash_mod.assistantLoadBytes(io, allocator, directory, dflash_mod.quantBitsFromEnv())).resident;
}

pub fn sushiResidentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    const split = try model_weights.residentWeightBytesFromCatalog(catalog, load_vision, mtp_on, cooler_side.onEngine(config));
    return split.trunk +| split.mtp +| bills_policy.rerankCoarseBill(split, config, mtp_on, mtp_mod.rerankCoarseBits()) +| admission.residentExtra(config);
}

pub fn sushiResidentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return sushiResidentLoadBytesFromCatalog(cat, config, load_vision, mtp_on);
    }
    const catalog = load_clock.beginCatalog();
    defer catalog.end();
    const split = try model_weights.residentWeightBytes(io, allocator, model_dir, load_vision, mtp_on, cooler_side.onEngine(config));
    return split.trunk +| split.mtp +| bills_policy.rerankCoarseBill(split, config, mtp_on, mtp_mod.rerankCoarseBits()) +| admission.residentExtra(config);
}

/// The drafter a load binds: `--no-drafter` wins, then an explicit dir, then one shipped in the model dir.
/// Flash-Next keeps MTP unless `--drafter` asks for DFlash2, so a drafter beside its pack is never loaded.
pub const LoadDrafterDir = struct {
    dir: []const u8,
    owned: ?[]u8 = null,

    pub fn resolve(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, no_drafter: bool, drafter_dir: []const u8, model_dir: []const u8) LoadDrafterDir {
        if (no_drafter) return .{ .dir = "" };
        if (drafter_dir.len > 0) return .{ .dir = drafter_dir };
        if (arch_config.fact(config, "dflash_by_flag")) return .{ .dir = "" };
        const in_dir = dflash_mod.resolveInDirDrafter(io, allocator, model_dir) orelse return .{ .dir = "" };
        return .{ .dir = in_dir, .owned = in_dir };
    }

    pub fn deinit(self: LoadDrafterDir, allocator: std.mem.Allocator) void {
        if (self.owned) |p| allocator.free(p);
    }
};

/// A streamed Flash-Next load keeps the found DFlash2 drafter resident beside the trunk.
pub fn streamedAssistantBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, no_drafter: bool, drafter_dir: []const u8, model_dir: []const u8) !u64 {
    if (!arch_config.fact(config, "dflash_by_flag")) return 0;
    const found = LoadDrafterDir.resolve(io, allocator, config, no_drafter, drafter_dir, model_dir);
    defer found.deinit(allocator);
    return sushiAssistantLoadBytes(io, allocator, found.dir);
}

/// Computes per-request DFlash2 window and capture byte bills using saturating arithmetic.
fn dflashRequestTerms(cfg: *const dflash_mod.DflashConfig) struct { window_bytes: u64, capture_bytes_per_token: u64 } {
    const per_token = @as(u64, cfg.num_hidden_layers) *| cfg.num_key_value_heads *| cfg.head_dim *| 4;
    // A draft block grows a 2047-row window to the next 256-row allocation, where its cache is bound (`DflashCtx.init`).
    const window_rows = ((@as(u64, dflash_mod.contextRows(cfg)) +| 255) / 256) *| 256;
    return .{
        .window_bytes = per_token *| window_rows,
        .capture_bytes_per_token = (@as(u64, cfg.target_layer_ids.len) *| cfg.hidden_size +| @as(u64, cfg.hidden_size) *| 2) *| 2 +| per_token,
    };
}

/// Stamp the per-request terms of a sliding DFlash2 assistant on the target's config.
pub fn stampDflashRequestTerms(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, directory: []const u8) !void {
    if (!dflash_mod.probeIsDflash(io, allocator, directory)) return error.DflashAssistantRequired;
    var cfg = try dflash_mod.parseConfig(io, allocator, directory);
    defer cfg.deinit(allocator);
    if (!cfg.isDflash2() or cfg.hidden_size != config.hidden_size or cfg.sliding_window < 2) return error.DflashTargetMismatch;
    for (cfg.layer_types) |kind| if (kind != .sliding_attention) return error.DflashWindowUnsupported;
    config.dflash.loaded = true;
    if (arch_config.fact(config, "dflash_by_flag")) config.dflash.load_transient_bytes = (try dflash_mod.assistantLoadBytes(io, allocator, directory, dflash_mod.quantBitsFromEnv())).transient;
    const terms = dflashRequestTerms(&cfg);
    config.dflash.window_bytes = terms.window_bytes;
    config.dflash.capture_bytes_per_token = terms.capture_bytes_per_token;
}

/// The serving bill a cold load reserves, read on the config the load will stamp with the drafter's request terms.
fn coldServingBillBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, drafter_dir: []const u8, bill_fn: ?services_mod.LoadServingBillFn) u64 {
    const bill = bill_fn orelse return 0;
    var stamped = config.*;
    if (!stamped.dflash.loaded and arch_config.fact(config, "dflash_by_flag") and drafter_dir.len > 0)
        stampDflashRequestTerms(io, allocator, &stamped, drafter_dir) catch {};
    return if (bill(&stamped, std.math.maxInt(u64))) |b| b.needed else 0;
}

/// What a resident cold load reserves in the registry: the requirement its load preflight
/// compares with free memory, so the gate and the preflight read one bill.
pub fn residentColdLoadBillBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, load_vision: bool, mtp_on: bool, no_drafter: bool, drafter_dir: []const u8, bill_fn: ?services_mod.LoadServingBillFn) !u64 {
    var weights = (try arch_load.residentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on)) orelse
        try sushiResidentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on);
    const drafter = LoadDrafterDir.resolve(io, allocator, config, no_drafter, drafter_dir, model_dir);
    defer drafter.deinit(allocator);
    const is_sushi_quant = model_weights.usesSushiQuantMemoryBill(config);
    const has_flag_drafter = arch_config.fact(config, "dflash_by_flag") and drafter.dir.len > 0;
    var stamped = config.*;
    if (has_flag_drafter) stampDflashRequestTerms(io, allocator, &stamped, drafter.dir) catch {};
    var context: u64 = 0;
    if (is_sushi_quant or has_flag_drafter) {
        weights +|= try sushiAssistantLoadBytes(io, allocator, drafter.dir);
        context = coldServingBillBytes(io, allocator, &stamped, drafter.dir, bill_fn);
    }
    return bills_mlx.loadRequirementBytes(&stamped, weights, mtp_on, context);
}

pub const StreamingBudgetRequest = struct {
    profile: settings.LoadProfile,
    model_dir: []const u8,
    config: *ModelConfig,
    catalog: ?*const CheckpointCatalog = null,
    budget: streaming_budget_mod.SsdBudgetChoice,
    mtp_flag: ?bool = null,
    load_vision: bool = false,
    no_drafter: bool = true,
    drafter_dir: []const u8 = "",
    settle_budget: *bills_machine.SettleBudget,
    /// Bytes ready ledger donors can cede above their seal floors (D90 amendment), credited to RAM-default sizing.
    cedable_bytes: u64 = 0,
    /// Optional planning ceiling (bytes) for tail-aliasing mount room checks; null reads `bills_machine.ceilingNowStatic().planning()`.
    machine_room_bytes: ?u64 = null,
    refusal_buf: ?*[640]u8 = null,
    refusal_len: ?*usize = null,
};

pub const ResolvedStreamingPlan = struct {
    budget: streaming_budget_mod.SsdBudgetChoice,
    plan: streaming_budget_mod.StreamingPlan,
    geom: streaming_budget_mod.StreamingGeometry,
    pack: ?streaming_budget_mod.StreamingPack = null,
    weights_budget: u64,
    resident_bytes: u64,
    assistant_bytes: u64,
    expert_source_assigned: bool,
};

/// Shared streaming-budget solver used by both serving loads (`doLoadOnInferenceThread`) and KLD scoring
/// (`kld.loadModel`). Computes `StreamingGeometry` once from the active `CheckpointCatalog`, resolves RAM defaults,
/// solves `--memory-budget-gb` or legacy `--ssd-budget-gb`, logs origin/breakdown lines, applies the plan onto
/// `req.config`, and assigns `expert_source_dir` if unset.
pub fn resolveStreamingBudgetPlan(
    io: std.Io,
    allocator: std.mem.Allocator,
    req: StreamingBudgetRequest,
) !ResolvedStreamingPlan {
    var budget = req.budget;
    const tier = streaming_budget_mod.ramDefaultTierFor(req.config);
    try streaming_budget_mod.requireBudgetSource(budget, tier);

    if (req.profile == .kld) {
        const mtp = model_settings.MtpChoice.resolve(req.mtp_flag, req.config.overrides.mtp, false);
        switch (expert_plan.mtpUnderStreaming(mtp.on, mtp.source == .model_settings, mtp.source == .default, false)) {
            .keep, .refuse => {
                log.err("[expert-stream] KLD scoring under expert streaming runs without the MTP head; drop --mtp\n", .{});
                return error.ExpertStreamingMtpUnsupported;
            },
            .drop_settings => {
                log.info("[expert-stream] model-settings mtp=true ignored: {s}\n", .{expert_plan.MTP_UNSUPPORTED});
                req.config.overrides.mtp = false;
            },
            .drop_default, .off => {},
        }
    } else {
        const mtp = settings.mtpChoiceFor(req.mtp_flag, req.config);
        const head_supported = if (req.catalog) |c|
            streamedHeadSupportedFromCatalog(io, allocator, c, req.config)
        else
            streamedHeadSupportedAt(io, allocator, req.config, req.model_dir);
        switch (settings.mtpStreamingVerdict(mtp, head_supported)) {
            .refuse => {
                log.err("[expert-stream] {s}; MTP is on ({s}), pass --no-mtp\n", .{ expert_plan.MTP_UNSUPPORTED, mtp.sourceName() });
                return error.ExpertStreamingMtpUnsupported;
            },
            .keep => {
                log.info("[expert-stream] MTP head resident ({s}); routed experts stream\n", .{mtp.sourceName()});
                req.config.stream_mtp_head = true;
            },
            .drop_settings => {
                log.info("[expert-stream] model-settings mtp=true ignored: {s}\n", .{expert_plan.MTP_UNSUPPORTED});
                req.config.overrides.mtp = false;
            },
            .drop_default, .off => {},
        }
    }

    const assistant_bytes: u64 = if (req.profile == .serve)
        try streamedAssistantBytes(io, allocator, req.config, req.no_drafter, req.drafter_dir, req.model_dir)
    else
        0;
    const geom = blk: {
        const span = load_clock.beginCatalog();
        defer span.end();
        break :blk if (req.catalog) |c|
            try computeStreamingGeometry(io, allocator, c, req.config)
        else
            try computeStreamingGeometryForDir(io, allocator, req.model_dir, req.config);
    };
    budget = try withRamDefaultFromGeometryWithCedable(io, req.config, &geom, budget, tier, req.load_vision, assistant_bytes, req.settle_budget, req.cedable_bytes);
    if (budget.kv_offload_slab_bytes) |shrunk| if (req.config.kv_offload_active and shrunk < req.config.kv_offload_slab_bytes) {
        log.info("[kv-offload] slab pool shrunk from {d} MiB to {d} MiB to keep all routed experts resident\n", .{ req.config.kv_offload_slab_bytes >> 20, shrunk >> 20 });
        req.config.kv_offload_slab_bytes = shrunk;
    };
    var planned_pack: ?streaming_budget_mod.StreamingPack = null;
    var origin_buf: [160]u8 = undefined;
    const mtp_on = if (req.profile == .kld) false else settings.mtpChoiceFor(req.mtp_flag, req.config).on;
    const resolved_stream: struct { plan: streaming_budget_mod.StreamingPlan, weights_budget: u64, kv_offload_slab_bytes: u64 } = if (budget.mode == .total_memory) blk: {
        // Stamp active total-memory and weight-cap budgets onto a planning copy BEFORE `packFromGeometry` so
        // `admission.residentExtra` (e.g. headroom-gated host RowCaches) prices the exact tier runtime will allocate.
        var plan_cfg = req.config.*;
        plan_cfg.expert_memory_budget_tenths = budget.tenths;
        plan_cfg.expert_weight_budget_tenths = budget.weight_cap_tenths;
        const pack = streaming_budget_mod.packFromGeometry(&geom, &plan_cfg, assistant_bytes);
        planned_pack = pack;
        const machine_room: ?u64 = req.machine_room_bytes orelse blk_room: {
            const p = bills_machine.ceilingNowStatic().planning();
            if (p == 0) break :blk_room null;
            if (comptime @import("build_options").host_tier) break :blk_room p;
            const proj = bills_machine.FitReadings.nowForWithCedable(true, req.cedable_bytes);
            break :blk_room p -| proj.active -| proj.cache;
        };
        const constraints: streaming_budget_mod.SolveConstraints = .{
            .max_weights_bytes = if (budget.weight_cap_bytes > 0) budget.weight_cap_bytes else null,
            .machine_room_bytes = machine_room,
        };
        const solved = try streaming_budget_mod.solveMemoryBudgetForPackWith(&pack, budget.bytes, req.load_vision, 0, mtp_on, constraints);
        switch (solved) {
            .too_small => |ts| {
                var text_buf: [640]u8 = undefined;
                if (ts.below_weight_budget) {
                    const w_src: bills_refusal.BudgetSource = switch (budget.weight_origin) {
                        .flag => .flag,
                        .ram_default => .ram_default,
                        .model_settings, .none => .setting,
                    };
                    const text = bills_refusal.weightBudgetBelowText(&text_buf, budget.weight_cap_tenths, ts.min_weight_tenths, w_src);
                    log.err("{s}\n", .{text});
                    streaming_budget_mod.writeRefusalText(req.refusal_buf, req.refusal_len, text);
                    return if (ts.below_vision) error.SsdBudgetBelowVision else error.SsdBudgetBelowResident;
                }
                const src: bills_refusal.BudgetSource = switch (budget.origin) {
                    .flag => .flag,
                    .ram_default => .ram_default,
                    .model_settings, .none => .setting,
                };
                if (ts.below_vision) {
                    const text = streaming_budget_mod.memoryBudgetVisionRefusal(&text_buf, budget.tenths, pack.split.vision, ts.min_tenths, src);
                    log.err("{s}\n", .{text});
                    streaming_budget_mod.writeRefusalText(req.refusal_buf, req.refusal_len, text);
                    return error.SsdBudgetBelowVision;
                }
                const smaller_exists = if (req.profile == .serve) settings.smallerPackOf(req.model_dir) == .exists else false;
                const text = bills_refusal.memoryBudgetBelowText(&text_buf, budget.tenths, .{
                    .min_tenths = ts.min_tenths,
                    .total_need_bytes = ts.floor.total_need_bytes,
                    .weights_and_scratch_bytes = ts.floor.weights_budget_bytes -| ts.floor.cache_bytes,
                    .cache_floor_bytes = ts.floor.cache_bytes,
                    .serving_bytes = ts.floor.serving_bytes,
                }, src, smaller_exists);
                log.err("{s}\n", .{text});
                streaming_budget_mod.writeRefusalText(req.refusal_buf, req.refusal_len, text);
                return error.SsdBudgetBelowResident;
            },
            .fits => |ev| {
                log.info("{s}\n", .{streaming_budget_mod.budgetOriginLine(&origin_buf, budget, if (ev.plan.resolved.ledger) |led| led.resident else false)});
                var bd_buf: [512]u8 = undefined;
                log.info("{s}\n", .{streaming_budget_mod.memoryBudgetBreakdownLineDual(&bd_buf, budget, ev.plan, ev.breakdown)});
                var ct_buf: [256]u8 = undefined;
                if (streaming_budget_mod.streamedChunkTradeLine(&ct_buf, ev)) |ct| log.info("{s}\n", .{ct});
                var td_buf: [256]u8 = undefined;
                if (streaming_budget_mod.residentContextTradeDownLine(&td_buf, budget.tenths, budget.bytes, ev)) |td| log.info("{s}\n", .{td});
                break :blk .{ .plan = ev.plan, .weights_budget = ev.breakdown.weights_budget_bytes, .kv_offload_slab_bytes = ev.config.kv_offload_slab_bytes };
            },
        }
    } else blk: {
        const p = streaming_budget_mod.planFromGeometry(&geom, req.config, budget.bytes, req.load_vision, assistant_bytes, false) catch |e| {
            if (e == error.SsdBudgetBelowVision) {
                const is_legacy_ssd = budget.weight_from_legacy_ssd or budget.origin == .ram_default or (budget.tenths == 0 and budget.weight_cap_tenths == 0);
                const wflag: []const u8 = if (is_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb";
                var tbuf: [16]u8 = undefined;
                const w_tenths = if (budget.tenths > 0) budget.tenths else streaming_budget_mod.bytesToMemoryBudgetTenthsCeil(budget.bytes);
                const vis_bytes: u64 = if (req.config.has_vision) geom.raw_split.vision else 0;
                log.err("[vision] {s} {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
                    wflag,
                    bills_refusal.formatTenthsGb(&tbuf, w_tenths),
                    @as(f64, @floatFromInt(vis_bytes)) / 1e9,
                });
            } else if (e == error.SsdBudgetBelowResident) {
                var text_buf: [512]u8 = undefined;
                const text = ssdBudgetBelowRefusalFromGeometry(&text_buf, req.config, &geom, req.model_dir, budget, req.load_vision, assistant_bytes);
                log.err("{s}\n", .{text});
                streaming_budget_mod.writeRefusalText(req.refusal_buf, req.refusal_len, text);
            }
            return e;
        };
        var kept_buf: [48]u8 = undefined;
        log.info("{s}\n", .{streaming_budget_mod.budgetOriginLine(&origin_buf, budget, if (p.resolved.ledger) |led| led.resident else false)});
        if (req.profile == .serve) {
            if (p.resolved.ledger) |led| {
                const is_legacy_ssd = budget.weight_from_legacy_ssd or budget.origin == .ram_default or (budget.tenths == 0 and budget.weight_cap_tenths == 0);
                const b_label: []const u8 = if (is_legacy_ssd) "ssd budget" else "weight budget";
                var b_buf: [16]u8 = undefined;
                const b_str: []const u8 = if (budget.tenths > 0)
                    bills_refusal.formatTenthsGb(&b_buf, budget.tenths)
                else
                    (std.fmt.bufPrint(&b_buf, "{d}", .{led.budget_bytes >> 30}) catch "?");
                log.info("[expert-stream] {s} {s} GiB: trunk {d:.2} GB, mtp {d:.2} GB, vision {d:.2} GB, workspace {d:.2} GB, selected {d:.2} GB, bounce {d:.2} GB, mlx pool {d:.2} GB{s} -> expert cache {d:.2} GB = {d} slots/layer{s}\n", .{
                    b_label,
                    b_str,
                    @as(f64, @floatFromInt(led.trunk_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.mtp_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.vision_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.workspace_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.selected_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.bounce_bytes)) / 1e9,
                    @as(f64, @floatFromInt(led.pool_bytes)) / 1e9,
                    if (led.kept_bytes > 0) std.fmt.bufPrint(&kept_buf, ", kept scales {d:.2} GB", .{@as(f64, @floatFromInt(led.kept_bytes)) / 1e9}) catch unreachable else "",
                    @as(f64, @floatFromInt(led.cache_bytes)) / 1e9,
                    p.cache.slots_per_layer,
                    if (led.resident) ", every routed expert resident" else "",
                });
            }
        }
        break :blk .{ .plan = p, .weights_budget = budget.bytes, .kv_offload_slab_bytes = req.config.kv_offload_slab_bytes };
    };

    const plan = resolved_stream.plan;
    const effective_weights_budget = resolved_stream.weights_budget;
    if (req.config.kv_offload_active and resolved_stream.kv_offload_slab_bytes < req.config.kv_offload_slab_bytes) {
        log.info("[kv-offload] slab pool shrunk from {d} MiB to {d} MiB to keep all routed experts resident\n", .{ req.config.kv_offload_slab_bytes >> 20, resolved_stream.kv_offload_slab_bytes >> 20 });
        req.config.kv_offload_slab_bytes = resolved_stream.kv_offload_slab_bytes;
    }
    streaming_budget_mod.applyStreamingPlan(req.config, plan, effective_weights_budget);
    if (budget.mode == .total_memory) req.config.expert_memory_budget_tenths = budget.tenths;
    req.config.expert_weight_budget_tenths = budget.weight_cap_tenths;
    var expert_source_assigned = false;
    if (req.config.expert_source_dir == null) {
        req.config.expert_source_dir = try allocator.dupe(u8, req.model_dir);
        expert_source_assigned = true;
    }
    return .{
        .budget = budget,
        .plan = plan,
        .geom = geom,
        .pack = planned_pack,
        .weights_budget = effective_weights_budget,
        .resident_bytes = plan.split.trunk +| plan.split.mtp +| plan.split.vision,
        .assistant_bytes = assistant_bytes,
        .expert_source_assigned = expert_source_assigned,
    };
}

// ── Streaming & cold-load bill tests ──

test "modelDiskBytes follows HF-cache symlinks (a snapshot dir measured ZERO)" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/abc123", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "snapshots/rev");
    try tmp.dir.symLink(io, "../../blobs/abc123", "snapshots/rev/model.safetensors", .{});
    // A dangling link (blob pruned) is skipped, never an error…
    try tmp.dir.symLink(io, "../../blobs/gone", "snapshots/rev/model-00002.safetensors", .{});
    // …and a symlink to a DIRECTORY must not be summed (statFile follows it).
    try tmp.dir.symLink(io, "../../blobs", "snapshots/rev/dir.safetensors", .{});

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const snap = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/snapshots/rev", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(snap);

    try std.testing.expectEqual(@as(u64, 16), modelDiskBytes(io, snap));
}

test "modelDiskBytes bills only the shards the index names (issue #274)" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00001-of-00002.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00002-of-00002.safetensors", .data = "01234" });
    // Dead weight: present on disk, referenced by nothing.
    try tmp.dir.writeFile(io, .{ .sub_path = "m/stray.safetensors", .data = "0123456789abcdef0123456789abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}
    });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/m", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(dir);
    try std.testing.expectEqual(@as(u64, 15), modelDiskBytes(io, dir));
}

test "Sushi quant memory production pack CPU header audit" {
    const raw = std.c.getenv("SUSHI_MEMORY_AUDIT_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.span(raw);
    const io = std.testing.io;
    const a = std.testing.allocator;
    var cfg = try model_parse.parseConfig(io, a, path);
    defer cfg.deinit(a);
    try testing.expect(model_weights.usesSushiQuantMemoryBill(&cfg));
    const text = try sushiResidentLoadBytes(io, a, path, &cfg, false, false);
    const vision = try sushiResidentLoadBytes(io, a, path, &cfg, true, false);
    const all = try sushiResidentLoadBytes(io, a, path, &cfg, true, true);
    try testing.expect(all > vision);
    try testing.expect(vision > text);
    try testing.expectEqual(bills_mlx.loadRequirementBytes(&cfg, all, true, 0), try residentColdLoadBillBytes(io, a, &cfg, path, true, true, true, "", null));
}

test "the drafter is billed at its quantized resident bytes and its load transient joins the warmup" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const gib: u64 = 1 << 30;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // fc [1024, 2048] bf16 quantizes at gs 64; the codebook and the norm stay dense.
    const header =
        \\{"fc.weight":{"dtype":"BF16","shape":[1024,2048],"data_offsets":[0,4194304]},
        \\"candidate_selector.predecessor_codebook":{"dtype":"BF16","shape":[256,128],"data_offsets":[4194304,4259840]},
        \\"norm.weight":{"dtype":"BF16","shape":[2048],"data_offsets":[4259840,4263936]}}
    ;
    // Data bytes the header declares: the fc matrix, the codebook and the norm, all bf16.
    const stored: u64 = (1024 * 2048 + 256 * 128 + 2048) * 2;
    const body = try a.alloc(u8, 8 + header.len + stored);
    defer a.free(body);
    @memset(body, 0);
    std.mem.writeInt(u64, body[0..8], header.len, .little);
    @memcpy(body[8 .. 8 + header.len], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = body });
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const billed = try sushiAssistantLoadBytes(io, a, dir);
    try testing.expect(billed < stored);
    try testing.expectEqual((try dflash_mod.assistantLoadBytes(io, a, dir, dflash_mod.quantBitsFromEnv())).resident, billed);

    var f = try @import("../billing/fixtures_test.zig").LoadBillFixtures.init();
    defer f.deinit();
    const bare = bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, false, 0);
    f.qwen.dflash.load_transient_bytes = gib / 2;
    try testing.expectEqual(bare + gib / 2, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    // An MTP-on load pays both peaks, and a context bill still replaces them.
    try testing.expectEqual(44 * gib + gib * 5 / 4 + gib / 2, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    try testing.expectEqual(44 * gib + 6 * gib, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
}

test "a cold load reads the serving bill on the config the load stamps with the drafter's request terms" {
    if (@import("../arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const io = std.testing.io;
    const a = std.testing.allocator;
    const gib: u64 = 1 << 30;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try @import("../billing/fixtures_test.zig").LoadBillFixtures.init();
    defer f.deinit();
    const Hook = struct {
        fn bill(config: *const ModelConfig, _: u64) ?services_mod.LoadServingBill {
            return .{ .requested_context = 0, .needed = if (config.dflash.loaded) 9 * (1 << 30) else 8 * (1 << 30), .max_context = 0, .kv_bits = 8, .chunk = 0 };
        }
    };
    var cfg = f.qwen;
    cfg.hidden_size = 64;
    try testing.expectEqual(8 * gib, coldServingBillBytes(io, a, &cfg, "", Hook.bill));

    try tmp.dir.createDirPath(io, "drafter");
    var dd = try tmp.dir.openDir(io, "drafter", .{});
    defer dd.close(io);
    var path_buf: [512]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const drafter = try std.fmt.allocPrint(a, "{s}/drafter", .{root});
    defer a.free(drafter);
    try dflash_mod.TinyFix.writeAssistant2(io, dd, drafter, mlx.gpuStream());
    // The stamp refuses a full-attention layer; the fixture's config ships one.
    const sliding = try std.mem.replaceOwned(u8, a, dflash_mod.TinyFix.ASSISTANT2_CONFIG, "\"full_attention\"", "\"sliding_attention\"");
    defer a.free(sliding);
    try dd.writeFile(io, .{ .sub_path = "config.json", .data = sliding });
    try testing.expectEqual(9 * gib, coldServingBillBytes(io, a, &cfg, drafter, Hook.bill));
    try testing.expect(!cfg.dflash.loaded);
}

test "every real streamed pack and source on this box plans a streamed load" {
    const t = std.testing;
    // A box with none of the packs proves nothing: the test skips, never passes.
    var planned: usize = 0;
    const Case = struct { name: []const u8, layout: expert_plan.quant.Layout, tower: u64 };
    for ([_]Case{
        .{ .name = "Qwen3.8-Flash-Next-Sushi-2.6bpw", .layout = .exl3_k4, .tower = 597_327_776 },
        .{ .name = "Qwen3.8-Flash-Next-Sushi-4bpw", .layout = .exl3_k4, .tower = 597_327_776 },
        .{ .name = "Qwen/Qwen3.8-Flash-Next", .layout = .bf16_fused, .tower = 597_327_776 },
        .{ .name = "MiMo-V2.6-Flash-Sushi-2.3bpw", .layout = .exl3_k4, .tower = 1_457_188_864 },
        .{ .name = "GLM-5.3-Flash-Sushi-2.3bpw", .layout = .exl3_k4, .tower = 493_389_824 },
        .{ .name = "GLM-5.3-Flash-Sushi-2.5bpw", .layout = .exl3_k4, .tower = 493_389_824 },
        .{ .name = "GLM-5.3-Flash-BF16", .layout = .bf16_individual, .tower = 1_127_254_016 },
        .{ .name = "GLM-5.3-Flash-FP8", .layout = .fp8_individual, .tower = 1_127_254_016 },
    }) |case| {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try @import("../test_models.zig").packPath(&path_buf, case.name);
        var config = model_parse.parseConfig(t.io, t.allocator, path) catch continue;
        defer config.deinit(t.allocator);
        planned += 1;
        const plan = try planExpertStreaming(t.io, t.allocator, &config, path, 60 << 30, false);
        try t.expectEqual(case.layout, plan.layout);
        try t.expect(plan.cache.slots_per_layer > 1);
        try t.expect(plan.split.trunk > 0 and plan.split.trunk < 40 << 30);
        try t.expectEqual(@as(u64, 0), plan.split.vision);
        try t.expectEqual(case.tower, plan.vision.tower_bytes);
        const seen = try planExpertStreaming(t.io, t.allocator, &config, path, 60 << 30, true);
        try t.expectEqual(case.tower, seen.split.vision);
        try t.expectEqual(plan.split.trunk, seen.split.trunk);
        try t.expectEqual(seen.vision.slots_with.?, seen.cache.slots_per_layer);
        try t.expect(seen.cache.slots_per_layer <= plan.cache.slots_per_layer);
    }
    if (planned == 0) return error.SkipZigTest;
}

test "planExpertStreamingWith takes a resident drafter out of the expert cache" {
    const t = testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("../test_models.zig").packPath(&path_buf, "Qwen3.8-Flash-Next-Sushi-2.6bpw");
    var config = model_parse.parseConfig(t.io, t.allocator, path) catch return error.SkipZigTest;
    defer config.deinit(t.allocator);
    const drafter: u64 = 2 << 30;
    const without = try planExpertStreamingWith(t.io, t.allocator, &config, path, 32 << 30, false, 0);
    const with = try planExpertStreamingWith(t.io, t.allocator, &config, path, 32 << 30, false, drafter);
    try t.expectEqual(without.split.trunk + drafter, with.split.trunk);
    try t.expect(with.cache.slots_per_layer < without.cache.slots_per_layer);
    try t.expect(without.cache.cache_bytes - with.cache.cache_bytes >= drafter - drafter / 8);
}

test "max_concurrent resolves where the streaming plan decides residency: a resident Hy4 load joins up to its rows, not one request at a time (HY4_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.has_vision = false;
    const saved = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved;
    server_state.max_concurrent_flag = 8;
    settings.applyModelSettings(&config, .{});
    const budget: u64 = 64 << 30;
    const plan = try planExpertStreamingWith(io, a, &config, dir, budget, false, 0);
    streaming_budget_mod.applyStreamingPlan(&config, plan, budget);
    try testing.expect(config.expert_resident);
    const rows: u32 = @intCast(arch_sched.rowCap(&config) orelse return error.SkipZigTest);
    try testing.expectEqual(@min(@as(u32, 8), rows), config.max_concurrent);
}

test "StreamingGeometry: budget bisection & solveMemoryBudgetForPack run in-memory with zero shard re-opens and bit-identical results" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload_len: usize) !void {
            const buf = try a.alloc(u8, 8 + hdr.len + payload_len);
            defer a.free(buf);
            @memset(buf, 0);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;

    const trunk_hdr =
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[0,1048576]},
        \\"model.language_model.norm.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[1048576,2097152]}}
    ;
    try writeShard(tmp.dir, "trunk.safetensors", trunk_hdr, 2097152);

    const exp_hdr =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[0,32768]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[32768,49152]},
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[49152,81920]},
        \\"model.language_model.layers.1.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[81920,98304]}}
    ;
    try writeShard(tmp.dir, "experts.safetensors", exp_hdr, 98304);

    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.language_model.embed_tokens.weight":"trunk.safetensors",
        \\"model.language_model.norm.weight":"trunk.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.down_proj":"experts.safetensors"
        \\}}
        ,
    });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..plen];

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .hidden_size = 64,
        .moe_intermediate_size = 32,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .vocab_size = 512,
    };

    const opens0 = catalog_mod.open_count.load(.monotonic);
    const parses0 = catalog_mod.shard_parse_count.load(.monotonic);
    var cat = try CheckpointCatalog.open(a, io, root);
    defer cat.deinit();
    try testing.expectEqual(opens0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0 + 2, catalog_mod.shard_parse_count.load(.monotonic));

    const geom = try computeStreamingGeometry(io, a, &cat, &cfg);
    try testing.expectEqual(opens0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0 + 2, catalog_mod.shard_parse_count.load(.monotonic));

    const opens_before_bisect = catalog_mod.open_count.load(.monotonic);
    const parses_before_bisect = catalog_mod.shard_parse_count.load(.monotonic);

    const planner_fast = BudgetPlanner{
        .io = io,
        .allocator = a,
        .config = &cfg,
        .model_dir = root,
        .vision = false,
        .assistant = 0,
        .beside = 0,
        .mtp_on = false,
        .geom = &geom,
    };
    const top_budget: u64 = 64 << 30;
    const need_16 = planner_fast.needAt(16 << 30).?;
    const fits_fast = streaming_budget_mod.streamedBudgetThatFits(top_budget, need_16, planner_fast);
    const floor_plan = streaming_budget_mod.PreparedPlanFloor{
        .config = &cfg,
        .geom = geom,
        .vision = false,
        .assistant = 0,
    };
    const floor_fast = bills_refusal.smallestBudgetGb(0, bills_refusal.FloorPlanner.from(streaming_budget_mod.PreparedPlanFloor, &floor_plan));
    const plan_fast = try streaming_budget_mod.planFromGeometry(&geom, &cfg, 16 << 30, false, 0, false);

    const pack_from_geom = streaming_budget_mod.packFromGeometry(&geom, &cfg, 0);
    const solved_mem = try streaming_budget_mod.solveMemoryBudgetForPack(&pack_from_geom, 16 << 30, false, 0, false);
    try testing.expect(solved_mem == .fits);
    const mem_readings: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 16 << 30, .total_ram = 64 << 30 },
        .free = 16 << 30,
    };
    const mem_fits_tenths = streaming_budget_mod.memoryBudgetThatFits(320, &pack_from_geom, false, 0, false, mem_readings);
    try testing.expect(mem_fits_tenths > 0);

    try testing.expectEqual(opens_before_bisect, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses_before_bisect, catalog_mod.shard_parse_count.load(.monotonic));
    try testing.expect(fits_fast > 0);
    try testing.expect(floor_fast != null);

    const planner_unprepared = BudgetPlanner{
        .io = io,
        .allocator = a,
        .config = &cfg,
        .model_dir = root,
        .vision = false,
        .assistant = 0,
        .beside = 0,
        .mtp_on = false,
    };
    const opens_u0 = catalog_mod.open_count.load(.monotonic);
    const parses_u0 = catalog_mod.shard_parse_count.load(.monotonic);
    const fits_unprepared = streaming_budget_mod.streamedBudgetThatFits(top_budget, need_16, planner_unprepared);
    try testing.expectEqual(opens_u0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses_u0 + 2, catalog_mod.shard_parse_count.load(.monotonic));
    try testing.expectEqual(fits_fast, fits_unprepared);

    const plan_direct = try planExpertStreamingWith(io, a, &cfg, root, 16 << 30, false, 0);
    try testing.expectEqualDeep(plan_direct, plan_fast);
    const pack_direct = try inspectStreamingPack(io, a, &cfg, root, 0);
    try testing.expectEqualDeep(pack_direct, pack_from_geom);
}

test "resolveBudgetChecked and resolveStreamingBudgetPlan: shared conflict, KLD MTP refusal, and single-pass catalog reuse" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;

    {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        cfg.overrides.budget_settings_conflict = true;
        var rbuf: [640]u8 = undefined;
        var rlen: usize = 0;
        try expectError(error.ConflictingBudgetSettings, streaming_budget_mod.resolveBudgetChecked(&cfg, 0, 0, &rbuf, &rlen));
        try testing.expectEqualStrings(streaming_budget_mod.budget_settings_conflict_msg, rbuf[0..rlen]);
    }

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload_len: usize) !void {
            const buf = try a.alloc(u8, 8 + hdr.len + payload_len);
            defer a.free(buf);
            @memset(buf, 0);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;
    try writeShard(tmp.dir, "trunk.safetensors",
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[0,1048576]},
        \\"model.language_model.norm.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[1048576,2097152]}}
    , 2097152);
    try writeShard(tmp.dir, "experts.safetensors",
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[0,32768]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[32768,49152]},
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[49152,81920]},
        \\"model.language_model.layers.1.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[81920,98304]}}
    , 98304);
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.language_model.embed_tokens.weight":"trunk.safetensors",
        \\"model.language_model.norm.weight":"trunk.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.down_proj":"experts.safetensors"
        \\}}
        ,
    });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const base_cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .hidden_size = 64,
        .moe_intermediate_size = 32,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .vocab_size = 512,
    };

    var cat_scope: settings.LoadCatalogScope = .{};
    cat_scope.enter(io, a, root, &base_cfg, null);
    defer cat_scope.deinit();
    try testing.expect(cat_scope.active != null);
    const opens0 = catalog_mod.open_count.load(.monotonic);
    const parses0 = catalog_mod.shard_parse_count.load(.monotonic);

    {
        var cfg = base_cfg;
        defer cfg.deinit(a);
        const checked = try streaming_budget_mod.resolveBudgetChecked(&cfg, 160, 0, null, null);
        try testing.expect(checked.streamed);
        var settle: bills_machine.SettleBudget = .{};
        try expectError(error.ExpertStreamingMtpUnsupported, resolveStreamingBudgetPlan(io, a, .{
            .profile = .kld,
            .model_dir = root,
            .config = &cfg,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .mtp_flag = true,
            .settle_budget = &settle,
        }));
    }

    {
        var cfg_kld = base_cfg;
        defer cfg_kld.deinit(a);
        const checked = try streaming_budget_mod.resolveBudgetChecked(&cfg_kld, 160, 0, null, null);
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .kld,
            .model_dir = root,
            .config = &cfg_kld,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .settle_budget = &settle,
        });
        try testing.expect(cfg_kld.expert_streaming);
        try testing.expectEqual(@as(u32, 160), cfg_kld.expert_memory_budget_tenths);
        try testing.expect(rs.expert_source_assigned);
        try testing.expectEqualStrings(root, cfg_kld.expert_source_dir.?);
    }
    {
        var cfg_serve = base_cfg;
        defer cfg_serve.deinit(a);
        const checked = try streaming_budget_mod.resolveBudgetChecked(&cfg_serve, 0, 16 << 30, null, null);
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .serve,
            .model_dir = root,
            .config = &cfg_serve,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .settle_budget = &settle,
        });
        try testing.expect(cfg_serve.expert_streaming);
        try testing.expect(rs.resident_bytes > 0);
        try testing.expect(rs.expert_source_assigned);
    }
    try testing.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));
}

fn syntheticQwenPackForSolverTest(io: std.Io, allocator: std.mem.Allocator, on_cooler: bool, with_all_bytes: bool, vision_bytes: u64) !streaming_budget_mod.StreamingPack {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_parse.parseConfig(io, allocator, root);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cooler_side.forTest(&cfg, on_cooler);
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

// Stays in the MLX/load tier because the legacy MLX arm (`on_cooler = false`) exercises
// unpinned `bills_mlx.expertStreamingServingBytes` -> `computeMemoryContext` live GPU readings.
test "solveMemoryBudgetForPack: zero gap between planner and all three checks across Cooler and legacy MLX, ctx-size, resident cap, and minimum floor" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    for ([_]bool{ true, false }) |on_cooler| {
        var pack = try syntheticQwenPackForSolverTest(io, a, on_cooler, true, 600 * 1024 * 1024);
        defer pack.streamed.deinit(a);
        try testing.expectEqual(on_cooler, bills_ledger.ledgerArch(&pack.streamed));

        const tiny = try streaming_budget_mod.solveMemoryBudgetForPack(&pack, 10 * GiB, false, 0, false);
        const min_tenths = switch (tiny) {
            .too_small => |ts| ts.min_tenths,
            .fits => return error.TestExpectedTooSmall,
        };
        try testing.expect(min_tenths > 100 and min_tenths < bills_refusal.memory_budget_max_tenths);
        if (min_tenths > 1) {
            const just_below = try streaming_budget_mod.solveMemoryBudgetForPack(&pack, streaming_budget_mod.memoryBudgetTenthsToBytes(min_tenths - 1), false, 0, false);
            try testing.expect(just_below == .too_small);
        }
        const at_min = try streaming_budget_mod.solveMemoryBudgetForPack(&pack, streaming_budget_mod.memoryBudgetTenthsToBytes(min_tenths), false, 0, false);
        try testing.expect(at_min == .fits);

        const Ctx = struct {
            pack: *const @TypeOf(pack),
            tenths: u32,
            at_min: @TypeOf(at_min),
            at_min_tenths: u32,
            on_cooler: bool,
            solved_ev: ?@TypeOf(at_min.fits) = null,
            err: ?anyerror = null,
        };
        var ctxs: [5]Ctx = undefined;
        var threads: [4]std.Thread = undefined;
        var spawned: usize = 0;
        const tenths_list = [_]u32{ min_tenths, min_tenths + 25, min_tenths + 100, min_tenths + 300, 1200 };
        for (tenths_list, 0..) |tenths, i| {
            ctxs[i] = .{ .pack = &pack, .tenths = tenths, .at_min = at_min, .at_min_tenths = min_tenths, .on_cooler = on_cooler };
        }
        const runTenthsCheck = struct {
            fn run(ctx: *Ctx) void {
                const B = streaming_budget_mod.memoryBudgetTenthsToBytes(ctx.tenths);
                const solved = if (ctx.tenths == ctx.at_min_tenths) ctx.at_min else streaming_budget_mod.solveMemoryBudgetForPack(ctx.pack, B, false, 0, false) catch |e| {
                    ctx.err = e;
                    return;
                };
                const ev = switch (solved) {
                    .fits => |e| e,
                    .too_small => {
                        ctx.err = error.TestExpectedFits;
                        return;
                    },
                };
                ctx.solved_ev = ev;
                testing.expect(ev.breakdown.total_need_bytes <= B) catch |e| {
                    ctx.err = e;
                    return;
                };
                const dearest = @max(ev.breakdown.budget_need_bytes, @max(ev.breakdown.fit_need_bytes, ev.breakdown.preflight_need_bytes));
                const off_ledger_delta: u64 = if (!ctx.on_cooler and ev.config.expert_streaming and ev.breakdown.reserved_chunk > 0) blk: {
                    var bbuf: [256]u8 = undefined;
                    const billed_base: u32 = switch (bills_ledger.prefillChunkBounds(&bbuf, &ev.config)) {
                        .bounds => |b| bills_ledger.perRequestFloorWidth(&ev.config) orelse (if (b.max_given) b.max else b.min),
                        .refused => bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
                    };
                    if (ev.breakdown.reserved_chunk <= billed_base) break :blk 0;
                    const kv = bills_policy.defaultKvBits(&ev.config);
                    break :blk bills_mlx.warmChunkPeakBytes(&ev.config, kv, ev.breakdown.reserved_chunk) -| bills_mlx.warmChunkPeakBytes(&ev.config, kv, billed_base);
                } else 0;
                testing.expectEqual(dearest +| ev.breakdown.cooler_bytes +| off_ledger_delta, ev.breakdown.total_need_bytes) catch |e| {
                    ctx.err = e;
                    return;
                };
                if (ctx.on_cooler) {
                    testing.expect(ev.breakdown.cooler_bytes >= bills_machine.billMarginBytes()) catch |e| {
                        ctx.err = e;
                        return;
                    };
                } else {
                    testing.expectEqual(@as(u64, 0), ev.breakdown.cooler_bytes) catch |e| {
                        ctx.err = e;
                        return;
                    };
                }
                testing.expect(ev.breakdown.budget_need_bytes <= B) catch |e| {
                    ctx.err = e;
                    return;
                };
                testing.expect(ev.breakdown.fit_need_bytes <= B) catch |e| {
                    ctx.err = e;
                    return;
                };
                testing.expect(ev.breakdown.preflight_need_bytes <= B) catch |e| {
                    ctx.err = e;
                    return;
                };

                const readings: bills_machine.FitReadings = .{
                    .ceiling = .{ .working_set = B, .total_ram = 256 * GiB },
                    .free = B,
                    .active = 0,
                    .cache = 0,
                };
                testing.expect(streaming_budget_mod.expertCacheRefusal(&ev.config, ev.resident, readings) == null) catch |e| {
                    ctx.err = e;
                    return;
                };
                const req = bills_mlx.loadRequirementBytes(&ev.config, ev.resident, false, 0);
                testing.expect(!bills_machine.memInsufficientForLoad(ev.resident, B, req)) catch |e| {
                    ctx.err = e;
                    return;
                };

                if (!ev.breakdown.resident) {
                    const per_slot = @as(u64, @intCast(ctx.pack.streamed.expertLayerCount())) * ctx.pack.per_expert;
                    if (streaming_budget_mod.evaluateWeightsBudget(ctx.pack, ev.breakdown.weights_budget_bytes + per_slot, false, 0, false)) |next_ev| {
                        testing.expect(next_ev.breakdown.total_need_bytes > B) catch |e| {
                            ctx.err = e;
                            return;
                        };
                    }
                }
            }
        }.run;
        for (0..4) |i| {
            threads[spawned] = std.Thread.spawn(.{}, runTenthsCheck, .{&ctxs[i]}) catch {
                runTenthsCheck(&ctxs[i]);
                continue;
            };
            spawned += 1;
        }
        runTenthsCheck(&ctxs[4]);
        for (threads[0..spawned]) |t| t.join();
        for (ctxs) |ctx| {
            if (ctx.err) |e| return e;
        }

        const huge = try streaming_budget_mod.solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false);
        const res_ev = switch (huge) {
            .fits => |e| e,
            .too_small => return error.TestExpectedFits,
        };
        try testing.expect(res_ev.breakdown.resident);
        try testing.expectEqual(@as(u64, 0), res_ev.plan.resolved.ledger.?.workspace_bytes);
        try testing.expectEqual(@as(u64, 0), res_ev.plan.resolved.ledger.?.bounce_bytes);
        try testing.expect(res_ev.breakdown.weights_budget_bytes < 120 * GiB);

        const B_mid = streaming_budget_mod.memoryBudgetTenthsToBytes(min_tenths + 100);
        const auto_ev = ctxs[2].solved_ev orelse return error.TestExpectedFits;
        var ctx_pack = pack;
        ctx_pack.streamed.overrides.ctx = 262_144;
        const ctx_ev = (try streaming_budget_mod.solveMemoryBudgetForPack(&ctx_pack, B_mid, false, 0, false)).fits;
        try testing.expect(ctx_ev.breakdown.serving_bytes > auto_ev.breakdown.serving_bytes);
        try testing.expect(ctx_ev.breakdown.slots_per_layer < auto_ev.breakdown.slots_per_layer);
        try testing.expect(ctx_ev.breakdown.total_need_bytes <= B_mid);
        const readings_mid: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = B_mid, .total_ram = 256 * GiB },
            .free = B_mid,
        };
        try testing.expect(streaming_budget_mod.expertCacheRefusal(&ctx_ev.config, ctx_ev.resident, readings_mid) == null);
        try testing.expect(!bills_machine.memInsufficientForLoad(ctx_ev.resident, B_mid, bills_mlx.loadRequirementBytes(&ctx_ev.config, ctx_ev.resident, false, 0)));

        const at_text_min = streaming_budget_mod.memoryBudgetTenthsToBytes(min_tenths);
        const with_vis = try streaming_budget_mod.solveMemoryBudgetForPack(&pack, at_text_min, true, 0, false);
        switch (with_vis) {
            .too_small => |ts| try testing.expect(ts.below_vision),
            .fits => return error.TestExpectedTooSmall,
        }

        const tight_tenths = min_tenths + 30;
        const tight_B = streaming_budget_mod.memoryBudgetTenthsToBytes(tight_tenths);
        const tight_readings: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = tight_B, .total_ram = 256 * GiB },
            .free = tight_B,
        };
        const fits_t = streaming_budget_mod.memoryBudgetThatFits(tight_tenths + 50, &pack, false, 0, false, tight_readings);
        // Discrete expert-slot quantization can make `tight_tenths + 1` solve to the exact same slot
        // count whose `total_need_bytes <= tight_B`; verify `fits_t >= tight_tenths` and strict maximality.
        try testing.expect(fits_t >= tight_tenths);
        const fits_ev = (try streaming_budget_mod.solveMemoryBudgetForPack(&pack, streaming_budget_mod.memoryBudgetTenthsToBytes(fits_t), false, 0, false)).fits;
        try testing.expect(fits_ev.breakdown.total_need_bytes <= tight_B);
        try testing.expect(streaming_budget_mod.expertCacheRefusal(&fits_ev.config, fits_ev.resident, tight_readings) == null);
        try testing.expect(!bills_machine.memInsufficientForLoad(fits_ev.resident, tight_B, bills_mlx.loadRequirementBytes(&fits_ev.config, fits_ev.resident, false, 0)));
        if (streaming_budget_mod.solveMemoryBudgetForPack(&pack, streaming_budget_mod.memoryBudgetTenthsToBytes(fits_t + 1), false, 0, false) catch null) |next_solved| {
            if (next_solved == .fits) {
                const ne = next_solved.fits;
                const next_ok = ne.breakdown.total_need_bytes <= tight_B and
                    streaming_budget_mod.expertCacheRefusal(&ne.config, ne.resident, tight_readings) == null and
                    !bills_machine.memInsufficientForLoad(ne.resident, tight_B, bills_mlx.loadRequirementBytes(&ne.config, ne.resident, false, 0));
                try testing.expect(!next_ok);
            }
        }

        var line_buf: [512]u8 = undefined;
        const line = streaming_budget_mod.memoryBudgetBreakdownLine(&line_buf, min_tenths + 100, auto_ev.plan, auto_ev.breakdown);
        try testing.expect(std.mem.indexOf(u8, line, "[expert-stream] memory budget") != null);
        try testing.expect(std.mem.indexOf(u8, line, "serving/KV/arena") != null);
        try testing.expect(std.mem.indexOf(u8, line, "slots/layer") != null);
    }
}

test "solveMemoryBudgetForPack: unpinned resident pack stays resident inside tight total budget while pinned ctx_size keeps full-context pricing" {
    try test_note.needArchs(&.{"qwen4"});
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    for ([_]bool{ true, false }) |on_cooler| {
        var pack = try syntheticQwenPackForSolverTest(io, a, on_cooler, true, 0);
        defer pack.streamed.deinit(a);
        const layers: u64 = pack.streamed.expertLayerCount();
        const experts: u64 = pack.streamed.keptExperts();
        pack.per_expert = 1_450_000;
        pack.streamed.expert_shape.all_bytes = layers * experts * pack.per_expert;

        const unpinned_roomy = (try streaming_budget_mod.solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(unpinned_roomy.breakdown.resident);

        var setting_pack = pack;
        setting_pack.streamed.overrides.ctx = 262_144;
        const setting_res = (try streaming_budget_mod.solveMemoryBudgetForPack(&setting_pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(setting_res.breakdown.resident);
        try testing.expect(setting_res.breakdown.serving_bytes > unpinned_roomy.breakdown.serving_bytes);
        try testing.expect(setting_res.breakdown.total_need_bytes > unpinned_roomy.breakdown.total_need_bytes + 512 * MiB);

        const tight_B: u64 = unpinned_roomy.breakdown.total_need_bytes + 512 * MiB;
        const tight_tenths = streaming_budget_mod.bytesToMemoryBudgetTenthsCeil(tight_B);

        const unpinned = (try streaming_budget_mod.solveMemoryBudgetForPack(&pack, tight_B, false, 0, false)).fits;
        try testing.expect(unpinned.breakdown.resident);
        try testing.expectEqual(@as(u64, 0), unpinned.plan.resolved.ledger.?.workspace_bytes);
        try testing.expectEqual(@as(u64, 0), unpinned.plan.resolved.ledger.?.bounce_bytes);
        try testing.expect(unpinned.breakdown.total_need_bytes <= tight_B);

        const tight_readings: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = tight_B, .total_ram = 256 * GiB },
            .free = tight_B,
        };
        try testing.expect(streaming_budget_mod.expertCacheRefusal(&unpinned.config, unpinned.resident, tight_readings) == null);
        try testing.expect(!bills_machine.memInsufficientForLoad(unpinned.resident, tight_B, bills_mlx.loadRequirementBytes(&unpinned.config, unpinned.resident, false, 0)));
        var td_buf: [256]u8 = undefined;
        if (on_cooler) {
            const td = streaming_budget_mod.residentContextTradeDownLine(&td_buf, tight_tenths, tight_B, unpinned);
            try testing.expect(td != null);
            try testing.expect(std.mem.indexOf(u8, td.?, "trades down context") != null);
        }
        try testing.expect(streaming_budget_mod.residentContextTradeDownLine(&td_buf, 1200, 120 * GiB, unpinned_roomy) == null);

        const setting_tight = (try streaming_budget_mod.solveMemoryBudgetForPack(&setting_pack, tight_B, false, 0, false)).fits;
        try testing.expect(!setting_tight.breakdown.resident);

        var pinned_pack = pack;
        pinned_pack.streamed.pinned_context = 262_144;
        const pinned_res = (try streaming_budget_mod.solveMemoryBudgetForPack(&pinned_pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(pinned_res.breakdown.resident);
        try testing.expectEqual(setting_res.breakdown.serving_bytes, pinned_res.breakdown.serving_bytes);
        const pinned_tight = (try streaming_budget_mod.solveMemoryBudgetForPack(&pinned_pack, tight_B, false, 0, false)).fits;
        try testing.expect(!pinned_tight.breakdown.resident);

        const saved_ctx = server_state.server_config.max_context_size;
        server_state.server_config.max_context_size = 262_144;
        defer server_state.server_config.max_context_size = saved_ctx;
        const flag_res = (try streaming_budget_mod.solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(flag_res.breakdown.resident);
        try testing.expectEqual(setting_res.breakdown.serving_bytes, flag_res.breakdown.serving_bytes);
        const flag_tight = (try streaming_budget_mod.solveMemoryBudgetForPack(&pack, tight_B, false, 0, false)).fits;
        try testing.expect(!flag_tight.breakdown.resident);
    }
}

test "LoadDrafterDir: Flash-Next loads a drafter only when --drafter names it, every other model also finds the pack's own" {
    try test_note.needArchs(&.{ "qwen4", "glm5" });
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = path_buf[0..root_len];
    try tmp.dir.createDirPath(io, "dflash2");
    var beside = try tmp.dir.openDir(io, "dflash2", .{});
    defer beside.close(io);
    try beside.writeFile(io, .{ .sub_path = "config.json", .data = "{\"architectures\":[\"DFlash2DraftModel\"],\"dflash_config\":{\"block_size\":8,\"mask_token_id\":7,\"target_layer_ids\":[1,3]}}" });
    const qwen = ModelConfig{ .model_type = "qwen4_exp" };
    const other = ModelConfig{ .model_type = "not_a_served_arch" };
    const beside_qwen = LoadDrafterDir.resolve(io, a, &qwen, false, "", model_dir);
    defer beside_qwen.deinit(a);
    try testing.expectEqualStrings("", beside_qwen.dir);
    const beside_other = LoadDrafterDir.resolve(io, a, &other, false, "", model_dir);
    defer beside_other.deinit(a);
    try testing.expect(std.mem.endsWith(u8, beside_other.dir, "/dflash2"));
    const named = LoadDrafterDir.resolve(io, a, &qwen, false, "/elsewhere/drafter", model_dir);
    try testing.expectEqualStrings("/elsewhere/drafter", named.dir);
    const refused = LoadDrafterDir.resolve(io, a, &qwen, true, "/elsewhere/drafter", model_dir);
    try testing.expectEqualStrings("", refused.dir);
}

test "dflashRequestTerms saturates extreme geometry without integer overflow" {
    var layers = [_]u32{ 1, 3 };
    var cfg = dflash_mod.DflashConfig{
        .num_hidden_layers = std.math.maxInt(u32),
        .num_attention_heads = 1,
        .num_key_value_heads = std.math.maxInt(u32),
        .head_dim = std.math.maxInt(u32),
        .hidden_size = std.math.maxInt(u32),
        .intermediate_size = 1,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000.0,
        .sliding_window = std.math.maxInt(u32),
        .layer_types = &.{},
        .block_size = 8,
        .mask_token_id = 0,
        .target_layer_ids = &layers,
    };
    const terms = dflashRequestTerms(&cfg);
    try testing.expectEqual(std.math.maxInt(u64), terms.window_bytes);
    try testing.expectEqual(std.math.maxInt(u64), terms.capture_bytes_per_token);
}

test "issue #483: residentColdLoadBillBytes includes drafter assistant weights on resident BF16 dflash_by_flag packs" {
    try @import("../test_note.zig").needArchs(&.{"qwen4"});
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal valid BF16 model pack (non-STQ: `quant_bits == 0`, `expert_layout == .bf16_fused`).
    const model_hdr = "{\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],\"data_offsets\":[0,8192]}}";
    const model_stored: usize = 64 * 64 * 2;
    const model_body = try a.alloc(u8, 8 + model_hdr.len + model_stored);
    defer a.free(model_body);
    @memset(model_body, 0);
    std.mem.writeInt(u64, model_body[0..8], model_hdr.len, .little);
    @memcpy(model_body[8 .. 8 + model_hdr.len], model_hdr);
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors", .data = model_body });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model/model.safetensors.index.json",
        .data = "{\"weight_map\":{\"language_model.model.embed_tokens.weight\":\"model.safetensors\"}}",
    });

    // Minimal valid DFlash2 assistant dir beside it (matching `qwen4_exp.json` `hidden_size = 2560`).
    const dr_hdr = "{\"fc.weight\":{\"dtype\":\"BF16\",\"shape\":[1024,2048],\"data_offsets\":[0,4194304]}}";
    const dr_stored: usize = 1024 * 2048 * 2;
    const dr_body = try a.alloc(u8, 8 + dr_hdr.len + dr_stored);
    defer a.free(dr_body);
    @memset(dr_body, 0);
    std.mem.writeInt(u64, dr_body[0..8], dr_hdr.len, .little);
    @memcpy(dr_body[8 .. 8 + dr_hdr.len], dr_hdr);
    try tmp.dir.createDirPath(io, "drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/model.safetensors", .data = dr_body });
    const dr_cfg =
        \\{"model_type":"qwen3","is_causal":false,
        \\ "dflash_config":{"block_size":8,"mask_token_id":1,"target_layer_ids":[1,3],
        \\   "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16},
        \\ "hidden_size":2560,"num_hidden_layers":1,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,
        \\ "intermediate_size":4096,"rms_norm_eps":1e-6,"sliding_window":2048,
        \\ "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},
        \\ "layer_types":["sliding_attention"]}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/config.json", .data = dr_cfg });

    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const model_dir = try std.fs.path.join(a, &.{ root, "model" });
    defer a.free(model_dir);
    const drafter_dir = try std.fs.path.join(a, &.{ root, "drafter" });
    defer a.free(drafter_dir);

    var cfg = try model_parse.parseConfigFromJson(a, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(a);
    cfg.quant_bits = 0;
    cfg.expert_layout = .bf16_fused;
    cfg.expert_streaming = false;
    try testing.expect(!model_weights.usesSushiQuantMemoryBill(&cfg));
    try testing.expect(arch_config.fact(&cfg, "dflash_by_flag"));

    const assistant_bytes = try sushiAssistantLoadBytes(io, a, drafter_dir);
    try testing.expect(assistant_bytes > 0);
    const bill_no_drafter = try residentColdLoadBillBytes(io, a, &cfg, model_dir, false, false, true, "", null);
    const bill_with_drafter = try residentColdLoadBillBytes(io, a, &cfg, model_dir, false, false, false, drafter_dir, null);
    try testing.expect(bill_with_drafter >= bill_no_drafter + assistant_bytes);

    // Passing a `bill_fn` must receive the stamped DFlash2 config (`dflash.loaded == true`, `load_transient_bytes > 0`)
    // and add its serving `context` onto the cold-load bill.
    const StubBill = struct {
        var saw_loaded: bool = false;
        var saw_transient: u64 = 0;
        const stub_ctx: u64 = 8 << 30;
        fn bill(c: *const ModelConfig, _: u64) ?services_mod.LoadServingBill {
            saw_loaded = c.dflash.loaded;
            saw_transient = c.dflash.load_transient_bytes;
            return .{ .needed = stub_ctx, .requested_context = 4096, .max_context = 4096, .kv_bits = 8, .chunk = 512 };
        }
    };
    StubBill.saw_loaded = false;
    StubBill.saw_transient = 0;
    const bill_with_ctx = try residentColdLoadBillBytes(io, a, &cfg, model_dir, false, false, false, drafter_dir, &StubBill.bill);
    try testing.expect(StubBill.saw_loaded);
    try testing.expect(StubBill.saw_transient > 0);
    try testing.expect(bill_with_ctx > bill_with_drafter);
}

test "resolveStreamingBudgetPlan: total-memory budget stamps expert_memory_budget_tenths before packFromGeometry so extra resident bytes match runtime" {
    try test_note.needArchs(&.{"hy4flash"});
    const a = testing.allocator;
    const io = testing.io;
    const status_mod = @import("../status.zig");
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;

    const cfg_json = try std.Io.Dir.cwd().readFileAlloc(io, "src/hy4flash/fixtures/hy_v4_flash.json", a, .limited(1 << 20));
    defer a.free(cfg_json);

    // Minimal sparse BF16 fused-bank fixture (trunk + 41 routed layers of tiny 512x16x16 banks) so
    // resolveStreamingBudgetPlan exercises the full total-memory solver without large files on disk.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const trunk_bytes: u64 = 16 * mib;
    const bank_bytes: u64 = 512 * 16 * 16 * 2; // 256 KiB per bank
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    var idx: std.Io.Writer.Allocating = .init(a);
    defer idx.deinit();
    var off: u64 = 0;
    try hdr.writer.writeAll("{");
    try idx.writer.writeAll("{\"weight_map\":{");
    try hdr.writer.print("\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ trunk_bytes / 2, off, off + trunk_bytes });
    try idx.writer.writeAll("\"model.embed_tokens.weight\":\"model-00001-of-00001.safetensors\"");
    off += trunk_bytes;
    for (1..42) |l| {
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,16,16],\"data_offsets\":[{d},{d}]}}", .{ l, off, off + bank_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\"", .{l});
        off += bank_bytes;
        try hdr.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[512,16,16],\"data_offsets\":[{d},{d}]}}", .{ l, off, off + bank_bytes });
        try idx.writer.print(",\"model.layers.{d}.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"", .{l});
        off += bank_bytes;
    }
    try hdr.writer.writeAll("}");
    try idx.writer.writeAll("}}");
    {
        var f = try tmp.dir.createFile(io, "model-00001-of-00001.safetensors", .{ .truncate = true });
        defer f.close(io);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, hdr.written().len, .little);
        try f.writePositionalAll(io, &len_buf, 0);
        try f.writePositionalAll(io, hdr.written(), 8);
        try f.setLength(io, 8 + hdr.written().len + off);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.written() });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;
    status_mod.total_mem_override = 256 * gib;

    // Case 1: --memory-budget-gb 32 on a 256 GiB Mac with no overrides -> must bill 0 RowCache bytes.
    {
        var cfg = try model_parse.parseConfigFromJson(a, cfg_json);
        defer cfg.deinit(a);
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .serve,
            .model_dir = model_dir,
            .config = &cfg,
            .budget = .{ .bytes = 32 * gib, .tenths = 320, .mode = .total_memory, .origin = .flag, .setting_ignored = false },
            .mtp_flag = false,
            .load_vision = false,
            .settle_budget = &settle,
        });
        try testing.expectEqual(@as(u32, 320), cfg.expert_memory_budget_tenths);
        try testing.expectEqual(@as(u64, 0), admission.residentExtra(&cfg));
        try testing.expectEqual(rs.geom.raw_split.trunk, rs.pack.?.split.trunk);
    }

    // Case 2: model-settings memory_budget_gb=32 overridden by CLI --memory-budget-gb 192 on a 256 GiB Mac ->
    // packFromGeometry must see 1920 tenths and bill the full 802 MiB (1M rows/table + doorkeepers) matching runtime.
    {
        var cfg = try model_parse.parseConfigFromJson(a, cfg_json);
        defer cfg.deinit(a);
        cfg.overrides.memory_budget_tenths = 320;
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .serve,
            .model_dir = model_dir,
            .config = &cfg,
            .budget = .{ .bytes = 192 * gib, .tenths = 1920, .mode = .total_memory, .origin = .flag, .setting_ignored = false },
            .mtp_flag = false,
            .load_vision = false,
            .settle_budget = &settle,
        });
        try testing.expectEqual(@as(u32, 1920), cfg.expert_memory_budget_tenths);
        const expected_extra: u64 = 802 * mib + 4 * @sizeOf(@import("../engram_store.zig").RowCache);
        try testing.expectEqual(expected_extra, admission.residentExtra(&cfg));
        try testing.expectEqual(rs.geom.raw_split.trunk + expected_extra, rs.pack.?.split.trunk);
    }
}
