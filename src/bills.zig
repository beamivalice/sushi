//! Bills, admission, context and chunk math. It reads the GPU only through gpu_mem.zig, so a test that reaches no
//! live reading runs in the host tier.
const std = @import("std");
const test_note = @import("test_note.zig");
const arch_config = @import("arch/config.zig");
const settings_resolve = @import("settings_resolve.zig");
const cooler_side = @import("cooler_side.zig");
const trunk = @import("trunk.zig");
const verify_moe = @import("verify_moe.zig");
const attn_kernels = @import("attn_kernels.zig");
const fp8_block = @import("fp8_block.zig");
const sushi_exl3 = @import("sushi_exl3");
const device = sushi_exl3.device;
const model_mod = @import("model.zig");
const log = @import("log.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const disk_placement = @import("disk_placement.zig");
const scheduler_mod = @import("scheduler.zig");
const model_load = @import("model_load.zig");
const slot_admission = @import("slot_admission.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const metrics = @import("status.zig");
const mtp_plan = @import("mtp_plan.zig");
const prefill_plan = @import("prefill_plan.zig");
const testing = std.testing;
const expert_stream_mod = @import("expert_stream.zig");
const mtp_mod = @import("mtp.zig");
const gpu_mem = @import("gpu_mem.zig");
const ledger_mod = @import("ledger.zig");
const fixtures = @import("bills_fixtures_test.zig");
const arch_spec = @import("arch/spec.zig");
const arch_registry = @import("arch/registry.zig");
pub const launch_state = @import("server_state.zig");

/// An arch's own bill terms live in its `bill` module (`src/<arch>/<arch>_bill.zig`, declared in its `arch.zig`). Each hook
/// takes the config first and may return null; one the arch omits leaves the generic term.
fn archHook(comptime name: []const u8, comptime T: type, config: *const model_mod.ModelConfig, args: anytype) ?T {
    const claimed = arch_spec.of(config) orelse return null;
    switch (claimed) {
        inline else => |_, tag| {
            const Bill = arch_registry.Mod(tag).bill;
            if (!@hasDecl(Bill, name)) return null;
            const out = @call(.auto, @field(Bill, name), .{config} ++ args);
            return if (@typeInfo(@TypeOf(out)) == .optional) out else @as(?T, out);
        },
    }
}

/// GPU memory the built archs' own mapped tables hold outside any bill, whichever model asks.
fn pageCacheClaims() u64 {
    var total: u64 = 0;
    inline for (comptime std.enums.values(arch_registry.Tag)) |tag| {
        const Bill = arch_registry.Mod(tag).bill;
        if (@hasDecl(Bill, "pageCacheClaim")) total +|= Bill.pageCacheClaim();
    }
    return total;
}

/// `--mtp` process-wide, or the model's own `"mtp": true` in `model-settings.json` when unflagged.
pub fn forceMtpFor(config: *const model_mod.ModelConfig) bool {
    return mtpChoiceFor(config).forced();
}

/// Will a request that omits `enable_mtp` run the head on this model? The load-time bills
/// (`sessionBytesPerToken`) price its KV whenever it does, the request-time bill per request.
pub fn mtpHeadDefaultOn(config: *const model_mod.ModelConfig) bool {
    if (arch_config.fact(config, "no_mtp_head")) return false;
    // A loaded DFlash2 drafter outranks the head: the default round never builds its cache.
    if (config.dflash.loaded) return false;
    const choice = mtpChoiceFor(config);
    if (choice.forced()) return true;
    return choice.on and model_mod.isServedArch(config.model_type) and (!config.expert_streaming or config.stream_mtp_head);
}

/// THIS model's MTP decision and its source, the answer the load log and `/props` read.
pub fn mtpChoiceFor(config: *const model_mod.ModelConfig) model_settings.MtpChoice {
    if (launch_state.global_scheduler) |sch| return model_load.mtpChoiceFor(sch.mtp, config);
    const flag: ?bool = launch_state.configured_mtp orelse (if (launch_state.server_config.default_force_mtp) @as(?bool, true) else null);
    return model_load.mtpChoiceFor(flag, config);
}

/// THIS model's KV scheme and its source, the one answer the load log, `/props` and every bill read.
pub fn kvCacheFor(config: *const model_mod.ModelConfig) trunk.KvCacheChoice {
    if (launch_state.global_scheduler) |sch| return kvCacheForLaunch(config, sch.kv_quant);
    return kvCacheForLaunch(config, launch_state.configured_kv_quant);
}

/// `kvCacheFor` under a given launch choice. deepseek_v41 keeps its own compressed state; `--kv-quant` has nothing to quantize.
pub fn kvCacheForLaunch(config: *const model_mod.ModelConfig, flag: ?trunk.KVQuantConfig) trunk.KvCacheChoice {
    if (arch_config.fact(config, "own_kv_state")) return .{ .config = .dense, .source = .default };
    return trunk.KvCacheChoice.resolve(flag, config.overrides.kv_quant);
}

pub fn configuredKvQuantFor(config: *const model_mod.ModelConfig) trunk.KVQuantConfig {
    return kvCacheFor(config).config;
}

/// The explicit context for THIS model: `--ctx-size`, else its `model-settings.json` `ctx_size`.
/// 0 = auto. Every reader of the manual context goes through here, never `server_config.max_context_size`.
pub fn manualContext(config: *const model_mod.ModelConfig) u32 {
    return model_settings.contextPick(launch_state.server_config.max_context_size, config.overrides.ctx).value;
}

/// The context a load plans its forwards to: a manual context, which caps every request, else the model's cap (auto
/// context is solved on the ledger after the plans, so it cannot bound them). A manual context narrower than the load's
/// own served warm is planned to the warm's reach at the widest chunk the ledger may fix, a verify block past it.
pub fn planReach(config: *const model_mod.ModelConfig) u32 {
    const cap = config.contextCap();
    const manual = manualContext(config);
    if (manual == 0 or manual >= cap) return cap;
    const warm = warmReach(config, if (ledgerArch(config)) arch_config.staticChunkMax(config) else 0) + @import("mtp_policy.zig").mtpVerifyDraftsMax(config) + 1;
    return @intCast(@min(cap, @max(manual, warm)));
}

/// What the hot cache was actually given for the loaded model, after `clampedPrefixCacheMem`.
/// Every post-load reserve reads it through `resolvedPrefixCacheMem()`. Atomic: written on the
/// inference thread, read from connection threads. `maxInt(u64)` is the unresolved sentinel,
/// not 0 (`--prefix-cache-mem 0` under SSD-first publishes a real zero).
const HOT_CACHE_MEM_UNRESOLVED: u64 = std.math.maxInt(u64);

var hot_cache_mem_resolved = std.atomic.Value(u64).init(HOT_CACHE_MEM_UNRESOLVED);

/// The hot-cache byte budget every post-load reserve must bill: the clamp's answer once loaded, the raw ask before.
pub fn resolvedPrefixCacheMem() u64 {
    if (launch_state.prefix_cache_capacity == 0 or !launch_state.prefix_cache_ram_enabled) return 0;
    const v = hot_cache_mem_resolved.load(.monotonic);
    return if (v != HOT_CACHE_MEM_UNRESOLVED) v else launch_state.prefix_cache_mem_bytes;
}

/// Publish the clamp's answer (inference thread, end of a load); `clearResolvedPrefixCacheMem`
/// resets it on unload so the next model does not inherit this one's budget.
pub fn publishResolvedPrefixCacheMem(v: u64) void {
    hot_cache_mem_resolved.store(v, .monotonic);
}

pub fn clearResolvedPrefixCacheMem() void {
    hot_cache_mem_resolved.store(HOT_CACHE_MEM_UNRESOLVED, .monotonic);
}

pub const DiskAsk = @import("scheduler/services.zig").DiskAsk;

/// The ask as of now. `POST /v1/settings` changes it from a connection thread while loads and bills read it, so
/// every read after boot comes through here.
pub fn diskAsk() DiskAsk {
    const source = @atomicLoad(settings_resolve.Source, &launch_state.prefix_cache_disk_source, .acquire);
    return .{ .bytes = @atomicLoad(u64, &launch_state.prefix_cache_disk_bytes, .monotonic), .source = source };
}

/// Does THIS model run with an SSD tier? The launch asked for one and its load did not decline it
/// (`ModelConfig.prefix_cache_disk_declined`); every bill, budget and checkpoint policy reads this.
pub fn diskTierOn(config: *const model_mod.ModelConfig) bool {
    return diskAsk().bytes > 0 and !config.prefix_cache_disk_declined;
}

/// The most one held restore point's file takes on a load whose tier holds its points off the grid in RAM: the
/// recurrent state of every linear layer, the n-gram layer's convolution window, the newest point's QSA leftover,
/// each layer's token history (`l{d}.ple`, nine u32) and the file's headers.
pub fn heldPointBytes(config: *const model_mod.ModelConfig) u64 {
    const layers: u64 = config.num_hidden_layers;
    const ple_window: u64 = if (config.ple_layer_idx >= 0)
        (@as(u64, config.ple_conv_kernel) -| 1) *| config.ngram_size *| config.hc_count *| config.hidden_size *| 2
    else
        0;
    return config.ssmCheckpointBytes() +| ple_window +| config.qsaRingBytes() +| kv_disk_cache.FILE_OVERHEAD_BYTES +|
        layers *| (5 *| kv_disk_cache.TENSOR_OVERHEAD_BYTES +| 36);
}

/// The host RAM a load's SSD tier may hold as restore points off its grid (`DiskTier.held_cap`), fixed at load and
/// on the ledger's host line: `HELD_POINTS_PER_REQUEST` points of the pack's own size for every request the load
/// serves at once, so one conversation's points never push another's out to the SSD. 0 where the arch writes its
/// points through, or the launch keeps no SSD-first tier.
pub fn heldPointsBudget(config: *const model_mod.ModelConfig) u64 {
    if (!@import("arch/prefix.zig").holdsOffGridPoints(config) or launchCheckpointStride(config) == 0) return 0;
    if (!prefix_cache_mod.ssdFirstActive(config, diskTierOn(config), launch_state.prefix_cache_ram_enabled)) return 0;
    return @as(u64, @max(1, config.max_concurrent)) *| kv_disk_cache.HELD_POINTS_PER_REQUEST *| heldPointBytes(config);
}

/// The most the held points take at any instant, the ledger's host line: the budget, and the one point a commit
/// holds beside it until the commit is in the index and the budget is fitted (`DiskTier.held_slack`, `settleHeld`).
pub fn heldPointsBill(config: *const model_mod.ModelConfig) u64 {
    const budget = heldPointsBudget(config);
    return if (budget == 0) 0 else budget +| heldPointBytes(config);
}

/// PURE: the boot line for a requested hot prefix cache that did not engage, naming the cause that applies.
pub fn hotCacheDisabledLine(buf: []u8, ram_enabled: bool, disk_on: bool, full_attention: bool) []const u8 {
    const text = if (!ram_enabled and !disk_on)
        std.fmt.bufPrint(buf, "Prefix cache: OFF, no prompt-prefix reuse (RAM retention is off and the SSD tier is off; --prefix-cache-mem <n> turns on RAM retention)", .{})
    else if (full_attention)
        std.fmt.bufPrint(buf, "Hot prefix cache: requested but the model uses full-attention-interval — disabled", .{})
    else
        std.fmt.bufPrint(buf, "Hot prefix cache: requested but disabled by scheduler", .{});
    return text catch "Hot prefix cache: disabled";
}

/// The disk bytes the SSD-tier-dependent policies read: the launch ask, or 0 for a model whose tier is off.
pub fn diskBytesFor(config: *const model_mod.ModelConfig) u64 {
    return if (diskTierOn(config)) diskAsk().bytes else 0;
}

/// SSM checkpoints feed reusable prefix tiers; zero capacity disables all reuse.
pub fn effectiveSsmCheckpointStride(stride: u32, cache_capacity: u32, ram_enabled: bool, disk_bytes: u64) u32 {
    if (cache_capacity == 0 or (!ram_enabled and disk_bytes == 0)) return 0;
    return stride;
}

/// The SSM checkpoint stride a model's prefill walks at under the launch's tiers, 0 when it takes none: the one
/// reading every bill of a checkpoint (a prefill's, a thought point's, a restore point's) asks, so a bill holds
/// checkpoints only where the walk takes them (`main` hands the load this same stride).
pub fn launchCheckpointStride(config: *const model_mod.ModelConfig) u32 {
    return effectiveSsmCheckpointStride(launch_state.ssm_checkpoint_stride, launch_state.prefix_cache_capacity, launch_state.prefix_cache_ram_enabled, diskBytesFor(config));
}

/// Percentage of the memory-derived ceiling we actually admit as context when
/// `--ctx-size` is absent.
///
/// `computeMaxSafeContext` returns the largest context that FITS right now.
/// Serving at exactly that leaves nothing for the prefix cache to grow into, a
/// second model to load beside this one, or another app to take RAM — and the
/// Metal OOM it would eventually hit is uncatchable (see the auto-context
/// gotcha). Reserve headroom instead.
pub const auto_ctx_safety_pct: u32 = 93;

/// PURE: apply the safety margin and round down to a 1024 boundary so the
/// number reads sanely in logs and client configs. Never returns 0.
///
/// Takes the MEMORY-derived ceiling only. The model's own `max_position_embeddings`
/// is applied afterwards, un-margined: when the checkpoint's max is the binding
/// constraint there is nothing to reserve memory headroom against, and shaving
/// the margin off a 131,072-token model that comfortably fits in RAM just throws
/// context away.
pub fn safeAutoContext(raw: u32) u32 {
    const scaled: u64 = (@as(u64, raw) * auto_ctx_safety_pct) / 100;
    const rounded: u64 = (scaled / 1024) * 1024;
    if (rounded == 0) return @intCast(@max(scaled, 1));
    return @intCast(rounded);
}

/// This model's auto-context: memory ceiling with headroom, then capped by what
/// the checkpoint actually supports. `contextCap` is the rope-derived window:
/// `max_position_embeddings`, or `original_max_position_embeddings × factor` for
/// a YaRN-scaled checkpoint — the same derivation vLLM applies to
/// `max_model_len`, because a position past the scaled window aliases back
/// inside the ramp rather than reading as a longer distance.
/// The context the server advertises, from the largest context memory alone allows (93%
/// margin on the memory number, checkpoint cap afterwards). Shared by the load-time session
/// bill and the boot-time sizer so the two cannot spell the relation two ways.
pub fn autoContextFrom(memory_ctx: u32, ctx_cap: u32, ctx_default: u32) u32 {
    const with_headroom = safeAutoContext(memory_ctx);
    // The default is served only where the margined memory context reaches it: the headroom stays.
    if (ctx_default > 0 and with_headroom >= ctx_default) return ctx_default;
    return if (ctx_cap > 0) @min(with_headroom, ctx_cap) else with_headroom;
}

/// An auto context below this is a memory shortfall, not a choice.
const MIN_USEFUL_AUTO_CONTEXT: u32 = 1024;

pub fn autoContextFor(config: *const model_mod.ModelConfig) u32 {
    if (billedAutoContext(config)) return billedAdvertisedContext(config, computeMemoryContext(config));
    return autoContextFrom(computeMemoryContext(config), config.contextCap(), config.defaultContext());
}

/// Freeze this model's auto-context at load time. Idempotent; a no-op (and
/// never a write) when `--ctx-size` pinned it explicitly. Returns the value
/// `getEffectiveContextLength` will report from now on.
///
/// Called once per model, at startup for the `--model` primary and right after
/// an on-demand load. The advertised context must not drift: agent CLIs read it
/// once (pi/opencode never re-read `/v1/models`) and budget their own
/// `max_tokens` against it for the rest of the session.
pub fn pinAutoContext(config: *model_mod.ModelConfig) u32 {
    // Order is load-bearing: the sizer bills THIS chunk's transient reserve and
    // the admission guard bills the same frozen value, so the width has to be
    // resolved before any context is computed from it. Pinned even under an
    // explicit `--ctx-size`, because the guard reads it on every request.
    _ = pinPrefillChunk(config);
    if (manualContext(config) > 0) return manualContext(config);
    if (config.pinned_context == 0) {
        config.pinned_context = autoContextFor(config);
        const want = config.defaultContext();
        if (want > 0 and config.pinned_context < want)
            log.warn("[context] this Mac's memory bill admits {d} tokens, below the {d} the model defaults to; serving {d}\n", .{ computeMemoryContext(config), want, config.pinned_context })
        else if (config.pinned_context < MIN_USEFUL_AUTO_CONTEXT)
            log.warn("[context] this Mac's memory bill admits only {d} tokens; serving {d}. Free GPU memory or check iogpu.wired_limit_mb\n", .{ computeMemoryContext(config), config.pinned_context });
    }
    return config.pinned_context;
}

/// The model's `max_kv_tokens` when it is what holds the context (below the model's own window, and no smaller manual or
/// memory-sized context), else 0: a context refusal names it then, since raising it is the remedy.
pub fn contextKvHold(config: *const model_mod.ModelConfig) u64 {
    if (config.max_kv_tokens == 0 or manualContext(config) > 0) return 0;
    if (config.contextWindow() <= config.max_kv_tokens) return 0;
    // Unpinned, the auto context is sized under the cap, so the cap is what holds it; a pin at the cap's own safety
    // margin (`safeAutoContext`) was sized from the cap too.
    const cap: u32 = @intCast(@min(config.max_kv_tokens, std.math.maxInt(u32)));
    const pinned = config.pinned_context;
    return if (pinned == 0 or pinned >= cap or pinned >= safeAutoContext(cap)) config.max_kv_tokens else 0;
}

pub fn getEffectiveContextLength(config: *const model_mod.ModelConfig) u32 {
    if (manualContext(config) > 0) return manualContext(config);
    if (config.pinned_context > 0) return config.pinned_context;
    // Not pinned yet (a discovery stub that was never loaded): compute from
    // current GPU memory rather than a fixed 16K cap.
    return autoContextFor(config);
}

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
pub fn physicalMemoryCeiling(working_set_limit: u64, mlx_footprint: u64, free_system: u64) u64 {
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
    const n = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidWiredMargin;
    if (n < model_settings.wired_margin_gib_min or n > model_settings.wired_margin_gib_max) return error.InvalidWiredMargin;
    return @as(u64, n) << 30;
}

pub fn parseSsdBudgetGb(raw: []const u8) error{InvalidSsdBudgetGb}!u64 {
    const gb = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidSsdBudgetGb;
    if (gb == 0 or gb > 512) return error.InvalidSsdBudgetGb;
    return std.math.mul(u64, gb, 1 << 30) catch return error.InvalidSsdBudgetGb;
}

/// Ceiling for `--memory-budget-gb` and `memory_budget_gb` in tenths of GiB (512.0 GiB).
pub const memory_budget_max_tenths: u32 = 5120;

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
    if (tenths == 0 or tenths > memory_budget_max_tenths) return error.InvalidMemoryBudgetGb;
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

/// Exact largest tenths of GiB `t` such that `memoryBudgetTenthsToBytes(t) <= bytes`.
pub fn bytesToMemoryBudgetTenthsFloor(bytes: u64) u32 {
    const num: u128 = (@as(u128, bytes) + 1) * 10 - 1;
    const t = num / (1 << 30);
    return @intCast(@min(t, std.math.maxInt(u32)));
}

/// Format tenths of GiB compactly (`46` for 460, `45.5` for 455).
pub fn formatTenthsGb(buf: []u8, tenths: u32) []const u8 {
    if (tenths % 10 == 0) return std.fmt.bufPrint(buf, "{d}", .{tenths / 10}) catch "?";
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ tenths / 10, tenths % 10 }) catch "?";
}

/// Format tenths of GiB always with 1 decimal digit (`46.0` for 460, `45.5` for 455).
pub fn formatTenthsGbDecimal(buf: []u8, tenths: u32) []const u8 {
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ tenths / 10, tenths % 10 }) catch "?";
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
    return (mb_per_buffer -| BILL_FIT_MB_PER_BUFFER) * (1 << 20) * 9 / 8;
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

/// The ceiling for a static-bill load (defaults wired margin to 0 GiB when no launch flag or saved setting overrides).
pub fn ceilingNowStatic() Ceiling {
    var c = ceilingNow();
    c.margin = launch_state.staticWiredMarginBytes();
    c.unplanned = wiredUnplannedBytes(c.margin, c.gpu_floor);
    return c;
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

/// `limits` are `vm.global_user_wire_limit` and `vm.user_wire_limit` (0 = unreadable); the lower binds.
/// Past it prefill slows down with no error. The suggestion matches a declared `iogpu.wired_limit_mb` that holds the
/// load; otherwise it is the need rounded up to 100 MB, never above `total_ram` less a floor.
pub fn userWireWarning(buf: []u8, owned_bytes: u64, limits: [2]u64, wired_limit: u64, total_ram: u64) ?[]const u8 {
    const names = [2][]const u8{ "vm.global_user_wire_limit", "vm.user_wire_limit" };
    const bind: usize = if (limits[0] == 0 or (limits[1] != 0 and limits[1] < limits[0])) 1 else 0;
    const limit = limits[bind];
    if (limit == 0) return null;
    const need = owned_bytes +| USER_WIRE_MARGIN_BYTES;
    if (need <= limit) return null;
    const u = Mem.unitOf(need, limit);
    const head = "[mem] warning: this load wires {f} but {s} is {f}: prefill will run slower. ";
    const args = .{ Mem.need(need, u), names[bind], Mem.have(limit, u) };
    // A declared GPU limit that holds the load is the user's choice: the user-wire limits come up to match it. The wired
    // bytes span every loaded model, so no one model's smaller pack is offered.
    const mb = if (wired_limit >= need) wired_limit >> 20 else wiredLimitMbThatFits(need, 0, total_ram) orelse
        return std.fmt.bufPrint(buf, head ++ "This Mac cannot wire that much: use a lower --memory-budget-gb", args) catch null;
    var cmd: [192]u8 = undefined;
    return std.fmt.bufPrint(buf, head ++ "Raise it: {s} (resets at reboot)", args ++ .{wireLimitsCommand(&cmd, mb)}) catch null;
}

fn readSysctlU64(name: [*:0]const u8) u64 {
    var v: u64 = 0;
    var len: usize = @sizeOf(u64);
    return if (sysctlbyname(name, @ptrCast(&v), &len, null, 0) == 0 and len == @sizeOf(u64)) v else 0;
}

var user_wire_warned = std.atomic.Value(bool).init(false);

/// Warns once per process, after the weights and expert slabs are mapped, when they pass the user-wire cap.
pub fn warnUserWireLimit() void {
    if (user_wire_warned.cmpxchgStrong(false, true, .monotonic, .monotonic) != null) return;
    var buf: [384]u8 = undefined;
    const limits = [2]u64{ readSysctlU64("vm.global_user_wire_limit"), readSysctlU64("vm.user_wire_limit") };
    const c = ceilingNow();
    if (userWireWarning(&buf, model_mod.ownedBytesTotal(), limits, c.declared orelse 0, c.total_ram)) |line|
        log.warn("{s}\n", .{line});
}

/// The limits a default `--ssd-budget-gb` must fit: the residency limit (the declared wired limit, else Metal's working
/// set) and the lower user-wire sysctl, each less what stays unplanned under it.
pub fn defaultBudgetLimitsFor(static_bill: bool) model_load.BudgetLimits {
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

pub fn defaultBudgetLimits() model_load.BudgetLimits {
    return defaultBudgetLimitsFor(false);
}

/// What a request at the model's default context bills beside the ssd budget with its prefill borrowed from the decoder
/// pools (`dsv41-memory`): the state, the restore points in flight and a decode block's working set.
pub fn defaultRequestBill(config: *const model_mod.ModelConfig) u64 {
    if (ledgerRequestBeforeLoad(config, config.defaultContext())) |bill| return bill;
    var probe = config.*;
    probe.expert_streaming = false;
    probe.expert_borrow_bytes = std.math.maxInt(u64) / 2;
    return prefillNeededAtChunk(&probe, config.defaultContext(), 0, 16, PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1], .{});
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
    return ceilingNow().runtime(active_mem +| @as(u64, gpu_mem.cacheBytes()), metrics.getAvailableMemBytes());
}

pub fn expertStreamingLoadFits(ceiling: u64, active_mem: u64, resident_bytes: u64, cache_bytes: u64, bounce_bytes: u64, fill_peak_bytes: u64, serving_bytes: u64) bool {
    const needed = active_mem +| resident_bytes +| cache_bytes +| bounce_bytes +| fill_peak_bytes +| serving_bytes;
    return needed <= ceiling;
}

/// Explicit or session-pinned context for a resident-budgeted load:
/// `--ctx-size`, else `model-settings.json` `ctx_size`, else `pinned_context` (D89). 0 when unpinned.
pub fn expertStreamingPinnedContext(config: *const model_mod.ModelConfig) u32 {
    const manual = manualContext(config);
    if (manual > 0) return manual;
    return config.pinned_context;
}

pub fn expertStreamingPlannedSeq(config: *const model_mod.ModelConfig) u64 {
    const manual = manualContext(config);
    if (manual > 0) return manual;
    if (config.expert_resident) {
        // Unpinned resident pack under `--memory-budget-gb`: price at one request of the narrowest chunk so
        // weights + minimal serving stay resident, letting `static_bill.seal` (`ledger.contextFor`) fix the exact
        // context the remaining room holds (preferring resident-at-smaller-context over streamed-at-full-context).
        // A session-pinned reload (`pinned_context > 0`) keeps full-context pricing so D89 is honored.
        if (config.pinned_context > 0) return config.pinned_context;
        return @min(config.contextCap(), chunkBoundsOf(config).min);
    }
    return @min(config.contextCap(), 65_536);
}

/// The KV a streamed load plans to hold: the second term of the
/// budget-vs-wired-limit admission.
pub fn expertStreamingPlannedKvBytes(config: *const model_mod.ModelConfig) u64 {
    if (ledgerRequestBeforeLoad(config, expertStreamingPlannedSeq(config))) |bill| return bill;
    const kv_bits = defaultKvBits(config);
    return sessionBytesPerToken(config, kv_bits) *| expertStreamingPlannedSeq(config) +| slotRingBytes(config, kv_bits);
}

pub fn expertStreamingServingBytes(config: *const model_mod.ModelConfig) u64 {
    const seq: u64 = expertStreamingPlannedSeq(config);
    if (ledgerRequestBeforeLoad(config, seq)) |bill| return bill;
    // A request picks its own rung against free memory, and an unpinned arch's load-time pin is memory-sized after
    // this check, so the load must only prove the ladder's floor fits — or the max a bound named.
    const b = chunkBoundsOf(config);
    const chunk: u64 = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else perRequestFloorWidth(config) orelse
        (if (b.max_given) b.max else b.min);
    // The load's own staging term already holds the decode pool.
    return prefillNeededAtChunk(config, @max(seq, chunk), 2048, defaultKvBits(config), chunk, .{}) -| config.expert_fill_peak_bytes -| config.expertPoolBytes();
}

/// What a streamed load must leave under its ceiling beside what it holds: a request's working set at the planned
/// context, the served warm's narrowest chunk (which lends no decoder pool), and an image encode.
fn expertStreamingBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    const warm = if (ledgerArch(config)) 0 else warmFloorChunkBytes(config);
    return @max(@max(expertStreamingServingBytes(config), warm), config.expert_vision_encode_bytes);
}

/// What a load on the ledger commits beside its weights and slots that is known before it loads: the bill's margin,
/// its fixed held-restore-points host line (`heldPointsBill`), and the lower bound of its arena, the forward of the
/// narrowest chunk it may fix (`warmFloorChunkBytes`, respecting `--prefill-chunk-min` since an arena only grows with
/// the chunk). The pool's kept buffers and the pipelines are known only once the load made them: the ledger, held to
/// the same budget (`static_bill.budgetWithin`), refuses a load whose measured bill is past it. 0 for a load off the ledger.
pub fn ledgerBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    return if (ledgerArch(config)) BILL_MARGIN_BYTES +| heldPointsBill(config) +| warmFloorChunkBytes(config) else 0;
}

/// What a streamed load holds beside its ssd budget: the planned KV and, under `--vision`, its largest image encode.
pub fn expertStreamingBesideBudgetBytes(config: *const model_mod.ModelConfig) u64 {
    return expertStreamingPlannedKvBytes(config) +| config.expert_vision_encode_bytes;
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
            .free = (raw.os_free +| parked_reclaim) -| held,
            .proc_free = if (raw.proc_free > 0) (raw.proc_free +| parked_reclaim) -| held else 0,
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
            const ceil_proj = proj.ceiling.runtime(proj.active +| proj.cache, proj.free);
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

    /// What every load's preflight compares its need with, whichever engine loads it: the least of the free RAM, the
    /// working set and the declared floor, each GPU bound less the active buffers.
    pub fn preflightAvailable(r: FitReadings) SushiAvailable {
        return sushiAvailable(r.free, r.proc_free, r.ceiling.working_set, r.active, r.ceiling.floor());
    }
};

pub const ExpertCacheRefusal = struct {
    err: error{ SsdBudgetExceedsWiredLimit, ExpertCacheDoesNotFit },
    refusal: LoadMemoryRefusal,
    /// What it was read against, which the budget it names is priced on.
    readings: FitReadings,
};

/// PURE: the refusal of a streamed load whose ssd budget and planned KV pass the GPU limit as a whole, or whose expert
/// cache, workspace and serving state do not fit the ceiling beside what is loaded; null when it fits.
pub fn expertCacheRefusal(config: *const model_mod.ModelConfig, resident_bytes: u64, r: FitReadings) ?ExpertCacheRefusal {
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
    const ceiling = c.runtime(r.active +| r.cache, r.free);
    if (expertStreamingConfigFits(config, ceiling, r.active, resident_bytes)) return null;
    const room = ceiling -| r.active;
    const avail: SushiAvailable = if (declared)
        .{ .bytes = room, .free = null, .declared = room }
    else
        .{ .bytes = room, .free = r.cache +| r.free, .gpu = c.working_set -| r.active };
    return .{ .err = error.ExpertCacheDoesNotFit, .refusal = .{
        .needed = expertStreamingFitNeed(config, 0, resident_bytes),
        .avail = avail,
        .wired_limit_mb = (c.declared orelse 0) >> 20,
        .wired_beside = r.active +| c.unplanned,
        .total_ram = c.total_ram,
        .check = .fit,
    }, .readings = r };
}

/// The live check a streamed load runs once its plan is applied (`model_load`'s fit resolver).
pub fn expertCacheFitForLoad(config: *const model_mod.ModelConfig, resident_bytes: u64) ?ExpertCacheRefusal {
    return expertCacheRefusal(config, resident_bytes, FitReadings.nowFor(ledgerArch(config)));
}

/// What the streamed load's fit check holds under its ceiling: `active` and the load's resident, cache, workspace,
/// bounce and the request or warm beside it.
pub fn expertStreamingFitNeed(config: *const model_mod.ModelConfig, active_mem: u64, resident_bytes: u64) u64 {
    return active_mem +| resident_bytes +| config.expert_cache_bytes +| config.expert_bounce_bytes +|
        model_load.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes) +| expertStreamingBesideLoadBytes(config);
}

pub fn expertStreamingConfigFits(config: *const model_mod.ModelConfig, ceiling: u64, active_mem: u64, resident_bytes: u64) bool {
    return expertStreamingLoadFits(
        ceiling,
        active_mem,
        resident_bytes,
        config.expert_cache_bytes,
        config.expert_bounce_bytes,
        model_load.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes),
        expertStreamingBesideLoadBytes(config),
    );
}

pub fn rowSsdBudgetGb(effective_bytes: u64, setting_gb: u32) u32 {
    if (effective_bytes > 0) return @intCast(effective_bytes >> 30);
    return setting_gb;
}

/// PURE budget math (no MLX/Metal calls — unit-testable): the largest context
/// length whose KV cache + per-token working set fits under the GPU
/// working-set ceiling, after subtracting what's already resident
/// (`active_mem` — model weights + any resident hot-cache KV) AND the hot
/// prefix cache's FULL byte budget (`hot_cache_reserve`).
///
/// Reserving the whole cache budget — not just its current residency — budgets
/// for STEADY STATE. Over an agentic session the hot cache fills to its cap, so
/// an auto-context computed against an empty cache (24k tokens on a 16 GB Mac)
/// later collides with the filled 2 GB cache plus a
/// large cold MoE prefill and the command buffer OOMs. Subtracting it up front
/// keeps the reported context stable across the session and within the ceiling
/// once the cache is full. The 0.64 factor (two ×4/5 margins) absorbs the
/// prefill compute spike that lands on top of `active_mem`.
/// PURE: the raw largest context the budget fits — no 1024 floor, no
/// `max_pos` clamp. Split out of `safeContextForBudget` because
/// `resolvePrefillChunk` compares rungs against each other and the floor makes
/// a rung that fits NOTHING look identical to one that fits 1024 tokens.
/// The 0.64 factor is the same two x4/5 margins documented below.
fn contextForBudget(working_set_limit: u64, active_mem: u64, hot_cache_reserve: u64, per_tok: u64) u64 {
    if (per_tok == 0) return 0;
    const spoken_for: u64 = active_mem +| hot_cache_reserve;
    const usable: u64 = if (working_set_limit > spoken_for) working_set_limit - spoken_for else 0;
    return ((usable * 4 / 5) * 4 / 5) / per_tok;
}

pub fn safeContextForBudget(
    working_set_limit: u64,
    active_mem: u64,
    hot_cache_reserve: u64,
    per_tok: u64,
    max_pos: u32,
) u32 {
    if (per_tok == 0) return 1024;
    const max_seq: u64 = contextForBudget(working_set_limit, active_mem, hot_cache_reserve, per_tok);
    if (max_seq < 1024) return 1024;

    var result: u32 = if (max_seq > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(max_seq);
    // Cap at model's max position embeddings.
    if (max_pos > 0) result = @min(result, max_pos);
    return result;
}

/// The process-wide KV width a request gets when it names none — the same
/// expression `checkAttentionMemory` falls back to, so the sizer and the
/// admission guard read one answer.
///
/// Through `configuredKvQuant`, so a load-time bill gets the boot's `--kv-quant`, not the dense fallback.
pub fn defaultKvBits(config: *const model_mod.ModelConfig) u64 {
    const cfg: trunk.KVQuantConfig = configuredKvQuantFor(config);
    return if (cfg.scheme == .off) 16 else cfg.bits;
}

/// The prefill working set that is NOT the KV cache: score scratch, the
/// quantized-KV dequant, and the QKV/MLP transient envelope — all bounded by
/// the prefill CHUNK, at the widest chunk any prompt on this model can run.
///
/// It is a one-off reserve, not a per-token cost. `computeMemoryContext` used
/// to bill the MLP envelope (`8 × max(hidden, ffn) × 2`) against every token of
/// CONTEXT: 272 KB/token beside a 64 KB/token KV cache, i.e.
/// 81% of the budget spent on a transient that never scales with the context
/// length, which caps a 16 GB Mac under 4k tokens whatever the weights cost.
/// The peak above steady state is flat in prompt length and tracks the chunk.
///
/// Same estimator as the admission guard with the KV term zeroed, because the
/// KV cache is exactly what the sizer is solving for.
pub fn prefillTransientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    return prefillTransientReserveAtKv(config, kv_bits, chunk, chunk);
}

/// `prefillTransientReserve` with the KV length made explicit. The load-time sizer asks at
/// `kv = chunk`; a per-chunk decision has a KV, and the attention score sheet and the QSA
/// sheet are linear in it (~0.5 GB under-billed at the default sheet, ~9 GB at 4096 MB).
pub fn prefillTransientReserveAtKv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    kv_len: u64,
) u64 {
    const seq: u64 = @max(kv_len, chunk);
    if (archHook("transientReserve", u64, config, .{ kv_bits, chunk, seq })) |reserve| return reserve;
    return prefillMemoryNeeded(
        seq,
        config.num_attention_heads,
        config.num_key_value_heads,
        0,
        config.head_dim,
        config.prefillScoreHeadDim(),
        config.hidden_size,
        prefillFfnWidth(config),
        kv_bits,
        chunk,
        config.prefillAttnKeys(seq),
        prefillStreamBytesPerToken(config),
        prefillDequantWeightBytes(config),
        .{
            .state_bytes = if (mtpHeadDefaultOn(config)) mtpHeadRingBytes(config) else 0,
            .qsa_ring_bytes = slotRingBytes(config, kv_bits),
            .dequant_scratch_bytes = kvDequantScratchBytes(config, seq, @min(chunk, seq)),
            .uplift_16ths = fittedNet16ths(config, seq),
        },
    ) + qsaMaskBytes(config, @min(chunk, @max(seq, 1)), seq) +
        slidingBandScoreBytes(config, @min(chunk, @max(seq, 1))) +
        fp8DequantScratchBytes(config, @min(chunk, @max(seq, 1))) +
        trunkDecodeScratchBytes(config, @min(chunk, @max(seq, 1))) +
        (if (config.expert_streaming) config.expert_fill_peak_bytes else 0) +
        cadenceInflightBytes(mlx_mb_per_buffer);
}

/// The composed score sheet a ringed arch's SLIDING layers build where
/// `sushi_attn_pd` does not serve their band + sink attention. Their attention
/// is a band, so one layer's sheet is `[heads, fwd, window + fwd - 1]` whatever
/// the prompt length. Billed at `MOE_PREFILL_COEXIST` layers, the same
/// coexistence the other per-layer prefill transients are billed at. Where the
/// dispatch's own predicate (`slidingPrefillFused`) holds there is no sheet, but a
/// width under the fused kernel's floor builds one: a fused width bills the widest
/// composed one, so the bill never falls as the prompt grows.
pub fn slidingBandScoreBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.swaRingTokens() == 0) return 0;
    const rows: u64 = if (trunk.slidingPrefillFused(config, fwd)) @as(u64, @intCast(trunk.FUSED256_MIN_Q_LEN)) - 1 else fwd;
    const keys: u64 = @as(u64, config.sliding_window) +| rows -| 1;
    return MOE_PREFILL_COEXIST *| @as(u64, config.num_attention_heads) *| rows *| keys *| 2;
}

/// The bf16 copy a source FP8 linear dequantizes into when a forward is wider than its GEMV.
pub fn fp8DequantScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    return archHook("fp8Scratch", u64, config, .{fwd}) orelse 0;
}

/// The f16 weight a trellis trunk linear decodes into when a forward is wide enough for MLX's GEMM
/// (`trunk_gemm.decodedServes`).
pub fn trunkDecodeScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.trunk_quant == null or fwd < @as(u64, @intCast(sushi_exl3.trunk_gemm.DECODED_MIN_ROWS))) return 0;
    if (!sushi_exl3.trunk_gemm.decodedCanServe()) return 0;
    return sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES;
}

/// The most keys a decode tick rebuilds dense, below the packed decode arms' floor; each arch whose decode kernels
/// have such a floor pins its own against it.
pub const DECODE_REBUILD_KEYS_MAX: u64 = 4095;

/// Dense bytes ONE layer's `KVCache.denseView` rebuild costs at this prompt
/// length — the quantized-KV prefill transient, which the eval cadence bounds
/// to a layer at a time. Zero unless the generic `2 · seq · kv_heads · hdim ·
/// 2` cannot say it: on a ringed arch the sliding layers rebuild a WINDOW, and
/// the layers that rebuild the sequence have their own head count and two
/// different K and V widths (mimo_v2: 4 heads of 192+128, against the generic
/// 8 heads of 192 twice — 2.4x).
pub fn kvDequantScratchBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    if (kvRebuildRowsCap(config, fwd) == null) return 0;
    return kvRebuildDenseBytes(config, seq, fwd);
}

/// The dense KV one layer rebuilds at a forward of `fwd` rows: its rows (`kvRebuildRowsCap`, the whole sequence where
/// the arch names no cap) at its K and V widths.
pub fn kvRebuildDenseBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    const seq_rows = kvRebuildRowsCap(config, fwd) orelse std.math.maxInt(u64);
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) widest = @max(widest, kvRebuildRows(config, seq, seq_rows, li) *| config.layerKvBytes(li));
    return widest;
}

/// The most one layer holds while it rebuilds its dense KV on Sushi Cooler: the engine's dequantize copies the packed
/// codes, scales and biases (bf16, one per group) of the half it reads contiguous from the cache's strided slice, so K's
/// copy sits beside K and V's beside both. A slice that fills its buffer is shared, not copied: then this is over.
pub fn kvRebuildPeakBytes(config: *const model_mod.ModelConfig, kv_bits: u64, seq: u64, fwd: u64) u64 {
    const seq_rows = kvRebuildRowsCap(config, fwd) orelse std.math.maxInt(u64);
    // A bill asked at packed bits for a load configured dense prices the affine cache those bits store.
    const kv = configuredKvQuantFor(config);
    const group: u64 = if (kv.isQuant()) kv.group_size else trunk.KVQuantConfig.engine_default.group_size;
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        const rows = kvRebuildRows(config, seq, seq_rows, li);
        const heads: u64 = config.layerKVHeads(li);
        const k: u64 = config.layerHeadDim(li);
        const v: u64 = config.layerVHeadDim(li);
        const packed_k = heads * (k * kv_bits / 8 + k / group * 2 * 2);
        const packed_v = heads * (v * kv_bits / 8 + v / group * 2 * 2);
        widest = @max(widest, rows *| @max(heads * k * 2 + packed_k, heads * (k + v) * 2 + packed_v));
    }
    return widest;
}

/// The rows a layer of the sequence's rebuilds dense at a forward of `fwd` rows, at most; null where the arch names no
/// cap, and every caching layer rebuilds the whole sequence.
fn kvRebuildRowsCap(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    // A QSA layer rebuilds only what a forward of this width cannot gather in place.
    const qsa_rows: ?u64 = archHook("denseRebuildRows", u64, config, .{fwd});
    if (config.swaRingTokens() == 0 and qsa_rows == null) return null;
    // A layer whose prefill attention reads the PACKED cache one dispatch at a
    // time (`transformer.fusedSdpaPrefillKv`) never rebuilds more than a
    // dispatch's keys, at `MOE_PREFILL_COEXIST` of them — the dispatches are
    // serially dependent through the softmax carry, so this is the ceiling.
    // The kill switch takes the width off `prefillHeadDimFused` and the whole
    // rebuild comes back with it. A decode rebuilds whole below the packed arms' floor.
    return if (qsa_rows) |rows| rows else if (trunk.prefillHeadDimFused(config.prefillScoreHeadDim()))
        @max(MOE_PREFILL_COEXIST *| @as(u64, @intCast(trunk.PACKED_KV_SLICE_MAX)), DECODE_REBUILD_KEYS_MAX)
    else
        std.math.maxInt(u64);
}

fn kvRebuildRows(config: *const model_mod.ModelConfig, seq: u64, seq_rows: u64, li: u32) u64 {
    return if (config.isKvPerTokenLayer(li)) @min(seq, seq_rows) else @min(seq, config.swaRingTokens());
}

/// Bytes per (query, key) the QSA prefill holds for ONE live layer past the
/// indexer budget: the `[S, kv]` bool mask, its additive copy for the sdpa
/// arm, and the f32 indexer scores over kv/4 blocks (4 bytes/block = 1/key).
const QSA_MASK_BYTES_PER_KEY: u64 = 4;

/// qwen4_exp sparse attention materializes a `[S, kv]` mask per layer that
/// no envelope term models: 4096 x 25k keys = 410 MB, and a tight box met it
/// as a Metal OOM at 25k+. Zero for every arch without an indexer. The sizer
/// bills it at kv = chunk (no prompt yet); the admission guard at the real
/// prompt length.
pub fn qsaMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) u64 {
    if (config.indexer_budget == 0) return 0;
    // Prefill widths gather by block index (row-chunked score sheet, no
    // [S, kv] mask); decode/verify widths still build the dense mask.
    if (archHook("gatheredMaskBytes", u64, config, .{ fwd, kv })) |bytes| return bytes;
    const mask = QSA_MASK_BYTES_PER_KEY * fwd * kv;
    return if (cooler_side.onEngine(config)) mask else mask * 5 / 4;
}

/// Widths `resolvePrefillChunk` will step down through. Descending, floored at
/// `prefill_plan.PREFILL_CHUNK_FLOOR` — below that the score-budget path refuses to
/// go either, and a 256-token forward stops amortizing the per-chunk sweeps.
pub const PREFILL_CHUNK_LADDER = [_]u32{ 8192, 4096, 2048, 1024, 512 };

/// How much of the post-weights serving budget a ONE-OFF prefill transient may
/// claim before the chunk steps down. A quarter: past that the machine is
/// trading the whole session's context for one forward's speed, which is the
/// trade that reported a 1024-token context on a 16 GB Mac.
const PREFILL_RESERVE_BUDGET_SHARE: u64 = 4;

/// The hot prefix cache's smallest useful budget: a prefill chunk that would price the cache
/// under this steps down instead. Stops `requested == 0` from resolving to the 1-byte floor.
const HOT_CACHE_FLOOR_BYTES: u64 = 1024 * 1024 * 1024;

/// PURE: the widest prefill chunk THIS machine can afford for THIS model.
///
/// The chunk multiplies the biggest term in the memory bill, so a small Mac
/// cannot afford the envelope a large one reserves; this ties the chunk to the
/// machine's memory.
///
/// Never raises anything: `effectivePrefillChunk` takes the MIN of this and the
/// model's `--prefill-chunk-max`, and a given `--prefill-chunk-min` it cannot reach refuses the load.
///
/// It does not read the hot-cache ask: the clamp downstream subtracts this chunk's reserve
/// from the cache's headroom, so feeding the ask in here was non-monotone (a bigger
/// `--prefix-cache-mem` stepped the chunk down and handed the cache MORE bytes). The chunk is
/// sized against the serving budget alone; the cache is the residual claimant. `ctx_kv_bytes`
/// is the KV a pinned context has already spoken for (0 under auto-context).
/// The byte cap one prefill forward's transient may claim, and the one place the sizer's two
/// changes (dropping the ask, adding the ctx bar) are gated by arch; every other arch keeps
/// the previous arithmetic.
pub fn prefillChunkCap(
    config: *const model_mod.ModelConfig,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u64 {
    if (!config.longCtxGated()) {
        // Ungated: the ask is spoken for, and a quarter of what is left is the whole cap.
        const spoken_for: u64 = active_mem +| hot_cache_ask;
        return (ceiling -| spoken_for) / PREFILL_RESERVE_BUDGET_SHARE;
    }
    const serving_budget: u64 = ceiling -| active_mem;
    // Two ask-independent bars: a share of the serving budget, and whatever the pinned context leaves less a cache worth having.
    const share_bar: u64 = serving_budget / PREFILL_RESERVE_BUDGET_SHARE;
    // The ctx bar can only ever narrow; `--ctx-size` is a cap, not an allocation, so it can pin
    // chunk 512 for the life of a process. The narrowing is logged.
    const ctx_bar: u64 = (serving_budget -| ctx_kv_bytes) -| HOT_CACHE_FLOOR_BYTES;
    return @min(share_bar, ctx_bar);
}

pub fn resolvePrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u32 {
    if (archHook("neutralChunkWidth", u32, config, .{})) |width| return contextNeutralChunk(config, kv_bits, ceiling, active_mem, width);
    const cap: u64 = prefillChunkCap(config, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
    for (PREFILL_CHUNK_LADDER) |chunk| {
        if (prefillTransientReserve(config, kv_bits, chunk) <= cap) return chunk;
    }
    // Nothing fits the share — the model barely fits at all. Take the narrowest
    // rung: it is the smallest bill this box can be asked for, and returning 0
    // would read as "not pinned" and hand the forward the launch width.
    return PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];
}

/// The widest rung, at most `width` (the arch's numerics width), that advertises the same auto context as the
/// narrowest: the bill `max_safe_context` and admission charge decides, not a share of free memory. GLM and DeepSeek,
/// whose per-token state is small beside their prefill transient.
fn contextNeutralChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, width: u32) u32 {
    const narrowest = PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];
    const floor = advertisedContextAt(config, kv_bits, ceiling, active_mem, narrowest);
    for (PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > width) continue;
        if (advertisedContextAt(config, kv_bits, ceiling, active_mem, chunk) >= floor) return chunk;
    }
    return narrowest;
}

pub fn advertisedContextAt(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    return autoContextFrom(memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk), config.contextCap(), config.defaultContext());
}

/// The chunk this model is billed at, and therefore runs at. `chunk_override` (0 = none)
/// mirrors `prefill_plan.effectivePrefillChunk`'s precedence.
pub fn billedPrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
    chunk_override: u32,
) u32 {
    if (chunk_override > 0) return chunk_override;
    return resolvePrefillChunk(config, kv_bits, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
}

/// The context KV the chunk sizer must leave standing: the pinned context's bill under an
/// explicit `--ctx-size`, 0 while the context is auto (the auto sizer adapts to the rung).
pub fn sizerCtxKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (manualContext(config) == 0) return 0;
    return sessionBytesPerToken(config, kv_bits) *| manualContext(config) +| slotRingBytes(config, kv_bits);
}

/// The full-context admission bill at the width a requested launch can run.
/// An explicit launch width is priced as requested; auto picks the per-request floor.
fn sushiContextBytesAt(config: *const model_mod.ModelConfig, context: u32, kv_bits: u64) struct { bytes: u64, chunk: u64 } {
    const chunk = sushiContextWidth(config, context);
    return .{
        .bytes = contextNeed(config, context, kv_bits, chunk, .{ .mtp_on = mtpHeadDefaultOn(config) }),
        .chunk = chunk,
    };
}

/// The width the max-context search prices a context at: the per-request floor, else the load's pin, else the max.
pub fn sushiContextWidth(config: *const model_mod.ModelConfig, context: u32) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const b = chunkBoundsOf(config);
    const rung: u32 = perRequestFloorWidth(config) orelse
        (if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else b.max);
    return rungWidth(config, context, rung, config.longCtxGated());
}

/// The dearest request a context of `ctx` tokens can be asked for, over every split of it between prompt and reply: what
/// every context the server names (advertised, admitted at load, or in a refusal) is priced at. On Sushi Cooler a split's
/// bill never falls as its prompt grows (the cache holds the request's last row from its first chunk, so nothing regrows in
/// decode), and the prompt alone is the dearest. On MLX it grows with its prompt except where its cache stops needing a decode
/// regrow (the longest prompt that still regrows is the dearest below it, `longestRegrowingPrompt`) and where a reservation
/// starts holding the reply, so those splits are priced beside the prompt alone: no other split is dearer.
pub fn contextNeed(config: *const model_mod.ModelConfig, ctx: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    const alone = splitNeed(config, ctx, ctx, kv_bits, chunk, warm);
    if (!config.reservesKvCapacity() or cooler_side.onEngine(config)) return alone;
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    var most = alone;
    if (ctx >= edge) most = @max(most, splitNeed(config, ctx, edge - 1, kv_bits, chunk, warm));
    if (longestRegrowingPrompt(config, ctx, kv_bits, chunk, warm)) |p| {
        if (p != edge - 1 or ctx < edge) most = @max(most, splitNeed(config, ctx, p, kv_bits, chunk, warm));
    }
    return most;
}

/// The longest prompt of a `ctx`-token context whose request still regrows its cache in decode (`decodeRegrowBytes`): a
/// longer prompt's own capacity holds its reply, and no prompt under the reservation edge regrows past it. Null where none
/// does. A request's capacity after its prefill never falls as its prompt grows, so one bisection finds it.
fn longestRegrowingPrompt(config: *const model_mod.ModelConfig, ctx: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) ?u64 {
    const Regrows = struct {
        config: *const model_mod.ModelConfig,
        ctx: u64,
        kv_bits: u64,
        chunk: u64,
        warm: WarmPrefix,
        fn at(self: @This(), prompt: u64) bool {
            return decodeRegrowBytes(self.config, prompt, self.ctx - prompt, self.kv_bits, self.chunk, self.warm) > 0;
        }
    };
    const r = Regrows{ .config = config, .ctx = ctx, .kv_bits = kv_bits, .chunk = chunk, .warm = warm };
    var low: u64 = 1;
    var high: u64 = @min(ctx -| 1, trunk.KVCache.RESERVE_MIN_TOKENS - 1);
    if (high < low or !r.at(low)) return null;
    while (low < high) {
        const mid = low + (high - low + 1) / 2;
        if (r.at(mid)) low = mid else high = mid - 1;
    }
    return low;
}

fn splitNeed(config: *const model_mod.ModelConfig, ctx: u64, prompt: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    _ = context_bills_priced.fetchAdd(1, .monotonic);
    return prefillNeededAtChunk(config, prompt, @intCast(ctx - prompt), kv_bits, chunk, warm);
}

/// PURE with respect to memory: solve the same admission bill used to check the requested context.
pub fn maxSushiContextForBudget(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64) u32 {
    return maxSushiContextAtWidth(config, kv_bits, budget, null, .{ .mtp_on = mtpHeadDefaultOn(config) });
}

fn maxSushiContextAtWidth(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) u32 {
    return maxSushiContextUpTo(config, if (config.contextCap() > 0) config.contextCap() else std.math.maxInt(u32), kv_bits, budget, fixed_chunk, warm);
}

/// The smallest memory context whose margined value (`safeAutoContext`) reaches `target`.
pub fn memoryContextForMargined(target: u32) u32 {
    return target / auto_ctx_safety_pct * 100 + 1024;
}

pub fn maxSushiContextUpTo(config: *const model_mod.ModelConfig, upper: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) u32 {
    // `contextNeed` never falls as the context grows (a longer context holds each split's reply one token longer), so
    // one binary search over it names the largest context that fits.
    var low: u32 = 0;
    var high: u32 = upper;
    while (low < high) {
        const mid = low + @as(u32, @intCast((@as(u64, high) - low + 1) / 2));
        if (contextFits(config, mid, kv_bits, budget, fixed_chunk, warm)) low = mid else high = mid - 1;
    }
    return low;
}

/// Bills the max-context search has priced (`contextNeed`'s): each walks a request's cache growth, so the test that
/// holds the search's cost counts them.
pub var context_bills_priced = std.atomic.Value(u64).init(0);

fn contextFits(config: *const model_mod.ModelConfig, ctx: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: WarmPrefix) bool {
    // Before the auto context is pinned the bill's reservation reads `getEffectiveContextLength`,
    // which is this very search: bill each probe as the context it is asking about.
    var probe = config.*;
    if (manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = ctx;
    const chunk = fixed_chunk orelse sushiContextWidth(&probe, ctx);
    return contextNeed(&probe, ctx, kv_bits, chunk, warm) <= budget;
}

/// Whether a refusal can name the max_tokens and the context that fit: the resident Sushi EXL3 bill, or an arch's own
/// request bill (`requestBill`), each priced by `prefillNeededAtChunk` at any prompt and reply.
fn refusalNamesFigures(config: *const model_mod.ModelConfig) bool {
    return model_mod.usesSushiQuantMemoryBill(config) or archBillsRequest(config);
}

/// Whether the arch prices its own request (`requestBill`): its bill is not the generic one's two phases (`requestPhasesFor`).
pub fn archBillsRequest(config: *const model_mod.ModelConfig) bool {
    const claimed = arch_spec.of(config) orelse return false;
    return switch (claimed) {
        inline else => |_, tag| @hasDecl(arch_registry.Mod(tag).bill, "requestBill"),
    };
}

pub fn requestContextRefusal(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: AdmissionBill, warm: WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    if (!refusalNamesFigures(config)) return null;
    const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const budget = bill.available +| bill.evictionCredit();
    const ctx = getEffectiveContextLength(config);
    const room: u32 = @intCast(@min(ctx -| @as(u64, @intCast(prompt_len)), std.math.maxInt(u32)));
    // With this prompt the maximum context is the prompt and the longest reply that fits, priced as the request it
    // names; a prompt that does not fit alone is told the longest prompt that does.
    const prompt_fits = prefillNeededAtChunk(config, prompt_len, 0, bits, bill.chunk, warm) <= budget;
    const reply = fittingMaxTokens(config, prompt_len, room, bits, bill.chunk, warm, budget);
    return .{
        .requested = @as(u64, @intCast(prompt_len)) +| @min(max_tokens, room),
        .maximum = if (prompt_fits) @intCast(prompt_len + reply) else maxSushiContextAtWidth(config, bits, budget, bill.chunk, warm),
        .needed = bill.needed,
        .available = budget,
        .kv_bits = bits,
        .chunk = bill.chunk,
        .asked_max_tokens = max_tokens,
        .fitting_max_tokens = @min(reply, max_tokens),
        .smaller_pack = config.smaller_pack,
    };
}

/// The largest max_tokens up to `asked` whose bill fits `budget`; 0 when the prompt alone does not.
fn fittingMaxTokens(config: *const model_mod.ModelConfig, prompt_len: usize, asked: u32, kv_bits: u64, chunk: u64, warm: WarmPrefix, budget: u64) u32 {
    const Need = struct {
        config: *const model_mod.ModelConfig,
        prompt_len: usize,
        kv_bits: u64,
        chunk: u64,
        warm: WarmPrefix,
        pub fn at(n: @This(), max_tokens: u32) u64 {
            return prefillNeededAtChunk(n.config, n.prompt_len, max_tokens, n.kv_bits, n.chunk, n.warm);
        }
    };
    return fittingMaxTokensBy(asked, budget, Need{ .config = config, .prompt_len = prompt_len, .kv_bits = kv_bits, .chunk = chunk, .warm = warm });
}

/// The refusal's text, whole: the caller frees it.
pub fn memoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try writeMemoryContextRefusal(&out.writer, refusal);
    return out.toOwnedSlice();
}

pub fn writeMemoryContextRefusal(w: *std.Io.Writer, refusal: model_registry_mod.MemoryContextRefusal) std.Io.Writer.Error!void {
    const u = Mem.unitOf(refusal.needed, refusal.available);
    try w.print("Context {d} does not fit in GPU memory: the request needs {f} and {f} is available", .{ refusal.requested, Mem.need(refusal.needed, u), Mem.have(refusal.available, u) });
    if (refusal.fitting_max_tokens > 0) {
        try w.print(". max_tokens {d} fits (asked {d}); maximum context: {d} tokens.\nTo serve it:\n- Lower max_tokens to {d} or less.\n- Shorten the prompt.\n", .{ refusal.fitting_max_tokens, refusal.asked_max_tokens, refusal.maximum, refusal.fitting_max_tokens });
    } else {
        try w.print(", and the prompt alone does not fit.", .{});
        // A zero maximum is no advice: nothing this request can shed fits.
        if (refusal.maximum > 0) try w.print(" Maximum context: {d} tokens.\nTo serve it:\n- Shorten the prompt so that it and its reply fit in {d} tokens.\n", .{ refusal.maximum, refusal.maximum }) else try w.print("\nTo serve it:\n", .{});
    }
    try w.print("- Quit other apps or unload another model on the Models page, then retry.", .{});
    if (refusal.smaller_pack) try w.print("\n- Use a smaller pack of this model.", .{});
}

/// The rows a model's prefill chunk is chosen within (`settings_resolve.ChunkBounds`). `max_given` / `min_given`: a flag
/// or a model-settings key named it; else it is the model's default.
pub const ChunkBounds = settings_resolve.ChunkBounds;

pub const ChunkBoundsPick = union(enum) {
    bounds: ChunkBounds,
    /// The line the launch refuses with.
    refused: []const u8,
};

/// The refusal line of `settings_resolve.chunkBounds`, the ONE decision: any value not on a rung, or a min above a GIVEN
/// max, is refused by name. `buf` holds the line.
pub fn prefillChunkBounds(buf: []u8, config: *const model_mod.ModelConfig) ChunkBoundsPick {
    return switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| .{ .bounds = b },
        .refused => |r| .{ .refused = switch (r) {
            .not_a_rung => |g| std.fmt.bufPrint(buf, "{s} {d} is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, .{ g.name, g.rows }) catch g.name,
            .min_above_given_max => |m| std.fmt.bufPrint(buf, "{s} {d} is above {s} {d}", .{ m.min_name, m.min, m.max_name, m.max }) catch m.min_name,
            .min_above_arch_ceiling => |m| std.fmt.bufPrint(buf, "{s} {d} is above the {d} rows this model's prefill width can reach; lower {s}", .{ m.min_name, m.min, m.ceiling, m.min_name }) catch m.min_name,
        } },
    };
}

/// `settings_resolve.chunkBounds`'s bounds for the bill's hot paths. A refusal never reaches them: the launch checks the
/// flags and the load checks the file (`model_load.loadRefusal`) before any bill runs, so one here is a defect.
pub fn chunkBoundsOf(config: *const model_mod.ModelConfig) ChunkBounds {
    return switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| b,
        .refused => @panic("a prefill chunk bound was refused before the load checked it"),
    };
}

/// The widest chunk a no-flag run had, and the stride it must cover: the model's max where a bound named it, else the
/// widest rung (8192, the old global default), so a bound-free load keeps every figure it had at 42dea73af.
pub fn checkpointStrideBase(config: *const model_mod.ModelConfig) u32 {
    const b = chunkBoundsOf(config);
    return if (b.max_given) b.max else settings_resolve.chunk_rung_top;
}

/// What a prefill's checkpoint stride covers at `chunk`: the chunk and the load's hold grid (`checkpointStrideBase`,
/// `model_load.ssdHoldStride`), so a chunk narrower than the grid neither splits on its own boundaries nor takes a
/// point the SSD tier would hold off its grid. Only a per-request loop that cannot widen (`widens` false) strides at
/// its chunk alone.
pub fn walkStrideBase(config: *const model_mod.ModelConfig, chunk: usize, widens: bool) usize {
    if (perRequestPrefillChunkEnabled(config) and !widens) return chunk;
    return @max(chunk, checkpointStrideBase(config));
}

/// The stride a prefill at `chunk` walks and checkpoints at from the launch's `stride` (`Generator.PrefillJob`), which
/// every bill of its checkpoints mirrors; 0 when it takes none.
pub fn walkStride(config: *const model_mod.ModelConfig, stride: usize, chunk: u64) u64 {
    return prefill_plan.effectiveSsmCheckpointStride(stride, walkStrideBase(config, @intCast(chunk), adaptivePrefillChunkEnabled(config)));
}

/// An omitted `--prefill-chunk-min`: the narrowest rung, never above the max.
pub fn defaultChunkMin(max: u32) u32 {
    return settings_resolve.defaultChunkMin(max);
}

/// A load's width inside its bounds. `refused`: a GIVEN min is above what the load's memory sizes its chunk to; the
/// width that fits and the min are named rather than clamping up, which would bill under a width the sizer refused.
pub const LoadChunkPick = union(enum) {
    chunk: u32,
    refused: struct { fits: u32, min: u32 },
};

pub fn loadChunkWithin(b: ChunkBounds, sizer: u32) LoadChunkPick {
    // No bound named: the sizer's width is the width it always was (the old global default capped nothing).
    if (!b.max_given and !b.min_given) return .{ .chunk = sizer };
    const fits = if (b.max_given) @min(sizer, b.max) else sizer;
    if (b.min_given and fits < b.min) return .{ .refused = .{ .fits = fits, .min = b.min } };
    return .{ .chunk = std.math.clamp(fits, if (b.min_given) b.min else 0, if (b.max_given) b.max else std.math.maxInt(u32)) };
}

pub fn chunkBelowMinLine(buf: []u8, fits: u32, min: u32, from_file: bool) []const u8 {
    const given = if (from_file) "model-settings.json prefill_chunk_min" else "--prefill-chunk-min";
    const remedy = if (from_file) "the model's prefill_chunk_min" else "--prefill-chunk-min";
    return std.fmt.bufPrint(buf, "[prefill] {s} {d} is above the {d} rows this load's memory sizes its prefill chunk to; lower {s} to at most {d}, or remove it", .{ given, min, fits, remedy, fits }) catch "[prefill] this load cannot hold its narrowest prefill chunk";
}

/// The sizer's width for this model right now, without pinning it: the same inputs `pinPrefillChunk` reads.
pub fn sizerPrefillChunkNow(config: *const model_mod.ModelConfig) u32 {
    const active_now: usize = gpu_mem.activeBytes();
    const ceiling = currentGpuMemoryCeiling(active_now);
    const active_mem: usize = promisedActive(active_now, config);
    const kv_bits: u64 = defaultKvBits(config);
    const hot_cache_ask = if (config.longCtxGated()) resolvedPrefixCacheMem() else legacyPrefixCacheAsk(config);
    return billedPrefillChunk(config, kv_bits, ceiling, active_mem, sizerCtxKvBytes(config, kv_bits), hot_cache_ask, 0);
}

/// A load refuses by name when a GIVEN min is above what its memory sizes the chunk to: every request would price the
/// min's width and be refused, so the load would serve nothing. A static-bill load refuses at its own chunk fix.
pub fn refuseLoadChunkBelowMin(config: *const model_mod.ModelConfig) anyerror!void {
    if (config.static_prefill_chunk != 0) return;
    const b = chunkBoundsOf(config);
    if (!b.min_given) return;
    const pick = loadChunkWithin(b, sizerPrefillChunkNow(config));
    switch (pick) {
        .chunk => {},
        .refused => |r| {
            var buf: [256]u8 = undefined;
            log.err("{s}\n", .{chunkBelowMinLine(&buf, r.fits, r.min, b.min_from_file)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}

/// The widths a static-bill load tries, widest first: every rung from the max down to the min.
pub fn staticChunkCandidates(b: ChunkBounds, out: *[settings_resolve.static_chunk_rungs.len]u32) []const u32 {
    var n: usize = 0;
    for (settings_resolve.static_chunk_rungs) |r| if (r <= b.max and r >= b.min) {
        out[n] = r;
        n += 1;
    };
    return out[0..n];
}

pub const StaticChunkChoice = union(enum) {
    chunk: u32,
    /// Not even `min` fits: what it and the context need beside the load, and the room there is.
    refused: Refusal,

    pub const Refusal = struct { min: u32, needed: u64, free: u64, context: ContextSource };
};

/// Whether `config`'s arch bills only on its ledger (its bill answers `ledgerTerms`, and on dual-engine archs it is
/// running on Sushi Cooler). A load of it that warms is on the ledger (`static_bill.onLedger`), whose arena its forwards
/// run in under no pool cap; before its load a request is priced by the closed-form terms (D105); a load of it that
/// serves no request (`sushi kld`) runs uncapped.
pub fn ledgerArch(config: *const model_mod.ModelConfig) bool {
    const claimed = arch_spec.of(config) orelse return false;
    switch (claimed) {
        inline else => |_, tag| return (comptime @hasDecl(arch_registry.Mod(tag).bill, "ledgerTerms")) and @import("cooler_side.zig").onEngine(config),
    }
}

/// A load on the ledger: what its requests hold at `chunk` (the arch's `ledgerTerms`); null for any other.
pub fn ledgerTermsAt(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger_mod.RequestTerms {
    if (!ledgerArch(config)) return null;
    return archHook("ledgerTerms", ledger_mod.RequestTerms, config, .{ kv_bits, chunk });
}

/// What a request reaching `reach` tokens bills before its load, for an arch on the ledger (D105): its closed-form terms
/// at the chunk the load fixed, else the widest it may fix (`staticChunkMax`), and at the load's KV width (D103). Every
/// pre-load estimate of such an arch returns from this one price: its forwards run in the arena its ledger sizes with
/// the chunk, which narrows the chunk or refuses the load by name where none fits. Null for an arch off the ledger.
pub fn ledgerRequestBeforeLoad(config: *const model_mod.ModelConfig, reach: u64) ?u64 {
    return (ledgerTermsAt(config, defaultKvBits(config), chunkBeforeLoad(config)) orelse return null).at(reach);
}

/// Budget an unbudgeted ledger load desires when opening beside ready ledger donors:
/// held bytes + ledger margin/heldPointsBill/arena floor (`ledgerBesideLoadBytes`) + `max(1, max_concurrent)`
/// requests at its window (or pinned context when fixed).
pub fn ledgerDesiredBudget(config: *const model_mod.ModelConfig, held_bytes: u64) u64 {
    const fixed = expertStreamingPinnedContext(config);
    const ctx_tokens: u64 = if (fixed > 0) fixed else ledgerWindow(config);
    const per_req = ledgerRequestBeforeLoad(config, ctx_tokens) orelse 0;
    return held_bytes +| ledgerBesideLoadBytes(config) +|
        @as(u64, @max(1, config.max_concurrent)) *| per_req;
}

fn chunkBeforeLoad(config: *const model_mod.ModelConfig) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    if (config.expert_resident and expertStreamingPinnedContext(config) == 0) return chunkBoundsOf(config).min;
    return arch_config.staticChunkMax(config);
}

/// The longest context a load on the ledger serves: the model's default where it has one, else its window.
pub fn ledgerWindow(config: *const model_mod.ModelConfig) u32 {
    return if (config.defaultContext() > 0) config.defaultContext() else config.contextCap();
}

/// Why a fixed context (`--ctx-size`, the model's `ctx_size`) is refused before a load on the ledger reads a weight: the
/// ledger serves no context past `serve_defaults.context`, whatever memory is free, so the seal after the load could
/// only refuse it, and by a line about memory. Null for no fixed context, no model default below its window, one within
/// it, or an arch off the ledger.
pub fn ledgerWindowRefusal(buf: []u8, config: *const model_mod.ModelConfig, ctx_flag: u32) ?[]const u8 {
    if (!ledgerArch(config)) return null;
    const pick = model_settings.contextPick(ctx_flag, config.overrides.ctx);
    const window = config.contextWindow();
    const serves = config.serve_defaults.context;
    if (pick.value == 0 or serves == 0 or (window > 0 and serves >= window) or pick.value <= serves) return null;
    const key = if (pick.source == .flag) "--ctx-size" else "ctx_size";
    const prefix = if (pick.source == .flag) "" else "[model-settings] ";
    return std.fmt.bufPrint(buf, "{s}{s} {d} is above the {d} tokens this model serves on Sushi Cooler (its default context, inside its {d}-token window); lower {s} to {d} or less", .{ prefix, key, pick.value, serves, window, key, serves }) catch null;
}

pub const LedgerContext = struct { tokens: u32, source: ContextSource };

/// The context a load on the ledger serves, beside lines that hold `fits` tokens (`ledger.contextFor` over the room its
/// model bill leaves, computed once by the caller): `--ctx-size`, else the model's `ctx_size` setting, else the context a
/// session pinned, else `fits`.
pub fn ledgerContext(config: *const model_mod.ModelConfig, fits: u32) LedgerContext {
    const manual = model_settings.contextPick(launch_state.server_config.max_context_size, config.overrides.ctx);
    if (manual.value > 0) return .{ .tokens = manual.value, .source = if (manual.source == .flag) .flag else .setting };
    if (config.pinned_context > 0) return .{ .tokens = config.pinned_context, .source = .pinned };
    return .{ .tokens = fits, .source = .auto };
}

/// The arena a load on the ledger holds with prefill chunks of a candidate's rows, measured from its recorded plans and
/// the region the chunk asks (D98, `arch/cooler.zig` `planArena`).
pub const ArenaAt = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, chunk: u32) anyerror!u64,

    pub fn of(a: ArenaAt, chunk: u32) anyerror!u64 {
        return a.at(a.ctx, chunk);
    }
};

/// A load on the ledger's choice: the room it is made in (`static_bill.open`) and its arena at each candidate.
pub const LedgerChoice = struct { room: u64, arena: ArenaAt };

/// The chunk a load on the ledger fixes (D4, docs/bill_redesign.md part 9): the context first, at the narrowest
/// candidate's terms (`ledgerContext` over the room its arena leaves), then the widest candidate whose arena and request
/// at that context fit `room`, the load's budget less what it holds now and its margin. An auto context of no token
/// refuses as a min that does not fit.
pub fn chooseLedgerPrefillChunk(config: *const model_mod.ModelConfig, b: ChunkBounds, choice: LedgerChoice) anyerror!StaticChunkChoice {
    const kv = defaultKvBits(config);
    const room = choice.room;
    const narrow = ledgerTermsAt(config, kv, b.min).?;
    const narrow_arena = try choice.arena.of(b.min);
    const ctx = ledgerContext(config, ledger_mod.contextFor(room -| narrow_arena, narrow, ledgerWindow(config)));
    const tokens: u64 = @max(ctx.tokens, 1);
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    if (ctx.tokens > 0) for (staticChunkCandidates(b, &buf)) |c| {
        const t = ledgerTermsAt(config, kv, c).?;
        if ((try choice.arena.of(c)) +| t.at(tokens) <= room) return .{ .chunk = c };
    };
    return .{ .refused = .{ .min = b.min, .needed = narrow_arena +| narrow.at(tokens), .free = room, .context = ctx.source } };
}

/// The refusal a load on the ledger gives before it records its plans: its choice's with no arena at any chunk, a lower
/// bound, as an arena only adds to a chunk's need. An auto context gives it only where not one token fits: with an arena
/// it holds fewer tokens, and a chunk may then fit. Null where the plans decide.
pub fn refusedBeforePlans(config: *const model_mod.ModelConfig, b: ChunkBounds, room: u64) anyerror!?StaticChunkChoice.Refusal {
    const kv = defaultKvBits(config);
    const narrow = ledgerTermsAt(config, kv, b.min).?;
    const ctx = ledgerContext(config, ledger_mod.contextFor(room, narrow, ledgerWindow(config)));
    const tokens: u64 = @max(ctx.tokens, 1);
    const refused: StaticChunkChoice.Refusal = .{ .min = b.min, .needed = narrow.at(tokens), .free = room, .context = ctx.source };
    if (ctx.tokens == 0) return refused;
    if (ctx.source == .auto) return null;
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    for (staticChunkCandidates(b, &buf)) |c| if (ledgerTermsAt(config, kv, c).?.at(tokens) <= room) return null;
    return refused;
}

/// A static-bill load whose room holds no chunk even with no arena is refused by name before it records its plans
/// (`refusedBeforePlans`); any other load goes on to record them.
pub fn refuseStaticChunkBeforePlans(config: *const model_mod.ModelConfig, room: u64) anyerror!void {
    var buf: [256]u8 = undefined;
    const b = switch (prefillChunkBounds(&buf, config)) {
        .bounds => |b| b,
        .refused => return,
    };
    const r = try refusedBeforePlans(config, b, room) orelse return;
    log.err("{s}\n", .{staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .at_least)});
    return error.PrefillChunkDoesNotFit;
}

/// Fixes, with the load's chunk, the widest chunk a prefill runs beside a decoding request
/// (`sched_policy.interleaveChunkAt`): within `chunk`, so the chunk's bill and its warm cover it.
pub fn fixInterleaveChunk(config: *model_mod.ModelConfig, chunk: u32) u32 {
    config.interleave_prefill_chunk = @import("sched_policy.zig").interleaveChunkAt(arch_config.interleaveChunk(config), cooler_side.onEngine(config), chunk);
    return config.interleave_prefill_chunk;
}

/// Fixes a static-bill load's prefill chunk once, before its warm (D4): every prefill then runs chunks of it, and
/// nothing re-sizes it. `ledger` is the load's (`static_bill.open`): the chunk is chosen on it, and a static-bill load
/// with none (it does not warm) is refused by name. 0 for a load off the static bill.
pub fn fixStaticPrefillChunk(config: *model_mod.ModelConfig, ledger: ?LedgerChoice) anyerror!u32 {
    if (!ledgerArch(config) or arch_config.staticChunkMax(config) == 0) return 0;
    var buf: [256]u8 = undefined;
    const b = switch (prefillChunkBounds(&buf, config)) {
        .refused => |line| {
            log.err("{s}\n", .{line});
            return error.LaunchFlagUnsupported;
        },
        .bounds => |b| b,
    };
    // The ledger a load joins at its warm prices the chunk: a load that does not warm has none to fix it on.
    const l = ledger orelse {
        log.err("[prefill] this model fixes its prefill chunk on the ledger a load joins at its warm, and this load does not warm\n", .{});
        return error.StaticBillLoadDoesNotWarm;
    };
    const choice = try chooseLedgerPrefillChunk(config, b, l);
    switch (choice) {
        .chunk => |c| {
            config.static_prefill_chunk = c;
            config.pinned_prefill_chunk = c;
            const beside = fixInterleaveChunk(config, c);
            const max_note = if (!b.max_given) ", the default; --prefill-chunk-max sets it" else "";
            if (beside != 0 and beside < c)
                log.info("[prefill] chunk {d} fixed at load (min {d}, max {d}{s}), {d} beside a decoding request\n", .{ c, b.min, b.max, max_note, beside })
            else
                log.info("[prefill] chunk {d} fixed at load (min {d}, max {d}{s})\n", .{ c, b.min, b.max, max_note });
            return c;
        },
        .refused => |r| {
            log.err("{s}\n", .{staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .measured)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}

/// Where the context a chunk is priced beside came from, which decides what the refusal can tell the user to lower.
pub const ContextSource = enum {
    flag,
    /// The model's `ctx_size` in model-settings.json.
    setting,
    pinned,
    auto,

    /// What names the source in a refusal.
    pub fn label(source: ContextSource) []const u8 {
        return switch (source) {
            .flag => "--ctx-size",
            .setting => "the model's ctx_size setting",
            .pinned => "the context this session advertised",
            .auto => "the auto context",
        };
    }
};

/// What a refusal's need counts: the arena the plans measure, or none, before the plans are recorded (a lower bound).
pub const RefusalNeed = enum { measured, at_least };

/// `bytes` in MB rounded up: a refusal names a need in it, so a need over what is free never reads as the same MB.
pub fn mbUp(bytes: u64) u64 {
    return (bytes +| ((1 << 20) - 1)) >> 20;
}

pub fn staticChunkRefusalLine(buf: []u8, min: u32, needed: u64, free: u64, context: ContextSource, need: RefusalNeed) []const u8 {
    const remedy = switch (context) {
        .flag => "lower --prefill-chunk-min or --ctx-size",
        .setting => "lower --prefill-chunk-min or the model's ctx_size setting",
        .auto => "lower --prefill-chunk-min",
        // The context a session advertised stays across its reloads: clients budget against it.
        .pinned => "the session keeps the context it advertised: free memory, or restart the server",
    };
    const at_least = if (need == .at_least) "at least " else "";
    return std.fmt.bufPrint(buf, "[prefill] the load cannot hold its narrowest prefill chunk: {d} rows need {s}{d} MB beside the context, and {d} MB is free; {s}", .{ min, at_least, mbUp(needed), free >> 20, remedy }) catch "[prefill] the load cannot hold its narrowest prefill chunk";
}

/// The widest chunk below `chosen`, down to the load's min, whose arena and request of `tokens` fit `budget` beside `held`
/// (the model bill less its arena): the rung that holds a context the seal's lines no longer hold at the chosen chunk.
/// Null when none does.
pub fn chunkHoldingContext(config: *const model_mod.ModelConfig, b: ChunkBounds, chosen: u32, tokens: u64, held: u64, budget: u64, arena: ArenaAt) anyerror!?u32 {
    const kv = defaultKvBits(config);
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    for (staticChunkCandidates(b, &buf)) |c| {
        if (c >= chosen) continue;
        const t = ledgerTermsAt(config, kv, c).?;
        if (held +| (try arena.of(c)) +| t.at(tokens) <= budget) return c;
    }
    return null;
}

/// `budget`: the room a request has beside the weights once they are resident (`model_load.preflightServing`).
pub fn loadServingBill(config: *const model_mod.ModelConfig, budget: u64) ?model_load.LoadServingBill {
    if (!model_mod.usesSushiQuantMemoryBill(config)) return null;
    const context = manualContext(config);
    if (context == 0) return null;
    const bits = defaultKvBits(config);
    const full = sushiContextBytesAt(config, context, bits);
    return .{
        .requested_context = context,
        .needed = full.bytes,
        .max_context = maxSushiContextForBudget(config, bits, budget),
        .kv_bits = bits,
        .chunk = full.chunk,
    };
}

/// Freeze this model's prefill chunk at load, from live memory. Idempotent.
/// Must run BEFORE the auto-context sizer: the sizer bills this chunk's
/// transient reserve, and `checkAttentionMemory` and
/// `prefill_plan.effectivePrefillChunk` then read the same frozen value, so the
/// bill and the forward cannot drift.
pub fn pinPrefillChunk(config: *model_mod.ModelConfig) u32 {
    if (config.pinned_prefill_chunk == 0) {
        const active_now: usize = gpu_mem.activeBytes();
        const ceiling = currentGpuMemoryCeiling(active_now);
        // A pin outlives any lease: the lent decoder pools are in use (`promisedActive`).
        const active_mem: usize = promisedActive(active_now, config);
        const kv_bits: u64 = defaultKvBits(config);
        // Which ask: the gated arch reads the resolved budget; every other arch reads the raw
        // ask as before (the accessor would pin a second model against the first's budget).
        const hot_cache_ask = if (config.longCtxGated()) resolvedPrefixCacheMem() else legacyPrefixCacheAsk(config);
        const b = chunkBoundsOf(config);
        // The sizer's width inside the bounds the load was given: the max caps it, and the floor never bills under a
        // width the sizer proved this machine holds (a given min it cannot hold refuses the load, `refuseLoadChunkBelowMin`).
        const sized = billedPrefillChunk(
            config,
            kv_bits,
            ceiling,
            active_mem,
            sizerCtxKvBytes(config, kv_bits),
            hot_cache_ask,
            0,
        );
        config.pinned_prefill_chunk = switch (loadChunkWithin(b, sized)) {
            .chunk => |c| c,
            .refused => |r| r.min,
        };
        {
            const cache_mem: usize = gpu_mem.cacheBytes();
            log.debug("[prefill] pinned {d}: ceiling {d} MB, active {d} MB, mlx cache {d} MB, system available {d} MB, working set {d} MB\n", .{
                config.pinned_prefill_chunk,
                ceiling >> 20,
                active_mem >> 20,
                cache_mem >> 20,
                metrics.getAvailableMemBytes() >> 20,
                ceilingNow().working_set >> 20,
            });
        }
        // Say when the ctx bar is the binding one.
        if (config.longCtxGated() and !b.max_given) {
            const share_only = resolvePrefillChunk(config, kv_bits, ceiling, active_mem, 0, hot_cache_ask);
            if (share_only > config.pinned_prefill_chunk) {
                log.info("[prefill] chunk {d} (ctx bar: the --ctx-size KV bill; share-only would allow {d})\n", .{ config.pinned_prefill_chunk, share_only });
            }
        }
        // Say it once per model, wherever the model was pinned from (startup
        // primary or on-demand load) — a narrowed prefill otherwise reads as an
        // unexplained slowdown.
        if (b.raised_by_min) log.info("[prefill] the given prefill chunk min {d} is above the model's default max {d}: the max is {d}\n", .{ b.min, settings_resolve.defaultChunkMax(config), b.max });
        var buf: [256]u8 = undefined;
        if (prefillChunkLoadLine(&buf, config, config.pinned_prefill_chunk, b.max)) |line| log.info("{s}", .{line});
        const beside = fixInterleaveChunk(config, config.pinned_prefill_chunk);
        if (beside != 0 and beside < config.pinned_prefill_chunk) log.info("[prefill] a chunk beside a decoding request runs {d} rows\n", .{beside});
    }
    return config.pinned_prefill_chunk;
}

/// The load line for the frozen width, null when there is nothing to say. On a per-request arch every
/// request prices its own rung against live memory, so the pin is only the fallback.
pub fn prefillChunkLoadLine(buf: []u8, config: *const model_mod.ModelConfig, pinned: u32, max: u32) ?[]const u8 {
    if (perRequestPrefillChunkEnabled(config)) {
        const widest = widestServedRung(config);
        return std.fmt.bufPrint(buf, "Prefill chunk: per request, up to {d} at a short prompt (the widest rung each request's bill admits); load-time fallback {d}\n", .{ widest, pinned }) catch null;
    }
    if (archHook("prefillChunkLoadLine", []const u8, config, .{ buf, pinned, @as(usize, max) })) |line| return line;
    if (pinned >= max) return null;
    return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (memory-sized down from {d}; --prefill-chunk-max sets the most)\n", .{ pinned, max }) catch null;
}

/// PURE: clamp the hot prefix cache's byte budget to what the loaded weights
/// leave under the GPU ceiling after the serving context's KV and the prefill
/// transient reserve. A 40 GB `--prefix-cache-mem` beside a ~70 GB pack was
/// never validated against this headroom: the cache filled toward its cap and
/// a 143k prefill died in an uncatchable Metal OOM (2026-08-30, Flash-Next on
/// 128 GB). `requested == 0` (byte cap disabled) is bounded too — an uncapped
/// cache beside a large model is exactly that crash. Never returns 0:
/// `initWithMem` reads 0 as "no byte cap", the opposite of no headroom.
pub fn clampedPrefixCacheMem(
    requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = @max(gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve), 1);
    if (requested == 0) return headroom;
    return @min(requested, headroom);
}

/// What the hot cache gets and what it was charged for getting it.
pub const HotCachePlan = struct {
    /// The width the sizer pinned.
    chunk: u32,
    /// The width the clamp reserved for; not `chunk` on an arch that re-bills per request (`clampReserveWidth`).
    reserve_chunk: u32,
    reserve: u64,
    ctx_kv: u64,
    /// The clamped byte budget handed to `initWithMem`.
    budget: u64,
};

/// The whole chain in the one order that is monotone in the ask: chunk first
/// (ask-independent), then the cache takes the residual.
/// The prefill width the load-time clamp reserves for: the ladder floor on an arch that
/// re-bills its width per request (the load-time reserve is a promise to the first request
/// only). Billing the sizer's rung made the clamp non-monotone in the ceiling (a bigger
/// ceiling bought a wider rung and a smaller cache: 3873 vs 1076 MB). A given min raises that
/// floor; ungated archs keep the sizer's rung.
pub fn clampReserveWidth(config: *const model_mod.ModelConfig, pinned_width: u32) u32 {
    return perRequestFloorWidth(config) orelse pinned_width;
}

/// The narrowest width a request can step down to on the per-request ladder: its floor. Null where the width is pinned
/// (no ladder).
fn perRequestFloorWidth(config: *const model_mod.ModelConfig) ?u32 {
    if (!perRequestPrefillChunkEnabled(config)) return null;
    return chunkBoundsOf(config).min;
}

pub fn planHotCache(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_weights: u64,
    ctx_tokens: u64,
    sizer_ctx_kv: u64,
    requested: u64,
    chunk_override: u32,
) HotCachePlan {
    const chunk = billedPrefillChunk(config, kv_bits, ceiling, active_weights, sizer_ctx_kv, requested, chunk_override);
    const reserve_chunk = clampReserveWidth(config, chunk);
    const reserve = prefillTransientReserve(config, kv_bits, reserve_chunk);
    const ctx_kv: u64 = sessionBytesPerToken(config, kv_bits) *| ctx_tokens +| slotRingBytes(config, kv_bits);
    return .{
        .chunk = chunk,
        .reserve_chunk = reserve_chunk,
        .reserve = reserve,
        .ctx_kv = ctx_kv,
        .budget = clampedPrefixCacheMem(requested, ceiling, active_weights, ctx_kv, reserve),
    };
}

/// SSD-first budget semantics. The RAM-first formula treats the hot cache as what is left
/// after the live session's reserve, which double-counts (the resident entry's arrays are
/// shared with the live KV). Here the budget floors at one entry at the working context and
/// `--prefix-cache-mem` is the RAM allowance for idle entries on top (0 = none idle).
pub fn ssdFirstPrefixCacheMem(
    idle_requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve);
    const idle = @min(idle_requested, headroom);
    // Never 0: `initWithMem` reads 0 as "no byte cap".
    return @max(ctx_kv_bytes +| idle, 1);
}

/// The context a load-time bill must use, before `pinAutoContext` has run: on an auto boot
/// `getEffectiveContextLength` re-derives through `computeMemoryContext`, which reserves the
/// very ask being resolved and answered a 1024-token placeholder. `cache_reserve` is
/// `CTX_SIZING_CACHE_RESERVE` on both arms so the billed session is the advertised one; it
/// must never be the ask or anything derived from it. Runs `autoContextFrom`, the same helper
/// `autoContextFor` runs.
pub fn resolvedContextForLoad(
    explicit_ctx: u32,
    pinned_ctx: u32,
    ceiling: u64,
    active_mem: u64,
    cache_reserve: u64,
    transient_reserve: u64,
    per_tok: u64,
    ctx_cap: u32,
    ctx_default: u32,
) u32 {
    if (explicit_ctx > 0) return explicit_ctx;
    if (pinned_ctx > 0) return pinned_ctx;
    return autoContextFrom(safeContextForBudget(
        ceiling,
        active_mem,
        cache_reserve +| transient_reserve,
        per_tok,
        0,
    ), ctx_cap, ctx_default);
}

/// The SSD-first call site. Takes the static ceiling (the budget is a property of the machine),
/// the same reserve constant the RAM arm and `computeMemoryContext` pass, and the boot's
/// configured KV width (billing at bf16 on a `--kv-quant 8` boot was the 22,464-vs-13,824 MB defect).
pub fn ssdFirstSessionTokensNow(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u32 {
    if (billedAutoContext(config)) return billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return resolvedContextForLoad(
        manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        ctxCacheShare(ceiling, active_mem, ctxSizingCacheReserve(config)),
        prefillTransientReserve(config, kv_bits, chunk),
        sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

/// The bytes the SSD-first budget floors at: one session at the working context, at the width the cache stores.
pub fn ssdFirstSessionKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u64 {
    return sessionBytesPerToken(config, kv_bits) *|
        ssdFirstSessionTokensNow(config, kv_bits, ceiling, active_mem, chunk) +| slotRingBytes(config, kv_bits);
}

/// The SSD-first arm of `prefixCacheMemForLoad`, gate and log included. Null when the arch
/// gate is off; the caller falls through to `clampedPrefixCacheMem`.
pub fn ssdFirstBudgetForLoad(
    config: *model_mod.ModelConfig,
    requested: u64,
    ceiling: u64,
    active_mem: usize,
    ctx_kv: u64,
    transient_reserve: u64,
    idle_out: *u64,
    quiet: bool,
) ?u64 {
    // The predicate, shared with the spill site: without a disk tier the mode's floor would be RAM the server cannot use.
    if (launch_state.prefix_cache_capacity == 0 or !prefix_cache_mod.ssdFirstActive(config, diskTierOn(config), launch_state.prefix_cache_ram_enabled)) return null;
    const budget = ssdFirstPrefixCacheMem(
        requested,
        ceiling,
        active_mem,
        ctx_kv,
        transient_reserve,
    );
    // Publish the cache's cost BEYOND the live session, not the whole budget: `budget` includes
    // `ctx_kv`, and `computeMemoryContext` subtracts the published figure, so publishing the
    // whole would bill the session twice and halve the auto-context.
    publishResolvedPrefixCacheMem(budget -| ctx_kv);
    // The idle allowance, handed to the cache for `spillIdleEntries` to enforce.
    idle_out.* = budget -| ctx_kv;
    // On this arch `--prefix-cache-mem` is the idle allowance, not the whole cache; say so once.
    if (quiet) return budget;
    log.info("[hot-cache] SSD-first budget {d} MB = one session at the working context ({d} MB) + {d} MB idle (--prefix-cache-mem {d} MB = the IDLE allowance on this arch; 0 = no idle entries)\n", .{
        budget >> 20,
        ctx_kv >> 20,
        (budget -| ctx_kv) >> 20,
        requested >> 20,
    });
    return budget;
}

/// Impure wrapper for the model-load site (`model_load.doLoadOnInferenceThread`,
/// reached through the LoadParams/LoadRequest resolver pointer — the scheduler
/// deliberately has no server.zig import): the weights are resident there, so
/// `mlx_get_active_memory` is honest. Logs one line when the clamp bites, and publishes the
/// answer so the auto-context sizer stops reserving a budget the cache never got.
/// The hot-cache reserve the context is sized against at load time on the RAM-first arm: a
/// constant (the server's own `--prefix-cache-mem` default), never the ask. Reading the ask
/// let a 60GB ask collapse the advertised context to 870 tokens; context is the primary
/// claimant and the cache the residual.
pub const CTX_SIZING_CACHE_RESERVE: u64 = 2 * 1024 * 1024 * 1024;

/// The previous context-sizing cache reserve: the raw `--prefix-cache-mem` ask. Kept for
/// ungated archs so their advertised `context_length` does not move. None when RAM retention
/// is off or the model's hot cache never loads.
fn legacyPrefixCacheAsk(config: *const model_mod.ModelConfig) u64 {
    if (launch_state.prefix_cache_capacity == 0 or !launch_state.prefix_cache_ram_enabled) return 0;
    if (!prefix_cache_mod.HotPrefixCache.shouldUse(config, launchCheckpointStride(config) > 0)) return 0;
    return launch_state.prefix_cache_mem_bytes; // legacy_ask_read
}

/// An arch whose auto context is the largest one its request bill admits, and that has none pinned yet.
/// Flash-Next's advertised context from the largest one its bill admits: within the measured range the bill
/// (at least 1.1x the live peak) is the one reserve, so no margin goes on top; past it the margin stays.
fn billedAdvertisedContext(config: *const model_mod.ModelConfig, memory_ctx: u32) u32 {
    const measured: u32 = @intCast(@min(memory_ctx, MEASURED_NET_MAX_TOKENS) / 1024 * 1024);
    const ctx = @max(safeAutoContext(memory_ctx), measured);
    return if (config.contextCap() > 0) @min(ctx, config.contextCap()) else ctx;
}

fn billedAutoContext(config: *const model_mod.ModelConfig) bool {
    return config.longCtxGated() and manualContext(config) == 0 and config.pinned_context == 0;
}

/// The context the RAM-first clamp bills, through the one shared pure resolver.
fn ramFirstContextForLoad(config: *const model_mod.ModelConfig, kv_bits: u64, active_mem: u64, chunk: u32) u32 {
    // The reading the advertised context is priced on (`computeMemoryContext`).
    const ceiling = currentGpuMemoryCeiling(active_mem);
    if (billedAutoContext(config)) return billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return resolvedContextForLoad(
        manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        ctxCacheShare(ceiling, active_mem, ctxSizingCacheReserve(config)),
        prefillTransientReserve(config, kv_bits, chunk),
        sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

/// The hot-cache ask when nobody named one: `session` (`OneSession.ask`), never under 2 GB. Below
/// one session the cache keeps only a prefix of the longest conversations, the ones whose reuse
/// saves the most prefill. Any other ask (an operator's, even one equal to the default) stands.
pub fn defaultPrefixCacheAsk(requested: u64, explicit: bool, session: u64) u64 {
    if (explicit or requested != launch_state.PREFIX_CACHE_MEM_DEFAULT) return requested;
    return @max(requested, session);
}

/// `defaultPrefixCacheAsk`, unless the arch pins its own unnamed ask (`unnamedCacheAsk`).
pub fn defaultPrefixCacheAskFor(config: *const model_mod.ModelConfig, requested: u64, explicit: bool, session: u64) u64 {
    if (archHook("unnamedCacheAsk", u64, config, .{ requested, explicit })) |ask| return ask;
    return defaultPrefixCacheAsk(requested, explicit, session);
}

/// Bytes one cached session at `ctx_tokens` holds: the capacity a request there reserves (one
/// widest rung past it, `reservedCacheTokens`), the rings, every ring checkpoint an entry keeps,
/// and the SSM checkpoints a cold prefill of that length retains.
pub fn oneSessionEntryBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ctx_tokens: u64, chunk: u64) u64 {
    const ring = config.swaRingBytes() +| @as(u64, prefix_cache_mod.RING_CHECKPOINT_MAX) *| config.swaRingCheckpointBytes();
    return sessionBytesPerToken(config, kv_bits) *| (ctx_tokens +| @as(u64, PREFILL_CHUNK_LADDER[0])) +|
        config.qsaRingBytes() +| kvBytesPerTokenAtBits(ring, kv_bits) +| retainedSsmCheckpointBytes(config, ctx_tokens, 0, chunk);
}

/// What an unnamed hot-cache budget grows toward, and the room the machine leaves it.
pub const OneSession = struct {
    /// One cached session at the working context (`oneSessionEntryBytes`).
    session: u64,
    /// The ceiling less the weights, `claim` and `bill`.
    room: u64,
    /// Admission's bill for a cold prompt that fills the working context.
    bill: u64,
    /// Page cache that must stay resident beside the weights.
    claim: u64,

    /// The session when the room holds it. Else the room, at most half the bill: a session that
    /// outgrows the cache is trimmed by a real copy beside the entry it replaces and its live KV.
    pub fn ask(self: OneSession) u64 {
        if (self.session <= self.room) return self.session;
        return @min(self.room, self.bill / 2);
    }
};

/// `claim` (`pageCacheClaims`) is billed as GPU memory: the
/// wired KV would otherwise evict the rows every decode step gathers. `chunk` is the width the
/// clamp reserves, so a full cache still admits a cold full-context prompt there.
pub fn oneSessionFor(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, claim: u64, ctx_tokens: u64, chunk: u64) OneSession {
    const bill = prefillNeededAtChunk(config, ctx_tokens, 0, kv_bits, chunk, .{ .mtp_on = mtpHeadDefaultOn(config) });
    return .{
        .session = oneSessionEntryBytes(config, kv_bits, ctx_tokens, chunk),
        .room = ceiling -| (active_mem +| claim +| bill),
        .bill = bill,
        .claim = claim,
    };
}

fn logOneSessionAsk(ask: u64, ctx_tokens: u64, one: OneSession) void {
    log.info("[hot-cache] budget {d} MB for one session at the working context ({d} tokens, {d} MB; room {d} MB beside the weights, {d} MB of n-gram page cache and a full-context prompt's {d} MB) — --prefix-cache-mem overrides\n", .{
        ask >> 20, ctx_tokens, one.session >> 20, one.room >> 20, one.claim >> 20, one.bill >> 20,
    });
}

/// `revise` marks a post-load re-clamp (#364): the cache's own resident bytes come off the
/// machine read so it never bills itself, and the budget lines stay quiet.
pub fn prefixCacheMemForLoad(config: *model_mod.ModelConfig, requested: u64, revise: scheduler_mod.BudgetRevise, idle_out: *u64) u64 {
    // RAM-first default: no idle allowance. Written first so every early return carries it.
    idle_out.* = 0;
    var active_mem: usize = promisedActive(gpu_mem.activeBytes(), config);
    active_mem -|= @as(usize, @intCast(@min(revise.exclude_bytes, std.math.maxInt(usize))));
    const kv_bits: u64 = defaultKvBits(config);
    // A load on the ledger: what its RAM tier keeps is what the model parks on the ledger's lines, which admission
    // releases before a request that does not fit beside it (`static_bill.admit`); the ask stands as given.
    if (config.static_ledger != null) {
        publishResolvedPrefixCacheMem(requested);
        return requested;
    }
    // Arch gate: the budget resolver changed three inputs at once (static ceiling, the
    // load-time context resolver, the floor-width reserve), all measured on qwen4_exp alone.
    // Ungated is the previous `prefixCacheMemForLoad`.
    if (!config.longCtxGated()) {
        const chunk: u64 = pinPrefillChunk(config);
        const ctx_tokens: u64 = getEffectiveContextLength(config);
        const ceiling = currentGpuMemoryCeiling(active_mem);
        // `statePerTokenBilled` is 0 off qwen4_exp.
        const ctx_kv: u64 = (kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(config)) *|
            ctx_tokens +| slotRingBytes(config, kv_bits);
        // Context sizing and the chunk pin read the raw ask, so neither moves with this one.
        const one = oneSessionFor(config, kv_bits, ceiling, active_mem, pageCacheClaims(), ctx_tokens, chunk);
        const ask = defaultPrefixCacheAskFor(config, requested, launch_state.prefix_cache_mem_source != .default, one.ask());
        const clamped = clampedPrefixCacheMem(
            ask,
            ceiling,
            active_mem,
            ctx_kv,
            prefillTransientReserve(config, kv_bits, chunk),
        );
        publishResolvedPrefixCacheMem(clamped);
        if (revise.quiet) return clamped;
        if (ask != requested) logOneSessionAsk(ask, ctx_tokens, one);
        if (ask > 0 and clamped < ask) {
            log.info("[hot-cache] budget clamped {d} -> {d} MB (weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{ ask >> 20, clamped >> 20 });
        } else if (requested == 0) {
            log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{clamped >> 20});
        }
        return clamped;
    }
    // SSD-first takes the budget before the RAM-first plan: its resident entry IS the live KV.
    const ssd_chunk: u64 = pinPrefillChunk(config);
    const planning = ceilingNow().planning();
    // Not `getEffectiveContextLength`: on an auto boot it is still unpinned here.
    const ssd_ctx_kv: u64 = ssdFirstSessionKvBytes(config, kv_bits, planning, active_mem, @intCast(ssd_chunk));
    // Static ceiling on both arms (the budget is a property of the machine), and the clamp
    // reserve at the same width `planHotCache` reserves for: the ladder floor on an arch that
    // re-bills per request. The session is billed at the pinned width, the budget at the floor.
    const ssd_clamp_reserve: u64 = prefillTransientReserve(config, kv_bits, clampReserveWidth(config, @intCast(ssd_chunk)));
    if (ssdFirstBudgetForLoad(config, requested, planning, active_mem, ssd_ctx_kv, ssd_clamp_reserve, idle_out, revise.quiet)) |b| return b;
    // Pin first, then hand the pinned width in as the override.
    const pinned: u32 = pinPrefillChunk(config);
    // Not `getEffectiveContextLength`: still a placeholder on an auto boot.
    const ctx_tokens = ramFirstContextForLoad(config, kv_bits, active_mem, pinned);
    // Static ceiling, not the live one: the budget must be reproducible boot to boot.
    const one = oneSessionFor(config, kv_bits, planning, active_mem, pageCacheClaims(), ctx_tokens, clampReserveWidth(config, pinned));
    const ask = defaultPrefixCacheAskFor(config, requested, launch_state.prefix_cache_mem_source != .default, one.ask());
    const plan = planHotCache(
        config,
        kv_bits,
        planning,
        active_mem,
        ctx_tokens,
        sizerCtxKvBytes(config, kv_bits),
        ask,
        pinned,
    );
    publishResolvedPrefixCacheMem(plan.budget);
    if (revise.quiet) return plan.budget;
    // With no declared limit, say so when free RAM binds below the working set right now, but do not shrink the budget.
    const runtime: u64 = currentGpuMemoryCeiling(active_mem);
    if (runtime < planning) {
        const free_gb = @as(f64, @floatFromInt(runtime -| active_mem)) / (1024.0 * 1024.0 * 1024.0);
        log.info("[hot-cache] budget {d} MB (the working set); free at load {d:.1} GB — admission will evict as needed\n", .{ plan.budget >> 20, free_gb });
    }
    if (ask != requested) logOneSessionAsk(ask, ctx_tokens, one);
    if (ask > 0 and plan.budget < ask) {
        log.info("[hot-cache] budget clamped {d} -> {d} MB (chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ ask >> 20, plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    } else if (requested == 0) {
        log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    }
    return plan.budget;
}

/// The SSD bytes one cached token costs this model at these settings, from the serialized geometry:
/// the KV rows at the served width, the one pooled QSA history the entry writes, and the MTP head's KV
/// and history where the head is on. Execution state (the QSA score bank) is
/// RAM-only and never enters it. A recurrent state is kept on every `POINT_GRID` tokens, so its share per token
/// is billed; DFlash2's window and MiMo's rings are fixed per entry.
pub fn diskBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("diskTokenBytes", u64, config, .{kv_bits})) |bytes| return bytes;
    const points = (config.ssmCheckpointBytes() +| kv_disk_cache.POINT_GRID - 1) / kv_disk_cache.POINT_GRID;
    const rows = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| config.qsaHistoryBytesPerToken() +| points;
    if (arch_config.fact(config, "kda_state") or !config.longCtxGated() or !mtpHeadDefaultOn(config)) return rows;
    const layers = config.attnCacheLayerCount();
    if (layers == 0) return rows;
    return rows +| mtpHeadKvBytesPerToken(config) +| config.qsaHistoryBytesPerToken() / layers;
}

/// The context the SSD budget is sized for: the model's pinned served context (`pinAutoContext`, idempotent
/// and the one startup and `/v1/load-model` run anyway), so the Allocating line, `/props` and `/v1/models`
/// name the same number. The weights are resident at this point, so the memory read is the one they would take.
pub fn diskContextForLoad(config: *model_mod.ModelConfig) u64 {
    return pinAutoContext(config);
}

/// The SSD budget the model gets at load, in bytes (0 = tier off); logs the `Allocating` line, or why
/// there is none (`quiet`: neither). Runs on the inference thread beside `prefixCacheMemForLoad`.
/// `held` is what this model's tier already occupies under `dir`: it counts as available, or a restart on a
/// nearly full volume would evict what the last boot stored.
/// The SSD tier's default ask sizes for this many remembered conversations when no byte budget is given. It is a
/// sizing term of the formula, not a retention limit: the cache keeps what its byte budget holds.
pub const default_disk_sizing_entries: u32 = 32;

pub fn prefixCacheDiskForLoad(config: *model_mod.ModelConfig, dir: []const u8, held: u64, quiet: bool) ?disk_placement.DefaultDiskBudget {
    const kv_bits = defaultKvBits(config);
    const bpt = diskBytesPerToken(config, kv_bits);
    const ask = diskAsk();
    const ctx = if (ask.explicit()) 0 else diskContextForLoad(config);
    // An unreadable volume is no reason to refuse: the tier re-checks before every store.
    const free: u64 = if (disk_placement.volumeSpaceNear(dir)) |v| v.free else std.math.maxInt(u64);
    var buf: [384]u8 = undefined;
    const sizing_entries = if (ask.explicit()) 0 else default_disk_sizing_entries;
    const plan = disk_placement.resolveDiskBudget(ask.explicit(), ask.bytes, sizing_entries, ctx, bpt, free, held) orelse {
        if (!quiet) log.info("{s}\n", .{disk_placement.diskOffLine(&buf, free, dir, if (ask.explicit() and ask.bytes == 0) ask.sourceName() else null)});
        return null;
    };
    if (!quiet) log.info("{s}\n", .{disk_placement.allocatingDiskLine(&buf, plan, sizing_entries, ctx, bpt, dir, ask.sourceName())});
    return plan;
}

/// The width a ladder rung actually forwards at for this prompt.
pub fn widthForRung(cfg: *const model_mod.ModelConfig, seq: u64, rung: u32) u32 {
    return @intCast(rungWidth(cfg, seq, rung, cfg.longCtxGated()));
}

/// The largest context this model's per-token footprint fits under the ceiling now (`currentGpuMemoryCeiling`), ignoring the
/// checkpoint's own maximum.
/// A context pinned at load outlives any lease: the lent decoder pools are in use (`promisedActive`).
pub fn computeMemoryContext(config: *const model_mod.ModelConfig) u32 {
    const active_mem: usize = gpu_mem.activeBytes();
    return memoryContextAt(config, currentGpuMemoryCeiling(active_mem), promisedActive(active_mem, config));
}

/// `computeMemoryContext` at one reading of the ceiling and MLX's active memory.
pub fn memoryContextAt(config: *const model_mod.ModelConfig, ceiling: u64, active_mem: u64) u32 {
    // `total_ctx = 0` asks for the unshrunk cap: the widest forward any prompt can run.
    const chunk: u64 = if (config.static_prefill_chunk != 0) config.static_prefill_chunk else blk: {
        const b = chunkBoundsOf(config);
        break :blk @intCast(prefill_plan.effectivePrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            0,
            config.has_sliding_window,
            config.isMoe(),
            config.longCtxGated(),
            config.pinned_prefill_chunk,
            checkpointStrideBase(config),
            b.max_given,
        ));
    };
    return memoryContextAtChunk(config, defaultKvBits(config), ceiling, active_mem, chunk);
}

/// `memoryContextAt` for a given prefill width, before the checkpoint's position cap.
pub fn memoryContextAtChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    if (config.num_attention_heads == 0) return 16384;
    // A load on the ledger reads no allocator: the context its seal fixed in closed form (0 before it).
    if (config.static_ledger) |l| if (ledgerArch(config)) return l.context.load(.acquire);
    // Flash-Next advertises the context its own request bill admits at the floor rung, from the
    // headroom admission reads (the writers' host bytes included), so the two cannot disagree.
    if (config.longCtxGated()) {
        return maxSushiContextAtWidth(config, kv_bits, contextBudget(config, ceiling, active_mem), null, .{ .mtp_on = mtpHeadDefaultOn(config) });
    }
    if (archHook("memoryContext", u32, config, .{ kv_bits, ceiling, active_mem, chunk })) |ctx| return ctx;
    //   KV cache: the arch's own caching-layer count and K/V widths, billed at the active kv-quant width.
    const per_tok: u64 = sessionBytesPerToken(config, kv_bits);
    return safeContextForBudget(
        // Real reachable ceiling, so auto-context shrinks under external memory pressure (#64).
        ceiling,
        active_mem,
        // The hot prefix cache fills to this cap over a session, and a prefill has to land on
        // top of whatever context we report. `CTX_SIZING_CACHE_RESERVE`, not the resolved
        // budget and not the ask: the ask starved the context, the resolved budget was a
        // one-step loop. Gated: off the gate this is the raw ask, so `/v1/models` is unchanged.
        ctxCacheShare(ceiling, active_mem, ctxSizingCacheReserve(config)) +| prefillTransientReserve(config, kv_bits, chunk),
        per_tok,
        // 0 = do not clamp to the checkpoint's max here; the caller applies it after the margin.
        0,
    );
}

/// The share of the room `reserve` may claim: the context is the primary claimant, so the cache never takes more than half.
pub fn ctxCacheShare(ceiling: u64, active_mem: u64, reserve: u64) u64 {
    return @min(reserve, admissionAvailable(ceiling, active_mem) / 2);
}

/// The cache reserve the context sizer bills. Gated: the ask-independent constant. Ungated:
/// the raw `--prefix-cache-mem`. Both load-time wrappers must pass the same value.
pub fn ctxSizingCacheReserve(config: *const model_mod.ModelConfig) u64 {
    if (archHook("cacheReserve", u64, config, .{})) |reserve| return reserve;
    if (launch_state.prefix_cache_capacity == 0 or !launch_state.prefix_cache_ram_enabled) return 0;
    return if (config.longCtxGated()) CTX_SIZING_CACHE_RESERVE else legacyPrefixCacheAsk(config);
}

/// Pure memory model behind checkAttentionMemory. All quantities in bytes,
/// 25% safety margin included. `chunk` must be the SAME prefill chunk
/// generate.zig will pick (prefill_plan.effectivePrefillChunk) so the
/// admission guard and the real prefill cannot drift. Terms:
///   - kv: persistent for the request; billed at the ACTIVE kv-quant width
///     (+0.5 bit/elem group scale/bias overhead when quantized), not a
///     hardcoded fp16.
///   - scores: the composed-SDPA scratch [heads, chunk, seq] — materialized
///     only for head_dims no fused kernel covers (transformer.
///     prefillHeadDimFused: <= 128 via MLX, 256 via sushi_attn_p256 — unfused
///     only for an exotic dim).
///     Bounded to ~one layer by the adaptive eval cadence
///     (transformer.prefillEvalCadence).
///   - dequant: dense-fp16 rebuild of the FULL quantized cache each layer
///     (KVCache.denseView under --kv-quant).
///   - mlp: QKV/MLP transient envelope; ~3 layers coexist between eval
///     points, and it is CHUNK-bounded, never seq-scaled — the old
///     8×seq×ffn envelope over-billed a 255K prompt by ~60 GB and rejected
///     requests that fit comfortably (PR #69).
///
/// `attn_keys` is how many keys one query actually reads (config.
/// prefillAttnKeys): `seq` for dense causal attention, a much smaller bound for
/// a sparse arch. It scales the SCORE term only — KV/dequant are storage, and
/// a sparse reader still stores every latent it might later attend to.
/// `kv_per_tok` is the whole-model DENSE (f16) KV bytes for one token —
/// `ModelConfig.kvBytesPerToken()`. It replaced a `layers` parameter because
/// neither the layer count nor the per-head width is uniform once an arch
/// interleaves linear-attention layers or stores keys wider than values.
///
/// `hdim` and `score_hdim` are two DIFFERENT widths and only coincide on a
/// symmetric arch. `hdim` is the STORED width the quantized-KV dequant
/// transient is read at; `score_hdim` is the width the score is contracted at
/// (`ModelConfig.prefillScoreHeadDim`), which is what decides whether a fused
/// kernel exists — MLA scores over 192 while storing values at 128, and billing
/// the score term against `head_dim` 128 declared it fused and billed ZERO for
/// a composed path that really does materialize [heads, chunk, seq].
/// KV bytes for ONE token at the width the cache actually STORES. `dense` is
/// `ModelConfig.kvBytesPerToken()` — the arch's own caching-layer count and its
/// own K and V widths, at fp16. A quantized cache stores `kv_bits` per element
/// plus the group scale/bias pair, which is the `+1` in `(2·bits + 1)/32`
/// (~0.5 bit/elem at group 64 with bf16 params).
///
/// Both the auto-context sizer and the prefill admission guard bill through
/// here. The sizer used to bill fp16 unconditionally, so a `--kv-quant 4`
/// server reported — and served — under a third of the context it can hold.
pub fn kvBytesPerTokenAtBits(dense: u64, kv_bits: u64) u64 {
    if (kv_bits >= 16) return dense;
    return dense * (2 * kv_bits + 1) / 32;
}

/// Context-INDEPENDENT bytes one live slot holds beside its per-token KV: the
/// qwen4 QSA raw-key ring (not kv-quantized) and a ringed sliding layer's
/// retained window plus every checkpoint a slot holds (`SLOT_RING_CHECKPOINTS`;
/// stored like any other cache row, so they follow `kv_bits`).
/// Every sizer that used to add `qsaRingBytes` adds this instead — a second
/// per-slot constant billed at only some of them is the under-bill class.
pub fn slotRingBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("slotRing", u64, config, .{kv_bits})) |bytes| return bytes;
    const swa = config.swaRingBytes() +| prefix_cache_mod.SLOT_RING_CHECKPOINTS *| config.swaRingCheckpointBytes();
    return config.qsaRingBytes() +| kvBytesPerTokenAtBits(swa, kv_bits) +| batchedDecodeRowsBytes(config) +|
        ringAppendCopyBytes(config, kv_bits);
}

/// What a decode copies of a kv-quantized ring on MLX: a sliding layer's ring keeps its rows, so its scale and bias
/// buffers can sit off MLX's page grid in a buffer MLX never donates, and each append copies them; a forward's old
/// buffers live until its command buffer completes, so every sliding layer's at once (`mlx_pages.offGridCopyBytes`).
pub fn ringAppendCopyBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    const rows = config.swaRingTokens();
    if (rows == 0 or kv_bits >= 16 or cooler_side.onEngine(config)) return 0;
    var total: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (config.isGlobalLayer(li)) continue;
        const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
        const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
        total +|= ringLayerCopyBytes(rows, k, v, kv_bits);
    }
    return total;
}

/// PURE: one sliding layer's `ringAppendCopyBytes`, its `rows` of keys `k` and values `v` dense bytes a row: the codes,
/// then the BF16 scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
pub fn ringLayerCopyBytes(rows: u64, k: u64, v: u64, kv_bits: u64) u64 {
    const pages = @import("mlx_pages.zig");
    var total: u64 = 0;
    for ([_]u64{ k * kv_bits / 16, v * kv_bits / 16, k / 64, k / 64, v / 64, v / 64 }) |part| total +|= pages.offGridCopyBytes(rows *| part);
    return total;
}

/// What the other rows of a batched decode hold beside this slot's tick; zero where decode does not batch.
pub fn batchedDecodeRowsBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("decodeRows", u64, config, .{}) orelse 0;
}

/// The chunk-independent floor every prefill pays: MLX runtime scratch, the
/// KV cache's proportional capacity growth (old + new buffer coexist across a
/// grow), and the graph live-set no other term models. MEASURED as the
/// intercept of peak-above-steady-state against the chunk. It
/// does NOT scale with the weights — a dense bf16 checkpoint pays it too — so
/// it is billed as what it measures as: a constant.
pub const PREFILL_RUNTIME_FLOOR_BYTES: u64 = 512 * 1024 * 1024;

/// Prompt length up to which Flash-Next's summed terms stand without a net: measured at least a tenth over
/// the live peak (engine-memory-admission.md#bill-net). Past it the bill keeps the quarter its terms were fitted under.
const MEASURED_NET_MAX_TOKENS: u64 = 86_016;

/// The net the bill adds over its summed terms, in sixteenths (16 = none, 20 = the quarter). Sushi Cooler owns its
/// memory, so its bill is the exact bytes plus `BILL_MARGIN_BYTES`, never a net.
fn billUplift16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    if (cooler_side.onEngine(config)) return 16;
    return fittedNet16ths(config, seq);
}

/// The net the fitted transient terms were measured under; a chunk's cost keeps it until those terms are exact.
fn fittedNet16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    return if (config.longCtxGated() and seq <= MEASURED_NET_MAX_TOKENS) 16 else 20;
}

/// The one safety margin a Sushi Cooler bill carries, added once to its exact bytes: allocator granularity and the
/// small tensors no term names. Fixed, since none of that scales with the context.
pub const BILL_MARGIN_BYTES: u64 = 256 << 20;

/// The margin a request's or a chunk's bill adds: Cooler's one named margin; an MLX bill's net is inside its terms.
pub fn billMargin(config: *const model_mod.ModelConfig) u64 {
    return if (cooler_side.onEngine(config)) BILL_MARGIN_BYTES else 0;
}

/// How many MoE layers' gather-sort expansions coexist between eval points.
/// Mirrors `Trunk.MOE_EVAL_EVERY_N_LAYERS` — the MoE prefill loop evals
/// every 4th layer, so 4 layers' worth is what the peak holds.
const MOE_PREFILL_COEXIST: u64 = trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT;

/// What a warm turn already holds. A RAM hot-cache restore hands the slot the entry's KV
/// buffers without allocating another copy, so `available` is already net of them and
/// billing them again refused a 786k warm turn whose own entry was resident. KV only: the
/// QSA history is privatised on restore. Credited only while the prefix fits the destination
/// capacity (a grow allocates a fresh buffer beside the protected entry).
pub const WarmPrefix = struct {
    /// Prompt rows the hot cache restored. 0 = cold.
    matched_tokens: u64 = 0,
    /// Tokens of capacity the restored buffers hold (`KVCache.residentCapacityTokens`). The
    /// connection thread passes 0 and defers the warm decision to the inference thread.
    capacity_tokens: u64 = 0,
    /// Did the restore check out its entry (`prefix_cache.upFrontTakeEligible`, or `checkoutRestored`)? A shared restore
    /// is copied whole by the first append, so crediting it is an under-bill.
    will_donate: bool = false,
    mtp_on: bool = false,
    /// KDA checkpoints a GLM request keeps for the prefix cache. Only the inference thread's
    /// admission pass bills them, and it keeps fewer rather than refuse.
    checkpoints: u32 = 0,
    /// The prefill moves each checkpoint to SSD as it is produced and frees the RAM copy, so at most
    /// `glm5_prefix.checkpoint_ram_held` states are in RAM at once.
    released: bool = false,
    /// The request takes a thought point mid-decode: one more checkpoint state, held to its commit.
    thought: bool = false,

    /// Rows of KV this request will not allocate: the capacity of the buffers it takes over, which it writes in place
    /// past the rows it shares (a partial take's too: the record drops the rows past its keep, the slot keeps the
    /// buffers), up to its reservation. The cache bills those buffers until the slot ends. The grow's own cost is
    /// `reserved - credited` plus `PrefillRequestTerms.grow_coexist_bytes`. `will_donate` gates the whole credit.
    pub fn creditedRows(self: WarmPrefix, reserved: u64) u64 {
        if (!self.will_donate) return 0;
        if (self.matched_tokens == 0) return 0;
        return @min(self.capacity_tokens, reserved);
    }

    /// Does this append grow the buffers at all? The per-layer grow fires on `offset + new_len
    /// > capacity`; a reservation above the prompt allocates nothing by itself.
    pub fn grows(self: WarmPrefix, seq: u64) bool {
        if (!self.will_donate or self.matched_tokens == 0) return false;
        return seq > self.capacity_tokens;
    }

    /// Does the reservation outgrow restored buffers that hold the whole prompt? Then no append
    /// in the prefill grows them; `KVCache.growToReservation` does, before the first chunk.
    pub fn decodeOutgrows(self: WarmPrefix, seq: u64, reserved: u64) bool {
        if (self.matched_tokens == 0) return false;
        return seq <= self.capacity_tokens and reserved > self.capacity_tokens;
    }
};

/// PURE: the most KV-caching layers that fall inside one window of `window` consecutive layers,
/// i.e. how many old buffers can be alive at once at that eval cadence.
pub fn attnLayersPerEvalWindow(config: *const model_mod.ModelConfig, window: u32) u32 {
    const n = config.num_hidden_layers;
    if (window == 0 or n == 0) return 0;
    if (window >= n) return config.attnCacheLayerCount();
    var best: u32 = 0;
    var start: u32 = 0;
    while (start + window <= n) : (start += 1) {
        var count: u32 = 0;
        var i: u32 = start;
        while (i < start + window) : (i += 1) {
            if (config.isKvPerTokenLayer(i)) count += 1;
        }
        if (count > best) best = count;
    }
    return @min(best, config.kvPerTokenLayerCount());
}

/// PURE: bytes of OLD KV buffer alive beside the new ones while a warm append grows the cache.
/// `growQuantBuf` drops our reference to the old buffer at once, but the graph node holds it
/// until it EVALUATES, so the coexistence window is the prefill loop's eval cadence rather than
/// the size of the cache. A forward narrower than `prefillEvalCadenceApplies` runs one eval for
/// the whole layer loop and therefore does pay the whole old cache.
fn growCoexistBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix, seq: u64, reserved: u64, kv_per_tok: u64) u64 {
    if (warm.grows(seq)) return oldBuffersInEvalWindow(config, warm.capacity_tokens, seq -| warm.matched_tokens, kv_per_tok);
    if (warm.decodeOutgrows(seq, reserved)) {
        // The prefill grows each layer first (`KVCache.growToReservation`), one eval at a
        // time; a share's old rows stay the entry's.
        return if (warm.will_donate) oldBuffersInEvalWindow(config, warm.capacity_tokens, 1 << 20, kv_per_tok) else 0;
    }
    // An SSD restore installs each layer at exactly its restored rows, so the first append grows
    // it beside the restored buffer. A ringed arch's admission never sees the restore (it bills a
    // warm request cold), so with a disk tier it bills that coexistence at the prompt's length.
    if (diskTierOn(config) and config.swaRingTokens() > 0 and !config.longCtxGated())
        return oldBuffersInEvalWindow(config, seq, seq, kv_per_tok);
    return 0;
}

/// Bytes of `tokens`-row old buffers alive beside their grown copies: one eval window of the
/// caching layers when a `span`-wide forward runs the cadence, every caching layer otherwise.
fn oldBuffersInEvalWindow(config: *const model_mod.ModelConfig, tokens: u64, span: u64, kv_per_tok: u64) u64 {
    // The layers `kv_per_tok` is the sum over, not every caching layer: on a
    // ringed arch those are nine of forty-eight.
    const attn = config.kvPerTokenLayerCount();
    if (attn == 0) return 0;
    const window: u32 = if (trunk.Trunk.prefillEvalCadenceApplies(@intCast(@min(span, 1 << 20))))
        attnLayersPerEvalWindow(config, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS)
    else
        attn;
    if (window == 0) return 0;
    // The old buffer's own size, spread over the layers that cache.
    return tokens *| kv_per_tok / attn *| window;
}

/// Per-request bytes that scale with the prompt rather than the chunk. Each says the phase that holds it
/// (`requestPhases`): both, the prefill chunk's alone, or the decode step's alone.
pub const PrefillRequestTerms = struct {
    /// Both phases. Cache capacity reserved at admission beyond `seq * kv_per_tok`: the generation headroom
    /// plus a chunk of slack, so no buffer grows during the prefill (#353).
    reserved_kv_bytes: u64 = 0,
    /// Both phases. Per-request state the arch keeps outside the KV cache (the qwen4_exp QSA indexer history), at its reserved size.
    state_bytes: u64 = 0,
    /// Both phases (the checkpoints go to the prefix cache with the request's end). SSM checkpoints the prefill is still
    /// holding when it reaches its last chunk.
    checkpoint_bytes: u64 = 0,
    /// Bytes of the KV terms above already resident in the buffer the restore handed this slot
    /// (`WarmPrefix`). KV only; subtracted once, in `prefillMemoryNeeded`.
    shared_resident_bytes: u64 = 0,
    /// The prefill phase's. Old KV buffers that coexist with the new ones while a warm append, or the grow to the
    /// reservation before it, GROWS the cache. Zero when nothing grows, and on every arch that
    /// does not reserve its capacity.
    grow_coexist_bytes: u64 = 0,
    /// The decode phase's. What a decode step's regrow holds beside the grown cache at its peak (`decodeRegrowBytes`), read
    /// from the capacity the restore holds: MLX, where a request under the reservation floor does not reserve its whole reply.
    decode_regrow_bytes: u64 = 0,
    /// The decode phase's. What the request's commit holds beside its cache when it cuts every buffer to the rows it used
    /// (`commitTrimBytes`): Sushi Cooler.
    commit_trim_bytes: u64 = 0,
    /// Both phases.
    qsa_ring_bytes: u64 = 0,
    /// Both phases.
    mtp_head_kv_bytes: u64 = 0,
    /// Both phases. The DFlash2 assistant's window and capture rows (`dflashRequestBytes`).
    dflash_bytes: u64 = 0,
    /// The bill's net over the summed terms, in sixteenths (20 = the historical quarter; 16, none, on Sushi Cooler).
    uplift_16ths: u64 = 20,
    /// The dense rebuild ONE quantized-KV layer really makes at this prompt
    /// length (`kvDequantScratchBytes`). Zero = the generic
    /// `2 · seq · kv_heads · hdim · 2` below, which is exact for every arch
    /// whose caching layers share one head count and one width.
    dequant_scratch_bytes: u64 = 0,
    /// The decode phase's. The request's last key, which a decode step's dense KV rebuild reads up to.
    decode_keys: u64 = 0,
    /// The decode phase's. The dense rebuild of a packed cache one decode forward makes (`decodeForwardRows` wide), priced
    /// as the prefill's is (`kvDequantScratchBytes`); zero = the generic rebuild of the keys below
    /// `DECODE_REBUILD_KEYS_MAX`.
    decode_dequant_scratch_bytes: u64 = 0,
};

/// What a request holds at the peak of each of its two phases, each phase's bytes whole (the terms both hold included).
/// The prefill never coexists with a decode regrow or round: the chunk's buffers are freed before the first decode step,
/// which grows the cache ahead of its forward (`KVCache.growAhead`). The request needs the larger of the two.
pub const RequestPhases = struct {
    prefill: u64,
    decode: u64,

    pub fn peak(self: RequestPhases) u64 {
        return @max(self.prefill, self.decode);
    }

    /// The decode phase is the dearer one (a tie is the prefill's).
    pub fn decodeWins(self: RequestPhases) bool {
        return self.decode > self.prefill;
    }
};

/// Bytes added to a request's phases after the net (`PrefillRequestTerms.uplift_16ths`): what the forward-width terms
/// `requestHeldBytes` prices past `prefillMemoryNeeded` hold in the prefill chunk alone, and what both phases hold.
pub const PhaseExtras = struct {
    prefill: u64 = 0,
    decode: u64 = 0,
    both: u64 = 0,
};

/// The request's bill by phase, the one owner of the split. Held through both phases: the cache at its last row
/// (`kv`, `reserved_kv_bytes`), the out-of-cache state, the SSM checkpoints, the QSA rings, the MTP head's cache, DFlash2's
/// window and MLX's runtime floor. The prefill phase adds what a chunk holds: its forward's envelope, the score sheet,
/// the dense KV rebuild, the dequantized GEMM weights and the old cache buffers a warm grow holds (`grow_coexist_bytes`).
/// The decode phase adds the larger of the cache's regrow (`decode_regrow_bytes`, MLX) or its commit's trim copy
/// (`commit_trim_bytes`, Sushi Cooler) and a decode forward: a speculative
/// round's transient (`round_bytes`) or a one-row envelope, with the forward-width terms (`forwardWidthBytes`, the dense KV
/// rebuild among them) at the request's last key. The trunk's regrow finishes before the step's forward is built and the
/// head's runs in the draft that precedes the verify, so neither holds the other's buffers.
pub fn requestPhases(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms, extra: PhaseExtras) RequestPhases {
    // A forward is never wider than the prompt: a prompt shorter than the
    // chunk runs ONE seq-wide forward, so the per-chunk transient envelope
    // scales with min(chunk, seq) — billing the raw chunk cap rejected a
    // 31-token prompt for "needing" 6.2 GB on a memory-squeezed host
    // (live 2026-07-14). No-op for prompts >= one chunk.
    const fwd: u64 = @min(chunk, @max(seq, 1));
    const kv_bytes: u64 = seq * kvBytesPerTokenAtBits(kv_per_tok, kv_bits);
    const scores: u64 = if (!trunk.prefillHeadDimFused(@intCast(score_hdim))) heads * fwd * @min(attn_keys, seq) * 2 else 0;
    const dequant: u64 = if (kv_bits >= 16) 0 else if (req.dequant_scratch_bytes > 0)
        req.dequant_scratch_bytes
    else
        2 * seq * kv_heads * hdim * 2;
    const mlp_row: u64 = 8 * @max(hidden, ffn) * 2;
    const mlp: u64 = fwd * mlp_row;
    // The MLP envelope alone is not the whole per-token working set: an arch
    // with its own prefill streams (linear-attention layers, MoE gather-sort
    // expansion — `prefillStreamBytesPerToken`) adds to it. Floored at the
    // historical 3-envelope bill so no arch's admission ever LOOSENS: that
    // figure is conservative on plain attention archs and would be a 33%
    // UNDER-bill on a GatedDeltaNet hybrid.
    const envelope: u64 = @max(3 * mlp, mlp + fwd * stream_per_tok);
    const runtime_floor: u64 = PREFILL_RUNTIME_FLOOR_BYTES;
    // The dequant+GEMM prefill route (verify_moe.prefillDqGemm) materializes
    // a bf16 copy of the weight it is about to multiply plus its transpose,
    // and only at forwards wide enough to take that route. Measured against
    // the route off: ~0 at chunk 8192 where the envelope already dominates.
    const dq_weights: u64 = if (fwd >= trunk.PREFILL_DQ_GEMM_MIN_M) dequant_weights else 0;
    // A decode step is a forward of one row.
    const decode_envelope: u64 = @max(3 * mlp_row, mlp_row + stream_per_tok);
    const common: u64 = kv_bytes + req.reserved_kv_bytes + req.state_bytes + req.checkpoint_bytes +
        req.qsa_ring_bytes + req.mtp_head_kv_bytes + req.dflash_bytes + runtime_floor;
    const chunk_transient: u64 = req.grow_coexist_bytes + scores + dequant + envelope + dq_weights;
    const decode_dequant: u64 = if (kv_bits >= 16) 0 else if (req.decode_dequant_scratch_bytes > 0)
        req.decode_dequant_scratch_bytes
    else
        2 * @as(u64, @min(req.decode_keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2;
    const decode_forward: u64 = decode_envelope + decode_dequant;
    // The one place a warm turn's resident rows leave the bill, inside the net.
    const phases: RequestPhases = .{
        .prefill = (common + chunk_transient -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.prefill + extra.both,
        .decode = @max(
            (common + @max(req.decode_regrow_bytes, req.commit_trim_bytes) -| req.shared_resident_bytes) * req.uplift_16ths / 16,
            (common + decode_forward -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.decode,
        ) + extra.both,
    };
    // The one place a budget is argued about: every term, so `--log-level debug` on a live box
    // names what a chunk's bill is made of instead of leaving it to be re-derived by hand.
    if (log.enabled(.debug)) log.debug("[bill] prefill seq={d} fwd={d} kv={d} reserved={d} state={d} ckpt={d} coexist={d} regrow={d} trim={d} ring={d} mtpkv={d} dflash={d} scores={d} dequant={d} envelope={d} dq={d} floor={d} shared={d} extra={d}/{d}+{d} | prefill phase={d} decode phase={d} won={s}\n", .{
        seq,                    fwd,                     kv_bytes,              req.reserved_kv_bytes, req.state_bytes,       req.checkpoint_bytes,
        req.grow_coexist_bytes, req.decode_regrow_bytes, req.commit_trim_bytes, req.qsa_ring_bytes,    req.mtp_head_kv_bytes, req.dflash_bytes,
        scores,                 dequant,                 envelope,              dq_weights,            runtime_floor,         req.shared_resident_bytes,
        extra.prefill,          extra.decode,            extra.both,            phases.prefill,        phases.decode,         if (phases.decodeWins()) "decode" else "prefill",
    });
    return phases;
}

/// A request's bill: the larger of its two phases (`requestPhases`), with nothing past the forward-width terms
/// `requestHeldBytes` adds.
pub fn prefillMemoryNeeded(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms) u64 {
    return requestPhases(seq, heads, kv_heads, kv_per_tok, hdim, score_hdim, hidden, ffn, kv_bits, chunk, attn_keys, stream_per_tok, dequant_weights, req, .{}).peak();
}

/// Per-TOKEN bytes of prefill working set that live OUTSIDE the MLP envelope,
/// because the arch runs streams the envelope does not model. MEASURED as the
/// slope of peak-above-steady-state against the prefill chunk.
///
/// Two families need it. A linear-attention hybrid holds one chunk-wide q/k/v
/// stream per LINEAR layer — all of them, not the ~3 the eval cadence bounds.
/// A MoE prefill sorts and gathers,
/// which replicates the hidden stream `top_k` times per layer alongside the
/// expert rows, for the 4 layers the MoE eval cadence lets coexist.
///
/// The linear term bills only `cadence + 1` layers: since the conv_state tail is
/// an owned copy evaluated at each cadence point, older layers' chunk inputs are
/// released inside the loop (the old all-layers figure WAS that pin).
///
/// Attention-only archs return 0 and keep exactly the bill they had.
pub fn prefillStreamBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    var per_tok: u64 = 0;
    const linear_layers: u64 = @as(u64, config.num_hidden_layers) -| config.attnCacheLayerCount();
    if (config.linear_num_value_heads > 0 and linear_layers > 0) {
        const qkv: u64 = 2 * @as(u64, config.linear_num_key_heads) * config.linear_key_head_dim +
            @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim;
        const cadence_window: u64 = @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1;
        per_tok += @min(linear_layers, cadence_window) * qkv * 2;
    }
    if (config.isMoe()) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const expansion = MOE_PREFILL_COEXIST * top_k * 2 *
            (@as(u64, config.hidden_size) + config.moe_intermediate_size) * 2;
        // A rate-grouped layer's planes, each as tall as every sorted row, can outgrow the fitted expansion.
        per_tok += @max(expansion, rateGroupedPrefillBytesPerRow(config));
    }
    // A ringed sliding layer stages the WHOLE chunk before it compacts back to
    // its window, so the rows exist for the width of the forward and the
    // per-token KV term (global layers only) does not carry them. Bounded by
    // the same eval-cadence window as the linear term above: older layers'
    // staging is released inside the loop, so five coexist, not thirty-nine.
    per_tok += config.swaStreamBytesPerToken(
        @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1,
    );
    return per_tok;
}

/// What the adaptive sizer asks the headroom for a chunk of `cost`: the quarter the fitted terms were measured under.
fn chunkAsk(_: *const model_mod.ModelConfig, cost: u64) u64 {
    return cost *| 5 / 4;
}

/// Bytes per prefill row an EXL3 MoE layer holds at its down projection (`rate_groups.moePrefill`), f16 over every
/// sorted row: the gate and up inputs, the gate, up and SwiGLU planes, and the down plane, each as tall as every
/// sorted row. MLX, or a streamed bank, holds a down plane per pool and their combine where there is more than one;
/// a streamed bank serves a group as two pools.
pub fn rateGroupedPrefillBytesPerRow(config: *const model_mod.ModelConfig) u64 {
    if (config.expert_layout != .exl3_k4) return 0;
    const groups: u64 = config.expert_rate_groups;
    const pools: u64 = if (config.expert_streaming) @min(2 * groups, sushi_exl3.group_layout.max_groups) else groups;
    // On the engine a resident bank's groups write one plane (`rate_groups.groupedGemm`); a streamed bank's are planes.
    const one_plane = cooler_side.onEngine(config) and !config.expert_streaming;
    const down: u64 = if (one_plane or pools == 1) 1 else pools + 1;
    const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    return top_k * 2 * (@as(u64, config.hidden_size) * (2 + down) + 3 * @as(u64, config.moe_intermediate_size));
}

/// Whether `affine_int8_nax` handles this model's affine projections on the active machine,
/// unpacking weights in threadgroup SRAM with zero decoded BF16 weight matrix.
pub fn affineInt8NaxCoversConfig(config: *const model_mod.ModelConfig) bool {
    if (config.quant_mode != .affine or config.quant_group_size != 64) return false;
    if (config.quant_bits != 4 and config.quant_bits != 6 and config.quant_bits != 8) return false;
    return @import("affine_int8_nax.zig").enabled() and @import("nax_gate.zig").verifyQmmNaxAvailable();
}

/// Quantized activation scratch (`xq` + `xs`, plus grouped MoE `offsets`) held by
/// `affine_int8_nax` on NAX-eligible prefill forwards (`fwd >= MIN_M`).
pub fn affineInt8ScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    const affine_int8 = @import("affine_int8_nax.zig");
    if (!affineInt8NaxCoversConfig(config) or fwd < affine_int8.MIN_M) return 0;
    const in_dim: u64 = @max(@as(u64, config.hidden_size), prefillFfnWidth(config));
    var bytes: u64 = affine_int8.scratchBytes(fwd, in_dim);
    if (config.isMoe() and config.num_experts > 0) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const sorted_rows = fwd *| top_k;
        if (sorted_rows / @as(u64, config.num_experts) >= affine_int8.GATHER_MIN_AVG_ROWS) {
            const moe_dim: u64 = @max(@as(u64, config.hidden_size), @as(u64, config.moe_intermediate_size));
            bytes +|= affine_int8.scratchBytes(sorted_rows, moe_dim) + @as(u64, config.num_experts) * 4;
        }
    }
    return bytes;
}

/// The dequantized-weight working set `verify_moe.prefillDqGemm` materializes
/// (a bf16 copy of the weight plus its transpose, ~3 alive across the layer
/// loop). Chunk-INDEPENDENT — it is weights, not activations — and billed only
/// where the route can fire: affine-quantized weights when INT8 NAX does not
/// cover the config, and (inside `prefillMemoryNeeded`) forwards at least
/// `PREFILL_DQ_GEMM_MIN_M` wide. Reads the same kill switches the routes do,
/// so an A/B with a route off reflects its real allocation.
pub fn prefillDequantWeightBytes(config: *const model_mod.ModelConfig) u64 {
    if (config.quant_bits == 0 or config.quant_mode != .affine) return 0;
    if (!trunk.prefillDqGemmEnabled()) return 0;
    if (affineInt8NaxCoversConfig(config)) return 0;
    return 3 * prefillFfnWidth(config) * @as(u64, config.hidden_size) * 2;
}

pub fn prefillFfnWidth(config: *const model_mod.ModelConfig) u64 {
    const per_tok: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const moe_w: u64 = @as(u64, config.moe_intermediate_size) * per_tok +
        config.shared_expert_intermediate_size;
    const dense_w: u64 = if (config.intermediate_size_declared) config.intermediate_size else 0;
    const w = @max(dense_w, moe_w);
    return if (w > 0) w else config.intermediate_size;
}

/// Estimate peak GPU memory for prefill and reject if it would exceed the Metal
/// working-set ceiling. Exceeding it throws an uncatchable C++ exception on a
/// Metal completion-handler thread and kills the process, so PREVENTION is the
/// only lever — this guard must track what the prefill actually allocates
/// (prefillMemoryNeeded above; chunk choice from prefill_plan.effectivePrefillChunk).
/// `kv_override` is the per-request `kv_quant` body field where the surface
/// parses one (chat/messages/responses); null falls back to the process default.
/// Per-token bytes of the arch's out-of-cache request state as billed: the QSA indexer history
/// at the one copy a live slot holds, plus the f32 block-score bank. One helper because the
/// auto-context sizer and the admission guard must agree.
pub fn statePerTokenBilled(config: *const model_mod.ModelConfig) u64 {
    if (archHook("stateBilled", u64, config, .{})) |bytes| return bytes;
    const one = config.qsaHistoryBytesPerToken();
    if (one == 0) return 0;
    return one + config.qsaScoreBankBytesPerToken();
}

/// Tokens of capacity a request's cache holds by its last row (`KVCache.heldRows` at the request's end, the bound every
/// grow lands under from any start, restored or cold): its reservation (a long prompt's prompt, reply and a chunk; a
/// shorter one of several chunks its own length, `prefill_plan.reservedPrefillTokens`), else the prompt, its reply and
/// the `past_end` rows a speculative round writes past the reply's last (`speculativeRowsPastEnd`). Null `paged_bits`:
/// the QSA history, which grows on the policy alone in pooled rows. What the bill and the commit count.
pub fn cacheCapacityTokens(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
    return cacheCapacityTokensForHold(config, requestHold(config, seq, max_tokens, chunk, ctx, past_end), paged_bits);
}

fn cacheCapacityTokensForHold(config: *const model_mod.ModelConfig, hold: trunk.Hold, paged_bits: ?u64) u64 {
    const KV = trunk.KVCache;
    // The QSA history grows in pooled rows of `indexer_compress_ratio` tokens (`qsaKeyAppendPlan`).
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
    if (cooler_side.onEngine(config)) return KV.heldRows(0, hold.end, hold, &.{});
    var most: u64 = KV.heldRows(0, hold.end, hold, &.{});
    var seen: [4][4]u64 = undefined;
    var n_seen: usize = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isGlobalLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        var dup = false;
        for (seen[0..n_seen]) |p| if (std.mem.eql(u64, &p, &parts)) {
            dup = true;
            break;
        };
        if (dup) continue;
        if (n_seen < seen.len) {
            seen[n_seen] = parts;
            n_seen += 1;
        }
        most = @max(most, KV.heldRows(0, hold.end, hold, &parts));
    }
    return most;
}

/// What the request asks of its cache's growth: its reservation and its last row. On Sushi Cooler the reservation is the
/// last row (`prefill_plan.reservedPrefillTokens`), whatever the prompt; on MLX a long prompt's prompt, reply and a chunk,
/// a shorter one of several chunks its own length. The one hold `cacheCapacityTokens` and `decodeRegrowBytes` price.
fn requestHold(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64) trunk.Hold {
    const reserves = config.reservesKvCapacity();
    // An empty request still runs a one-row forward, and every hold names an end (`trunk.Hold`).
    const end = @max(trunk.KVCache.requestEnd(seq, max_tokens, ctx, past_end), seq, 1);
    if (reserves and cooler_side.onEngine(config)) return .{ .reserve = end, .end = end };
    const long = if (reserves) reservedCacheTokens(seq, max_tokens, chunk, ctx) else 0;
    return .{
        .reserve = if (long > 0) long else if (reserves and seq > chunk) seq else 0,
        .end = end,
    };
}

/// The bytes one row takes in each buffer of attention layer `li`'s cache, at `kv_bits`: K and V (codes), then the BF16
/// scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
fn layerBufferRowBytes(config: *const model_mod.ModelConfig, li: u32, kv_bits: u64) [4]u64 {
    const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
    const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
    return if (kv_bits >= 16) .{ k, v, 0, 0 } else .{ k * kv_bits / 16, v * kv_bits / 16, k / 64, v / 64 };
}

/// What a decode step's regrow holds past the grown cache the request's storage prices at its last row (`cacheStorage`).
/// The trunk's (`KVCache.growAhead`) rebuilds one buffer at a time, the kept rows joined to a zero tail of the rows it adds,
/// so at its peak the widest buffer's old copy and that tail are alive beside the new buffer; the MTP head's rebuilds inside
/// its forward's graph, so its whole cache's old copies and tails are. Old copy and tail make up the new buffer whole, so
/// the dearest regrow of a request is its last, whatever capacity the cache grew from: a buffer of the request's final
/// capacity (`KVCache.heldRows`, the one rule the cache grows by, from the capacity a restore holds, `warm.capacity_tokens`,
/// else none). Each buffer takes the rows its side allows: any on the engine, the page grid of its layer's buffers on MLX.
/// Nothing where the prompt's own capacity already holds the reply, as a reservation or a restore leaves it, and for an arch
/// whose requests reserve no capacity.
pub fn decodeRegrowBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    return decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits);
}

fn decodeRegrowBytesForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
    var most: u64 = ringCompactionBytes(config, kv_bits);
    // `pagedRows(rows, grid) >= rows`, so once the unpaged policy already holds `hold.end`, every buffer's regrow is 0.
    if (hold.end > 0 and trunk.KVCache.heldRows(start, seq, hold, &.{}) >= hold.end) return most;
    // The head's cache grows inside its forward's graph, which keeps every buffer's old copy and tail beside the new; it holds
    // the shape of the trunk's first attention layer. The two never coexist: the trunk's grows ahead of its forward.
    var head_row: u64 = if (head) mtpHeadKvBytesPerToken(config) else 0;
    const on_engine = cooler_side.onEngine(config);
    var last: ?[4]u64 = null;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        if (head_row > 0) {
            const head_parts = layerBufferRowBytes(config, li, head_bits);
            most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &head_parts, head_row));
            head_row = 0;
        }
        if (last) |p| if (std.mem.eql(u64, &p, &parts)) continue;
        last = parts;
        most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &parts, std.mem.max(u64, &parts)));
    }
    return most;
}

/// What a Sushi Cooler request's commit holds past the state it has, at its dearest copy. The cut of its cache
/// (`KVCache.shrinkToRows`) rebuilds a buffer at a time, its old copy released before the next, so the most alive is the widest
/// buffer's copy, at most a row short of the request's capacity (a buffer already at its rows is not copied); the trunk's
/// buffers, the MTP head's KV, and the MTP head's pooled QSA bank (`qwen4MtpShrinkToRows`, one bank settled before handoff)
/// run serially and never coexist. The trunk QSA history's handoff (`commitQsaHistoryToLatest`) runs last and copies the
/// pooled banks of every layer at once, at the most rows a checkpoint can keep (`commitQsaCopyBytes`).
/// Nothing on MLX, which commits the capacity it holds.
pub fn commitTrimBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    return commitTrimBytesForHold(config, kv_bits, hold, head, head_bits);
}

fn commitTrimBytesForHold(config: *const model_mod.ModelConfig, kv_bits: u64, hold: trunk.Hold, head_init: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
    const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
    var head = head_init;
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, kv_bits)));
        if (head) {
            widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, head_bits)));
            head = false;
        }
    }
    const qsa_head = head_init and mtpHeadQsaRingBytes(config) > 0;
    return @max(pooledCacheBytes(config, rows *| widest), commitQsaCopyBytesFor(config, hold.end, qsa_head));
}

/// The pooled QSA banks a commit copies into its checkpoint for a history of `keep_rows` rows (the blocks
/// `ssm_cache.truncatePooled` keeps), a bank per layer, each at the pool's size class. Zero where the arch keeps no such history.
pub fn commitQsaCopyBytes(config: *const model_mod.ModelConfig, keep_rows: u64) u64 {
    return commitQsaCopyBytesFor(config, keep_rows, false);
}

fn commitQsaCopyBytesFor(config: *const model_mod.ModelConfig, keep_rows: u64, with_head: bool) u64 {
    const trunk_banks: u64 = if (config.qsaHistoryBytesPerToken() > 0) config.attnCacheLayerCount() else 0;
    const head_banks: u64 = if (with_head and config.indexer_head_dim > 0) 1 else 0;
    const banks: u64 = @max(trunk_banks, head_banks);
    if (banks == 0) return 0;
    // `keptPooledBlocks` in u64: the max-context search asks rows past a c_int.
    const blocks: u64 = keep_rows / @max(config.indexer_compress_ratio, 1);
    return banks *| pooledCacheBytes(config, blocks *| config.qsaPooledRowBytes());
}

/// What a decode step that passes the cap of a ringed arch's sliding layers holds beside their live rings: every layer's ring
/// grows past its cap by the cache's rule, then compacts into a fresh ring of its cap that the kept rows are copied into, in
/// the one graph of the forward, so the old ring, the grown buffer, the fresh ring, the kept rows and the row the step appends
/// are alive at once, less the live ring they settle to. The most MLX can hold: it frees a layer's old rings as its command buffers complete. Each
/// step passes the cap again, so a ringed arch bills it at every prompt; zero for an arch that rings nothing.
pub fn ringCompactionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    const rows = config.swaRingTokens();
    if (rows == 0) return 0;
    const KV = trunk.KVCache;
    // The old ring, the grown buffer (the row the step appends is in it), the fresh ring and the kept rows, and the appended row's own rows.
    const alive = rows +| KV.nextCapacityPolicy(@intCast(rows), @intCast(rows + 1)) +| KV.ringKeep(config.sliding_window) +| 1;
    return kvBytesPerTokenAtBits(config.swaRingBytes(), kv_bits) / rows *| alive;
}

/// A buffer of `row` bytes a row that must still grow after the prompt's prefill rebuilds, at its last regrow, a buffer of its
/// final capacity from its old rows and a zero tail; none where the prompt's capacity holds the request's last row. `grid`:
/// the page grid its rows land on (none: any rows).
fn lastRegrowBytes(config: *const model_mod.ModelConfig, start: u64, seq: u64, hold: trunk.Hold, grid: []const u64, row: u64) u64 {
    const KV = trunk.KVCache;
    if (KV.heldRows(start, seq, hold, grid) >= hold.end) return 0;
    return pooledCacheBytes(config, KV.heldRows(0, hold.end, hold, grid) *| row);
}

/// On a Cooler load each cache buffer is held at its pool size class, at most a sixteenth over its bytes.
fn pooledCacheBytes(config: *const model_mod.ModelConfig, bytes: u64) u64 {
    return if (@import("cooler_side.zig").onEngine(config)) bytes +| bytes / 16 else bytes;
}

/// Rows a speculative round writes past the reply's last row: the drafts of its widest verify, the MTP head's depth or
/// a block drafter's block less its anchor. The trunk's cache, its history and the head's grow to them.
pub fn speculativeRowsPastEnd(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    if (headBilled(config, warm)) return mtp_mod.MAX_DEPTH;
    if (config.dflash.loaded and !arch_config.fact(config, "own_dflash_bill")) return @import("sampler_draw.zig").max_rows - 1;
    return 0;
}

/// Whether a request's bill holds the MTP head's cache: it runs MTP, or MTP is forced and no DFlash2 drafter outranks it.
fn headBilled(config: *const model_mod.ModelConfig, warm: WarmPrefix) bool {
    return warm.mtp_on or (forceMtpFor(config) and !config.dflash.loaded);
}

/// The per-token storage of a request's cache at the rows it holds by its last (`cacheCapacityTokens`), each buffer at
/// the pool's size class: what the bill prices and what admission commits (`cacheCommitBytes`) are these terms.
pub const CacheStorage = struct {
    rows: u64,
    kv: u64,
    /// The out-of-cache history (`statePerTokenBilled`) and, where the head is billed, the head's.
    state: u64,
    head_kv: u64,
    /// What a decode regrow of the KV holds past the cache at its last row (`decodeRegrowBytes`).
    regrow: u64,
};

pub fn cacheStorage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) CacheStorage {
    const ctx = getEffectiveContextLength(config);
    const past = speculativeRowsPastEnd(config, warm);
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, past);
    const head = headBilled(config, warm);
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    const kv_per_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    return cacheStorageForHold(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok);
}

fn cacheStorageForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64) CacheStorage {
    // Each buffer grows on its own steps: the KV and the head's on MLX's page grid at their bits, the history on the policy.
    const rows = @max(cacheCapacityTokensForHold(config, hold, kv_bits), seq);
    const head_state: u64 = if (head) mtpHeadStateBytesPerToken(config) else 0;
    const state_per_tok = statePerTokenBilled(config) +| head_state;
    const state_rows = if (state_per_tok > 0) @max(cacheCapacityTokensForHold(config, hold, null), seq) else 0;
    const head_kv_per_tok: u64 = if (head) mtpHeadKvBytesPerToken(config) else 0;
    const head_rows = if (head_kv_per_tok > 0)
        (if (head_bits == kv_bits) rows else @max(cacheCapacityTokensForHold(config, hold, head_bits), seq))
    else
        0;
    return .{
        .rows = rows,
        .kv = pooledCacheBytes(config, rows *| kv_per_tok),
        .state = if (state_per_tok > 0) pooledCacheBytes(config, state_rows *| state_per_tok) else 0,
        .head_kv = if (head_kv_per_tok > 0) pooledCacheBytes(config, head_rows *| head_kv_per_tok) else 0,
        .regrow = decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits),
    };
}

/// What a request commits at admission where its arch's bill opts in (`commitsCache`): its cache's storage as its bill
/// prices it (`cacheStorage`), the MTP head's where the request runs it, drained as the cache becomes resident.
pub fn cacheCommitBytes(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u64, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    const st = cacheStorage(config, prompt_len, max_tokens, kv_bits, chunk, .{ .mtp_on = mtp_on });
    return st.kv +| st.state +| st.head_kv;
}

/// Tokens of cache capacity a request reserves at admission (prompt + generation + one chunk
/// of slack); `KVCache.reserve_tokens` allocates it on the first grow so the prefill never
/// runs a second grow. The guard and the allocator are the same number by construction.
pub fn reservedCacheTokens(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
    return trunk.KVCache.reservedTokens(seq, max_tokens, chunk, ctx);
}

/// Bytes of SSM checkpoints a prefill is still holding at its last chunk (~1.9 GB on a 36-layer
/// GDN trunk, billed at zero before #353). Mirrors the prefill loop's stride. `matched` is the
/// restored prefix: a warm prefill captures only over `seq - matched` (the entry's own
/// checkpoints are already resident and merged, never re-allocated).
pub fn retainedSsmCheckpointBytes(config: *const model_mod.ModelConfig, seq: u64, matched: u64, chunk: u64) u64 {
    const per_cp = config.ssmCheckpointBytes();
    const launch_stride = launchCheckpointStride(config);
    if (per_cp == 0 or launch_stride == 0) return 0;
    if (archHook("retainedCheckpoints", u64, config, .{ seq, matched })) |bytes| return bytes;
    const stride: u64 = walkStride(config, launch_stride, chunk);
    if (stride == 0) return 0;
    // Stride-aligned capture positions in `(matched, seq]` plus the always-on end-of-prompt
    // snapshot, the only capture a warm append shorter than one stride makes.
    const span: u64 = seq -| @min(matched, seq);
    var n: u64 = seq / stride -| @min(matched, seq) / stride;
    if (prefill_plan.endSnapshotTaken(@intCast(span), matched > 0, prefill_plan.SSM_SNAPSHOT_BACKOFF)) n += 1;
    if (launch_state.ssm_checkpoint_max > 0) n = @min(n, launch_state.ssm_checkpoint_max);
    if (ssmResidentCap(config)) |cap| n = @min(n, cap);
    return n * per_cp;
}

/// The checkpoint state a thinking request holds past its prefill's, for the arch that takes one.
pub fn thoughtPointBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    return archHook("thoughtPoint", u64, config, .{warm}) orelse 0;
}

/// The restore points a request's prefill holds in RAM, for the arch that keeps them.
pub fn checkpointReserve(config: *const model_mod.ModelConfig, seq: u64, chunk: u64) u64 {
    return archHook("checkpointReserve", u64, config, .{ seq, chunk }) orelse 0;
}

/// The most checkpoint states a request holds at once when its arch runs an SSD tier; null = every one stays in RAM.
pub fn ssmResidentCap(config: *const model_mod.ModelConfig) ?u64 {
    return archHook("residentCheckpointCap", u64, config, .{});
}

/// Per-token bytes of the MTP head's own KV, billed once per request when MTP is on (the arch that has a head says).
pub fn mtpHeadKvBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return archHook("headKvPerToken", u64, config, .{}) orelse 0;
}

pub fn mtpHeadQsaRingBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("headQsaRing", u64, config, .{}) orelse 0;
}

/// The fixed rings and catch-up rows of the arch's MTP head, billed once per request.
fn mtpHeadRingBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("headRings", u64, config, .{}) orelse 0;
}

pub fn mtpHeadStateBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return archHook("headStatePerToken", u64, config, .{}) orelse 0;
}

pub fn sessionBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("sessionBytes", u64, config, .{kv_bits})) |bytes| return bytes;
    const head: u64 = if (mtpHeadDefaultOn(config)) mtpHeadKvBytesPerToken(config) +| mtpHeadStateBytesPerToken(config) else 0;
    return kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(config) +| head;
}

/// The sliding DFlash2 assistant's per-request bytes on a non-GLM target: the physical window and
/// its trim copies, plus the tap and encoder rows of one prefill chunk.
pub fn dflashRequestBytes(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    if (!config.dflash.loaded or arch_config.fact(config, "own_dflash_bill")) return 0;
    return config.dflash.window_bytes *| 4 +| config.dflash.capture_bytes_per_token *| chunk +| 64 * 1024 * 1024;
}

/// The per-request terms of the admission bill, in one place.
pub fn prefillRequestTerms(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) PrefillRequestTerms {
    if (!config.reservesKvCapacity()) return .{};
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = speculativeRowsPastEnd(config, warm);
    const mtp_on = headBilled(config, warm);
    return prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, mtp_on, config.kvBytesPerToken());
}

fn prefillRequestTermsWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u64,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
    fwd: u64,
    past: u64,
    mtp_on: bool,
    kv_dense_per_tok: u64,
) PrefillRequestTerms {
    // Arch gate for every term (all new, all measured on qwen4_exp alone; the reservation's
    // allocator twin is gated too, so an ungated guard billed memory never reserved). `.{}` is
    // the identity: `prefillMemoryNeeded` then reduces to the previous expression. A ringed arch
    // joins through the narrower `reservesKvCapacity`; every term it does not have stays zero on
    // its own (no QSA history, no SSM checkpoints); its MTP heads bill `mimo_mtp.State.billedBytes`.
    if (!config.reservesKvCapacity()) return .{};
    const kv_per_tok = kvBytesPerTokenAtBits(kv_dense_per_tok, kv_bits);
    const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), past);
    const head_bits = if (mtp_on) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    // The whole cache the request holds by its last row, reserved up front or grown to (`cacheCapacityTokens`).
    const storage = cacheStorageForHold(config, seq, kv_bits, warm, hold, mtp_on, head_bits, kv_per_tok);
    const reserved = storage.rows;
    const head_qsa_ring: u64 = if (mtp_on) mtpHeadQsaRingBytes(config) else 0;
    // Rows the restore hands over without allocating another copy. KV only: the history is
    // privatised on restore (`seedCapBuf`), so crediting it cancelled the one-copy bill outright.
    const credited = warm.creditedRows(reserved);
    const decode_keys = hold.end;
    const decode_rows = decodeForwardRows(past);
    return .{
        // The pool holds each layer's whole cache at its size class, the prompt's rows with the reply's: this prices
        // it whole, less the prompt's raw rows `prefillMemoryNeeded` bills.
        .reserved_kv_bytes = storage.kv -| seq * kv_per_tok,
        .state_bytes = storage.state +| (if (mtp_on) mtpHeadRingBytes(config) else 0),
        // The warm span, not the prompt; read regardless of `will_donate` (a shared restore skips the same rows).
        .checkpoint_bytes = retainedSsmCheckpointBytes(config, seq, warm.matched_tokens, chunk) +| thoughtPointBytes(config, warm),
        .shared_resident_bytes = credited *| kv_per_tok,
        .grow_coexist_bytes = growCoexistBytes(config, warm, seq, reserved, kv_per_tok),
        .decode_regrow_bytes = storage.regrow,
        .commit_trim_bytes = commitTrimBytesForHold(config, kv_bits, hold, mtp_on, head_bits),
        .qsa_ring_bytes = slotRingBytes(config, kv_bits) +| head_qsa_ring,
        .mtp_head_kv_bytes = storage.head_kv,
        .dflash_bytes = dflashRequestBytes(config, fwd),
        .dequant_scratch_bytes = kvDequantScratchBytes(config, seq, @min(fwd, seq)),
        .uplift_16ths = billUplift16ths(config, seq),
        .decode_keys = decode_keys,
        .decode_dequant_scratch_bytes = kvDequantScratchBytes(config, decode_keys, decode_rows),
    };
}

/// Rows a speculative round's verify forward is billed at: a verify block's.
const ROUND_ROWS: u64 = @import("sampler_draw.zig").max_rows;

/// The recurrent states a speculative round's capture keeps past the new state, by the arch's rule.
pub fn roundCaptureBytes(config: *const model_mod.ModelConfig) u64 {
    return (archHook("roundCaptureStates", u64, config, .{}) orelse 0) *| config.ssmCheckpointBytes();
}

/// The body of the pre-flight memory 400 where `requestContextRefusal` names no figures (a bill that is not a Sushi
/// pack's): the need, what is available (with the prefix cache's credit where the arch evicts it for admission) and the
/// max_tokens that fits (`fitting_max_tokens`, 0 when the prompt alone does not). Caller owns the returned bytes.
pub fn memoryRefusalMessage(
    allocator: std.mem.Allocator,
    prompt_len: usize,
    max_tokens: u32,
    fitting_max_tokens: u32,
    bill: AdmissionBill,
    carries_cache: bool,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    const have = if (carries_cache) bill.available +| bill.evictionCredit() else bill.available;
    const u = Mem.unitOf(bill.needed, have);
    try w.print("Not enough GPU memory for this request: with a {d}-token prompt and max_tokens {d} it needs {f}, and {f} is available", .{ prompt_len, max_tokens, Mem.need(bill.needed, u), Mem.have(have, u) });
    const credit = Mem.have(bill.evictionCredit(), u);
    if (carries_cache and credit.units > 0) try w.print(", counting the {f} the prefix cache can give back", .{credit});
    if (fitting_max_tokens > 0)
        try w.print(".\nmax_tokens {d} fits: lower max_tokens to {d} or less, shorten the prompt, or free memory (quit other apps or unload another model).", .{ fitting_max_tokens, fitting_max_tokens })
    else
        try w.print(".\nThe prompt alone does not fit: shorten it, free memory (quit other apps or unload another model){s}.", .{if (bill.smaller_pack) ", or use a smaller pack of this model" else ""});
    return out.toOwnedSlice();
}

/// The largest max_tokens up to `asked` whose need (`need_at.at(max_tokens)`) fits `budget`; 0 when the prompt alone does
/// not.
pub fn fittingMaxTokensBy(asked: u32, budget: u64, need_at: anytype) u32 {
    if (need_at.at(0) > budget) return 0;
    var low: u32 = 0;
    var high: u32 = asked;
    while (low < high) {
        const mid = low + (high - low + 1) / 2;
        if (need_at.at(mid) <= budget) low = mid else high = mid - 1;
    }
    return low;
}

/// The admission bill and the headroom it is compared against, so the connection thread's
/// guard and the inference thread's evict-or-refuse decision cannot compute them differently.
pub const AdmissionBill = struct {
    needed: u64 = 0,
    available: u64 = 0,
    /// Bytes the hot prefix cache is holding. Reported in a refusal, never credited (see `reclaimable`).
    evictable: u64 = 0,
    /// The part of `evictable` an eviction can prove it will return: residency minus the
    /// largest entry (a restore pins at most one).
    reclaimable: u64 = 0,
    /// The prefill width this bill was taken at, so a refusal can name it.
    chunk: u64 = 0,
    /// A published pack of the model is smaller (`ModelConfig.smaller_pack`), which a refusal may offer.
    smaller_pack: bool = false,
    /// What `needed` nets out because the prefill takes it from the decoder pools (`lendableBytes`): a resident prefill
    /// holds up to `needed + lendable`, which the admission line names beside `needed`.
    lendable: u64 = 0,

    pub fn fits(self: AdmissionBill) bool {
        return self.needed <= self.available;
    }

    /// The one credit the decision and both sentences read: `reclaimable`, never `evictable`
    /// (a refusal once quoted the slot's own checked-out prefix as "evicted").
    pub fn evictionCredit(self: AdmissionBill) u64 {
        return self.reclaimable;
    }

    /// Fits once the cache has given back what it provably can. Credits `reclaimable`, not
    /// `evictable`: a 383k prompt was admitted on one entry it then restored from and refused
    /// after the eviction pass returned nothing.
    pub fn fitsAfterEviction(self: AdmissionBill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }

    /// Fits once the running requests are gone too: `live_held` is what their bills priced them to hold.
    pub fn fitsOnceAlone(self: AdmissionBill, live_held: u64) bool {
        return self.needed <= self.available +| self.evictionCredit() +| live_held;
    }
};

/// Unloads idle resident models, least recently used first, until `bill` fits after its eviction (`unloadOne` bills
/// it again after each); false when nothing idle is left. An idle model is memory its next request reloads.
pub fn fitAfterUnloadingIdle(bill: *const AdmissionBill, ctx: anytype, unloadOne: fn (@TypeOf(ctx)) bool) bool {
    while (!bill.fitsAfterEviction()) if (!unloadOne(ctx)) return false;
    return true;
}

/// Everything the admission guard bills for one request at one prefill width, so the
/// per-request chunk chooser prices a rung with the same function that admits it. `chunk` is
/// the width the forward will run, already through `prefill_plan.effectivePrefillChunk`.
pub fn prefillNeededAtChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    return requestHeldBytes(config, seq, max_tokens, kv_bits, chunk, warm) +| billMargin(config);
}

/// The bill with no decoder pool lent (`borrowableBytes` 0): what a request's forwards take from the pool themselves.
/// Admission nets out the pools a prefill may release, since a forward the live headroom cannot hold releases them
/// first; a forward the headroom holds releases none, so a check of what a forward asks (the served warm) reads this.
pub fn prefillNeededAtChunkUnlent(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    var own = config.*;
    own.expert_borrow_bytes = 0;
    own.expert_lent_bytes = 0;
    return prefillNeededAtChunk(&own, seq, max_tokens, kv_bits, chunk, warm);
}

/// What a request holds at its peak, its storage and its widest forward's transients: exact on Sushi Cooler (the bill
/// adds `billMargin`), with the calibrated net on MLX. An arch's own `requestBill` replaces `requestPhasesFor`, so
/// it restates every term of it that is not zero for the arch (each arch's bill test holds it to that).
pub fn requestHeldBytes(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) u64 {
    if (archHook("requestBill", u64, config, .{ seq, max_tokens, kv_bits, chunk, warm })) |bill| return bill;
    return requestPhasesFor(config, seq, max_tokens, kv_bits, chunk, warm).peak();
}

/// The generic request bill by phase (`requestPhases`), the one every reader of the bill takes its figure from. The
/// forward-width terms past `prefillMemoryNeeded` (the QSA select's mask, a ringed arch's band sheet, the FP8 and trellis
/// weight copies, the forward's moments) are the chunk's alone: a decode step is one row, which holds none of them. The
/// streamed experts' fill and the in-flight buffers of the eval cadence are held by every forward.
pub fn requestPhasesFor(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
) RequestPhases {
    // The forward terms price the widest forward; the reservation keeps the chunk.
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = speculativeRowsPastEnd(config, warm);
    const head = headBilled(config, warm);
    const kv_dense = config.kvBytesPerToken();
    const terms = prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, head, kv_dense);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, kv_dense);
}

/// `requestPhasesFor` reusing already-computed `terms` for the same `(config, seq, max_tokens, kv_bits, chunk, warm)`.
pub fn requestPhasesForTerms(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    chunk: u64,
    warm: WarmPrefix,
    terms: PrefillRequestTerms,
) RequestPhases {
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = speculativeRowsPastEnd(config, warm);
    const head = headBilled(config, warm);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, config.kvBytesPerToken());
}

fn requestPhasesWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    fwd: u64,
    terms: PrefillRequestTerms,
    past: u64,
    head: bool,
    kv_dense: u64,
) RequestPhases {
    const heads: u64 = config.num_attention_heads;
    const kv_heads: u64 = config.num_key_value_heads;
    const hdim: u64 = config.head_dim;
    const hidden: u64 = config.hidden_size;
    const ffn: u64 = prefillFfnWidth(config);
    // A decode forward: the verify block's rows where the request speculates, else one.
    const rows = decodeForwardRows(past);
    return requestPhases(seq, heads, kv_heads, kv_dense, hdim, config.prefillScoreHeadDim(), hidden, ffn, kv_bits, fwd, config.prefillAttnKeys(seq), prefillStreamBytesPerToken(config), prefillDequantWeightBytes(config), terms, .{
        .prefill = forwardWidthBytes(config, kv_bits, fwd, seq, head),
        .decode = forwardWidthBytes(config, kv_bits, rows, terms.decode_keys, head),
        .both = (if (config.expert_streaming) config.expert_fill_peak_bytes else 0) +
            cadenceInflightBytes(mlx_mb_per_buffer),
    });
}

/// What a forward of `fwd` rows over `keys` holds past `prefillMemoryNeeded`'s terms: the QSA select's mask, a ringed arch's
/// band sheet, and the FP8 and trellis weight copies.
/// The prefill chunk and the decode step are priced by it alike.
pub fn forwardWidthBytes(config: *const model_mod.ModelConfig, _: u64, fwd: u64, keys: u64, _: bool) u64 {
    return qsaMaskBytes(config, fwd, keys) +
        slidingBandScoreBytes(config, fwd) +
        fp8DequantScratchBytes(config, fwd) +
        trunkDecodeScratchBytes(config, fwd) +
        affineInt8ScratchBytes(config, fwd);
}

/// The rows a decode step's forward carries: a speculative round's verify block, else one.
fn decodeForwardRows(past: u64) u64 {
    return if (past > 0) ROUND_ROWS else 1;
}

/// The widest forward a request of `seq` tokens, `matched` of them restored, runs at `chunk` (`prefill_plan.widestForward`:
/// the chunk loop's own cut, a tail it absorbs included), never under the chunk: the rows every forward-width term of
/// its bill prices.
pub fn requestForwardRows(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, matched: u64) u64 {
    // A fixed chunk merges no tail (`prefill_plan.chunkEndFor`).
    if (config.static_prefill_chunk != 0) return @min(chunk, @max(seq, 1));
    const widest = prefill_plan.widestForward(@intCast(seq -| matched -| 1), @intCast(@max(chunk, 1)), adaptivePrefillChunkEnabled(config));
    return @max(@min(chunk, @max(seq, 1)), widest);
}

/// Headroom a rung must clear beyond its own bill when the long-context gate is what widened
/// it: past that width the machine cap frozen at load no longer bounds the forward, and
/// `prefillMemoryNeeded` is documented to UNDER-bill quantized prefill by about this much.
/// Narrower rungs keep the plain bill, so no other admission decision moves.
pub const PREFILL_WIDE_RUNG_MARGIN_PCT: u64 = 22;

/// Test seam: false makes the load-time pin the width again.
pub var per_request_chunk_override: ?bool = null;

pub fn perRequestPrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    if (!config.perRequestPrefillChunk()) return false;
    return per_request_chunk_override orelse true;
}

/// The widest ladder rung this request can afford, priced by the same estimator that admits
/// it against post-eviction memory. Candidates are priced at the width the forward will run
/// (`effectivePrefillChunk` caps by arch), and the width is returned, not the rung. The ladder
/// runs from the model's max down to its min; nothing fitting runs the min.
pub fn chooseRequestPrefillChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    available: u64,
    load_time_pin: u32,
    warm: WarmPrefix,
) u32 {
    // The arch gate first: an ungated arch's answer is the load-time pin, as before.
    if (!perRequestPrefillChunkEnabled(config)) return load_time_pin;
    const b = chunkBoundsOf(config);
    // GLM's checkpoints yield to the width: a request keeps those the chosen width leaves room for.
    var rung_warm = warm;
    rung_warm.checkpoints = 0;
    for (PREFILL_CHUNK_LADDER) |r| {
        if (r > b.max or r < b.min) continue;
        const width: u64 = rungWidth(config, seq, r, config.longCtxGated());
        const bill = prefillNeededAtChunk(config, seq, max_tokens, kv_bits, width, rung_warm);
        const needed = if (width > rungWidth(config, seq, r, false))
            bill *| (100 + PREFILL_WIDE_RUNG_MARGIN_PCT) / 100
        else
            bill;
        if (needed <= available) return @intCast(width);
    }
    return @intCast(rungWidth(config, seq, b.min, config.longCtxGated()));
}

/// The widest width a served request's ladder forwards at a short prompt: the model's max, bounded as a request's rung
/// is. A load's served warm takes this width, not the global default.
pub fn widestServedRung(config: *const model_mod.ModelConfig) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    return @intCast(rungWidth(config, 1, chunkBoundsOf(config).max, config.longCtxGated()));
}

/// The widest rung a request may take.
pub fn ladderTop(config: *const model_mod.ModelConfig) u32 {
    return chunkBoundsOf(config).max;
}

/// The width one ladder rung forwards at. `long_ctx_gated = false` asks what the rung would be
/// without the long-context gate, i.e. the width the load-time machine cap still bounds.
pub fn rungWidth(config: *const model_mod.ModelConfig, seq: u64, rung: u32, long_ctx_gated: bool) u64 {
    const b = chunkBoundsOf(config);
    return @min(
        @as(u64, prefill_plan.requestPrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            @intCast(seq),
            config.has_sliding_window,
            config.isMoe(),
            long_ctx_gated,
            rung,
            checkpointStrideBase(config),
            b.max_given,
        )),
        @as(u64, std.math.maxInt(u32)),
    );
}

/// The width handed to the forward (`Generator.pinned_prefill_chunk`): one rule for the
/// connection thread's bill and the scheduler's pick. Off the ladder (the vision kill switch, an
/// arch that does not pick per request) the load-time pin is used inside the model's bounds.
pub fn requestPrefillPick(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, available: u64, unchunked_prefill: bool, warm: WarmPrefix) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    if (unchunked_prefill or !perRequestPrefillChunkEnabled(config)) {
        const b = chunkBoundsOf(config);
        const width = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else checkpointStrideBase(config);
        if (!b.max_given and !b.min_given) return width;
        return std.math.clamp(width, if (b.min_given) b.min else 0, if (b.max_given) b.max else std.math.maxInt(u32));
    }
    return chooseRequestPrefillChunk(config, seq, max_tokens, kv_bits, available, config.pinned_prefill_chunk, warm);
}

/// Impure wrapper the scheduler reaches through `services.admission.request_chunk`, mirroring
/// `prefillFitsNow`'s inputs. Reads live memory, so it must run after the eviction pass.
pub fn requestPrefillChunkNow(
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
) u32 {
    const pin: u32 = config.pinned_prefill_chunk;
    const seq: u64 = @intCast(prompt_len);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    const available = admissionAvailableNow(config);
    const warm = WarmPrefix{ .matched_tokens = warm_matched, .capacity_tokens = warm_capacity, .will_donate = warm_will_donate, .mtp_on = enable_mtp };
    const chosen = requestPrefillPick(config, seq, max_tokens, kv_bits, available, unchunked_prefill, warm);
    if (chosen != pin and !unchunked_prefill and perRequestPrefillChunkEnabled(config)) {
        const width: u64 = chosen;
        const terms = prefillRequestTerms(config, seq, max_tokens, kv_bits, width, warm);
        const kv_bytes: u64 = seq *| kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| terms.reserved_kv_bytes;
        log.debug("[prefill] chunk {d} for this request (reserve {d} MB beside KV {d} MB)\n", .{ width, prefillTransientReserve(config, kv_bits, width) >> 20, kv_bytes >> 20 });
    }
    return chosen;
}

/// Test seam: false turns the per-chunk adaptive width off.
pub var adaptive_chunk_override: ?bool = null;

/// The per-chunk adaptive width: subordinate to the per-request gate, and only where the bounds leave the width a
/// choice: min == max pins it and turns widening off.
pub fn adaptivePrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    // Arch first: the cheapest and most selective, and this runs once per chunk boundary.
    if (!config.perRequestPrefillChunk()) return false;
    if (!perRequestPrefillChunkEnabled(config)) return false;
    const b = chunkBoundsOf(config);
    if (b.min >= b.max) return false;
    return adaptive_chunk_override orelse true;
}

/// Consecutive supporting probes a widening needs: the probe is taken after `mlx_clear_cache`
/// and never contains a chunk's own peak, so the second reading pays for that blind spot.
pub const PREFILL_WIDEN_PROBES: u8 = 2;

/// What one chunk of `width` costs beyond what is already resident: its transient envelope
/// plus the per-token state the chunk is about to write. The growth term is billed even under
/// the reservation (short prompts do grow per chunk).
pub fn prefillChunkCost(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    width: u64,
    kv_len: u64,
    room: trunk.Room,
) u64 {
    return chunkCostLending(config, kv_bits, width, kv_len, room, lendableBytes(config));
}

fn chunkCostLending(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, lent: u64) u64 {
    // An arch whose forward's cap grows with the position it ends at prices the chunk as the forward it becomes.
    const transient = archHook("chunkTransientAt", u64, config, .{ kv_bits, width, kv_len }) orelse prefillTransientReserveAtKv(config, kv_bits, width, kv_len);
    return (transient -| lent) +| chunkGrowthBytes(config, kv_bits, width, kv_len, room);
}

/// The rows each cache buffer is regrown to when a chunk of `width` rows at `kv_len` passes what the cache holds (`room`):
/// the allocators' own growth rule (`KVCache.heldRows`), the KV's in tokens and the history's in rows of
/// `indexer_compress_ratio` tokens, as tokens. 0 where the buffer has the rows already, or where the request's commit holds them.
const ChunkGrowth = struct { kv_rows: u64, state_rows: u64 };

fn chunkGrowth(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) ChunkGrowth {
    const KV = trunk.KVCache;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const end = kv_len +| width;
    const kv_cap = kv_len +| room.kv_free;
    const state_cap = (kv_len +| ratio - 1) / ratio +| room.state_free;
    const state_need = (end +| ratio - 1) / ratio;
    const state_hold = room.hold.per(ratio);
    // A reserved request's admission commit (`cacheCommitBytes`) already holds the rows its reservation grows the cache
    // to: only a regrow past them is the chunk's.
    const kv_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, room.hold.reserve, room.hold, &.{}) else 0;
    const state_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, state_hold.reserve, state_hold, &.{}) else 0;
    const kv_rows = if (end <= kv_cap) 0 else KV.heldRows(kv_cap, end, room.hold, &.{});
    const state_rows = if (state_need <= state_cap) 0 else KV.heldRows(state_cap, state_need, state_hold, &.{});
    return .{
        .kv_rows = if (kv_rows <= kv_commit) 0 else kv_rows,
        .state_rows = if (state_rows <= state_commit) 0 else state_rows *| ratio,
    };
}

/// What a chunk's rows add to the cache. On a Cooler load a buffer that outgrows its capacity is replaced by one of the
/// rows the allocators' growth rule makes of it from the capacity it holds now (`room`), held at its pool size class
/// (`pooledCacheBytes`) beside the old one, which the pool's in-use reading already counts: the whole new buffer is
/// what the chunk takes. A cache with the rows to spare grows nothing.
pub fn chunkGrowthBytes(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room) u64 {
    // An arch whose rows are not the KV cache's grows them by its own rule, from the capacity it holds.
    if (archHook("chunkGrowthBytes", u64, config, .{ kv_bits, width, kv_len, room })) |bytes| return bytes;
    const kv_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const state_tok = statePerTokenBilled(config);
    if (!cooler_side.onEngine(config)) return width *| (kv_tok +| state_tok);
    const grown = chunkGrowth(config, width, kv_len, room);
    return pooledCacheBytes(config, grown.kv_rows *| kv_tok) +| pooledCacheBytes(config, grown.state_rows *| state_tok);
}

/// The room a cache gives the chunk after the one `chunkGrowth` priced, which grew it to those rows: a cold cache's, which the
/// policy alone grows (a reservation's rows are its commit's, which this does not walk).
fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) trunk.Room {
    if (archHook("roomAfter", trunk.Room, config, .{ width, kv_len, room })) |after| return after;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const grown = chunkGrowth(config, width, kv_len, room);
    const end = kv_len +| width;
    const kv_cap = if (grown.kv_rows > 0) grown.kv_rows else kv_len +| room.kv_free;
    const state_cap = if (grown.state_rows > 0) grown.state_rows / ratio else (kv_len +| ratio - 1) / ratio +| room.state_free;
    return .{ .kv_free = kv_cap -| end, .state_free = state_cap -| (end +| ratio - 1) / ratio, .hold = room.hold };
}

/// The widest ladder width, at most `top`, whose first chunk fits `headroom` with no decoder pool borrowed: a load's
/// served warm runs before the server installs the borrow. 0 when none does.
pub fn widestChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    for (PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and chunkCostLending(config, kv_bits, w, 0, .{}, 0) <= headroom) return w;
    }
    return 0;
}

/// The served warm's longest prompt at `chunk`-row chunks (`cooler_warm.warmServed`): past a sparse indexer's budget, and
/// past one chunk.
pub fn warmLongestPrompt(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const past_budget: u64 = if (config.indexer_budget > 0) @as(u64, config.indexer_budget) + 300 else 0;
    return @max(past_budget, chunk + 1);
}

/// The dearest forward of the served warm's longest prompt at `chunk`-row chunks, as its prefill runs it (the pinned
/// width, a merged tail of up to `TAIL_MERGE_MAX`, with and without the checkpoint stride), lending no decoder pool: the
/// warm runs before the server installs the borrow.
pub fn warmChunkPeakBytes(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    const prefix_len: usize = @intCast(warmLongestPrompt(config, chunk) - 1);
    var peak: u64 = 0;
    for ([_]usize{ 0, launch_state.ssm_checkpoint_stride }) |stride| {
        var walk = prefill_plan.ForwardWalk.init(prefix_len, @intCast(chunk), stride, false);
        // A cold cache: each forward finds what the ones before it grew it to.
        var room: trunk.Room = .{};
        while (walk.next()) |f| {
            peak = @max(peak, chunkCostLending(config, kv_bits, f.end - f.pos, f.pos, room, 0));
            room = roomAfter(config, f.end - f.pos, f.pos, room);
        }
    }
    return peak;
}

/// The widest rung up to `top` whose served warm fits `headroom` (`warmChunkPeakBytes`); 0 when none does.
pub fn warmChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    for (PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and warmChunkPeakBytes(config, kv_bits, w) <= headroom) return w;
    }
    return 0;
}

/// What a load's served warm needs free beside the load at its narrowest admissible chunk (`chunkBoundsOf(config).min`,
/// defaulting to the ladder's narrowest rung when `--prefill-chunk-min` is unset).
pub fn warmFloorChunkBytes(config: *const model_mod.ModelConfig) u64 {
    const min_chunk: u64 = switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| b.min,
        .refused => PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1],
    };
    return warmChunkPeakBytes(config, defaultKvBits(config), min_chunk);
}

/// The decoder pools a prefill may still release for its working set (`ModelConfig.expert_borrow_bytes`); 0 where the arch lends none.
pub fn borrowableBytes(config: *const model_mod.ModelConfig) u64 {
    return @atomicLoad(u64, &config.expert_borrow_bytes, .monotonic);
}

/// What this model's next prefill takes its working set from: the pools it may still release and those already lent out
/// of it, whose lessee it becomes (`leaseHolderHeadroomNow` counts them free). A request bill and a chunk's width cost
/// net this out, and the live reading they are compared with holds the lent pools off (`promisedActive`): each pool is
/// moved once.
pub fn lendableBytes(config: *const model_mod.ModelConfig) u64 {
    return borrowableBytes(config) +| @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
}

/// The width the next chunk runs at. Asymmetric because a Metal abort is uncatchable: HOLD
/// while `headroom >= cost(current)` (the estimator carries its own 5/4); STEP DOWN at once,
/// by as many rungs as it takes, floored at `PREFILL_CHUNK_FLOOR`; WIDEN one rung only at
/// 1.25x its cost, after `PREFILL_WIDEN_PROBES` supporting probes, up to `cap`, never after a
/// step-down. `cap` is the widest width this arch forwards for this prompt, not a raw rung.
pub fn adaptivePrefillWidth(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    kv_len: u64,
    headroom: u64,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
) u32 {
    if (cap == 0 or current == 0) return current;
    const floor: u32 = @min(cap, chunkBoundsOf(config).min);

    if (adaptiveChunkCost(config, kv_bits, current, kv_len, st.room, st.loop_end) > headroom) {
        st.supporting = 0;
        st.ratcheted = true;
        var best: u32 = floor;
        for (PREFILL_CHUNK_LADDER) |rung| {
            const w: u32 = @min(rung, cap);
            if (w >= current or w < floor) continue;
            if (adaptiveChunkCost(config, kv_bits, w, kv_len, st.room, st.loop_end) <= headroom) {
                best = w;
                break;
            }
        }
        return @min(best, current);
    }

    var next: u32 = 0;
    for (PREFILL_CHUNK_LADDER) |rung| {
        const w: u32 = @min(rung, cap);
        if (w > current and w >= floor and (next == 0 or w < next)) next = w;
    }
    if (next == 0 or st.ratcheted) {
        st.supporting = 0;
        return current;
    }
    const asked: u64 = chunkAsk(config, adaptiveChunkCost(config, kv_bits, next, kv_len, st.room, st.loop_end));
    if (asked > headroom) {
        st.supporting = 0;
        return current;
    }
    st.supporting +|= 1;
    if (st.supporting < PREFILL_WIDEN_PROBES) return current;
    st.supporting = 0;
    return next;
}

/// The one live headroom of a forward: what a prefill chunk's width, the served warm, an image encode and DeepSeek's
/// borrow all fit their working set in, and what admission compares against (`admissionAvailableFor`). Read once per
/// chunk boundary after its `mlx_clear_cache`.
pub fn prefillHeadroomNow(config: *const model_mod.ModelConfig, staged_host: u64) u64 {
    // The SSD write-through stages chunk blobs as host bytes behind a ~1 GiB permit that
    // `mlx_get_active_memory` does not count; on unified memory they are the same pool. Read at
    // the hook site (inference thread) and passed in. A chunk's forward runs under its cap: compared at the bound.
    return headroomNow(config, staged_host).bound();
}

/// What an arch keeps parked beside its active bytes that no forward of it may take (DeepSeek's decode pool and the
/// engine's free buffers); 0 elsewhere.
fn parkedBytes(config: *const model_mod.ModelConfig, engine_free: u64) u64 {
    return archHook("parkedBytes", u64, config, .{engine_free}) orelse 0;
}

/// What admission reads now (`admissionAvailableFor` over the live readings): the bill's width and the width the
/// scheduler runs the request at (`requestPrefillChunkNow`) read this one number.
pub fn admissionAvailableNow(config: *const model_mod.ModelConfig) u64 {
    const active_mem: usize = gpu_mem.activeBytes();
    return admissionAvailableFor(config, currentGpuMemoryCeiling(active_mem), promisedActive(active_mem, config), gpu_mem.engineFree());
}

/// What a reading whose promise outlives a lease counts in use: the active bytes, the decoder pools lent out of
/// them, which their lessee's read-back takes back, and each load on the ledger at its whole budget but `reader`'s own
/// (D90: `ledger.unseenBeside`). Only the lessee's own reading (`leaseHolderHeadroomNow`) counts the lent pools free.
/// The ceiling is read from the active bytes alone: the lent pages are the system's until the read-back.
pub fn promisedActive(active: u64, reader: ?*const model_mod.ModelConfig) u64 {
    return active +| gpu_mem.lentBytes() +| ledger_mod.unseenBeside(if (reader) |c| c.static_ledger else null);
}

/// One reading of the memory a forward, an encode or a pool's read-back may take now. `live` is the ceiling less the
/// bytes in use, staged and parked; `reusable` the engine's free buffers `live` counted out as parked, which a forward
/// or an encode under its own cap on the engine reuses before it asks for more (`reusableUnderCap`).
pub const Headroom = struct {
    live: u64,
    reusable: u64 = 0,

    /// What a forward or an encode of `need` bytes may take.
    pub fn forNeed(self: Headroom, need: u64) u64 {
        return self.live +| @min(self.reusable, need);
    }

    /// The bound a need is compared against: a need fits exactly when it is at most this (`forNeed`'s fixed point).
    pub fn bound(self: Headroom) u64 {
        return self.live +| self.reusable;
    }
};

/// PURE: the one `Headroom` every live check reads, over the readings.
pub fn headroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) Headroom {
    return .{
        .live = liveHeadroomFrom(config, ceiling, active, staged_host, engine_free),
        .reusable = archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0,
    };
}

/// `headroomFrom` over the live readings, the lent decoder pools held off (`promisedActive`).
pub fn headroomNow(config: *const model_mod.ModelConfig, staged_host: u64) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    return headroomFrom(config, currentGpuMemoryCeiling(active_mem), promisedActive(active_mem, config), staged_host, gpu_mem.engineFree());
}

/// The one reading that counts lent decoder pools free: their lessee's (DeepSeek's borrow, for its prefill's releases
/// and its read-back), and only its OWN (`ModelConfig.expert_lent_bytes`), whose own forwards take them back. Another
/// model's stay in use, as for every promise.
pub fn leaseHolderHeadroomNow(config: *const model_mod.ModelConfig) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    const own = @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
    return headroomFrom(config, currentGpuMemoryCeiling(active_mem), promisedActive(active_mem, config) -| own, 0, gpu_mem.engineFree());
}

/// PURE half of `prefillHeadroomNow`.
pub fn liveHeadroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) u64 {
    return prefillHeadroomFrom(ceiling, active, staged_host) -| parkedBytes(config, engine_free);
}

/// What admission compares a request's bill against: the live headroom, plus the parked bytes the bill holds itself
/// (an arch's `billedParkedBytes`: DeepSeek's decode pool on MLX, none on Cooler) and the engine's free buffers its
/// forwards reuse under their caps (`Headroom.bound`), so admission and every live check read one number.
pub fn admissionAvailableFor(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, engine_free: u64) u64 {
    const billed = archHook("billedParkedBytes", u64, config, .{}) orelse 0;
    const reusable = archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0;
    return admissionAvailable(ceiling, active) -| (parkedBytes(config, engine_free) -| billed -| reusable);
}

/// What a context is priced against at a reading (`memoryContextAtChunk`, an arch's `memoryContext`): admission's own
/// available with no engine buffer free, the least it reads at that ceiling, less the cache's share.
pub fn contextBudget(config: *const model_mod.ModelConfig, ceiling: u64, active: u64) u64 {
    return admissionAvailableFor(config, ceiling, active, 0) -| ctxCacheShare(ceiling, active, ctxSizingCacheReserve(config));
}

/// The ceiling less what is in use and staged, before an arch's parked bytes (`liveHeadroomFrom`).
pub fn prefillHeadroomFrom(ceiling: u64, active: u64, staged_host: u64) u64 {
    return ceiling -| active -| staged_host;
}

/// Does a widen the pre-tick probe chose still fit after the interleave tick allocated for
/// co-tenant slots? Same 1.25 bar, same estimator, same live KV.
pub fn adaptivePrefillWidenStillFits(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    want: u32,
    loop_end: ?usize,
    room: trunk.Room,
    staged_host: u64,
) bool {
    if (!adaptivePrefillChunkEnabled(config)) return false;
    const headroom = prefillHeadroomNow(config, staged_host);
    const asked: u64 = chunkAsk(config, adaptiveChunkCost(config, kv_bits, want, pos, room, loop_end));
    if (asked <= headroom) return true;
    log.info("[prefill] widen to {d} withdrawn at pos {d} (headroom {d} MB after the decode tick, cost {d} MB)\n", .{
        want,
        pos,
        headroom >> 20,
        asked >> 20,
    });
    return false;
}

/// Impure wrapper the prefill loop reaches through `services.admission.adapt`. Logs one
/// line per change, never per boundary (the bench harness greps it).
pub fn adaptivePrefillWidthNow(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
    staged_host: u64,
) u32 {
    if (!adaptivePrefillChunkEnabled(config)) return current;
    const headroom = prefillHeadroomNow(config, staged_host);
    // `pos` is the live KV this chunk will attend to (see `prefillTransientReserveAtKv`).
    const next = adaptivePrefillWidth(config, kv_bits, pos, headroom, current, cap, st);
    if (next != current) {
        // Quote the number it compared: `prefillChunkCost` at this KV.
        log.info("[prefill] width {d} -> {d} at pos {d} (headroom {d} MB, cost {d} MB)\n", .{
            current,
            next,
            pos,
            headroom >> 20,
            adaptiveChunkCost(config, kv_bits, next, pos, st.room, st.loop_end) >> 20,
        });
    }
    return next;
}

/// `prefillChunkCost` of the forward a chunk of `width` at `kv_len` runs, a tail the loop absorbs at `loop_end` included
/// (`prefill_plan.adaptiveForwardRows`); the width alone where the end is not known.
fn adaptiveChunkCost(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, loop_end: ?usize) u64 {
    const rows: u64 = if (loop_end) |e| prefill_plan.adaptiveForwardRows(@intCast(kv_len), e, @intCast(width)) else width;
    return prefillChunkCost(config, kv_bits, rows, kv_len, room);
}

/// What a request may allocate: the ceiling less MLX's allocations. The SSD writers' host bytes are
/// pageable memory outside the wired limit, so the ceiling's margin under it is the only reserve.
pub fn admissionAvailable(total_limit: u64, active_mem: u64) u64 {
    return total_limit -| active_mem;
}

/// The hot cache is read once, as the published evictable atomic, never billed on top.
/// `model` is the requested model, whose own hot cache alone is credited; null credits none.
pub fn prefillAdmissionBill(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: WarmPrefix) AdmissionBill {
    // A load on the ledger prices a request by `static_bill.reservation`, never here.
    std.debug.assert(config.static_ledger == null);
    const heads = config.num_attention_heads;
    if (heads == 0) return .{ .needed = 0, .available = std.math.maxInt(u64) };
    const seq: u64 = @intCast(prompt_len);

    const kv_cfg: trunk.KVQuantConfig = kv_override orelse configuredKvQuantFor(config);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    // Available = the lesser of Metal's static working-set max and what is physically reachable
    // now (#64). Read before the width is chosen: on a per-request arch the width is a function of it.
    const available = admissionAvailableNow(config);

    // A vision prefill chunks like text since issue #197 (the splice resumes
    // its row index across chunks), so it bills the chunk-bounded envelope —
    // UNLESS the SUSHI_VISION_CHUNKED=0 kill switch restored the
    // whole-prompt forward, in which case `unchunked_prefill` bills the real
    // width. Call sites pass prefill_plan.visionPrefillUnchunked(has_vision)
    // so the guard and the prefill loop cannot disagree.
    //
    // Otherwise the width comes from `requestPrefillPick`, the same rule the scheduler pins with.
    const chosen: u32 = if (unchunked_prefill) 0 else requestPrefillPick(config, seq, max_tokens, kv_bits, available, false, warm);
    const chunk: u64 = if (unchunked_prefill)
        @max(seq, 1)
    else
        @intCast(prefill_plan.prefillWidth(config, prompt_len, chosen));
    // RAM hot-cache restores rebind MLX array handles by refcount; they do not
    // allocate another copy of the cached buffers. `active_mem` above already
    // includes the resident entry, while `prefillMemoryNeeded` bills the full
    // destination KV capacity that may be allocated when the restored cache
    // grows. Adding the resident entry here again would invent a third copy
    // and reject long warm prompts (and even cache misses) spuriously.
    const needed: u64 = prefillNeededAtChunk(config, seq, max_tokens, kv_bits, chunk, warm);
    // The requested model's published gauge, never the cache: that is inference-thread state. Stale by at most one
    // entry, which is all a hint has to be. A prefill evicts only its own model's cache, so no other is credited.
    const sch = launch_state.global_scheduler;
    const gauge: ?*prefix_cache_mod.HotCacheGauge = if (sch == null) null else if (model) |m| &m.hot_gauge else null;
    const evictable: u64 = if (gauge) |g| g.resident.load(.monotonic) else 0;
    // Prompt-aware when the caller has the ids: an entry this prompt could not restore from is
    // genuinely evictable.
    const reclaimable: u64 = if (gauge) |g|
        if (prompt_tokens) |toks| g.reclaimableFor(sch.?.io, toks) else g.reclaimable.load(.monotonic)
    else
        0;
    return creditedAdmissionBill(config, needed, available, evictable, reclaimable, chunk);
}

/// PURE: the bill with the hot-cache credits on an arch that evicts to admit
/// (`admissionEvictsHotCache`). Elsewhere both credits are zero, so both admit arms go dead and
/// the single `needed > available` refusal stands. The publishers stay on every arch.
pub fn creditedAdmissionBill(config: *const model_mod.ModelConfig, needed: u64, available: u64, evictable: u64, reclaimable: u64, chunk: u64) AdmissionBill {
    if (!config.admissionEvictsHotCache()) {
        return .{ .needed = needed, .available = available, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = lendableBytes(config) };
    }
    return .{ .needed = needed, .available = available, .evictable = evictable, .reclaimable = reclaimable, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = lendableBytes(config) };
}

/// Bytes of the resident hot cache this prompt pins: residency less what an eviction can prove
/// it will return. Non-zero means an entry this prompt would restore from is holding memory
/// that neither goes back nor has to be allocated again; the connection thread cannot price
/// how much, so it defers to the inference thread's `WarmPrefix` bill.
pub fn pinnedResidentBytes(bill: AdmissionBill) u64 {
    return bill.evictable -| bill.evictionCredit();
}

/// What the admission guard decided, from one bill so the log line and the arm agree: fits
/// outright, fits once the hot cache gives back what it provably can, or does not fit.
pub const AdmissionVerdict = enum {
    admit,
    evict,
    refuse,

    pub fn name(self: AdmissionVerdict) []const u8 {
        return switch (self) {
            .admit => "admit",
            .evict => "evict",
            .refuse => "refuse",
        };
    }
};

pub fn admissionVerdict(bill: AdmissionBill) AdmissionVerdict {
    if (bill.fits()) return .admit;
    if (bill.fitsAfterEviction()) return .evict;
    return .refuse;
}

/// The generation of `markReadyLocked` the last info-level admission line was emitted for.
var admission_logged_generation = std.atomic.Value(u64).init(std.math.maxInt(u64));

/// Has a model become resident since the last time this returned true? Consuming, so N racing connection threads produce one line.
fn firstRequestAfterLoad() bool {
    const gen = model_registry_mod.load_generation.load(.monotonic);
    const last = admission_logged_generation.load(.monotonic);
    if (gen == last) return false;
    return admission_logged_generation.cmpxchgStrong(last, gen, .monotonic, .monotonic) == null;
}

/// The level one admission line is emitted at: info on the first request after a load and
/// whenever the bill is within 10% of what is available; debug otherwise.
pub fn admissionLogLevel(needed: u64, available: u64, first_after_load: bool) log.Level {
    if (first_after_load) return .info;
    // `needed > 0.9 * available` without floating point or overflow.
    if (needed *| 10 > available *| 9) return .info;
    return .debug;
}

/// One line per request at the admission decision, on admitted requests too. Every field comes
/// off the same `bill` the arms act on. The level check runs first.
pub fn logAdmissionDecision(bill: AdmissionBill) void {
    // `info` is the loudest level this line is emitted at, and `firstRequestAfterLoad` consumes its token.
    if (!log.enabled(.info)) return;
    const level = admissionLogLevel(bill.needed, bill.available, firstRequestAfterLoad());
    if (!log.enabled(level)) return;
    const mb = 1024 * 1024;
    log.atLevel(level, "[admission] needed={d} MB lendable={d} MB available={d} MB reclaimable={d} MB width={d} verdict={s}\n", .{
        bill.needed / mb,
        bill.lendable / mb,
        bill.available / mb,
        bill.evictionCredit() / mb,
        bill.chunk,
        admissionVerdict(bill).name(),
    });
}

/// Inference-thread predicate behind the scheduler's admission hook: does this request fit
/// right now, with live memory re-read? Every input is forwarded, none defaulted (a hardcoded
/// `kv_override = null` priced a `kv_quant: 4` request at fp16 and evicted a cache for nothing).
pub fn prefillFitsNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: scheduler_mod.CheckpointPlan) bool {
    if (config.static_ledger != null) return true;
    // `fits` reads no hot-cache credit: the pass that calls this evicts and asks again.
    return prefillAdmissionBill(config, null, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, .{
        .matched_tokens = warm_matched,
        .capacity_tokens = warm_capacity,
        .will_donate = warm_will_donate,
        .mtp_on = enable_mtp,
        .checkpoints = checkpoints.keep,
        .released = checkpoints.released,
        .thought = checkpoints.thought,
    }).fits();
}

/// The cold bill, live memory re-read, for the scheduler's sibling hold.
pub fn prefillBillNumbersNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, enable_mtp: bool) slot_admission.MemoryBill {
    const bill = prefillAdmissionBill(config, null, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, .{ .mtp_on = enable_mtp });
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    return .{ .needed = bill.needed, .available = bill.available, .commit = admissionCommitBytes(config, prompt_len, max_tokens, kv_bits, bill.chunk, .{ .mtp_on = enable_mtp }), .held = bill.needed -| billMargin(config) };
}

/// Bytes the bill prices for a request's cache that it allocates AFTER admission. A native GLM
/// MLA cache grows row by row (a DFlash2 request reserves it after prefill); a Qwen or MiMo
/// request takes its reserved capacity at its first grow, so it is resident before the next admission. `chunk` is the
/// width the request is admitted and reserved at. It is the decode phase's cache part, never a bill: the storage still
/// to come and the regrow's transient, which a later admission leaves free beside its own `needed` (its larger phase)
/// because the regrow lands while that request is resident. The prefill chunk's transient is not in it.
pub fn admissionCommitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    const stored = archHook("commitBytes", u64, config, .{ prompt_len, max_tokens, kv_bits, chunk, warm.mtp_on }) orelse return 0;
    // The decode regrow (`decodeRegrowBytes`) starts from the capacity a restore holds, which the arch's hook is not given.
    // A request's end holds either the regrow's transient (MLX) or its commit's trim copy (Sushi Cooler), never both.
    return stored +| @max(decodeRegrowBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm), commitTrimBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm));
}

/// The inference thread's refusal, quoting the numbers it compared.
pub fn logPrefillRefusal(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: scheduler_mod.CheckpointPlan) ?model_registry_mod.MemoryContextRefusal {
    if (config.static_ledger != null) return null;
    // The same warm inputs the probe was refused on, the checkout decision included.
    const warm = WarmPrefix{
        .matched_tokens = warm_matched,
        .capacity_tokens = warm_capacity,
        .will_donate = warm_will_donate,
        .mtp_on = enable_mtp,
        .checkpoints = checkpoints.keep,
        .released = checkpoints.released,
        .thought = checkpoints.thought,
    };
    const bill = prefillAdmissionBill(config, model, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, warm);
    // "Narrowest width tried" is only true where the ladder was walked.
    const width_note: []const u8 = if (perRequestPrefillChunkEnabled(config)) "the narrowest width tried" else "the pinned width";
    // The comparison first (`fitsAfterEviction` spelled out), then the residency as context, with
    // the part eviction cannot take named.
    const u = Mem.unitOf(bill.needed, bill.available +| bill.evictable);
    log.warn("  prompt {d} tokens needs {f} at prefill chunk {d} ({s}), {f} available + {f} the hot cache can give back ({f} resident, {f} of it pinned by this request's own prefix) — refused before prefill\n", .{
        prompt_len,
        Mem.need(bill.needed, u),
        bill.chunk,
        width_note,
        Mem.have(bill.available, u),
        Mem.have(bill.evictionCredit(), u),
        Mem.have(bill.evictable, u),
        Mem.have(pinnedResidentBytes(bill), u),
    });
    const context = requestContextRefusal(config, prompt_len, max_tokens, kv_cfg, bill, warm);
    if (context) |r| log.warn("  maximum context at KV{d}, prefill chunk {d}: {d} tokens\n", .{ r.kv_bits, r.chunk, r.maximum });
    return context;
}

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;

/// Get the Metal max buffer allocation limit (~75% of system unified memory).
pub fn getMetalBufferLimit() u64 {
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    _ = sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0);
    if (mem == 0) return 8 * 1024 * 1024 * 1024; // fallback 8GB
    return mem * 75 / 100;
}

test "every enabled arch's bill is part of the build" {
    inline for (std.enums.values(arch_registry.Tag)) |tag| _ = arch_registry.Mod(tag).bill;
}

test "a load that fixed a chunk narrower than the SSD tier's hold grid walks and checkpoints at the grid, as an adaptive one does" {
    for ([_]u32{ 512, 2048, 4096, 8192 }) |chunk| {
        var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .static_prefill_chunk = chunk };
        // No point is taken off the grid the tier holds its points on, and a chunk splits only on that grid.
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), walkStride(&cfg, 256, chunk));
        try std.testing.expectEqual(@as(usize, 8192), walkStrideBase(&cfg, chunk, false));
        // A named max is the grid the owner asked for.
        cfg.overrides.prefill_chunk_max = 2048;
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), walkStride(&cfg, 256, @min(chunk, 2048)));
        try std.testing.expectEqual(@as(u64, 0), walkStride(&cfg, 0, chunk));
    }
}

test "effectiveSsmCheckpointStride: zero capacity disables both tiers, RAM-off preserves disk" {
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 0, true, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 0, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, 32, true, 0));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, 32, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 32, false, 0));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(0, 32, true, 0));
}

test "the hot-cache boot line names RAM retention and the SSD tier before the attention layout" {
    const t = std.testing;
    var buf: [192]u8 = undefined;
    try t.expect(std.mem.startsWith(u8, hotCacheDisabledLine(&buf, false, false, true), "Prefix cache: OFF"));
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, true, false, true), "full-attention-interval") != null);
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, false, true, false), "disabled by scheduler") != null);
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
    try t.expectEqual(limit - 1 * gib, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(8);
    try t.expectEqual(limit - 8 * gib, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(2);
    try t.expectEqual(limit - 2 * gib, ceilingNow().floor().?);
    // A saved margin of 0 is a margin of 0, not the default.
    launch_state.setWiredMarginFile(0);
    try t.expectEqual(@as(u64, 0), launch_state.wiredMarginBytes());
    launch_state.wired_margin_flag_bytes = 4 * gib;
    try t.expectEqual(limit - 4 * gib, ceilingNow().floor().?);
}

test "static bill defaults wired margin to 0 GiB while dynamic bill defaults to 1 GiB, unless overridden" {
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
    try t.expectEqual(gib, dyn.margin);
    try t.expectEqual(@as(u64, 0), st.margin);
    try t.expectEqual(limit - gib, dyn.planning());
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
    // No reading keeps the operator's margin; a floor above margin - slack widens it.
    try t.expectEqual(launch_state.WIRED_LIMIT_MARGIN_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 0));
    try t.expectEqual(launch_state.WIRED_LIMIT_MARGIN_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 256 * mb));
    try t.expectEqual(620 * mb + GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 620 * mb));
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

test "Sushi quant memory production context CPU audit" {
    const raw = std.c.getenv("SUSHI_MEMORY_AUDIT_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.span(raw);
    var cfg = try model_mod.parseConfig(std.testing.io, std.testing.allocator, path);
    defer cfg.deinit(std.testing.allocator);
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    const saved_width = settings_resolve.launch;
    defer settings_resolve.launch = saved_width;
    launch_state.server_config.max_context_size = 500000;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    const budget: u64 = 16 << 30;
    const bill = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expect(sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    if (bill.max_context < cfg.contextCap()) try std.testing.expect(sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
}

test "Sushi quant memory rejects an oversized context with an exact maximum at KV8" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    const saved_mtp = launch_state.configured_mtp;
    defer launch_state.configured_mtp = saved_mtp;
    const saved_kv = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved_kv;
    const saved_width = settings_resolve.launch;
    defer settings_resolve.launch = saved_width;
    launch_state.server_config.max_context_size = 500000;
    launch_state.configured_kv_quant = null;
    launch_state.configured_mtp = false;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .exl3_k4;
    const budget = sushiContextBytesAt(&cfg, 128000, 8).bytes;
    const bill = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expectEqual(@as(u32, 500000), bill.requested_context);
    try std.testing.expect(bill.needed > budget);
    try std.testing.expectEqual(@as(u32, 128000), bill.max_context);
    try std.testing.expect(sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    try std.testing.expect(sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
    try std.testing.expectEqual(@as(u64, 2048), sushiContextBytesAt(&cfg, 128000, 8).chunk);
    try std.testing.expect(maxSushiContextForBudget(&cfg, 4, budget) > bill.max_context);
    try std.testing.expectEqual(@as(u32, 0), maxSushiContextForBudget(&cfg, 8, 0));
    launch_state.configured_mtp = true;
    try std.testing.expect(loadServingBill(&cfg, budget).?.max_context < bill.max_context);
    var mimo = try model_mod.parseConfigFromJson(std.testing.allocator, arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest);
    defer mimo.deinit(std.testing.allocator);
    mimo.expert_layout = .exl3_k4;
    const mimo_budget = sushiContextBytesAt(&mimo, 64000, 8).bytes;
    const mimo_bill = loadServingBill(&mimo, mimo_budget).?;
    try std.testing.expectEqual(@as(u32, 64000), mimo_bill.max_context);
    launch_state.server_config.max_context_size = 0;
    cfg.overrides.ctx = 4096;
    cfg.overrides.kv_quant = trunk.KVQuantConfig.affine(4);
    const settings = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u32, 4096), settings.requested_context);
    try std.testing.expectEqual(@as(u64, 4), settings.kv_bits);
    launch_state.server_config.max_context_size = 8192;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    try std.testing.expectEqual(@as(u32, 8192), loadServingBill(&cfg, budget).?.requested_context);
    try std.testing.expectEqual(@as(u64, 8), loadServingBill(&cfg, budget).?.kv_bits);
    cfg.expert_layout = .mxfp4_individual;
    try std.testing.expectEqual(@as(?model_load.LoadServingBill, null), loadServingBill(&cfg, budget));
    cfg.expert_layout = .exl3_k4;
    cfg.expert_streaming = true;
    try std.testing.expectEqual(@as(?model_load.LoadServingBill, null), loadServingBill(&cfg, budget));
}

test "admission's headroom is the ceiling less MLX's bytes, and never wraps" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 21 * gib), admissionAvailable(100 * gib, 79 * gib));
    try t.expectEqual(@as(u64, 0), admissionAvailable(100 * gib, 101 * gib));
}

test "defaultPrefixCacheAsk: an unnamed budget holds one session at the working context, never under 2 GB" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576; // 262k-token qwen4_exp session, ~6 GB
    try t.expectEqual(session, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session));
    // A short working context keeps the old floor.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, gb));
    // An operator's number stands, even one equal to the default.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, true, session));
    try t.expectEqual(32 * gb, defaultPrefixCacheAsk(32 * gb, true, session));
    try t.expectEqual(@as(u64, 0), defaultPrefixCacheAsk(0, true, session));
    // Any other ask is someone's choice and stands.
    try t.expectEqual(256 * 1024 * 1024, defaultPrefixCacheAsk(256 * 1024 * 1024, false, session));
}

test "defaultPrefixCacheAsk: the machine's headroom still caps the defaulted ask" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576;
    const ask = defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session);
    // 16 GB ceiling, 11 GB weights, 1 GB live context, 1.5 GB prefill reserve: 2.5 GB left.
    try t.expectEqual(gb * 5 / 2, clampedPrefixCacheMem(ask, 16 * gb, 11 * gb, gb, gb * 3 / 2));
    // A big machine gets the whole session.
    try t.expectEqual(session, clampedPrefixCacheMem(ask, 200 * gb, 80 * gb, gb, 2 * gb));
}

test "oneSessionEntryBytes: a ringed session is billed with its ring and every checkpoint an entry keeps" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2FlashBillConfig();
    const ctx: u64 = 454_656;
    cfg.pinned_context = @intCast(ctx);
    const ring = cfg.swaRingBytes() + prefix_cache_mod.RING_CHECKPOINT_MAX * cfg.swaRingCheckpointBytes();
    try t.expect(ring > 0);
    const entry = oneSessionEntryBytes(&cfg, 8, ctx, 2048);
    try t.expectEqual(sessionBytesPerToken(&cfg, 8) * (ctx + PREFILL_CHUNK_LADDER[0]) + kvBytesPerTokenAtBits(ring, 8), entry);
    // Past the 2 GB default at kv8: the sessions that cold-prefilled every turn.
    try t.expect(entry > launch_state.PREFIX_CACHE_MEM_DEFAULT);
}

test "oneSessionFor: a full MiMo cache leaves a cold full-context prompt its bill at the pinned width" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.mimoV2FlashBillConfig();
    const ctx: u64 = 454_656;
    cfg.pinned_context = @intCast(ctx);
    const chunk: u64 = 2048;
    const weights: u64 = 97 * GiB;
    const ceiling: u64 = weights + 14 * GiB;
    const saved = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved;
    launch_state.server_config.default_force_mtp = false;
    // Off, then the served default: the heads on for every request that leaves MTP out.
    for ([_]?bool{ false, null }) |mtp| {
        cfg.overrides.mtp = mtp;
        const ask = defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, oneSessionFor(&cfg, 8, ceiling, weights, 0, ctx, chunk).ask());
        try t.expect(ask > launch_state.PREFIX_CACHE_MEM_DEFAULT);
        // The ungated arch refuses rather than evicts to admit, so the cache must not take that bill.
        try t.expect(prefillNeededAtChunk(&cfg, ctx, 0, 8, chunk, .{ .mtp_on = mtp == null }) <= ceiling - weights - ask);
    }
    try t.expect(oneSessionFor(&cfg, 8, ceiling, weights, 0, ctx, chunk).bill > prefillNeededAtChunk(&cfg, ctx, 0, 8, chunk, .{}));
}

test "clampedPrefixCacheMem: the budget never exceeds what the weights leave under the ceiling" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The crash's numbers: 96 GB ceiling, ~70 GB weights, ~6.4 GB of 262k-ctx
    // KV, ~4 GB prefill reserve, --prefix-cache-mem 40 GB → ~15.6 GB budget.
    const crash = clampedPrefixCacheMem(40 * GB, 96 * GB, 70 * GB, 6 * GB + (400 << 20), 4 * GB);
    try t.expect(crash >= 10 * GB and crash < 16 * GB);
    // Small model with plenty of headroom: the request is untouched.
    try t.expectEqual(8 * GB, clampedPrefixCacheMem(8 * GB, 96 * GB, 20 * GB, 2 * GB, 2 * GB));
    // requested == 0 (byte cap disabled today): headroom still bounds it.
    try t.expectEqual(96 * GB - 80 * GB, clampedPrefixCacheMem(0, 96 * GB, 70 * GB, 6 * GB, 4 * GB));
    // No headroom at all: never 0 — initWithMem reads 0 as "no byte cap".
    try t.expectEqual(@as(u64, 1), clampedPrefixCacheMem(40 * GB, 64 * GB, 70 * GB, 6 * GB, 4 * GB));
}

test "bf16 expert cache admission bills cache workspace bounce and resident trunk" {
    const gb: u64 = 1_000_000_000;
    const fill_peak: u64 = 2 * 5_033_164_800 + 127 * 9_830_400 + 536_870_912;
    const serving: u64 = 9 * gb;
    const needed = 10 * gb + 16 * gb + 60 * gb + 536_870_912 + fill_peak + serving;
    try std.testing.expect(expertStreamingLoadFits(needed, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
    try std.testing.expect(!expertStreamingLoadFits(needed - 1, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
}

test "a default context is served when the margined bill admits it, else the margined memory ceiling" {
    const t = std.testing;
    const dflt: u32 = 1_000_000;
    // The margined memory context reaches the default: it is served whole.
    const reach = memoryContextForMargined(dflt);
    try t.expect(safeAutoContext(reach) >= dflt);
    try t.expectEqual(dflt, autoContextFrom(reach, 1_048_576, dflt));
    try t.expectEqual(dflt, autoContextFrom(4_000_000, 1_048_576, dflt));
    // Just below it, and at the checkpoint's window, the margined memory value stands, never the default.
    const below = reach - 6 * 1024;
    try t.expect(safeAutoContext(below) < dflt);
    try t.expectEqual(safeAutoContext(below), autoContextFrom(below, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, dflt));
    try t.expectEqual(safeAutoContext(390_144), autoContextFrom(390_144, 1_048_576, dflt));
    // Another architecture has no default: the margin applies as before.
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, 0));
    // The same relation on the load-time bill, so the bill covers what is advertised.
    const MiB: u64 = 1 << 20;
    const roomy = resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt);
    try t.expectEqual(dflt, roomy);
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, 0));
    // An explicit context, from the flag or the pin, outranks it.
    try t.expectEqual(@as(u32, 250_000), resolvedContextForLoad(250_000, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 300_000), resolvedContextForLoad(0, 300_000, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
}

test "a loaded streamed row reports its effective budget, an unloaded one the setting" {
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 0));
    try std.testing.expectEqual(@as(u32, 48), rowSsdBudgetGb(0, 48));
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 48));
    try std.testing.expectEqual(@as(u32, 0), rowSsdBudgetGb(0, 0));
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

test "the user-wire warning fires when the wired bytes pass the lower macOS limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // M5 Max 128 GB: `vm.global_user_wire_limit` defaults to memsize less 20.62 GB.
    const ram: u64 = 137_438_953_472;
    const default_limit: u64 = 116_820_000_000;
    // A streamed DeepSeek load's owned bytes are its ssd budget less the 1 GiB MLX pool.
    const owned = struct {
        fn at(budget_gib: u64) u64 {
            return (budget_gib - 1) * (1 << 30);
        }
    }.at;
    var buf: [384]u8 = undefined;
    try t.expect(userWireWarning(&buf, owned(108), .{ default_limit, default_limit }, 125_000 << 20, ram) == null);
    for ([_]u64{ 111, 114 }) |b| {
        const line = userWireWarning(&buf, owned(b), .{ default_limit, default_limit }, 125_000 << 20, ram) orelse return error.TestExpectedWarning;
        try t.expect(std.mem.indexOf(u8, line, "vm.global_user_wire_limit is 108.7 GB") != null);
        // The declared GPU limit covers the load: the user-wire limits match it.
        try t.expect(std.mem.indexOf(u8, line, "sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000") != null);
    }
    const line = userWireWarning(&buf, owned(111), .{ default_limit, default_limit }, 0, ram).?;
    try t.expect(std.mem.indexOf(u8, line, "wires 111.0 GB") != null);
    try t.expect(std.mem.indexOf(u8, line, "iogpu.wired_limit_mb=113700 vm.global_user_wire_limit=119223091200 ") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 125_000_000_000, 125_000_000_000 }, 125_000 << 20, ram) == null);
    // The per-process limit binds when it is the lower one; unreadable limits never warn.
    try t.expect(std.mem.indexOf(u8, userWireWarning(&buf, owned(111), .{ 125_000_000_000, default_limit }, 0, ram).?, "vm.user_wire_limit is") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 0, 0 }, 0, ram) == null);
    // A 96 GB Mac: the default limit is 15% under memsize; the suggestion stays 12 GB under RAM.
    const ram96: u64 = 103_079_215_104;
    const limit96: u64 = 87_600_000_000;
    try t.expect(userWireWarning(&buf, 80 * GiB, .{ limit96, limit96 }, 0, ram96) == null);
    const l96 = userWireWarning(&buf, 83 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, l96, "iogpu.wired_limit_mb=86100 vm.global_user_wire_limit=90282393600 ") != null);
    // Past what the Mac may wire, raising the limit cannot help: the line says so.
    const none = userWireWarning(&buf, 95 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, none, "sudo") == null);
    try t.expect(std.mem.indexOf(u8, none, "--memory-budget-gb") != null);
}

test "a load's served warm prefills at most the widest ladder chunk the headroom holds with nothing borrowed, stepping down as it shrinks" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_borrow_bytes = 4 << 30;
    const kv_bits: u64 = 8;
    const unborrowed = struct {
        fn cost(c: *const model_mod.ModelConfig, w: u64) u64 {
            var own = c.*;
            own.expert_borrow_bytes = 0;
            return prefillChunkCost(&own, 8, w, 0, .{});
        }
    }.cost;
    try t.expectEqual(@as(u32, 8192), widestChunkAdmitted(&cfg, kv_bits, 8192, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 4096), widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 8192) - 1));
    try t.expectEqual(@as(u32, 4096), widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 4096)));
    try t.expectEqual(@as(u32, 2048), widestChunkAdmitted(&cfg, kv_bits, 2048, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 0), widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 512) - 1));
}

test "ssd budget parses GiB and admits against the wired limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(100 * GiB, try parseSsdBudgetGb("100"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("0"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("513"));
    try t.expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("100.5"));
    // The sysctl is the limit when it is set; otherwise Metal's recommended working set.
    try t.expectEqual(120 * GiB, (Ceiling{ .declared = 120 * GiB, .working_set = 96 * GiB }).planning());
    try t.expectEqual(96 * GiB, (Ceiling{ .working_set = 96 * GiB }).planning());
    try t.expect(ssdBudgetAdmits(80 * GiB, 8 * GiB, 96 * GiB));
    try t.expect(!ssdBudgetAdmits(100 * GiB, 8 * GiB, 96 * GiB));
    try t.expectEqual(@as(u64, 110_592), wiredLimitMbForBudget(100 * GiB, 8 * GiB));
    try t.expectEqual(@as(u64, 1), wiredLimitMbForBudget(1, 0));
}

test "planHotCache: the budget is MONOTONE in the ask" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The defect: a bigger ask stepped the chunk down, shrank the reserve and bought MORE cache
    // (10GB -> 3873 MB, 24GB -> 5703 MB, same box).
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const ctx_tokens: u64 = 262144;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);

    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const plan = planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, ask, 0);
        try t.expect(plan.budget >= prev);
        try t.expect(plan.budget <= @max((ceiling -| weights) -| plan.ctx_kv -| plan.reserve, 1));
        prev = plan.budget;
    }

    // The two live asks now agree: the sizer no longer sees the ask.
    const at10 = planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 10 * GiB, 0);
    const at24 = planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 24 * GiB, 0);
    try t.expect(at24.budget >= at10.budget);
    try t.expectEqual(at10.chunk, at24.chunk);
}

test "planHotCache: an out-of-the-box boot gets the whole remaining headroom, never the 1-byte floor" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // One boot with no flags: `requested == 0` used to hand the sizer a zero reserve, so it took
    // a wide rung and the clamp returned its 1-byte floor.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);
    const ctx_tokens: u64 = 262144;
    const per_tok: u64 = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) + statePerTokenBilled(&cfg);
    const sizer_ctx_kv: u64 = per_tok * ctx_tokens + cfg.qsaRingBytes();

    const boot = planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 0, 0);
    // Everything left over: the cache is the residual claimant.
    try t.expectEqual(@max((ceiling -| weights) -| boot.ctx_kv -| boot.reserve, 1), boot.budget);
    // A cache worth having, or the ladder bottomed out and the box is too small.
    try t.expect(boot.budget >= HOT_CACHE_FLOOR_BYTES or
        boot.chunk == PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1]);

    // The rung is the widest that clears both ask-independent bars.
    const serving: u64 = ceiling - weights;
    const cap: u64 = @min(serving / PREFILL_RESERVE_BUDGET_SHARE, (serving -| sizer_ctx_kv) -| HOT_CACHE_FLOOR_BYTES);
    for (PREFILL_CHUNK_LADDER) |c| {
        if (c <= boot.chunk) break;
        try t.expect(prefillTransientReserve(&cfg, kv_bits, c) > cap);
    }

    // An explicit ask can only take a slice of the same headroom.
    const huge = planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 1024 * GiB, 0);
    try t.expectEqual(boot.budget, huge.budget);
    try t.expect(planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 4 * GiB, 0).budget <= boot.budget);
}

test "the clamp's live inversion, as arithmetic" {
    // The reported boot reduced to `clampedPrefixCacheMem`: ceiling - weights = 28,909 MiB, ctx KV 20,736 MiB.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const serving: u64 = 28_909 * MiB;
    const ctx_kv: u64 = 20_736 * MiB;
    const reserve_1024: u64 = 4_300 * MiB;
    const reserve_512: u64 = 2_470 * MiB;

    const ask10 = clampedPrefixCacheMem(10 * GiB, serving, 0, ctx_kv, reserve_1024);
    const ask24 = clampedPrefixCacheMem(24 * GiB, serving, 0, ctx_kv, reserve_512);
    try t.expectEqual(3_873 * MiB, ask10);
    try t.expectEqual(5_703 * MiB, ask24);
    try t.expect(ask10 < ask24); // the inversion, in the numbers that shipped

    // One ask-independent reserve: the clamp is `@min(ask, headroom)` over a headroom no ask can move.
    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const got = clampedPrefixCacheMem(ask, serving, 0, ctx_kv, reserve_1024);
        try t.expect(got >= prev);
        try t.expect(got <= @max((serving -| ctx_kv) -| reserve_1024, 1));
        prev = got;
    }
    try t.expectEqual(3_873 * MiB, clampedPrefixCacheMem(0, serving, 0, ctx_kv, reserve_1024));
}

test "a given --prefill-chunk-max is the widest chunk a request may run, not a pin" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.longCtxTestConfig();
    cfg.head_dim = 128; // fused dim: boundedPrefillChunk returns its base untouched
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    // Squeezed so the machine sizer would step below the flag.
    const ceiling: u64 = weights + 6 * GiB;

    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), chunkBoundsOf(&cfg).max);
    const sized = resolvePrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0);
    try t.expect(sized < 4096); // the machine would have narrowed it

    // The sizer's width inside the bounds is what the load pins: a squeezed box still sizes down.
    try t.expectEqual(sized, switch (loadChunkWithin(chunkBoundsOf(&cfg), sized)) {
        .chunk => |c| c,
        .refused => unreachable,
    });
    // A bill given the named max uses it: the load's override is the width, not the sizer's.
    try t.expectEqual(@as(u32, 4096), billedPrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0, 4096));

    // The other reader agrees the forward's width is the rung, never wider than the max.
    try t.expectEqual(@as(usize, 4096), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        4096,
        checkpointStrideBase(&cfg),
        chunkBoundsOf(&cfg).max_given,
    ));

    // With the per-request ladder off the pin is the width, and the clamp reserves it; on the ladder it
    // only caps a width every request re-bills (`clampReserveWidth`).
    per_request_chunk_override = false;
    defer per_request_chunk_override = null;
    const plan = planHotCache(&cfg, kv_bits, ceiling, weights, 8192, 0, 2 * GiB, 4096);
    try t.expectEqual(@as(u32, 4096), plan.chunk);
    try t.expectEqual(prefillTransientReserve(&cfg, kv_bits, 4096), plan.reserve);
    try t.expect(plan.reserve > prefillTransientReserve(&cfg, kv_bits, sized));
}

test "manualContext: an explicit --ctx-size outranks the model's ctx_size, which outranks auto" {
    const t = std.testing;
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    var cfg = model_mod.ModelConfig{};
    cfg.overrides.ctx = 4096;
    launch_state.server_config.max_context_size = 16384;
    try t.expectEqual(@as(u32, 16384), manualContext(&cfg));
    launch_state.server_config.max_context_size = 0;
    try t.expectEqual(@as(u32, 4096), manualContext(&cfg));
    cfg.overrides.ctx = 0;
    try t.expectEqual(@as(u32, 0), manualContext(&cfg));
}

test "contextKvHold names max_kv_tokens only when it holds the model's window" {
    var cfg: model_mod.ModelConfig = .{};
    cfg.max_position_embeddings = 4096;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    cfg.max_kv_tokens = 64;
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 8192;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "an auto context never passes the model's max_kv_tokens: the model's window is held to it, and an unset cap leaves it" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .max_position_embeddings = 1 << 20 };
    cfg.max_kv_tokens = 4096;
    try t.expectEqual(@as(u32, 4096), cfg.contextCap());
    cfg.max_kv_tokens = 1 << 30;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
    cfg.max_kv_tokens = 0;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
}

test "an explicit --ctx-size keeps the load-time context byte-identical" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const per_tok: u64 = 20_736;
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(1_048_576, 0, 0, 0, 99_000 * MiB, 99_000 * MiB, per_tok, 262_144, 0));
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(0, 262_144, 0, 0, 99_000 * MiB, 0, per_tok, 1_048_576, 0));
}

test "prefillMemoryNeeded: the wider chunk bills every chunk-scaled term at the wider width" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 300_000;
    const ffn: u64 = prefillFfnWidth(&cfg);
    const stream: u64 = prefillStreamBytesPerToken(&cfg);
    const dq: u64 = prefillDequantWeightBytes(&cfg);
    const keys: u64 = cfg.prefillAttnKeys(seq);

    const narrow = prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 4096, keys, stream, dq, .{});
    const wide = prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 8192, keys, stream, dq, .{});

    const mlp_step: u64 = 8 * 4096 * @max(@as(u64, cfg.hidden_size), ffn) * 2;
    const envelope_step: u64 = @max(3 * mlp_step, mlp_step + 4096 * stream);
    try t.expect(wide >= narrow + envelope_step * 5 / 4);
    try t.expect(qsaMaskBytes(&cfg, 8192, seq) > qsaMaskBytes(&cfg, 4096, seq));
}

test "a given --prefill-chunk-max is the widest width a request may run, not a pin (MiMo)" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    // The live shape: MiMo, `--prefill-chunk-max 4096`, a 139,717-token turn.
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 139_717;
    const pin: u32 = 2048;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    const at_n = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{});
    const at_2048 = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 2048, .{});
    const at_floor = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 512, .{});
    try t.expect(at_2048 < at_n);

    // N when it fits, however roomy: never wider.
    try t.expectEqual(@as(u32, 4096), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_n, pin, .{}));
    try t.expectEqual(@as(u32, 4096), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 200 << 30, pin, .{}));
    // Memory that fits only 2048 runs 2048 instead of refusing.
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_n - 1, pin, .{}));
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_2048, pin, .{}));
    // Nothing fits: the floor, whose bill the guard then refuses.
    const floor_w = chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_floor - 1, pin, .{});
    try t.expectEqual(@as(u32, 512), floor_w);
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, floor_w, .{}), .available = at_floor - 1 }));

    // The bill and the forward run the one width the pick names.
    const pick = requestPrefillPick(&cfg, seq, 2048, kv_bits, at_2048, false, .{});
    try t.expectEqual(@as(u32, 2048), pick);
    try t.expectEqual(@as(usize, pick), prefill_plan.requestPrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), pick, chunkBoundsOf(&cfg).max, true));

    // A narrower max is the cap for every rung; a min raises the floor every rung steps down to.
    settings_resolve.launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 200 << 30, pin, .{}));
    settings_resolve.launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
    try t.expectEqual(@as(u32, 1024), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 0, pin, .{}));

    // Per-request picking off: the load-time pin is the width, inside the bounds; unpinned, the max.
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    per_request_chunk_override = false;
    defer per_request_chunk_override = null;
    const off = requestPrefillPick(&cfg, seq, 2048, kv_bits, 0, false, .{});
    try t.expectEqual(@as(u32, 4096), off);
    try t.expectEqual(@as(usize, 4096), prefill_plan.requestPrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), off, chunkBoundsOf(&cfg).max, true));
}

test "admissionLogLevel: free on the first request after a load and at the edge, quiet in the middle" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;

    // A fresh load is always free.
    try t.expectEqual(log.Level.info, admissionLogLevel(1 * GiB, 100 * GiB, true));

    // Inside 10% of what is available.
    try t.expectEqual(log.Level.info, admissionLogLevel(95 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, admissionLogLevel(120 * GiB, 100 * GiB, false)); // already over
    // The boundary itself: exactly 0.9 is quiet.
    try t.expectEqual(log.Level.debug, admissionLogLevel(90 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, admissionLogLevel(90 * GiB + 1, 100 * GiB, false));

    try t.expectEqual(log.Level.debug, admissionLogLevel(1 * GiB, 100 * GiB, false));

    try t.expectEqual(log.Level.info, admissionLogLevel(1 * GiB, 0, false));

    try t.expectEqual(log.Level.info, admissionLogLevel(std.math.maxInt(u64), 1, false));
    try t.expectEqual(log.Level.debug, admissionLogLevel(1, std.math.maxInt(u64), false));
}

test "admissionVerdict names the same three arms the guard acts on" {
    const t = std.testing;
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(.{ .needed = 10, .available = 20 }));
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(.{ .needed = 20, .available = 20 }));
    // Fits once the cache gives back what it can prove: `reclaimable`, never `evictable`.
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(.{ .needed = 30, .available = 20, .reclaimable = 10 }));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = 30, .available = 20, .evictable = 1000, .reclaimable = 0 }));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = 100, .available = 20, .reclaimable = 10 }));

    try t.expectEqualStrings("admit", AdmissionVerdict.admit.name());
    try t.expectEqualStrings("evict", AdmissionVerdict.evict.name());
    try t.expectEqualStrings("refuse", AdmissionVerdict.refuse.name());
}

test "a prompt that does not fit unloads idle models, oldest first, until it fits" {
    const t = std.testing;
    const Fake = struct {
        bill: AdmissionBill,
        idle: []const u64, // resident bytes, least recently used first
        unloaded: usize = 0,
        fn unloadOne(f: *@This()) bool {
            if (f.unloaded == f.idle.len) return false;
            f.bill.available += f.idle[f.unloaded];
            f.unloaded += 1;
            return true;
        }
    };
    // Already fits: nothing is unloaded.
    var a = Fake{ .bill = .{ .needed = 5, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(fitAfterUnloadingIdle(&a.bill, &a, Fake.unloadOne));
    try t.expectEqual(@as(usize, 0), a.unloaded);
    // One idle model is enough: the second stays resident.
    var b = Fake{ .bill = .{ .needed = 10_558, .available = 9_466 }, .idle = &.{ 14_730, 8_000 } };
    try t.expect(fitAfterUnloadingIdle(&b.bill, &b, Fake.unloadOne));
    try t.expectEqual(@as(usize, 1), b.unloaded);
    // Every idle model goes and it still does not fit: refused.
    var c = Fake{ .bill = .{ .needed = 50, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(!fitAfterUnloadingIdle(&c.bill, &c, Fake.unloadOne));
    try t.expectEqual(@as(usize, 2), c.unloaded);
}

test "a refusal names the credit it COMPARED, never the residency it cannot take" {
    const t = std.testing;
    const mb: u64 = 1024 * 1024;

    // The live shape: the whole residency is the checked-out entry.
    const pinned_only = AdmissionBill{
        .needed = 13_664 * mb,
        .available = 13_374 * mb,
        .evictable = 7_802 * mb,
        .reclaimable = 0,
        .chunk = 512,
    };
    try t.expectEqual(@as(u64, 0), pinned_only.evictionCredit());
    try t.expectEqual(7_802 * mb, pinnedResidentBytes(pinned_only));
    try t.expect(!pinned_only.fits());
    try t.expect(!pinned_only.fitsAfterEviction());
    try t.expectEqual(
        pinned_only.needed <= pinned_only.available +| pinned_only.evictionCredit(),
        pinned_only.fitsAfterEviction(),
    );

    // The same residency, genuinely reclaimable: the credit is real and the request is admitted to evict.
    var reclaimable = pinned_only;
    reclaimable.reclaimable = 7_802 * mb;
    try t.expectEqual(7_802 * mb, reclaimable.evictionCredit());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(reclaimable));
    try t.expect(reclaimable.fitsAfterEviction());
}

test "the effective context is never 0: a request always runs against a concrete window" {
    // `getEffectiveContextLength` returns the manual context when set, else the pinned one when set,
    // else `autoContextFor`, whose two arms bottom out in `safeAutoContext` (at least 1) and a
    // positive checkpoint cap or default.
    try testing.expect(safeAutoContext(0) > 0);
    try testing.expect(autoContextFrom(0, 0, 0) > 0);
    try testing.expect(autoContextFrom(0, 131_072, 0) > 0);
    try testing.expect(autoContextFrom(0, 0, 262_144) > 0);
    try testing.expect(autoContextFrom(0, 131_072, 262_144) > 0);
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&model_mod.ModelConfig{ .pinned_context = 4096 }));
}

test "safeAutoContext leaves headroom below the memory ceiling and rounds to 1024" {
    // The raw ceiling is the largest context that FITS. Running at exactly that
    // leaves nothing for the prefix cache to grow into, a second model, or
    // another app — so admit only `auto_ctx_safety_pct` of it.
    try testing.expectEqual(@as(u32, 88064), safeAutoContext(94729)); // 93% = 88098 -> 1024-floor
    try testing.expectEqual(@as(u32, 29696), safeAutoContext(32768)); // 93% = 30474 -> 1024-floor
    // Never rounds down to zero on a tiny ceiling.
    try testing.expect(safeAutoContext(1000) > 0);
    try testing.expect(safeAutoContext(1) > 0);
    // Monotonic, and always strictly inside the ceiling for real-sized contexts.
    var prev: u32 = 0;
    for ([_]u32{ 4096, 8192, 16384, 32768, 65536, 94729, 262144 }) |raw| {
        const got = safeAutoContext(raw);
        try testing.expect(got <= raw);
        try testing.expect(got >= prev);
        prev = got;
    }
}

test "every served model advertises 93% of the memory ceiling, capped at its own maximum" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    const t = testing;
    var qwen = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer qwen.deinit(t.allocator);
    var mimo = try model_mod.parseConfigFromJson(t.allocator, arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest);
    defer mimo.deinit(t.allocator);
    var glm = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/glm5_config.json"));
    defer glm.deinit(t.allocator);
    for ([_]*const model_mod.ModelConfig{ &qwen, &mimo, &glm }) |cfg| {
        try t.expectEqual(@as(u32, 1_048_576), cfg.contextCap());
        try t.expectEqual(@as(u32, 88064), autoContextFrom(94729, cfg.contextCap(), 0));
        try t.expectEqual(cfg.contextCap(), autoContextFrom(4_000_000, cfg.contextCap(), 0));
        try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, cfg.contextCap(), 0));
    }
}

test "safeContextForBudget reserves the hot-cache budget (2026-06-19 OOM regression)" {
    const GB: u64 = 1 << 30;
    // A footprint that OOM'd a 16 GB Mac: 32 layers, 4 kv heads, head_dim 256.
    const kv_per_tok: u64 = 32 * 2 * 4 * 256 * 2; // 131072
    const work_per_tok: u64 = 8 * 9216 * 2; //        147456
    const per_tok: u64 = kv_per_tok + work_per_tok;

    // Mid-session: ~6 GB resident (model + a partly-filled hot cache), 2 GB cache cap.
    const ws: u64 = 12 * GB; // ~Metal recommended working set on a 16 GB Mac
    const active: u64 = 6 * GB;
    const cache: u64 = 2 * GB;

    const with_reserve = safeContextForBudget(ws, active, cache, per_tok, 0);
    const without_reserve = safeContextForBudget(ws, active, 0, per_tok, 0);

    // The whole point of the fix: subtracting the hot-cache budget shrinks the
    // reported context so it still fits once the cache fills (it didn't before
    // — auto-ctx was computed against an empty cache and later collided with it).
    try testing.expect(with_reserve < without_reserve);
    // Still usable, never floored to nothing.
    try testing.expect(with_reserve > 1024);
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

test "auto-context tightens under external memory pressure vs the pre-fix static ceiling (#64)" {
    const GB: u64 = 1 << 30;
    // A 35B-A3B MoE footprint (per-token KV + working envelope).
    const per_tok: u64 = 328 * 1024;
    const static_max: u64 = 115 * GB;
    const active: u64 = 26 * GB;
    const mlx_cache: u64 = 4 * GB;
    const hot_cache_reserve: u64 = 2 * GB;
    const max_pos: u32 = 262144;

    // Pre-fix behaviour: budget straight against the static device max, blind to
    // free RAM — the exact code path that OOM'd #64.
    const prefix_ctx = safeContextForBudget(static_max, active, hot_cache_reserve, per_tok, max_pos);

    // Post-fix, idle (~84 GB free): ceiling ≈ static max ⇒ context essentially unchanged.
    const idle_ceiling = physicalMemoryCeiling(static_max, active + mlx_cache, 84 * GB);
    const idle_ctx = safeContextForBudget(idle_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(idle_ctx >= prefix_ctx * 9 / 10); // within 10% of the old generous value

    // Post-fix, docker holds ~45 GB (~35 GB free): ceiling collapses, so the safe
    // context is far smaller than the pre-fix static-max computation would allow.
    const busy_ceiling = physicalMemoryCeiling(static_max, active + mlx_cache, 35 * GB);
    const busy_ctx = safeContextForBudget(busy_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(busy_ctx < prefix_ctx / 2);
    try testing.expect(busy_ctx > 1024); // still usable, never floored to nothing
}

test "safeContextForBudget floors when memory is exhausted and caps at max_pos" {
    const GB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    // working set already below what's resident → no room → minimum floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(4 * GB, 5 * GB, 0, per_tok, 0));
    // active + reserve exceeds the ceiling → floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 6 * GB, 4 * GB, per_tok, 0));
    // Plenty of memory, but capped at the model's max position embeddings.
    try testing.expectEqual(@as(u32, 4096), safeContextForBudget(256 * GB, 0, 0, per_tok, 4096));
    // Degenerate per_tok never divides by zero.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 0, 0, 0, 0));
}

test "kvBytesPerTokenAtBits: the KV bill follows the CONFIGURED quant width" {
    const t = std.testing;
    // Dense: 16 caching layers x 4 kv heads x 256 head_dim x (K+V) x 2 B.
    const dense: u64 = 16 * 4 * 256 * 2 * 2; // 65536

    // Dense/off bills fp16 verbatim — no change for anyone not using --kv-quant.
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 16));
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 32));

    // Quantized widths carry the group scale/bias overhead (+0.5 bit/elem), the
    // SAME expression prefillMemoryNeeded bills — the sizer and the admission
    // guard must not disagree about what one token costs.
    try t.expectEqual(dense * 9 / 32, kvBytesPerTokenAtBits(dense, 4)); // 18432
    try t.expectEqual(dense * 13 / 32, kvBytesPerTokenAtBits(dense, 6));
    try t.expectEqual(dense * 17 / 32, kvBytesPerTokenAtBits(dense, 8));
    // The bill is what the cache stores: `bits` per element plus a bf16 scale and bias per group of 64.
    for ([_]u64{ 4, 6, 8 }) |bits| {
        const elems = dense / 2;
        try t.expectEqual(elems * bits / 8 + elems / 64 * 4, kvBytesPerTokenAtBits(dense, bits));
    }
    // 4-bit is what makes the 16 GB tier reachable: under a third of dense.
    try t.expect(kvBytesPerTokenAtBits(dense, 4) * 3 < dense);
}

test "auto-context on a 16 GB profile: activations are a chunk reserve, not a per-token multiplier" {
    const t = std.testing;
    // Qwen3.8-27B on a 16 GB Mac: ~10.6 GB reachable Metal working set, an
    // 8.6 GB iQ-MLX pack resident, --kv-quant 4, and the small prefill chunk
    // the machine can actually afford.
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const weights: u64 = 8_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = kvBytesPerTokenAtBits(dense_kv, 4);

    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    // The real checkpoint's hybrid geometry: 64 layers, every 4th full
    // attention, 48 GatedDeltaNet layers whose chunk-wide q/k/v streams are
    // two thirds of this model's measured prefill transient.
    cfg.num_hidden_layers = 64;
    cfg.full_attention_interval = 4;
    cfg.linear_num_key_heads = 16;
    cfg.linear_num_value_heads = 48;

    const reserve = prefillTransientReserve(&cfg, 4, 512);
    const got = safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);

    // The pre-fix formula billed 8 x max(hidden, ffn) x 2 = 272 KB PER TOKEN on
    // top of a 64 KB/token dense KV — 344 KB/token, which caps this machine at
    // under 4k tokens no matter what the weights cost.
    const old_per_tok: u64 = dense_kv + 8 * 17408 * 2;
    const old = safeContextForBudget(ceiling, weights, 0, old_per_tok, 262144);
    try t.expect(old < 4096);

    // Corrected, the same machine holds a real working context. The band is
    // what the RESERVE is worth, and the reserve is measured: this checkpoint
    // peaks 1.06 GB above steady state at chunk 512 (M4 Max, 2026-08-14), so
    // a sizer that reported the ~51k tokens the first cut of this fix did was
    // spending memory the prefill needs. Halve the chunk and it comes back.
    try t.expect(got > 15_000);
    try t.expect(got < 40_000);

    // The reserve is a CONSTANT of the chunk, so halving the chunk buys context
    // back rather than being invisible.
    const narrow = safeContextForBudget(ceiling, weights, prefillTransientReserve(&cfg, 4, 256), per_tok, 262144);
    try t.expect(narrow > got);
}

test "auto-context never sizes past the ceiling as weights grow" {
    const t = std.testing;
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = kvBytesPerTokenAtBits(dense_kv, 4);
    var cfg = model_mod.ModelConfig{};
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    const reserve = prefillTransientReserve(&cfg, 4, 512);

    // Under-billing here ends in an uncatchable Metal OOM, not a 400: at every
    // weight size the reported context plus what is already spoken for has to
    // stay inside the ceiling, and the reported figure must fall as the pack
    // grows rather than staying pinned to the checkpoint's max.
    var prev: u32 = std.math.maxInt(u32);
    var weights: u64 = 2_000 * 1000 * 1000;
    while (weights < ceiling) : (weights += 1_000 * 1000 * 1000) {
        const ctx = safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);
        try t.expect(weights + reserve + @as(u64, ctx) * per_tok <= ceiling or ctx == 1024);
        try t.expect(ctx <= prev);
        prev = ctx;
    }
    // Squeezed to nothing it floors rather than reporting a context that cannot exist.
    try t.expectEqual(@as(u32, 1024), safeContextForBudget(ceiling, ceiling, reserve, per_tok, 262144));
}

test "expertPoolBytes: only DeepSeek-V4.1 takes a ledger pool, within the RAM-wide cap" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5") or !fixtures.archBuilt("dsv41")) return error.SkipZigTest;
    const ds = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(ds.expertPoolBytes() > 0);
    try testing.expect(ds.expertPoolBytes() <= mlxCacheLimitBytes(128 << 30));
    for ([_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next" }) |arch| {
        const c = model_mod.ModelConfig{ .model_type = arch };
        try testing.expectEqual(@as(u64, 0), c.expertPoolBytes());
    }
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

test "prefix cache defaults: no RAM retention, an unnamed SSD tier on" {
    try testing.expect(!launch_state.prefix_cache_ram_enabled);
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    try testing.expect(launch_state.prefix_cache_mem_source == .default and launch_state.prefix_cache_disk_source == .default);
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, launch_state.prefix_cache_disk_bytes);
}

test "kvBytesPerToken bills only the CACHING layers, at the arch's own K and V widths" {
    const t = std.testing;
    // Uniform arch: every layer caches, K and V are both head_dim wide.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 24;
    dense.num_key_value_heads = 8;
    dense.head_dim = 128;
    try t.expectEqual(@as(u32, 24), dense.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), dense.kvBytesPerToken());

    // A hybrid with 6 of 24 layers attention, whose MLA stores
    // a 192-wide key against a 128-wide value. Billing it as a uniform arch
    // charged 196608 B/token against a real 61440 — a 3.2x over-bill that
    // pinned auto-context to under a third of what fits.
    var ling = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    ling.num_hidden_layers = 24;
    ling.num_attention_heads = 16;
    ling.num_key_value_heads = 16;
    ling.head_dim = 128;
    ling.full_attention_interval = 4;
    ling.mla_kv_lora_rank = 512;
    ling.mla_qk_nope_head_dim = 128;
    ling.mla_qk_rope_head_dim = 64;
    ling.mla_v_head_dim = 128;
    try t.expectEqual(@as(u32, 6), ling.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), ling.kvBytesPerToken());
    try t.expect(ling.kvBytesPerToken() * 3 < 24 * 2 * 16 * 128 * 2);

    // MLA caches per ATTENTION head — it decompresses the latent to all of
    // them, so there is no grouping to bill against. Ling 3.0 ships 16/16, so
    // only an asymmetric config can tell the two spellings apart, and reading
    // `num_key_value_heads` here UNDER-bills (2 of 16 heads = 8x light) —
    // which surfaces as an uncatchable Metal OOM, not a refusal.
    var mla_grouped = ling;
    mla_grouped.num_key_value_heads = 2;
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), mla_grouped.kvBytesPerToken());
    // ...while a NON-MLA arch still bills its KV heads, grouping and all.
    var gqa = dense;
    gqa.num_attention_heads = 32;
    gqa.num_key_value_heads = 8;
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), gqa.kvBytesPerToken());

    // A hybrid WITHOUT MLA still drops its linear layers from the bill.
    var gdn = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    gdn.num_hidden_layers = 40;
    gdn.num_key_value_heads = 2;
    gdn.head_dim = 256;
    gdn.full_attention_interval = 4;
    try t.expectEqual(@as(u32, 10), gdn.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 10 * 2 * 512 * 2), gdn.kvBytesPerToken());
}

test "prefillMemoryNeeded: a prompt shorter than the chunk bills the prompt-width forward, not the chunk cap" {
    // Live 2026-07-14: with 111 GB of weights resident (~4 GB headroom),
    // a 31-TOKEN prompt was rejected "needs ~6246MB" — the MLP envelope was
    // billed at the hd-128 8192 chunk cap while the actual prefill runs ONE
    // 31-token forward (~25 MB). A forward is never wider than the prompt:
    // the envelope must use min(chunk, seq). Guard-tracks-reality rule.
    const small = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 31, 31, 0, 0, .{});
    const capped = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 8192, 31, 0, 0, .{});
    try std.testing.expectEqual(small, capped);
    // Sanity: the clamped estimate for the live 31-token case sits far below
    // the ~4 GB that was actually available. It is not zero — every prefill
    // pays PREFILL_RUNTIME_FLOOR_BYTES — but a tiny prompt pays little else,
    // and the dequant-weight term never fires this far under the route's
    // minimum forward width.
    try std.testing.expect(capped < 1024 * 1024 * 1024);
}

test "prefillMemoryNeeded: quantized KV is billed at its real width, not fp16" {
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // 26B-A4B shape at 100K ctx, chunk 512 (what the bounded chunk picks there).
    // fp16: kv 30x2x100000x8x256x2 = 24.576 GB; scores 16x512x100000x2 = 1.6384 GB;
    //       mlp 3x8x512x2816x2 = 69.2 MB; x1.25 margin.
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640),
        prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // 4-bit: kv billed at (2*4+1)/16 bytes/elem (payload + group scale/bias)
    // = 6.912 GB, plus the 0.8192 GB per-layer dense dequant transient.
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640),
        prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
    // Direction: quantized admission must be under half the fp16 bill.
    try t.expect(prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}) * 2 <
        prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}));
}

test "prefillMemoryNeeded: working set is chunk-bounded — the 255K MoE prompt is admittable" {
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // The PR-#69 failure case: Qwen3.6-35B-A3B shape (whose checkpoint OMITS
    // intermediate_size, so the struct default 15360 leaks into ffn) at 262144
    // tokens with 4-bit KV. kv 6.04 GB + scores 4.29 GB + dequant 0.54 GB +
    // mlp 0.377 GB, x1.25 = ~13.1 GiB — admittable on a big Mac.
    const needed = prefillMemoryNeeded(262_144, 16, 2, 81920, 256, 256, 2048, 15360, 4, 512, 262_144, 0, 0, .{});
    try t.expectEqual(@as(u64, 14_061_404_160 + 671_088_640), needed);
    try t.expect(needed < 16 << 30);
    // A seq-scaled envelope (8 x seq x ffn x 2 working bytes, ~64 GB, on top
    // of fp16 KV, ~21.5 GB) would refuse this prompt with a spurious 400.
    const old_estimate: u64 = (40 * 2 * 262_144 * 2 * 256 * 2 + 8 * 262_144 * 15360 * 2) * 5 / 4;
    try t.expect(needed < old_estimate / 7);
}

test "prefillMemoryNeeded: unfused head dims bill the materialized score scratch" {
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // Same shape, head_dim 128 vs 256 (kv scaled by hdim too, so compare the
    // full bills computed by hand): hd=128 fp16 -> kv 12.288 GB + 0 scores +
    // mlp 69.2 MB, x1.25.
    try t.expectEqual(
        @as(u64, 15_446_507_520 + 671_088_640),
        prefillMemoryNeeded(100_000, 16, 8, 122880, 128, 128, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // hd=256 adds the [heads, chunk, seq] score tensor (the guard must see
    // what the composed SDPA path actually allocates). Decomposition: the
    // hd-128 bill + the KV doubling from 128->256 (12.288 GB x1.25) + the
    // score tensor (16x512x100000x2 = 1.6384 GB x1.25).
    const with_scores = prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{});
    try t.expectEqual(@as(u64, 15_446_507_520 + 671_088_640 + 15_360_000_000 + 2_048_000_000), with_scores);
}

test "prefillMemoryNeeded: the SCORE width decides the score term, not the stored width" {
    // MLA contracts scores over qk_head_dim 192 while storing
    // values at v_head_dim 128 and declaring head_dim 128. mlx has a fused
    // vector kernel for that pair at DECODE and falls back to the composed
    // path at prefill widths, so the [heads, chunk, seq] score tensor is real —
    // but `prefillHeadDimFused(128)` is true, so passing the stored width for
    // both billed it at ZERO. Under-billing ends in an uncatchable Metal OOM
    // instead of a 400, which is the whole reason this guard exists.
    const t = std.testing;
    const kv_per_tok: u64 = 6 * 16 * (192 + 128) * 2; // 6 caching layers of 24
    const stored: u64 = 128;
    const scored: u64 = 192;
    // `sushi_attn_pd` serves qk 192 now, so the composed sheet survives only
    // under the kill switch — which is precisely where confusing the two
    // widths would zero a sheet that is really there.
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    const honest = prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    const blind = prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, stored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    // The difference is exactly the score tensor: heads x chunk x seq x 2, x1.25.
    const score_bytes: u64 = 16 * 4096 * 32_768 * 2;
    try t.expectEqual(honest - blind, score_bytes * 5 / 4);
    try t.expect(honest > 2 * blind);
    // The two widths are independent: at fp16 (no dequant transient) the
    // stored width touches nothing the score term reads.
    try t.expectEqual(
        honest,
        prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, scored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
    // With the kernel serving the width there is no sheet to attribute, so the
    // two widths agree — at zero, not by accident.
    attn_kernels.fused256_override = true;
    try t.expectEqual(
        blind,
        prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
}

test "prefillMemoryNeeded: fused hd-256 kernel drops the score bill, keeps KV + dequant" {
    const t = std.testing;
    // Default (sushi_attn_p256 active): the composed score scratch never exists,
    // so hd 256 bills exactly the hd-256 KV + mlp — the unfused bill minus the
    // 1.6384 GB x1.25 score term from the test above.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640 - 2_048_000_000),
        prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // The quantized-KV dequant transient is a denseView property, NOT a score
    // property — it must survive the fused kernel (fires on every kv-quant
    // request regardless of head_dim).
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640 - 2_048_000_000),
        prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
}

test "resolvePrefillChunk: a squeezed box steps the chunk down; a roomy one keeps it" {
    // The reserve at the widest chunk must never claim more than a quarter of
    // what is left after the weights. Numbers are the measured 16 GB profile: Metal's working
    // set ~11.9 GiB, Mistral-7B-4bit 3.80 GiB resident. The hot-cache budget is no longer an
    // input; the former `2 * GiB` argument is the pinned-context KV bar and is 0 under auto-context.
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    var mistral = model_mod.ModelConfig{};
    mistral.num_hidden_layers = 32;
    mistral.num_attention_heads = 32;
    mistral.num_key_value_heads = 8;
    mistral.head_dim = 128;
    mistral.hidden_size = 4096;
    mistral.intermediate_size = 14336;
    mistral.intermediate_size_declared = true;
    mistral.quant_bits = 4;
    mistral.max_position_embeddings = 32768;

    const ceiling_16: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    const narrowed = resolvePrefillChunk(&mistral, 16, ceiling_16, weights, 0, 0);
    try t.expect(narrowed < 8192);
    try t.expect(narrowed >= 512);
    // It is the WIDEST rung that fits, not simply the floor.
    try t.expect(prefillTransientReserve(&mistral, 16, narrowed) <=
        (ceiling_16 - weights) / 4);
    for (PREFILL_CHUNK_LADDER) |c| {
        if (c <= narrowed) break;
        try t.expect(prefillTransientReserve(&mistral, 16, c) > (ceiling_16 - weights) / 4);
    }

    // Same model, a machine with room: nothing narrows.
    try t.expectEqual(@as(u32, 8192), resolvePrefillChunk(&mistral, 16, 95 * GiB, weights, 0, 0));

    // A model that barely fits gets the narrowest rung rather than a wide one
    // it cannot pay for — and never 0, which would read as "not pinned".
    try t.expectEqual(@as(u32, 512), resolvePrefillChunk(&mistral, 16, weights + 64 * 1024 * 1024, weights, 0, 0));

    // Every rung is a real ladder entry, descending, floored at generate's own
    // minimum — a chunk generate would refuse is a chunk the bill cannot model.
    var prev: u32 = std.math.maxInt(u32);
    for (PREFILL_CHUNK_LADDER) |c| {
        try t.expect(c < prev);
        try t.expect(c >= prefill_plan.PREFILL_CHUNK_FLOOR);
        prev = c;
    }
}

test "resolvePrefillChunk: the sizer and the guard bill the chunk that was pinned" {
    // The whole point of pinning: `prefillTransientReserve` (sizer) and
    // `prefillMemoryNeeded` (guard) must move together with the resolved width.
    // A narrower pin has to produce a SMALLER bill for the same prompt, or the
    // step-down bought nothing; and generate must resolve to the same width or
    // the forward runs wider than the bill and the Metal OOM is uncatchable.
    const t = std.testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;

    const wide = prefillTransientReserve(&cfg, 16, 8192);
    const narrow = prefillTransientReserve(&cfg, 16, 512);
    try t.expect(narrow * 2 < wide);

    cfg.pinned_prefill_chunk = 512;
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
    // Unpinned keeps the model's max — a model the sizer never ran on must
    // not silently get a narrower forward than the guard bills.
    const unpinned_prefill_chunk: usize = 0;
    try t.expectEqual(@as(usize, 8192), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
    // A given max caps the width; the load-time pin still narrows it further.
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        chunkBoundsOf(&cfg).max,
        chunkBoundsOf(&cfg).max_given,
    ));
}

test "prefillMemoryNeeded: a GDN trunk's prefill peaks stay covered" {
    // Peak GPU bytes above steady state for ONE request on a clean boot
    // (prefix cache off, `--no-mtp --no-drafter`, /props
    // peak_bytes minus active_bytes, M4 Max) — byte-identical across repeat
    // boots, so these are exact figures, not samples. An estimate BELOW a peak
    // we have actually seen ends in an uncatchable Metal OOM instead of a 400.
    // The rows are the measured peaks minus the exact conv_state pin the
    // compaction removed ((linear_layers - 5) x chunk x qkv x 2).
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;

    // Hidden 5120, ffn 17408, 64 layers / 16 caching, hd 256,
    // 48 GatedDeltaNet layers x (2x16x128 + 48x128) elems x 2 B of stream.
    const q27_stream: u64 = 5 * (2 * 16 * 128 + 48 * 128) * 2;
    const q27_dq: u64 = 3 * 17408 * 5120 * 2;
    try t.expect(prefillMemoryNeeded(9320, 24, 4, 65536, 256, 256, 5120, 17408, 16, 2048, 9320, q27_stream, q27_dq, .{}) >= 2_174_449_280);
    try t.expect(prefillMemoryNeeded(9270, 24, 4, 65536, 256, 256, 5120, 17408, 16, 8192, 9270, q27_stream, q27_dq, .{}) >= 3_623_797_120);
    // Hidden 2560, ffn 9216, 32 layers / 8 caching, 24 GDN layers.
    const q4_stream: u64 = 5 * (2 * 16 * 128 + 32 * 128) * 2;
    const q4_dq: u64 = 3 * 9216 * 2560 * 2;
    try t.expect(prefillMemoryNeeded(9340, 16, 4, 32768, 256, 256, 2560, 9216, 16, 1024, 9340, q4_stream, q4_dq, .{}) >= 1_329_232_896);
    try t.expect(prefillMemoryNeeded(9270, 16, 4, 32768, 256, 256, 2560, 9216, 16, 8192, 9270, q4_stream, q4_dq, .{}) >= 2_559_863_168);
    // A MoE trunk: hidden 2816, top_k 8 x moe 704.
    const g4_stream: u64 = 4 * 8 * 2 * (2816 + 704) * 2;
    const g4_dq: u64 = 3 * 5632 * 2816 * 2;
    try t.expect(prefillMemoryNeeded(8204, 16, 8, 245760, 256, 256, 2816, 5632, 16, 4096, 8204, g4_stream, g4_dq, .{}) >= 3_960_000_000);
}

test "prefillMemoryNeeded: the new terms fire only where the measurement put them" {
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const q27 = .{ .seq = 9320, .h = 24, .kvh = 4, .kvpt = 65536, .hd = 256, .hidden = 5120, .ffn = 17408 };
    const stream: u64 = 48 * (2 * 16 * 128 + 48 * 128) * 2;
    const dq: u64 = 3 * 17408 * 5120 * 2;

    // The stream term is per CHUNK-TOKEN: it scales with the forward width and
    // not with the prompt, which is what the whole chunk-bounded model says.
    const at2k = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, stream, 0, .{});
    const at8k = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 8192, q27.seq, stream, 0, .{});
    const flat2k = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{});
    const mlp2k: u64 = 8 * 2048 * q27.ffn * 2;
    const floor: u64 = 512 * 1024 * 1024;
    // The stream arm wins on this arch — that IS the fix — so the bill is one
    // MLP envelope plus the streams, not the three-envelope floor.
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + mlp2k + 2048 * stream + floor) * 5 / 4), at2k);
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + 3 * mlp2k + floor) * 5 / 4), flat2k);
    try t.expect(at2k > flat2k);
    try t.expect(at8k > at2k);

    // A longer prompt at the same chunk adds KV only — the stream term does
    // not move, or it would be the per-token multiplier this class is about.
    const long = prefillMemoryNeeded(4 * q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, 4 * q27.seq, stream, 0, .{});
    try t.expectEqual(long - at2k, 3 * q27.seq * q27.kvpt * 5 / 4);

    // The dequant-weight term is chunk-INDEPENDENT (it is weights) but only
    // bills where the route can fire: at or above PREFILL_DQ_GEMM_MIN_M.
    const dq_wide = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, dq, .{});
    try t.expectEqual(dq_wide - flat2k, dq * 5 / 4);
    const narrow_with = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, dq, .{});
    const narrow_without = prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, 0, .{});
    try t.expectEqual(narrow_with, narrow_without);
    // A dense checkpoint passes 0 and is billed nothing for it.
    try t.expectEqual(flat2k, prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{}));

    // An arch with neither keeps the 3-envelope bill it had, plus the floor —
    // no plain-attention arch's admission tightens by more than the floor.
    const dense_only = prefillMemoryNeeded(9827, 32, 2, 53248, 128, 128, 6656, 19968, 16, 2048, 9827, 0, 0, .{});
    const pre_fix: u64 = (9827 * 53248 + 3 * 8 * 2048 * 19968 * 2) * 5 / 4;
    try t.expectEqual(dense_only - pre_fix, 512 * 1024 * 1024 * 5 / 4);
}

test "prefillStreamBytesPerToken: keyed on the arch's own geometry, zero for plain attention" {
    const t = std.testing;
    // 64 layers, every 4th full — 48 GatedDeltaNet layers, each
    // holding a chunk-wide q/k/v stream (2 x 16 x 128 key + 48 x 128 value).
    var q27 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q27.num_hidden_layers = 64;
    q27.full_attention_interval = 4;
    q27.linear_num_key_heads = 16;
    q27.linear_num_value_heads = 48;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 48 * 128) * 2), prefillStreamBytesPerToken(&q27));

    var q4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q4.num_hidden_layers = 32;
    q4.full_attention_interval = 4;
    q4.linear_num_key_heads = 16;
    q4.linear_num_value_heads = 32;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 32 * 128) * 2), prefillStreamBytesPerToken(&q4));

    // No linear layers, but a MoE prefill gathers a top_k-fold
    // copy of the hidden stream beside the expert rows, for the 4 layers the
    // MoE eval cadence lets coexist.
    var g4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    g4.num_hidden_layers = 30;
    g4.hidden_size = 2816;
    g4.num_experts = 128;
    g4.num_experts_per_tok = 8;
    g4.moe_intermediate_size = 704;
    try t.expectEqual(@as(u64, 4 * 8 * 2 * (2816 + 704) * 2), prefillStreamBytesPerToken(&g4));

    // A plain attention arch declares neither and is
    // billed exactly what it was billed before this term existed.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 52;
    dense.hidden_size = 6656;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&dense));

    // Non-attention layers without linear head geometry are NOT
    // linear-attention layers: the term must not invent a stream for them.
    var conv = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    conv.num_hidden_layers = 30;
    conv.full_attention_interval = 4;
    conv.hidden_size = 2048;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&conv));
}

test "prefillDequantWeightBytes: affine-quantized weights only, and it reads the route's kill switch" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.hidden_size = 6656;
    cfg.intermediate_size = 19968;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.quant_mode = .affine;
    try t.expectEqual(@as(u64, 3 * 19968 * 6656 * 2), prefillDequantWeightBytes(&cfg));

    // Dense bf16: the route never runs, and the measurement agrees — a bf16
    // checkpoint's prefill peak sits below the quantized one by this term.
    var dense = cfg;
    dense.quant_bits = 0;
    try t.expectEqual(@as(u64, 0), prefillDequantWeightBytes(&dense));

    // Non-affine (mxfp4/mxfp8) stays in mlx_quantized_matmul — no dequantized
    // copy exists to bill.
    var mxfp8 = cfg;
    mxfp8.quant_mode = .mxfp8;
    try t.expectEqual(@as(u64, 0), prefillDequantWeightBytes(&mxfp8));

    // The estimator must not bill an allocation the kill switch removed.
    verify_moe.prefill_dq_gemm_override = false;
    defer verify_moe.prefill_dq_gemm_override = null;
    try t.expectEqual(@as(u64, 0), prefillDequantWeightBytes(&cfg));
}

test "prefillMemoryNeeded: a sparse-attention arch bills its KEY BOUND, not the whole prompt" {
    const t = std.testing;
    // DeepSeek-V4-Flash shape (live 2026-07-31): 64 heads, ONE latent kv head,
    // 43 layers, head_dim 512 — outside every fused kernel, so the score term
    // fires. But DSV4 attends to sliding_window(128) + index_topk(512) + sink
    // keys per query, NEVER the whole prompt (`tk = wk + n_sel`). Billing a dense 5806-wide key axis put a 5806-token prompt at
    // ~10.3 GB and 400-rejected it on a 1M-context model with 8.6 GB free.
    // The live request verbatim: 5806 tokens at kv-quant 8, chunk 5632, with
    // 8629 MB free. Pre-fix it billed 10277 MB — a dense 5806-wide key axis
    // PLUS the 15360 intermediate_size struct default — and 400'd.
    const available: u64 = 8629 * 1024 * 1024;
    const before = prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 15360, 8, 5632, 5806, 0, 0, .{});
    try t.expectEqual(@as(u64, 10277 + 640), before / (1024 * 1024));
    try t.expect(before > available);
    // Fixed: 641 keys (window 128 + top-512 + sink) and the width the config
    // actually states (top_k 6 x moe_intermediate 2048 = 12288, what
    // prefillFfnWidth resolves for this checkpoint) — 4848 MB, admitted.
    const after = prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 12288, 8, 5632, 641, 0, 0, .{});
    try t.expectEqual(@as(u64, 4848 + 640), after / (1024 * 1024));
    try t.expect(after < available);
    // The score term is the ONLY one the key bound may touch: same call with a
    // fused head_dim has no score scratch, so the bound changes nothing.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(
        prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 5806, 0, 0, .{}),
        prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 641, 0, 0, .{}),
    );
}

test "resolvePrefillChunk: the 16 GB tier gets a working context instead of the 1024 floor" {
    // The reported bug, end to end. Mistral-7B-4bit on a 16 GB Mac: ~11.9 GiB
    // Metal working set, 3.80 GiB of weights (measured), the hot prefix cache
    // at its 2 GB default. At the launch chunk the transient reserve alone is
    // larger than what is left, so the sizer floored the advertised context at
    // 1024 and the guard 400'd a 10,348-token prompt for "needing" 9.18 GiB —
    // a prompt whose peak measures 2.391 GiB (M4 Max, one request per boot).
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    const ceiling: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.max_position_embeddings = 32768;
    const per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 16);

    const launch = safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, 8192), per_tok, 32768);
    try t.expectEqual(@as(u32, 1024), launch); // the floor: nothing fits

    // The hot-cache budget is no longer an input; auto-context means the pinned-context bar is 0.
    const chunk = resolvePrefillChunk(&cfg, 16, ceiling, weights, 0, 0);
    const sized = safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, chunk), per_tok, 32768);
    try t.expect(sized > 12_000);

    // And the guard now admits a real agent prompt at that context, billed
    // against the same chunk. 8.10 GiB is what a 16 GB Mac has free with only
    // the weights resident.
    const needed = prefillMemoryNeeded(
        10_348,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.kvBytesPerToken(),
        cfg.head_dim,
        cfg.prefillScoreHeadDim(),
        cfg.hidden_size,
        prefillFfnWidth(&cfg),
        16,
        chunk,
        cfg.prefillAttnKeys(10_348),
        prefillStreamBytesPerToken(&cfg),
        prefillDequantWeightBytes(&cfg),
        .{},
    );
    try t.expect(needed < ceiling - weights);
    // Still comfortably above the measured 2.391 GiB peak — narrowing the chunk
    // must not turn a conservative bill into an optimistic one.
    try t.expect(needed > 2_391_000_000);
}

test "prefillFfnWidth: a declared MoE width beats the struct default, which is only a fallback" {
    const t = std.testing;
    // DSV4's config ships NO intermediate_size at all, so the struct default
    // (15360) was billed as though declared. The width the config DOES state is
    // top_k(6) x moe_intermediate(2048) — a chunk gathers that many expert rows
    // per token, so billing the bare 2048 would UNDER-bill 3x, and under-
    // billing ends in an uncatchable Metal OOM rather than a 400.
    var moe = model_mod.ModelConfig{};
    moe.intermediate_size = 15360; // struct default, never seen in the JSON
    moe.intermediate_size_declared = false;
    moe.moe_intermediate_size = 2048;
    moe.num_experts_per_tok = 6;
    moe.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 12288), prefillFfnWidth(&moe));

    // The shared expert runs on every token too, so it adds rather than maxes.
    var shared = moe;
    shared.shared_expert_intermediate_size = 1024;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&shared));

    // A dense checkpoint is unaffected: no MoE width, declared ffn wins.
    var dense = model_mod.ModelConfig{};
    dense.intermediate_size = 13312;
    dense.intermediate_size_declared = true;
    dense.moe_intermediate_size = 0;
    dense.num_experts_per_tok = 0;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&dense));

    // A checkpoint that DECLARES a dense ffn keeps the conservative @max — a
    // hybrid with dense layers really does run the wider one.
    var declared = moe;
    declared.intermediate_size_declared = true;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&declared));

    // Declares nothing: the struct default is all we have, so it still wins.
    var bare = model_mod.ModelConfig{};
    bare.intermediate_size = 15360;
    bare.intermediate_size_declared = false;
    bare.moe_intermediate_size = 0;
    bare.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&bare));
}

test "the load-time bill prices the MTP head a served pack runs by default" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_force = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved_force;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const head = mtpHeadKvBytesPerToken(&cfg) + mtpHeadStateBytesPerToken(&cfg);
    try t.expect(head > 0);
    try t.expect(mtpHeadDefaultOn(&cfg));
    var off = cfg;
    off.overrides.mtp = false;
    try t.expect(!mtpHeadDefaultOn(&off));
    try t.expectEqual(sessionBytesPerToken(&off, 8) + head, sessionBytesPerToken(&cfg, 8));
    var streamed = cfg;
    streamed.expert_streaming = true;
    try t.expect(!mtpHeadDefaultOn(&streamed));
    // A streamed load that kept its head bills it like a resident one.
    streamed.stream_mtp_head = true;
    try t.expect(mtpHeadDefaultOn(&streamed));
    try t.expectEqual(sessionBytesPerToken(&off, 8) + head, sessionBytesPerToken(&streamed, 8));
}

test "the load-time bill drops the MTP head when Qwen's default round is DFlash2" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_force = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved_force;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const head = mtpHeadKvBytesPerToken(&cfg) + mtpHeadStateBytesPerToken(&cfg);
    const with_head = sessionBytesPerToken(&cfg, 8);
    var dflash = cfg;
    dflash.dflash.loaded = true;
    try t.expect(!mtpHeadDefaultOn(&dflash));
    try t.expectEqual(with_head - head, sessionBytesPerToken(&dflash, 8));
    // The auto-context bill reads the same default: no head terms at the rung it prices.
    const a = sushiContextBytesAt(&cfg, 100_000, 8).bytes;
    const b = sushiContextBytesAt(&dflash, 100_000, 8).bytes;
    try t.expect(b + 100_000 * head <= a + dflashRequestBytes(&dflash, 4096));
    try t.expect(b < a + dflashRequestBytes(&dflash, 8192));
    // A forced head still yields to the drafter by default, and `enable_drafter:false` bills it again.
    launch_state.server_config.default_force_mtp = true;
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&dflash, 100_000, 4096, 8, 4096, .{}).mtp_head_kv_bytes);
    try t.expect(prefillRequestTerms(&dflash, 100_000, 4096, 8, 4096, .{ .mtp_on = true }).mtp_head_kv_bytes > 0);
    try t.expect(prefillRequestTerms(&cfg, 100_000, 4096, 8, 4096, .{}).mtp_head_kv_bytes > 0);
}

test "the guard credits only PROVABLY reclaimable cache bytes, never the entry a restore will pin" {
    const t = std.testing;
    // The guard admitted on `available + evictable >= needed`, but the evictable 1,564 MB was
    // the one entry this prompt then restored from; the provable credit is residency minus the largest entry.
    const MB: u64 = 1024 * 1024;
    var bill = AdmissionBill{ .needed = 37_394 * MB, .available = 37_130 * MB, .evictable = 1_564 * MB, .reclaimable = 0 };
    try t.expect(!bill.fits());
    try t.expect(!bill.fitsAfterEviction()); // it DID, before this fix
    bill.reclaimable = 1_564 * MB;
    try t.expect(bill.fitsAfterEviction());
}

test "ssdFirstPrefixCacheMem: the active session's KV is billed ONCE and is the floor" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The 1M qwen4 case: 107.5 GB ceiling, ~70 GB weights, ~24 GB of 1M-ctx KV, ~3 GB reserve.
    const ceiling: u64 = 107 * GB;
    const weights: u64 = 70 * GB;
    const ctx_kv: u64 = 24 * GB;
    const transient: u64 = 3 * GB;

    // RAM-first clamps the cache to the leftover: less than half an entry.
    const ram_first = clampedPrefixCacheMem(0, ceiling, weights, ctx_kv, transient);
    try t.expect(ram_first < ctx_kv);

    // SSD-first floors at one entry and hands `--prefix-cache-mem` to idle entries on top.
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(0, ceiling, weights, ctx_kv, transient));
    try t.expectEqual(ctx_kv + 4 * GB, ssdFirstPrefixCacheMem(4 * GB, ceiling, weights, ctx_kv, transient));
    const huge = ssdFirstPrefixCacheMem(500 * GB, ceiling, weights, ctx_kv, transient);
    try t.expectEqual(ctx_kv + (ceiling - weights - ctx_kv - transient), huge);
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(8 * GB, 80 * GB, weights, ctx_kv, transient));
    try t.expect(ssdFirstPrefixCacheMem(0, 0, 0, 0, 0) >= 1);
}

test "prefillHeadroomNow subtracts the SSD writer's staged HOST bytes" {
    // Staged host bytes come out of the same unified pool the widen bar reads.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(90 * GiB, prefillHeadroomFrom(120 * GiB, 30 * GiB, 0));
    try t.expectEqual(89 * GiB, prefillHeadroomFrom(120 * GiB, 30 * GiB, GiB));
    // Saturating: a permit larger than the headroom refuses every widen.
    try t.expectEqual(@as(u64, 0), prefillHeadroomFrom(120 * GiB, 119 * GiB, 8 * GiB));
}

test "resolvedContextForLoad: an auto boot bills the session it will serve, not the placeholder" {
    // On an auto boot the effective-context accessor answered a 1024-token placeholder during the load.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    // This box: ~28,909 MiB after the weights, 20,736 B/token at 1M/kv8, ~3 GiB transient.
    const per_tok: u64 = 20_736;
    const active: u64 = 70_000 * MiB;
    const ceiling: u64 = active + 28_909 * MiB;
    const transient: u64 = 3 * 1024 * MiB;
    const cap: u32 = 1_048_576;

    // Auto boot, nothing pinned: the session is what the machine can serve. `cache_reserve = 0`
    // is a test isolation.
    const auto = resolvedContextForLoad(0, 0, ceiling, active, 0, transient, per_tok, cap, 0);
    try t.expect(auto > 100_000);
    try t.expect(auto <= cap);

    // The placeholder bills ~26 MB of session and hands the idle allowance almost the whole machine.
    const placeholder_kv: u64 = per_tok * 1024;
    const real_kv: u64 = per_tok * auto;
    try t.expect(placeholder_kv < 30 * MiB);
    try t.expect(real_kv > 100 * placeholder_kv);
    const ask: u64 = 24 * 1024 * MiB;
    const bogus = ssdFirstPrefixCacheMem(ask, ceiling, active, placeholder_kv, transient);
    const fixed = ssdFirstPrefixCacheMem(ask, ceiling, active, real_kv, transient);
    try t.expect(bogus -| placeholder_kv == ask);
    // Under the real session bill the same ask is clamped to what is left after the weights, one
    // session and the transient (the helper's own contract, not a hand-picked byte count).
    const idle_headroom: u64 = ceiling - (active + real_kv + transient);
    try t.expectEqual(real_kv + idle_headroom, fixed);
    try t.expect(fixed -| real_kv < ask);
    try t.expect(fixed -| real_kv < (bogus -| placeholder_kv) / 2);

    // An explicit --ctx-size wins outright, and a pinned context is used as-is.
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(262_144, 0, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(@as(u32, 131_072), resolvedContextForLoad(0, 131_072, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(cap, resolvedContextForLoad(0, 0, active + 900_000 * MiB, active, 0, transient, per_tok, cap, 0));
}

test "the published hot-cache budget is retired when the cache is dropped" {
    // The budget is per model, the global is process-wide.
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    publishResolvedPrefixCacheMem(4096);
    try t.expectEqual(@as(u64, 4096), resolvedPrefixCacheMem());
    clearResolvedPrefixCacheMem();
    // Back to the ask, the honest pre-load answer.
    try t.expectEqual(launch_state.prefix_cache_mem_bytes, resolvedPrefixCacheMem());

    // A resolved zero is a real budget (`--prefix-cache-mem 0` under SSD-first); the sentinel is maxInt.
    publishResolvedPrefixCacheMem(0);
    try t.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    clearResolvedPrefixCacheMem();
    try t.expectEqual(launch_state.prefix_cache_mem_bytes, resolvedPrefixCacheMem());
}

test "pinnedResidentBytes names the entry a restore would share, and only that" {
    const t = std.testing;
    // Residency the eviction pass cannot return: the connection thread's one signal that this prompt is warm.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 0, .reclaimable = 0 }));
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 4096, .reclaimable = 4096 }));
    // The live 768k reading: 24,826 MB resident, 10,294 MB reclaimable.
    const mb: u64 = 1024 * 1024;
    try t.expectEqual(@as(u64, 14_532 * mb), pinnedResidentBytes(.{ .evictable = 24_826 * mb, .reclaimable = 10_294 * mb }));
    // Saturating: the two numbers are published from different sites.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 1, .reclaimable = 2 }));
}

test "prefillChunkCap: the chunk sizer's two long-context changes are qwen4_exp-only" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    // Both sizer changes (dropping the ask, the ctx bar) moved the prefill width on every arch;
    // the ungated arithmetic is the previous `resolvePrefillChunk`.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const ceiling: u64 = 120 * GiB;
    const weights: u64 = 69 * GiB;
    const ask: u64 = 10 * GiB;
    const ctx_kv: u64 = 20 * GiB;

    // Every other arch: the ask is spoken for, the context is not, no HOT_CACHE_FLOOR.
    for ([_][]const u8{ "glm5_next", "not_a_served_arch" }) |mt| {
        var cfg = fixtures.longCtxTestConfig();
        cfg.model_type = mt;
        const baseline: u64 = (ceiling - (weights + ask)) / PREFILL_RESERVE_BUDGET_SHARE;
        try t.expectEqual(baseline, prefillChunkCap(&cfg, ceiling, weights, ctx_kv, ask));
        try t.expectEqual(baseline, prefillChunkCap(&cfg, ceiling, weights, 48 * GiB, ask));
        try t.expect(prefillChunkCap(&cfg, ceiling, weights, ctx_kv, 0) > baseline);
    }

    // qwen4_exp: the ask is ignored, and the ctx bar binds.
    var q4 = fixtures.longCtxTestConfig();
    q4.model_type = "qwen4_exp";
    const serving: u64 = ceiling - weights;
    const share_bar: u64 = serving / PREFILL_RESERVE_BUDGET_SHARE;
    const want: u64 = @min(share_bar, (serving - ctx_kv) -| HOT_CACHE_FLOOR_BYTES);
    try t.expectEqual(want, prefillChunkCap(&q4, ceiling, weights, ctx_kv, ask));
    try t.expectEqual(
        prefillChunkCap(&q4, ceiling, weights, ctx_kv, 0),
        prefillChunkCap(&q4, ceiling, weights, ctx_kv, 24 * GiB),
    );
    try t.expect(prefillChunkCap(&q4, ceiling, weights, 48 * GiB, ask) < share_bar);
}

test "prefillRequestTerms: a loaded DFlash2 assistant bills its window and chunk rows on qwen4 only" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 200_000;
    const chunk: u64 = 2048;
    const before = prefillRequestTerms(&cfg, seq, 8192, 8, chunk, .{});
    try t.expectEqual(@as(u64, 0), before.dflash_bytes);
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    cfg.dflash.capture_bytes_per_token = (5 * 2560 + 2 * 2560) * 2 + 5 * 8 * 128 * 4;
    const on = prefillRequestTerms(&cfg, seq, 8192, 8, chunk, .{});
    try t.expectEqual(cfg.dflash.window_bytes * 4 + cfg.dflash.capture_bytes_per_token * requestForwardRows(&cfg, seq, chunk, 0) + 64 * 1024 * 1024, on.dflash_bytes);
    const short = prefillRequestTerms(&cfg, 100, 8192, 8, chunk, .{});
    try t.expectEqual(cfg.dflash.window_bytes * 4 + cfg.dflash.capture_bytes_per_token * 100 + 64 * 1024 * 1024, short.dflash_bytes);
    var other = cfg;
    other.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&other, seq, 8192, 8, chunk, .{}).dflash_bytes);
}

test "the 64 GB Sushi-STQ-2.75bpw recipe's bills at both GDN widths: 250000 context, kv8, MTP, 32000 new tokens" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const mb: u64 = 1024 * 1024;
    var cfg = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    cfg.expert_layout = .exl3_k4;
    const saved_head = trunk.Trunk.mtp_head_kv_quant_flag;
    defer trunk.Trunk.mtp_head_kv_quant_flag = saved_head;
    trunk.Trunk.mtp_head_kv_quant_flag = true;
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    launch_state.server_config.max_context_size = 250_000;
    const saved_kv = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved_kv;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const saved_mtp = launch_state.configured_mtp;
    defer launch_state.configured_mtp = saved_mtp;
    launch_state.configured_mtp = true;
    const warm = WarmPrefix{ .mtp_on = true };
    // The load bill's context term is the narrowest rung; at this pack's weights the 59,000 MB ceiling admits
    // the 2048 rung. With the SSD tier up (the default) the prefill holds 3 checkpoints, not the 16 it captures.
    try t.expectEqual(@as(u64, 7_907), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb);
    try t.expectEqual(@as(u64, 9_577), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb);
    try t.expectEqual(@as(u64, 11_619), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb);
    cfg.gdn_state_f32 = false;
    try t.expectEqual(@as(u64, 7_704), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb);
    try t.expectEqual(@as(u64, 9_375), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb);
    try t.expectEqual(@as(u64, 11_417), prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb);
}

test "an SSD tier bounds the checkpoints a Qwen prefill holds, at both GDN widths" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    const saved = .{ launch_state.ssm_checkpoint_stride, launch_state.ssm_checkpoint_max };
    defer {
        launch_state.ssm_checkpoint_stride = saved[0];
        launch_state.ssm_checkpoint_max = saved[1];
    }
    launch_state.ssm_checkpoint_stride = 256;
    launch_state.ssm_checkpoint_max = 16;
    const seq: u64 = 250_000;
    for ([_]bool{ true, false }) |f32_state| {
        cfg.gdn_state_f32 = f32_state;
        const per_cp = cfg.ssmCheckpointBytes();
        try t.expectEqual(if (f32_state) @as(u64, 115_458_048) else 58_834_944, per_cp);

        const no_tier = fixtures.TierGuard.pin(true, 0);
        try t.expectEqual(@as(u64, 16) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        no_tier.restore();

        // A write-through prefill holds two states; one it cannot serve is thinned to two and holds a third
        // while one is captured: the bill covers the larger.
        const ssd_only = fixtures.TierGuard.pin(false, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        // A prompt under one stride captures its prompt-end snapshot alone and bills just that.
        try t.expectEqual(per_cp, retainedSsmCheckpointBytes(&cfg, 300, 0, 512));
        // A tier that did not come up bills as without one: with RAM retention off no cache attaches, so no checkpoint
        // is taken, and with it on every one stays in RAM.
        cfg.prefix_cache_disk_declined = true;
        try t.expectEqual(@as(u64, 0), retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        const declined_with_ram = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 16) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        declined_with_ram.restore();
        cfg.prefix_cache_disk_declined = false;
        ssd_only.restore();

        // A RAM tier beside the SSD one keeps its entry's newest two out of the same states.
        const both = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        both.restore();
    }
}

test "ctxSizingCacheReserve: the advertised context is unchanged on every other arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The constant changes the advertised `context_length` at every ask except the 2 GiB default,
    // and an agent CLI budgets against that number for a whole session.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const saved = launch_state.prefix_cache_mem_bytes;
    defer launch_state.prefix_cache_mem_bytes = saved;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();

    var q4 = fixtures.longCtxTestConfig(); // declares qwen4_exp
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";

    for ([_]u64{ 0, 2 * GiB, 10 * GiB, 60 * GiB }) |ask| {
        launch_state.prefix_cache_mem_bytes = ask;
        try t.expectEqual(CTX_SIZING_CACHE_RESERVE, ctxSizingCacheReserve(&q4));
        try t.expectEqual(ask, ctxSizingCacheReserve(&other));
    }

    // At the default ask the two agree: a default boot is unchanged on every arch.
    launch_state.prefix_cache_mem_bytes = CTX_SIZING_CACHE_RESERVE;
    try t.expectEqual(ctxSizingCacheReserve(&q4), ctxSizingCacheReserve(&other));

    // The reserve really moves the advertised context on the ungated arch.
    const kv_bits: u64 = 8;
    const per_tok = kvBytesPerTokenAtBits(other.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&other);
    const ceiling: u64 = 120 * GiB;
    const active: u64 = 69 * GiB;
    const transient = prefillTransientReserve(&other, kv_bits, 4096);
    const small = safeContextForBudget(ceiling, active, 2 * GiB +| transient, per_tok, 0);
    const big = safeContextForBudget(ceiling, active, 40 * GiB +| transient, per_tok, 0);
    try t.expect(big < small);
}

test "prefillAdmissionBill: the evict-to-admit arms are driven by the two credits alone" {
    // Both admit arms are driven entirely by the two credits, so zeroing them restores the
    // previous single `needed > available` refusal.
    const t = std.testing;
    const MB: u64 = 1024 * 1024;

    const gated = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 15 * MB };
    try t.expect(!gated.fits());
    try t.expect(gated.fitsAfterEviction()); // evict-and-admit
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(gated));

    const deferral = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 0 };
    try t.expect(!deferral.fitsAfterEviction());
    try t.expect(pinnedResidentBytes(deferral) > 0); // warm deferral

    // Where the arch does not evict, the bill carries neither credit, and both arms go dead.
    const ungated = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB };
    try t.expectEqual(ungated.fits(), ungated.fitsAfterEviction());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(ungated));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(ungated));
    // A bill that fits still admits on both arms.
    const roomy = AdmissionBill{ .needed = 10 * MB, .available = 20 * MB };
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(roomy));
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

test "a MiMo slot bills the decode rebuilds the other rows of its batched decode hold" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    // One global layer's dense K/V below the packed arms' floor, for every other row of a full group.
    const rebuild = DECODE_REBUILD_KEYS_MAX * cfg.layerKvBytes(0);
    try t.expect(rebuild > 0);
    try t.expectEqual(@as(u64, @intCast(slot_admission.batchGroupCap(&cfg) - 1)) * rebuild, batchedDecodeRowsBytes(&cfg));
    try t.expectEqual(@as(usize, 4), slot_admission.batchGroupCap(&cfg));
    // A streamed load decodes serial and bills nothing for it.
    cfg.expert_streaming = true;
    try t.expectEqual(@as(u64, 0), batchedDecodeRowsBytes(&cfg));
    var plain = fixtures.mimoV2BillConfig();
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), batchedDecodeRowsBytes(&plain));
}

test "the sliding ring is billed once per slot and staged per chunk token" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2BillConfig();
    // Once per slot, at the width the cache stores — the twin of the QSA ring,
    // which this arch does not have.
    try t.expectEqual(@as(u64, 0), cfg.qsaRingBytes());
    // The slot also holds its ring checkpoints until the commit takes them: where it restored
    // to, the message starts its prefill crossed, and its prompt end.
    const ring_and_cp = cfg.swaRingBytes() + prefix_cache_mod.SLOT_RING_CHECKPOINTS * cfg.swaRingCheckpointBytes();
    const rows = batchedDecodeRowsBytes(&cfg);
    try t.expectEqual(ring_and_cp + rows, slotRingBytes(&cfg, 16));
    // On MLX a kv-quantized ring's append also copies its parts off the page grid: here 640 kv8 key rows of 576 B.
    try t.expectEqual(@as(u64, 0), ringAppendCopyBytes(&cfg, 16));
    try t.expectEqual(@as(u64, 2 * 24 * 16384), ringAppendCopyBytes(&cfg, 8));
    try t.expectEqual(kvBytesPerTokenAtBits(ring_and_cp, 8) + rows + ringAppendCopyBytes(&cfg, 8), slotRingBytes(&cfg, 8));
    try t.expect(slotRingBytes(&cfg, 8) < slotRingBytes(&cfg, 16));
    // Per token of context only the two global layers count.
    try t.expectEqual(@as(u64, 2 * 2 * (192 + 128) * 2), sessionBytesPerToken(&cfg, 16));
    // The chunk the ring has not compacted yet rides the prefill envelope.
    try t.expect(prefillStreamBytesPerToken(&cfg) >= cfg.swaStreamBytesPerToken(5));
    // At a 48-layer geometry the cadence window is the bound: five sliding
    // layers stage a chunk at once, not forty.
    var full = cfg;
    full.num_hidden_layers = 48;
    var li: u32 = 0;
    while (li < 48) : (li += 1) full.layer_is_global[li] = (li % 6) == 0;
    try t.expectEqual(
        @as(u64, 5 * 3 * (192 + 128) * 2),
        full.swaStreamBytesPerToken(@as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1),
    );
    // The ring itself still holds every sliding layer.
    try t.expectEqual(full.swaRingTokens() * 40 * 3 * (192 + 128) * 2, full.swaRingBytes());
    // An arch that stores every layer full-length keeps a zero ring.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), slotRingBytes(&plain, 16));
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&plain));
}

test "a ringed arch's kv-quant dequant scratch is one layer's rebuild, not the model's" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;

    // Composed: the widest rebuild is a GLOBAL layer at the prompt length,
    // 2 kv heads of qk 192 + v 128. The sliding layers rebuild their ring.
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(seq * 2 * (192 + 128) * 2, kvDequantScratchBytes(&cfg, seq, 1024));
    // The generic expression this replaces reads the SLIDING head count and
    // doubles the qk width: 1.8x here, 2.4x at the shipped 4/8-head geometry.
    const generic: u64 = 2 * seq * cfg.num_key_value_heads * cfg.head_dim * 2;
    try t.expect(generic > kvDequantScratchBytes(&cfg, seq, 1024));

    // Fused: the global layers read the packed cache per dispatch, so their
    // rebuild stops scaling with the prompt at all.
    attn_kernels.fused256_override = true;
    const fused = kvDequantScratchBytes(&cfg, seq, 1024);
    try t.expectEqual(
        MOE_PREFILL_COEXIST * @as(u64, @intCast(trunk.PACKED_KV_SLICE_MAX)) * 2 * (192 + 128) * 2,
        fused,
    );
    try t.expectEqual(fused, kvDequantScratchBytes(&cfg, 2 * seq, 1024));
    attn_kernels.fused256_override = false;

    // A decode forward bills whatever the global-layer decode rebuilds whole: a floor's worth of keys.
    attn_kernels.fused256_override = true;
    try t.expectEqual(fused, kvDequantScratchBytes(&cfg, seq, 1));
    attn_kernels.fused256_override = false;

    // A short prompt never rebuilds more than it stores, and below the ring the
    // widest layer is a SLIDING one: it carries more KV heads than a global.
    try t.expectEqual(@as(u64, 256) * 3 * (192 + 128) * 2, kvDequantScratchBytes(&cfg, 256, 1024));

    // Every arch whose caching layers share one geometry keeps the generic term.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), kvDequantScratchBytes(&plain, seq, 1024));

    // fp16 KV never rebuilds anything, whatever the arch.
    const dense_kv = prefillMemoryNeeded(seq, 4, 3, cfg.kvBytesPerToken(), 192, 192, 384, 1024, 16, 1024, seq, 0, 0, .{ .dequant_scratch_bytes = 1 << 30 });
    try t.expectEqual(
        dense_kv,
        prefillMemoryNeeded(seq, 4, 3, cfg.kvBytesPerToken(), 192, 192, 384, 1024, 16, 1024, seq, 0, 0, .{}),
    );
}

test "a ringed arch reserves its KV capacity once and bills the ring it holds" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;
    const chunk: u64 = 1024;

    // The allocator side: the prefill loop asks for the whole request's capacity
    // before the first chunk writes, so no buffer grows mid-prefill.
    try t.expect(prefill_plan.reservedPrefillTokens(&cfg, seq, 2048, chunk, 0) > seq);
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&cfg, 1024, 2048, chunk, 0));

    // The bill side: headroom and the per-slot ring, nothing else acquired.
    const terms = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{});
    try t.expect(terms.reserved_kv_bytes > 0);
    try t.expectEqual(slotRingBytes(&cfg, 8), terms.qsa_ring_bytes);
    try t.expect(terms.qsa_ring_bytes > 0);
    try t.expectEqual(@as(u64, 0), terms.state_bytes);
    try t.expectEqual(@as(u64, 0), terms.checkpoint_bytes);
    try t.expectEqual(@as(u64, 0), terms.mtp_head_kv_bytes);
    // A cold prefill reserves; nothing coexists because nothing grows.
    try t.expectEqual(@as(u64, 0), terms.grow_coexist_bytes);

    // A warm append that outruns its restored capacity DOES grow, and the old
    // buffer it carries is spread over the layers that store the sequence —
    // nine of forty-eight here, not all of them.
    try t.expectEqual(@as(u32, 2), cfg.kvPerTokenLayerCount());
    try t.expectEqual(cfg.num_hidden_layers, cfg.attnCacheLayerCount());
    const warm = WarmPrefix{ .matched_tokens = seq / 2, .capacity_tokens = seq / 2, .will_donate = true };
    const grown = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, warm);
    try t.expect(grown.grow_coexist_bytes > 0);
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    try t.expectEqual(
        (seq / 2) * kv_per_tok / cfg.kvPerTokenLayerCount() * attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS),
        grown.grow_coexist_bytes,
    );

    // Every arch outside the gate keeps exactly the terms it had.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expect(!plain.reservesKvCapacity());
    try t.expectEqual(PrefillRequestTerms{}, prefillRequestTerms(&plain, seq, 2048, 8, chunk, .{}));
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&plain, seq, 2048, chunk, 0));
}

test "a prompt of several chunks under the long-prompt threshold reserves its own length (one grow, as a reserved cache takes), and is billed the cache its reply grows it to" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpOomConfig();
    try t.expect(cfg.reservesKvCapacity());
    const chunk: u64 = 1024;
    for ([_]u64{ 1025, 5000, 32767 }) |seq| {
        try t.expectEqual(seq, prefill_plan.reservedPrefillTokens(&cfg, seq, 2048, chunk, 0));
        // The reply grows the cache past the prompt by the +25% policy, each grow billed.
        const cap = cacheCapacityTokens(&cfg, seq, 2048, chunk, getEffectiveContextLength(&cfg), 0, 8);
        try t.expect(cap >= seq + 2048);
        try t.expectEqual((cap - seq) * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8), prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{}).reserved_kv_bytes);
    }
    // One chunk grows once either way: nothing reserved.
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&cfg, chunk, 2048, chunk, 0));
}

test "mimo_v2 prefill bill: fusing qk 192 drops the global and the band score sheets" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;
    const chunk: u64 = 1024;
    // Pin the arm, not the host: the guard and the dispatch read one switch.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;

    // One global layer's composed sheet at this prompt, the term the kernel removes.
    const global_sheet: u64 = @as(u64, cfg.num_attention_heads) * chunk * seq * 2;
    const fused_bill = prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{});
    try t.expect(fused_bill < global_sheet);

    // The sliding layers' band + sink attention runs in the same kernel: only the sheet of the widest composed width,
    // 15 rows, which a prompt one row short of the kernel's floor builds.
    try t.expectEqual(MOE_PREFILL_COEXIST * @as(u64, cfg.num_attention_heads) * 15 * (128 + 14) * 2, slidingBandScoreBytes(&cfg, chunk));

    // Kill switch: composed attention restores both sheets, and the bill with them. The
    // band sheet is prompt-length independent, `window + fwd - 1` keys wide, at the same
    // coexistence the other per-layer prefill transients are billed at.
    attn_kernels.fused256_override = false;
    try t.expectEqual(MOE_PREFILL_COEXIST * @as(u64, cfg.num_attention_heads) * chunk * (128 + chunk - 1) * 2, slidingBandScoreBytes(&cfg, chunk));
    try t.expect(prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{}) > fused_bill +| global_sheet);

    // An arch with no ring never acquires the band term.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    attn_kernels.fused256_override = true;
    try t.expectEqual(@as(u64, 0), slidingBandScoreBytes(&plain, chunk));
}

test "a trellis trunk's prefill bill carries one decoded bank pair from the decoded path's width, where the GPU serves it" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var plain = fixtures.mimoV2BillConfig();
    var stq = plain;
    stq.trunk_quant = sushi_exl3.format.Decode.tabled(.spec1, .w15);
    const min: u64 = @intCast(sushi_exl3.trunk_gemm.DECODED_MIN_ROWS);
    defer sushi_exl3.trunk_gemm.can_serve_for_test = null;
    // A GPU without the NAX GEMM never decodes the weight, so its bill holds none.
    sushi_exl3.trunk_gemm.can_serve_for_test = false;
    try t.expectEqual(@as(u64, 0), trunkDecodeScratchBytes(&stq, 4096));
    sushi_exl3.trunk_gemm.can_serve_for_test = true;
    try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, prefillTransientReserve(&stq, 8, 4096) - prefillTransientReserve(&plain, 8, 4096));
    try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, trunkDecodeScratchBytes(&stq, min));
    try t.expectEqual(@as(u64, 0), trunkDecodeScratchBytes(&stq, min - 1));
    try t.expectEqual(@as(u64, 0), trunkDecodeScratchBytes(&plain, 4096));
}

test "mimo_v2 prefill bill carries the FP8 trunk's dequant scratch past the GEMV width" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    cfg.intermediate_size = 1536;
    cfg.expert_layout = .exl3_k4;
    try t.expect(model_mod.usesSushiQuantMemoryBill(&cfg));
    // The widest source FP8 linear is a sliding layer's QKV: 4*192 + 3*192 + 3*128 rows.
    const scratch: u64 = 2 * 1728 * 384 * 2;
    try t.expectEqual(scratch, fp8DequantScratchBytes(&cfg, 512));
    try t.expectEqual(@as(u64, 0), fp8DequantScratchBytes(&cfg, @intCast(fp8_block.gemv_max_rows)));
    // Both admission paths carry it, and a trunk with no FP8 linears does not.
    var dense = cfg;
    dense.expert_layout = .bf16_fused;
    try t.expectEqual(@as(u64, 0), fp8DequantScratchBytes(&dense, 512));
    try t.expectEqual(scratch, prefillNeededAtChunk(&cfg, 4096, 256, 8, 512, .{}) - prefillNeededAtChunk(&dense, 4096, 256, 8, 512, .{}));
    try t.expectEqual(scratch, prefillTransientReserveAtKv(&cfg, 8, 512, 4096) - prefillTransientReserveAtKv(&dense, 8, 512, 4096));
}

test "mimo_v2 with an SSD tier bills a restored global layer beside its first grow" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // An SSD restore installs each global layer at exactly the restored rows, and the first
    // append grows it while the restored buffer is still alive. MiMo's admission never sees
    // the restore, so with a disk tier it bills one eval window of that coexistence.
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const saved = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved;
    const seq: u64 = 400_000;
    const kv_bits: u64 = 8;
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const one_layer = seq * kv_per_tok / cfg.kvPerTokenLayerCount();
    launch_state.prefix_cache_disk_bytes = 0;
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&cfg, seq, 8192, kv_bits, 2048, .{}).grow_coexist_bytes);
    launch_state.prefix_cache_disk_bytes = 20 << 30;
    const window = attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
    try t.expect(window >= 1);
    try t.expectEqual(one_layer * window, prefillRequestTerms(&cfg, seq, 8192, kv_bits, 2048, .{}).grow_coexist_bytes);
}

test "mimo_v2 prefills at the widest width its request bill admits, not at the load-time pin" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 500_000;
    // What load-time sizing pins beside the default hot-cache ask.
    const pin: u32 = 512;
    const roomy: u64 = 200 << 30;

    try t.expect(cfg.perRequestPrefillChunk());
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, 4096, 256, kv_bits, roomy, pin, .{}));
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{}));

    // Admitted at its exact bill; a byte under steps down the ladder, not back to the pin.
    const need = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 2048, .{});
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need, pin, .{}));
    try t.expectEqual(@as(u32, 1024), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need - 1, pin, .{}));

    // The forward starts at 2048 and steps down per chunk only where a chunk stops fitting.
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectivePrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), 0, chunkBoundsOf(&cfg).max, false));
    try t.expect(adaptivePrefillChunkEnabled(&cfg));

    // 2048 is a default: a given max raises the ladder's top rung, billed at that width.
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{}));
    const need4096 = prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{});
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need4096 - 1, pin, .{}));
    // A min == max pins the width and turns the per-chunk widening off.
    try t.expect(adaptivePrefillChunkEnabled(&cfg));
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    try t.expect(!adaptivePrefillChunkEnabled(&cfg));
}

test "mimo_v2: a 64k prompt keeps 2048 rows at every chunk where its box has room" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // The per-chunk estimator once stepped a 64k MiMo prompt down to 512 on a box that had room.
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const GiB: u64 = 1 << 30;
    // A 93 GiB resident MiMo under the 120,000 MB wired floor, beside its 64k request's reserved
    // KV, ring and MTP state: the live headroom each chunk boundary reads.
    const ceiling: u64 = 115_904 * 1024 * 1024;
    const resident: u64 = 93 * GiB;
    const seq: u64 = 65_536;
    try t.expectEqual(@as(u32, 2048), chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, ceiling - resident, 2048, .{}));
    const terms = prefillRequestTerms(&cfg, seq, 2048, kv_bits, 2048, .{});
    const held = seq * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) + terms.reserved_kv_bytes + terms.state_bytes + terms.qsa_ring_bytes;
    const headroom = ceiling - resident - held;
    var st: mtp_plan.AdaptiveWidthState = .{};
    var pos: u64 = 0;
    while (pos < seq) : (pos += 2048) try t.expectEqual(@as(u32, 2048), adaptivePrefillWidth(&cfg, kv_bits, pos, headroom, 2048, 2048, &st));
}

test "the load line calls a per-request arch's pin the fallback, not the width it prefills at" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const saved = per_request_chunk_override;
    defer per_request_chunk_override = saved;
    const cfg = fixtures.mimoV2FlashBillConfig();
    var buf: [256]u8 = undefined;

    per_request_chunk_override = true;
    const line = prefillChunkLoadLine(&buf, &cfg, 1024, 8192).?;
    try t.expect(std.mem.indexOf(u8, line, "per request, up to 2048 at a short prompt") != null);
    try t.expect(std.mem.indexOf(u8, line, "fallback 1024") != null);

    // With the ladder off the pin is the width every request runs.
    per_request_chunk_override = false;
    try t.expectEqualStrings("Prefill chunk: 1024 tokens (memory-sized down from 8192; --prefill-chunk-max sets the most)\n", prefillChunkLoadLine(&buf, &cfg, 1024, 8192).?);
    try t.expectEqual(@as(?[]const u8, null), prefillChunkLoadLine(&buf, &cfg, 8192, 8192));
}

test "mimo_v2 admission credits the hot cache: a gap the cache covers is an evict, not a refusal" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const MB: u64 = 1024 * 1024;
    const cfg = fixtures.mimoV2FlashBillConfig();
    // The live refusal: 8924 MB needed, 8027 MB available, 1995 MB of hot cache this prompt does not pin.
    const bill = creditedAdmissionBill(&cfg, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096);
    try t.expectEqual(1995 * MB, bill.evictionCredit());
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(bill));
    // A credit short of the gap is still a refusal.
    const short = creditedAdmissionBill(&cfg, 8924 * MB, 8027 * MB, 1995 * MB, 800 * MB, 4096);
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(short));

    // Both halves read one predicate: the credits ride exactly where the inference thread evicts.
    var other = cfg;
    other.model_type = "not_a_served_arch";
    const q4 = fixtures.qwen4RequestTestConfig();
    for ([_]*const model_mod.ModelConfig{ &cfg, &other, &q4 }) |c| {
        const b = creditedAdmissionBill(c, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096);
        try t.expectEqual(slot_admission.admissionPassArmed(c), b.evictionCredit() > 0);
    }
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(creditedAdmissionBill(&other, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096)));
}

test "mimo_v2 warm bill credits only the restored global rows, never the ring" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 140_000;
    const matched: u64 = 120_000;
    const chunk: u64 = 4096;
    const kv_per_tok = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    // `kvBytesPerToken` is the nine global layers; `residentCapacityTokens` skips the ringed ones.
    try t.expectEqual(@as(u32, 9), cfg.kvPerTokenLayerCount());

    const cold = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{});
    const donated = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = true });
    try t.expectEqual(matched * kv_per_tok, donated.shared_resident_bytes);
    // The restored ring holds only its retained rows; the first append regrows it, so the ring
    // and both checkpoint copies are billed whole on a warm turn too.
    try t.expect(donated.qsa_ring_bytes > 0);
    try t.expectEqual(cold.qsa_ring_bytes, donated.qsa_ring_bytes);
    // A share is copied by its first append: nothing credited.
    const shared = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = false });
    try t.expectEqual(@as(u64, 0), shared.shared_resident_bytes);
}

test "mimo_v2 at 500k, kv8, chunk 2048: the fused sliding arm drops the band sheet but the widest composed width's" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const seq: u64 = 500_000;
    const chunk: u64 = 2048;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    defer attn_kernels.sliding_prefill_fused_override = null;

    attn_kernels.sliding_prefill_fused_override = false;
    const band = slidingBandScoreBytes(&cfg, chunk);
    try t.expectEqual(MOE_PREFILL_COEXIST * 64 * chunk * (128 + chunk - 1) * 2, band);
    const composed = prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{});
    attn_kernels.sliding_prefill_fused_override = null;
    // The bill's band is its widest forward's, a tail the loop absorbs included.
    const widest = requestForwardRows(&cfg, seq, chunk, 0);
    attn_kernels.sliding_prefill_fused_override = false;
    const fwd_band = slidingBandScoreBytes(&cfg, widest);
    attn_kernels.sliding_prefill_fused_override = null;
    const band_15 = MOE_PREFILL_COEXIST * 64 * 15 * (128 + 14) * 2;
    try t.expectEqual(composed - fwd_band + band_15, prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{}));

    // One predicate decides the dispatch and the bill, at every width and switch state: a composed width bills its own
    // sheet, a fused one the widest composed width's, so the band never falls as the forward widens.
    for ([_]?bool{ null, false }) |ov| {
        attn_kernels.sliding_prefill_fused_override = ov;
        var prev: u64 = 0;
        for ([_]u64{ 1, 8, 15, 16, 512, 2048, 4096 }) |fwd| {
            const rows = if (trunk.slidingPrefillFused(&cfg, fwd)) 15 else fwd;
            try t.expectEqual(MOE_PREFILL_COEXIST * 64 * rows * (128 + rows - 1) * 2, slidingBandScoreBytes(&cfg, fwd));
            try t.expect(slidingBandScoreBytes(&cfg, fwd) >= prev);
            prev = slidingBandScoreBytes(&cfg, fwd);
        }
    }
}

test "MiMo MTP state bill is constant and follows retained storage" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const saved = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.mimoV2BillConfig();
    cfg.hidden_size = 4096;
    cfg.num_key_value_heads = 8;
    cfg.overrides.mtp = false;
    const kv_row: u64 = 8 * (192 + 128) * 2;
    const kv: u64 = 3 * (2 * 128 - 1) * kv_row;
    const hiddens: u64 = 256 * 4096 * 2;
    const catchup: u64 = 3 * 128 * 4096 * 2;
    const expected: u64 = 2 * (kv + hiddens) + catchup;
    for ([_]u64{ 1024, 131072 }) |seq| {
        const off = prefillRequestTerms(&cfg, seq, 2048, 8, 512, .{});
        const on = prefillRequestTerms(&cfg, seq, 2048, 8, 512, .{ .mtp_on = true });
        try t.expectEqual(@as(u64, 0), off.state_bytes);
        try t.expectEqual(expected, on.state_bytes);
        try t.expectEqual(@as(u64, 0), on.mtp_head_kv_bytes);
    }
    const off_reserve = prefillTransientReserve(&cfg, 8, 512);
    const off_per_token = sessionBytesPerToken(&cfg, 8);
    cfg.overrides.mtp = true;
    try t.expectEqual(expected * 5 / 4, prefillTransientReserve(&cfg, 8, 512) - off_reserve);
    try t.expectEqual(off_per_token, sessionBytesPerToken(&cfg, 8));
    cfg.hidden_size = 2048;
    cfg.num_key_value_heads = 4;
    cfg.sliding_window = 64;
    const smaller: u64 = 2 * (3 * (2 * 64 - 1) * 4 * (192 + 128) * 2 + 256 * 2048 * 2) + 3 * 64 * 2048 * 2;
    try t.expectEqual(smaller, prefillRequestTerms(&cfg, 1024, 2048, 4, 512, .{}).state_bytes);
}

test "resolvedPrefixCacheMem: RAM-off bills zero despite a configured disk tier" {
    const capacity = launch_state.prefix_cache_capacity;
    const ram = launch_state.prefix_cache_ram_enabled;
    defer launch_state.prefix_cache_capacity = capacity;
    defer launch_state.prefix_cache_ram_enabled = ram;
    launch_state.prefix_cache_capacity = 8;
    launch_state.prefix_cache_ram_enabled = false;
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    launch_state.prefix_cache_ram_enabled = true;
    launch_state.prefix_cache_capacity = 0;
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
}

test "disabled prefix cache: sizing releases the cache reserve on every arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_capacity = launch_state.prefix_cache_capacity;
    const saved_ask = launch_state.prefix_cache_mem_bytes;
    defer launch_state.prefix_cache_capacity = saved_capacity;
    defer launch_state.prefix_cache_mem_bytes = saved_ask;
    const saved_ram = launch_state.prefix_cache_ram_enabled;
    defer launch_state.prefix_cache_ram_enabled = saved_ram;
    var gated = fixtures.longCtxTestConfig();
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";
    const configs = [_]*model_mod.ModelConfig{ &gated, &other };
    for ([_]u64{ 0, 2 << 30, 60 << 30 }) |ask| {
        launch_state.prefix_cache_mem_bytes = ask;
        launch_state.prefix_cache_capacity = 0;
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), legacyPrefixCacheAsk(&other));
        launch_state.prefix_cache_capacity = 32;
        launch_state.prefix_cache_ram_enabled = false;
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), legacyPrefixCacheAsk(&other));
        launch_state.prefix_cache_ram_enabled = true;
    }
    launch_state.prefix_cache_capacity = 32;
    launch_state.prefix_cache_ram_enabled = true;
    launch_state.prefix_cache_mem_bytes = 10 << 30;
    try testing.expectEqual(CTX_SIZING_CACHE_RESERVE, ctxSizingCacheReserve(&gated));
    try testing.expectEqual(launch_state.prefix_cache_mem_bytes, ctxSizingCacheReserve(&other));
    try testing.expectEqual(launch_state.prefix_cache_mem_bytes, legacyPrefixCacheAsk(&other));
    try testing.expectEqual(@as(u64, 8 << 30), defaultPrefixCacheAskFor(&other, launch_state.PREFIX_CACHE_MEM_DEFAULT, false, 8 << 30));
    // `--prefix-cache-mem off --prefix-cache-disk 12GB` keeps no idle RAM.
    const saved_disk = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved_disk;
    launch_state.prefix_cache_disk_bytes = 12 << 30;
    launch_state.prefix_cache_ram_enabled = false;
    try testing.expectEqual(@as(u64, 0), legacyPrefixCacheAsk(&other));
}

test "a Qwen request commits its whole cache at admission, as admission counts what it is still to grow; MiMo commits none" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const cfg = fixtures.qwen4ExpOomConfig();
    const ctx = getEffectiveContextLength(&cfg);
    const chunk = chunkBoundsOf(&cfg).max;
    // A long prompt reserves the prompt, the reply and a chunk; a short one grows to its reply by the cache's steps.
    for ([_]u64{ 40_000, 1_000 }) |seq| {
        // The KV grows on MLX's page grid, the history on the policy alone.
        const cap = cacheCapacityTokens(&cfg, seq, 4096, chunk, ctx, 0, 8);
        const history = cacheCapacityTokens(&cfg, seq, 4096, chunk, ctx, 0, null);
        try std.testing.expect(cap >= seq + 4096);
        // Beside it the old copy and tail of the dearest decode regrow, which the request allocates after admission too.
        try std.testing.expectEqual(cap * kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) + history * statePerTokenBilled(&cfg) + decodeRegrowBytes(&cfg, seq, 4096, 8, chunk, .{}), admissionCommitBytes(&cfg, seq, 4096, 8, chunk, .{}));
    }
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2" };
    try std.testing.expectEqual(@as(u64, 0), admissionCommitBytes(&mimo, 40_000, 4096, 8, chunk, .{}));
}

test "GLM release defaults advertise the full context at the widest prefill chunk that keeps it" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    var cfg = try fixtures.glmAssistantFixture();
    cfg.pinned_prefill_chunk = 0;
    const kv_bits: u64 = 8;
    const cap = cfg.contextCap();
    // Sushi-2.5bpw with vision and the A4 assistant, as its boot measured: 104.35 GB active, 115.9 GB ceiling.
    const ceiling: u64 = 115_904 * 1024 * 1024;
    const active: u64 = 104_350_000_000;
    try std.testing.expectEqual(@as(u32, 2048), resolvePrefillChunk(&cfg, kv_bits, ceiling, active, 0, 0));
    try std.testing.expectEqual(cap, advertisedContextAt(&cfg, kv_bits, ceiling, active, 2048));
    // A 1 GiB idle cache reserve takes the same bytes as a 1 GiB lower ceiling: 2048 rows would cost
    // advertised context there, 1024 keeps all of it.
    const reserved = ceiling - 1024 * 1024 * 1024;
    try std.testing.expect(advertisedContextAt(&cfg, kv_bits, reserved, active, 2048) < cap);
    try std.testing.expectEqual(@as(u32, 1024), resolvePrefillChunk(&cfg, kv_bits, reserved, active, 0, 0));
    try std.testing.expectEqual(cap, advertisedContextAt(&cfg, kv_bits, reserved, active, 1024));
    // The least free memory at which 1024 rows still advertise the position cap keeps 1024.
    var low: u64 = 0;
    var high: u64 = ceiling - active;
    while (low < high) {
        const mid = low + (high - low) / 2;
        if (advertisedContextAt(&cfg, kv_bits, active + mid, active, 1024) >= cap) high = mid else low = mid + 1;
    }
    try std.testing.expect(advertisedContextAt(&cfg, kv_bits, active + low, active, 2048) < cap);
    try std.testing.expectEqual(@as(u32, 1024), resolvePrefillChunk(&cfg, kv_bits, active + low, active, 0, 0));
    // Far less memory: every widening costs advertised context.
    try std.testing.expectEqual(@as(u32, 512), resolvePrefillChunk(&cfg, kv_bits, active + 8 * 1024 * 1024 * 1024, active, 0, 0));
}

test "GLM prefill chunk never widens past the width its numerics are built for" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    var cfg = try model_mod.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/glm5_config.json"));
    const roomy: u64 = 1 << 40;
    for ([_]bool{ false, true }) |assistant| {
        cfg.dflash.loaded = assistant;
        for ([_]u64{ 16, 8 }) |kv_bits| try std.testing.expectEqual(@as(u32, 2048), resolvePrefillChunk(&cfg, kv_bits, roomy, 0, 0, 0));
    }
}

test "GLM admission credits the hot cache, so an eviction lets a long prefill in" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    const cfg = try model_mod.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/glm5_config.json"));
    const gb: u64 = 1 << 30;
    const bill = creditedAdmissionBill(&cfg, 20 * gb, 19 * gb, 3 * gb / 2, 3 * gb / 2, 2048);
    try std.testing.expectEqual(AdmissionVerdict.evict, admissionVerdict(bill));
    try std.testing.expectEqual(AdmissionVerdict.refuse, admissionVerdict(creditedAdmissionBill(&cfg, 21 * gb, 19 * gb, 3 * gb / 2, 3 * gb / 2, 2048)));
}

test "auto context on a room of about 1.8 GB neither advertises a few tokens nor lets the cache reserve eat it" {
    const GiB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    const room: u64 = GiB * 18 / 10;
    // The 2 GiB cache reserve alone exceeds the room: the context, not the cache, gets the half.
    const share = ctxCacheShare(room + 5 * GiB, 5 * GiB, 2 * GiB);
    try testing.expectEqual(room / 2, share);
    try testing.expectEqual(@as(u64, GiB), ctxCacheShare(64 * GiB, 5 * GiB, GiB));
    const auto = resolvedContextForLoad(0, 0, room + 5 * GiB, 5 * GiB, share, 0, per_tok, 0, 0);
    try testing.expectEqual(@as(u32, 2048), auto);
    // A room that fits a few tokens past the reserve floors at 1024 instead of advertising them.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(2 * GiB + 100 * (1 << 20), 0, 2 * GiB, per_tok, 0));
}

test "bill pin: kvBytesPerTokenAtBits" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 1, 98_304, 12_345_678 }) |dense| for ([_]u64{ 4, 6, 8, 16 }) |bits| got.add(kvBytesPerTokenAtBits(dense, bits));
    try fixtures.pinEq("kvBytesPerTokenAtBits", &.{
        0,       0,       0,       1,        27648, 39936, 52224, 98304,
        3472221, 5015431, 6558641, 12345678,
    }, got.slice());
}

test "bill pin: slotRingBytes" {
    try fixtures.pinConfigs("slotRingBytes", &.{ 98304, 98304, 207572352, 348541440, 147636736, 147636736, 6303744, 6303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(slotRingBytes(c, b));
        }
    }.run);
}

test "bill pin: batchedDecodeRowsBytes" {
    try fixtures.pinConfigs("batchedDecodeRowsBytes", &.{ 0, 31449600, 0, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(batchedDecodeRowsBytes(c));
        }
    }.run);
}

test "bill pin: statePerTokenBilled" {
    try fixtures.pinConfigs("statePerTokenBilled", &.{ 2304, 0, 704, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(statePerTokenBilled(c));
        }
    }.run);
}

test "bill pin: sessionBytesPerToken" {
    try fixtures.pinConfigs("sessionBytesPerToken", &.{ 17600, 29120, 12240, 23040, 6688, 11968, 890, 890 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(sessionBytesPerToken(c, b));
        }
    }.run);
}

test "bill pin: the MTP head terms" {
    try fixtures.pinConfigs("mtpHead", &.{
        2048, 8192, 192, 1, 0, 0, 0, 1,
        0,    0,    0,   0, 0, 0, 0, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(mtpHeadKvBytesPerToken(c));
            g.add(mtpHeadQsaRingBytes(c));
            g.add(mtpHeadStateBytesPerToken(c));
            g.add(mtpHeadDefaultOn(c));
        }
    }.run);
}

test "bill pin: prefillFfnWidth prefillStreamBytesPerToken prefillDequantWeightBytes" {
    try fixtures.pinConfigs("prefillWidths", &.{
        7040, 614400, 108134400, 16384, 812032, 0, 18432, 1032192,
        0,    15360,  0,         0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(prefillFfnWidth(c));
            g.add(prefillStreamBytesPerToken(c));
            g.add(prefillDequantWeightBytes(c));
        }
    }.run);
}

test "bill pin: prefillMemoryNeeded" {
    try fixtures.pinConfigs("prefillMemoryNeeded", &.{
        1155274240, 945764388,  1167114240, 939458596,  1598768640, 1300559908, 1610608640, 1294254116,
        2457994240, 1846628388, 3286794240, 2635202596, 3989079040, 3071496228, 4817879040, 3860070436,
        1381541280, 1122682020, 1387361280, 1115656228, 2036788640, 1646879908, 2042608640, 1639854116,
        2967161280, 1967242020, 3374561280, 2705416228, 5029579200, 3617176356, 5436979200, 4355350564,
        1530475200, 1245925156, 1534515200, 1233379364, 2340008640, 1893551908, 2344048640, 1881006116,
        2223235200, 1658821156, 2506035200, 2010595364, 4771274880, 3697252900, 5054074880, 4049027108,
        1153777840, 938423268,  1144060340, 921015476,  1603518640, 1298215908, 1593801140, 1280808116,
        1901047840, 970991268,  1220822840, 982425476,  3316625440, 2103453348, 2636400440, 2114887556,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const terms = PrefillRequestTerms{ .reserved_kv_bytes = 1 << 20, .state_bytes = 2 << 20, .checkpoint_bytes = 3 << 20, .shared_resident_bytes = 1 << 19, .grow_coexist_bytes = 5, .qsa_ring_bytes = 7, .mtp_head_kv_bytes = 11, .dflash_bytes = 13, .uplift_16ths = 16, .dequant_scratch_bytes = 17 << 20 };
            for ([_]u64{ 1000, 70_000 }) |seq| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pin_bits) |b| {
                for ([_]PrefillRequestTerms{ .{}, terms }) |t|
                    g.add(prefillMemoryNeeded(seq, c.num_attention_heads, c.num_key_value_heads, c.kvBytesPerToken(), c.head_dim, c.prefillScoreHeadDim(), c.hidden_size, prefillFfnWidth(c), b, chunk, c.prefillAttnKeys(seq), prefillStreamBytesPerToken(c), prefillDequantWeightBytes(c), t));
            };
        }
    }.run);
}

test "bill pin: prefillTransientReserve and prefillTransientReserveAtKv" {
    try fixtures.pinConfigs("prefillTransientReserve", &.{
        913670144,  2007965696, 3841163264,  5598519296,  912621568,  1751965696, 3832774656,  5342519296,
        1641361120, 1847799520, 6463500000,  6660108000,  1814295680, 1814295680, 6626604160,  6626604160,
        1637207552, 1701999104, 5399432704,  5462045184,  1635074560, 1747620352, 5397070336,  5505716736,
        1657405440, 1657405440, 10465443840, 10465443840, 1657405440, 1657405440, 10465443840, 10465443840,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| for ([_]u64{ 512, 4096 }) |chunk| {
                g.add(prefillTransientReserve(c, b, chunk));
                g.add(prefillTransientReserveAtKv(c, b, chunk, 100_000));
            };
        }
    }.run);
}

test "bill pin: the per-forward scratch terms" {
    try fixtures.pinConfigs("scratchTerms", &.{
        0,         0,         0,         4231168, 350000,     0,         0,         0,
        143360000, 431128576, 0,         0,       0,          143360000, 813694976, 65536,
        0,         0,         167772160, 0,       1090560,    0,         0,         167772160,
        0,         1090560,   0,         0,       167772160,  0,         0,         0,
        0,         0,         350000,    0,       0,          0,         0,         179200000,
        0,         0,         0,         0,       1433600000, 0,         0,         0,
        0,         0,         0,         0,       0,          0,         0,         0,
        0,         0,         0,         0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1, 512, 4096 }) |fwd| {
                g.add(slidingBandScoreBytes(c, fwd));
                g.add(fp8DequantScratchBytes(c, fwd));
                g.add(trunkDecodeScratchBytes(c, fwd));
                g.add(kvDequantScratchBytes(c, 70_000, fwd));
                g.add(qsaMaskBytes(c, fwd, 70_000));
            }
        }
    }.run);
}

test "bill pin: prefillChunkCap" {
    try fixtures.pinConfigs("prefillChunkCap", &.{
        10737418240, 10737418240, 3221225472, 3221225472, 10737418240, 9663676416, 3221225472, 2147483648,
        10737418240, 9663676416,  3221225472, 2147483648, 10737418240, 9663676416, 3221225472, 2147483648,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for ([_]u64{ 0, 4 * fixtures.pin_gib }) |ask|
                g.add(prefillChunkCap(c, m[0], m[1], 2 * fixtures.pin_gib, ask));
        }
    }.run);
}

test "bill pin: resolvePrefillChunk and billedPrefillChunk" {
    try fixtures.pinConfigs("resolvePrefillChunk", &.{
        8192, 8192, 1024, 8192, 8192, 1024, 2048, 2048,
        1024, 2048, 2048, 1024, 4096, 4096, 1024, 4096,
        4096, 1024, 1024, 1024, 1024, 1024, 1024, 1024,
        2048, 2048, 1024, 2048, 2048, 1024, 512,  512,
        1024, 512,  512,  1024, 8192, 8192, 1024, 8192,
        8192, 1024, 2048, 2048, 1024, 2048, 2048, 1024,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for (fixtures.pin_bits) |b| {
                g.add(resolvePrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib));
                g.add(billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 0));
                g.add(billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 1024));
            };
        }
    }.run);
}

test "bill pin: contextNeutralChunk and advertisedContextAt" {
    try fixtures.pinConfigs("advertisedContextAt", &.{
        974848,  2048, 974848,  2048, 1048576, 2048, 1048576, 2048,
        1048576, 2048, 1048576, 2048, 1000000, 2048, 1000000, 2048,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 2048 }) |chunk| {
                g.add(advertisedContextAt(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, chunk));
                g.add(contextNeutralChunk(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2048));
            }
        }
    }.run);
}

test "bill pin: sizerCtxKvBytes" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("sizerCtxKvBytes", &.{ 1760098304, 2912098304, 1431572352, 2652541440, 816436736, 1344436736, 95303744, 95303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(sizerCtxKvBytes(c, b));
        }
    }.run);
}

test "bill pin: sushiContextBytesAt and the max-context search" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("maxSushiContext", &.{
        4802232960, 512,     1048576,    1048576, 200000,  3669110880, 512,    1048576,
        1048576,    200000,  3049059800, 512,     1048576, 1048576,    200000, 3195170789,
        512,        1048576, 1048576,    200000,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const at = sushiContextBytesAt(c, 100_000, 8);
            g.add(at.bytes);
            g.add(at.chunk);
            g.add(maxSushiContextForBudget(c, 8, 40 * fixtures.pin_gib));
            g.add(maxSushiContextAtWidth(c, 8, 40 * fixtures.pin_gib, 1024, .{}));
            g.add(maxSushiContextUpTo(c, 200_000, 16, 40 * fixtures.pin_gib, null, .{ .mtp_on = true }));
        }
    }.run);
}

test "bill pin: loadServingBill" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("loadServingBill", &.{
        0, 1,      100000,     4802232960, 1048576, 8,   512, 0,
        1, 100000, 3937546336, 1048576,    8,       512, 0,   0,
        0, 0,
    }, .{ 7, 7, 2, 2 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .exl3_k4;
            for ([_]*const fixtures.PinCfg{ c, &exl3 }) |cfg| {
                const bill = loadServingBill(cfg, 40 * fixtures.pin_gib);
                g.add(bill != null);
                if (bill) |b| {
                    g.add(b.requested_context);
                    g.add(b.needed);
                    g.add(b.max_context);
                    g.add(b.kv_bits);
                    g.add(b.chunk);
                }
            }
        }
    }.run);
}

test "bill pin: memoryContextAt and memoryContextAtChunk" {
    try fixtures.pinConfigs("memoryContextAt", &.{
        1048576, 1048576, 439808, 439808,  2051901, 2159911, 479887,  587897,
        3799051, 3953345, 922039, 1076334, 1076224, 1076224, 1076224, 1076224,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| {
                g.add(memoryContextAt(c, m[0], m[1]));
                g.add(memoryContextAtChunk(c, 8, m[0], m[1], 512));
            }
        }
    }.run);
}

test "bill pin: the cache reserve and the context margins" {
    try fixtures.pinConfigs("ctxReserve", &.{
        0,         2147483648, 536870912, 0,          930,       930,        930,       185344,
        185344,    185344,     1048576,   2789376,    1048576,   1024,       0,         2147483648,
        536870912, 0,          930,       930,        930,       185344,     185344,    185344,
        1048576,   2789376,    1048576,   1024,       0,         2147483648, 536870912, 0,
        930,       930,        930,       185344,     185344,    185344,     1048576,   2789376,
        1048576,   1024,       0,         2147483648, 536870912, 0,          930,       930,
        930,       185344,     185344,    185344,     1048576,   2789376,    1000000,   1076224,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(ctxSizingCacheReserve(c));
            g.add(ctxCacheShare(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(ctxCacheShare(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(billedAutoContext(c));
            for ([_]u32{ 1000, 200_000, 3_000_000 }) |m| {
                g.add(billedAdvertisedContext(c, m));
                g.add(safeAutoContext(m));
                g.add(autoContextFrom(m, c.contextCap(), c.defaultContext()));
            }
            g.add(memoryContextForMargined(c.defaultContext()));
        }
    }.run);
}

test "bill pin: contextForBudget and safeContextForBudget" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 1 << 20 }) |per_tok| for ([_]u64{ 0, 2 * fixtures.pin_gib }) |reserve| {
        got.add(contextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok));
        got.add(safeContextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok, 131_072));
        got.add(safeContextForBudget(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, reserve, per_tok, 0));
    };
    try fixtures.pinEq("safeContextForBudget", &.{
        0,    1024,  1024,  0,    1024, 1024, 26214, 26214,
        1024, 24903, 24903, 1024,
    }, got.slice());
}

test "bill pin: clampedPrefixCacheMem and ssdFirstPrefixCacheMem" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 2 * fixtures.pin_gib, 80 * fixtures.pin_gib }) |req| {
        got.add(clampedPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(clampedPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(ssdFirstPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(ssdFirstPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
    }
    try fixtures.pinEq("clampedPrefixCacheMem", &.{
        37580963840, 1, 4294967296,  4294967296, 2147483648, 1, 6442450944, 4294967296,
        37580963840, 1, 41875931136, 4294967296,
    }, got.slice());
}

test "bill pin: planHotCache" {
    try fixtures.pinConfigs("planHotCache", &.{
        8192,        512,         913670144,  1760098304, 40275904512, 1024,        512,        913670144,
        1760098304,  40275904512, 8192,       512,        913670144,   1760098304,  2147483648, 1024,
        512,         913670144,   1760098304, 2147483648, 4096,        512,         1641361120, 1431572352,
        39876739488, 1024,        512,        1641361120, 1431572352,  39876739488, 4096,       512,
        1641361120,  1431572352,  2147483648, 1024,       512,         1641361120,  1431572352, 2147483648,
        2048,        512,         1637207552, 816436736,  40496028672, 1024,        512,        1637207552,
        816436736,   40496028672, 2048,       512,        1637207552,  816436736,   2147483648, 1024,
        512,         1637207552,  816436736,  2147483648, 8192,        512,         1657405440, 95303744,
        41196963776, 1024,        512,        1657405440, 95303744,    41196963776, 8192,       512,
        1657405440,  95303744,    2147483648, 1024,       512,         1657405440,  95303744,   2147483648,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, 2 * fixtures.pin_gib }) |req| for ([_]u32{ 0, 1024 }) |over| {
                const p = planHotCache(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 100_000, 0, req, over);
                g.add(p.chunk);
                g.add(p.reserve_chunk);
                g.add(p.reserve);
                g.add(p.ctx_kv);
                g.add(p.budget);
            };
        }
    }.run);
}

test "bill pin: resolvedContextForLoad" {
    var got = fixtures.PinGot{};
    got.add(resolvedContextForLoad(50_000, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(resolvedContextForLoad(0, 40_000, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 16_000, 20_000));
    got.add(resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 0, 262_144, 0));
    try fixtures.pinEq("resolvedContextForLoad", &.{ 50000, 40000, 22528, 20000, 952 }, got.slice());
}

test "bill pin: clampReserveWidth and perRequestFloorWidth" {
    try fixtures.pinConfigs("clampReserveWidth", &.{
        512, 512, 4096, 512,
        512, 512, 2048, 512,
        512, 512, 2048, 512,
        512, 512, 8192, 512,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(clampReserveWidth(c, 2048));
            g.add(perRequestFloorWidth(c));
            g.add(ladderTop(c));
            g.add(chunkBoundsOf(c).min);
        }
    }.run);
}

test "bill pin: the unnamed hot-cache ask" {
    try fixtures.pinConfigs("defaultPrefixCacheAsk", &.{
        0,          0,          0,          0,          3221225472, 3221225472, 2147483648, 2147483648,
        5368709120, 5368709120, 5368709120, 5368709120, 0,          0,          0,          0,
        3221225472, 3221225472, 2147483648, 2147483648, 5368709120, 5368709120, 5368709120, 5368709120,
        0,          0,          0,          0,          3221225472, 1073741824, 2147483648, 2147483648,
        5368709120, 5368709120, 5368709120, 5368709120, 0,          0,          0,          0,
        3221225472, 3221225472, 2147483648, 2147483648, 5368709120, 5368709120, 5368709120, 5368709120,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, launch_state.PREFIX_CACHE_MEM_DEFAULT, 5 * fixtures.pin_gib }) |req| for ([_]bool{ false, true }) |explicit| {
                g.add(defaultPrefixCacheAsk(req, explicit, 3 * fixtures.pin_gib));
                g.add(defaultPrefixCacheAskFor(c, req, explicit, 3 * fixtures.pin_gib));
            };
        }
    }.run);
}

test "bill pin: oneSessionEntryBytes and oneSessionFor" {
    try fixtures.pinConfigs("oneSession", &.{
        2250651648,  2250651648, 36432432640, 5443498496, 1073741824,  2250651648, 1526246400,  1526246400,
        37433413536, 4442517600, 1073741824,  1526246400, 2052183552,  2052183552, 38071504936, 3804426200,
        1073741824,  2052183552, 96290880,    96290880,   37265182747, 4610748389, 1073741824,  96290880,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(oneSessionEntryBytes(c, 8, 100_000, 1024));
            const one = oneSessionFor(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, 100_000, 1024);
            g.add(one.session);
            g.add(one.room);
            g.add(one.bill);
            g.add(one.claim);
            g.add(one.ask());
        }
    }.run);
}

test "bill pin: diskBytesPerToken" {
    try fixtures.pinConfigs("diskBytesPerToken", &.{ 30030, 41550, 12240, 23040, 24708, 29988, 1660, 1660 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(diskBytesPerToken(c, b));
        }
    }.run);
}

test "bill pin: reservedCacheTokens" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 100, 5000, 200_000 }) |seq| for ([_]u64{ 0, 4096 }) |max| got.add(reservedCacheTokens(seq, max, 2048, 262_144));
    try fixtures.pinEq("reservedCacheTokens", &.{ 0, 0, 0, 0, 202048, 206144 }, got.slice());
}

test "bill pin: prefillRequestTerms" {
    try fixtures.pinConfigs("prefillRequestTerms", &.{
        53790720,  11796480,  115458048, 0,         0,         98304,     0,         0,
        16,        2048000,   53790720,  12779520,  115458048, 0,         0,         106496,
        10485760,  0,         16,        2048000,   53790720,  11796480,  0,         66846720,
        0,         98304,     0,         0,         16,        2048000,   53790720,  12779520,
        230916096, 0,         0,         106496,    10485760,  0,         16,        2048000,
        101253120, 11796480,  115458048, 0,         0,         98304,     0,         0,
        16,        2048000,   101253120, 12779520,  115458048, 0,         0,         106496,
        10485760,  0,         16,        2048000,   101253120, 11796480,  0,         125829120,
        0,         98304,     0,         0,         16,        2048000,   101253120, 12779520,
        230916096, 0,         0,         106496,    10485760,  0,         16,        2048000,
        84811776,  245366784, 346374144, 0,         0,         98304,     0,         0,
        20,        204800000, 84811776,  265814016, 346374144, 0,         0,         106496,
        217579520, 0,         20,        204800000, 84811776,  245366784, 346374144, 783360000,
        65280000,  98304,     0,         0,         20,        204800000, 84811776,  265814016,
        461832192, 0,         0,         106496,    217579520, 0,         20,        204800000,
        153354240, 245366784, 346374144, 0,         0,         98304,     0,         0,
        20,        204800000, 153354240, 265814016, 346374144, 0,         0,         106496,
        217579520, 0,         20,        204800000, 153354240, 245366784, 346374144, 1474560000,
        122880000, 98304,     0,         0,         20,        204800000, 153354240, 265814016,
        461832192, 0,         0,         106496,    217579520, 0,         20,        204800000,
        62962560,  0,         0,         0,         1360000,   207572352, 0,         0,
        20,        3276800,   62962560,  15173632,  0,         0,         1360000,   207572352,
        0,         0,         20,        3276800,   62962560,  0,         0,         75202560,
        1360000,   207572352, 0,         0,         20,        3276800,   62962560,  15173632,
        0,         0,         1360000,   207572352, 0,         0,         20,        3276800,
        94924800,  0,         0,         0,         2560000,   348541440, 0,         0,
        20,        3276800,   94924800,  15173632,  0,         0,         2560000,   348541440,
        0,         0,         20,        3276800,   94924800,  0,         0,         117964800,
        2560000,   348541440, 0,         0,         20,        3276800,   94924800,  15173632,
        0,         0,         2560000,   348541440, 0,         0,         20,        3276800,
        79511040,  0,         0,         0,         136000000, 207572352, 0,         0,
        20,        167772160, 79511040,  15173632,  0,         0,         136000000, 207572352,
        0,         0,         20,        167772160, 79511040,  0,         0,         734400000,
        81600000,  207572352, 0,         0,         20,        167772160, 79511040,  15173632,
        0,         0,         136000000, 207572352, 0,         0,         20,        167772160,
        143769600, 0,         0,         0,         256000000, 348541440, 0,         0,
        20,        167772160, 143769600, 15173632,  0,         0,         256000000, 348541440,
        0,         0,         20,        167772160, 143769600, 0,         0,         1382400000,
        153600000, 348541440, 0,         0,         20,        167772160, 143769600, 15173632,
        0,         0,         256000000, 348541440, 0,         0,         20,        167772160,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for (fixtures.pinWarms()) |w| {
                const t = prefillRequestTerms(c, seq, 4096, b, 2048, w);
                g.add(t.reserved_kv_bytes);
                g.add(t.state_bytes);
                g.add(t.checkpoint_bytes);
                g.add(t.shared_resident_bytes);
                g.add(t.grow_coexist_bytes);
                g.add(t.qsa_ring_bytes);
                g.add(t.mtp_head_kv_bytes);
                g.add(t.dflash_bytes);
                g.add(t.uplift_16ths);
                g.add(t.dequant_scratch_bytes);
            };
        }
    }.run);
}

test "bill pin: growCoexistBytes and the eval-window terms" {
    try fixtures.pinConfigs("growCoexist", &.{
        0,          0,          491520000,  0,         409600000,  4915200000, 1,          16,
        20,         1092266666, 1092266666, 655360000, 1092266666, 546133333,  4915199997, 1,
        20,         20,         0,          0,         536203636,  0,          446836363,  4915199993,
        1,          20,         20,         0,         0,          491520000,  0,          409600000,
        4915200000, 4,          20,         20,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pinWarms()) |w| g.add(growCoexistBytes(c, w, 100_000, 120_000, 98_304));
            g.add(oldBuffersInEvalWindow(c, 50_000, 2048, 98_304));
            g.add(oldBuffersInEvalWindow(c, 50_000, 1, 98_304));
            g.add(attnLayersPerEvalWindow(c, 4));
            g.add(billUplift16ths(c, 1000));
            g.add(billUplift16ths(c, 200_000));
        }
    }.run);
}

test "bill pin: prefillNeededAtChunk" {
    try fixtures.pinConfigs("prefillNeededAtChunk", &.{
        1158641464, 1170118456, 929714176,  1285576504, 1473158464, 1484635456, 1290853696, 1600093504,
        1215575864, 1227052856, 927666176,  1342510904, 1530092864, 1541569856, 1288805696, 1657027904,
        4598979200, 4892344960, 3701379200, 5036667520, 6443059712, 6740603392, 5545459712, 6884925952,
        5838183040, 6131548800, 4148583040, 6275871360, 7712737792, 8010281472, 6023137792, 8154604032,
        1803507840, 1822474880, 1624913280, 1822474880, 2374163840, 2393130880, 2280160640, 2393130880,
        2030576000, 2049543040, 1798528640, 2049543040, 2601232000, 2620199040, 2453776000, 2620199040,
        3712812640, 3731779680, 2726812640, 3731779680, 6033032800, 6051999840, 5047032800, 6051999840,
        5215395200, 5234362240, 3359395200, 5234362240, 7579852160, 7598819200, 5723852160, 7598819200,
        2172301720, 2172301720, 2089683520, 2356826520, 2729646720, 2729646720, 2729646720, 2914171520,
        2203677440, 2203677440, 2121102080, 2388202240, 2760733440, 2760733440, 2760733440, 2945258240,
        3083302360, 3083302360, 3083302360, 3452351960, 5349401560, 5349401560, 5349401560, 5718451160,
        3829642880, 3829642880, 3829642880, 4198692480, 6094567040, 6094567040, 6094567040, 6463616640,
        2979452589, 2979452589, 2824623789, 2979452589, 4023932589, 4023932589, 4023932589, 4023932589,
        2979452589, 2979452589, 2824623789, 2979452589, 4023932589, 4023932589, 4023932589, 4023932589,
        3199727589, 3199727589, 3199727589, 3199727589, 7446460389, 7446460389, 7446460389, 7446460389,
        3199727589, 3199727589, 3199727589, 3199727589, 7446460389, 7446460389, 7446460389, 7446460389,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pinWarms()) |w|
                g.add(prefillNeededAtChunk(c, seq, 4096, b, chunk, w));
        }
    }.run);
}

test "bill pin: defaultRequestBill" {
    try fixtures.pinConfigs("defaultRequestBill", &.{ 546347013, 1625568640, 1037824640, 3974850117 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(defaultRequestBill(c));
        }
    }.run);
}

test "bill: an empty request holds the one row its forward runs, so a config with no default context bills its default request" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    for (fx.all()) |c| {
        const hold = requestHold(c, 0, 0, 2048, getEffectiveContextLength(c), 0);
        try testing.expectEqual(@as(u64, 1), hold.end);
        try testing.expect(defaultRequestBill(c) > 0);
    }
}

test "bill: a decode step's dense KV rebuild prices every key up to its cap, past 2,047 keys too" {
    const kv_heads: u64 = 8;
    const hdim: u64 = 128;
    const at = struct {
        fn decode(keys: u64) u64 {
            return requestPhases(1, 8, kv_heads, kv_heads * hdim * 4, hdim, hdim, 1024, 1024, 8, 1, 1, 0, 0, .{ .uplift_16ths = 16, .decode_keys = keys }, .{}).decode;
        }
    };
    const none = at.decode(0);
    for ([_]u64{ 1, 2047, 2048, 3000, DECODE_REBUILD_KEYS_MAX, 1 << 20 }) |keys| {
        try testing.expectEqual(2 * @as(u64, @min(keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2, at.decode(keys) - none);
    }
}

test "bill: a checkpoint's pooled-bank copy is priced at any row count the max-context search asks, past a c_int too" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    const c = &fx.qwen;
    try testing.expect(c.qsaHistoryBytesPerToken() > 0);
    const ratio: u64 = @max(c.indexer_compress_ratio, 1);
    for ([_]u64{ 4096, 1 << 31, 1 << 32, std.math.maxInt(u32) }) |rows| {
        const want = @as(u64, c.attnCacheLayerCount()) * pooledCacheBytes(c, rows / ratio * c.qsaPooledRowBytes());
        try testing.expectEqual(want, commitQsaCopyBytes(c, rows));
    }
}

test "bill: commitTrimBytesForHold prices MTP head QSA serially with trunk QSA handoff" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cooler_side.forTest(&cfg, true);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.trunk_quant = null;
    cfg.quant_bits = 0;
    try testing.expect(cooler_side.onEngine(&cfg));
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const hold: trunk.Hold = .{ .reserve = 4096, .end = 4096 };
    const blocks: u64 = hold.end / ratio;
    const one_bank = pooledCacheBytes(&cfg, blocks *| cfg.qsaPooledRowBytes());
    try testing.expect(one_bank > 0);
    // Under --mtp-head-kv-quant (kv_bits=8, head_bits=8), the widest KV buffer cut (544 B/tok)
    // is smaller than the trunk QSA pooled-bank handoff (816 B/tok). Because the MTP head's KV
    // and QSA bank shrink and settle BEFORE `handoffHistory`, they never overlap the trunk banks.
    const trunk_only = commitTrimBytesForHold(&cfg, 8, hold, false, 8);
    const with_head = commitTrimBytesForHold(&cfg, 8, hold, true, 8);
    try testing.expectEqual(@as(u64, cfg.attnCacheLayerCount()) * one_bank, trunk_only);
    try testing.expectEqual(trunk_only, with_head);

    // When a trunk has no QSA banks of its own, a QSA MTP head still bills its 1 bank.
    var head_only_cfg = cfg;
    head_only_cfg.indexer_budget = 0;
    try testing.expectEqual(@as(u64, 0), commitQsaCopyBytesFor(&head_only_cfg, hold.end, false));
    try testing.expectEqual(one_bank, commitQsaCopyBytesFor(&head_only_cfg, hold.end, true));

    // Public commitTrimBytes path under --mtp-head-kv-quant + kv8 prices the trunk's attn banks
    // at `mtp_hold.end` (larger than trunk-only only by MTP's speculative rows past end).
    const saved_head = trunk.Trunk.mtp_head_kv_quant_override;
    const saved_kv = launch_state.configured_kv_quant;
    defer {
        trunk.Trunk.mtp_head_kv_quant_override = saved_head;
        launch_state.configured_kv_quant = saved_kv;
    }
    trunk.Trunk.mtp_head_kv_quant_override = true;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const mtp_hold = requestHold(&cfg, 4000, 96, cfg.prefillStartWidth(), getEffectiveContextLength(&cfg), speculativeRowsPastEnd(&cfg, .{ .mtp_on = true }));
    const mtp_one_bank = pooledCacheBytes(&cfg, (mtp_hold.end / ratio) *| cfg.qsaPooledRowBytes());
    try testing.expectEqual(
        @as(u64, cfg.attnCacheLayerCount()) * mtp_one_bank,
        commitTrimBytes(&cfg, 4000, 96, 8, cfg.prefillStartWidth(), .{ .mtp_on = true }),
    );

    // An arch with trunk QSA history (`qsaHistoryBytesPerToken() > 0`) but no MTP head QSA
    // must not bill a phantom head QSA bank even when `head_init` is true.
    if (fixtures.archBuilt("glm5")) {
        var fx = try fixtures.PinFx.init();
        defer fx.deinit();
        var glm = fx.glm;
        cooler_side.forTest(&glm, true);
        try testing.expect(glm.qsaHistoryBytesPerToken() > 0);
        try testing.expectEqual(@as(u64, 0), mtpHeadQsaRingBytes(&glm));
        try testing.expectEqual(
            commitTrimBytesForHold(&glm, 8, hold, false, 8),
            commitTrimBytesForHold(&glm, 8, hold, true, 8),
        );
    }
}

test "bill pin: chooseRequestPrefillChunk and requestPrefillPick" {
    try fixtures.pinConfigs("chooseRequestPrefillChunk", &.{
        4096, 4096, 4096, 2048,
        4096, 4096, 4096, 2048,
        1024, 1024, 1024, 2048,
        4096, 4096, 4096, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        8192, 8192, 8192, 2048,
        8192, 8192, 8192, 2048,
        1024, 1024, 1024, 2048,
        8192, 8192, 8192, 2048,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for ([_]u64{ 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |avail| {
                g.add(chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{}));
                g.add(chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{ .mtp_on = true }));
                g.add(requestPrefillPick(c, seq, 4096, 8, avail, false, .{}));
                g.add(requestPrefillPick(c, seq, 4096, 8, avail, true, .{}));
            };
        }
    }.run);
}

test "bill pin: rungWidth" {
    try fixtures.pinConfigs("rungWidth", &.{
        4096, 4096, 512,
        8192, 4096, 512,
        4096, 4096, 512,
        4096, 4096, 512,
        2048, 4096, 512,
        2048, 4096, 512,
        1024, 4096, 512,
        1024, 4096, 512,
        512,  4096, 512,
        512,  4096, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        1024, 2048, 512,
        1024, 2048, 512,
        512,  2048, 512,
        512,  2048, 512,
        4096, 2048, 512,
        8192, 2048, 512,
        4096, 2048, 512,
        4096, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        1024, 2048, 512,
        1024, 2048, 512,
        512,  2048, 512,
        512,  2048, 512,
        8192, 8192, 512,
        8192, 8192, 512,
        4096, 8192, 512,
        4096, 8192, 512,
        2048, 8192, 512,
        2048, 8192, 512,
        1024, 8192, 512,
        1024, 8192, 512,
        512,  8192, 512,
        512,  8192, 512,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (PREFILL_CHUNK_LADDER) |rung| for ([_]bool{ false, true }) |gated| {
                g.add(rungWidth(c, 100_000, rung, gated));
                g.add(chunkBoundsOf(c).max);
                g.add(chunkBoundsOf(c).min);
            };
        }
    }.run);
}

test "bill pin: prefillChunkCost and the adaptive width" {
    try fixtures.pinConfigs("adaptivePrefillWidth", &.{
        2015830016, 5661433856, 512,  512,  0,          1,           512,  512,
        0,          1,          512,  1024, 0,          0,           2048, 2048,
        0,          0,          512,  1024, 0,          0,           2048, 4096,
        0,          0,          1,    1,    1854066400, 6710243040,  512,  512,
        0,          1,          512,  512,  0,          1,           512,  1024,
        0,          0,          2048, 2048, 0,          0,           512,  1024,
        0,          0,          2048, 4096, 0,          0,           1,    1,
        1705423360, 5489439232, 512,  512,  0,          1,           512,  512,
        0,          1,          512,  1024, 0,          0,           2048, 2048,
        0,          0,          512,  1024, 0,          0,           2048, 4096,
        0,          0,          1,    1,    1657647104, 10467377152, 512,  512,
        0,          1,          512,  512,  0,          1,           512,  1024,
        0,          0,          2048, 2048, 0,          0,           512,  1024,
        0,          0,          2048, 4096, 0,          0,           1,    1,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 4096 }) |width| g.add(prefillChunkCost(c, 8, width, 100_000, .{}));
            for ([_]u64{ fixtures.pin_gib, 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |headroom| for ([_]u32{ 512, 2048 }) |current| {
                var st = mtp_plan.AdaptiveWidthState{};
                g.add(adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(st.supporting);
                g.add(st.ratcheted);
            };
            g.add(adaptivePrefillChunkEnabled(c));
            g.add(perRequestPrefillChunkEnabled(c));
        }
    }.run);
}

test "bill pin: admissionAvailable and prefillHeadroomFrom" {
    var got = fixtures.PinGot{};
    got.add(admissionAvailable(100 * fixtures.pin_gib, 60 * fixtures.pin_gib));
    got.add(admissionAvailable(60 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(prefillHeadroomFrom(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(prefillHeadroomFrom(60 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    try fixtures.pinEq("admissionAvailable", &.{ 42949672960, 0, 41875931136, 0 }, got.slice());
}

test "bill pin: creditedAdmissionBill and its verdict" {
    try fixtures.pinConfigs("creditedAdmissionBill", &.{
        10737418240, 12884901888, 5368709120,  3221225472,  1024,        1,           1,           0,
        2147483648,  12884901888, 10737418240, 5368709120,  3221225472,  1024,        0,           1,
        1,           2147483648,  12884901888, 11811160064, 5368709120,  3221225472,  1024,        0,
        1,           1,           2147483648,  146276352,   10737418240, 12884901888, 5368709120,  3221225472,
        1024,        1,           1,           0,           2147483648,  12884901888, 10737418240, 5368709120,
        3221225472,  1024,        0,           1,           1,           2147483648,  12884901888, 11811160064,
        5368709120,  3221225472,  1024,        0,           1,           1,           2147483648,  0,
        10737418240, 12884901888, 5368709120,  3221225472,  1024,        1,           1,           0,
        2147483648,  12884901888, 10737418240, 5368709120,  3221225472,  1024,        0,           1,
        1,           2147483648,  12884901888, 11811160064, 5368709120,  3221225472,  1024,        0,
        1,           1,           2147483648,  209273344,   10737418240, 12884901888, 0,           0,
        1024,        1,           1,           0,           0,           12884901888, 10737418240, 0,
        0,           1024,        0,           0,           2,           0,           12884901888, 11811160064,
        0,           0,           1024,        0,           0,           2,           0,           0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 10 * fixtures.pin_gib, 12 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 10 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 11 * fixtures.pin_gib } }) |m| {
                const bill = creditedAdmissionBill(c, m[0], m[1], 5 * fixtures.pin_gib, 3 * fixtures.pin_gib, 1024);
                g.add(bill.needed);
                g.add(bill.available);
                g.add(bill.evictable);
                g.add(bill.reclaimable);
                g.add(bill.chunk);
                g.add(bill.fits());
                g.add(bill.fitsAfterEviction());
                g.add(admissionVerdict(bill));
                g.add(pinnedResidentBytes(bill));
            }
            g.add(admissionCommitBytes(c, 5000, 4096, 8, chunkBoundsOf(c).max, .{}));
        }
    }.run);
}

test "bill pin: admissionLogLevel" {
    var got = fixtures.PinGot{};
    for ([_]bool{ false, true }) |first| for ([_]u64{ 5, 9, 10 }) |needed| got.add(admissionLogLevel(needed, 10, first));
    try fixtures.pinEq("admissionLogLevel", &.{ 3, 3, 2, 2, 2, 2 }, got.slice());
}

test "bill pin: the refusal sentences" {
    const a = std.testing.allocator;
    const bill = AdmissionBill{ .needed = 13_664 << 20, .available = 13_374 << 20, .evictable = 7_802 << 20, .reclaimable = 2_000 << 20, .chunk = 512 };
    const plain = try memoryRefusalMessage(a, 5000, 4096, 1200, bill, false);
    defer a.free(plain);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.0 GB is available.\nmax_tokens 1200 fits: lower max_tokens to 1200 or less, shorten the prompt, or free memory (quit other apps or unload another model).", plain);
    var tight = bill;
    tight.reclaimable = 200 << 20;
    tight.smaller_pack = true;
    const cached = try memoryRefusalMessage(a, 5000, 4096, 0, tight, true);
    defer a.free(cached);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.2 GB is available, counting the 0.1 GB the prefix cache can give back.\nThe prompt alone does not fit: shorten it, free memory (quit other apps or unload another model), or use a smaller pack of this model.", cached);
    const fits = try memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024, .asked_max_tokens = 96_000, .fitting_max_tokens = 2000, .smaller_pack = true });
    defer a.free(fits);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available. max_tokens 2000 fits (asked 96000); maximum context: 64000 tokens.\nTo serve it:\n- Lower max_tokens to 2000 or less.\n- Shorten the prompt.\n- Quit other apps or unload another model on the Models page, then retry.\n- Use a smaller pack of this model.", fits);
    const alone = try memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024 });
    defer a.free(alone);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available, and the prompt alone does not fit. Maximum context: 64000 tokens.\nTo serve it:\n- Shorten the prompt so that it and its reply fit in 64000 tokens.\n- Quit other apps or unload another model on the Models page, then retry.", alone);
}

test "a memory refusal names a max_tokens and a maximum context its own request admits, on every served pack's bill" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var named: usize = 0;
    for (fx.all()) |cfg| {
        var c = cfg.*;
        c.expert_layout = .exl3_k4;
        const seq: u64 = 64;
        const asked: u32 = 90_000;
        const needed = prefillNeededAtChunk(&c, seq, asked, 8, 1024, .{});
        const alone = prefillNeededAtChunk(&c, seq, 1, 8, 1024, .{});
        const available = alone + (needed - alone) / 2;
        const r = requestContextRefusal(&c, seq, asked, trunk.KVQuantConfig.affine(8), .{ .needed = needed, .available = available, .chunk = 1024 }, .{}) orelse return error.TestExpectedRefusalFigures;
        errdefer std.debug.print("{s}: max_tokens {d} and maximum context {d} named against {d} MB\n", .{ c.model_type, r.fitting_max_tokens, r.maximum, available >> 20 });
        try std.testing.expect(r.fitting_max_tokens > 0 and r.fitting_max_tokens < asked);
        try std.testing.expect(prefillNeededAtChunk(&c, seq, r.fitting_max_tokens, 8, 1024, .{}) <= available);
        try std.testing.expect(prefillNeededAtChunk(&c, seq, @intCast(r.maximum - seq), 8, 1024, .{}) <= available);
        named += 1;
    }
    try std.testing.expectEqual(fx.all().len, named);
}

test "bill pin: requestContextRefusal" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("requestContextRefusal", &.{
        1,           94096,       100000,      32212254720, 22548578304, 8,    1024,  1,
        94096,       100000,      32212254720, 22548578304, 8,           1024, 1,     94096,
        100000,      32212254720, 22548578304, 8,           1024,        1,    94096, 100000,
        32212254720, 22548578304, 8,           1024,
    }, .{ 7, 7, 7, 7 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .exl3_k4;
            const bill = AdmissionBill{ .needed = 30 * fixtures.pin_gib, .available = 20 * fixtures.pin_gib, .reclaimable = fixtures.pin_gib, .chunk = 1024 };
            const r = requestContextRefusal(&exl3, 90_000, 4096, trunk.KVQuantConfig.affine(8), bill, .{});
            g.add(r != null);
            if (r) |x| {
                g.add(x.requested);
                g.add(x.maximum);
                g.add(x.needed);
                g.add(x.available);
                g.add(x.kv_bits);
                g.add(x.chunk);
            }
        }
    }.run);
}

test "bill pin: the machine-limit arithmetic" {
    var got = fixtures.PinGot{};
    const mb: u64 = 1 << 20;
    got.add(physicalMemoryCeiling(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(physicalMemoryCeiling(100 * fixtures.pin_gib, 90 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(wiredLimitFloor(120_000 * mb, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(wiredLimitFloor(90 * fixtures.pin_gib, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(wiredLimitFloor(null, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add((Ceiling{ .working_set = 100 * fixtures.pin_gib }).planning());
    got.add((Ceiling{ .declared = 110 * fixtures.pin_gib, .working_set = 100 * fixtures.pin_gib }).planning());
    got.add(ssdBudgetAdmits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(ssdBudgetAdmits(95 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(wiredLimitMbForBudget(80 * fixtures.pin_gib, 10 * fixtures.pin_gib));
    got.add(wiredUnplannedBytes(fixtures.pin_gib, 0));
    got.add(wiredUnplannedBytes(fixtures.pin_gib, 900 * mb));
    got.add(gpuFloorFrom(28_960 * mb, 28_280 * mb, 60 * mb));
    got.add(gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, null));
    got.add(gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, 90 * fixtures.pin_gib));
    got.add(cadenceInflightBytes(50));
    got.add(cadenceInflightBytes(1000));
    got.add(mlxDefaultMbPerBuffer(.s));
    got.add(mlxDefaultOpsPerBuffer(.p));
    got.add(mlxPerBufferFromEnv("1000", 50));
    got.add(mlxCacheLimitBytes(128 * fixtures.pin_gib));
    got.add(mlxCacheLimitBytes(16 * fixtures.pin_gib));
    got.add(wireLimitMbFor(100 * fixtures.pin_gib));
    got.add(rowSsdBudgetGb(96 * fixtures.pin_gib, 80));
    got.add(rowSsdBudgetGb(0, 80));
    got.add(effectiveSsmCheckpointStride(256, 32, false, 4 * fixtures.pin_gib));
    got.add(effectiveSsmCheckpointStride(256, 0, true, 4 * fixtures.pin_gib));
    try fixtures.pinEq("machineLimits", &.{
        32212254720, 107374182400, 124755378176, 95563022336, 0,          107374182400, 118111600640, 1,
        0,           92160,        1073741824,   1480589312,  650117120,  32212254720,  96636764160,  0,
        1120665600,  50,           20,           1000,        8589934592, 2147483648,   102400,       96,
        80,          256,          0,
    }, got.slice());
}

test "bill pin: the wire-limit sentences" {
    var buf: [384]u8 = undefined;
    var cmd: [192]u8 = undefined;
    try std.testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=120000 vm.global_user_wire_limit=125829120000 vm.user_wire_limit=125829120000", wireLimitsCommand(&cmd, 120_000));
    const cannot = userWireWarning(&buf, 117 * fixtures.pin_gib, .{ 116 * fixtures.pin_gib, 116 * fixtures.pin_gib }, 0, 128 * fixtures.pin_gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 118.0 GB but vm.global_user_wire_limit is 116.0 GB: prefill will run slower. This Mac cannot wire that much: use a lower --memory-budget-gb", cannot);
    const raise = userWireWarning(&buf, 100 * fixtures.pin_gib, .{ 96 * fixtures.pin_gib, 96 * fixtures.pin_gib }, 0, 128 * fixtures.pin_gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 101.0 GB but vm.global_user_wire_limit is 96.0 GB: prefill will run slower. Raise it: sudo sysctl iogpu.wired_limit_mb=103500 vm.global_user_wire_limit=108527616000 vm.user_wire_limit=108527616000 (resets at reboot)", raise);
    try std.testing.expect(userWireWarning(&buf, 10 * fixtures.pin_gib, .{ 116 * fixtures.pin_gib, 116 * fixtures.pin_gib }, 0, 128 * fixtures.pin_gib) == null);
}

test "bill pin: the streamed-load fit" {
    try fixtures.pinConfigs("expertStreaming", &.{
        65536,      1006731264, 4679639040, 3154214912, 1,          0,          65536,      978283392,
        5371112800, 3125767040, 1,          0,          65536,      585941504,  5012268760, 2733425152,
        1,          0,          65536,      64630784,   6293757765, 2212114432, 1,          0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var s = c.*;
            s.expert_streaming = true;
            s.expert_cache_bytes = 10 * fixtures.pin_gib;
            s.expert_bounce_bytes = fixtures.pin_gib;
            s.expert_workspace_bytes = fixtures.pin_gib;
            s.expert_vision_encode_bytes = 2 * fixtures.pin_gib;
            g.add(expertStreamingPlannedSeq(&s));
            g.add(expertStreamingPlannedKvBytes(&s));
            g.add(expertStreamingServingBytes(&s));
            g.add(expertStreamingBesideBudgetBytes(&s));
            g.add(expertStreamingConfigFits(&s, 100 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
            g.add(expertStreamingConfigFits(&s, 20 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
        }
    }.run);
}

test "bill pin: expertStreamingLoadFits" {
    var got = fixtures.PinGot{};
    got.add(expertStreamingLoadFits(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    got.add(expertStreamingLoadFits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    try fixtures.pinEq("expertStreamingLoadFits", &.{ 1, 0 }, got.slice());
}

test "bill pin: the SSD ask and tier" {
    try fixtures.pinConfigs("diskAsk", &.{
        21474836480, 0, 0,           1, 21474836480, 0, 21474836480, 0,
        0,           1, 21474836480, 0, 21474836480, 0, 0,           1,
        21474836480, 0, 21474836480, 0, 0,           1, 21474836480, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const ask = diskAsk();
            g.add(ask.bytes);
            g.add(ask.explicit());
            g.add(ask.source == .model_settings);
            g.add(diskTierOn(c));
            g.add(diskBytesFor(c));
            g.add(resolvedPrefixCacheMem());
        }
    }.run);
}

test "getEffectiveContextLength returns the PINNED value, not a fresh memory reading" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0; // auto

    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 131072;
    config.num_attention_heads = 8;
    config.num_hidden_layers = 42;
    config.num_key_value_heads = 2;
    config.head_dim = 256;

    // Once pinned, the advertised context must NOT move — clients budget
    // against it, and a fresh memory reading drifts with system load.
    config.pinned_context = 12345;
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));

    // ...but an explicit --ctx-size still wins.
    launch_state.server_config.max_context_size = 4096;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "getEffectiveContextLength uses ctx_size override" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;

    launch_state.server_config.max_context_size = 4096;
    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 32768;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "a takeover's warm credit is the capacity it writes in place, up to the reservation, and a share's is none" {
    const t = std.testing;
    // The taken buffers hold the last turn's reservation past the rows this prompt shares: none of it is asked again.
    const taken = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 3_840), taken.creditedRows(4_096));
    // A reservation inside the buffers is the whole credit.
    try t.expectEqual(@as(u64, 3_500), taken.creditedRows(3_500));
    const shared = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = false };
    try t.expectEqual(@as(u64, 0), shared.creditedRows(4_096));
    const cold = WarmPrefix{ .matched_tokens = 0, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 0), cold.creditedRows(4_096));
}

test "a warm restore whose buffers hold the prompt but not the reservation bills one window of old rows" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // seq <= C < R: the prefill grows each KV layer to R before it writes, one eval at a time
    // (`KVCache.growToReservation`), so only one window's C-row buffers are alive beside the new.
    const t = std.testing;
    const saved_disk = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved_disk;
    launch_state.prefix_cache_disk_bytes = 0;
    var q4 = fixtures.qwen4RequestTestConfig();
    q4.pinned_context = 1 << 20;
    const mimo = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 130_000;
    const matched: u64 = 125_000;
    const capacity: u64 = 131_072;
    const chunk: u64 = 2048;
    for ([_]*const model_mod.ModelConfig{ &q4, &mimo }) |cfg| {
        const kv = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
        const reserved = cacheCapacityTokens(cfg, seq, 32_000, chunk, getEffectiveContextLength(cfg), 0, kv_bits);
        try t.expect(seq <= capacity and capacity < reserved);
        const window = capacity * kv / cfg.kvPerTokenLayerCount() * attnLayersPerEvalWindow(cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
        try t.expect(window > 0 and window < capacity * kv);
        for ([_]bool{ true, false }) |donate| {
            const warm = WarmPrefix{ .matched_tokens = matched, .capacity_tokens = capacity, .will_donate = donate };
            const terms = prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, warm);
            const kv_bill = seq * kv + terms.reserved_kv_bytes + terms.grow_coexist_bytes - terms.shared_resident_bytes;
            // A donated grow frees each old buffer after its window; a share's stay with the entry.
            const peak = if (donate) reserved * kv - capacity * kv + window else reserved * kv;
            try t.expect(kv_bill >= peak);
            try t.expectEqual(if (donate) window else 0, terms.grow_coexist_bytes);
        }
        // Nothing grows for a restore that already holds the reservation.
        const roomy = prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = reserved, .will_donate = true });
        try t.expectEqual(@as(u64, 0), roomy.grow_coexist_bytes);
    }
}

test "bill pin: the manual context and the KV scheme" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    try fixtures.pinConfigs("manualContext", &.{
        0,  8,      8, 1,      262144, 0, 8,      8,
        1,  262144, 0, 8,      8,      1, 262144, 0,
        16, 0,      0, 262144,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(manualContext(c));
            g.add(defaultKvBits(c));
            const kv = kvCacheFor(c);
            g.add(kv.config.bits);
            g.add(kv.config.scheme);
            g.add(getEffectiveContextLength(c));
        }
    }.run);
}

/// FP8 experts compute from bf16 copies of a layer's routed slots (`glm5_stream.fp8Routed`): at most
/// every expert, plus the gathered codes when the routed slots of a cache slab are not contiguous.
pub fn fp8ExpertScratchBytes(layout: expert_stream_mod.quant.Layout, geometry: expert_stream_mod.Geometry) u64 {
    if (layout != .fp8_individual) return 0;
    const codes = 3 *| @as(u64, geometry.hidden) *| geometry.intermediate;
    return @as(u64, geometry.experts) *| codes *| (2 + 1);
}

/// The expert fill peak a streamed load and its requests bill. Flash-Next's streamed prefill peaked no higher than
/// its resident one, the union workspace and bounce already inside the budget (engine-expert-streaming.md#budget).
/// DeepSeek fills preallocated slabs in place: its fill stages nothing beyond the workspace and bounce the budget holds.
pub fn billedFillPeakBytes(config: *const model_mod.ModelConfig, prefill_peak_bytes: u64) u64 {
    return if (config.longCtxGated() or arch_config.fact(config, "fills_slabs_in_place")) 0 else prefill_peak_bytes;
}

/// What a streamed load holds beside its cache and bounce buffers while it fills. A request bill never carries the
/// workspace: it is allocated at boot and already counted in the active memory a request reads.
pub fn loadStagingBytes(config: *const model_mod.ModelConfig, billed_fill_peak_bytes: u64, workspace_bytes: u64) u64 {
    return billed_fill_peak_bytes +| (if (arch_config.fact(config, "fills_slabs_in_place")) workspace_bytes else 0) +| config.expertPoolBytes();
}

/// The 2-bit lm_head copy a MiMo source trunk keeps, resident or streamed: the heads draft on it
/// and a greedy readout shortlists on it.
pub fn coarseHeadBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("coarseHead", u64, config, .{}) orelse 0;
}

/// The post-load residency bill the eviction gate reserves, in bytes: the
/// weights plus 10% headroom for KV / vision / drafter overhead.
pub fn gateEstimateBytes(bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    const base: u64 = if (bytes_on_disk) |b|
        b
    else
        @as(u64, num_hidden_layers) * @as(u64, hidden_size) * 4 * 4;
    return base + base / 10;
}

/// A boot `--model` entry carries no discovery `bytes_on_disk`, so the measured shard sum is
/// the answer before the layers x hidden guess (which read 1966080 for a ~64 GiB pack).
pub fn residentWeightBytes(billed: ?u64, bytes_on_disk: ?u64, measured_disk: u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    if (billed) |b| return b;
    if (bytes_on_disk) |b| return b;
    if (measured_disk > 0) return measured_disk;
    return @as(u64, num_hidden_layers) * @as(u64, hidden_size) * 4 * 4;
}

pub fn expertStreamingGateBytes(resident_bytes: u64, cache_bytes: u64, fill_peak_bytes: u64, bounce_bytes: u64) u64 {
    return resident_bytes +| cache_bytes +| fill_peak_bytes +| bounce_bytes;
}

/// The draft head's coarse lm_head copy: built only with MTP on, from an affine head (a trellis head has no packed rows to shrink).
/// On a Cooler load each of its three buffers (packed rows, scales, biases) is billed at the size class the engine's pool
/// takes for it: the Qwen STQ 2.75 cut's 227 MiB of rows take 232.
pub fn rerankCoarseBill(split: model_mod.ResidentSplit, config: *const model_mod.ModelConfig, mtp_on: bool, coarse_bits: u32) u64 {
    if (!mtp_on or split.mtp == 0 or coarse_bits == 0 or split.stq_head) return 0;
    if (!@import("cooler_side.zig").onEngine(config))
        return mtp_mod.rerankCoarseBytes(@intCast(config.vocab_size), @intCast(config.hidden_size), coarse_bits);
    const rows: u64 = config.vocab_size;
    const hidden: u64 = config.hidden_size;
    const pool_class = @import("tensor/pool_class.zig");
    return pool_class.poolBytes(rows * hidden * coarse_bits / 8) + 2 * pool_class.poolBytes(rows * (hidden / 64) * 2);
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

pub fn sushiAvailable(host_avail: u64, proc_avail: u64, gpu_limit: u64, active: u64, wired_floor: ?u64) SushiAvailable {
    // A reading of 0 is a query that failed; a bound less the active buffers is read, down to 0.
    const free: ?u64 = if (proc_avail > 0) proc_avail else if (host_avail > 0) host_avail else null;
    const gpu: ?u64 = if (gpu_limit > 0) gpu_limit -| active else null;
    const declared: ?u64 = if (wired_floor) |f| f -| active else null;
    var bytes: ?u64 = null;
    for ([_]?u64{ free, gpu, declared }) |b| if (b) |v| {
        bytes = @min(v, bytes orelse v);
    };
    return .{ .bytes = bytes, .free = free, .gpu = gpu, .declared = declared };
}

/// The unit of every memory figure in one refusal text and its log line: GB (2^30 bytes) with one decimal, or whole MB
/// (2^20) when the text's largest figure is under 1 GB.
pub const MemUnit = enum {
    mb,
    gb,

    pub fn of(largest: u64) MemUnit {
        return if (largest < 1 << 30) .mb else .gb;
    }

    fn count(unit: MemUnit, bytes: u64, up: bool) u64 {
        return switch (unit) {
            .mb => if (up) std.math.divCeil(u64, bytes, 1 << 20) catch unreachable else bytes >> 20,
            .gb => (bytes *| 10 +| (if (up) @as(u64, (1 << 30) - 1) else 0)) >> 30,
        };
    }
};

/// A memory figure as a refusal prints it (`{f}`): a need rounded up, what is available rounded down, and a shortfall
/// that is their printed difference, so a refusal never shows its need equal to what is available, nor arithmetic
/// that does not add up.
pub const Mem = struct {
    units: u64,
    unit: MemUnit,

    /// The unit of a text whose largest figures are `a` and `b`.
    pub fn unitOf(a: u64, b: u64) MemUnit {
        return MemUnit.of(@max(a, b));
    }

    pub fn need(bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(bytes, true), .unit = unit };
    }

    pub fn have(bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(bytes, false), .unit = unit };
    }

    pub fn short(need_bytes: u64, have_bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(need_bytes, true) -| unit.count(have_bytes, false), .unit = unit };
    }

    pub fn format(self: Mem, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self.unit) {
            .mb => try w.print("{d} MB", .{self.units}),
            .gb => try w.print("{d}.{d} GB", .{ self.units / 10, self.units % 10 }),
        }
    }
};

pub fn sushiAvailableLine(buf: []u8, a: SushiAvailable, wired_limit_mb: u64) []const u8 {
    const bytes = a.bytes orelse return "no memory figure could be read: the check admits the load";
    const u = Mem.unitOf(bytes, @max(a.free orelse 0, a.gpuAllows() orelse 0));
    const free: FreeRam = .{ .free = a.free, .unit = u };
    return (switch (a.bound()) {
        .free_ram => if (a.gpuAllows()) |gpu|
            std.fmt.bufPrint(buf, "bound by free RAM, {f}; the GPU memory limit allows {f}", .{ Mem.have(bytes, u), Mem.have(gpu, u) })
        else
            std.fmt.bufPrint(buf, "bound by free RAM, {f}", .{Mem.have(bytes, u)}),
        .wired_limit => std.fmt.bufPrint(buf, "bound by the GPU memory limit (iogpu.wired_limit_mb = {d} MB): {f} beside what is already loaded; {f}", .{ wired_limit_mb, Mem.have(bytes, u), free }),
        .gpu_limit => std.fmt.bufPrint(buf, "bound by the GPU memory limit (macOS's default): {f} beside what is already loaded; {f}", .{ Mem.have(bytes, u), free }),
    }) catch "bound by free RAM or the GPU memory limit";
}

const FreeRam = struct {
    free: ?u64,
    unit: MemUnit,
    pub fn format(self: FreeRam, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.free) |f| return w.print("{f} of RAM free", .{Mem.have(f, self.unit)});
        return w.writeAll("free RAM unread");
    }
};

pub const LoadMemoryRefusal = struct {
    needed: u64,
    avail: SushiAvailable,
    /// `iogpu.wired_limit_mb` as set (0: macOS's default).
    wired_limit_mb: u64 = 0,
    /// What a raised `iogpu.wired_limit_mb` holds beside the load: the buffers already active (none for the budget
    /// check) and the unplanned margin. No default: a limit named without it is refused by the check it names.
    wired_beside: u64,
    total_ram: u64 = 0,
    knob: Knob = .none,
    check: Check = .preflight,
    /// A resident load of a pack that can stream its experts: the largest `--memory-budget-gb` (in tenths of GiB) that fits (0: none does).
    stream_fits_tenths: u32 = 0,
    /// Legacy whole-GiB streaming suggestion for direct test callers; superseded by `stream_fits_tenths` when nonzero.
    stream_fits_gb: u64 = 0,
    /// Whether a published pack of this model is smaller (`packs.smallerPack`); unknown for a pack it does not list.
    smaller_pack: SmallerPack = .unknown,

    pub const SmallerPack = enum { unknown, none, exists };

    /// The check that refused: the preflight (which `--skip-mem-preflight` skips), the streamed load's fit under its
    /// ceiling, or the ssd budget with its planned KV against the GPU limit as a whole (no RAM term, nothing beside).
    pub const Check = enum { preflight, fit, budget };

    /// `from_flag`: the launch flag set the value, so it outranks the model's setting and only a restart changes it.
    pub const Knob = union(enum) {
        none,
        /// The requested context and the largest that fits (0: none does).
        ctx_size: struct { requested: u64, fits: u32, from_flag: bool = false },
        /// The total memory budget in tenths of GiB and the largest the planner fits (0: none does).
        memory_budget: struct { tenths: u32, fits_tenths: u32, from_flag: bool = false },
        /// The legacy weights-only ssd budget in GiB and the largest the planner fits (0: none does).
        ssd_budget: struct { gb: u64, fits_gb: u64, from_flag: bool = false },
    };

    /// The `iogpu.wired_limit_mb` that holds the load, or null when this Mac cannot wire that much.
    pub fn wiredLimitThatFits(self: LoadMemoryRefusal) ?u64 {
        return wiredLimitMbThatFits(self.needed, self.wired_beside, self.total_ram);
    }
};

/// The text a refused load shows in the log, the HTTP answer and the web UI: a headline, the numbers, then the actions
/// that fit the bound, most effective first, and the override last.
pub fn loadMemoryRefusalText(buf: []u8, r: LoadMemoryRefusal) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeLoadMemoryRefusal(&w, r) catch return "Not enough memory to load this model. The server log has the figures.";
    return std.mem.trimEnd(u8, w.buffered(), "\n");
}

fn writeLoadMemoryRefusal(w: *std.Io.Writer, r: LoadMemoryRefusal) std.Io.Writer.Error!void {
    const a = r.avail;
    const ram_short = if (a.free) |f| r.needed -| f else 0;
    const gpu_room = a.gpuAllows();
    const gpu_short = if (gpu_room) |g| r.needed -| g else 0;
    const u = Mem.unitOf(r.needed, @max(a.bytes orelse 0, @max(a.free orelse 0, gpu_room orelse 0)));
    // Past what this Mac can ever give the GPU, freeing RAM cannot load it.
    const ram_helps = gpu_short == 0 or r.wiredLimitThatFits() != null;
    const need = Mem.need(r.needed, u);
    try w.print("Not enough memory to load this model.\n", .{});
    switch (a.bound()) {
        .free_ram => {
            try w.print("It needs {f}, and only {f} of RAM is free right now (other apps and the system hold the rest)", .{ need, Mem.have(a.bytes.?, u) });
            if (gpu_room) |gpu| {
                if (gpu_short > 0)
                    try w.print("; your GPU memory limit allows only {f}, about {f} short as well", .{ Mem.have(gpu, u), Mem.short(r.needed, gpu, u) })
                else
                    try w.print("; your GPU memory limit would allow {f}", .{Mem.have(gpu, u)});
            }
            if (ram_helps) try w.print(". Free about {f} more.\n", .{Mem.short(r.needed, a.bytes.?, u)}) else try w.print(".\n", .{});
        },
        .wired_limit, .gpu_limit => {
            try w.print("It needs {f}", .{need});
            if (r.check == .budget) try w.print(" for SSD streaming and the context it plans", .{});
            try w.print(", and the GPU memory limit (", .{});
            if (r.wired_limit_mb > 0) try w.print("iogpu.wired_limit_mb = {d} MB", .{r.wired_limit_mb}) else try w.print("macOS's default", .{});
            if (r.total_ram > 0 and r.wired_limit_mb << 20 > r.total_ram) try w.print(", capped at the {f} of RAM", .{Mem.have(r.total_ram, u)});
            if (r.check != .budget)
                try w.print(") leaves {f} beside what is already loaded", .{Mem.have(a.bytes.?, u)})
            else if (r.wired_limit_mb > 0)
                try w.print(") leaves {f} once {f} stays unplanned under it", .{ Mem.have(a.bytes.?, u), Mem.need(r.wired_beside, u) })
            else
                try w.print(") is {f}", .{Mem.have(a.bytes.?, u)});
            try w.print(": about {f} short.", .{Mem.short(r.needed, a.bytes.?, u)});
            if (a.free) |f| {
                try w.print(" {f} of RAM is free", .{Mem.have(f, u)});
                if (ram_short > 0) try w.print(", about {f} short as well", .{Mem.short(r.needed, f, u)});
                try w.print(".", .{});
            } else if (r.check == .preflight) try w.print(" The free RAM could not be read.", .{});
            try w.print("\n", .{});
        },
    }
    try w.print("To load it:\n", .{});
    if (r.stream_fits_tenths > 0) {
        var fits_buf: [16]u8 = undefined;
        try w.print("- Stream its experts from the SSD: set Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} or less: much less memory, slower decode.\n", .{formatTenthsGb(&fits_buf, r.stream_fits_tenths)});
    } else if (r.stream_fits_gb > 0) {
        try w.print("- Stream its experts from the SSD: set Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to {d} or less: much less memory, slower decode.\n", .{r.stream_fits_gb});
    }
    const free_short = if (a.free) |f| Mem.short(r.needed, f, u) else Mem.short(0, 0, u);
    // What this text lists after the GPU action, which may point to it.
    const knob_fits = switch (r.knob) {
        .none => false,
        .ctx_size => |c| c.fits > 0,
        .memory_budget => |b| b.fits_tenths > 0,
        .ssd_budget => |b| b.fits_gb > 0,
    };
    const later = knob_fits or r.smaller_pack == .exists or r.check == .preflight;
    if (a.bound() == .free_ram) {
        if (ram_helps) try writeRamAction(w, free_short);
        if (gpu_short > 0) try writeGpuAction(w, r, later);
    } else {
        try writeGpuAction(w, r, later or (ram_short > 0 and ram_helps));
        if (ram_short > 0 and ram_helps) try writeRamAction(w, free_short);
    }
    switch (r.knob) {
        .none => {},
        .ctx_size => |c| if (c.fits > 0) {
            if (c.from_flag)
                try w.print("- Restart sushi with --ctx-size {d} or less (it is {d}; the flag outranks Context length in Settings).\n", .{ c.fits, c.requested })
            else
                try w.print("- Lower Context length in this model's settings (--ctx-size) to {d} or less (it is {d}).\n", .{ c.fits, c.requested });
        },
        .memory_budget => |b| if (b.fits_tenths > 0) {
            var fits_buf: [16]u8 = undefined;
            var asked_buf: [16]u8 = undefined;
            const fits_s = formatTenthsGb(&fits_buf, b.fits_tenths);
            const asked_s = formatTenthsGb(&asked_buf, b.tenths);
            if (b.from_flag)
                try w.print("- Restart sushi with --memory-budget-gb {s} (it is {s}; the flag outranks Memory budget (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s })
            else
                try w.print("- Lower Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s });
        },
        .ssd_budget => |b| if (b.fits_gb > 0) {
            if (b.from_flag)
                try w.print("- Restart sushi with --ssd-budget-gb {d} (it is {d}; the flag outranks Memory for SSD streaming (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ b.fits_gb, b.gb })
            else
                try w.print("- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to {d} (it is {d}): a smaller expert cache, slower decode.\n", .{ b.fits_gb, b.gb });
        },
    }
    // A pack the build does not list may have no smaller one: offered only where the build lists one.
    if (r.smaller_pack == .exists) try w.print("- Use a smaller pack of this model.\n", .{});
    if (r.check != .preflight) return;
    try w.print("- Last resort: --skip-mem-preflight (or \"Skip the memory check before loading\" in Settings) skips this check; the load can then fail later or stall the Mac.", .{});
}

fn writeRamAction(w: *std.Io.Writer, short: Mem) std.Io.Writer.Error!void {
    try w.print("- Quit other apps or unload another model to free about {f}, then retry: the check reads free memory when the load starts, so a retry sees what you freed.\n", .{short});
}

/// `later`: the text lists another option after this one.
fn writeGpuAction(w: *std.Io.Writer, r: LoadMemoryRefusal, later: bool) std.Io.Writer.Error!void {
    const mb = r.wiredLimitThatFits() orelse
        return w.print("- This Mac cannot give the GPU enough memory for it, even with a raised limit{s}.\n", .{if (later) ": use one of the options below" else ""});
    var cmd: [192]u8 = undefined;
    try w.print("- Raise the GPU memory limit in Terminal: {s} (it resets at reboot), then restart sushi: the limit is read when sushi starts.\n", .{wireLimitsCommand(&cmd, mb)});
}

/// The `[preflight]` line's figures: the weights, a streamed load's expert cache, and the warmup and context beside them,
/// adding up to `needed`.
pub fn preflightLine(buf: []u8, config: *const model_mod.ModelConfig, weights: u64, needed: u64, avail_line: []const u8) []const u8 {
    const u = MemUnit.of(needed);
    const cache: u64 = if (config.expert_streaming) config.expert_cache_bytes else 0;
    const total = Mem.need(needed, u);
    const w = Mem.need(weights, u);
    const c = Mem.need(cache, u);
    // The last term is the printed difference, so the line adds up.
    const rest: Mem = .{ .units = total.units -| w.units -| c.units, .unit = u };
    return (if (cache > 0)
        std.fmt.bufPrint(buf, "weights {f}, expert cache {f}, warmup and context {f}: needs {f} ({s})", .{ w, c, rest, total, avail_line })
    else
        std.fmt.bufPrint(buf, "weights {f}, warmup and context {f}: needs {f} ({s})", .{ w, rest, total, avail_line })) catch avail_line;
}

/// The resident-model budget's refusal (`--max-resident-mem`, no loaded model can be evicted): `needed` for this load,
/// `cap` the budget and `held` what the loaded models in use hold.
pub fn residentBudgetRefusalText(buf: []u8, needed: u64, cap: u64, held: u64, models: usize) []const u8 {
    const u = Mem.unitOf(needed, cap);
    return std.fmt.bufPrint(buf, "Not enough memory to load this model: it needs {f}, and the resident-model budget (--max-resident-mem, {f}) has {f} left beside the {d} loaded model(s), each in use.\n" ++
        "To load it:\n- Unload a model on the Models page (or with Unload in Sushibar), then retry.\n" ++
        "- Restart sushi with a larger --max-resident-mem <size>, or 0 for none (a launch flag; Settings has none).", .{ Mem.need(needed, u), Mem.have(cap, u), Mem.have(cap -| held, u), models }) catch
        "Not enough memory to load this model: it would pass the resident-model budget (--max-resident-mem).";
}

/// The smallest ssd budget that plans: its GiB and what its plan holds beside the expert cache.
pub const BudgetFloor = struct { gb: u64, held: u64 };

/// The smallest `--ssd-budget-gb` above `asked_gb`, up to the 512 `parseSsdBudgetGb` takes, whose plan the planner makes
/// (`heldAt(bytes)` is what it holds beside its cache, null when it refuses that budget); null when none up to 512 does.
pub fn smallestBudgetGb(asked_gb: u64, planner: anytype) ?BudgetFloor {
    const active = if (comptime @hasDecl(@TypeOf(planner), "prepared")) planner.prepared() else planner;
    const top: u64 = 512;
    if (asked_gb >= top or active.heldAt(top << 30) == null) return null;
    var lo = asked_gb;
    var hi = top;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (active.heldAt(mid << 30) == null) lo = mid else hi = mid;
    }
    return .{ .gb = hi, .held = active.heldAt(hi << 30).? };
}

/// Who set a streamed load's ssd budget: `--ssd-budget-gb` (which outranks the model's setting), the setting, or
/// the RAM default the GPU memory limit leaves room for.
pub const BudgetSource = enum { flag, setting, ram_default };

/// The refusal of an ssd budget below what a streamed pack holds beside two cache slots per layer.
/// `smaller`: a published pack of the model is smaller (`packs.smallerPack`).
pub fn ssdBudgetBelowText(buf: []u8, asked_gb: u64, floor: ?BudgetFloor, source: BudgetSource, smaller: bool) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeSsdBudgetBelow(&w, asked_gb, floor, source, smaller) catch return "This model's SSD streaming memory is too small to load it.";
    return w.buffered();
}

fn writeSsdBudgetBelow(w: *std.Io.Writer, asked_gb: u64, floor: ?BudgetFloor, source: BudgetSource, smaller: bool) std.Io.Writer.Error!void {
    try w.print("This model's SSD streaming memory is too small to load it.\n", .{});
    switch (source) {
        .flag => try w.print("--ssd-budget-gb (which outranks Memory for SSD streaming (GiB) in Settings) is {d}", .{asked_gb}),
        .setting => try w.print("Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is {d}", .{asked_gb}),
        .ram_default => try w.print("Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is unset; the GPU memory limit leaves room for a default of {d}", .{asked_gb}),
    }
    const f = floor orelse return w.print(", and no setting up to 512 holds this pack beside its expert cache{s}.", .{if (smaller) ": use a smaller pack" else ""});
    try w.print(", and this pack holds {f} beside its expert cache, which needs room for two experts per layer. ", .{Mem.need(f.held, MemUnit.of(f.held))});
    switch (source) {
        .flag => try w.print("Restart sushi with --ssd-budget-gb {d} or more.", .{f.gb}),
        .setting => try w.print("Set it to {d} or more.", .{f.gb}),
        .ram_default => try w.print("Free GPU memory (quit other apps or unload another model) and set it to {d} or more{s}.", .{ f.gb, if (smaller) ", or use a smaller pack" else "" }),
    }
}

/// Minimum total RAM budget floor and breakdown for `--memory-budget-gb` refusals.
pub const MemoryBudgetFloor = struct {
    min_tenths: u32,
    total_need_bytes: u64,
    weights_and_scratch_bytes: u64,
    cache_floor_bytes: u64,
    serving_bytes: u64,
};

/// Refusal text for a `--memory-budget-gb` / `memory_budget_gb` budget below the minimum total RAM requirement
/// (resident weights + streaming scratch + 2-slot cache floor + serving/KV/arena).
pub fn memoryBudgetBelowText(buf: []u8, asked_tenths: u32, floor: ?MemoryBudgetFloor, source: BudgetSource, smaller: bool) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeMemoryBudgetBelow(&w, asked_tenths, floor, source, smaller) catch return "This model's memory budget is too small to load it.";
    return w.buffered();
}

fn writeMemoryBudgetBelow(w: *std.Io.Writer, asked_tenths: u32, floor: ?MemoryBudgetFloor, source: BudgetSource, smaller: bool) std.Io.Writer.Error!void {
    var asked_buf: [16]u8 = undefined;
    const asked_s = formatTenthsGb(&asked_buf, asked_tenths);
    try w.print("This model's memory budget is too small to load it.\n", .{});
    switch (source) {
        .flag => try w.print("--memory-budget-gb (which outranks Memory budget (GiB) in Settings) is {s}", .{asked_s}),
        .setting => try w.print("Memory budget (GiB) in this model's settings (--memory-budget-gb) is {s}", .{asked_s}),
        .ram_default => try w.print("Memory budget (GiB) in this model's settings (--memory-budget-gb) is unset; available memory leaves {s}", .{asked_s}),
    }
    const f = floor orelse return w.print(", and no setting up to 512.0 holds this pack beside its expert cache and serving{s}.", .{if (smaller) ": use a smaller pack" else ""});
    if (f.min_tenths > memory_budget_max_tenths) {
        return w.print(", and no setting up to 512.0 holds this pack beside its expert cache and serving{s}.", .{if (smaller) ": use a smaller pack" else ""});
    }
    const u = MemUnit.of(f.total_need_bytes);
    var min_buf: [16]u8 = undefined;
    const min_s = formatTenthsGbDecimal(&min_buf, f.min_tenths);
    try w.print(", and the minimum load needs {f} (weights and scratch {f}, expert cache floor {f}, serving/KV/arena {f}). ", .{
        Mem.need(f.total_need_bytes, u),
        Mem.need(f.weights_and_scratch_bytes, u),
        Mem.need(f.cache_floor_bytes, u),
        Mem.need(f.serving_bytes, u),
    });
    switch (source) {
        .flag => try w.print("Restart sushi with --memory-budget-gb {s} or more.", .{min_s}),
        .setting => try w.print("Set Memory budget (GiB) (--memory-budget-gb) to {s} or more.", .{min_s}),
        .ram_default => try w.print("Free GPU memory (quit other apps or unload another model) and set --memory-budget-gb {s} or more{s}.", .{ min_s, if (smaller) ", or use a smaller pack" else "" }),
    }
}

/// PURE: the largest whole-GiB ssd budget below `budget` whose streamed load fits `avail`, priced by the load's own
/// planner (`planner.needAt(budget_bytes)`, null where it refuses the budget); 0 when none does. Past the planner's
/// smallest budget the need only grows with the budget, so the search halves.
pub fn streamedBudgetThatFits(budget: u64, avail: u64, planner: anytype) u64 {
    const active = if (comptime @hasDecl(@TypeOf(planner), "prepared")) planner.prepared() else planner;
    var lo: u64 = 0;
    var hi: u64 = budget >> 30;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const need = active.needAt(mid << 30);
        if (need == null or need.? <= avail) lo = mid else hi = mid;
    }
    if (lo == 0 or active.needAt(lo << 30) == null) return 0;
    return lo;
}

pub fn effectiveSushiAvailableBytes(host_avail: u64, proc_avail: u64, gpu_limit: u64, active: u64, wired_floor: ?u64) ?u64 {
    return sushiAvailable(host_avail, proc_avail, gpu_limit, active, wired_floor).bytes;
}

/// What a load's warmup allocates above its billed weights: the measured peak over the billed bytes at
/// each architecture's worst setting, rounded up (engine-memory-admission.md#load-warmup).
pub fn loadWarmupBytes(config: *const model_mod.ModelConfig, mtp_on: bool) u64 {
    const gib: u64 = 1 << 30;
    if (archHook("loadWarmup", u64, config, .{mtp_on})) |bytes| return bytes;
    // Flash-Next: reading the MTP head peaks about a GiB above its resident bytes, and quantizing the
    // drafter holds its dense linears beside the quantized ones until the load ends.
    return gib / 8 +| (if (mtp_on) gib * 9 / 8 else 0) +| config.dflash.load_transient_bytes;
}

/// What a load's served warm needs free past what the load holds: its dearest forward as it runs, lending no pool
/// (`warmFloorChunkBytes`). The resident and the streamed
/// requirement read it, and through them the cold-load gate (`residentColdLoadBillBytes`) and a refusal.
pub fn warmNeedBytes(config: *const model_mod.ModelConfig) u64 {
    if (ledgerRequestBeforeLoad(config, warmReach(config, chunkBeforeLoad(config)))) |bill| return if (cooler_side.onEngine(config)) bill else 0;
    const floor: u64 = PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];
    const request = if (cooler_side.onEngine(config)) warmRequestBill(config, defaultKvBits(config), floor, mtpHeadDefaultOn(config) or config.drafterOn()) else 0;
    return @max(warmFloorChunkBytes(config), request);
}

/// The reply of the served warm's longest request (`cooler_warm.warmServed`).
pub const WARM_REPLY_TOKENS: u32 = 96;

/// The tokens the served warm's longest request reaches at `chunk`-row chunks: its prompt and its reply.
fn warmReach(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    return warmLongestPrompt(config, chunk) +| WARM_REPLY_TOKENS;
}

/// The bill the served warm's longest request is held to at `chunk`-row chunks, its drafter's round with it when
/// `mtp_on`: the whole request, its storage and its dearest phase, lending no decoder pool. An arch on the ledger holds it
/// to its closed-form terms at the request's reach (`ledgerTermsAt`): its forwards run on its plans and in its region.
pub fn warmRequestBill(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    const longest = warmLongestPrompt(config, chunk);
    if (ledgerTermsAt(config, kv_bits, chunk)) |t| return t.at(warmReach(config, chunk));
    // A load's preflight runs before its auto context is pinned: the warm's request is billed as the context it fills.
    var probe = config.*;
    if (manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = @intCast(longest + WARM_REPLY_TOKENS);
    return prefillNeededAtChunkUnlent(&probe, longest, WARM_REPLY_TOKENS, kv_bits, chunk, .{ .mtp_on = mtp_on });
}

/// A streamed load holds the cache, the whole-layer fill union and the bounce buffers beside the resident trunk; then its
/// served warm needs `warm_need_bytes` (`warmNeedBytes`) free.
pub fn streamedLoadRequirementBytes(resident_bytes: u64, cache_bytes: u64, fill_peak_bytes: u64, bounce_bytes: u64, warm_need_bytes: u64) u64 {
    return expertStreamingGateBytes(resident_bytes, cache_bytes, fill_peak_bytes, bounce_bytes) +| warm_need_bytes;
}

/// Free memory a load demands: its billed weights, then the larger of the warmup transient and
/// the requested context's admission bill (the warmup ends before any request allocates).
pub fn loadRequirementBytes(config: *const model_mod.ModelConfig, weights_bytes: u64, mtp_on: bool, context_bill: u64) u64 {
    const held = weights_bytes;
    if (config.expert_streaming) return streamedLoadRequirementBytes(held, config.expert_cache_bytes, loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes), config.expert_bounce_bytes, warmNeedBytes(config));
    // A load on Sushi Cooler runs its served warm once the load's own transient is gone.
    const warm = if (@import("cooler_side.zig").onEngine(config)) warmNeedBytes(config) else 0;
    return held +| @max(@max(loadWarmupBytes(config, mtp_on), context_bill), warm);
}

/// Unknown figures (a failed memory query, an unmeasurable size) never block a load.
/// A figure that was not read (null) never blocks a load; one read as exhausted (0) does.
pub fn memInsufficientForLoad(weights_bytes: u64, avail_bytes: ?u64, required_bytes: u64) bool {
    const avail = avail_bytes orelse return false;
    return weights_bytes > 0 and avail < required_bytes;
}

test "residentWeightBytes: a boot entry without a disk hint reports its measured shards" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(64 * gib, residentWeightBytes(null, null, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 97) * gib, residentWeightBytes(97 * gib, 64 * gib, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 5), residentWeightBytes(null, 5, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 48 * 2560 * 16), residentWeightBytes(null, null, 0, 48, 2560));
}

test "the Sushi resident bill leaves out the coarse rerank copy of a trellis head" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    config.vocab_size = 128;
    config.hidden_size = 64;
    const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const trellis: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
    const coarse = mtp_mod.rerankCoarseBytes(128, 64, 3);
    try testing.expect(coarse > 0);
    try testing.expectEqual(coarse, rerankCoarseBill(affine, &config, true, 3));
    try testing.expectEqual(@as(u64, 0), rerankCoarseBill(trellis, &config, true, 3));
    try testing.expectEqual(@as(u64, 0), rerankCoarseBill(affine, &config, false, 3));
}

test "on a Cooler load the coarse rerank head is billed as the pool holds it, each buffer at its size class" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The Qwen STQ 2.75 cut's head: its 227 MiB of packed rows take a 232 MiB class.
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    config.vocab_size = 248320;
    config.hidden_size = 2560;
    const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const rows: u64 = 248320;
    const packed_bytes = rows * 2560 * 3 / 8;
    const side = rows * (2560 / 64) * 2;
    @import("cooler_side.zig").forTest(&config, true);
    const pool_class = @import("tensor/pool_class.zig");
    const held = pool_class.poolBytes(packed_bytes) + 2 * pool_class.poolBytes(side);
    try testing.expect(held > mtp_mod.rerankCoarseBytes(248320, 2560, 3));
    try testing.expectEqual(held, rerankCoarseBill(affine, &config, true, 3));
    // On MLX it is the bytes MLX allocates.
    @import("cooler_side.zig").forTest(&config, false);
    try testing.expectEqual(mtp_mod.rerankCoarseBytes(248320, 2560, 3), rerankCoarseBill(affine, &config, true, 3));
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

test "bf16 streaming registry gate uses resident plan not checkpoint disk size" {
    try testing.expectEqual(@as(u64, 81), expertStreamingGateBytes(10, 60, 5, 6));
    try testing.expect(expertStreamingGateBytes(15_000_000_000, 60_000_000_000, 5_033_164_800, 536_870_912) < 360_000_000_000);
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

test "a streamed load bills its trunk, expert cache, fill union and bounce buffers, and its warm's narrowest chunk" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const gib: u64 = 1 << 30;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true, .expert_cache_bytes = 12 * gib, .expert_fill_peak_bytes = 2 * gib, .expert_bounce_bytes = gib / 2 };
    const warm = warmFloorChunkBytes(&cfg);
    try testing.expect(warm > 0);
    try testing.expectEqual(warm, warmNeedBytes(&cfg));
    try testing.expectEqual(6 * gib + 12 * gib + 2 * gib + gib / 2 + warm, loadRequirementBytes(&cfg, 6 * gib, true, 0));
    try testing.expectEqual(loadRequirementBytes(&cfg, 6 * gib, true, 0), streamedLoadRequirementBytes(6 * gib, 12 * gib, 2 * gib, gib / 2, warmNeedBytes(&cfg)));
}

test "the exact load bill admits a MiMo load the flat 7 GiB headroom refused" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const gib: u64 = 1 << 30;
    var f = try fixtures.LoadBillFixtures.init();
    defer f.deinit();
    const weights = 90 * gib;
    const available = 92 * gib;
    // The retired headroom demanded weights + min(weights / 8, 6 GiB) + 1 GiB.
    try testing.expect(memInsufficientForLoad(weights, available, weights + 7 * gib));
    const exact = loadRequirementBytes(&f.mimo, weights, true, 0);
    try testing.expect(!memInsufficientForLoad(weights, available, exact));
    try testing.expect(!memInsufficientForLoad(weights, exact, exact));
    try testing.expect(memInsufficientForLoad(weights, exact - 1, exact));
    // Unknown figures (a failed memory query, an unmeasurable size) never block a load; a bound read as exhausted does.
    try testing.expect(!memInsufficientForLoad(0, available, exact));
    try testing.expect(!memInsufficientForLoad(weights, null, exact));
    try testing.expect(memInsufficientForLoad(weights, 0, exact));
}

test "the eviction gate bills weights plus 10% headroom" {
    try testing.expectEqual(@as(u64, 1100), gateEstimateBytes(1000, 0, 0));
    try testing.expectEqual(@as(u64, 0), gateEstimateBytes(0, 0, 0));
    // No bytes_on_disk → the layers × hidden × 16 fallback.
    const fallback: u64 = 32 * 4096 * 16;
    try testing.expectEqual(fallback + fallback / 10, gateEstimateBytes(null, 32, 4096));
}

test "bill pin: billedFillPeakBytes and loadStagingBytes" {
    try fixtures.pinLoadConfigs("fillPeak", &.{ 0, 3221225472, 3221225472, 3221225472, 3221225472, 3221225472, 0, 6442450944 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(billedFillPeakBytes(c, 3 << 30));
            g.add(loadStagingBytes(c, 3 << 30, 2 << 30));
        }
    }.run);
}

test "bill pin: loadWarmupBytes" {
    try fixtures.pinLoadConfigs("loadWarmupBytes", &.{ 134217728, 1342177280, 268435456, 268435456, 562545152, 562545152, 134217728, 1342177280 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(loadWarmupBytes(c, false));
            g.add(loadWarmupBytes(c, true));
        }
    }.run);
}

test "bill pin: loadRequirementBytes" {
    try fixtures.pinLoadConfigs("loadRequirementBytes", &.{
        64558727168, 85899345920, 65766686720, 85899345920, 77394064896, 77394064896, 77394064896, 77394064896,
        64692944896, 85899345920, 64692944896, 85899345920, 77825018464, 77825018464, 77825018464, 77825018464,
        64987054592, 85899345920, 64987054592, 85899345920, 78192610496, 78192610496, 78192610496, 78192610496,
        67156112384, 67156112384, 67156112384, 67156112384, 80041014272, 80041014272, 80041014272, 80041014272,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            var streamed = c.*;
            streamed.expert_streaming = true;
            streamed.expert_cache_bytes = 10 << 30;
            streamed.expert_bounce_bytes = 1 << 30;
            streamed.expert_workspace_bytes = 1 << 30;
            for ([_]*const model_mod.ModelConfig{ c, &streamed }) |cfg| for ([_]bool{ false, true }) |mtp| for ([_]u64{ 0, 20 << 30 }) |context|
                g.add(loadRequirementBytes(cfg, 60 << 30, mtp, context));
        }
    }.run);
}

test "bill pin: streamedLoadRequirementBytes and expertStreamingGateBytes" {
    var got = fixtures.PinGot{};
    got.add(streamedLoadRequirementBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30, 1 << 30));
    got.add(expertStreamingGateBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30));
    got.add(expertStreamingGateBytes(std.math.maxInt(u64), 1, 1, 1));
    try fixtures.pinEq("streamedLoadRequirementBytes", &.{ 20401094656, 19327352832, 18446744073709551615 }, got.slice());
}

test "bill pin: rerankCoarseBill and the coarse head bytes" {
    try fixtures.pinLoadConfigs("rerankCoarseBill", &.{
        0,         0,         0, 0, 0, 0, 278118400, 0,
        0,         0,         0, 0, 0, 0, 0,         273416192,
        0,         0,         0, 0, 0, 0, 0,         0,
        277544960, 0,         0, 0, 0, 0, 0,         0,
        0,         440509440, 0, 0,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
            const trellis: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
            for ([_]bool{ false, true }) |mtp| for ([_]u32{ 0, 3 }) |bits| {
                g.add(rerankCoarseBill(affine, c, mtp, bits));
                g.add(rerankCoarseBill(trellis, c, mtp, bits));
            };
            g.add(coarseHeadBytes(c));
        }
    }.run);
}

test "bill pin: the registry gate estimates" {
    var got = fixtures.PinGot{};
    got.add(gateEstimateBytes(null, 48, 2560));
    got.add(gateEstimateBytes(64 << 30, 48, 2560));
    got.add(residentWeightBytes(null, null, 64 << 30, 48, 2560));
    got.add(residentWeightBytes(97 << 30, 64 << 30, 64 << 30, 48, 2560));
    got.add(residentWeightBytes(null, null, 0, 48, 2560));
    try fixtures.pinEq("gateEstimateBytes", &.{ 2162688, 75591424409, 68719476736, 104152956928, 1966080 }, got.slice());
}

test "bill pin: the preflight's available figures" {
    var got = fixtures.PinGot{};
    const gib: u64 = 1 << 30;
    got.add(effectiveAvailableBytes(98 * gib, 0, 36 * gib));
    got.add(effectiveAvailableBytes(4 * gib, 6 * gib, 0));
    got.add(effectiveSushiAvailableBytes(88 * gib, 0, 94 * gib, 40 * gib, null));
    got.add(effectiveSushiAvailableBytes(25 * gib, 0, 29 * gib, 0, 28 * gib));
    got.add(memInsufficientForLoad(70 * gib, 36 * gib, 71 * gib));
    got.add(memInsufficientForLoad(0, 36 * gib, 71 * gib));
    try fixtures.pinEq("effectiveAvailableBytes", &.{ 38654705664, 6442450944, 57982058496, 26843545600, 1, 0 }, got.slice());
}

test "bill pin: fp8ExpertScratchBytes" {
    var got = fixtures.PinGot{};
    const geometry = expert_stream_mod.Geometry{ .layers = 4, .first_moe_layer = 1, .experts = 16, .hidden = 128, .intermediate = 64 };
    got.add(fp8ExpertScratchBytes(.fp8_individual, geometry));
    got.add(fp8ExpertScratchBytes(.mxfp4_individual, geometry));
    try fixtures.pinEq("fp8ExpertScratchBytes", &.{ 1179648, 0 }, got.slice());
}

test "a long cold prompt admitted at the edge runs its first chunk at a width whose bill fits the memory admission read, on every arch's geometry" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const bits: u64 = 8;
    inline for (.{ "qwen4", "mimo2", "glm5" }) |arch| if (fixtures.archBuilt(arch)) {
        const json: []const u8 = if (comptime std.mem.eql(u8, arch, "qwen4"))
            @embedFile("fixtures/model-configs/qwen4_exp.json")
        else if (comptime std.mem.eql(u8, arch, "glm5"))
            @embedFile("fixtures/glm5_config.json")
        else
            arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest;
        var config = try model_mod.parseConfigFromJson(t.allocator, json);
        defer config.deinit(t.allocator);
        config.pinned_context = 1_048_576;
        const reserves = config.reservesKvCapacity();
        for ([_]u64{ 65_536, 200_000 }) |seq| for ([_]bool{ false, true }) |mtp| {
            const warm: WarmPrefix = .{ .mtp_on = mtp };
            const max_tokens: u32 = 32_768;
            // The least memory admission takes this prompt at, at the widest rung it picks with room.
            const least: u64 = blk: {
                const w = chooseRequestPrefillChunk(&config, seq, max_tokens, bits, std.math.maxInt(u64) / 4, 0, warm);
                break :blk prefillNeededAtChunk(&config, seq, max_tokens, bits, w, warm);
            };
            const cap: u32 = @intCast(@min(prefill_plan.effectivePrefillChunk(config.prefillScoreHeadDim(), config.num_attention_heads, seq, config.has_sliding_window, config.isMoe(), config.longCtxGated(), 0, chunkBoundsOf(&config).max, chunkBoundsOf(&config).max_given), chunkBoundsOf(&config).max));
            var avail = least;
            while (avail < least + 4096 * MiB) : (avail += 64 * MiB) {
                const billed = chooseRequestPrefillChunk(&config, seq, max_tokens, bits, avail, 0, warm);
                if (prefillNeededAtChunk(&config, seq, max_tokens, bits, billed, warm) > avail) continue;
                // As the chunk loop picks it: a reserving cache starts at the billed width; one that grows row by row
                // starts wide and takes the hook's word on it at a cold start.
                var st: mtp_plan.AdaptiveWidthState = .{ .width_min = billed, .width_max = billed };
                const start: u32 = @intCast(prefill_plan.firstChunkWidth(&config, billed, cap, true));
                if (reserves) try t.expectEqual(billed, start) else try t.expectEqual(@max(billed, cap), start);
                var width = start;
                if (!reserves) {
                    const hooked = adaptivePrefillWidth(&config, bits, 0, liveHeadroomFrom(&config, avail, 0, 0, 0), start, cap, &st);
                    if (hooked != 0) width = hooked;
                }
                // A cache that reserves grows its whole reservation inside the first chunk, which holds the request's
                // stored terms beside its own transient; one that grows row by row holds the rows the hook priced.
                const peak = if (reserves)
                    prefillNeededAtChunk(&config, seq, max_tokens, bits, width, warm) - prefillTransientReserveAtKv(&config, bits, width, seq) + prefillTransientReserveAtKv(&config, bits, width, width)
                else
                    prefillChunkCost(&config, bits, width, 0, .{});
                if (peak > avail) {
                    std.debug.print("{s}: {d} tokens, MTP {}, admitted with {d} MB at width {d}: the first chunk runs {d} rows and holds about {d} MB\n", .{ arch, seq, mtp, avail / MiB, billed, width, peak / MiB });
                    return error.TestUnexpectedResult;
                }
            }
        };
    };
}

test "a refused load's message names the bound in words, the shortfall and the bound's first action" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    // Free RAM binds: 12 GB free under a 28 GB floor, a 20 GB load.
    const by_free = sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    try testing.expectEqual(SushiAvailable.Bound.free_ram, by_free.bound());
    const free_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_free, .wired_limit_mb = 29696, .wired_beside = 1 * gib, .total_ram = 32 * gib, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } });
    try has(free_text, "Not enough memory to load this model.\n");
    try has(free_text, "only 12.0 GB of RAM is free right now (other apps and the system hold the rest); your GPU memory limit would allow 28.0 GB");
    try has(free_text, "Free about 8.0 GB more.");
    try has(free_text, "To load it:\n- Quit other apps or unload another model to free about 8.0 GB, then retry");
    try has(free_text, "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try testing.expect(std.mem.endsWith(u8, free_text, "the load can then fail later or stall the Mac."));
    // The declared limit binds: its floor less 10 GB loaded leaves 18 GB; the raise holds the load, the loaded and the margin.
    const by_floor = sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    try testing.expectEqual(SushiAvailable.Bound.wired_limit, by_floor.bound());
    const floor_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } });
    try has(floor_text, "the GPU memory limit (iogpu.wired_limit_mb = 29696 MB) leaves 18.0 GB beside what is already loaded: about 2.0 GB short.");
    // The command the Settings page builds (`#wiredCmd`): the GPU limit and both user wire limits, from one rule.
    try has(floor_text, "To load it:\n- Raise the GPU memory limit in Terminal: sudo sysctl iogpu.wired_limit_mb=31800 vm.global_user_wire_limit=33344716800 vm.user_wire_limit=33344716800 (it resets at reboot), then restart sushi: the limit is read when sushi starts.");
    try has(floor_text, "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    // A limit this Mac cannot wire is not offered.
    const no_raise = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 32 * gib });
    try has(no_raise, "This Mac cannot give the GPU enough memory for it");
    try testing.expect(std.mem.indexOf(u8, no_raise, "sudo sysctl") == null);
    // The shortfall rounds up to a tenth of a GB.
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 }), "Free about 8.1 GB more.");
    // The preflight line names the bound in words.
    try testing.expectEqualStrings("bound by free RAM, 12.0 GB; the GPU memory limit allows 28.0 GB", sushiAvailableLine(&buf, by_free, 29696));
    try testing.expectEqualStrings("bound by the GPU memory limit (iogpu.wired_limit_mb = 29696 MB): 18.0 GB beside what is already loaded; 40.0 GB of RAM free", sushiAvailableLine(&buf, by_floor, 29696));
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

test "a load refused by free RAM with the GPU limit short too names both actions, and doing both loads it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // 64 GB Mac at macOS's default limit (a 48 GB working set), an 11 GB model loaded, 12 GB of RAM free; a 40 GB load.
    const before = sushiAvailable(12 * gib, 0, 48 * gib, 11 * gib, null);
    const r = LoadMemoryRefusal{ .needed = 40 * gib, .avail = before, .wired_beside = 12 * gib, .total_ram = 64 * gib };
    const text = loadMemoryRefusalText(&buf, r);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expectEqual(SushiAvailable.Bound.free_ram, before.bound());
    try testing.expect(std.mem.indexOf(u8, text, "your GPU memory limit allows only 37.0 GB, about 3.0 GB short as well. Free about 28.0 GB more.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "- Quit other apps or unload another model to free about 28.0 GB") != null);
    const mb = r.wiredLimitThatFits().?;
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, wireLimitsCommand(&cmd, mb)) != null);
    // Freeing what it names and raising the limit to what it names admits the load.
    const after = sushiAvailable(12 * gib + 28 * gib, 0, mb << 20, 11 * gib, null);
    try testing.expect(!memInsufficientForLoad(30 * gib, after.bytes, 40 * gib));
}

test "a GPU-limit refusal says to restart sushi after the sysctl, as Settings does: the limit is read once per process" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_floor = sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then restart sushi") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then retry.") == null);
}

test "a refused request's message never shows its need equal to what is available" {
    const mb: u64 = 1 << 20;
    for ([_]u32{ 0, 2048 }) |fitting| {
        const msg = try memoryContextRefusalMessage(testing.allocator, .{ .requested = 70000, .maximum = 65536, .needed = 5000 * mb + 1, .available = 5000 * mb + mb - 1, .kv_bits = 8, .chunk = 2048, .asked_max_tokens = 4096, .fitting_max_tokens = fitting });
        defer testing.allocator.free(msg);
        errdefer std.debug.print("{s}\n", .{msg});
        try testing.expect(std.mem.indexOf(u8, msg, "needs 4.9 GB and 4.8 GB is available") != null);
    }
}

test "a refusal's memory figures: need up, available down, the shortfall their printed difference, one unit" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var buf: [128]u8 = undefined;
    const u = MemUnit.of(2 * gib + gib / 4);
    try testing.expectEqual(MemUnit.gb, u);
    // 2.25 GiB needed, 0.08 GiB available: 2.3 GB, 0.0 GB, 2.3 GB short.
    try testing.expectEqualStrings("2.3 GB, 0.0 GB, 2.3 GB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(2 * gib + gib / 4, u), Mem.have(gib / 12, u), Mem.short(2 * gib + gib / 4, gib / 12, u) }));
    // One byte apart never prints equal.
    try testing.expectEqualStrings("5.1 GB > 5.0 GB", try std.fmt.bufPrint(&buf, "{f} > {f}", .{ Mem.need(5 * gib + 1, .gb), Mem.have(5 * gib + 1 - 1, .gb) }));
    try testing.expectEqualStrings("1.0 GB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.need(gib, .gb)}));
    // Under 1 GB the text counts whole MB, so a 20 MB gap does not read as 0.3 GB against 0.2 GB.
    const small = MemUnit.of(297 * mib);
    try testing.expectEqual(MemUnit.mb, small);
    try testing.expectEqualStrings("298 MB, 276 MB, 22 MB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(297 * mib + 1, small), Mem.have(277 * mib - 1, small), Mem.short(297 * mib + 1, 277 * mib - 1, small) }));
    try testing.expectEqualStrings("0 MB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.short(10 * mib, 20 * mib, small)}));
}

test "a load refused a byte short never shows its need equal to what is free, and its shortfall adds up" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_free = sushiAvailable(20 * gib, 0, 60 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 20.1 GB, and only 20.0 GB of RAM is free right now") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about 0.1 GB more.") != null);
}

test "a streamed load whose ssd budget passes the GPU limit is refused in the load refusal's one text, its GPU limit capped by RAM" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_ssd_budget_bytes = 150 * gib;
    var buf: [2048]u8 = undefined;
    // A 128 GB Mac at macOS's default limit: no raise can hold 150 GB.
    const small = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib } }).?;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, small.err);
    const text = loadMemoryRefusalText(&buf, small.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 150.0 GB for SSD streaming and the context it plans, and the GPU memory limit (macOS's default) is 96.0 GB: about 54.0 GB short.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    // The preflight's skip does not skip this check, so it is not offered.
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // A 256 GB Mac can raise its limit to hold it.
    // Its declared limit's floor is the limit less what stays unplanned under it, which the raise holds too.
    const big = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 192 * gib, .declared = 141 * gib, .total_ram = 256 * gib, .margin = gib, .unplanned = gib } }).?;
    const raised = loadMemoryRefusalText(&buf, big.refusal);
    try testing.expect(std.mem.indexOf(u8, raised, "the GPU memory limit (iogpu.wired_limit_mb = 144384 MB) leaves 140.0 GB once 1.0 GB stays unplanned under it: about 10.0 GB short.") != null);
    try testing.expect(std.mem.indexOf(u8, raised, "sudo sysctl iogpu.wired_limit_mb=154700 ") != null);
}

test "a streamed load whose expert cache does not fit its ceiling is refused with the figures, the bound and its actions" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_cache_bytes = gib;
    var buf: [2048]u8 = undefined;
    // 2 GiB loaded under a 3 GiB working set leaves 1 GiB; the load needs its 1 GiB cache and 0.5 GiB resident beside the rest.
    const readings = FitReadings{ .ceiling = .{ .working_set = 3 * gib, .total_ram = 64 * gib, .margin = gib, .unplanned = gib }, .active = 2 * gib, .free = 10 * gib };
    const r = expertCacheRefusal(&cfg, gib / 2, readings).?;
    try testing.expectEqual(error.ExpertCacheDoesNotFit, r.err);
    try testing.expectEqual(expertStreamingFitNeed(&cfg, 0, gib / 2), r.refusal.needed);
    const text = loadMemoryRefusalText(&buf, r.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "and the GPU memory limit (macOS's default) leaves 1.0 GB beside what is already loaded: about ") != null);
    try testing.expect(std.mem.indexOf(u8, text, " 10.0 GB of RAM is free.\n") != null);
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, wireLimitsCommand(&cmd, wiredLimitMbThatFits(r.refusal.needed, 3 * gib, 64 * gib).?)) != null);
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // Under a declared limit the ceiling is its floor, and the refusal names that limit.
    var floored = readings;
    floored.ceiling.declared = 2048 << 20;
    const f = expertCacheRefusal(&cfg, gib / 2, floored).?;
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, f.refusal), "the GPU memory limit (iogpu.wired_limit_mb = 2048 MB) leaves 0.0 GB beside what is already loaded") != null);
    try testing.expect(expertCacheRefusal(&cfg, gib / 2, .{ .ceiling = .{ .working_set = 64 * gib }, .free = 64 * gib }) == null);
}

test "a request a non-Sushi bill refuses shows its need above what is available and names the max_tokens that fits" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const bill = AdmissionBill{ .needed = 635 * mib + 600 * 1024, .available = 635 * mib + 100 * 1024, .chunk = 512 };
    const text = try memoryRefusalMessage(a, 98, 100, 40, bill, false);
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "needs 636 MB, and 635 MB is available") != null);
    try testing.expect(std.mem.indexOf(u8, text, "max_tokens 40 fits") != null);
}

test "an ssd budget below what a streamed pack holds is refused naming the smallest budget that plans, and what it holds" {
    const gib: u64 = 1 << 30;
    // The planner plans from 21 GiB; what it holds beside its cache is 19.5 GiB.
    const Planner = struct {
        pub fn heldAt(_: @This(), budget: u64) ?u64 {
            return if (budget >= 21 * gib) 19 * gib + gib / 2 else null;
        }
    };
    var buf: [1024]u8 = undefined;
    const text = ssdBudgetBelowText(&buf, 12, smallestBudgetGb(12, Planner{}), .setting, false);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is 12, and this pack holds 19.5 GB beside its expert cache") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Set it to 21 or more.") != null);
    // A RAM default the GPU memory limit left no room for names the setting unset, never a value the user chose.
    const unset = ssdBudgetBelowText(&buf, 0, smallestBudgetGb(0, Planner{}), .ram_default, true);
    try testing.expect(std.mem.indexOf(u8, unset, "(--ssd-budget-gb) is unset; the GPU memory limit leaves room for a default of 0, and this pack holds 19.5 GB") != null);
    try testing.expect(std.mem.indexOf(u8, unset, "set it to 21 or more, or use a smaller pack.") != null);
    try testing.expectEqual(@as(?BudgetFloor, null), smallestBudgetGb(12, struct {
        pub fn heldAt(_: @This(), _: u64) ?u64 {
            return null;
        }
    }{}));
}

test "a context refusal whose prompt alone does not fit names no zero maximum, and says what can help" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const text = try memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib + 1, .available = 274 * mib + mib / 2, .kv_bits = 8, .chunk = 512 });
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Maximum context: 0") == null);
    try testing.expect(std.mem.indexOf(u8, text, "the request needs 277 MB and 274 MB is available, and the prompt alone does not fit.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Quit other apps or unload another model on the Models page, then retry.") != null);
}

test "a load refusal names the setting it asks to lower by its Settings label and flag, and the flag alone when the flag set it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } }), "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536, .from_flag = true } } }), "- Restart sushi with --ctx-size 65536 or less (it is 262144; the flag outranks Context length in Settings).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } }), "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15, .from_flag = true } } }), "- Restart sushi with --ssd-budget-gb 15 (it is 18; the flag outranks Memory for SSD streaming (GiB) in Settings)");
}

test "a load this Mac can never give the GPU enough memory for offers no free-RAM action, which cannot help" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // M1's 32 GB gate: 47.2 GB needed, 20.1 GB of RAM free, the GPU limit allows 26.3 GB.
    const avail = sushiAvailable(20 * gib + gib / 10, 0, 26 * gib + gib * 3 / 10, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib + gib / 5, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Quit other apps or unload another model to free about") == null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about") == null);
}

test "a resident load of a pack that can stream names the ssd budget that fits" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "- Stream its experts from the SSD: set Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 17 or less") != null);
}

test "the resident-model budget refusal gives its figures in one unit and its actions" {
    const gib: u64 = 1 << 30;
    var buf: [768]u8 = undefined;
    const text = residentBudgetRefusalText(&buf, 20 * gib + 1, 48 * gib, 40 * gib, 2);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "it needs 20.1 GB, and the resident-model budget (--max-resident-mem, 48.0 GB) has 8.0 GB left beside the 2 loaded model(s), each in use.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Unload a model on the Models page") != null);
}

test "a streamed load's preflight line names its expert cache as its own term" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    cfg.expert_cache_bytes = 12 * gib + gib / 5;
    var buf: [256]u8 = undefined;
    const line = preflightLine(&buf, &cfg, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB");
    errdefer std.debug.print("{s}\n", .{line});
    try testing.expectEqualStrings("weights 5.0 GB, expert cache 12.2 GB, warmup and context 2.8 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", line);
    var resident = cfg;
    resident.expert_streaming = false;
    try testing.expectEqualStrings("weights 5.0 GB, warmup and context 15.0 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", preflightLine(&buf, &resident, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB"));
}

test "a refusal under a limit declared past the RAM names the cap, so the limit it states is what it leaves plus what stays unplanned" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // A 32 GB Mac at iogpu.wired_limit_mb 40000: the limit binds at the RAM, its floor 31 GiB under the 1 GiB margin.
    const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = .{ .bytes = 31 * gib, .free = null, .declared = 31 * gib }, .wired_limit_mb = 40000, .wired_beside = gib, .total_ram = 32 * gib, .check = .budget });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "(iogpu.wired_limit_mb = 40000 MB, capped at the 32.0 GB of RAM) leaves 31.0 GB once 1.0 GB stays unplanned under it") != null);
}

test "the ssd budget is admitted against the ceiling the preflight and admission read: a declared limit's floor" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    // M1's 32 GB Mac: iogpu.wired_limit_mb 28000, its floor 26976 MB under the 1 GiB margin, the ceiling it logs.
    const m1 = FitReadings{ .ceiling = .{ .declared = 28000 * mib, .working_set = 21 * gib, .total_ram = 32 * gib, .margin = gib, .unplanned = gib } };
    cfg.expert_ssd_budget_bytes = 27 * gib;
    const r = expertCacheRefusal(&cfg, 0, m1) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, r.err);
    try testing.expectEqual(@as(?u64, 26976 * mib), r.refusal.avail.bytes);
    // M1's --ssd-budget-gb 30: no GPU limit this Mac can wire holds it, so none is offered.
    cfg.expert_ssd_budget_bytes = 30 * gib;
    var buf: [2048]u8 = undefined;
    const text = loadMemoryRefusalText(&buf, expertCacheRefusal(&cfg, 0, m1).?.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
}

test "a request refusal offers a smaller pack only when the load found one, and one built without that fact offers none" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    // Built without the fact: the default names none.
    const context = try memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib, .available = 274 * mib, .kv_bits = 8, .chunk = 512 });
    defer a.free(context);
    const plain = try memoryRefusalMessage(a, 98, 100, 0, .{ .needed = 636 * mib, .available = 635 * mib, .chunk = 512 }, false);
    defer a.free(plain);
    for ([_][]const u8{ context, plain }) |text| {
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "smaller") == null);
    }
    // The load's stamp reaches both texts through the bill and the context refusal built from its config.
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var c = fx.all()[0].*;
    c.expert_layout = .exl3_k4;
    for ([_]bool{ false, true }) |smaller| {
        c.smaller_pack = smaller;
        const bill = creditedAdmissionBill(&c, 636 * mib, 635 * mib, 0, 0, 1024);
        try testing.expectEqual(smaller, bill.smaller_pack);
        const r = requestContextRefusal(&c, 64, 90_000, trunk.KVQuantConfig.affine(8), bill, .{}) orelse return error.TestExpectedRefusalFigures;
        const named = try memoryContextRefusalMessage(a, r);
        defer a.free(named);
        const fixed = try memoryRefusalMessage(a, 98, 100, 0, bill, false);
        defer a.free(fixed);
        for ([_][]const u8{ named, fixed }) |text| {
            errdefer std.debug.print("{s}\n", .{text});
            try testing.expectEqual(smaller, std.mem.indexOf(u8, text, "smaller pack of this model") != null);
        }
    }
}

test "a load refusal that points to the options below lists one" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // Past what this Mac can ever wire: each check, with and without a smaller pack and a budget that fits.
    for ([_]LoadMemoryRefusal.Check{ .preflight, .fit, .budget }) |check| for ([_]LoadMemoryRefusal.SmallerPack{ .none, .exists, .unknown }) |smaller| for ([_]u64{ 0, 7 }) |fits| {
        const avail: SushiAvailable = .{ .bytes = 20 * gib, .free = if (check == .budget) null else 24 * gib, .gpu = 20 * gib };
        const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .check = check, .smaller_pack = smaller, .knob = .{ .ssd_budget = .{ .gb = 30, .fits_gb = fits } } });
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
        const at = std.mem.indexOf(u8, text, "the options below") orelse continue;
        try testing.expect(std.mem.indexOf(u8, text[at..], "\n- ") != null);
    };
}

test "a load refusal offers a smaller pack only when the build lists one, and names none when that is unknown" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .none }), "smaller pack") == null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .exists }), "- Use a smaller pack of this model.\n") != null);
    // A pack the build does not list: the text never names an action the server has not checked.
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0 }), "smaller pack") == null);
    // Streaming, when it fits, is the first action.
    const streamed = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    try testing.expect(std.mem.indexOf(u8, streamed, "To load it:\n- Stream its experts from the SSD") != null);
}

test "a request whose prompt does not fill the context holds no more cache than one that fills it" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpOomConfig();
    var over: usize = 0;
    // The advertised context is sized with the prompt filling it (`maxSushiContextUpTo`): a shorter prompt and the
    // reply the context leaves it must be billed under that, at every speculative depth.
    for ([_]u32{ 4100, 9000, 70_000 }) |ctx| for ([_]u64{ 0, mtp_mod.MAX_DEPTH }) |past| for ([_]?u64{ 8, null }) |bits| {
        cfg.pinned_context = ctx;
        const full = cacheCapacityTokens(&cfg, ctx, 0, 2048, ctx, past, bits);
        var seq: u64 = 1;
        while (seq < ctx) : (seq += 97) {
            if (cacheCapacityTokens(&cfg, seq, ctx - seq, 2048, ctx, past, bits) > full) over += 1;
        }
    };
    try t.expectEqual(@as(usize, 0), over);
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

fn refusedPick(pick: ChunkBoundsPick) ![]const u8 {
    return switch (pick) {
        .refused => |line| line,
        else => error.TestExpectedRefusal,
    };
}

test "no flag: every arch family's chunk bounds are the ones it ran with before (max = its ladder top, min = 512)" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5") or !fixtures.archBuilt("dsv41") or !fixtures.archBuilt("hy4flash")) return error.SkipZigTest;
    const t = std.testing;
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    settings_resolve.launch = .{};
    const cases = [_]struct { config: model_mod.ModelConfig, max: u32 }{
        .{ .config = fixtures.qwen4RequestTestConfig(), .max = 4096 },
        .{ .config = fixtures.mimoV2FlashBillConfig(), .max = 2048 },
        .{ .config = try fixtures.glmAssistantFixture(), .max = 2048 },
        .{ .config = model_mod.ModelConfig{ .model_type = "deepseek_v41" }, .max = 8192 },
        .{ .config = model_mod.ModelConfig{ .model_type = "hy_v4_flash" }, .max = 4096 },
    };
    for (cases) |c| {
        const b = chunkBoundsOf(&c.config);
        try t.expectEqual(c.max, b.max);
        try t.expectEqual(@as(u32, 512), b.min);
        try t.expect(!b.max_given and !b.min_given);
        // The model's own start width is the ladder top, so a request takes the width it always did.
        try t.expectEqual(c.max, ladderTop(&c.config));
        try t.expectEqual(@as(u32, c.max), c.config.prefillStartWidth());
    }
}

test "a load's width sits inside its bounds: the max caps the sizer, a given min it cannot hold refuses by name" {
    const t = std.testing;
    const b = ChunkBounds{ .min = 1024, .max = 4096, .max_given = true, .min_given = true };
    try t.expectEqual(@as(u32, 512), loadChunkWithin(b, 512).refused.fits);
    try t.expectEqual(@as(u32, 1024), loadChunkWithin(b, 512).refused.min);
    try t.expectEqual(@as(u32, 2048), loadChunkWithin(b, 2048).chunk);
    try t.expectEqual(@as(u32, 4096), loadChunkWithin(b, 8192).chunk);
    // An omitted min never refuses: the sizer is already at its floor.
    const quiet = ChunkBounds{ .min = 512, .max = 4096 };
    try t.expectEqual(@as(u32, 512), loadChunkWithin(quiet, 512).chunk);
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings("[prefill] --prefill-chunk-min 1024 is above the 512 rows this load's memory sizes its prefill chunk to; lower --prefill-chunk-min to at most 512, or remove it", chunkBelowMinLine(&buf, 512, 1024, false));
    try t.expectEqualStrings("[prefill] model-settings.json prefill_chunk_min 1024 is above the 512 rows this load's memory sizes its prefill chunk to; lower the model's prefill_chunk_min to at most 512, or remove it", chunkBelowMinLine(&buf, 512, 1024, true));
}

test "prefill chunk bounds: every served model takes both flags and both keys, and refuses any other value by name" {
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    var buf: [256]u8 = undefined;
    const served = [_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next", "deepseek_v41", "hy_v4_flash" };
    var seen: usize = 0;
    for (served) |model_type| {
        if (arch_registry.ofModelType(model_type) == null) continue;
        seen += 1;
        var config = model_mod.ModelConfig{ .model_type = model_type };
        // No flag, no key: the model's own default max and the 512 floor.
        settings_resolve.launch = .{};
        const quiet = chunkBoundsOf(&config);
        try testing.expectEqual(settings_resolve.defaultChunkMax(&config), quiet.max);
        try testing.expectEqual(@as(u32, 512), quiet.min);
        try testing.expect(!quiet.max_given and !quiet.min_given);
        // The flag names both, widest and narrowest.
        settings_resolve.launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
        const flagged = chunkBoundsOf(&config);
        try testing.expectEqual(@as(u32, 4096), flagged.max);
        try testing.expectEqual(@as(u32, 1024), flagged.min);
        try testing.expect(flagged.max_given and flagged.min_given);
        // The model's own keys as well, the flag outranking them.
        settings_resolve.launch = .{};
        config.overrides.prefill_chunk_max = 2048;
        config.overrides.prefill_chunk_min = 512;
        try testing.expectEqual(@as(u32, 2048), chunkBoundsOf(&config).max);
        try testing.expect(chunkBoundsOf(&config).max_given);
        // A value that is not a rung, from either source, is refused by name.
        settings_resolve.launch = .{ .prefill_chunk_max = 3000 };
        try testing.expectEqualStrings("--prefill-chunk-max 3000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(prefillChunkBounds(&buf, &config)));
        settings_resolve.launch = .{};
        config.overrides.prefill_chunk_min = 1000;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 1000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(prefillChunkBounds(&buf, &config)));
        // A min above the max is refused by name.
        config.overrides.prefill_chunk_min = 4096;
        config.overrides.prefill_chunk_max = 1024;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 4096 is above model-settings.json prefill_chunk_max 1024", try refusedPick(prefillChunkBounds(&buf, &config)));
    }
    try testing.expect(seen > 0);
}

test "prefill chunk bounds: a named min above the arch's widest width is refused by name" {
    const t = std.testing;
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    var buf: [256]u8 = undefined;
    var cfg = fixtures.mimoV2BillConfig();
    // A flag-only min raises the resolver's max to 8192, but the arch holds the width at 4096.
    settings_resolve.launch = .{ .prefill_chunk_min = 8192 };
    try t.expectEqualStrings("--prefill-chunk-min 8192 is above the 4096 rows this model's prefill width can reach; lower --prefill-chunk-min", try refusedPick(prefillChunkBounds(&buf, &cfg)));
    // The same min from the model key names its source.
    settings_resolve.launch = .{};
    cfg.overrides.prefill_chunk_min = 8192;
    try t.expectEqualStrings("model-settings.json prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower model-settings.json prefill_chunk_min", try refusedPick(prefillChunkBounds(&buf, &cfg)));
    // A min at the ceiling still runs.
    cfg.overrides.prefill_chunk_min = 4096;
    try t.expectEqual(@as(u32, 4096), chunkBoundsOf(&cfg).min);
}

test "prefill chunk bounds: a settings save that leaves a min above the arch's widest width is refused by name, as the load would" {
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    const fit = @import("arch/flags.zig").settingsFit(&cfg);
    var buf: [256]u8 = undefined;
    const min = struct {
        fn edit(v: ?std.json.Value) [1]model_settings.Edit {
            return .{.{ .key = "prefill_chunk_min", .value = v }};
        }
    };
    const refused = model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 8192 }), &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("prefill_chunk_min", refused.key);
    try t.expectEqualStrings("prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower prefill_chunk_min", refused.why);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .string = "8192" }), &buf) != null);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 4096 }), &buf) == null);
    try t.expectEqual(@as(u32, 4096), model_settings.limit("prefill_chunk_min", fit).max);
    // A save that only removes the max still leaves the saved 8192 min the load refuses.
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "prefill_chunk_min", .{ .integer = 8192 });
    try existing.put(t.allocator, "prefill_chunk_max", .{ .integer = 8192 });
    try t.expect(model_settings.refuseEdits(fit, existing, &.{.{ .key = "prefill_chunk_max", .value = null }}, &buf) != null);
}

test "max_kv_tokens is a token pool, never a bill: the same request holds the same bytes at any cap" {
    var cfg = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 4,
        .hidden_size = 512,
        .num_attention_heads = 8,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .intermediate_size = 1024,
        .vocab_size = 1000,
    };
    const off = requestHeldBytes(&cfg, 1000, 100, 8, 512, .{});
    try testing.expect(off > 0);
    for ([_]u64{ 1, 4096, 1 << 20 }) |cap| {
        cfg.max_kv_tokens = cap;
        try testing.expectEqual(off, requestHeldBytes(&cfg, 1000, 100, 8, 512, .{}));
    }
}

test "a reload that lowers max_kv_tokens holds the frozen auto context under the cap" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    cfg.pinned_context = 200_000;
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 4096 });
    try testing.expectEqual(@as(u32, 4096), cfg.contextCap());
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&cfg));
    // Raising the cap again never grows the frozen context.
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 100_000 });
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&cfg));
}

test "contextKvHold names max_kv_tokens when the context is the cap with its auto-context safety margin" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 4096 };
    cfg.max_kv_tokens = 64;
    cfg.pinned_context = safeAutoContext(64);
    try testing.expect(cfg.pinned_context < 64);
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 100_000;
    cfg.max_position_embeddings = 1_048_576;
    cfg.pinned_context = safeAutoContext(100_000);
    try testing.expectEqual(@as(u64, 100_000), contextKvHold(&cfg));
}

test "contextKvHold names max_kv_tokens only when the cap holds the context" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    cfg.max_kv_tokens = 4096;
    cfg.pinned_context = 4096;
    try testing.expectEqual(@as(u64, 4096), contextKvHold(&cfg));
    // Memory admitted less than the cap: raising the cap cannot help.
    cfg.pinned_context = 2048;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    // A cap at the model's own window holds nothing below it.
    cfg.max_kv_tokens = 1_048_576;
    cfg.pinned_context = 1_048_576;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "a narrowest-chunk refusal one byte short of the free memory names a need above what it says is free" {
    const free: u64 = 1024 << 20;
    var buf: [256]u8 = undefined;
    const line = staticChunkRefusalLine(&buf, 4096, free + 1, free, .auto, .measured);
    try std.testing.expectEqualStrings("[prefill] the load cannot hold its narrowest prefill chunk: 4096 rows need 1025 MB beside the context, and 1024 MB is free; lower --prefill-chunk-min", line);
}

test "bill hot-path dedup, regrow early-out, and shared hold/terms match the naive per-layer reference" {
    const t = std.testing;
    const Naive = struct {
        fn capacity(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
            const KV = trunk.KVCache;
            const hold = requestHold(config, seq, max_tokens, chunk, ctx, past_end);
            const ratio: u64 = @max(config.indexer_compress_ratio, 1);
            const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
            if (cooler_side.onEngine(config)) return KV.heldRows(0, hold.end, hold, &.{});
            var most: u64 = KV.heldRows(0, hold.end, hold, &.{});
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isGlobalLayer(li)) continue;
                most = @max(most, KV.heldRows(0, hold.end, hold, &layerBufferRowBytes(config, li, kv_bits)));
            }
            return most;
        }

        fn regrow(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
            if (!config.reservesKvCapacity()) return 0;
            const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
            const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
            var head_row: u64 = if (headBilled(config, warm)) mtpHeadKvBytesPerToken(config) else 0;
            const head_bits = archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config);
            const on_engine = cooler_side.onEngine(config);
            var most: u64 = ringCompactionBytes(config, kv_bits);
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                const parts = layerBufferRowBytes(config, li, kv_bits);
                if (head_row > 0) {
                    const head_parts = layerBufferRowBytes(config, li, head_bits);
                    most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &head_parts, head_row));
                    head_row = 0;
                }
                most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &parts, std.mem.max(u64, &parts)));
            }
            return most;
        }

        fn trim(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
            if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
            const hold = requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), speculativeRowsPastEnd(config, warm));
            const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
            const head_bits = archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config);
            const head_init = headBilled(config, warm);
            var head = head_init;
            var widest: u64 = 0;
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, kv_bits)));
                if (head) {
                    widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, head_bits)));
                    head = false;
                }
            }
            const qsa_head = head_init and mtpHeadQsaRingBytes(config) > 0;
            return @max(pooledCacheBytes(config, rows *| widest), commitQsaCopyBytesFor(config, hold.end, qsa_head));
        }

        fn storage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) CacheStorage {
            const ctx = getEffectiveContextLength(config);
            const past = speculativeRowsPastEnd(config, warm);
            const rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, kv_bits), seq);
            const state_rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, null), seq);
            const head = headBilled(config, warm);
            const head_state: u64 = if (head) mtpHeadStateBytesPerToken(config) else 0;
            const head_bits = archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config);
            const head_rows = if (head) @max(capacity(config, seq, max_tokens, chunk, ctx, past, head_bits), seq) else 0;
            return .{
                .rows = rows,
                .kv = pooledCacheBytes(config, rows *| kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits)),
                .state = pooledCacheBytes(config, state_rows *| (statePerTokenBilled(config) +| head_state)),
                .head_kv = if (head) pooledCacheBytes(config, head_rows *| mtpHeadKvBytesPerToken(config)) else 0,
                .regrow = regrow(config, seq, max_tokens, kv_bits, chunk, warm),
            };
        }
    };

    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var prng = std.Random.DefaultPrng.init(0xb1115);
    const rnd = prng.random();
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    const seqs = [_]u64{ 1, 16, 257, 2048, edge - 1, edge, edge + 1, 65_536 };
    const ctx: u32 = 131_072;

    for (fx.all()) |base| {
        for ([_]bool{ false, true }) |on_engine| {
            var cfg = base.*;
            cfg.pinned_context = ctx;
            cooler_side.forTest(&cfg, on_engine);
            for ([_]u64{ 0, 4, 8, 16 }) |kv_bits| {
                for ([_]u64{ 0, 512, 2048 }) |chunk| {
                    for (seqs) |seq| {
                        const max_toks: u32 = @intCast(@min(@as(u64, ctx) - seq, @as(u64, 4096)));
                        const warms = [_]WarmPrefix{
                            .{},
                            .{ .mtp_on = true },
                            .{ .matched_tokens = @min(seq, 256), .capacity_tokens = 256, .will_donate = true },
                            .{ .matched_tokens = @min(seq, 1024), .capacity_tokens = seq + 1024, .mtp_on = true, .thought = true },
                        };
                        for (warms) |warm| {
                            const past = speculativeRowsPastEnd(&cfg, warm);
                            try t.expectEqual(
                                Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, kv_bits),
                                cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, kv_bits),
                            );
                            try t.expectEqual(
                                Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, null),
                                cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, null),
                            );
                            try t.expectEqual(
                                Naive.regrow(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                decodeRegrowBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            try t.expectEqual(
                                Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            try t.expectEqual(
                                Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            const terms = prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                            try t.expectEqual(
                                requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms),
                            );
                        }
                    }
                }
            }
            // Randomized fuzz sweep across arbitrary prompt, reply, chunk, kv_bits, and restored capacities.
            for (0..40) |_| {
                const seq: u64 = 1 + rnd.uintLessThan(u64, ctx);
                const max_toks: u32 = @intCast(rnd.uintLessThan(u64, @as(u64, ctx) - seq + 1));
                const bits_choices = [_]u64{ 0, 4, 8, 16 };
                const kv_bits = bits_choices[rnd.uintLessThan(usize, bits_choices.len)];
                const chunk = rnd.uintLessThan(u64, 4097);
                const matched = if (rnd.boolean()) rnd.uintLessThan(u64, seq + 1) else 0;
                const warm: WarmPrefix = .{
                    .matched_tokens = matched,
                    .capacity_tokens = if (matched > 0) rnd.uintLessThan(u64, ctx + 4096) else 0,
                    .will_donate = rnd.boolean(),
                    .mtp_on = rnd.boolean(),
                    .thought = rnd.boolean(),
                };
                try t.expectEqual(
                    Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                try t.expectEqual(
                    Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                const terms = prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                try t.expectEqual(
                    requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms),
                );
            }
        }
    }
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
        "",      "0",     "0.0",   "45.25", "45.00", "45.",  ".5",
        "-1",    "-0.5",  "+46",   "45_0",  "512.1", "513",  "abc",
        " 46",   "46 ",   "45.5.0", "1e2",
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
    try t.expectEqualStrings("46", formatTenthsGb(&buf, 460));
    try t.expectEqualStrings("45.5", formatTenthsGb(&buf, 455));
    try t.expectEqualStrings("0.5", formatTenthsGb(&buf, 5));
    try t.expectEqualStrings("46.0", formatTenthsGbDecimal(&buf, 460));
    try t.expectEqualStrings("45.5", formatTenthsGbDecimal(&buf, 455));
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

test "memoryBudgetBelowText and LoadMemoryRefusal .memory_budget knob format exact tenths and breakdowns" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    var buf: [1024]u8 = undefined;
    const floor: MemoryBudgetFloor = .{
        .min_tenths = 423,
        .total_need_bytes = memoryBudgetTenthsToBytes(423),
        .weights_and_scratch_bytes = 35 * gib,
        .cache_floor_bytes = 2 * gib,
        .serving_bytes = 5 * gib,
    };
    const flag_msg = memoryBudgetBelowText(&buf, 385, floor, .flag, false);
    try t.expect(std.mem.indexOf(u8, flag_msg, "--memory-budget-gb 42.3 or more") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "is 38.5") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "weights and scratch") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "expert cache floor") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "serving/KV/arena") != null);

    const setting_msg = memoryBudgetBelowText(&buf, 380, floor, .setting, false);
    try t.expect(std.mem.indexOf(u8, setting_msg, "Set Memory budget (GiB) (--memory-budget-gb) to 42.3 or more.") != null);

    const avail: SushiAvailable = .{ .bytes = 40 * gib, .free = 40 * gib, .gpu = 64 * gib };
    const refusal_flag = loadMemoryRefusalText(&buf, .{
        .needed = 46 * gib,
        .avail = avail,
        .wired_beside = 0,
        .knob = .{ .memory_budget = .{ .tenths = 460, .fits_tenths = 395, .from_flag = true } },
    });
    try t.expect(std.mem.indexOf(u8, refusal_flag, "Restart sushi with --memory-budget-gb 39.5 (it is 46;") != null);

    const refusal_stream = loadMemoryRefusalText(&buf, .{
        .needed = 64 * gib,
        .avail = avail,
        .wired_beside = 0,
        .stream_fits_tenths = 395,
    });
    try t.expect(std.mem.indexOf(u8, refusal_stream, "Memory budget (GiB) in this model's settings (--memory-budget-gb) to 39.5 or less") != null);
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
    var cfg = try model_mod.parseConfig(io, a, root);
    defer cfg.deinit(a);
    cfg.expert_quant_codebook = .spec1;
    @import("cooler_side.zig").forTest(&cfg, true);

    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    const assistant_bytes: u64 = 750 * 1024 * 1024;
    const geom: model_load.StreamingGeometry = .{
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
    const pack = model_load.packFromGeometry(&geom, &cfg, assistant_bytes);
    try t.expect(ledgerArch(&pack.streamed));
    const total_budget: u64 = 48 * gib;
    const ev = (try model_load.solveMemoryBudgetForPack(&pack, total_budget, false, 0, false)).fits;
    try t.expect(ev.breakdown.cooler_bytes >= BILL_MARGIN_BYTES);
    try t.expectEqual(ledgerBesideLoadBytes(&ev.config), ev.breakdown.cooler_bytes);

    // (a) Under .total_memory: Stage-1 eviction estimate MUST equal ev.breakdown.total_need_bytes (including cooler_bytes).
    const gate_total = (try model_load.resolveStreamedColdLoadGate(&pack, .total_memory, total_budget, false, false, false)).gate_bytes;
    try t.expectEqual(ev.breakdown.total_need_bytes, gate_total);

    // (b) Under .weights_only: Stage-1 eviction estimate MUST apply plan to a config copy and include ledgerBesideLoadBytes + assistant_bytes.
    const w_budget = ev.breakdown.weights_budget_bytes;
    const plan = try model_load.planFromPack(&pack, w_budget, false);
    var planned = pack.streamed;
    model_load.applyStreamingPlan(&planned, plan, w_budget);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const want_weights = loadRequirementBytes(&planned, resident, false, 0) +| ledgerBesideLoadBytes(&planned);
    const gate_weights = (try model_load.resolveStreamedColdLoadGate(&pack, .weights_only, w_budget, false, false, false)).gate_bytes;
    try t.expectEqual(want_weights, gate_weights);
    try t.expect(gate_weights >= resident +| ledgerBesideLoadBytes(&planned));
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

test "a load bills weights, then the larger of the measured warmup and the context bill" {
    try test_note.needArchs(&.{ "mimo2", "glm5" });
    const gib: u64 = 1 << 30;
    var f = try fixtures.LoadBillFixtures.init();
    defer f.deinit();
    // Flash-Next's MTP head load peaks above its resident bytes, so only an MTP-on load pays for it.
    try testing.expectEqual(44 * gib + gib / 8, loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    try testing.expectEqual(44 * gib + gib * 5 / 4, loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    try testing.expectEqual(90 * gib + gib / 4, loadRequirementBytes(&f.mimo, 90 * gib, true, 0));
    const glm_state = f.glm.ssmCheckpointBytes() + f.glm.qsaRingBytes() + (f.glm.kvBytesPerToken() + f.glm.qsaHistoryBytesPerToken()) * 1024;
    try testing.expect(glm_state > 0);
    try testing.expectEqual(90 * gib + glm_state + gib * 3 / 8, loadRequirementBytes(&f.glm, 90 * gib, false, 0));
    // A requested context's admission bill replaces the warmup once it is the larger: no request has allocated
    // during the warmup, and request admission bills that context again.
    try testing.expectEqual(44 * gib + 6 * gib, loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
    try testing.expectEqual(44 * gib + gib * 5 / 4, loadRequirementBytes(&f.qwen, 44 * gib, true, gib));
    try testing.expectEqual(44 * gib + gib * 9 / 4, loadRequirementBytes(&f.qwen, 44 * gib, true, gib * 9 / 4));
}

test "a streamed Flash-Next load bills no expert fill peak; MiMo and GLM keep theirs" {
    try test_note.needArchs(&.{"qwen4"});
    const fill: u64 = 1_848_000_000;
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = model_mod.ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&qwen, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&glm, fill));
}
