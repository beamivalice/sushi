//! DeepSeek-V4.1's launch face (the `flags` slot of `arch.zig`): the launch flags it cannot act on and the borrow
//! hooks the server installs.
const std = @import("std");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const borrow = @import("dsv41_borrow.zig");
const dsv41_bill = @import("dsv41_bill.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const dsv41_lora = @import("dsv41_lora.zig");
const drafter_rows = @import("../drafter_rows.zig");
const source = @import("dsv41_source.zig");
const arch_serve = @import("../arch/handle.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const log = @import("../log.zig");

pub fn cacheGeometry(config: *const model.ModelConfig) flags.CacheGeometry {
    const c = dsv41_config.ofPtr(config) orelse return .{};
    const store = @import("../engram_store_types.zig");
    const status = @import("../status.zig");
    const headroom = dsv41_bill.engramHeadroomBytes(config);
    const plan = store.hostPlanWith(c.engram, headroom, .{});
    const scale_bytes = store.scaleBytes(c.engram);
    const auto_scales = scale_bytes != 0 and store.autoDefaultsForMem(status.getTotalMemBytes()).resident_scales;
    return .{ .rows = c.engram.rows, .width = c.engram.head_dim, .sdim = c.engram.head_dim / 32, .scale_bytes = scale_bytes, .auto_rows = plan.cache_rows_per_table, .can_keep_scales = auto_scales };
}

pub fn engramKind(config: *const model.ModelConfig) flags.EngramKind {
    const c = dsv41_config.ofPtr(config) orelse return .none;
    return if (c.engram.n > 0) .scaled else .none;
}

/// DeepSeek-V4.1 accepts `--loop*` launch flags via the arch-flags capability seam.
pub const supports_loop = true;
/// DeepSeek-V4.1 supports token-level adaptive early exit (`--loop-exit-cos` / `loop_exit_cos`).
pub const supports_loop_exit = true;
pub const default_loop_depth: u32 = dsv41_loop.default_depth;
pub const default_loop_cd_omega: f32 = dsv41_loop.default_cd_omega;

pub const help = [_]flags.HelpChunk{};

pub const kv_quant_choices = [_][]const u8{"8"};

pub fn kvQuantRequestRefusal(kv: @import("../kv_quant_config.zig").KVQuantConfig) ?[]const u8 {
    if (dsv41_config.Config.acceptsKvQuant(kv)) return null;
    return "deepseek_v41 only supports --kv-quant 8 (sym_i8_gs16 compressed KV) or omitting --kv-quant (stock NVFP4); drop or change the flag";
}

pub fn kvFormat(config: *const model.ModelConfig) ?[]const u8 {
    const c = dsv41_config.ofPtr(config) orelse return null;
    return c.kvFormat();
}

pub fn configureKv(config: *model.ModelConfig, explicit: ?@import("../kv_quant_config.zig").KVQuantConfig) void {
    const c = dsv41_config.ofMut(config) orelse return;
    c.comp_i8 = if (explicit) |kv| kvQuantRequestRefusal(kv) == null else false;
    c.comp_i8_group = dsv41_config.default_sym_i8_group;
    c.comp_i8_keep_fp4_qat = c.comp_i8 and @import("../io_util.zig").diagEnvOn("SUSHI_DSV41_I8_KEEP_FP4_QAT");
}

pub const serve = struct {
    /// The borrow pool sizes itself against the engine's headroom and the MLX pool cap.
    pub fn install(pool_ram_cap: u64) void {
        borrow.headroom_fn = &dsv41_bill.dsv41Headroom;
        borrow.pool_ram_cap = pool_ram_cap;
    }
    pub fn uninstall() void {
        borrow.headroom_fn = null;
        borrow.pool_ram_cap = 0;
    }
    pub fn unloadModel(config: *const model.ModelConfig) void {
        if (!@import("../billing/ledger_plan.zig").ledgerArch(config)) borrow.unloadModel(config);
    }
    pub fn enterVision(bill: u64, config: *const model.ModelConfig) void {
        if (!@import("../billing/ledger_plan.zig").ledgerArch(config)) borrow.enterVision(bill, config);
    }
    pub fn leaveVision(config: *const model.ModelConfig) void {
        if (!@import("../billing/ledger_plan.zig").ledgerArch(config)) borrow.leaveVision(config);
    }
    pub fn plannedBorrowBytes(config: *const model.ModelConfig, exl3: bool, cache_bytes: u64) u64 {
        const c = dsv41_config.ofPtr(config) orelse return 0;
        return borrow.plannedBytes(c, exl3, cache_bytes);
    }
    pub fn loadLines(config: *const model.ModelConfig, ctx: arch_serve.LoadLog) void {
        const c = dsv41_config.ofPtr(config) orelse return;
        log.info("[dsv41] {d} bytes/token of compressed state\n", .{config.kvBytesPerToken()});
        if (c.comp_i8) {
            const qat_tag: []const u8 = if (c.comp_i8_keep_fp4_qat) "fp4_qat kept" else "fp4_qat skipped";
            log.info("[dsv41] compressed KV: sym_i8_gs{d} ({d} B/row, {s})\n", .{ c.comp_i8_group, c.compRowBytesFor(), qat_tag });
        }
        if (config.drafterOn()) {
            log.info("[spec] DeepSeek-V4.1-Flash decodes with DSpark ({d} stages, block {d}, resident; {s}{s})\n", .{ c.n_mtp, c.dspark.block, ctx.mtp_source, if (c.widthExactLayout()) "" else "; fixed width: this layout is not width-exact" });
            if (depth_bounds.shared().active.explicit()) {
                const range = drafter_rows.Range.of(depth_bounds.shared().active, c.dspark.block);
                log.info("[spec] DSpark verifies {d}..{d} rows a round (--mtp-min-depth/--mtp-max-depth)\n", .{ range.min_rows, range.max_rows });
            }
        } else {
            const why: []const u8 = if (c.dspark.block == 0 or !source.shipsDspark(ctx.io, ctx.allocator, ctx.model_dir)) "no DSpark stages in this checkpoint" else "--no-mtp or model-settings mtp:false";
            log.info("[spec] DeepSeek-V4.1-Flash decodes with plain ticks ({s})\n", .{why});
        }
        if (config.loop.active) {
            const drm_tag: []const u8 = if (config.loop.delta_rms_match) ", delta_rms_match" else "";
            if (config.loop.exit_cos > 0 and config.loop.exit_cos < @import("../loop_spec.zig").default_exit_cos) {
                log.info("[dsv41] loop: active at depth {d} ({d} trained, {d} extra ring(s), cd_omega={d:.2}, exit_cos={d:.3}{s})\n", .{
                    config.loop.depth,
                    config.loop.trained_passes,
                    c.loopExtraLayers(),
                    config.loop.cd_omega,
                    config.loop.exit_cos,
                    drm_tag,
                });
            } else {
                log.info("[dsv41] loop: active at depth {d} ({d} trained, {d} extra ring(s), cd_omega={d:.2}{s})\n", .{
                    config.loop.depth,
                    config.loop.trained_passes,
                    c.loopExtraLayers(),
                    config.loop.cd_omega,
                    drm_tag,
                });
            }
        }
    }
};

/// Formats the `[dsv41] loop:` boot log line for a DeepSeek-V4.1 load; returns null for any non-DeepSeek config
/// or whenever looping is off.
pub fn loopBootLine(config: *const model.ModelConfig, use: flags.LaunchFlagUse, meta_opt: ?dsv41_loop.Meta, buf: []u8) ?[]const u8 {
    if (dsv41_config.ofPtr(config) == null or !use.loop.isRequested()) return null;
    const mt = meta_opt orelse return null;
    const eff_depth = mt.effectiveDepth(use.loop);
    return std.fmt.bufPrint(
        buf,
        "[dsv41] loop: layers {d}..{d} run {d} pass(es) ({d} trained, LoRA rounding {s}{s}{s})",
        .{
            mt.core_start,
            mt.core_end - 1,
            eff_depth,
            mt.passes,
            @tagName(mt.round),
            if (mt.delta_rms_match) ", delta_rms_match" else "",
            if (mt.control) ", control export" else "",
        },
    ) catch null;
}

/// Probes planned DeepSeek-V4.1 loop export geometry and header-only resident bytes (including verified
/// `folded_trunk.safetensors` and `folded_dspark.safetensors` `rate_n` for pre-load pipeline manifest `scopeKey`)
/// BEFORE streaming budget solving, Stage-1 eviction, preflight, pipeline preload, and `memory-bill`.
pub fn probeLoop(io: std.Io, config: *model.ModelConfig, model_dir: []const u8, enabled: bool) void {
    if (config.loop.active) return;
    config.loop.folded_rate_n = 0;
    config.loop.folded_dspark_rate_n = 0;
    config.loop.folded_dspark_has_extras = false;
    config.loop.folded_dspark_block_size = 0;
    config.loop.delta_rms_match = false;
    if (dsv41_config.ofMut(config)) |c| c.setLoopStats(0, 0);
    if (!enabled or !config.loop.spec.isRequested()) return;
    const gpa = std.heap.c_allocator;
    const dir_opt = dsv41_loop.resolveDirForSpec(gpa, io, model_dir, config.loop.spec) catch return;
    const dir = dir_opt orelse return;
    defer gpa.free(dir);
    const mt = dsv41_loop.readMetaFromDir(gpa, io, dir) catch return;
    const n_layers: usize = if (dsv41_config.ofPtr(config)) |c| c.layers else config.num_hidden_layers;
    if (dsv41_loop.refusal(config.loop.spec, mt, n_layers) != null) return;
    const eff_depth: u32 = mt.effectiveDepth(config.loop.spec);
    const planned = eff_depth >= 2 or mt.control;
    const extra_layers: u32 = std.math.cast(u32, dsv41_loop.extraLayers(mt, eff_depth)) orelse return;
    var folded_rate_n: u32 = 0;
    var folded_dspark_rate_n: u32 = 0;
    var folded_dspark_has_extras = false;
    var folded_dspark_block_size: u32 = 0;
    const resident = if (planned) blk: {
        if (dsv41_config.ofMut(config)) |c| {
            const est = dsv41_loop.estimateResidentBytesForLoad(
                gpa,
                io,
                dir,
                model_dir,
                mt,
                dsv41_lora.Geometry.of(c),
                c.trunk_dec != null,
            ) catch break :blk 0;
            folded_rate_n = est.folded_rate_n;
            if (eff_depth > 1 and c.trunk_dec != null and c.dspark.block > 0 and c.n_mtp > 0 and !dsv41_bill.tpActiveForConfig(config)) {
                if (dsv41_loop.probeFoldedDspark(gpa, io, dir, model_dir, dsv41_loop.DsparkGeometry.of(c))) |dp| {
                    folded_dspark_rate_n = dp.rate_n;
                    folded_dspark_has_extras = dp.has_extras;
                    folded_dspark_block_size = @min(dp.block_size, @import("dsv41_config.zig").max_block);
                }
            }
            break :blk est.resident_bytes;
        }
        break :blk dsv41_loop.estimateResidentBytesFromDir(gpa, io, dir, mt) catch 0;
    } else 0;
    config.loop.planned_active = planned;
    config.loop.probed = true;
    config.loop.depth = eff_depth;
    config.loop.trained_passes = mt.passes;
    config.loop.core_start = mt.core_start;
    config.loop.core_end = mt.core_end;
    config.loop.resident_bytes = resident;
    config.loop.folded_rate_n = folded_rate_n;
    config.loop.folded_dspark_rate_n = folded_dspark_rate_n;
    config.loop.folded_dspark_has_extras = folded_dspark_has_extras;
    config.loop.folded_dspark_block_size = folded_dspark_block_size;
    config.loop.delta_rms_match = mt.delta_rms_match;
    config.loop.cd_omega = mt.effectiveCdOmega(config.loop.spec, eff_depth);
    config.loop.cd_ref = mt.effectiveCdRef(config.loop.spec);
    if (dsv41_config.ofMut(config)) |c| c.setLoopStats(extra_layers, resident);
}

/// A launch flag with nothing to act on here; null when every flag given applies.
pub fn refusal(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if ((config.kv_offload_active or use.kv_offload) and (use.kv_quant or config.overrides.kv_quant != null))
        return "deepseek_v41 compressed int8 KV is incompatible with SSD KV offload";
    if (use.qwen_gdn_16) return "--qwen-gdn has no effect on deepseek_v41: it has no GatedDeltaNet layers; drop the flag";
    if (use.mtp_head_kv_quant) return "--mtp-head-kv-quant has no effect on deepseek_v41: its DSpark stages keep their own windows; drop the flag";
    if (dsv41_loop.refusal(use.loop, null, if (dsv41_config.ofPtr(config)) |c| c.layers else 0)) |why| return why;
    if (use.loop.exit_cos < @import("../loop_spec.zig").default_exit_cos) if (use.loop.depth) |d| if (d < 3) {
        return "--loop-exit-cos acts after pass 1: it needs --loop-depth 3 or more";
    };
    return null;
}

/// Maximum DSpark draft count supported on this checkpoint; null when DSpark is absent.
pub fn mtpDepthCap(config: *const model.ModelConfig) ?flags.MtpDepthCap {
    const c = dsv41_config.ofPtr(config) orelse return null;
    if (c.dspark.block == 0) return null;
    const raw_block = if (config.loop.folded_dspark_block_size > 0) config.loop.folded_dspark_block_size else c.dspark.block;
    const eff_block = @min(raw_block, @import("dsv41_config.zig").max_block);
    return .{ .max_depth = eff_block, .label = "deepseek_v41's DSpark block" };
}
