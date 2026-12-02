//! DeepSeek-V4.1's launch face (the `flags` slot of `arch.zig`): the launch flags it cannot act on and the borrow
//! hooks the server installs.
const std = @import("std");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const borrow = @import("dsv41_borrow.zig");
const dsv41_bill = @import("dsv41_bill.zig");
const drafter_rows = @import("../drafter_rows.zig");
const source = @import("dsv41_source.zig");
const arch_serve = @import("../arch/serve.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const log = @import("../log.zig");
const dsv41_loop = @import("dsv41_loop.zig");

pub const help = [_]flags.HelpChunk{
    .{ .before = "  --kv-quant", .text =
        \\  --loop <dir|off>    DeepSeek-V4.1 only: run a looped core export (loop.json,
        \\                      entry.safetensors, core/ and coda/ adapters) for
        \\                      --loop-depth passes, or 'off' to disable auto-loading
        \\                      a bundled adapter beside the binary. On MLX; route
        \\                      speculation, expert prefetch and DSpark verifies follow
        \\                      every pass.
        \\  --no-loop           DeepSeek-V4.1 only: disable bundled loop adapter
        \\                      auto-discovery and run the stock model.
        \\  --loop-depth <T>    Passes of the --loop core, 1..8 (default: 2 for a
        \\                      bundled adapter, else the export's trained passes; 1
        \\                      disables auto-load and runs stock unless the export is
        \\                      a control run).
        \\  --loopcd-omega <w>  With --loop past one pass: LoopCD-Hidden, 0..4 (default
        \\                      0, off). The coda reads the last pass's output pushed w
        \\                      further from the --loopcd-ref pass's, at its own RMS, on
        \\                      a thinking request's rows; a direct request runs the
        \\                      plain loop and skips the prefix cache. sushi kld takes
        \\                      it on every row.
        \\  --loopcd-ref <r>    LoopCD's reference pass: first, or prev (the pass before
        \\                      the last; the default).
        \\  --dspark-join <n>   DeepSeek-V4.1, a load that joins requests as rows: a
        \\                      DSpark request decodes as a plain row of the joined
        \\                      forward while n of the model's requests decode (itself
        \\                      included), 2..16 (default 3); fewer, it drafts alone.
        \\                      The same bytes either way.
        \\  --ds41-mlx-engine   DeepSeek-V4.1 only: decode on MLX instead of Sushi Cooler,
        \\                      the engine of our own (the default on an STQ pack
        \\                      with a matrix-unit GPU). An opt-out if Sushi Cooler
        \\                      misbehaves; report it at
        \\                      https://github.com/beamivalice/sushi/issues/new.
        \\                      Outranks the model's ds41_cooler setting.
        \\
    },
};

/// `--loop <dir|off>`, `--no-loop`, `--loop-depth T`, `--loopcd-omega w` and `--loopcd-ref r` (`dsv41_loop`), and `--dspark-join n`.
pub const options = [_]flags.Option{
    .{ .name = "--loop", .takes_value = true, .apply = dsv41_loop.applyDir, .expected = "expected a loop export directory containing loop.json, or 'off'; the export was refused", .boot_line = loopLine },
    .{ .name = "--no-loop", .takes_value = false, .apply = dsv41_loop.applyNoLoop },
    .{ .name = "--loop-depth", .takes_value = true, .apply = dsv41_loop.applyDepth, .expected = "expected a pass count in 1.." ++ std.fmt.comptimePrint("{d}", .{dsv41_loop.max_depth}) },
    .{ .name = "--loopcd-omega", .takes_value = true, .apply = dsv41_loop.applyCdOmega, .expected = "expected a LoopCD weight in 0.." ++ std.fmt.comptimePrint("{d}", .{dsv41_loop.max_cd_omega}), .boot_line = cdLine },
    .{ .name = "--loopcd-ref", .takes_value = true, .apply = dsv41_loop.applyCdRef, .expected = "expected first or prev" },
    .{ .name = "--dspark-join", .takes_value = true, .apply = applyDsparkJoin, .expected = "expected a request count in 2..16", .boot_line = joinLine },
};

pub var dspark_join_given = false;

/// `--dspark-join n`: 2..16, the most rows a joined forward carries (`dsv41_sched.rows_company_min`).
fn applyDsparkJoin(value: []const u8) bool {
    const n = std.fmt.parseInt(u8, value, 10) catch return false;
    if (n < 2 or n > 16) return false;
    @import("dsv41_sched.zig").rows_company_min = n;
    dspark_join_given = true;
    return true;
}

var join_line_buf: [192]u8 = undefined;

fn joinLine(config: *const model.ModelConfig, _: flags.LaunchFlagUse) ?[]const u8 {
    if (config.dsv41 == null or !dspark_join_given) return null;
    const n = @import("dsv41_sched.zig").rows_company_min;
    return std.fmt.bufPrint(&join_line_buf, "[dsv41] --dspark-join {d}: on a load that joins rows, a DSpark request decodes as a plain row while {d} of the model's requests decode", .{ n, n }) catch null;
}

var loop_line_buf: [std.fs.max_path_bytes + 128]u8 = undefined;

fn loopLine(config: *const model.ModelConfig, _: flags.LaunchFlagUse) ?[]const u8 {
    if (config.dsv41 == null) return null;
    const mt = dsv41_loop.meta orelse return null;
    if (dsv41_loop.auto_loaded) {
        return std.fmt.bufPrint(&loop_line_buf, "[dsv41] loop: auto-loaded bundled adapter {s} (depth={d})", .{ dsv41_loop.dir.?, dsv41_loop.depth() }) catch null;
    }
    return std.fmt.bufPrint(&loop_line_buf, "[dsv41] loop: layers {d}..{d} run {d} pass(es) ({d} trained, LoRA rounding {s}{s})", .{ mt.core_start, mt.core_end - 1, dsv41_loop.depth(), mt.passes, @tagName(mt.round), if (mt.control) ", control export" else "" }) catch null;
}

var cd_line_buf: [256]u8 = undefined;

fn cdLine(config: *const model.ModelConfig, _: flags.LaunchFlagUse) ?[]const u8 {
    if (config.dsv41 == null or dsv41_loop.cd_omega == 0) return null;
    return std.fmt.bufPrint(&cd_line_buf, "[dsv41] LoopCD-Hidden: w {d} from the {s} pass's output, on a thinking request's rows; a direct request runs the plain loop and neither restores nor stores a prefix-cache state", .{ dsv41_loop.cd_omega, @tagName(dsv41_loop.cd_ref) }) catch null;
}

pub const settings_kv_quant_ignored = "model-settings.json kv_quant is ignored on deepseek_v41 (no KV cache to quantize)";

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
    pub fn poolCapped(prev: u64) void {
        borrow.poolCapped(prev);
    }
    pub fn unloadModel(config: *const model.ModelConfig) void {
        borrow.unloadModelMlx(config);
    }
    pub fn enterVision(bill: u64, config: *const model.ModelConfig) void {
        borrow.enterVisionMlx(bill, config);
    }
    pub fn leaveVision(config: *const model.ModelConfig) void {
        borrow.leaveVisionMlx(config);
    }
    pub fn plannedBorrowBytes(config: *const model.ModelConfig, exl3: bool, cache_bytes: u64) u64 {
        const c = config.dsv41 orelse return 0;
        return borrow.plannedBytes(&c, exl3, cache_bytes);
    }
    pub fn loadLines(config: *const model.ModelConfig, ctx: arch_serve.LoadLog) void {
        const c = config.dsv41 orelse return;
        log.info("[dsv41] {d} bytes/token of compressed state\n", .{config.kvBytesPerToken()});
        if (config.drafterOn()) {
            log.info("[spec] DeepSeek-V4.1-Flash decodes with DSpark ({d} stages, block {d}, resident; {s}{s})\n", .{ c.n_mtp, c.dspark.block, ctx.mtp_source, if (c.widthExactLayout()) "" else "; fixed width: this layout is not width-exact" });
            if (depth_bounds.active.explicit()) {
                const range = drafter_rows.Range.of(depth_bounds.active, c.dspark.block);
                log.info("[spec] DSpark verifies {d}..{d} rows a round (--mtp-min-depth/--mtp-max-depth)\n", .{ range.min_rows, range.max_rows });
            }
        } else {
            const why: []const u8 = if (c.dspark.block == 0 or !source.shipsDspark(ctx.io, ctx.allocator, ctx.model_dir)) "no DSpark stages in this checkpoint" else "--no-mtp or model-settings mtp:false";
            log.info("[spec] DeepSeek-V4.1-Flash decodes with plain ticks ({s})\n", .{why});
        }
    }
};

/// A launch flag with nothing to act on here; null when every flag given applies.
pub fn refusal(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (use.kv_quant) return "--kv-quant has no effect on deepseek_v41: its compressed state is stored as the QAT round trips left it, so there is no KV cache to quantize; drop the flag";
    if (use.qwen_gdn_16) return "--qwen-gdn has no effect on deepseek_v41: it has no GatedDeltaNet layers; drop the flag";
    if (use.mtp_head_kv_quant) return "--mtp-head-kv-quant has no effect on deepseek_v41: its DSpark stages keep their own windows; drop the flag";
    if (dsv41_loop.refusal(if (config.dsv41) |c| c.layers else 0)) |why| return why;
    const block = if (config.dsv41) |c| c.dspark.block else 0;
    if (block > 0) {
        if (use.mtp_max_depth > block) return depthAboveBlock("--mtp-max-depth", use.mtp_max_depth, block);
        if (use.mtp_min_depth > block) return depthAboveBlock("--mtp-min-depth", use.mtp_min_depth, block);
    }
    return null;
}

var depth_refusal_buf: [160]u8 = undefined;

fn depthAboveBlock(flag: []const u8, given: u32, block: u32) []const u8 {
    return std.fmt.bufPrint(&depth_refusal_buf, "{s} {d} is above deepseek_v41's DSpark block of {d} drafts; use {d} or lower", .{ flag, given, block, block }) catch "an MTP depth flag is above deepseek_v41's DSpark block";
}
