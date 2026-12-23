//! Pure-CPU Step-5 policy C-ABI exports (`sushi_step5_policy_*`).
//!
//! Exported by `step5_forward.o` under `-Dunits=true`, by `arch/registry.zig`'s `exportAlways()`
//! in monolithic/GPU tests, and by `arch/registry.zig`'s `exportHostAlways()` in MLX-free
//! host tests (`test-host-bills`, `test-host-core`). Strictly MLX/GPU-free!
const std = @import("std");
const io_util = @import("../io_util.zig");
const expert_plan = @import("../expert_plan_types.zig");
const kld_types = @import("../kld_types.zig");
const kld_lm = @import("../kld_layer_major.zig");
const unit_call = @import("../unit_call.zig");
const step5_config = @import("step5_config.zig");
const step5_bill = @import("step5_bill.zig");
const step5_stq = @import("step5_stq.zig");
const types = @import("step5_types.zig");
const fwd_call = @import("step5_forward_call.zig");

const batch_cap: u32 = 128;

fn layerSumsBytes(c: *const step5_config.Config, layer: usize) u64 {
    if (layer == c.num_hidden_layers) return 4 * @as(u64, c.hidden_size) * c.hidden_size;
    const h: u64 = c.hidden_size;
    const q: u64 = c.qSize();
    const s: u64 = if (c.isMoeLayer(layer)) c.share_expert_dim else c.intermediate_size;
    return 4 * (h * h + q * q + h * h + s * s);
}

fn sumsInFlight(c: *const step5_config.Config) u64 {
    var widest: u64 = 0;
    for (0..c.num_hidden_layers + 1) |l| widest = @max(widest, layerSumsBytes(c, l));
    return 5 * widest;
}

fn carriedPerWindow(c: *const step5_config.Config, rows: u64) u64 {
    return rows * @as(u64, c.hidden_size) * 4;
}

fn oneLayerStateBytes(c: *const step5_config.Config, rows: u64) u64 {
    const kv_row = step5_bill.kvRowBytes(c, 16);
    const sliding_state = @as(u64, c.sliding_window) * kv_row;
    const sc = c.sparse_config;
    const dsa_extra: u64 = if (sc.enabled and sc.region_block_size > 0 and sc.proxy_dim > 0)
        (rows / sc.region_block_size) * sc.proxy_dim + 2 * @as(u64, sc.region_block_size) * sc.proxy_dim * 2
    else
        0;
    const full_state = rows * kv_row + dsa_extra;
    return @max(full_state, sliding_state);
}

fn reserveBytes(c: *const step5_config.Config, rows: u64, window: u64) u64 {
    return window + oneLayerStateBytes(c, rows) + sumsInFlight(c) + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

pub const fns = struct {
    pub fn stqReadQuant(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) anyerror!types.Quant {
        return step5_stq.readQuant(io_util.local(io), allocator, dir_path);
    }

    pub fn layerMajorModeFromOpts(opts: kld_types.Options) anyerror!types.CaptureMode {
        const Mode = kld_lm.ModeWith(error.Step5CaptureLeanNeedsHeadRows);
        const m = try Mode.fromEnvAndOpts("SUSHI_STEP5_HEAD_ROWS", "SUSHI_STEP5_CAPTURE_LEAN", opts);
        return .{ .head_rows = m.head_rows, .lean = m.lean };
    }

    pub fn layerMajorFloorBudget(c: *const step5_config.Config, resident: u64, per_expert: u64, shape: expert_plan.quant.StoreShape) anyerror!u64 {
        const moe_layers: u64 = c.moeLayerCount();
        if (moe_layers == 0) return resident;
        const workspace = try expert_plan.workspaceBytes(@intCast(c.moe_num_experts), per_expert, shape);
        const selected = try std.math.mul(u64, @min(c.moe_top_k, c.moe_num_experts), per_expert);
        const min_slots = @max(@as(u64, 2), try std.math.divCeil(u64, shape.layer_floor_bytes, per_expert));
        const cache = try std.math.mul(u64, try std.math.mul(u64, min_slots, moe_layers), per_expert);
        return resident + workspace + selected + cache + shape.pool_bytes + shape.kept_bytes + expert_plan.BOUNCE_BYTES;
    }

    pub fn layerMajorBatchWindows(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64) anyerror!u32 {
        return kld_lm.batchWindows(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), batch_cap, error.Step5CaptureBudgetTooSmall);
    }

    pub fn layerMajorCheckBatch(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64, w: u32) anyerror!void {
        return kld_lm.checkBatch(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), rows, w, error.Step5CaptureBudgetExceeded);
    }
};

pub fn exportAll() void {
    comptime {
        unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
        unit_call.exportAll("sushi_step5_policy_", fns);
    }
}
