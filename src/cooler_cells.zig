//! Process-wide Cooler-owned cells for `mtp_qmv.zig` and `arch/cooler_pipelines.zig`.
//!
//! Owned by `cooler.o` (`.cooler`) and kept strictly within Cooler's import closure
//! (`std`, `shared_cell.zig`, `tensor/types.zig`) so `cooler.o` stays free of `arch/*`
//! and `model.zig` while `sushi`, `bento`, and `libsushi_engine.dylib` all share a single instance.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const tensor_types = @import("tensor/types.zig");

// ── mtp_qmv.zig ──
pub const MtpQmvArm = enum { tile, s1x4, p4x8, p2x8 };
pub const MtpQmvKey = struct { dims: [8]c_int = @splat(0), ndim: usize, n: c_int, gs: c_int, side: u1 };
pub const MtpQmvEntry = struct { key: MtpQmvKey, arm: MtpQmvArm, cfg: tensor_types.MetalKernelConfig, k: c_int, tick: u64 };
pub const MtpQmvConfigTable = struct {
    entries: [256]MtpQmvEntry = undefined,
    count: usize = 0,
    tick: u64 = 0,
};
pub const mtp_qmv_config_table_cell = shared_cell.SharedOwned(.cooler, MtpQmvConfigTable, "mtp_qmv_config_table", .{});

// ── arch/cooler_pipelines.zig ──
/// Lazily initialized singleton pointer to `arch/cooler_pipelines.zig:SharedState`.
pub const arch_cooler_pipelines_state_ptr_cell = shared_cell.SharedOwned(.cooler, std.atomic.Value(?*anyopaque), "arch_cooler_pipelines_state_ptr", .init(null));

pub const cells = .{
    mtp_qmv_config_table_cell,
    arch_cooler_pipelines_state_ptr_cell,
};
