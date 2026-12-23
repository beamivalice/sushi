//! Type-only C-ABI client for `step5_forward.o` (`src/step5/forward_unit.zig`).
//!
//! Imported by `step5.o` (`arch`, `step5_state`, `step5_plan`, `step5_prefix`, `step5_kld_capture`,
//! `step5_load`) so none of them statically `@import` the 16 forward/compute/kernel/offload/
//! layer-major files. Signatures are comptime-verified in `src/step5/forward_exports.zig` and
//! `src/step5/forward_host_policy_exports.zig` via `unit_call.verifySigs`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const expert_plan = @import("../expert_plan_types.zig");
const kld_types = @import("../kld_types.zig");
const kld_abi = @import("../kld_abi.zig");
const unit_call = @import("../unit_call.zig");
const step5_config = @import("step5_config.zig");
const types = @import("step5_types.zig");

/// Pure-CPU policy signatures (`sushi_step5_policy_*`), exported in both GPU units and MLX-free
/// host tests (`arch/registry.zig:exportHostAlways`).
pub const HostPolicySigs = struct {
    pub const stqReadQuant = fn (io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) anyerror!types.Quant;
    pub const layerMajorModeFromOpts = fn (opts: kld_types.Options) anyerror!types.CaptureMode;
    pub const layerMajorFloorBudget = fn (c: *const step5_config.Config, resident: u64, per_expert: u64, shape: expert_plan.quant.StoreShape) anyerror!u64;
    pub const layerMajorBatchWindows = fn (c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64) anyerror!u32;
    pub const layerMajorCheckBatch = fn (c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64, w: u32) anyerror!void;
};

/// GPU forward/offload/layer-major signatures (`sushi_step5_forward_*`).
pub const Sigs = struct {
    pub const attnForceNaxPtr = fn () *?bool;
    pub const fwdKernelsOnPtr = fn () *bool;

    // Offload runtime lifecycle & sidecars (single-owner `model_reg` in `step5_forward.o`)
    pub const offloadCreate = fn (gpa: std.mem.Allocator, opts: types.RuntimeOptions) anyerror!*types.OffloadRuntimeOpaque;
    pub const offloadDestroy = fn (rt: *types.OffloadRuntimeOpaque) void;
    pub const offloadRegisterForModel = fn (model_ptr: *const anyopaque, rt: *types.OffloadRuntimeOpaque) anyerror!void;
    pub const offloadUnregisterForModel = fn (model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque;
    pub const offloadRuntimeForModel = fn (model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque;
    pub const offloadAttachRequest = fn (req: *types.Request, rt: *types.OffloadRuntimeOpaque, req_slot: u8) anyerror!void;
    pub const offloadAttachModelRequests = fn (m: *types.Model, rt: *types.OffloadRuntimeOpaque) anyerror!void;
    pub const offloadResetRequest = fn (m: *types.Model, req: *types.Request) anyerror!void;
    pub const offloadResetCacheSeat = fn (m: *types.Model, seat: ?u8) anyerror!void;
    pub const offloadCanAccommodateConcurrency = fn (rt: *const types.OffloadRuntimeOpaque, new_conc: u32) bool;
    pub const offloadEnvelopeInfo = fn (m: *const types.Model) types.OffloadEnvelopeInfo;
    pub const offloadSnapshotRequest = fn (m: *types.Model, tier_root: []const u8, id: u64, pos: usize) anyerror!bool;
    pub const offloadRestoreSidecar = fn (m: *types.Model, kvp_dir: []const u8, tier_ctx: ?*anyopaque, id: u64, pos: usize, out_pin_owned: *bool) anyerror!bool;
    pub const offloadCommitKvp = fn (rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, entry_id: u64, s: api.Stream) anyerror!u64;
    pub const offloadRestoreKvp = fn (rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, req_gen: u32, entry_id: u64, prefix_tokens: usize, out_pages: *u32, out_hydrated: *u32) anyerror!void;

    // Layer-major offline calibration capture
    pub const layerMajorWindowBytes = fn (m: *types.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) anyerror!u64;
    pub const layerMajorRunLoaded = fn (a: std.mem.Allocator, io: std.Io, l: *kld_abi.LoadedOpaque, m: *types.Model, opts: kld_types.Options, batch: u32, chunk: usize, out: *kld_types.Out, mode: types.CaptureMode) anyerror!void;
};

inline fn callPolicy(comptime name: []const u8, args: anytype) @typeInfo(@field(HostPolicySigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_step5_policy_" ++ name, @field(HostPolicySigs, name), args);
}

inline fn call(comptime name: []const u8, args: anytype) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_step5_forward_" ++ name, @field(Sigs, name), args);
}

pub fn stqReadQuant(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !types.Quant {
    return callPolicy("stqReadQuant", .{ io, allocator, dir_path });
}

pub fn layerMajorModeFromOpts(opts: kld_types.Options) !types.CaptureMode {
    return callPolicy("layerMajorModeFromOpts", .{opts});
}

pub fn layerMajorFloorBudget(c: *const step5_config.Config, resident: u64, per_expert: u64, shape: expert_plan.quant.StoreShape) !u64 {
    return callPolicy("layerMajorFloorBudget", .{ c, resident, per_expert, shape });
}

pub fn layerMajorBatchWindows(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64) !u32 {
    return callPolicy("layerMajorBatchWindows", .{ c, budget, floor, rows, window });
}

pub fn layerMajorCheckBatch(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64, w: u32) !void {
    return callPolicy("layerMajorCheckBatch", .{ c, budget, floor, rows, window, w });
}

pub fn attnForceNaxPtr() *?bool {
    return call("attnForceNaxPtr", .{});
}

pub fn fwdKernelsOnPtr() *bool {
    return call("fwdKernelsOnPtr", .{});
}

pub fn offloadCreate(gpa: std.mem.Allocator, opts: types.RuntimeOptions) !*types.OffloadRuntimeOpaque {
    return call("offloadCreate", .{ gpa, opts });
}

pub fn offloadDestroy(rt: *types.OffloadRuntimeOpaque) void {
    call("offloadDestroy", .{rt});
}

pub fn offloadRegisterForModel(model_ptr: *const anyopaque, rt: *types.OffloadRuntimeOpaque) !void {
    return call("offloadRegisterForModel", .{ model_ptr, rt });
}

pub fn offloadUnregisterForModel(model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque {
    return call("offloadUnregisterForModel", .{model_ptr});
}

pub fn offloadRuntimeForModel(model_ptr: *const anyopaque) ?*types.OffloadRuntimeOpaque {
    return call("offloadRuntimeForModel", .{model_ptr});
}

pub fn offloadAttachRequest(req: *types.Request, rt: *types.OffloadRuntimeOpaque, req_slot: u8) !void {
    return call("offloadAttachRequest", .{ req, rt, req_slot });
}

pub fn offloadAttachModelRequests(m: *types.Model, rt: *types.OffloadRuntimeOpaque) !void {
    return call("offloadAttachModelRequests", .{ m, rt });
}

pub fn offloadResetRequest(m: *types.Model, req: *types.Request) !void {
    return call("offloadResetRequest", .{ m, req });
}

pub fn offloadResetCacheSeat(m: *types.Model, seat: ?u8) !void {
    return call("offloadResetCacheSeat", .{ m, seat });
}

pub fn offloadCanAccommodateConcurrency(rt: *const types.OffloadRuntimeOpaque, new_conc: u32) bool {
    return call("offloadCanAccommodateConcurrency", .{ rt, new_conc });
}

pub fn offloadEnvelopeInfo(m: *const types.Model) types.OffloadEnvelopeInfo {
    return call("offloadEnvelopeInfo", .{m});
}

pub fn offloadSnapshotRequest(m: *types.Model, tier_root: []const u8, id: u64, pos: usize) !bool {
    return call("offloadSnapshotRequest", .{ m, tier_root, id, pos });
}

pub fn offloadRestoreSidecar(m: *types.Model, kvp_dir: []const u8, tier_ctx: ?*anyopaque, id: u64, pos: usize, out_pin_owned: *bool) !bool {
    return call("offloadRestoreSidecar", .{ m, kvp_dir, tier_ctx, id, pos, out_pin_owned });
}

pub fn offloadCommitKvp(rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, entry_id: u64, s: api.Stream) !u64 {
    return call("offloadCommitKvp", .{ rt, states, cfg, req_slot, entry_id, s });
}

pub fn offloadRestoreKvp(rt: *types.OffloadRuntimeOpaque, states: []types.LayerState, cfg: *const step5_config.Config, req_slot: u8, req_gen: u32, entry_id: u64, prefix_tokens: usize, out_pages: *u32, out_hydrated: *u32) !void {
    return call("offloadRestoreKvp", .{ rt, states, cfg, req_slot, req_gen, entry_id, prefix_tokens, out_pages, out_hydrated });
}

pub fn layerMajorWindowBytes(m: *types.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) !u64 {
    return call("layerMajorWindowBytes", .{ m, gpa, rows, chunk });
}

pub fn layerMajorRunLoaded(a: std.mem.Allocator, io: std.Io, l: *kld_abi.LoadedOpaque, m: *types.Model, opts: kld_types.Options, batch: u32, chunk: usize, out: *kld_types.Out, mode: types.CaptureMode) !void {
    return call("layerMajorRunLoaded", .{ a, io, l, m, opts, batch, chunk, out, mode });
}
