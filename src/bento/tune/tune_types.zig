//! Frozen shared interface for `bento tune` (native Zig + Metal E2E KL tuning).
//!
//! Architectural contract:
//! - Every shared module (`tune_plan`, `tune_dp`, `tune_optim`, `tune_export`, `tune_ops`,
//!   `tune_trainer`) is 100% model-agnostic and imports ONLY this interface.
//! - Each supported architecture lives in ONE self-contained file (`tune_<arch>.zig`)
//!   implementing `ArchAdapter`. Dropping an architecture requires only removing that
//!   single file plus its registration line in `root.zig`, `tune_trainer.zig`, and `build.zig`.
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;

pub const ParamGroup = enum(u8) {
    experts,
    banks,
    norms,
    hc,
    group_scales,
    router,
};

pub const ParamKind = enum(u8) {
    rel_f16_scale, // eff = f16r(base * (1 + d)), stored F16
    rel_bf16_norm, // eff = bf16r(base * (1 + d)), stored BF16
    rel_f32, // eff = base * (1 + d), stored F32 (sinks, hc scale/base)
    abs_f32_group_scale, // init 1.0, folded into expert svh before F16 rounding
    add_bf16_router, // eff = bf16r(base + d), stored BF16
    add_f32_router, // eff = base + d, stored F32
};

pub const GroupMask = packed struct(u8) {
    experts: bool = true, // 'e'
    banks: bool = true, // 'b'
    norms: bool = true, // 'n' (includes sinks 's')
    hc: bool = false, // 'h'
    group_scales: bool = false, // 'g'
    router: bool = false, // 'r'
    _pad: u2 = 0,

    pub fn parse(spec: []const u8) error{InvalidGroupMask}!GroupMask {
        if (spec.len == 0) return error.InvalidGroupMask;
        var mask = GroupMask{ .experts = false, .banks = false, .norms = false };
        for (spec) |c| {
            switch (c) {
                'e' => mask.experts = true,
                'b' => mask.banks = true,
                'n' => mask.norms = true,
                'h' => mask.hc = true,
                'g' => mask.group_scales = true,
                'r' => mask.router = true,
                else => return error.InvalidGroupMask,
            }
        }
        return mask;
    }

    pub fn formatShort(self: GroupMask, buf: *[6]u8) []const u8 {
        var n: usize = 0;
        if (self.experts) {
            buf[n] = 'e';
            n += 1;
        }
        if (self.banks) {
            buf[n] = 'b';
            n += 1;
        }
        if (self.norms) {
            buf[n] = 'n';
            n += 1;
        }
        if (self.hc) {
            buf[n] = 'h';
            n += 1;
        }
        if (self.group_scales) {
            buf[n] = 'g';
            n += 1;
        }
        if (self.router) {
            buf[n] = 'r';
            n += 1;
        }
        return buf[0..n];
    }

    pub fn includes(self: GroupMask, group: ParamGroup) bool {
        return switch (group) {
            .experts => self.experts,
            .banks => self.banks,
            .norms => self.norms,
            .hc => self.hc,
            .group_scales => self.group_scales,
            .router => self.router,
        };
    }
};

pub const LrSchedule = enum { cosine, constant };
pub const TuneMode = enum { run, preflight, probe, write };
pub const ExportWhich = enum { auto, best, final, best_scored, eigen_swa };

pub const TuneConfig = struct {
    mode: TuneMode = .run,
    pack_dir: []const u8 = "",
    source_dir: []const u8 = "",
    plan_dir: []const u8 = "",
    work_dir: []const u8 = "",
    out_dir: []const u8 = "",
    eval_fixture: []const u8 = "",
    json_out: []const u8 = "",
    export_which: ExportWhich = .auto,
    dp_world: u32 = 1,
    dp_rank: u32 = 0,
    dp_master: []const u8 = "",
    dp_timeout_s: f64 = 120.0,
    epochs: u32 = 1,
    max_steps: u32 = 0,
    evals_per_epoch: u32 = 4,
    lr: f32 = 2e-4,
    trunk_lr: f32 = 1e-4,
    norm_lr: f32 = 2e-4,
    group_scale_lr: f32 = 5e-4,
    router_lr: f32 = 1e-5,
    weight_decay: f32 = 0.0,
    lr_schedule: LrSchedule = .cosine,
    groups: GroupMask = .{},
    soft_coverage_tau: f64 = 0.0,
    min_expert_tokens: u64 = 1024,
    coverage_stride: u32 = 4,
    cotangent_target: f32 = 64.0,
    batch_tokens: usize = 8192,
    eval_batch_tokens: usize = 16384,
    val_windows: usize = 8,
    head_chunk: usize = 1024,
    checkpoint_every: u32 = 0,
    seed: u64 = 0,
    min_free_gb: f64 = 30.0,
    /// null = auto (`recommendedMaxWorkingSetSize - 60 GiB`), 0 = pure streaming.
    resident_codes_gb: ?f64 = null,
    probe_window: usize = 0,
    /// Opt-in AdamW curvature-conditioned Eigen-SWA trailing EMA evaluation/candidate.
    eigen_swa: bool = false,
    /// Test-only: force pure-CPU reference path in `tune_ops`.
    force_cpu: bool = false,

    /// Omit default `eigen_swa == false` from JSON so existing `run.json` manifests stay byte-identical.
    pub fn jsonStringify(self: @This(), jws: anytype) !void {
        try jws.beginObject();
        inline for (@typeInfo(@This()).@"struct".field_names) |name| {
            const emit = if (comptime std.mem.eql(u8, name, "eigen_swa")) self.eigen_swa else true;
            if (emit) {
                try jws.objectField(name);
                try jws.write(@field(self, name));
            }
        }
        try jws.endObject();
    }

    pub fn lrForGroup(self: *const TuneConfig, group: ParamGroup) f32 {
        return switch (group) {
            .experts => self.lr,
            .banks => self.trunk_lr,
            .norms, .hc => self.norm_lr,
            .group_scales => self.group_scale_lr,
            .router => self.router_lr,
        };
    }
};

pub const ParamSpec = struct {
    unit_idx: u32,
    key: []const u8,
    tensor_name: []const u8,
    group: ParamGroup,
    kind: ParamKind,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: u8 = 1,
    numel: usize,
};

pub const ParamBuf = struct {
    data: []f32,

    pub fn deinit(self: *ParamBuf, a: std.mem.Allocator) void {
        a.free(self.data);
    }
};

pub const OwnedPatch = struct {
    tensor_name: []u8,
    dtype: []const u8, // "F16" | "BF16" | "F32"
    shape: [4]usize,
    ndim: u8,
    bytes: []u8,

    pub fn deinit(self: *OwnedPatch, a: std.mem.Allocator) void {
        a.free(self.tensor_name);
        a.free(self.bytes);
    }
};

pub const BatchView = struct {
    batch_size: usize,
    seq_len: usize,
    tokens: []const u32, // [total_tokens]
    teacher_top_bf16: []const u16, // [total_tokens * hidden_dim]
    hidden_dim: usize,
    /// Optional per-window token lengths for ragged super-batches (`sum == tokens.len`).
    /// Empty means uniform (`batch_size * seq_len == tokens.len`).
    win_lens: []const usize = &.{},
};

pub const OwnedBatch = struct {
    view: BatchView,
    tokens_owned: []u32,
    top_owned: []u16,
    win_lens_owned: []usize = &.{},

    pub fn deinit(self: *OwnedBatch, a: std.mem.Allocator) void {
        a.free(self.tokens_owned);
        a.free(self.top_owned);
        if (self.win_lens_owned.len > 0) a.free(self.win_lens_owned);
    }
};

pub const PlanRef = struct {
    ptr: *const anyopaque,
    loadBatch: *const fn (ptr: *const anyopaque, a: std.mem.Allocator, window_indices: []const usize) anyerror!OwnedBatch,
    loadBatchRagged: ?*const fn (ptr: *const anyopaque, a: std.mem.Allocator, window_indices: []const usize) anyerror!OwnedBatch = null,
    windowCount: *const fn (ptr: *const anyopaque) usize,
    windowTokens: *const fn (ptr: *const anyopaque, idx: usize) usize,
};

pub const CoverageResult = struct {
    n_layers: usize,
    n_experts: usize,
    counts: []u64, // [n_layers * n_experts]
    train_kl: f64,
    tokens_evaluated: u64,

    pub fn deinit(self: *CoverageResult, a: std.mem.Allocator) void {
        a.free(self.counts);
    }
};

pub const EvalResult = struct {
    kl_sum: f64,
    n_tokens: u64,

    pub fn mean(self: EvalResult) f64 {
        if (self.n_tokens == 0) return 0.0;
        return self.kl_sum / @as(f64, @floatFromInt(self.n_tokens));
    }
};

pub const StageTimes = struct {
    forward_s: f64 = 0,
    head_s: f64 = 0,
    backward_s: f64 = 0,
    unscale_s: f64 = 0,
    codes_wait_s: f64 = 0,
    dp_sync_s: f64 = 0,
};

pub const GradStepResult = struct {
    mean_kl: f64,
    n_tokens: u64,
    stage: StageTimes = .{},
};

pub const PreflightInfo = struct {
    n_layers: usize,
    hidden_dim: usize,
    tuned_tensors_in_pack: usize,
    shards_rewritten_bytes: u64,
};

pub const ArchVTable = struct {
    deinit: *const fn (ptr: *anyopaque) void,
    hiddenDim: *const fn (ptr: *anyopaque) usize,
    numLayers: *const fn (ptr: *anyopaque) usize,
    numExperts: *const fn (ptr: *anyopaque) usize,
    numUnits: *const fn (ptr: *anyopaque) usize,
    paramSpecs: *const fn (ptr: *anyopaque) []const ParamSpec,
    initParams: *const fn (ptr: *anyopaque, a: std.mem.Allocator) anyerror![]ParamBuf,
    setCoverageWeights: *const fn (ptr: *anyopaque, weights_f32: []const f32) anyerror!void,
    coveragePass: *const fn (ptr: *anyopaque, plan: PlanRef, window_indices: []const usize, eval_batch_tokens: usize, head_chunk: usize) anyerror!CoverageResult,
    evalLoss: *const fn (ptr: *anyopaque, params: []const ParamBuf, plan: PlanRef, batches: []const []const usize, head_chunk: usize) anyerror!EvalResult,
    forwardLossAndGrads: *const fn (ptr: *anyopaque, params: []const ParamBuf, batch: BatchView, head_chunk: usize, cotangent_target: f32, grads_out: []ParamBuf) anyerror!GradStepResult,
    buildStoredPatches: *const fn (ptr: *anyopaque, a: std.mem.Allocator, params: []const ParamBuf) anyerror![]OwnedPatch,
    preflight: *const fn (ptr: *anyopaque, a: std.mem.Allocator, plan: PlanRef, val_windows: usize) anyerror!PreflightInfo,
    teacherHeadSha256: *const fn (ptr: *anyopaque) [32]u8,
    /// Optional: returns `*tune_ops.Ops` as an opaque pointer when the adapter owns a Metal GPU context.
    gpuOps: ?*const fn (ptr: *anyopaque) ?*anyopaque = null,
    /// Optional: initializes caller-owned `ParamBuf` slices in-place (zero extra copy when backed by a unified slab).
    initParamsInto: ?*const fn (ptr: *anyopaque, out: []ParamBuf) anyerror!void = null,
    /// True when the adapter accepts variable-length windows packed contiguously via `BatchView.win_lens`.
    supports_ragged_batches: bool = false,
};

pub const ArchAdapter = struct {
    ptr: *anyopaque,
    vtable: *const ArchVTable,

    pub fn deinit(self: ArchAdapter) void {
        self.vtable.deinit(self.ptr);
    }
    pub fn hiddenDim(self: ArchAdapter) usize {
        return self.vtable.hiddenDim(self.ptr);
    }
    pub fn numLayers(self: ArchAdapter) usize {
        return self.vtable.numLayers(self.ptr);
    }
    pub fn numExperts(self: ArchAdapter) usize {
        return self.vtable.numExperts(self.ptr);
    }
    pub fn numUnits(self: ArchAdapter) usize {
        return self.vtable.numUnits(self.ptr);
    }
    pub fn paramSpecs(self: ArchAdapter) []const ParamSpec {
        return self.vtable.paramSpecs(self.ptr);
    }
    pub fn initParams(self: ArchAdapter, a: std.mem.Allocator) ![]ParamBuf {
        return self.vtable.initParams(self.ptr, a);
    }
    pub fn setCoverageWeights(self: ArchAdapter, weights_f32: []const f32) !void {
        return self.vtable.setCoverageWeights(self.ptr, weights_f32);
    }
    pub fn coveragePass(self: ArchAdapter, plan: PlanRef, window_indices: []const usize, eval_batch_tokens: usize, head_chunk: usize) !CoverageResult {
        return self.vtable.coveragePass(self.ptr, plan, window_indices, eval_batch_tokens, head_chunk);
    }
    pub fn evalLoss(self: ArchAdapter, params: []const ParamBuf, plan: PlanRef, batches: []const []const usize, head_chunk: usize) !EvalResult {
        return self.vtable.evalLoss(self.ptr, params, plan, batches, head_chunk);
    }
    pub fn forwardLossAndGrads(self: ArchAdapter, params: []const ParamBuf, batch: BatchView, head_chunk: usize, cotangent_target: f32, grads_out: []ParamBuf) !GradStepResult {
        return self.vtable.forwardLossAndGrads(self.ptr, params, batch, head_chunk, cotangent_target, grads_out);
    }
    pub fn buildStoredPatches(self: ArchAdapter, a: std.mem.Allocator, params: []const ParamBuf) ![]OwnedPatch {
        return self.vtable.buildStoredPatches(self.ptr, a, params);
    }
    pub fn preflight(self: ArchAdapter, a: std.mem.Allocator, plan: PlanRef, val_windows: usize) !PreflightInfo {
        return self.vtable.preflight(self.ptr, a, plan, val_windows);
    }
    pub fn teacherHeadSha256(self: ArchAdapter) [32]u8 {
        return self.vtable.teacherHeadSha256(self.ptr);
    }
    pub fn gpuOps(self: ArchAdapter) ?*anyopaque {
        if (self.vtable.gpuOps) |f| return f(self.ptr);
        return null;
    }
    pub fn initParamsInto(self: ArchAdapter, out: []ParamBuf) !void {
        if (self.vtable.initParamsInto) |f| return f(self.ptr, out);
        return error.UnsupportedOperation;
    }
};

pub fn freeParamBufs(a: std.mem.Allocator, bufs: []ParamBuf) void {
    for (bufs) |*b| b.deinit(a);
    a.free(bufs);
}

pub fn freeOwnedPatches(a: std.mem.Allocator, patches: []OwnedPatch) void {
    for (patches) |*p| p.deinit(a);
    a.free(patches);
}

test "tune_host: GroupMask parse and format round trip" {
    const testing = std.testing;
    const m = try GroupMask.parse("ebnhgr");
    var buf: [6]u8 = undefined;
    try testing.expectEqualStrings("ebnhgr", m.formatShort(&buf));
    try testing.expect(m.includes(.experts));
    try testing.expect(m.includes(.router));
    try expectError(error.InvalidGroupMask, GroupMask.parse(""));
    try expectError(error.InvalidGroupMask, GroupMask.parse("ebz"));
}
