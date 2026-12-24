//! Layer-major DeepSeek-V4.1 calibration capture: `sushi kld capture --layer-major --tokens 1` on a `deepseek_v41`
//! checkpoint. A batch of windows runs layer 0, then layer 1, and so on, so the 289 GB of streamed FP4 experts are read
//! once per batch (one pinned union per layer), never once per window. Next to the standard one-row fixture it writes
//! what a quantizer needs, in `<out>/calib/`:
//!   mlp-in-LL.bf16     the FFN input every routed and shared expert of layer LL reads, [tokens, dim] bf16
//!   route-LL.u16       the router's top-k expert ids per token, route-w-LL.f32 the weights it applied
//!   trunk-LL.safetensors  X^T X of the input of every trunk linear of layer LL, f32, summed over all tokens
//!   trunk-head.safetensors  the same for the head
//!   imatrix.safetensors   the per-expert second moments (`SUSHI_IMATRIX_OUT` names another file)
//!   dspark-in-LL.bf16  the mean of the hc copies entering each DSpark target layer, [tokens, dim] bf16
//!   tokens.bin         the window token ids (u32), whose lengths `windows.jsonl` records
//!   head-in.bf16       on by default (`SUSHI_DSV41_HEAD_ROWS=0|false|off` or `--no-head-rows` disables it): the array
//!                      the head multiplies for every row, the final RMSNorm output after the last hyper-connection
//!                      collapse, [tokens, dim] bf16 (the engine's own activation dtype, so the rounding is the
//!                      forward's, not the file's); head(row) is the teacher's logits
//! `SUSHI_DSV41_CAPTURE_LEAN=1` (requires head rows enabled) writes nothing but tokens.bin, windows.jsonl, the one-row
//! fixture, layout.json and head-in.bf16: no mlp-in, route, trunk sums, imatrix or dspark-in, and none of their GPU work.
//! Rows are appended in window order; a window commits (windows.jsonl) only after every file of its batch is synced,
//! and a rerun of the same command truncates to the committed windows and continues.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const kld = @import("../kld.zig");
const fixture_mod = @import("../kld_fixture.zig");
const dsv = @import("dsv41_forward_call.zig");
const dsv_fwd = @import("dsv41_forward_call.zig");
const dsv_w = @import("dsv41_types.zig");
const dsv_store = @import("dsv41_store.zig");
const dsv_test = @import("dsv41_fixture_io.zig");
const dsv_cfg = @import("dsv41_config.zig");
const dsv_stream = @import("dsv41_forward_call.zig");
const dsv_source = @import("dsv41_source.zig");
const sc_mod = @import("dsv41_scope.zig");
const imatrix_capture = @import("../imatrix.zig");
const trunk_mod = @import("../trunk.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const expert_plan = @import("../expert_plan_types.zig");
const expert_metrics = @import("../expert_stream_types.zig");
const util = @import("../kld_capture_util.zig");
const kld_calib = @import("../kld_calib.zig");
const kld_lm = @import("../kld_layer_major.zig");
const model_load_settings = @import("../model_load/settings.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const model_load_weights = @import("../model_load/weights.zig");
const model_settings = @import("../model_settings.zig");
const streaming_budget = @import("../billing/budget.zig");
const bills_machine = @import("../billing/machine.zig");
const log = @import("../log.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const none = sc_mod.none;

/// Rows one forward chunk holds: a window of this many tokens or fewer is one forward, as in the window-major capture.
pub const chunk_rows: usize = 2048;
/// Windows a batch holds at most.
const batch_cap: u32 = 32;
const kinds = std.enums.values(dsv.TapKind).len;
const head_layer = std.math.maxInt(usize);

/// Capture output mode (`head_rows` is on by default; opt out via `SUSHI_DSV41_HEAD_ROWS=0|false|off` or `--no-head-rows`).
pub const Mode = kld_lm.ModeWith(error.Dsv41CaptureLeanNeedsHeadRows);

fn modeFromEnv() !Mode {
    return modeFromOpts(.{});
}

fn modeFromOpts(opts: kld.Options) !Mode {
    return Mode.fromEnvAndOpts("SUSHI_DSV41_HEAD_ROWS", "SUSHI_DSV41_CAPTURE_LEAN", opts);
}

/// A lean run keeps only the head rows, so without them it would write nothing a quantizer can use.
fn checkedMode(head_rows: bool, lean: bool) !Mode {
    return (Mode{ .head_rows = head_rows, .lean = lean }).check();
}

/// DeepSeek-V4.1 keeps its own state in the activation dtype and has no hidden-boundary or imatrix tap:
/// a flag that would silently do nothing is refused by name.
/// How a DeepSeek source checkpoint names its experts; its capture builds the collector itself.
const ffn_naming = imatrix_capture.Naming{ .layer_prefix = "layers.", .experts_infix = ".ffn.experts." };

fn kvQuantOk(opts: kld.Options) bool {
    if (!opts.kv_quant_config.isQuant()) return !opts.kv_quant_given;
    return dsv_cfg.Config.acceptsKvQuant(opts.kv_quant_config);
}

pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    if (!arch_config.isOf(config, "dsv41")) return;
    if (!kvQuantOk(opts)) return error.Dsv41KvQuantUnsupported;
    if (!opts.qwen_gdn_f32) return error.Dsv41HasNoQwenGdnState;
    if (opts.hidden_out.len > 0) return error.Dsv41HiddenCaptureUnsupported;
    if (opts.imatrix_out.len > 0) return error.Dsv41ImatrixCaptureUnsupported;
}

/// Pre-load setup for `sushi kld` on DeepSeek-V4.1:
/// - Teacher captures (window-major and `--layer-major`) enforce exact FP32 (`SUSHI_ENABLE_TF32=0`, legacy
///   `MLX_ENABLE_TF32`) so FP32 router, residual and Gram arithmetic stays full FP32 on NAX GPUs, refusing either
///   var non-zero or a process that already read TF32 on.
pub fn beforeLoad(_: *model.ModelConfig, opts: kld.Options) !void {
    if (opts.command != .capture) return;
    @import("../tensor/matmul.zig").enforceExactF32ForKld() catch |e| return switch (e) {
        error.KldNeedsTf32Off => error.Dsv41KldNeedsTf32Off,
        error.KldEnvironmentFailed => error.Dsv41KldEnvironmentFailed,
        error.KldTf32AlreadyRead => error.Dsv41KldTf32AlreadyRead,
        else => e,
    };
}

/// Switches loop parameters (`depth`, `cd_omega`, `cd_ref`, `exit_cos`) in place on an already-loaded
/// DeepSeek-V4.1 model so `sushi kld --loop-sweep` chains arms without unloading/reloading weights.
pub fn setLoopArm(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, config: *model.ModelConfig, arm: @import("../loop_spec.zig").SweepArm) !void {
    const loop_spec = @import("../loop_spec.zig");
    const dsv41_loop = @import("dsv41_loop.zig");
    try xfm.resetCache();
    const m = dsv_w.upper.modelOf(xfm) orelse return error.Dsv41NoModel;
    try dsv.setLoopParams(m, arm.depth, arm.cd_omega, arm.cd_ref, arm.exit_cos);
    if (xfm.expert_stream) |engine| {
        if (m.loop) |lp| {
            if (lp.depth > 1) {
                const n_visits = dsv41_loop.visits(lp.meta, m.cfg.layers, lp.depth);
                const sched = try allocator.alloc(u16, n_visits);
                defer allocator.free(sched);
                for (sched, 0..) |*dst, v| dst.* = @intCast(dsv41_loop.visitLayer(lp.meta, lp.depth, v));
                try engine.setVisitSchedule(sched);
            } else {
                try engine.setVisitSchedule(null);
            }
        } else {
            try engine.setVisitSchedule(null);
        }
    }
    if (m.loop) |lp| {
        const active = lp.depth > 1 or lp.meta.control;
        xfm.config.loop.active = active;
        xfm.config.loop.depth = @intCast(lp.depth);
        xfm.config.loop.cd_omega = lp.cd_omega;
        xfm.config.loop.cd_ref = lp.cd_ref;
        xfm.config.loop.exit_cos = if (lp.earlyExitActive()) lp.early_exit_cos else loop_spec.default_exit_cos;
        if (dsv_cfg.ofMut(&xfm.config)) |c| c.setLoopStats(m.cfg.loopExtraLayers(), m.cfg.loopResidentBytes());
    } else {
        xfm.config.loop.active = false;
        xfm.config.loop.depth = 1;
        xfm.config.loop.cd_omega = 0;
        xfm.config.loop.cd_ref = .prev;
        xfm.config.loop.exit_cos = loop_spec.default_exit_cos;
    }
    config.loop = xfm.config.loop;
    if (dsv_cfg.ofMut(config)) |c| if (dsv_cfg.ofPtr(&xfm.config)) |xc| {
        c.setLoopStats(xc.loopExtraLayers(), xc.loopResidentBytes());
    };
}

pub fn accepts(cfg: *const model.ModelConfig, opts: kld.Options) !bool {
    if (!arch_config.isOf(cfg, "dsv41") or opts.command != .capture or !opts.layer_major) return false;
    if (!kvQuantOk(opts)) return error.Dsv41KvQuantUnsupported;
    if (!opts.qwen_gdn_f32) return error.Dsv41HasNoQwenGdnState;
    if (opts.hidden_out.len > 0) return error.Dsv41HiddenCaptureUnsupported;
    if (opts.imatrix_windows != 0) return error.Dsv41ImatrixWindowsUnsupported;
    if (opts.tokens != 1) return error.Dsv41LayerMajorNeedsOneRow;
    if (!opts.no_template or opts.pick_tolerance != 0 or (opts.mtp orelse false) or (opts.wired_margin_bytes orelse 0) != 0) return error.Dsv41CaptureNeedsLosslessStreaming;
    return true;
}

fn resolveEffectiveBudget(cfg: *const model.ModelConfig, opts: kld.Options) !streaming_budget.SsdBudgetChoice {
    return streaming_budget.resolveBudgetDual(
        opts.memory_budget_tenths,
        opts.weight_budget_tenths,
        opts.ssd_budget_bytes,
        cfg.overrides.memory_budget_tenths,
        cfg.overrides.weight_budget_tenths,
        cfg.overrides.ssd_budget_gb,
        cfg.supportsExpertStreaming(),
    );
}

fn applyCaptureSettings(a: std.mem.Allocator, io: std.Io, cfg: *model.ModelConfig, opts: kld.Options) !void {
    cfg.engram_flags = opts.engram;
    model_load_settings.applyKldSettings(cfg, model_settings.overrideFor(a, io, opts.model_dir), opts);
    const asked = try resolveEffectiveBudget(cfg, opts);
    if (asked.mode == .total_memory) cfg.expert_memory_budget_tenths = asked.tenths;
    cfg.expert_weight_budget_tenths = asked.weight_cap_tenths;
}

pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    if (opts.command != .capture or !opts.layer_major) return false;
    var cfg = try model_parse.parseConfig(io, a, opts.model_dir);
    defer cfg.deinit(a);
    if (!try accepts(&cfg, opts)) return false;
    _ = try modeFromOpts(opts);
    try applyCaptureSettings(a, io, &cfg, opts);
    // The batch pins one layer's whole union at a time, so the cache itself stays at its two-slot floor.
    const floor = try captureFloor(io, a, &cfg, opts.model_dir);
    const load = loadOptions(opts, floor, cfg.expert_memory_budget_tenths);
    const sizing = try sizeBatch(io, a, &cfg, opts, floor, streaming_budget.ramDefaultTierFor(&cfg));
    var origin_buf: [160]u8 = undefined;
    log.info("{s}; {d} windows per batch\n", .{ streaming_budget.budgetOriginLine(&origin_buf, sizing.budget, sizing.budget.resident), sizing.batch });
    const loaded = try kld.loadModel(io, a, load);
    defer loaded.deinit();
    try runLoaded(a, io, loaded, opts, sizing.batch, chunk_rows, out);
    return true;
}

/// The capture owns the imatrix itself, which the generic DeepSeek load refuses to arm.
/// Preserve effective memory budget (CLI `--memory-budget-gb` or `model-settings.json`) alongside `ssd_budget_bytes = floor` so Engram headroom matches capture.
fn loadOptions(opts: kld.Options, floor: u64, effective_memory_budget_tenths: u32) kld.Options {
    var load = opts;
    load.ssd_budget_bytes = floor;
    load.engram_memory_budget_tenths = effective_memory_budget_tenths;
    load.ignore_model_settings_budget = true;
    load.memory_budget_tenths = 0;
    load.memory_budget_bytes = 0;
    load.weight_budget_tenths = 0;
    load.weight_budget_bytes = 0;
    load.imatrix_out = "";
    return load;
}

fn captureFloor(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, model_dir: []const u8) !u64 {
    const dc = dsv_cfg.of(cfg).?;
    // What the load's plan bills resident: the trunk, the Engram row caches and the MLX buffer pool. The DSpark stages
    // and the vision tower stay out of a kld load.
    const resident = try dsv_source.residentBytes(io, a, model_dir) +| dsv_w.upper.engramHostBytes(cfg) +| cfg.expertPoolBytes();
    return floorBudget(&dc, resident, try dsv_stream.expertBytes(&dc));
}

/// The cheapest budget the expert engine accepts: what stays resident, the all-experts workspace, one token's picks,
/// the bounce buffers and two slots a layer.
fn floorBudget(dc: *const dsv_cfg.Config, resident: u64, per_expert: u64) !u64 {
    const workspace = try std.math.mul(u64, dc.experts, per_expert);
    const selected = try std.math.mul(u64, dc.top_k, per_expert);
    const cache = try std.math.mul(u64, 2 * @as(u64, dc.layers), per_expert);
    return resident + workspace + selected + cache + expert_plan.BOUNCE_BYTES;
}

/// Bytes of the trunk sums one layer holds on the GPU while a batch runs (a window's term and the running total).
fn sumsBytes(dc: *const dsv_cfg.Config) u64 {
    const d: u64 = dc.dim;
    const og: u64 = dc.o_groups;
    const gin: u64 = if (dc.o_groups == 0) 0 else @as(u64, dc.heads) * dc.head_dim / dc.o_groups;
    const wide: u64 = og * dc.o_lora;
    const e: u64 = @as(u64, dc.engram.cols()) * dc.engram.head_dim;
    return 4 * (2 * d * d + @as(u64, dc.q_lora) * dc.q_lora + @as(u64, dc.index_head_dim) * dc.index_head_dim + og * gin * gin + wide * wide +
        @as(u64, dc.moe_inter) * dc.moe_inter + e * e) * 2;
}

/// What one window of `rows` tokens holds between layers.
fn carriedPerWindow(dc: *const dsv_cfg.Config, rows: usize) u64 {
    const r: u64 = rows;
    return r * dc.hc_mult * dc.dim * 2 * 2 + r * dc.hc_mult * 4 + r * dc.stateBytesPerToken() + dc.stateFixedBytes(false) +
        r * dc.index_topk * 4 + r * dc.engram.n * dc.engram.cols() * 4;
}

/// What a batch holds beside the floor whatever its window count: the chunk workspace, the trunk sums and a 2 GiB margin.
fn batchReserve(dc: *const dsv_cfg.Config, rows: usize) u64 {
    return dc.chunkCap(chunk_rows, rows) + sumsBytes(dc) + (2 << 30);
}

/// The least budget that buys a batch of one window.
fn minBudget(dc: *const dsv_cfg.Config, floor: u64, rows: usize) u64 {
    return floor + batchReserve(dc, rows) + carriedPerWindow(dc, rows);
}

/// The largest batch, at most `batch_cap` windows of `rows` tokens, that fits `budget`.
pub fn batchWindows(dc: *const dsv_cfg.Config, budget: u64, floor: u64, rows: usize) !u32 {
    return kld_lm.batchWindows(budget, floor, batchReserve(dc, rows), carriedPerWindow(dc, rows), batch_cap, error.Dsv41CaptureBudgetTooSmall);
}

const Sizing = struct { budget: streaming_budget.SsdBudgetChoice, batch: u32 };

/// The budget the batch is sized from (flag, setting, else the RAM default of `tier`, resolved as serve does) and the
/// batch it buys. A RAM default too small for one window is refused by name: only the owner's flag can grant more.
fn sizeBatch(io: std.Io, a: std.mem.Allocator, cfg: *const model.ModelConfig, opts: kld.Options, floor: u64, tier: ?streaming_budget.RamTier) !Sizing {
    const dc = dsv_cfg.of(cfg).?;
    const asked = try resolveEffectiveBudget(cfg, opts);
    var plan_cfg = cfg.*;
    if (asked.mode == .total_memory) plan_cfg.expert_memory_budget_tenths = asked.tenths;
    plan_cfg.expert_weight_budget_tenths = asked.weight_cap_tenths;
    var settle: bills_machine.SettleBudget = .{};
    const budget = try model_load_streaming.withRamDefault(io, a, &plan_cfg, opts.model_dir, asked, tier, false, 0, &settle);
    if (opts.batch_windows != 0) return .{ .budget = budget, .batch = opts.batch_windows };
    const batch = batchWindows(&dc, budget.bytes, floor, chunk_rows) catch |e| {
        if (e != error.Dsv41CaptureBudgetTooSmall or budget.origin != .ram_default) return e;
        var buf: [320]u8 = undefined;
        log.err("{s}\n", .{ramDefaultTooSmallLine(&buf, budget, minBudget(&dc, floor, chunk_rows))});
        return error.Dsv41CaptureRamDefaultTooSmall;
    };
    return .{ .budget = budget, .batch = batch };
}

fn ramDefaultTooSmallLine(buf: []u8, budget: streaming_budget.SsdBudgetChoice, needed: u64) []const u8 {
    const gib: f64 = 1 << 30;
    return std.fmt.bufPrint(buf, "[kld] the RAM default ssd budget ({d:.1} GiB{s}) does not fit this layer-major capture, which needs at least {d:.1} GiB for one window: pass --memory-budget-gb <GB>", .{
        @as(f64, @floatFromInt(budget.bytes)) / gib,
        if (budget.resident) ", resident" else "",
        @as(f64, @floatFromInt(needed)) / gib,
    }) catch "[kld] the RAM default ssd budget does not fit this layer-major capture: pass --memory-budget-gb <GB>";
}

// ── shared calib & ledger adapters ───────────────────────────────────────────────────────────────

const WindowRecord = kld_calib.WindowRecord;
const Entry = kld_calib.Entry;
const Job = kld_calib.Job;
const Folder = kld_calib.Folder;
const hostBytes = kld_calib.hostBytes;

fn sourceStatSha(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![64]u8 {
    return kld_calib.sourceStatSha(a, io, dir_path) catch |err|
        return if (err == error.CalibSourceHasNoShards) error.MissingIndexedDsv41Weight else err;
}

fn openAppend(dir: []const u8, name: []const u8) !std.c.fd_t {
    return kld_calib.openAppend(dir, name) catch return error.Dsv41CaptureOpenFailed;
}

fn writeAll(fd: std.c.fd_t, bytes: []const u8) !void {
    return kld_calib.writeAll(fd, bytes) catch return error.Dsv41CaptureWriteFailed;
}

fn mapCalibError(err: anyerror) anyerror {
    return switch (err) {
        error.CalibSumsCorrupt => error.Dsv41SumsCorrupt,
        error.CalibCaptureOpenFailed => error.Dsv41CaptureOpenFailed,
        error.CalibCaptureWriteFailed => error.Dsv41CaptureWriteFailed,
        error.CalibCaptureRowsMissing => error.Dsv41CaptureRowsMissing,
        else => err,
    };
}

fn truncateFd(fd: std.c.fd_t, bytes: u64) !void {
    return kld_calib.truncateFd(fd, bytes) catch |err| return mapCalibError(err);
}

fn foldJob(a: std.mem.Allocator, dir: []const u8, job: Job) !void {
    return kld_calib.foldJob(a, dir, job) catch |err| return mapCalibError(err);
}

fn foldAddF32Le(dst: []f32, src: []const u8) void {
    kld_calib.addLeF32(dst, src);
}

fn tensorSpan(header: std.json.Value, name: []const u8, body_len: usize) ![2]usize {
    return kld_calib.tensorSpan(header, name, body_len) catch return error.Dsv41SumsCorrupt;
}

// ── the tap sink ─────────────────────────────────────────────────────────────────────────────────

const Capture = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    dim: usize,
    top_k: usize,
    layers: usize,
    fds: []std.c.fd_t,
    collector: ?*imatrix_capture.Collector,
    folder: *Folder,
    lean: bool,
    head_fd: std.c.fd_t = -1,
    /// The backbone layers whose mean-hc input is dumped, in the order of their files.
    dspark: []const u32,
    io: std.Io = std.Io.Threaded.global_single_threaded.io(),
    /// Nanoseconds the sink itself worked (sums, row and route writes, imatrix), after the forward made its inputs.
    extra_ns: u64 = 0,
    layer: usize = 0,
    acc: [kinds]A = @splat(none),
    rows: [kinds]u64 = @splat(0),
    /// The FFN input of the layer in flight, until its routes arrive.
    ffn_x: A = none,

    fn open(a: std.mem.Allocator, s: mlx.mlx_stream, dc: *const dsv_cfg.Config, calib: []const u8, collector: ?*imatrix_capture.Collector, folder: *Folder, mode: Mode) !Capture {
        const n = dc.layers;
        const files: usize = if (mode.lean) 0 else 3 * n + dc.dspark.n_targets;
        const fds = try a.alloc(std.c.fd_t, files);
        errdefer a.free(fds);
        @memset(fds, -1);
        errdefer for (fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        var name: [48]u8 = undefined;
        if (!mode.lean) {
            for (0..n) |li| {
                fds[li] = try openAppend(calib, try std.fmt.bufPrint(&name, "mlp-in-{d:0>2}.bf16", .{li}));
                fds[n + li] = try openAppend(calib, try std.fmt.bufPrint(&name, "route-{d:0>2}.u16", .{li}));
                fds[2 * n + li] = try openAppend(calib, try std.fmt.bufPrint(&name, "route-w-{d:0>2}.f32", .{li}));
            }
            for (0..dc.dspark.n_targets) |i| fds[3 * n + i] = try openAppend(calib, try std.fmt.bufPrint(&name, "dspark-in-{d:0>2}.bf16", .{dc.dspark.targets[i]}));
        }
        const head_fd = if (mode.head_rows) try openAppend(calib, "head-in.bf16") else -1;
        return .{ .a = a, .s = s, .dim = dc.dim, .top_k = dc.top_k, .layers = n, .fds = fds, .collector = collector, .folder = folder, .lean = mode.lean, .head_fd = head_fd, .dspark = dc.dspark.targets[0..dc.dspark.n_targets] };
    }

    fn close(self: *Capture) void {
        self.resetSums();
        if (self.ffn_x.ctx != null) _ = mlx.mlx_array_free(self.ffn_x);
        for (self.fds) |fd| _ = std.c.close(fd);
        if (self.head_fd >= 0) _ = std.c.close(self.head_fd);
        self.a.free(self.fds);
    }

    fn mlpFd(self: *const Capture, layer: usize) std.c.fd_t {
        return self.fds[layer];
    }
    fn routeFd(self: *const Capture, layer: usize) std.c.fd_t {
        return self.fds[self.layers + layer];
    }
    fn weightFd(self: *const Capture, layer: usize) std.c.fd_t {
        return self.fds[2 * self.layers + layer];
    }

    fn tap(self: *Capture) dsv.Tap {
        return dsv.Tap.init(self, input, routes, expertAct);
    }

    fn resetSums(self: *Capture) void {
        for (&self.acc) |*x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = none;
        }
        self.rows = @splat(0);
    }

    fn dsparkFd(self: *const Capture, layer: usize) ?std.c.fd_t {
        for (self.dspark, 0..) |t, i| if (t == layer) return self.fds[3 * self.layers + i];
        return null;
    }

    fn truncate(self: *Capture, tokens: u64) !void {
        if (self.head_fd >= 0) try truncateFd(self.head_fd, tokens * self.dim * 2);
        if (self.lean) return;
        for (self.dspark, 0..) |_, i| try truncateFd(self.fds[3 * self.layers + i], tokens * self.dim * 2);
        for (0..self.layers) |li| {
            try truncateFd(self.mlpFd(li), tokens * self.dim * 2);
            try truncateFd(self.routeFd(li), tokens * self.top_k * 2);
            try truncateFd(self.weightFd(li), tokens * self.top_k * 4);
        }
    }

    fn sync(self: *Capture) !void {
        for (self.fds) |fd| kld_calib.fullSync(fd) catch return error.Dsv41CaptureWriteFailed;
        if (self.head_fd >= 0) kld_calib.fullSync(self.head_fd) catch return error.Dsv41CaptureWriteFailed;
    }

    /// The head's input rows as the forward made them; bf16 is the activation dtype, so this rounds nothing.
    fn writeHeadRows(self: *Capture, x: A) !void {
        var sc = Scope.plain(self.a, self.s);
        defer sc.deinit();
        const bytes = try hostBytes(self.a, self.s, try sc.astype(x, .bfloat16));
        defer self.a.free(bytes);
        try writeAll(self.head_fd, bytes);
    }

    fn input(ctx: *anyopaque, layer: usize, kind: dsv.TapKind, x: A) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(ctx));
        if (self.lean and kind != .head_in) return;
        try mlx.check(mlx.mlx_array_eval(x));
        const started = std.Io.Timestamp.now(self.io, .awake);
        defer self.extra_ns += @intCast(started.untilNow(self.io, .awake).nanoseconds);
        if (kind == .head_in) {
            if (self.layer != head_layer) return error.Dsv41CaptureOutOfOrder;
            if (self.head_fd >= 0) try self.writeHeadRows(x);
            if (self.lean) return;
        } else if (layer != self.layer) return error.Dsv41CaptureOutOfOrder;
        if (kind == .dspark_in) {
            const bytes = try hostBytes(self.a, self.s, x);
            defer self.a.free(bytes);
            return writeAll(self.dsparkFd(layer) orelse return error.Dsv41CaptureOutOfOrder, bytes);
        }
        if (kind == .ffn_in) {
            const bytes = try hostBytes(self.a, self.s, x);
            defer self.a.free(bytes);
            try writeAll(self.mlpFd(layer), bytes);
            if (self.ffn_x.ctx != null) _ = mlx.mlx_array_free(self.ffn_x);
            self.ffn_x = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&self.ffn_x, x));
        }
        try self.accumulate(kind, x);
    }

    /// `acc += X^T X` over the rows of `x` (one `[in, in]` matrix, `[groups, in, in]` for the grouped output projection).
    fn accumulate(self: *Capture, kind: dsv.TapKind, x: A) !void {
        var sc = Scope.plain(self.a, self.s);
        defer sc.deinit();
        const shape = mlx.getShape(x);
        var g: A = undefined;
        var rows: usize = undefined;
        if (kind == .wo_a_in) {
            const xf = try sc.astype(try sc.transpose(x, &.{ 1, 0, 2 }), .float32);
            g = try sc.matmul(try sc.transpose(xf, &.{ 0, 2, 1 }), xf);
            rows = @intCast(shape[0]);
        } else {
            const width: usize = @intCast(shape[shape.len - 1]);
            rows = mlx.mlx_array_size(x) / width;
            const xf = try sc.astype(try sc.reshape(x, &.{ sc_mod.ci(rows), sc_mod.ci(width) }), .float32);
            g = try sc.matmul(try sc.t2(xf), xf);
        }
        const k = @backingInt(kind);
        const total = if (self.acc[k].ctx != null) sc.out(try sc.add(self.acc[k], g)) else sc.out(g);
        try mlx.check(mlx.mlx_array_eval(total));
        if (self.acc[k].ctx != null) _ = mlx.mlx_array_free(self.acc[k]);
        self.acc[k] = total;
        self.rows[k] += rows;
    }

    fn routes(ctx: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(ctx));
        if (self.lean) return;
        try mlx.check(mlx.mlx_array_eval(idx));
        try mlx.check(mlx.mlx_array_eval(wts));
        const started = std.Io.Timestamp.now(self.io, .awake);
        defer self.extra_ns += @intCast(started.untilNow(self.io, .awake).nanoseconds);
        if (layer != self.layer or self.ffn_x.ctx == null) return error.Dsv41CaptureOutOfOrder;
        const ids = try hostBytes(self.a, self.s, idx);
        defer self.a.free(ids);
        const w = try hostBytes(self.a, self.s, wts);
        defer self.a.free(w);
        const n = ids.len / 4;
        const packed_ids = try self.a.alloc(u16, n);
        defer self.a.free(packed_ids);
        for (packed_ids, 0..) |*o, i| {
            const id = std.mem.readInt(i32, ids[i * 4 ..][0..4], .little);
            if (id < 0 or id > std.math.maxInt(u16)) return error.ExpertOutOfRange;
            o.* = @intCast(id);
        }
        try writeAll(self.routeFd(layer), std.mem.sliceAsBytes(packed_ids));
        try writeAll(self.weightFd(layer), w);
        try self.collector.?.observeGateUp(layer, self.ffn_x, idx);
        _ = mlx.mlx_array_free(self.ffn_x);
        self.ffn_x = none;
    }

    fn expertAct(ctx: *anyopaque, layer: usize, act: A, ids: A) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(ctx));
        if (self.lean) return;
        try mlx.check(mlx.mlx_array_eval(act));
        const started = std.Io.Timestamp.now(self.io, .awake);
        defer self.extra_ns += @intCast(started.untilNow(self.io, .awake).nanoseconds);
        try self.collector.?.observeDown(layer, act, ids);
    }

    fn begin(self: *Capture, layer: usize) void {
        self.resetSums();
        self.layer = layer;
    }

    /// Hands the layer's (or the head's) sums to the folder as the running total of windows `[0, to)`.
    fn end(self: *Capture, from: usize, to: usize) !void {
        if (self.lean) return;
        const started = std.Io.Timestamp.now(self.io, .awake);
        defer self.extra_ns += @intCast(started.untilNow(self.io, .awake).nanoseconds);
        const layer: ?usize = if (self.layer == head_layer) null else self.layer;
        kld_lm.submitLayerSums(dsv.TapKind, self.a, self.folder, &self.acc, &self.rows, layer, from, to) catch |err|
            return mapCalibError(err);
    }
};

// ── the run ──────────────────────────────────────────────────────────────────────────────────────

/// One window between layers: its state and one pass per chunk.
const Window = struct {
    st: dsv_store.State,
    passes: []dsv.Pass,
    /// Each pass's CED tail (`dsv_fwd.cedFork`), run after it: the decoder state and the window's logits are the served
    /// prefill's, while the passes feed the calibration files every row.
    tails: []?dsv.Pass = &.{},
};

const Run = struct {
    a: std.mem.Allocator,
    io: std.Io,
    m: *dsv.Model,
    stream: *dsv_stream.StreamOpaque,
    staging: []const u8,
    calib: []const u8,
    prompts: []const fixture_mod.Prompt,
    inputs: []const []u32,
    capture: *Capture,
    collector: ?*imatrix_capture.Collector,
    folder: *Folder,
    mode: Mode,
    ledger: *kld_calib.Ledger,
    row: []f32,
    chunk: usize,
    out: *kld.Out,
    pause_file: []const u8,
    pin_ns: u64 = 0,

    fn statePath(self: *Run, buf: []u8, n: usize, tmp: bool) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/imatrix-{d}{s}.safetensors", .{ self.staging, n, if (tmp) ".tmp" else "" });
    }

    fn saveImatrix(self: *Run, n: usize) !void {
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        var final_buf: [std.fs.max_path_bytes]u8 = undefined;
        const tmp = try self.statePath(&tmp_buf, n, true);
        const final = try self.statePath(&final_buf, n, false);
        try self.collector.?.saveState(tmp);
        try kld_calib.fullSyncPath(tmp);
        const cwd = std.Io.Dir.cwd();
        try cwd.rename(tmp, cwd, final, self.io);
    }

    const Result = kld_lm.WindowResult;

    /// Writes one window's standard fixture row from its logits.
    fn writeWindow(self: *Run, w: usize, logits: A) !Result {
        return kld_lm.writeWindowFixture(self.a, self.io, self.m.s, self.staging, w, self.prompts[w], self.inputs[w], logits, self.row, error.InvalidDsv41Logits, error.NonfiniteDsv41Logits, error.Dsv41ZeroNormLogits);
    }

    const BatchStats = kld_lm.BatchStats;

    /// Windows `[first, end)` through every layer, then their heads.
    fn runBatch(self: *Run, first: usize, end: usize, results: []Result) !BatchStats {
        const a = self.a;
        const m = self.m;
        const engine = dsv_stream.streamEngine(self.stream);
        const fill_bytes = engine.fill_bytes_total;
        const fill_ns = engine.fill_ns_total;
        const pin_ns = self.pin_ns;
        const extra_ns = self.capture.extra_ns;
        var clock = expert_metrics.Clock.init();
        const windows = try a.alloc(Window, end - first);
        defer a.free(windows);
        var made: usize = 0;
        defer for (windows[0..made]) |*w| {
            for (w.tails) |*t| if (t.*) |*x| x.deinit(a);
            a.free(w.tails);
            for (w.passes) |*p| p.deinit(a);
            a.free(w.passes);
            w.st.deinit();
        };
        for (windows, self.inputs[first..end]) |*w, ids| {
            w.* = .{ .st = try dsv.newState(m), .passes = &.{} };
            made += 1;
            var passes: std.ArrayList(dsv.Pass) = .empty;
            errdefer {
                for (passes.items) |*p| p.deinit(a);
                passes.deinit(a);
            }
            var at: usize = 0;
            while (at < ids.len) : (at += self.chunk) {
                try passes.append(a, try dsv.beginPass(m, &w.st, ids[at..@min(ids.len, at + self.chunk)], at, dsv_w.SPAN));
            }
            w.passes = try passes.toOwnedSlice(a);
            w.tails = try a.alloc(?dsv.Pass, w.passes.len);
            @memset(w.tails, null);
        }
        for (0..m.cfg.layers) |li| {
            const pin_started = std.Io.Timestamp.now(self.io, .awake);
            try dsv_stream.streamPin(self.stream, li);
            self.pin_ns += @intCast(pin_started.untilNow(self.io, .awake).nanoseconds);
            defer dsv_stream.streamUnpin(self.stream);
            self.capture.begin(li);
            for (windows) |*w| for (w.passes, w.tails) |*p, *tail| {
                if (@import("build_options").test_seams) if (interrupt_layers_for_test) |*left| {
                    if (left.* == 0) return error.TestInterrupted;
                    left.* -= 1;
                };
                if (m.ced_split != null and li == m.ced_split.?) tail.* = try dsv_fwd.cedFork(m, p, .last);
                try dsv.passLayer(m, p, li);
                // A tail feeds no calibration file: its rows are the pass's own again.
                if (tail.*) |*t| {
                    const tap = m.tap;
                    m.tap = null;
                    defer m.tap = tap;
                    try dsv.passLayer(m, t, li);
                }
            };
            try self.capture.end(first, end);
        }
        self.capture.begin(head_layer);
        for (windows, results, first..) |*w, *res, index| {
            for (w.passes, 0..) |*p, k| {
                const logits = try dsv.finishPass(m, p, .last);
                defer _ = mlx.mlx_array_free(logits);
                if (k + 1 < w.passes.len) continue;
                if (w.tails[k]) |*t| {
                    const tap = m.tap;
                    m.tap = null;
                    defer m.tap = tap;
                    const served = try dsv.finishPass(m, t, .last);
                    defer _ = mlx.mlx_array_free(served);
                    res.* = try self.writeWindow(index, served);
                } else res.* = try self.writeWindow(index, logits);
            }
        }
        try self.capture.end(first, end);
        return .{ .fill_bytes = engine.fill_bytes_total - fill_bytes, .fill_ns = engine.fill_ns_total - fill_ns, .wall_ns = clock.lap(), .pin_ns = self.pin_ns - pin_ns, .extra_ns = self.capture.extra_ns - extra_ns };
    }

    /// Restores a committed window's exact Shannon entropy: directly from `entropy_bits` when
    /// recorded, or from its verified `logits.f32` when resuming a pre-`entropy_bits` staging log.
    fn restoredEntropy(a: std.mem.Allocator, io: std.Io, staging: []const u8, r: WindowRecord, row: []f32) !f64 {
        return kld_lm.restoredEntropy(a, io, staging, r.dir, r.chosen, r.entropy_bits, row, error.GlmLayerMajorLogCorrupt, error.GlmLayerMajorWindowChanged);
    }

    /// Every uncommitted window, a batch at a time.
    fn capturePrompts(self: *Run, batch: u32, records: *std.ArrayList(fixture_mod.PromptRecord)) !void {
        const a = self.a;
        for (self.ledger.records) |r| {
            try records.ensureUnusedCapacity(a, 1);
            records.appendAssumeCapacity(try kld_lm.restoredPromptRecord(a, self.io, self.staging, r, self.row, error.GlmLayerMajorLogCorrupt, error.GlmLayerMajorWindowChanged));
        }
        try self.capture.truncate(self.ledger.committed_tokens);
        self.ledger.truncateTokens() catch |err| return mapCalibError(err);
        var next = self.ledger.records.len;
        if (!self.mode.lean) try self.restoreImatrix(next);
        self.ledger.dropStale(next);
        const run_clock = expert_metrics.Clock.init();
        var run_tokens: u64 = 0;
        var remaining: u64 = 0;
        for (self.inputs[next..]) |ids| remaining += ids.len;
        const needed = diskBytes(&self.m.cfg, remaining, self.prompts.len - next, self.row.len, self.mode);
        try kld_lm.checkDiskSpace(self.calib, needed, error.GlmLayerMajorDiskTooSmall);
        const results = try a.alloc(Result, batch);
        defer a.free(results);
        var lines: std.ArrayList(WindowRecord) = .empty;
        defer lines.deinit(a);
        while (next < self.prompts.len) {
            try util.waitWhilePaused(a, self.io, self.pause_file, next, self.out);
            const end = @min(self.prompts.len, next + batch);
            const batch_results = results[0 .. end - next];
            @memset(batch_results, .{});
            defer for (batch_results) |r| if (r.record) |rec| rec.deinit(a);
            const stats = try self.runBatch(next, end, batch_results);
            self.folder.drain() catch |err| return mapCalibError(err);
            try self.capture.sync();
            if (!self.mode.lean) try self.saveImatrix(end);
            lines.clearRetainingCapacity();
            var offset = self.ledger.committed_tokens;
            var tokens: u64 = 0;
            const ids_shas = try a.alloc([64]u8, end - next);
            defer a.free(ids_shas);
            for (batch_results, next.., ids_shas) |*res, i, *ids_sha| {
                const record = res.record orelse return error.Dsv41CaptureRowCountMismatch;
                try kld_lm.syncWindowFixtureFiles(a, self.staging, record.dir);
                ids_sha.* = util.shaHex(std.mem.sliceAsBytes(self.inputs[i]));
                try lines.append(a, .{
                    .window = i,
                    .id = record.id,
                    .dir = record.dir,
                    .tokens = self.inputs[i].len,
                    .token_offset = offset,
                    .chosen = res.chosen,
                    .nll_bits = @bitCast(record.strict_nll_mean),
                    .entropy_bits = @bitCast(record.entropy_mean),
                    .logits_dtype = "float32",
                    .ids_sha256 = ids_sha,
                    .logits_sha256 = &res.logits_sha256,
                });
                offset += self.inputs[i].len;
                tokens += self.inputs[i].len;
            }
            self.ledger.commit(self.inputs[next..end], lines.items) catch |err|
                return mapCalibError(err);
            self.ledger.dropStale(end);
            for (batch_results) |*res| {
                try records.append(a, res.record.?);
                res.record = null;
            }
            const wall = @as(f64, @floatFromInt(stats.wall_ns)) / 1e9;
            const fill = @as(f64, @floatFromInt(stats.fill_ns)) / 1e9;
            const pin = @as(f64, @floatFromInt(stats.pin_ns)) / 1e9;
            const extra = @as(f64, @floatFromInt(stats.extra_ns)) / 1e9;
            const forward = wall - pin - extra;
            run_tokens += tokens;
            remaining -= tokens;
            const rate = @as(f64, @floatFromInt(run_tokens)) / (@as(f64, @floatFromInt(run_clock.start.untilNow(run_clock.io, .boot).nanoseconds)) / 1e9);
            try util.json(a, self.io, self.staging, "progress.json", .{ .complete = false, .phase = "layer-major", .committed_windows = end, .total_windows = self.prompts.len, .batch_windows = batch, .batch_seconds = wall, .batch_forward_seconds = forward, .batch_pin_seconds = pin, .batch_extra_seconds = extra, .batch_fill_seconds = fill, .batch_fill_bytes = stats.fill_bytes, .batch_tokens = tokens, .tokens_per_second = rate, .eta_hours = @as(f64, @floatFromInt(remaining)) / rate / 3600 });
            self.out.print("[kld] layer-major windows {d}..{d} of {d}: {d} tokens in {d:.1} s ({d:.2} tok/s), read {d:.1} GB in {d:.1} s; this run {d:.2} tok/s, {d:.2} h left\n", .{ next, end, self.prompts.len, tokens, wall, @as(f64, @floatFromInt(tokens)) / wall, @as(f64, @floatFromInt(stats.fill_bytes)) / 1e9, fill, rate, @as(f64, @floatFromInt(remaining)) / rate / 3600 });
            self.out.print("[kld] layer-major batch: forward {d:.1} s ({d:.2} tok/s), expert pin {d:.1} s ({d:.2} s a layer), capture extras {d:.1} s\n", .{ forward, @as(f64, @floatFromInt(tokens)) / forward, pin, pin / @as(f64, @floatFromInt(self.m.cfg.layers)), extra });
            next = end;
        }
    }

    fn restoreImatrix(self: *Run, n: usize) !void {
        if (n == 0) return;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try self.statePath(&buf, n, false);
        std.Io.Dir.cwd().access(self.io, path, .{}) catch return error.GlmLayerMajorImatrixStateMissing;
        try self.collector.?.loadState(path);
    }
};

/// Bytes the remaining windows still write: rows, routes, token ids, every layer's sums (two versions in flight), logits.
fn diskBytes(dc: *const dsv_cfg.Config, tokens: u64, windows: u64, vocab: u64, mode: Mode) u64 {
    const head: u64 = if (mode.head_rows) @as(u64, dc.dim) * 2 else 0;
    if (mode.lean) return tokens * (head + 4) + windows * vocab * 4;
    const per_token = @as(u64, dc.layers) * (@as(u64, dc.dim) * 2 + dc.top_k * 6) + 4 + head;
    return tokens * per_token + @as(u64, dc.layers) * sumsBytes(dc) + windows * vocab * 4;
}

var interrupt_layers_for_test: ?usize = null;

/// The layer-major capture of `l`'s prompts into `opts.out_dir`, `batch` windows at a time.
pub fn runLoaded(a: std.mem.Allocator, io: std.Io, l: *kld.Loaded, opts: kld.Options, batch: u32, chunk: usize, out: *kld.Out) !void {
    return runLoadedMode(a, io, l, opts, batch, chunk, out, try modeFromOpts(opts));
}

pub fn runLoadedMode(a: std.mem.Allocator, io: std.Io, l: *kld.Loaded, opts: kld.Options, batch: u32, chunk: usize, out: *kld.Out, mode: Mode) !void {
    _ = try mode.check();
    const m = dsv_w.upper.modelOf(&l.xfm) orelse return error.Dsv41ModelMissing;
    const stream = dsv_w.upper.expertsOf(&l.xfm) orelse return error.Dsv41ModelMissing;
    const dc = &m.cfg;
    const cwd = std.Io.Dir.cwd();
    if (cwd.access(io, opts.out_dir, .{})) |_| return error.Dsv41CaptureOutputExists else |err| if (err != error.FileNotFound) return err;
    const staging = try std.fmt.allocPrint(a, "{s}.partial", .{opts.out_dir});
    defer a.free(staging);
    const calib_dir = try std.fmt.allocPrint(a, "{s}/calib", .{staging});
    defer a.free(calib_dir);

    var prompts = try fixture_mod.loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    if (prompts.items.len == 0) return error.NoPromptsFound;
    const inputs = try kld_lm.encodePrompts(a, prompts.items, &l.tok, dc.vocab, dc.max_pos, error.InvalidDsv41Prompt, error.Dsv41ContextExceeded, error.InvalidDsv41Prompt);
    defer kld_lm.freeInputs(a, inputs);

    const config_sha = try util.metadataHash(a, io, opts.model_dir, "config.json");
    const stat_sha = try sourceStatSha(a, io, opts.model_dir);
    const manifest = try kld_lm.buildManifest(a, io, "sushi-dsv41-layer-major-capture-v1", opts, prompts.items, inputs, chunk, mode.tag(), &config_sha, &stat_sha);
    defer a.free(manifest);

    const imatrix_path = if (opts.imatrix_out.len != 0) opts.imatrix_out else try std.fmt.allocPrint(a, "{s}/imatrix.safetensors", .{calib_dir});
    defer if (opts.imatrix_out.len == 0) a.free(imatrix_path);
    const collector: ?*imatrix_capture.Collector = if (mode.lean) null else try imatrix_capture.Collector.init(a, m.s, imatrix_path, dc.layers, @intCast(dc.experts), ffn_naming);
    defer if (collector) |c| c.deinit();
    var ledger = kld_calib.Ledger.open(a, io, staging, calib_dir, manifest) catch |err| return switch (err) {
        error.CalibStagingUnknown => error.Dsv41LayerMajorStagingUnknown,
        error.CalibResumeMismatch => error.Dsv41LayerMajorResumeMismatch,
        error.CalibLogUnreadable => error.GlmLayerMajorLogUnreadable,
        error.CalibLogCorrupt => error.GlmLayerMajorLogCorrupt,
        error.CalibCaptureOpenFailed => error.Dsv41CaptureOpenFailed,
        else => err,
    };
    defer ledger.close();
    ledger.verify(prompts.items, inputs) catch |err|
        return if (err == error.CalibWindowChanged) error.GlmLayerMajorWindowChanged else err;
    var folder = Folder{ .a = a, .io = io, .dir = calib_dir };
    var run = Run{
        .a = a,
        .io = io,
        .m = m,
        .stream = stream,
        .staging = staging,
        .calib = calib_dir,
        .prompts = prompts.items,
        .inputs = inputs,
        .capture = undefined,
        .collector = collector,
        .folder = &folder,
        .mode = mode,
        .ledger = &ledger,
        .row = try a.alloc(f32, dc.vocab),
        .chunk = chunk,
        .out = out,
        .pause_file = opts.pause_file,
    };
    defer a.free(run.row);
    if (!mode.lean) try folder.start();
    defer folder.stop();
    var capture = try Capture.open(a, m.s, dc, calib_dir, collector, &folder, mode);
    defer capture.close();
    run.capture = &capture;
    m.tap = capture.tap();
    defer m.tap = null;

    try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "validated", .prompts = prompts.items.len });
    var records: std.ArrayList(fixture_mod.PromptRecord) = .empty;
    defer {
        for (records.items) |r| r.deinit(a);
        records.deinit(a);
    }
    const started = std.Io.Timestamp.now(io, .awake);
    try run.capturePrompts(batch, &records);
    if (collector) |c| _ = try c.flush();
    ledger.dropStale(prompts.items.len);
    const elapsed = @as(f64, @floatFromInt(started.untilNow(io, .awake).nanoseconds)) / 1e9;
    try fixture_mod.writeBaseline(a, io, staging, .{ .rope = kld.ropeOf(&l.config), .label = opts.label, .model = opts.model_dir, .run = opts.label, .kv_cache_format = dc.kvFormat() orelse "bf16", .inference_profile = "greedy", .prompt_set = opts.prompts, .ssd_budget_gb = kld.capturedSsdBudgetGb(&l.config, if (opts.ssd_budget_bytes > 0) opts.ssd_budget_bytes else if (opts.weight_budget_bytes > 0) opts.weight_budget_bytes else opts.memory_budget_bytes), .tokens_per_prompt = opts.tokens, .top_k = opts.top_k, .elapsed_secs = elapsed }, records.items);
    try util.completeBaseline(a, io, staging, records.items.len, opts.tokens);
    try kld.stampBaselineTf32(a, io, staging, kld.captureTf32Enabled());
    if (!std.mem.eql(u8, &config_sha, &try util.metadataHash(a, io, opts.model_dir, "config.json")) or !std.mem.eql(u8, &stat_sha, &try sourceStatSha(a, io, opts.model_dir))) return error.Dsv41CaptureSourceChanged;
    if (!mode.lean) try kld_calib.finalizeSums(a, io, calib_dir, dc.layers, prompts.items.len);
    try util.json(a, io, staging, "layout.json", layout(dc, mode));
    try util.json(a, io, staging, "progress.json", .{ .complete = true, .phase = "complete", .completed_prompts = records.items.len, .tokens = ledger.committed_tokens });
    try cwd.renamePreserve(staging, cwd, opts.out_dir, io);
    out.print("[kld] layer-major DeepSeek-V4.1 captured {d} windows into {s}\n", .{ records.items.len, opts.out_dir });
}

const Layout = struct {
    schema: []const u8,
    layers: u32,
    hidden: u32,
    experts: u32,
    top_k: u32,
    mlp_in: ?[]const u8,
    route_ids: ?[]const u8,
    route_weights: ?[]const u8,
    tokens: []const u8,
    trunk_sums: ?[]const u8,
    imatrix: ?[]const u8,
    head_rows: ?[]const u8,
};

/// What the finished capture holds; a lean run lists only what it wrote.
fn layout(dc: *const dsv_cfg.Config, mode: Mode) Layout {
    const full = !mode.lean;
    return .{
        .schema = "sushi-dsv41-calibration-v1",
        .layers = dc.layers,
        .hidden = dc.dim,
        .experts = dc.experts,
        .top_k = dc.top_k,
        .mlp_in = if (full) "mlp-in-LL.bf16: [tokens, hidden] bf16 little-endian, tokens in window order" else null,
        .route_ids = if (full) "route-LL.u16: [tokens, top_k] expert ids" else null,
        .route_weights = if (full) "route-w-LL.f32: [tokens, top_k] the weights the forward applied (normalized, times the routed scale)" else null,
        .tokens = "tokens.bin: u32 ids of every window in order; ../windows.jsonl holds each window's length",
        .trunk_sums = if (full) "trunk-LL.safetensors, trunk-head.safetensors: layers.LL.<input> = sum over rows of x x^T in f32 ([in, in]; wo_a_in is [groups, in, in]) beside <name>.rows (I64); inputs: attn_in (wq_a, wkv, compressor, indexer weights), q_lora (wq_b, indexer wq_b), index_latent (indexer wk), wo_a_in, wo_b_in, ffn_in (shared w1/w3), shared_act (shared w2), engram_in (engram wkv), head_in (head)" else null,
        .imatrix = if (full) "imatrix.safetensors: layers.LL.ffn.experts.{gate_up_proj,down_proj}[.rows], per-expert second moments" else null,
        .head_rows = if (mode.head_rows) "head-in.bf16: [tokens, hidden] bf16 little-endian, tokens in window order; row r is the final RMSNorm output after the last hyper-connection collapse in the activation dtype (bf16), which the head multiplies after an f32 cast: logits = head @ row" else null,
    };
}

// ── tests: a tiny seeded DeepSeek pack (DSV41_TINY, tests/dsv41/dump_dsv41_fixtures.py) ──────────────────

const testing = std.testing;
const Trunk = @import("../trunk.zig").Trunk;

const tiny_tokenizer =
    \\{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE",
    \\ "vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}
;
const tiny_lengths = [_]usize{ 5, 13, 12, 3, 10, 7, 11, 16, 9 };

/// A model directory of its own: the fixture pack's files and a tokenizer.
fn stageTiny(a: std.mem.Allocator, io: std.Io, dst: std.Io.Dir, src_dir: []const u8) !void {
    var src = try std.Io.Dir.openDirAbsolute(io, src_dir, .{ .iterate = true });
    defer src.close(io);
    var it = src.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const n = entry.name;
        const wanted = std.mem.eql(u8, n, "config.json") or std.mem.eql(u8, n, "engram_token_map.json") or std.mem.eql(u8, n, "model.safetensors.index.json") or
            (std.mem.startsWith(u8, n, "model-") and std.mem.endsWith(u8, n, ".safetensors"));
        if (!wanted) continue;
        const bytes = try src.readFileAlloc(io, n, a, .limited(64 << 20));
        defer a.free(bytes);
        try dst.writeFile(io, .{ .sub_path = n, .data = bytes });
    }
    try dst.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try dst.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tiny_tokenizer });
}

fn tinyWindows(a: std.mem.Allocator) ![][]u32 {
    var prng = std.Random.DefaultPrng.init(7);
    const out = try a.alloc([]u32, tiny_lengths.len);
    for (out, tiny_lengths) |*w, n| {
        w.* = try a.alloc(u32, n);
        for (w.*) |*id| id.* = prng.random().uintLessThan(u32, 96);
    }
    return out;
}

fn writeTinyPrompts(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, windows: []const []const u32) !void {
    var body: std.Io.Writer.Allocating = .init(a);
    defer body.deinit();
    for (windows, 0..) |w, i| {
        try body.writer.print("{{\"id\":\"w{d}\",\"prompt_ids\":[", .{i});
        for (w, 0..) |id, k| try body.writer.print("{s}{d}", .{ if (k == 0) "" else ",", id });
        try body.writer.writeAll("]}\n");
    }
    try dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = body.written() });
}

const TinyLoaded = struct {
    loaded: kld.Loaded,

    fn init(a: std.mem.Allocator, io: std.Io, root: []const u8) !*TinyLoaded {
        const self = try a.create(TinyLoaded);
        errdefer a.destroy(self);
        var config = try model_parse.parseConfig(io, a, root);
        errdefer config.deinit(a);
        config.expert_streaming = true;
        config.expert_cache_bytes = 3 * config.num_hidden_layers * try dsv_stream.expertBytes(dsv_cfg.ofPtr(&config).?);
        config.expert_source_dir = try a.dupe(u8, root);
        config.test_skip_warm = true;
        self.loaded = .{ .allocator = a, .io = io, .config = config, .tok = try @import("../text_chat.zig").tokenizer.loadTokenizer(io, a, root), .chat_config = undefined, .weights = undefined, .xfm = undefined };
        errdefer self.loaded.tok.deinit();
        self.loaded.weights = try model_weights.loadWeightsForConfig(io, a, root, &self.loaded.config, false);
        errdefer self.loaded.weights.deinit();
        self.loaded.xfm = try Trunk.init(io, a, self.loaded.config, &self.loaded.weights);
        return self;
    }

    fn deinit(self: *TinyLoaded) void {
        const a = self.loaded.allocator;
        self.loaded.xfm.deinit();
        self.loaded.weights.deinit();
        self.loaded.tok.deinit();
        self.loaded.config.deinit(a);
        a.destroy(self);
    }
};

/// Everything a forward feeds the linears, summed in f64 from the raw inputs: the capture's oracle.
const Recorder = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    layers: usize,
    sums: [][kinds]?[]f64,
    rows: [][kinds]u64,
    mlp: []std.ArrayList(u8),
    ids: []std.ArrayList(u8),
    weights: []std.ArrayList(u8),
    drafter_rows: [64]std.ArrayList(u8) = @splat(.empty),
    /// The head's input rows, bf16, in the order the forward made them.
    head: std.ArrayList(u8) = .empty,
    /// Per layer, the sum of the squared down-projection inputs of each expert, `[experts * inter]`.
    down: [][]f64,
    experts: usize,
    inter: usize,
    record_sums: bool = true,
    record_mlp: bool = true,
    record_head: bool = true,
    record_routes: bool = true,
    record_down: bool = true,

    fn init(a: std.mem.Allocator, s: mlx.mlx_stream, dc: *const dsv_cfg.Config) !Recorder {
        const layers: usize = dc.layers;
        const sums = try a.alloc([kinds]?[]f64, layers + 1);
        for (sums) |*x| x.* = @splat(null);
        const rows = try a.alloc([kinds]u64, layers + 1);
        for (rows) |*x| x.* = @splat(0);
        const lists = try a.alloc(std.ArrayList(u8), 3 * layers);
        for (lists) |*l| l.* = .empty;
        const down = try a.alloc([]f64, layers);
        for (down) |*d| {
            d.* = try a.alloc(f64, dc.experts * dc.moe_inter);
            @memset(d.*, 0);
        }
        return .{ .a = a, .s = s, .layers = layers, .sums = sums, .rows = rows, .mlp = lists[0..layers], .ids = lists[layers .. 2 * layers], .weights = lists[2 * layers ..], .down = down, .experts = dc.experts, .inter = dc.moe_inter };
    }

    fn deinit(self: *Recorder) void {
        for (self.sums) |row| for (row) |x| if (x) |v| self.a.free(v);
        self.a.free(self.sums);
        self.a.free(self.rows);
        for (&self.drafter_rows) |*l| l.deinit(self.a);
        self.head.deinit(self.a);
        for (self.down) |d| self.a.free(d);
        self.a.free(self.down);
        const all = self.mlp.ptr[0 .. 3 * self.layers];
        for (all) |*l| l.deinit(self.a);
        self.a.free(all);
    }

    fn tap(self: *Recorder) dsv.Tap {
        return dsv.Tap.init(self, input, routes, expertAct);
    }

    fn input(ctx: *anyopaque, layer: usize, kind: dsv.TapKind, x: A) anyerror!void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        if (kind == .head_in and self.record_head) {
            var hsc = Scope.plain(self.a, self.s);
            defer hsc.deinit();
            const bytes = try hostBytes(self.a, self.s, try hsc.astype(x, .bfloat16));
            defer self.a.free(bytes);
            try self.head.appendSlice(self.a, bytes);
        }
        if (kind == .ffn_in or kind == .dspark_in) {
            if (self.record_mlp) {
                const bytes = try hostBytes(self.a, self.s, x);
                defer self.a.free(bytes);
                try (if (kind == .ffn_in) &self.mlp[layer] else &self.drafter_rows[layer]).appendSlice(self.a, bytes);
            }
            if (kind == .dspark_in) return;
        }
        if (!self.record_sums) return;
        var sc = Scope.plain(self.a, self.s);
        defer sc.deinit();
        const shape = mlx.getShape(x);
        const host = try sc_mod.hostF32(try sc.contiguous(try sc.astype(x, .float32)));
        const k = @backingInt(kind);
        const groups: usize = if (kind == .wo_a_in) @intCast(shape[1]) else 1;
        const width: usize = @intCast(shape[shape.len - 1]);
        const rows: usize = host.len / (groups * width);
        const sums = self.sums[layer][k] orelse blk: {
            const fresh = try self.a.alloc(f64, groups * width * width);
            @memset(fresh, 0);
            self.sums[layer][k] = fresh;
            break :blk fresh;
        };
        for (0..groups) |g| for (0..rows) |r| {
            const row = host[(r * groups + g) * width ..][0..width];
            const acc = sums[g * width * width ..][0 .. width * width];
            for (0..width) |i| {
                const ri: f64 = row[i];
                const acc_row = acc[i * width ..][0..width];
                for (i..width) |j| acc_row[j] += ri * row[j];
            }
        };
        for (0..groups) |g| {
            const acc = sums[g * width * width ..][0 .. width * width];
            for (0..width) |i| for (0..i) |j| {
                acc[i * width + j] = acc[j * width + i];
            };
        }
        self.rows[layer][k] += rows;
    }

    fn routes(ctx: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        if (!self.record_routes) return;
        const ids = try hostBytes(self.a, self.s, idx);
        defer self.a.free(ids);
        for (0..ids.len / 4) |i| {
            const id: u16 = @intCast(std.mem.readInt(i32, ids[i * 4 ..][0..4], .little));
            try self.ids[layer].appendSlice(self.a, std.mem.asBytes(&id));
        }
        const w = try hostBytes(self.a, self.s, wts);
        defer self.a.free(w);
        try self.weights[layer].appendSlice(self.a, w);
    }

    fn expertAct(ctx: *anyopaque, layer: usize, act: A, ids: A) anyerror!void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        if (!self.record_down) return;
        var sc = Scope.plain(self.a, self.s);
        defer sc.deinit();
        const x = try sc_mod.hostF32(try sc.contiguous(try sc.astype(act, .float32)));
        const e = try sc_mod.hostI32(try sc.contiguous(try sc.astype(ids, .int32)));
        for (e, 0..) |id, r| for (0..self.inter) |c| {
            const v = x[r * self.inter + c];
            self.down[layer][@as(usize, @intCast(id)) * self.inter + c] += @as(f64, v) * v;
        };
    }
};

/// The imatrix a capture wrote: the gate/up second moments from the rows and routes it dumped, the down ones from the recorder.
fn expectImatrixMatches(a: std.mem.Allocator, io: std.Io, root: []const u8, name: []const u8, rec: *const Recorder, hidden: usize, top_k: usize) !void {
    var file = try SumsFile.open(a, io, root, "{s}/calib/imatrix.safetensors", .{name});
    defer file.deinit(a);
    for (0..rec.layers) |layer| {
        const rows_bytes = try readFile(a, io, root, "{s}/calib/mlp-in-{d:0>2}.bf16", .{ name, layer });
        defer a.free(rows_bytes);
        const route_bytes = try readFile(a, io, root, "{s}/calib/route-{d:0>2}.u16", .{ name, layer });
        defer a.free(route_bytes);
        const tokens = rows_bytes.len / (hidden * 2);
        const want_gu = try a.alloc(f64, rec.experts * hidden);
        defer a.free(want_gu);
        @memset(want_gu, 0);
        const want_rows = try a.alloc(f64, rec.experts);
        defer a.free(want_rows);
        @memset(want_rows, 0);
        for (0..tokens) |t| for (0..top_k) |k| {
            const e = std.mem.readInt(u16, route_bytes[(t * top_k + k) * 2 ..][0..2], .little);
            want_rows[e] += 1;
            for (0..hidden) |c| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, rows_bytes[(t * hidden + c) * 2 ..][0..2], .little)) << 16;
                const v: f32 = @bitCast(bits);
                want_gu[e * hidden + c] += @as(f64, v) * v / @as(f64, @floatFromInt(tokens));
            }
        };
        var key: [96]u8 = undefined;
        const gu = (try file.tensor(try std.fmt.bufPrint(&key, "layers.{d}.ffn.experts.gate_up_proj", .{layer}))) orelse return error.ImatrixMissing;
        var peak: f64 = 0;
        for (want_gu) |v| peak = @max(peak, v);
        for (want_gu, 0..) |v, i| {
            const g: f32 = @bitCast(std.mem.readInt(u32, gu[i * 4 ..][0..4], .little));
            if (@abs(@as(f64, g) - v) > 1e-3 * peak) {
                std.debug.print("layer {d} gate_up[{d}] is {e}, the rows say {e}\n", .{ layer, i, g, v });
                return error.ImatrixMismatch;
            }
        }
        const counts = (try file.tensor(try std.fmt.bufPrint(&key, "layers.{d}.ffn.experts.gate_up_proj.rows", .{layer}))) orelse return error.ImatrixMissing;
        for (want_rows, 0..) |v, e| try testing.expectEqual(@as(f32, @floatCast(v)), @as(f32, @bitCast(std.mem.readInt(u32, counts[e * 4 ..][0..4], .little))));
        const down = (try file.tensor(try std.fmt.bufPrint(&key, "layers.{d}.ffn.experts.down_proj", .{layer}))) orelse return error.ImatrixMissing;
        var down_peak: f64 = 0;
        for (rec.down[layer]) |v| down_peak = @max(down_peak, v / @as(f64, @floatFromInt(tokens)));
        for (rec.down[layer], 0..) |v, i| {
            const g: f32 = @bitCast(std.mem.readInt(u32, down[i * 4 ..][0..4], .little));
            if (@abs(@as(f64, g) - v / @as(f64, @floatFromInt(tokens))) > 1e-3 * down_peak) {
                std.debug.print("layer {d} down[{d}] is {e}, the activations say {e}\n", .{ layer, i, g, v / @as(f64, @floatFromInt(tokens)) });
                return error.ImatrixMismatch;
            }
        }
    }
}

/// The window-major forward: a fresh state per window and `chunk`-row extends, the last row's logits as f32 bytes.
fn windowMajorLogits(a: std.mem.Allocator, m: *dsv.Model, windows: []const []const u32, chunk: usize) ![][]u8 {
    const out = try a.alloc([]u8, windows.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |b| a.free(b);
        a.free(out);
    }
    for (windows, out) |ids, *slot| {
        dsv.resetState(m);
        var at: usize = 0;
        while (at < ids.len) : (at += chunk) {
            const logits = try dsv.extendSpan(m, ids[at..@min(ids.len, at + chunk)], .last, dsv_w.SPAN);
            defer _ = mlx.mlx_array_free(logits);
            if (at + chunk >= ids.len) slot.* = try hostBytes(a, m.s, logits);
        }
        made += 1;
    }
    dsv.resetState(m);
    return out;
}

fn readFile(a: std.mem.Allocator, io: std.Io, root: []const u8, comptime fmt: []const u8, args: anytype) ![]u8 {
    const path = try std.fmt.allocPrint(a, "{s}/" ++ fmt, .{root} ++ args);
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 30));
}

const SumsFile = struct {
    raw: []u8,
    header: std.json.Parsed(std.json.Value),
    body_at: usize,

    fn open(a: std.mem.Allocator, io: std.Io, path_root: []const u8, comptime fmt: []const u8, args: anytype) !SumsFile {
        const raw = try readFile(a, io, path_root, fmt, args);
        errdefer a.free(raw);
        if (raw.len < 8) return error.Dsv41SumsCorrupt;
        const hlen = std.mem.readInt(u64, raw[0..8], .little);
        if (hlen > raw.len - 8) return error.Dsv41SumsCorrupt;
        const header = std.json.parseFromSlice(std.json.Value, a, raw[8 .. 8 + hlen], .{}) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.Dsv41SumsCorrupt;
        };
        errdefer header.deinit();
        return .{ .raw = raw, .header = header, .body_at = @intCast(8 + hlen) };
    }

    fn deinit(self: *SumsFile, a: std.mem.Allocator) void {
        self.header.deinit();
        a.free(self.raw);
    }

    fn tensor(self: *const SumsFile, name: []const u8) !?[]const u8 {
        if (self.header.value != .object) return error.Dsv41SumsCorrupt;
        if (!self.header.value.object.contains(name)) return null;
        const span = try tensorSpan(self.header.value, name, self.raw.len - self.body_at);
        return self.raw[self.body_at + span[0] ..][0 .. span[1] - span[0]];
    }
};

fn expectSumsMatch(a: std.mem.Allocator, io: std.Io, calib: []const u8, rec: *const Recorder) !void {
    var checked: usize = 0;
    for (0..rec.layers + 1) |layer| {
        var file = if (layer == rec.layers)
            try SumsFile.open(a, io, calib, "trunk-head.safetensors", .{})
        else
            try SumsFile.open(a, io, calib, "trunk-{d:0>2}.safetensors", .{layer});
        defer file.deinit(a);
        for (std.enums.values(dsv.TapKind)) |kind| {
            if ((kind == .head_in) != (layer == rec.layers)) continue;
            const k = @backingInt(kind);
            var name_buf: [64]u8 = undefined;
            const name = if (layer == rec.layers) "head_in" else try std.fmt.bufPrint(&name_buf, "layers.{d}.{s}", .{ layer, @tagName(kind) });
            const want = rec.sums[layer][k] orelse {
                if (try file.tensor(name) != null) {
                    std.debug.print("{s} is in the file and was never fed\n", .{name});
                    return error.SumsUnexpected;
                }
                continue;
            };
            const got = (try file.tensor(name)) orelse return error.SumsMissing;
            try testing.expectEqual(want.len * 4, got.len);
            var peak: f64 = 0;
            for (want) |v| peak = @max(peak, @abs(v));
            for (want, 0..) |v, i| {
                const g: f32 = @bitCast(std.mem.readInt(u32, got[i * 4 ..][0..4], .little));
                if (@abs(@as(f64, g) - v) > 2e-5 * peak) {
                    std.debug.print("{s}: element {d} is {e}, X^T X is {e} (peak {e})\n", .{ name, i, g, v, peak });
                    return error.SumsMismatch;
                }
            }
            var rows_buf: [72]u8 = undefined;
            const rows = (try file.tensor(try std.fmt.bufPrint(&rows_buf, "{s}.rows", .{name}))) orelse return error.SumsMissing;
            try testing.expectEqual(rec.rows[layer][k], std.mem.readInt(u64, rows[0..8], .little));
            checked += 1;
        }
    }
    try testing.expect(checked > rec.layers);
}

fn runTiny(a: std.mem.Allocator, io: std.Io, root: []const u8, tiny: *TinyLoaded, name: []const u8, batch: u32, chunk: usize) !void {
    var quiet: kld.Out = .{ .silent = true };
    const out_dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name });
    defer a.free(out_dir);
    const prompts = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts);
    try runLoaded(a, io, &tiny.loaded, .{ .command = .capture, .layer_major = true, .model_dir = root, .prompts = prompts, .out_dir = out_dir, .tokens = 1, .no_template = true }, batch, chunk, &quiet);
}

fn expectSameFile(a: std.mem.Allocator, io: std.Io, root: []const u8, left: []const u8, right: []const u8, comptime rel: []const u8) !void {
    const x = try readFile(a, io, root, "{s}/" ++ rel, .{left});
    defer a.free(x);
    const y = try readFile(a, io, root, "{s}/" ++ rel, .{right});
    defer a.free(y);
    try testing.expectEqualSlices(u8, x, y);
}

/// Every row, route and imatrix byte of two captures, and every window's logits.
fn expectSameCapture(a: std.mem.Allocator, io: std.Io, root: []const u8, left: []const u8, right: []const u8, layers: usize, windows: usize) !void {
    for (0..layers) |li| {
        inline for (.{ "calib/mlp-in-{d:0>2}.bf16", "calib/route-{d:0>2}.u16", "calib/route-w-{d:0>2}.f32" }) |pattern| {
            const x = try readFile(a, io, root, "{s}/" ++ pattern, .{ left, li });
            defer a.free(x);
            const y = try readFile(a, io, root, "{s}/" ++ pattern, .{ right, li });
            defer a.free(y);
            try testing.expect(x.len > 0);
            try testing.expectEqualSlices(u8, x, y);
        }
    }
    try expectSameFile(a, io, root, left, right, "calib/imatrix.safetensors");
    try expectSameFile(a, io, root, left, right, "calib/tokens.bin");
    try expectSameFile(a, io, root, left, right, "calib/head-in.bf16");
    for (0..windows) |w| {
        const x = try readFile(a, io, root, "{s}/prompts/{d:0>2}_w{d}/logits.f32", .{ left, w, w });
        defer a.free(x);
        const y = try readFile(a, io, root, "{s}/prompts/{d:0>2}_w{d}/logits.f32", .{ right, w, w });
        defer a.free(y);
        try testing.expectEqualSlices(u8, x, y);
    }
    const left_dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, left });
    defer a.free(left_dir);
    const right_dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, right });
    defer a.free(right_dir);
    var left_base = try fixture_mod.readBaseline(a, io, left_dir);
    defer left_base.deinit();
    var right_base = try fixture_mod.readBaseline(a, io, right_dir);
    defer right_base.deinit();
    try testing.expectEqual(left_base.prompts.len, right_base.prompts.len);
    for (left_base.prompts, right_base.prompts) |lp, rp| {
        try testing.expectEqualStrings(lp.id, rp.id);
        try testing.expectEqual(lp.strict_nll_mean, rp.strict_nll_mean);
        try testing.expectEqual(lp.strict_perplexity, rp.strict_perplexity);
        try testing.expect(lp.entropy_mean > 0);
        try testing.expectEqual(lp.entropy_mean, rp.entropy_mean);
    }
}

test "deepseek_v41 layer-major capture equals the window-major forward byte for byte at any batch size and chunk, and its trunk sums are X^T X (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    const windows = try tinyWindows(a);
    defer {
        for (windows) |w| a.free(w);
        a.free(windows);
    }
    try writeTinyPrompts(a, io, tmp.dir, windows);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const tiny = try TinyLoaded.init(a, io, root);
    defer tiny.deinit();
    const m = dsv_w.upper.modelOf(&tiny.loaded.xfm).?;
    const layers = m.cfg.layers;

    var first_dir: ?[]const u8 = null;
    defer if (first_dir) |d| a.free(d);
    for ([_]usize{ 4, 64 }) |chunk| {
        var rec = try Recorder.init(a, m.s, &m.cfg);
        defer rec.deinit();
        // A tapped forward runs every layer over every row, as the calibration files need. A window whose last chunk
        // is wider than the attention window takes the CED replay's logits, the served forward's, which the capture
        // forks beside its tapped pass.
        m.tap = rec.tap();
        defer m.tap = null;
        const want_logits = try windowMajorLogits(a, m, windows, chunk);
        m.tap = null;
        if (chunk > m.cfg.window) {
            const served = try windowMajorLogits(a, m, windows, chunk);
            defer {
                for (served) |b| a.free(b);
                a.free(served);
            }
            for (windows, want_logits, served) |ids, *x, y| if ((ids.len - 1) % chunk + 1 > m.cfg.window) @memcpy(x.*, y);
        }
        defer {
            for (want_logits) |b| a.free(b);
            a.free(want_logits);
        }
        var base: ?[]const u8 = null;
        defer if (base) |b| a.free(b);
        // The batch compare runs at one chunk width; the wide chunk takes the CED replay's logits.
        const batches: []const u32 = if (chunk == 4) &.{ 1, 3 } else &.{3};
        for (batches) |batch| {
            const name = try std.fmt.allocPrint(a, "t1618-lm-c{d}-b{d}", .{ chunk, batch });
            defer if (base != null) a.free(name);
            try runTiny(a, io, root, tiny, name, batch, chunk);
            // Head rows are on by default.
            const head_got = try readFile(a, io, root, "{s}/calib/head-in.bf16", .{name});
            defer a.free(head_got);
            try testing.expect(head_got.len > 0);
            try testing.expectEqualSlices(u8, rec.head.items, head_got);
            for (windows, 0..) |_, w| {
                const got = try readFile(a, io, root, "{s}/prompts/{d:0>2}_w{d}/logits.f32", .{ name, w, w });
                defer a.free(got);
                try testing.expectEqualSlices(u8, want_logits[w], got);
            }
            for (0..layers) |li| {
                inline for (.{ .{ "mlp-in-{d:0>2}.bf16", "mlp" }, .{ "route-{d:0>2}.u16", "ids" }, .{ "route-w-{d:0>2}.f32", "weights" } }) |pair| {
                    const got = try readFile(a, io, root, "{s}/calib/" ++ pair[0], .{ name, li });
                    defer a.free(got);
                    try testing.expect(got.len > 0);
                    try testing.expectEqualSlices(u8, @field(rec, pair[1])[li].items, got);
                }
            }
            for (m.cfg.dspark.targets[0..m.cfg.dspark.n_targets]) |t| {
                const got = try readFile(a, io, root, "{s}/calib/dspark-in-{d:0>2}.bf16", .{ name, t });
                defer a.free(got);
                try testing.expect(got.len > 0);
                try testing.expectEqualSlices(u8, rec.drafter_rows[t].items, got);
            }
            const calib = try std.fmt.allocPrint(a, "{s}/{s}/calib", .{ root, name });
            defer a.free(calib);
            try expectSumsMatch(a, io, calib, &rec);
            try expectImatrixMatches(a, io, root, name, &rec, m.cfg.dim, m.cfg.top_k);
            if (base) |b| {
                try expectSameCapture(a, io, root, b, name, layers, windows.len);
            } else {
                base = try a.dupe(u8, name);
                if (first_dir == null) first_dir = try a.dupe(u8, name);
            }
        }
    }
    try testing.expect(dsv_stream.streamPinnedLeases(dsv_w.upper.expertsOf(&tiny.loaded.xfm).?) > 0);
}

test "deepseek_v41 layer-major logits are the generic window-major capture's fixture, file for file (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    const windows = try tinyWindows(a);
    defer {
        for (windows) |w| a.free(w);
        a.free(windows);
    }
    try writeTinyPrompts(a, io, tmp.dir, windows);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const tiny = try TinyLoaded.init(a, io, root);
    defer tiny.deinit();

    var quiet: kld.Out = .{ .silent = true };
    const prompts = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts);
    const generic = try std.fmt.allocPrint(a, "{s}/t1704-generic", .{root});
    defer a.free(generic);
    try kld.runCapture(io, a, &tiny.loaded, .{ .model_dir = root, .prompts = prompts, .out_dir = generic, .tokens = 1, .no_template = true }, &quiet);
    try runTiny(a, io, root, tiny, "t1704-lm", 4, chunk_rows);
    for (0..windows.len) |w| {
        inline for (.{ "logits.f32", "prompt_tokens.txt", "generated_tokens.txt" }) |leaf| {
            const x = try readFile(a, io, root, "t1704-generic/prompts/{d:0>2}_w{d}/" ++ leaf, .{ w, w });
            defer a.free(x);
            const y = try readFile(a, io, root, "t1704-lm/prompts/{d:0>2}_w{d}/" ++ leaf, .{ w, w });
            defer a.free(y);
            try testing.expectEqualSlices(u8, x, y);
        }
    }
    // The fixture reads back through compare's own loader.
    const lm = try std.fmt.allocPrint(a, "{s}/t1704-lm", .{root});
    defer a.free(lm);
    var base = try fixture_mod.readBaseline(a, io, lm);
    defer base.deinit();
    try testing.expectEqual(windows.len, base.prompts.len);
}

test "deepseek_v41 layer-major capture interrupted inside a batch resumes to the uninterrupted bytes, at another batch size too (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    const windows = try tinyWindows(a);
    defer {
        for (windows) |w| a.free(w);
        a.free(windows);
    }
    try writeTinyPrompts(a, io, tmp.dir, windows);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const tiny = try TinyLoaded.init(a, io, root);
    defer tiny.deinit();
    const layers = dsv_w.upper.modelOf(&tiny.loaded.xfm).?.cfg.layers;

    try runTiny(a, io, root, tiny, "t1747-whole", 3, 4);
    // Batch one is windows 0..2: 2 + 4 + 3 chunk passes per layer.
    const batch_one = (2 + 4 + 3) * layers;
    const name = "t1747-other";
    interrupt_layers_for_test = batch_one + 20;
    defer interrupt_layers_for_test = null;
    try expectError(error.TestInterrupted, runTiny(a, io, root, tiny, name, 3, 4));
    interrupt_layers_for_test = null;
    // A different run's command refuses to adopt the staging.
    try expectError(error.Dsv41LayerMajorResumeMismatch, runTiny(a, io, root, tiny, name, 3, 5));
    try runTiny(a, io, root, tiny, name, 2, 4);
    try expectSameCapture(a, io, root, "t1747-whole", name, layers, windows.len);
}

test "deepseek_v41 layer-major capture: flags it takes and refuses, and the batch the budget buys" {
    const cfg = model.ModelConfig{ .model_type = "deepseek_v41" };
    const ok = kld.Options{ .command = .capture, .layer_major = true, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 };
    try testing.expect(try accepts(&cfg, ok));
    try testing.expect(!try accepts(&cfg, .{ .command = .capture, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 }));
    try testing.expect(!try accepts(&model.ModelConfig{ .model_type = "mistral5" }, ok));
    var bad = ok;
    bad.tokens = 4;
    try expectError(error.Dsv41LayerMajorNeedsOneRow, accepts(&cfg, bad));
    bad = ok;
    bad.hidden_out = "/x";
    try expectError(error.Dsv41HiddenCaptureUnsupported, accepts(&cfg, bad));
    bad = ok;
    bad.ssd_budget_bytes = 0;
    try testing.expect(try accepts(&cfg, bad));
    bad = ok;
    bad.pick_tolerance = 0.1;
    try expectError(error.Dsv41CaptureNeedsLosslessStreaming, accepts(&cfg, bad));
    // A wired margin is refused where one is given and is not zero; an omitted flag gives none.
    bad = ok;
    bad.wired_margin_bytes = 0;
    try testing.expect(try accepts(&cfg, bad));
    bad.wired_margin_bytes = 1 << 30;
    try expectError(error.Dsv41CaptureNeedsLosslessStreaming, accepts(&cfg, bad));
    bad = ok;
    bad.imatrix_out = "/x.safetensors";
    try testing.expect(try accepts(&cfg, bad));
    try refuse(&cfg, loadOptions(bad, 1 << 30, 0));

    // The release's geometry.
    var dc = dsv_cfg.Config{ .vocab = 129280, .dim = 5120, .layers = 40, .heads = 64, .head_dim = 512, .q_lora = 1280, .o_lora = 1024, .o_groups = 8, .window = 128, .experts = 384, .top_k = 6, .moe_inter = 2304, .hc_mult = 4, .index_heads = 64, .index_head_dim = 128, .index_topk = 512, .wide_arms = .kernels };
    dc.engram = .{ .n = 2, .max_ngram = 4, .heads = 8, .head_dim = 256 };
    const per_expert = try dsv_stream.expertBytes(&dc);
    try testing.expectEqual(@as(u64, 18_800_640), per_expert);
    const floor = try floorBudget(&dc, 12 << 30, per_expert);
    try testing.expectEqual(@as(u32, batch_cap), try batchWindows(&dc, 100 << 30, floor, chunk_rows));
    try expectError(error.Dsv41CaptureBudgetTooSmall, batchWindows(&dc, floor, floor, chunk_rows));
    // A budget that carries exactly half a batch beside the floor and the reserve buys half a batch.
    const reserve = dc.chunkCap(chunk_rows, chunk_rows) + sumsBytes(&dc) + (2 << 30);
    const half = floor + reserve + carriedPerWindow(&dc, chunk_rows) * (batch_cap / 2);
    try testing.expectEqual(@as(u32, batch_cap / 2), try batchWindows(&dc, half, floor, chunk_rows));
    try testing.expectEqual(@as(u32, batch_cap / 2 - 1), try batchWindows(&dc, half - 1, floor, chunk_rows));
}

test "deepseek_v41 layer-major capture: with no --ssd-budget-gb the capture is still taken (DSV41_TINY)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var cfg = try model_parse.parseConfig(io, testing.allocator, try dsv_test.fixtureDir());
    defer cfg.deinit(testing.allocator);
    const no_flag = kld.Options{ .command = .capture, .layer_major = true, .no_template = true, .tokens = 1 };
    try testing.expect(try accepts(&cfg, no_flag));
}

test "deepseek_v41 layer-major capture: with no budget the batch is sized from the RAM default, or refused naming the flag (DSV41_TINY)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try dsv_test.fixtureDir();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const dc = dsv_cfg.of(&cfg).?;
    const floor = try captureFloor(io, a, &cfg, dir);
    const no_flag = kld.Options{ .model_dir = dir, .command = .capture, .layer_major = true, .no_template = true, .tokens = 1 };

    // A streamed tier: W is what an explicit budget of the default's size buys.
    for ([_]streaming_budget.RamTier{ .gb96, .gb128 }) |tier| {
        var serve_wait: bills_machine.SettleBudget = .{};
        const serve = model_load_streaming.ramDefaultFor(io, a, &cfg, dir, tier, false, 0, &serve_wait);
        const got = try sizeBatch(io, a, &cfg, no_flag, floor, tier);
        try testing.expectEqual(streaming_budget.SsdBudgetOrigin.ram_default, got.budget.origin);
        try testing.expectEqual(serve.bytes, got.budget.bytes);
        var explicit = no_flag;
        explicit.ssd_budget_bytes = serve.bytes;
        try testing.expectEqual(got.batch, (try sizeBatch(io, a, &cfg, explicit, floor, tier)).batch);
        try testing.expectEqual(try batchWindows(&dc, serve.bytes, floor, chunk_rows), got.batch);
    }

    // A default that cannot clear the capture's floor buys no window, on a streamed tier and a resident one alike.
    for ([_]streaming_budget.RamTier{ .gb96, .gb192 }) |tier| {
        var granted_wait: bills_machine.SettleBudget = .{};
        const granted = model_load_streaming.ramDefaultFor(io, a, &cfg, dir, tier, false, 0, &granted_wait).bytes;
        try expectError(error.Dsv41CaptureRamDefaultTooSmall, sizeBatch(io, a, &cfg, no_flag, granted, tier));
        try expectError(error.Dsv41CaptureRamDefaultTooSmall, sizeBatch(io, a, &cfg, no_flag, granted - minBudget(&dc, 0, chunk_rows) + 1, tier));
        try testing.expectEqual(@as(u32, 1), (try sizeBatch(io, a, &cfg, no_flag, granted - minBudget(&dc, 0, chunk_rows), tier)).batch);
    }
    var buf: [320]u8 = undefined;
    const line = ramDefaultTooSmallLine(&buf, .{ .bytes = 3 << 30, .origin = .ram_default, .setting_ignored = false, .resident = true }, 5 << 30);
    try testing.expectEqualStrings("[kld] the RAM default ssd budget (3.0 GiB, resident) does not fit this layer-major capture, which needs at least 5.0 GiB for one window: pass --memory-budget-gb <GB>", line);

    // A box outside the tiers has no default to take.
    try expectError(error.ExpertStreamingRequired, sizeBatch(io, a, &cfg, no_flag, floor, null));
}

test "deepseek_v41 layer-major capture: an explicit budget sizes the batch as before, whatever the tier (DSV41_TINY)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try dsv_test.fixtureDir();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const dc = dsv_cfg.of(&cfg).?;
    const floor = try captureFloor(io, a, &cfg, dir);
    var opts = kld.Options{ .model_dir = dir, .command = .capture, .layer_major = true, .no_template = true, .tokens = 1, .ssd_budget_bytes = 100 << 30 };
    for ([_]?streaming_budget.RamTier{ null, .gb96, .gb192 }) |tier| {
        const got = try sizeBatch(io, a, &cfg, opts, floor, tier);
        try testing.expectEqual(streaming_budget.SsdBudgetOrigin.flag, got.budget.origin);
        try testing.expectEqual(@as(u64, 100 << 30), got.budget.bytes);
        try testing.expectEqual(try batchWindows(&dc, 100 << 30, floor, chunk_rows), got.batch);
    }
    opts.ssd_budget_bytes = floor;
    try expectError(error.Dsv41CaptureBudgetTooSmall, sizeBatch(io, a, &cfg, opts, floor, .gb96));
    opts.batch_windows = 3;
    try testing.expectEqual(@as(u32, 3), (try sizeBatch(io, a, &cfg, opts, floor, .gb96)).batch);
}

/// The head applied to row `row` of the stored head inputs must give the logits the capture wrote for that window.
fn expectHeadRowLogits(a: std.mem.Allocator, io: std.Io, root: []const u8, name: []const u8, m: *dsv.Model, head_rows: []const u8, windows: []const []const u32) !void {
    const d = m.cfg.dim;
    var at: usize = 0;
    for (windows, 0..) |ids, w| {
        at += ids.len;
        const raw = head_rows[(at - 1) * d * 2 ..][0 .. d * 2];
        const row = try a.alloc(f32, d);
        defer a.free(row);
        for (row, 0..) |*o, i| o.* = @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
        var sc = Scope.plain(a, m.s);
        defer sc.deinit();
        const got = try sc_mod.hostF32(try sc.contiguous(try m.head.apply(&sc, try sc.floats(row, &.{ 1, sc_mod.ci(d) }))));
        const want_bytes = try readFile(a, io, root, "{s}/prompts/{d:0>2}_w{d}/logits.f32", .{ name, w, w });
        defer a.free(want_bytes);
        const want = std.mem.bytesAsSlice(f32, want_bytes);
        try testing.expectEqual(want.len, got.len);
        var scale: f32 = 0;
        var worst: f32 = 0;
        for (want, got) |x, y| {
            scale = @max(scale, @abs(x));
            worst = @max(worst, @abs(x - y));
        }
        try testing.expect(scale > 0);
        try testing.expect(worst <= 1e-3 * scale);
    }
}

fn expectMissing(a: std.mem.Allocator, io: std.Io, root: []const u8, comptime fmt: []const u8, args: anytype) !void {
    const path = try std.fmt.allocPrint(a, "{s}/" ++ fmt, .{root} ++ args);
    defer a.free(path);
    try expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, path, .{}));
}

fn runTinyMode(a: std.mem.Allocator, io: std.Io, root: []const u8, tiny: *TinyLoaded, name: []const u8, batch: u32, chunk: usize, mode: Mode) !void {
    var quiet: kld.Out = .{ .silent = true };
    const out_dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name });
    defer a.free(out_dir);
    const prompts = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts);
    try runLoadedMode(a, io, &tiny.loaded, .{ .command = .capture, .layer_major = true, .model_dir = root, .prompts = prompts, .out_dir = out_dir, .tokens = 1, .no_template = true }, batch, chunk, &quiet, mode);
}

test "deepseek_v41 layer-major capture: head rows are the head's input for every row, and a lean run writes only those and resumes (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    const windows = try tinyWindows(a);
    defer {
        for (windows) |w| a.free(w);
        a.free(windows);
    }
    try writeTinyPrompts(a, io, tmp.dir, windows);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const tiny = try TinyLoaded.init(a, io, root);
    defer tiny.deinit();
    const m = dsv_w.upper.modelOf(&tiny.loaded.xfm).?;
    const layers = m.cfg.layers;
    var tokens: usize = 0;
    for (windows) |w| tokens += w.len;

    var rec = try Recorder.init(a, m.s, &m.cfg);
    defer rec.deinit();
    rec.record_sums = false;
    rec.record_mlp = false;
    rec.record_routes = false;
    rec.record_down = false;
    m.tap = rec.tap();
    defer m.tap = null;
    const want_logits = try windowMajorLogits(a, m, windows, 4);
    m.tap = null;
    defer {
        for (want_logits) |b| a.free(b);
        a.free(want_logits);
    }
    try testing.expectEqual(tokens * m.cfg.dim * 2, rec.head.items.len);

    try runTinyMode(a, io, root, tiny, "full", 3, 4, .{});
    const full = try readFile(a, io, root, "full/calib/head-in.bf16", .{});
    defer a.free(full);
    try testing.expectEqualSlices(u8, rec.head.items, full);
    try expectHeadRowLogits(a, io, root, "full", m, full, windows);
    const layout_json = try readFile(a, io, root, "full/calib/../layout.json", .{});
    defer a.free(layout_json);
    try testing.expect(std.mem.indexOf(u8, layout_json, "\"head_rows\": \"head-in.bf16") != null);

    // Explicit opt-out: no head-in.bf16 written, and layout.json records head_rows as null.
    try runTinyMode(a, io, root, tiny, "no-head", 3, 4, .{ .head_rows = false });
    try expectMissing(a, io, root, "no-head/calib/head-in.bf16", .{});
    const no_head_layout = try readFile(a, io, root, "no-head/calib/../layout.json", .{});
    defer a.free(no_head_layout);
    try testing.expect(std.mem.indexOf(u8, no_head_layout, "\"head_rows\": null") != null);
    for (0..windows.len) |w| {
        const got = try readFile(a, io, root, "full/prompts/{d:0>2}_w{d}/logits.f32", .{ w, w });
        defer a.free(got);
        try testing.expectEqualSlices(u8, want_logits[w], got);
    }

    // Lean: the same rows and logits, and none of the other calibration outputs.
    try runTinyMode(a, io, root, tiny, "lean", 2, 4, .{ .head_rows = true, .lean = true });
    const lean = try readFile(a, io, root, "lean/calib/head-in.bf16", .{});
    defer a.free(lean);
    try testing.expectEqualSlices(u8, full, lean);
    try expectSameFile(a, io, root, "full", "lean", "calib/tokens.bin");
    try expectSameFile(a, io, root, "full", "lean", "windows.jsonl");
    for (0..windows.len) |w| {
        const x = try readFile(a, io, root, "full/prompts/{d:0>2}_w{d}/logits.f32", .{ w, w });
        defer a.free(x);
        const y = try readFile(a, io, root, "lean/prompts/{d:0>2}_w{d}/logits.f32", .{ w, w });
        defer a.free(y);
        try testing.expectEqualSlices(u8, x, y);
    }
    try expectMissing(a, io, root, "lean/calib/mlp-in-00.bf16", .{});
    try expectMissing(a, io, root, "lean/calib/route-00.u16", .{});
    try expectMissing(a, io, root, "lean/calib/route-w-00.f32", .{});
    try expectMissing(a, io, root, "lean/calib/trunk-00.safetensors", .{});
    try expectMissing(a, io, root, "lean/calib/trunk-head.safetensors", .{});
    try expectMissing(a, io, root, "lean/calib/imatrix.safetensors", .{});
    for (m.cfg.dspark.targets[0..m.cfg.dspark.n_targets]) |t| try expectMissing(a, io, root, "lean/calib/dspark-in-{d:0>2}.bf16", .{t});
    const lean_dir = try std.fmt.allocPrint(a, "{s}/lean", .{root});
    defer a.free(lean_dir);
    var base = try fixture_mod.readBaseline(a, io, lean_dir);
    base.deinit();

    // A lean run interrupted inside the second batch resumes to the uninterrupted rows; another mode is refused.
    const batch_one = (2 + 4 + 3) * layers;
    for ([_]struct { name: []const u8, mode: Mode }{.{ .name = "cut-lean", .mode = .{ .head_rows = true, .lean = true } }}) |c| {
        interrupt_layers_for_test = batch_one + 20;
        defer interrupt_layers_for_test = null;
        try expectError(error.TestInterrupted, runTinyMode(a, io, root, tiny, c.name, 3, 4, c.mode));
        interrupt_layers_for_test = null;
        const other: Mode = if (c.mode.lean) .{ .head_rows = true } else .{ .head_rows = false };
        try expectError(error.Dsv41LayerMajorResumeMismatch, runTinyMode(a, io, root, tiny, c.name, 3, 4, other));
        try expectError(error.Dsv41LayerMajorResumeMismatch, runTinyMode(a, io, root, tiny, c.name, 3, 4, .{ .head_rows = false }));
        try runTinyMode(a, io, root, tiny, c.name, 3, 4, c.mode);
        const got = try readFile(a, io, root, "{s}/calib/head-in.bf16", .{c.name});
        defer a.free(got);
        try testing.expectEqualSlices(u8, full, got);
    }
}

test "deepseek_v41 capture: head_rows default on, opt-out, layout, diskBytes, and lean refusal" {
    try expectError(error.Dsv41CaptureLeanNeedsHeadRows, checkedMode(false, true));
    try testing.expectEqual(Mode{ .head_rows = true, .lean = false }, try (Mode{}).check());
    try testing.expectEqualStrings("head-rows", (Mode{}).tag().?);
    try testing.expectEqual(Mode{ .head_rows = true, .lean = true }, try (Mode{ .lean = true }).check());
    try testing.expectEqualStrings("head-rows-lean", (Mode{ .lean = true }).tag().?);
    try testing.expectEqual(@as(?[]const u8, null), (Mode{ .head_rows = false }).tag());

    const dc: dsv_cfg.Config = .{ .layers = 4, .dim = 64, .experts = 8, .top_k = 2 };
    const l_def = layout(&dc, .{});
    try testing.expect(l_def.head_rows != null and std.mem.startsWith(u8, l_def.head_rows.?, "head-in.bf16"));
    try testing.expect(l_def.mlp_in != null and l_def.trunk_sums != null and l_def.imatrix != null);
    const l_off = layout(&dc, .{ .head_rows = false });
    try testing.expect(l_off.head_rows == null);
    try testing.expect(l_off.mlp_in != null and l_off.trunk_sums != null and l_off.imatrix != null);
    const l_lean = layout(&dc, .{ .lean = true });
    try testing.expect(l_lean.head_rows != null and std.mem.startsWith(u8, l_lean.head_rows.?, "head-in.bf16"));
    try testing.expect(l_lean.mlp_in == null and l_lean.route_ids == null and l_lean.route_weights == null and l_lean.trunk_sums == null and l_lean.imatrix == null);

    // Default diskBytes accounts for head-in.bf16 (`dim * 2` bytes/token); opt-out omits it.
    try testing.expectEqual(@as(u64, 100 * dc.dim * 2), diskBytes(&dc, 100, 2, 32, .{}) - diskBytes(&dc, 100, 2, 32, .{ .head_rows = false }));
}

test "deepseek_v41 layer-major capture on the composed op chains writes the imatrix too (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    const windows = try tinyWindows(a);
    defer {
        for (windows) |w| a.free(w);
        a.free(windows);
    }
    try writeTinyPrompts(a, io, tmp.dir, windows);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const tiny = try TinyLoaded.init(a, io, root);
    defer tiny.deinit();
    const m = dsv_w.upper.modelOf(&tiny.loaded.xfm).?;
    const orig_fused = m.fused;
    m.fused = false;
    defer m.fused = orig_fused;

    var rec = try Recorder.init(a, m.s, &m.cfg);
    defer rec.deinit();
    rec.record_sums = false;
    rec.record_mlp = false;
    rec.record_head = false;
    rec.record_routes = false;
    m.tap = rec.tap();
    defer m.tap = null;
    const want_logits = try windowMajorLogits(a, m, windows, 4);
    m.tap = null;
    defer {
        for (want_logits) |b| a.free(b);
        a.free(want_logits);
    }
    try runTiny(a, io, root, tiny, "t2040-composed", 3, 4);
    for (windows, 0..) |_, w| {
        const got = try readFile(a, io, root, "t2040-composed/prompts/{d:0>2}_w{d}/logits.f32", .{ w, w });
        defer a.free(got);
        try testing.expectEqualSlices(u8, want_logits[w], got);
    }
    try testing.expect(rec.down[0][0] + rec.down[0][1] > 0);
    try expectImatrixMatches(a, io, root, "t2040-composed", &rec, m.cfg.dim, m.cfg.top_k);
}

test "deepseek_v41 capture: the floor budget is the least the streamed load's plan accepts (DSV41_TINY)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try dsv_test.fixtureDir();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const floor = try captureFloor(io, a, &cfg, dir);
    const plan = try model_load_streaming.planExpertStreaming(io, a, &cfg, dir, floor, false);
    try testing.expectEqual(@as(u16, 2), plan.cache.slots_per_layer);
    try expectError(error.SsdBudgetBelowResident, model_load_streaming.planExpertStreaming(io, a, &cfg, dir, floor - 1, false));
}

test "kld: deepseek_v41 refuses by name what its module-owned state cannot honor" {
    const config = model.ModelConfig{ .model_type = "deepseek_v41" };
    try refuse(&config, .{});
    try refuse(&config, .{ .kv_quant_config = trunk_mod.KVQuantConfig.symI8(), .kv_quant_given = true });
    try expectError(error.Dsv41KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = trunk_mod.KVQuantConfig.affine(8), .kv_quant_given = true }));
    try expectError(error.Dsv41KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = trunk_mod.KVQuantConfig.affine(4), .kv_quant_given = true }));
    try expectError(error.Dsv41KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = trunk_mod.KVQuantConfig.affine(6), .kv_quant_given = true }));
    try expectError(error.Dsv41KvQuantUnsupported, refuse(&config, .{ .kv_quant_config = .dense, .kv_quant_given = true }));
    try expectError(error.Dsv41HasNoQwenGdnState, refuse(&config, .{ .qwen_gdn_f32 = false }));
    try expectError(error.Dsv41HiddenCaptureUnsupported, refuse(&config, .{ .hidden_out = "/x" }));
    try expectError(error.Dsv41ImatrixCaptureUnsupported, refuse(&config, .{ .imatrix_out = "/x.safetensors" }));
    const qwen = model.ModelConfig{ .model_type = "qwen4_exp" };
    try refuse(&qwen, .{ .qwen_gdn_f32 = false, .kv_quant_config = trunk_mod.KVQuantConfig.affine(8) });
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "kld: deepseek_v41 capture refuses TF32=1, sets TF32=0 cleanly, refuses already-read TF32, and leaves compare unrestricted" {
    const a = testing.allocator;
    const offline = @import("../arch/offline.zig");
    const matmul = @import("../tensor/matmul.zig");
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_canon) |v| {
        _ = setenv("SUSHI_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("SUSHI_ENABLE_TF32");
    };
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_legacy) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    defer {
        matmul.cacheTf32ForTest(null);
        matmul.testPtrs().mlx_tf32_for_test.* = null;
    }

    var config = model.ModelConfig{ .model_type = "deepseek_v41" };
    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = setenv("MLX_ENABLE_TF32", "1", 1);
    try expectError(error.Dsv41KldNeedsTf32Off, offline.beforeLoad(&config, .{}));
    try expectError(error.Dsv41KldNeedsTf32Off, offline.beforeLoad(&config, .{ .command = .capture, .layer_major = true }));
    try offline.beforeLoad(&config, .{ .command = .compare });

    _ = unsetenv("MLX_ENABLE_TF32");
    _ = setenv("SUSHI_ENABLE_TF32", "1", 1);
    try expectError(error.Dsv41KldNeedsTf32Off, offline.beforeLoad(&config, .{}));

    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = unsetenv("MLX_ENABLE_TF32");
    matmul.cacheTf32ForTest(true);
    matmul.testPtrs().mlx_tf32_for_test.* = false;
    try offline.beforeLoad(&config, .{ .command = .capture });
    try testing.expectEqualStrings("0", std.mem.span(std.c.getenv("SUSHI_ENABLE_TF32").?));
    try testing.expect(!(try matmul.gpu()).tf32);
    try testing.expect(!matmul.tf32Units());

    // Teacher baseline.json stamps tf32=false alongside completeBaseline once beforeLoad enforces TF32 off.
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try fixture_mod.writeBaseline(a, io, root, .{
        .label = "dsv41-teacher",
        .model = "/m",
        .run = "dsv41-teacher",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "standard4",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 1,
        .top_k = 10,
        .elapsed_secs = 0.1,
    }, &.{});
    try util.completeBaseline(a, io, root, 0, 1);
    try kld.stampBaselineTf32(a, io, root, kld.captureTf32Enabled());
    {
        const raw = try tmp.dir.readFileAlloc(io, "baseline.json", a, .limited(1 << 20));
        defer a.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try testing.expectEqual(false, parsed.value.object.get("tf32").?.bool);
        try testing.expectEqual(true, parsed.value.object.get("complete").?.bool);
    }

    if ((try matmul.gpu()).nax) {
        _ = unsetenv("SUSHI_ENABLE_TF32");
        _ = unsetenv("MLX_ENABLE_TF32");
        matmul.cacheTf32ForTest(true);
        matmul.testPtrs().mlx_tf32_for_test.* = true;
        try expectError(error.Dsv41KldTf32AlreadyRead, offline.beforeLoad(&config, .{ .command = .capture }));
    }
}

test "kld: a deepseek_v41 load with no budget takes the RAM default, and a box outside the tiers is refused by name (DSV41_TINY)" {
    const dir = try dsv_test.fixtureDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    var cfg = try model_parse.parseConfig(io, testing.allocator, dir);
    defer cfg.deinit(testing.allocator);
    if (streaming_budget.ramDefaultTierFor(&cfg) == null) {
        try expectError(error.ExpertStreamingRequired, kld.loadModel(io, testing.allocator, .{ .model_dir = dir }));
    } else if (kld.loadModel(io, testing.allocator, .{ .model_dir = dir })) |l| l.deinit() else |e| try testing.expect(e != error.ExpertStreamingRequired);
    try expectError(error.Dsv41KvQuantUnsupported, kld.loadModel(io, testing.allocator, .{ .model_dir = dir, .kv_quant_config = trunk_mod.KVQuantConfig.affine(4), .kv_quant_given = true, .ssd_budget_bytes = 1 << 30 }));
}

test "kld: a deepseek_v41 teacher captures and compare reads it back (DSV41_TINY)" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dsv41_model = @import("dsv41_forward_call.zig");
    const dsv41_stream = @import("dsv41_forward_call.zig");
    const dir = try dsv_test.fixtureDir();
    try mlx.requireGpu();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE",
        \\ "vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data =
        \\{"id":"p0","prompt_ids":[0,17,23,5,42,8,61,3,90,12,4]}
        \\{"id":"p1","prompt_ids":[0,33,7,70]}
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try arena.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);

    var config = try model_parse.parseConfig(io, allocator, dir);
    config.expert_streaming = true;
    config.expert_cache_bytes = 3 * config.num_hidden_layers * try dsv41_stream.expertBytes(dsv_cfg.ofPtr(&config).?);
    config.expert_source_dir = try allocator.dupe(u8, dir);
    var loaded = kld.Loaded{ .allocator = allocator, .io = io, .config = config, .tok = try tokenizer_mod.loadTokenizer(io, allocator, root), .chat_config = undefined, .weights = undefined, .xfm = undefined };
    defer loaded.config.deinit(allocator);
    defer loaded.tok.deinit();
    loaded.weights = try model_weights.loadWeightsForConfig(io, allocator, dir, &loaded.config, false);
    defer loaded.weights.deinit();
    loaded.xfm = try trunk_mod.Trunk.init(io, allocator, loaded.config, &loaded.weights);
    defer loaded.xfm.deinit();
    try testing.expectEqual(@as(u32, 1), loaded.config.eos_token_ids[0]);

    var quiet: kld.Out = .{ .silent = true };
    const teacher = try std.fmt.allocPrint(arena, "{s}/teacher", .{root});
    dsv41_model.setFused(dsv_w.upper.modelOf(&loaded.xfm).?, true);
    try kld.runCapture(io, allocator, &loaded, .{ .model_dir = root, .prompts = try std.fmt.allocPrint(arena, "{s}/prompts.jsonl", .{root}), .out_dir = teacher, .tokens = 4, .no_template = true }, &quiet);
    var base = try fixture_mod.readBaseline(allocator, io, teacher);
    defer base.deinit();
    try testing.expectEqual(@as(usize, 2), base.prompts.len);
    try testing.expectEqualStrings("bf16", base.kv_cache_format);

    // The composed arm replays its own teacher bit for bit.
    const json_path = try std.fmt.allocPrint(arena, "{s}/compare.json", .{root});
    try kld.runCompare(io, allocator, &loaded, .{ .command = .compare, .model_dir = root, .fixture = teacher, .json_out = json_path }, &quiet);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, json_path, arena, .limited(1 << 22));
    const parsed = try std.json.parseFromSlice(std.json.Value, arena, text, .{});
    const o = parsed.value.object;
    try testing.expectEqualStrings(fixture_mod.COMPARE_SCHEMA, o.get("schema").?.string);
    try testing.expectEqual(@as(f64, 8), try util.jsonNumber(o.get("positions").?));
    try testing.expectEqual(@as(usize, 2), o.get("prompts").?.array.items.len);
    try testing.expectEqual(@as(f64, 0), try util.jsonNumber(o.get("mean_kld_to_eos").?));
    try testing.expectEqual(@as(f64, 1), try util.jsonNumber(o.get("mean_top1").?));
}

test "deepseek_v41 layer-major capture runs end to end and resumes on a Sushi Cooler load (DSV41_TINY)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const src = try dsv_test.fixtureDir();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try stageTiny(a, io, tmp.dir, src);
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = "{\"id\":\"a\",\"prompt\":\"ab\"}\n{\"id\":\"b\",\"prompt\":\"cd\"}\n" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const prompts = try std.fmt.allocPrint(a, "{s}/prompts.jsonl", .{root});
    defer a.free(prompts);
    const out_dir = try std.fmt.allocPrint(a, "{s}/cap", .{root});
    defer a.free(out_dir);

    var config = try model_parse.parseConfig(io, a, root);
    config.expert_streaming = true;
    config.expert_cache_bytes = 3 * config.num_hidden_layers * try dsv_stream.expertBytes(dsv_cfg.ofPtr(&config).?);
    config.expert_source_dir = try a.dupe(u8, root);
    config.test_skip_warm = true;
    var loaded = kld.Loaded{
        .allocator = a,
        .io = io,
        .config = config,
        .tok = undefined,
        .chat_config = undefined,
        .weights = undefined,
        .xfm = undefined,
    };
    defer loaded.config.deinit(a);
    loaded.tok = try tokenizer_mod.loadTokenizer(io, a, root);
    defer loaded.tok.deinit();
    loaded.weights = try model_weights.loadWeightsForConfig(io, a, root, &loaded.config, false);
    defer loaded.weights.deinit();
    loaded.xfm = try model_load_weights.initTrunk(io, a, &loaded.config, &loaded.weights);
    defer loaded.xfm.deinit();

    var quiet: kld.Out = .{ .silent = true };
    const opts = kld.Options{
        .command = .capture,
        .layer_major = true,
        .model_dir = root,
        .prompts = prompts,
        .out_dir = out_dir,
        .tokens = 1,
        .no_template = true,
    };
    interrupt_layers_for_test = 10;
    defer interrupt_layers_for_test = null;
    try expectError(error.TestInterrupted, runLoaded(a, io, &loaded, opts, 1, chunk_rows, &quiet));
    interrupt_layers_for_test = null;
    try runLoaded(a, io, &loaded, opts, 1, chunk_rows, &quiet);
    var base = try fixture_mod.readBaseline(a, io, out_dir);
    defer base.deinit();
    try testing.expectEqual(@as(usize, 2), base.prompts.len);
    var imatrix = try SumsFile.open(a, io, root, "cap/calib/imatrix.safetensors", .{});
    defer imatrix.deinit(a);
    try testing.expect((try imatrix.tensor("layers.0.ffn.experts.gate_up_proj")) != null);
    try testing.expect((try imatrix.tensor("layers.0.ffn.experts.down_proj")) != null);
}

test "dsv41 layer-major capture honors model-settings.json and preserves --memory-budget-gb" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const status = @import("../status.zig");
    const gib: u64 = 1 << 30;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dsv_cfg.release_config });
    const hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    var st_buf: [8 + hdr.len + 32]u8 = @splat(0);
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8 .. 8 + hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &st_buf });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const saved_home = if (std.c.getenv("HOME")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_home) |v| {
        _ = setenv("HOME", v, 1);
        a.free(v);
    } else {
        _ = unsetenv("HOME");
    };
    var dir_z: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(dir_z[0..dir.len], dir);
    dir_z[dir.len] = 0;
    try testing.expectEqual(@as(c_int, 0), setenv("HOME", dir_z[0..dir.len :0], 1));
    try tmp.dir.createDir(io, ".sushi", .default_dir);
    const ms_json = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"memory_budget_gb\":192}}}}", .{dir});
    defer a.free(ms_json);
    try tmp.dir.writeFile(io, .{ .sub_path = ".sushi/model-settings.json", .data = ms_json });

    const saved_mem = status.shared().total_mem_override;
    defer status.shared().total_mem_override = saved_mem;
    status.shared().total_mem_override = 512 * gib;

    var cfg_try = try model_parse.parseConfig(io, a, dir);
    defer cfg_try.deinit(a);
    const no_flag: kld.Options = .{ .command = .capture, .layer_major = true, .model_dir = dir };
    try applyCaptureSettings(a, io, &cfg_try, no_flag);
    const floor_try_run = try captureFloor(io, a, &cfg_try, dir);
    const forwarded_try = loadOptions(no_flag, floor_try_run, cfg_try.expert_memory_budget_tenths);

    // Explicit CLI `--memory-budget-gb` must override `model-settings.json` (240 vs 1920) and stay preserved for `kld.loadModel`.
    var cfg_cli = try model_parse.parseConfig(io, a, dir);
    defer cfg_cli.deinit(a);
    const cli_opts: kld.Options = .{ .command = .capture, .layer_major = true, .model_dir = dir, .memory_budget_tenths = 240, .engram = .{ .rows = .@"8M" } };
    try applyCaptureSettings(a, io, &cfg_cli, cli_opts);
    const floor_cli = try captureFloor(io, a, &cfg_cli, dir);
    const forwarded_load = loadOptions(cli_opts, floor_cli, cfg_cli.expert_memory_budget_tenths);

    var cfg_runtime = try model_parse.parseConfig(io, a, dir);
    defer cfg_runtime.deinit(a);
    model_load_settings.applyModelSettings(&cfg_runtime, model_settings.overrideFor(a, io, dir));
    const floor_runtime = try captureFloor(io, a, &cfg_runtime, dir);

    var cfg_runtime_cli = try model_parse.parseConfig(io, a, dir);
    defer cfg_runtime_cli.deinit(a);
    model_load_settings.applyModelSettings(&cfg_runtime_cli, model_settings.overrideFor(a, io, dir));
    cfg_runtime_cli.expert_memory_budget_tenths = cli_opts.memory_budget_tenths;
    cfg_runtime_cli.engram_flags = forwarded_load.engram;
    try testing.expectEqual(@as(?u64, 8 << 20), cfg_cli.engramOptions().pins.cache_rows);
    try testing.expectEqualDeep(cfg_runtime_cli.engramOptions(), cfg_cli.engramOptions());
    const floor_runtime_cli = try captureFloor(io, a, &cfg_runtime_cli, dir);

    try testing.expectEqual(floor_runtime, floor_try_run);
    try testing.expectEqual(@as(u32, 1920), cfg_try.overrides.memory_budget_tenths);
    try testing.expectEqual(@as(u32, 1920), cfg_try.expert_memory_budget_tenths);
    try testing.expectEqual(@as(u32, 1920), forwarded_try.engram_memory_budget_tenths);
    try testing.expect(forwarded_try.ignore_model_settings_budget);
    try testing.expectEqual(floor_try_run, forwarded_try.ssd_budget_bytes);
    try testing.expectEqual(floor_runtime_cli, floor_cli);
    try testing.expectEqual(cli_opts.memory_budget_tenths, cfg_cli.expert_memory_budget_tenths);
    try testing.expectEqual(@as(u32, 0), forwarded_load.memory_budget_tenths);
    try testing.expectEqual(@as(u64, 0), forwarded_load.memory_budget_bytes);
    try testing.expectEqual(floor_cli, forwarded_load.ssd_budget_bytes);
    try testing.expectEqual(cli_opts.memory_budget_tenths, forwarded_load.engram_memory_budget_tenths);
    // The load must see the exact two-slot floor, not the 240-tenths CLI flag or saved model-settings memory_budget_gb.
    try testing.expect(forwarded_load.ignore_model_settings_budget);
    const resolved = try kld.resolveKldBudget(&cfg_cli, forwarded_load);
    try testing.expectEqual(floor_cli, resolved.budget.bytes);
    try testing.expectEqual(streaming_budget.BudgetMode.weights_only, resolved.budget.mode);
    try testing.expectEqual(@as(u32, 240), cfg_cli.expert_memory_budget_tenths);
}

test "SumsFile and foldJob: a corrupt sums file is refused, never a panic" {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Truncated header-length framing.
    try tmp.dir.writeFile(io, .{ .sub_path = "short.safetensors", .data = "tiny" });
    try expectError(error.Dsv41SumsCorrupt, SumsFile.open(a, io, root, "short.safetensors", .{}));

    // A header length past EOF.
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, 4096, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "hlen.safetensors", .data = &len_buf });
    try expectError(error.Dsv41SumsCorrupt, SumsFile.open(a, io, root, "hlen.safetensors", .{}));

    // A tensor whose data_offsets are not a 2-element integer array.
    const bad_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0]}}";
    var bad: [8 + bad_hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, bad[0..8], bad_hdr.len, .little);
    @memcpy(bad[8 .. 8 + bad_hdr.len], bad_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.safetensors", .data = &bad });
    var file = try SumsFile.open(a, io, root, "bad.safetensors", .{});
    defer file.deinit(a);
    try expectError(error.Dsv41SumsCorrupt, file.tensor("w"));
    try testing.expect((try file.tensor("absent")) == null);

    // A data_offsets span past the body.
    const past_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}";
    var past: [8 + past_hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, past[0..8], past_hdr.len, .little);
    @memcpy(past[8 .. 8 + past_hdr.len], past_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "past.safetensors", .data = &past });
    var past_file = try SumsFile.open(a, io, root, "past.safetensors", .{});
    defer past_file.deinit(a);
    try expectError(error.Dsv41SumsCorrupt, past_file.tensor("w"));

    // foldJob refuses the same corruption in the previous file instead of unwrapping its header.
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.000001.safetensors", .data = &bad });
    const entries = try a.alloc(Entry, 1);
    entries[0] = .{ .name = try a.dupe(u8, "w"), .shape = try a.alloc(usize, 1), .data = try a.alloc(f32, 1), .rows = 0 };
    entries[0].shape[0] = 1;
    entries[0].data[0] = 0;
    defer {
        for (entries) |*e| e.deinit(a);
        a.free(entries);
    }
    try expectError(error.Dsv41SumsCorrupt, foldJob(a, root, .{ .layer = 0, .from = 1, .to = 2, .entries = entries }));
}

test "kld_capture Folder: executes chained same-layer jobs in strict FIFO order without slot-0 starvation" {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    var folder: Folder = .{ .a = a, .io = io, .dir = root };
    try folder.start();
    defer folder.stop();

    // Submit 8 chained jobs on layer 0 (0->1, 1->2, ..., 7->8) without draining between submits.
    // Under slot-0-first priority, job 3 can preempt job 2 (queued in slot 1) and fail with FileNotFound.
    for (0..8) |step| {
        const entries = try a.alloc(Entry, 1);
        var submitted = false;
        errdefer if (!submitted) a.free(entries);
        const name = try a.dupe(u8, "w");
        errdefer if (!submitted) a.free(name);
        const shape = try a.alloc(usize, 1);
        errdefer if (!submitted) a.free(shape);
        const data = try a.alloc(f32, 1);
        shape[0] = 1;
        data[0] = @floatFromInt(step + 1);
        entries[0] = .{ .name = name, .shape = shape, .data = data, .rows = 1 };
        submitted = true;
        try folder.submit(.{ .layer = 0, .from = step, .to = step + 1, .entries = entries });
    }
    try folder.drain();

    var final_file = try SumsFile.open(a, io, root, "trunk-00.000008.safetensors", .{});
    defer final_file.deinit(a);
    const bytes = (try final_file.tensor("w")) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 4), bytes.len);
    const got: f32 = @bitCast(bytes[0..4].*);
    // 1 + 2 + ... + 8 = 36.
    try testing.expectApproxEqAbs(@as(f32, 36.0), got, 1e-6);
}

test "kld_capture: foldAddF32Le SIMD matches scalar bit-for-bit across lengths, unaligned bytes, and IEEE edge cases" {
    const a = std.testing.allocator;
    const edges = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x7FC0_0000, // qNaN
        0x0000_0001, // min subnormal
        0x7F7F_FFFF, // max finite
    };
    const lengths = [_]usize{ 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 35 };
    var prng = std.Random.DefaultPrng.init(0xF01D_F320);
    const rnd = prng.random();
    for (lengths) |n| {
        const raw_buf = try a.alloc(u8, n * 4 + 3);
        defer a.free(raw_buf);
        const raw = raw_buf[1 .. 1 + n * 4]; // 1-byte misaligned
        const want = try a.alloc(f32, n);
        defer a.free(want);
        const got = try a.alloc(f32, n);
        defer a.free(got);
        for (0..n) |i| {
            const dst_v: f32 = if (i < edges.len) @bitCast(edges[i]) else (rnd.float(f32) - 0.5) * 20.0;
            const src_v: f32 = if (i < edges.len) @bitCast(edges[(i * 3 + 1) % edges.len]) else (rnd.float(f32) - 0.5) * 20.0;
            want[i] = dst_v;
            got[i] = dst_v;
            std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(src_v), .little);
        }
        for (want, 0..) |*v, i| v.* += @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        foldAddF32Le(got, raw);
        for (want, got) |w, g| {
            if (std.math.isNan(w)) {
                try testing.expect(std.math.isNan(g));
            } else {
                try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
            }
        }
    }
}

test "kld_capture: resume restores exact entropy_mean from entropy_bits and legacy logits.f32" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const logits = [_]f32{ -0.5, 1.75, 0.25, 2.5, -1.0, 0.75, 1.25, -0.25 };
    const chosen: u32 = 3;
    var writer = try fixture_mod.PromptWriter.begin(a, io, root, 0, "w0");
    defer writer.deinit();
    try writer.appendRow(&logits, chosen);
    const written = try writer.finish("t", "t", &.{ 1, 2 }, &.{chosen});
    defer written.deinit(a);
    try testing.expect(written.entropy_mean > 0);

    var scratch: [logits.len]f32 = undefined;
    const with_bits = WindowRecord{
        .window = 0,
        .id = written.id,
        .dir = written.dir,
        .tokens = 2,
        .token_offset = 0,
        .chosen = chosen,
        .nll_bits = @bitCast(written.strict_nll_mean),
        .entropy_bits = @bitCast(written.entropy_mean),
        .logits_dtype = "float32",
        .ids_sha256 = "",
        .logits_sha256 = "",
    };
    const json_with = try std.json.Stringify.valueAlloc(a, with_bits, .{});
    defer a.free(json_with);
    const parsed_with = try std.json.parseFromSlice(WindowRecord, a, json_with, .{});
    defer parsed_with.deinit();
    try testing.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(try Run.restoredEntropy(a, io, root, parsed_with.value, &scratch))));

    // Legacy windows.jsonl line without `entropy_bits` still parses and recovers exact entropy from logits.f32.
    const legacy_json = try std.fmt.allocPrint(a, "{{\"window\":0,\"id\":\"{s}\",\"dir\":\"{s}\",\"tokens\":2,\"token_offset\":0,\"chosen\":{d},\"nll_bits\":{d},\"logits_dtype\":\"float32\",\"ids_sha256\":\"\",\"logits_sha256\":\"\"}}", .{
        written.id,
        written.dir,
        chosen,
        @as(u64, @bitCast(written.strict_nll_mean)),
    });
    defer a.free(legacy_json);
    const parsed_legacy = try std.json.parseFromSlice(WindowRecord, a, legacy_json, .{});
    defer parsed_legacy.deinit();
    try testing.expect(parsed_legacy.value.entropy_bits == null);
    try testing.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(try Run.restoredEntropy(a, io, root, parsed_legacy.value, &scratch))));

    // High-bit u64 round-trips losslessly through std.json; negative and non-finite entropy_bits are rejected.
    var bad_bits = with_bits;
    bad_bits.entropy_bits = @bitCast(@as(f64, -1.0));
    const json_neg = try std.json.Stringify.valueAlloc(a, bad_bits, .{});
    defer a.free(json_neg);
    const parsed_neg = try std.json.parseFromSlice(WindowRecord, a, json_neg, .{});
    defer parsed_neg.deinit();
    try testing.expectEqual(@as(?u64, @bitCast(@as(f64, -1.0))), parsed_neg.value.entropy_bits);
    try expectError(error.GlmLayerMajorLogCorrupt, Run.restoredEntropy(a, io, root, parsed_neg.value, &scratch));
    bad_bits.entropy_bits = @bitCast(std.math.nan(f64));
    try expectError(error.GlmLayerMajorLogCorrupt, Run.restoredEntropy(a, io, root, bad_bits, &scratch));

    // Legacy fallback rejects empty row, out-of-range chosen, and corrupt/truncated/missing logits.f32.
    var bad_legacy = parsed_legacy.value;
    try expectError(error.GlmLayerMajorWindowChanged, Run.restoredEntropy(a, io, root, bad_legacy, &.{}));
    bad_legacy.chosen = logits.len;
    try expectError(error.GlmLayerMajorWindowChanged, Run.restoredEntropy(a, io, root, bad_legacy, &scratch));
    const logits_path = try std.fmt.allocPrint(a, "{s}/{s}/logits.f32", .{ root, written.dir });
    defer a.free(logits_path);
    var nan_logits = logits;
    nan_logits[0] = std.math.nan(f32);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(&nan_logits) });
    try expectError(error.GlmLayerMajorWindowChanged, Run.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(logits[0 .. logits.len - 1]) });
    try expectError(error.GlmLayerMajorWindowChanged, Run.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
    try std.Io.Dir.cwd().deleteFile(io, logits_path);
    try expectError(error.GlmLayerMajorWindowChanged, Run.restoredEntropy(a, io, root, parsed_legacy.value, &scratch));
}
