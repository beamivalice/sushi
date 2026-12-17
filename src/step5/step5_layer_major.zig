//! Step-5-Preview's layer-major calibration capture: `sushi kld capture --layer-major --tokens 1` on BF16 checkpoints.
//! A batch of W windows runs layer 0, then layer 1, and so on, so each MoE layer's 352 streamed experts (`bf16_split`,
//! `12.375 GiB` on release) are pinned ONCE per batch, never once per window. Between layers a window carries only one
//! FP32 residual stream (`16 KiB/tok` at `hidden=4096`: 32x1024 = 512 MiB, 128x1024 = 2 GiB — no hyper-connections, no
//! Engram); each layer's attention state drops as soon as the window finishes that layer.
//!
//! Beside the standard one-row fixture it writes, in `<out>/calib/`, the contract consumed by `src/encoder/step5.zig`
//! and offline rate-plan / calibration tooling:
//!   mlp-in-LL.bf16        what MoE layer LL's routed experts read (`post_attention_layernorm` output), [tokens, hidden],
//!                         BF16 lossless (~704 GiB for 1M x 88L), or .f32 when `mlp_in_dtype == .f32`
//!   route-LL.u16          router top-k global expert ids ([tokens, top_k]), MoE layers only (skips dense 0..2 and 91)
//!   route-w-LL.f32        router weights applied by the layer ([tokens, top_k]), MoE layers only
//!   trunk-LL.safetensors  folded f32 `sum x x^T` over every row of each trunk linear input (`attn_in`, `o_in`, `ffn_in`,
//!                         `shared_act`) beside `<name>.rows` (I64); all decoder layers 0..num_hidden_layers-1
//!   trunk-head.safetensors  `head_in` f32 `sum x x^T` beside `head_in.rows` (I64) for `lm_head`
//!   tokens.bin, layout.json
//!   head-in.f32           on by default (`SUSHI_STEP5_HEAD_ROWS=0|false|off` or `--no-head-rows` disables it,
//!                         `mode: "head-rows"`): final-norm output for every token in window order,
//!                         [tokens, hidden] f32 little-endian (losslessly widened from BF16)
//! `SUSHI_STEP5_CAPTURE_LEAN=1` (requires head rows enabled, `mode: "head-rows-lean"`) writes only `tokens.bin`,
//! `layout.json`, and `head-in.f32` beside the fixture: no mlp-in, route, or trunk sums, and none of their GPU work.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const kld = @import("../kld.zig");
const fixture_mod = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");
const calib = @import("../kld_calib.zig");
const lm = @import("../kld_layer_major.zig");
const kv_quant = @import("../kv_quant.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_stream = @import("../expert_stream.zig");
const expert_metrics = @import("../expert_stream/metrics.zig");
const step5_config = @import("step5_config.zig");
const step5_bill = @import("step5_bill.zig");
const step5_model = @import("step5_model.zig");
const step5_store = @import("step5_store.zig");
const fwd = @import("step5_forward.zig");
const Arr = api.Arr;

/// Windows a batch holds at most (single FP32 residual stream: 128 x 1024 x 16 KiB = 2 GiB).
pub const batch_cap: u32 = 128;

/// Stored dtype of `mlp-in-LL`: BF16 is lossless in Step-5 (`post_attention_layernorm` outputs BF16).
pub const MlpInDtype = enum { bf16, f32 };
pub var mlp_in_dtype: MlpInDtype = .bf16;

/// Whether `step5_model.Model` carries the Wave-2 serving/streaming methods (`pin`, `passLayer`, `readout`, etc.).
const has_runtime = @hasDecl(step5_model.Model, "passLayer");
const has_arch_state = @hasField(@FieldType(@import("../trunk.zig").Trunk, "arch_state"), "step5");

/// The trunk inputs the sums cover, matching `step5_forward.TapKind`.
pub const Kind = enum {
    /// `input_layernorm` output: q/k/v/g_proj and sparse_indexer_{q,k,z,w}.
    attn_in,
    /// Pre-`o_proj` gated attention output: o_proj.
    o_in,
    /// `post_attention_layernorm` output: dense mlp.{gate,up}_proj, share_expert.{gate,up}_proj, moe.gate
    /// (and on MoE layers also streamed out as `mlp-in-LL.{bf16,f32}` for routed experts).
    ffn_in,
    /// Post-SiLU clamped SwiGLU activation: dense mlp.down_proj or share_expert.down_proj.
    shared_act,
    /// Final `model.norm` output: lm_head.
    head_in,
};
const kinds = std.enums.values(Kind).len;

/// Input width of `kind` at `layer` (`layer == c.num_hidden_layers` is the head).
fn width(c: *const step5_config.Config, layer: usize, kind: Kind) u64 {
    return switch (kind) {
        .attn_in, .ffn_in, .head_in => c.hidden_size,
        .o_in => c.qSize(),
        .shared_act => if (c.isMoeLayer(layer)) c.share_expert_dim else c.intermediate_size,
    };
}

// ── the bill ─────────────────────────────────────────────────────────────────────────────────────

/// The f32 Gram sums one layer holds (`layer == c.num_hidden_layers` is the head's).
pub fn layerSumsBytes(c: *const step5_config.Config, layer: usize) u64 {
    if (layer == c.num_hidden_layers) return 4 * @as(u64, c.hidden_size) * c.hidden_size;
    var total: u64 = 0;
    for (std.enums.values(Kind)) |k| if (k != .head_in) {
        const w = width(c, layer, k);
        total += 4 * w * w;
    };
    return total;
}

/// Largest layer's sums across GPU running total, in-flight Gram, host copy, folder's two slots, and read-back.
fn sumsInFlight(c: *const step5_config.Config) u64 {
    var widest: u64 = 0;
    for (0..c.num_hidden_layers + 1) |l| widest = @max(widest, layerSumsBytes(c, l));
    return 5 * widest;
}

/// What one window of `rows` tokens carries between layers: a single FP32 residual stream (`16 KiB/tok` at H=4096).
pub fn carriedPerWindow(c: *const step5_config.Config, rows: u64) u64 {
    return rows * @as(u64, c.hidden_size) * 4;
}

/// One layer's attention state at BF16 for a window of `rows` tokens (worst of full/DSA vs sliding ring).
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

/// Reserve beside carried residuals: one window's forward scratch (`window`), one layer's BF16 state, sums in flight,
/// and the bill margin.
pub fn reserveBytes(c: *const step5_config.Config, rows: u64, window: u64) u64 {
    return window + oneLayerStateBytes(c, rows) + sumsInFlight(c) + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

/// Peak scratch asked past state by a window of `rows` tokens run in `chunk`-row pieces at BF16 KV (dry recording, D104).
pub fn windowBytes(m: *step5_model.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) !u64 {
    if (comptime @hasDecl(step5_model, "plan") and @hasDecl(step5_model.Model, "probeWide")) {
        const step5_plan = step5_model.plan;
        const plan = @import("../tensor/plan/plan_api.zig");
        try m.probeWide();
        var most: plan.region.Need = .{};
        var at: u64 = 0;
        while (at < rows) : (at += chunk) {
            var passes = try step5_plan.recordChecked(m, gpa, .{
                .rows = @intCast(@min(chunk, rows - at)),
                .readout = .none,
                .kv = .dense,
                .n = @intCast(at),
                .phase = .wide,
            }, @intCast(rows));
            defer passes.deinit();
            for (passes.traces) |*t| most = most.max(try plan.region.need(gpa, t, plan.region.default_alignment));
        }
        return most.scratch +| most.host;
    } else {
        const c = &m.config;
        const piece = @min(chunk, rows);
        const wide: u64 = @max(@as(u64, c.qSize()), @max(@as(u64, c.intermediate_size), @as(u64, c.hidden_size)));
        return piece * (wide * 8 + @as(u64, c.hidden_size) * 16);
    }
}

/// Cheapest streamed budget with a whole MoE layer's union pinned beside the cache floor
/// (at least 2 slots per MoE layer, or enough slots to hold one expert of every rate group on grouped STQ packs).
pub fn floorBudget(c: *const step5_config.Config, resident: u64, per_expert: u64, shape: expert_plan.quant.StoreShape) !u64 {
    const moe_layers: u64 = c.moeLayerCount();
    if (moe_layers == 0) return resident;
    const workspace = try expert_plan.workspaceBytes(@intCast(c.moe_num_experts), per_expert, shape);
    const selected = try std.math.mul(u64, @min(c.moe_top_k, c.moe_num_experts), per_expert);
    const min_slots = @max(@as(u64, 2), try std.math.divCeil(u64, shape.layer_floor_bytes, per_expert));
    const cache = try std.math.mul(u64, try std.math.mul(u64, min_slots, moe_layers), per_expert);
    return resident + workspace + selected + cache + shape.pool_bytes + shape.kept_bytes + expert_plan.BOUNCE_BYTES;
}

/// Largest batch (at most `batch_cap` windows of `rows` tokens) that fits `budget` beside `floor` and `reserveBytes`.
pub fn batchWindows(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64) !u32 {
    return lm.batchWindows(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), batch_cap, error.Step5CaptureBudgetTooSmall);
}

/// Verifies a batch `w` windows wide fits `budget`, or refuses by name.
pub fn checkBatch(c: *const step5_config.Config, budget: u64, floor: u64, rows: u64, window: u64, w: u32) !void {
    return lm.checkBatch(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), rows, w, error.Step5CaptureBudgetExceeded);
}

/// Bytes the remaining windows still write: `mlp-in` rows (MoE layers only), routes, token ids, trunk sums (two
/// versions in flight), logits, and optional `head-in.f32` rows (`head_row_bytes` = 0 when off).
pub fn diskBytes(c: *const step5_config.Config, tokens: u64, windows: u64, mlp_in_itemsize: u64, head_row_bytes: u64, lean: bool) u64 {
    if (lean) return tokens * (head_row_bytes + 4) + windows * @as(u64, c.vocab_size) * 4;
    const moe_layers: u64 = c.moeLayerCount();
    const per_token = moe_layers * (@as(u64, c.hidden_size) * mlp_in_itemsize + @as(u64, c.moe_top_k) * 6) + 4 + head_row_bytes;
    var sums: u64 = 0;
    for (0..c.num_hidden_layers + 1) |l| sums += layerSumsBytes(c, l);
    return tokens * per_token + 2 * sums + windows * @as(u64, c.vocab_size) * 4;
}

/// Head input rows file in `calib/`.
pub const head_rows_file = lm.head_rows_file;

/// Capture output mode (`head_rows` is on by default; opt out via `SUSHI_STEP5_HEAD_ROWS=0|false|off` or `--no-head-rows`).
pub const Mode = lm.ModeWith(error.Step5CaptureLeanNeedsHeadRows);

pub fn modeFromEnv() !Mode {
    return modeFromOpts(.{});
}

pub fn modeFromOpts(opts: kld.Options) !Mode {
    return Mode.fromEnvAndOpts("SUSHI_STEP5_HEAD_ROWS", "SUSHI_STEP5_CAPTURE_LEAN", opts);
}

fn useBf16MlpIn() bool {
    return mlp_in_dtype == .bf16;
}

// ── the calib writer ─────────────────────────────────────────────────────────────────────────────

pub const Capture = struct {
    lean: bool,
    a: std.mem.Allocator,
    s: api.Stream,
    cfg: *const step5_config.Config,
    files: lm.CalibFiles,
    folder: *calib.Folder,
    /// Forward tap bound to this capture (`bind`).
    tap_value: fwd.Tap = undefined,
    /// Active layer (`cfg.num_hidden_layers` is the head).
    layer: usize = 0,
    acc: [kinds]Arr = @splat(.{ .ctx = null }),
    rows: [kinds]u64 = @splat(0),
    /// Nanoseconds spent inside capture hooks past the forward itself.
    extra_ns: u64 = 0,
    io: std.Io = std.Io.Threaded.global_single_threaded.io(),

    pub fn open(a: std.mem.Allocator, s: api.Stream, cfg: *const step5_config.Config, dir: []const u8, folder: *calib.Folder, bf16: bool, mode: Mode) !Capture {
        const files = try lm.CalibFiles.open(a, dir, cfg.num_hidden_layers, cfg.*, step5_config.Config.isMoeLayer, bf16, mode.head_rows, mode.lean);
        return .{ .lean = mode.lean, .a = a, .s = s, .cfg = cfg, .files = files, .folder = folder };
    }

    pub fn close(self: *Capture) void {
        lm.resetSums(Kind, &self.acc, &self.rows);
        self.files.close();
    }

    fn fileOf(self: *const Capture, layer: usize, which: usize) !std.c.fd_t {
        return self.files.fileOf(layer, which, error.Step5CaptureOutOfOrder);
    }

    pub fn begin(self: *Capture, layer: usize) void {
        lm.resetSums(Kind, &self.acc, &self.rows);
        self.layer = layer;
    }

    pub fn itemsize(self: *const Capture) u64 {
        return self.files.itemsize();
    }

    pub fn headRowBytes(self: *const Capture) u64 {
        return self.files.headRowBytes(self.cfg.hidden_size);
    }

    /// Truncates every append-only file back to `tokens` committed rows (dropping an interrupted batch's tail).
    pub fn truncate(self: *Capture, tokens: u64) !void {
        try self.files.truncate(tokens, self.cfg.hidden_size, self.cfg.moe_top_k, self.cfg.hidden_size);
    }

    pub fn sync(self: *Capture) !void {
        try self.files.sync();
    }

    fn timed(self: *Capture) std.Io.Timestamp {
        return std.Io.Timestamp.now(self.io, .awake);
    }

    fn charge(self: *Capture, started: std.Io.Timestamp) void {
        self.extra_ns += @intCast(started.untilNow(self.io, .awake).nanoseconds);
    }

    /// Captures a trunk/expert input tap `x` [..., in]:
    /// - On `head_in` with `head_rows`: appends `[T, hidden]` F32 rows to `head-in.f32`.
    /// - On `ffn_in` at a MoE layer: appends `[T, hidden]` BF16 (or F32) rows to `mlp-in-LL` AND accumulates the
    ///   `layers.LL.ffn_in` Gram sum for `share_expert.{gate,up}_proj` & `moe.gate`.
    /// - Accumulates `x^T x` in F32 into the layer's running sum (skipped when `lean`).
    pub fn input(self: *Capture, layer: usize, kind: Kind, x: Arr) !void {
        if (self.lean and kind != .head_in) return;
        if (layer != self.layer or (kind == .head_in) != (layer == self.cfg.num_hidden_layers)) return error.Step5CaptureOutOfOrder;
        const started = self.timed();
        defer self.charge(started);
        if (kind == .head_in and self.files.head_fd >= 0) {
            try lm.writeHeadRowsF32(self.a, self.s, self.files.head_fd, x, self.cfg.hidden_size, true, error.Step5CaptureHeadRowsDtype, error.Step5CaptureWidth);
        }
        if (self.lean) return;
        if (kind == .ffn_in and self.cfg.isMoeLayer(layer)) try self.mlpIn(layer, x);
        const k = @backingInt(kind);
        try lm.accumulateGram(self.s, &self.acc[k], &self.rows[k], x, width(self.cfg, layer, kind), error.Step5CaptureWidth);
    }

    /// Appends a MoE layer's routed-expert input rows (`ffn_in`, `[T, hidden]`) to `mlp-in-LL.{bf16,f32}`.
    /// When `self.files.bf16`, `.bfloat16` writes directly and `.float32` is checked for zero low-16 bits (never rounded).
    fn mlpIn(self: *Capture, layer: usize, x: Arr) !void {
        if (layer != self.layer) return error.Step5CaptureOutOfOrder;
        const dt = api.dtype(x);
        if (dt != .bfloat16 and dt != .float32) return error.Step5CaptureMlpInDtype;
        const shape = api.getShape(x);
        const in: usize = @intCast(shape[shape.len - 1]);
        if (in != self.cfg.hidden_size) return error.Step5CaptureWidth;
        const fd = try self.fileOf(layer, 0);
        if (self.files.bf16) {
            if (dt == .bfloat16) {
                const bytes = try calib.hostBytes(self.a, self.s, x);
                defer self.a.free(bytes);
                if (bytes.len % (@as(usize, self.cfg.hidden_size) * 2) != 0) return error.Step5CaptureWidth;
                try calib.writeAll(fd, bytes);
            } else {
                const bytes = try calib.hostBytes(self.a, self.s, x);
                defer self.a.free(bytes);
                if (bytes.len % (@as(usize, self.cfg.hidden_size) * 4) != 0) return error.Step5CaptureWidth;
                const halves = try self.a.alloc(u16, bytes.len / 4);
                defer self.a.free(halves);
                try packExactBf16FromF32Le(bytes, halves);
                try calib.writeAll(fd, std.mem.sliceAsBytes(halves));
            }
        } else {
            const wide = if (dt == .float32) api.empty() else try api.astype(x, .float32);
            defer api.free(wide);
            const src = if (dt == .float32) x else wide;
            const bytes = try calib.hostBytes(self.a, self.s, src);
            defer self.a.free(bytes);
            if (bytes.len % (@as(usize, self.cfg.hidden_size) * 4) != 0) return error.Step5CaptureWidth;
            try calib.writeAll(fd, bytes);
        }
    }

    fn packExactBf16FromF32Le(raw: []const u8, halves: []u16) error{Step5CaptureInputNotBf16}!void {
        lm.packExactBf16FromF32Le(raw, halves) catch return error.Step5CaptureInputNotBf16;
    }

    /// Appends a MoE layer's top-k expert ids (`route-LL.u16`) and router weights (`route-w-LL.f32`).
    pub fn routes(self: *Capture, layer: usize, picks: []const u32, weights: Arr) !void {
        if (self.lean) return;
        if (layer != self.layer) return error.Step5CaptureOutOfOrder;
        const started = self.timed();
        defer self.charge(started);
        try lm.writeRoutes(self.a, self.s, try self.fileOf(layer, 1), try self.fileOf(layer, 2), picks, weights, self.cfg.moe_num_experts, self.cfg.moe_top_k, error.Step5CaptureWidth);
    }

    /// Submits the layer's (or head's) accumulated sums to the background folder for windows `[from, to)`.
    pub fn end(self: *Capture, from: usize, to: usize) !void {
        if (self.lean) return;
        const started = self.timed();
        defer self.charge(started);
        const layer: ?usize = if (self.layer == self.cfg.num_hidden_layers) null else self.layer;
        try lm.submitLayerSums(Kind, self.a, self.folder, &self.acc, &self.rows, layer, from, to);
    }

    /// Binds `step5_forward.Tap` to this capture's address.
    pub fn bind(self: *Capture) *const fwd.Tap {
        self.tap_value = .{ .ctx = self, .input = Bind.input, .routes = Bind.routes, .expert_act = Bind.expertAct };
        return &self.tap_value;
    }

    const Bind = struct {
        fn input(ctx: *anyopaque, layer: usize, kind: fwd.TapKind, x: Arr) anyerror!void {
            const self: *Capture = @ptrCast(@alignCast(ctx));
            try self.input(layer, std.meta.stringToEnum(Kind, @tagName(kind)) orelse return error.Step5CaptureUnknownTap, x);
        }
        fn routes(ctx: *anyopaque, layer: usize, picks: []const u32, weights: Arr) anyerror!void {
            const self: *Capture = @ptrCast(@alignCast(ctx));
            try self.routes(layer, picks, weights);
        }
        /// Down-proj Hessians are recomputed by the encoder from `mlp-in` + source BF16 experts with exact post-SiLU clamp.
        fn expertAct(ctx: *anyopaque, layer: usize, act: Arr, experts: []const u32) anyerror!void {
            _ = .{ ctx, layer, act, experts };
        }
    };
};

// ── the run ──────────────────────────────────────────────────────────────────────────────────────

const Layout = struct {
    schema: []const u8 = "sushi-step5-calibration-v1",
    layers: u32,
    moe_layers: u32,
    first_moe_layer: u32,
    last_moe_layer_excl: u32,
    hidden: u32,
    experts: u32,
    top_k: u32,
    /// Present only when not lean.
    mlp_in: ?[]const u8,
    route_ids: ?[]const u8,
    route_weights: ?[]const u8,
    tokens: []const u8 = "tokens.bin: u32 ids of every window in order; ../windows.jsonl holds each window's length",
    /// Present only when `head-in.f32` was written.
    head_rows: ?[]const u8 = null,
    trunk_sums: ?[]const u8,
};

const route_ids_text = "route-LL.u16: [tokens, top_k] global expert ids, MoE layers only";
const route_weights_text = "route-w-LL.f32: [tokens, top_k] router weights applied by the layer (normalized sigmoid, times scaling_factor)";
const trunk_sums_text = "trunk-LL.safetensors, trunk-head.safetensors: layers.LL.<input> = sum over rows of x x^T in f32 ([in, in]) beside <name>.rows (I64); inputs: attn_in (q/k/v/g_proj, sparse_indexer_{q,k,z,w}), o_in (o_proj), ffn_in (dense mlp.{gate,up}_proj, share_expert.{gate,up}_proj, moe.gate), shared_act (dense mlp.down_proj, share_expert.down_proj), head_in (lm_head)";

fn layoutOf(c: *const step5_config.Config, bf16: bool, mode: Mode) Layout {
    const full = !mode.lean;
    return .{
        .layers = c.num_hidden_layers,
        .moe_layers = c.moeLayerCount(),
        .first_moe_layer = c.firstMoeLayer(),
        .last_moe_layer_excl = c.moeLayerEndExcl(),
        .hidden = c.hidden_size,
        .experts = c.moe_num_experts,
        .top_k = c.moe_top_k,
        .mlp_in = if (!full) null else if (bf16)
            "mlp-in-LL.bf16: [tokens, hidden] bf16 little-endian, post_attention_layernorm output read by routed experts (lossless BF16), MoE layers only, tokens in window order"
        else
            "mlp-in-LL.f32: [tokens, hidden] f32 little-endian, post_attention_layernorm output read by routed experts, MoE layers only, tokens in window order",
        .route_ids = if (full) route_ids_text else null,
        .route_weights = if (full) route_weights_text else null,
        .head_rows = if (mode.head_rows) "head-in.f32: [tokens, hidden] f32 little-endian, tokens in window order; row r is the final norm's output widened losslessly from BF16 to f32, which lm_head multiplies: logits = lm_head @ row" else null,
        .trunk_sums = if (full) trunk_sums_text else null,
    };
}

/// Layer-major capture on a loaded `kld.Loaded` model (`sushi kld capture --layer-major --tokens 1`).
pub fn runLoaded(a: std.mem.Allocator, io: std.Io, l: *kld.Loaded, opts: kld.Options, batch: u32, chunk: usize, out: *kld.Out, mode: Mode) !void {
    if (comptime has_arch_state) {
        const m = l.xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
        const rope = kld.ropeOf(&l.config);
        const budget_gb = kld.capturedSsdBudgetGb(&l.config, opts.ssd_budget_bytes);
        return runInternal(a, io, m, &l.tok, rope, budget_gb, opts, batch, chunk, out, mode, if (comptime has_runtime) m.experts else null);
    } else {
        _ = .{ a, io, l, opts, batch, chunk, out, mode };
        return error.Step5ModelMissing;
    }
}

/// Standalone layer-major capture on a `step5_model.Model` (pre-tokenized `prompt_ids` JSONL; optional `bf16_split`
/// `expert_stream.Engine`). Shares 100% of the staging/ledger/folder/capture/resume path with `runLoaded`.
pub fn runModel(
    a: std.mem.Allocator,
    io: std.Io,
    m: *step5_model.Model,
    opts: kld.Options,
    batch: u32,
    chunk: usize,
    out: *kld.Out,
    mode: Mode,
    streamed: ?*expert_stream.Engine,
) !void {
    const engine = if (comptime has_runtime) (streamed orelse m.experts) else streamed;
    const budget_gb: u64 = opts.ssd_budget_bytes >> 30;
    return runInternal(a, io, m, null, null, budget_gb, opts, batch, chunk, out, mode, engine);
}

fn runInternal(
    a: std.mem.Allocator,
    io: std.Io,
    m: *step5_model.Model,
    tok: ?*const @import("../text/tokenizer.zig").Tokenizer,
    rope: ?fixture_mod.Rope,
    ssd_budget_gb: u64,
    opts: kld.Options,
    batch: u32,
    chunk: usize,
    out: *kld.Out,
    mode: Mode,
    engine: ?*expert_stream.Engine,
) !void {
    _ = try mode.check();
    const c = &m.config;
    const bf16 = useBf16MlpIn();
    if (comptime has_runtime) {
        m.reset();
        m.req().kv = kv_quant.KVQuantConfig.dense;
    }
    const cwd = std.Io.Dir.cwd();
    if (cwd.access(io, opts.out_dir, .{})) |_| return error.Step5CaptureOutputExists else |err| if (err != error.FileNotFound) return err;
    const staging = try std.fmt.allocPrint(a, "{s}.partial", .{opts.out_dir});
    defer a.free(staging);
    const calib_dir = try std.fmt.allocPrint(a, "{s}/calib", .{staging});
    defer a.free(calib_dir);

    var prompts = try fixture_mod.loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    if (prompts.items.len == 0) return error.NoPromptsFound;
    const inputs = try lm.encodePrompts(a, prompts.items, tok, c.vocab_size, c.max_position_embeddings, error.InvalidStep5Prompt, error.Step5ContextExceeded, error.Step5CaptureNeedsPromptIds);
    defer lm.freeInputs(a, inputs);

    const config_sha = try util.metadataHash(a, io, opts.model_dir, "config.json");
    const stat_sha = try calib.sourceStatSha(a, io, opts.model_dir);
    const manifest = try lm.buildManifest(a, io, "sushi-step5-layer-major-capture-v1", opts, prompts.items, inputs, chunk, mode.tag(), &config_sha, &stat_sha);
    defer a.free(manifest);

    var ledger = try calib.Ledger.open(a, io, staging, calib_dir, manifest);
    defer ledger.close();
    try ledger.verify(prompts.items, inputs);
    var folder = calib.Folder{ .a = a, .io = io, .dir = calib_dir };
    if (!mode.lean) try folder.start();
    defer folder.stop();
    var capture = try Capture.open(a, m.s, c, calib_dir, &folder, bf16, mode);
    defer capture.close();
    const tap = capture.bind();
    const prev_experts = if (comptime has_runtime) m.experts else null;
    if (comptime has_runtime) {
        m.tap = tap;
        if (engine) |e| m.experts = e;
    }
    defer if (comptime has_runtime) {
        m.tap = null;
        m.experts = prev_experts;
    };

    var run = Run{
        .a = a,
        .io = io,
        .m = m,
        .engine = engine,
        .tap = tap,
        .ledger = &ledger,
        .capture = &capture,
        .folder = &folder,
        .prompts = prompts.items,
        .inputs = inputs,
        .chunk = chunk,
        .out = out,
        .pause_file = opts.pause_file,
        .row = try a.alloc(f32, c.vocab_size),
    };
    defer a.free(run.row);
    try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "validated", .prompts = prompts.items.len });
    var records: std.ArrayList(fixture_mod.PromptRecord) = .empty;
    defer {
        for (records.items) |r| r.deinit(a);
        records.deinit(a);
    }
    const started = std.Io.Timestamp.now(io, .awake);
    try lm.capturePromptsLoop(a, io, &ledger, &folder, prompts.items, inputs, run.row, batch, opts.pause_file, out, &records, &run, error.Step5CaptureDiskTooSmall, error.Step5CaptureRowCountMismatch);
    const elapsed = @as(f64, @floatFromInt(started.untilNow(io, .awake).nanoseconds)) / 1e9;
    try lm.finalizeCalibRun(a, io, &ledger, staging, calib_dir, opts, rope, ssd_budget_gb, elapsed, records.items, &config_sha, &stat_sha, c.num_hidden_layers, mode.lean, layoutOf(c, bf16, mode), "Step-5", out, error.Step5CaptureSourceChanged);
}

const Run = struct {
    a: std.mem.Allocator,
    io: std.Io,
    m: *step5_model.Model,
    engine: ?*expert_stream.Engine,
    tap: *const fwd.Tap,
    ledger: *calib.Ledger,
    capture: *Capture,
    folder: *calib.Folder,
    prompts: []const fixture_mod.Prompt,
    inputs: []const []u32,
    chunk: usize,
    out: *kld.Out,
    pause_file: []const u8,
    row: []f32,

    const Result = lm.WindowResult;
    const Stats = lm.BatchStats;
    const Piece = struct { hs: Arr, p0: usize, t: usize };

    fn writeWindow(self: *Run, w: usize, logits: Arr) !Result {
        return lm.writeWindowFixture(self.a, self.io, self.m.s, self.ledger.staging, w, self.prompts[w], self.inputs[w], logits, self.row, error.InvalidStep5Logits, error.NonfiniteStep5Logits, null);
    }

    pub fn truncateCapture(self: *Run, tokens: u64) !void {
        try self.capture.truncate(tokens);
    }

    pub fn syncCapture(self: *Run) !void {
        try self.capture.sync();
    }

    pub fn diskBytesRemaining(self: *const Run, remaining_tokens: u64, remaining_windows: usize) u64 {
        return diskBytes(&self.m.config, remaining_tokens, remaining_windows, self.capture.itemsize(), self.capture.headRowBytes(), self.capture.lean);
    }

    fn embedPiece(self: *Run, ids: []const u32) !Arr {
        if (comptime has_runtime) {
            return self.m.embedRows(ids);
        } else {
            var o: Ops = .{ .s = self.m.s };
            defer o.deinit();
            const id_arr = try o.own(try api.newData(ids.ptr, &.{@intCast(ids.len)}, .uint32));
            const embeds = try o.take(self.m.embed, id_arr, 0);
            const res = try o.result(try o.cast(embeds, .float32));
            errdefer api.free(res);
            try api.eval(res);
            return res;
        }
    }

    fn readoutPiece(self: *Run, hs: Arr, last: bool) !Arr {
        if (comptime has_runtime) {
            return self.m.readout(hs, if (last) .last else .none);
        } else {
            var o: Ops = .{ .s = self.m.s };
            defer o.deinit();
            const at: fwd.At = .{ .tap = self.tap, .layer = self.m.config.num_hidden_layers };
            if (!last) {
                const normed = try fwd.rmsNorm(&o, hs, self.m.final_norm, self.m.config.rms_norm_eps, true, .bfloat16);
                try fwd.At.input(at, .head_in, normed);
                return api.empty();
            }
            const logits = try fwd.forwardHead(&o, &self.m.config, hs, self.m.final_norm, self.m.lm_head, false, at);
            const res = try o.result(logits);
            errdefer api.free(res);
            try api.eval(res);
            return res;
        }
    }

    /// Runs windows `[first, end)` layer-by-layer (pinning each MoE layer's expert union once), then reads out heads.
    pub fn runBatch(self: *Run, first: usize, end: usize, results: []Result) !Stats {
        const a = self.a;
        const m = self.m;
        const c = &m.config;
        const engine = self.engine;
        const fill_bytes = if (engine) |e| e.fill_bytes_total else 0;
        const fill_ns = if (engine) |e| e.fill_ns_total else 0;
        const extra_ns = self.capture.extra_ns;
        var pin_ns: u64 = 0;
        var clock = expert_metrics.Clock.init();
        var pieces: std.ArrayList(Piece) = .empty;
        defer {
            for (pieces.items) |*p| api.free(p.hs);
            pieces.deinit(a);
        }
        const counts = try a.alloc(usize, end - first);
        defer a.free(counts);
        for (self.inputs[first..end], counts) |ids, *n| {
            n.* = 0;
            var at: usize = 0;
            while (at < ids.len) : (at += self.chunk) {
                const part = ids[at..@min(ids.len, at + self.chunk)];
                try pieces.ensureUnusedCapacity(a, 1);
                const hs = try self.embedPiece(part);
                pieces.appendAssumeCapacity(.{ .hs = hs, .p0 = at, .t = part.len });
                n.* += 1;
            }
        }

        for (0..c.num_hidden_layers) |li| {
            const pin = c.isMoeLayer(li) and engine != null;
            if (comptime has_runtime) {
                if (pin) {
                    const t0 = std.Io.Timestamp.now(self.io, .awake);
                    try m.pin(@intCast(li));
                    pin_ns += @intCast(t0.untilNow(self.io, .awake).nanoseconds);
                }
                defer if (pin) m.unpin();
                self.capture.begin(li);
                try self.passLayerRuntime(li, pieces.items, counts);
                try self.capture.end(first, end);
            } else {
                var pinned: ?expert_stream.Prepared = null;
                defer if (pinned) |*p| p.deinit();
                if (pin) {
                    const t0 = std.Io.Timestamp.now(self.io, .awake);
                    const all_ids = try a.alloc(u16, c.moe_num_experts);
                    defer a.free(all_ids);
                    for (all_ids, 0..) |*id, i| id.* = @intCast(i);
                    pinned = try engine.?.prepareHost(@intCast(li), all_ids);
                    pin_ns += @intCast(t0.untilNow(self.io, .awake).nanoseconds);
                }
                self.capture.begin(li);
                try self.passLayerStandalone(li, pieces.items, counts, if (pinned) |*p| p else null);
                try self.capture.end(first, end);
            }
        }

        self.capture.begin(c.num_hidden_layers);
        var k: usize = 0;
        for (counts, results, first..) |n, *res, index| {
            k += n;
            for (pieces.items[k - n .. k - 1]) |p| {
                const drop = try self.readoutPiece(p.hs, false);
                api.free(drop);
            }
            const logits = try self.readoutPiece(pieces.items[k - 1].hs, true);
            defer api.free(logits);
            res.* = try self.writeWindow(index, logits);
        }
        try self.capture.end(first, end);
        return .{
            .fill_bytes = (if (engine) |e| e.fill_bytes_total else 0) - fill_bytes,
            .fill_ns = (if (engine) |e| e.fill_ns_total else 0) - fill_ns,
            .wall_ns = clock.lap(),
            .pin_ns = pin_ns,
            .extra_ns = self.capture.extra_ns - extra_ns,
        };
    }

    fn passLayerRuntime(self: *Run, li: usize, pieces: []Piece, counts: []const usize) !void {
        if (comptime has_runtime) {
            const m = self.m;
            var k: usize = 0;
            for (counts) |n| {
                for (pieces[k .. k + n]) |*p| {
                    try interruptForTest();
                    const next = try m.passLayer(li, p.hs, p.p0);
                    errdefer api.free(next);
                    try api.eval(next);
                    api.free(p.hs);
                    p.hs = next;
                }
                m.releaseLayer(li);
                k += n;
            }
        } else unreachable;
    }

    fn passLayerStandalone(self: *Run, li: usize, pieces: []Piece, counts: []const usize, pinned: ?*const expert_stream.Prepared) !void {
        const m = self.m;
        const c = &m.config;
        var layer = m.layers[li];
        var remap_ops: Ops = .{ .s = m.s };
        defer remap_ops.deinit();
        if (pinned) |p| {
            var g_bank = p.quantOperand(.gate_w);
            var u_bank = p.quantOperand(.up_w);
            var d_bank = p.quantOperand(.down_w);
            var identity = p.remapped.len == c.moe_num_experts;
            if (identity) {
                for (p.remapped, 0..) |slot, i| {
                    if (slot != i) {
                        identity = false;
                        break;
                    }
                }
            }
            if (!identity) {
                const idx = try self.a.alloc(u32, c.moe_num_experts);
                defer self.a.free(idx);
                for (p.remapped, idx) |slot, *dst| dst.* = slot;
                const idx_arr = try remap_ops.own(try api.newData(idx.ptr, &.{@intCast(idx.len)}, .uint32));
                g_bank = try remap_ops.contiguous(try remap_ops.take(g_bank, idx_arr, 0));
                u_bank = try remap_ops.contiguous(try remap_ops.take(u_bank, idx_arr, 0));
                d_bank = try remap_ops.contiguous(try remap_ops.take(d_bank, idx_arr, 0));
            }
            layer.ffn.moe.gate_proj = g_bank;
            layer.ffn.moe.up_proj = u_bank;
            layer.ffn.moe.down_proj = d_bank;
        }
        const at: fwd.At = .{ .tap = self.tap, .layer = li };
        var k: usize = 0;
        for (counts) |n| {
            var state = initLayerState(c, li);
            defer state.deinit();
            for (pieces[k .. k + n]) |*p| {
                try interruptForTest();
                var lo: Ops = .{ .s = m.s };
                defer lo.deinit();
                const next = try lo.result(try fwd.forwardLayer(&lo, m.gpa, c, &layer, p.hs, &state, p.p0, at, null));
                errdefer api.free(next);
                try api.eval(next);
                api.free(p.hs);
                p.hs = next;
            }
            k += n;
        }
    }

    fn restoredPromptRecord(a: std.mem.Allocator, io: std.Io, staging: []const u8, r: calib.WindowRecord, row: []f32) !fixture_mod.PromptRecord {
        return lm.restoredPromptRecord(a, io, staging, r, row, error.CalibLogCorrupt, error.CalibWindowChanged);
    }
};

fn initLayerState(c: *const step5_config.Config, l: usize) step5_store.LayerState {
    if (c.isSlidingLayer(l)) {
        return .{ .sliding = step5_store.SlidingState.init(c.sliding_window, c.num_attention_groups, c.head_dim, .dense) };
    }
    const sc = c.sparse_config;
    return .{ .dsa = step5_store.DsaState.init(
        c.num_attention_groups,
        c.head_dim,
        if (sc.enabled) sc.proxy_dim else 0,
        if (sc.enabled) sc.region_block_size else 8,
        .dense,
    ) };
}

var interrupt_layers_for_test: ?usize = null;

fn interruptForTest() !void {
    if (@import("builtin").is_test) if (interrupt_layers_for_test) |*left| {
        if (left.* == 0) return error.TestInterrupted;
        left.* -= 1;
    };
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const model_weights = @import("../model_weights.zig");

test "step5 layer-major bill: single FP32 stream (16 KiB/tok), 88-layer MoE floor, batch sizing, diskBytes, and mode tags" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    const c = try step5_config.parseSlice(a, json);

    // Single FP32 residual stream: 4096 * 4 = 16 KiB/tok; 32x1024 = 512 MiB; 128x1024 = 2 GiB.
    try testing.expectEqual(@as(u64, 16_384), carriedPerWindow(&c, 1));
    try testing.expectEqual(@as(u64, 512 << 20), 32 * carriedPerWindow(&c, 1024));
    try testing.expectEqual(@as(u64, 2 << 30), 128 * carriedPerWindow(&c, 1024));

    // Trunk sums: dense prefix (0..2) and trailing dense (91) hold 13824^2, MoE (3..90) hold 1920^2, head holds 4096^2.
    const sq = struct {
        fn f(w: u64) u64 {
            return 4 * w * w;
        }
    }.f;
    try testing.expectEqual(sq(4096) * 2 + sq(12288) + sq(13824), layerSumsBytes(&c, 0));
    try testing.expectEqual(sq(4096) * 2 + sq(12288) + sq(13824), layerSumsBytes(&c, 91));
    try testing.expectEqual(sq(4096) * 2 + sq(12288) + sq(1536), layerSumsBytes(&c, 39));
    try testing.expectEqual(sq(4096), layerSumsBytes(&c, c.num_hidden_layers));

    // BF16 split per-expert size: 3 * 1536 * 4096 * 2 = 36 MiB; 352-expert union = 12.375 GiB.
    const per_expert: u64 = 3 * 1536 * 4096 * 2;
    try testing.expectEqual(@as(u64, 36 << 20), per_expert);
    try testing.expectEqual(@as(u64, 12_672 << 20), @as(u64, c.moe_num_experts) * per_expert);
    const resident: u64 = 31 << 30;
    const floor = try floorBudget(&c, resident, per_expert, .{});
    try testing.expectEqual(resident + 352 * per_expert + 8 * per_expert + 2 * 88 * per_expert + expert_plan.BOUNCE_BYTES, floor);

    // Grouped STQ shape (union_meta_bytes, kept_bytes, layer_floor_bytes > 2 slots/layer): floorBudget satisfies budgetLedger.
    const stq_per_expert: u64 = 9 << 20;
    const stq_shape: expert_plan.quant.StoreShape = .{
        .union_sets = 1,
        .union_meta_bytes = 88 * 352 * 32,
        .kept_bytes = 88 * 352 * 16_384,
        .layer_floor_bytes = 5 * stq_per_expert - 1024,
    };
    const stq_floor = try floorBudget(&c, 15 << 30, stq_per_expert, stq_shape);
    const stq_ledger = try expert_plan.budgetLedger(
        stq_floor,
        15 << 30,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        stq_per_expert,
        expert_plan.BOUNCE_BYTES,
        stq_shape,
    );
    try testing.expectEqual(@as(u16, 5), stq_ledger.slots_per_layer);
    try testing.expectError(error.SsdBudgetBelowResident, expert_plan.budgetLedger(
        stq_floor - 1,
        15 << 30,
        0,
        0,
        @intCast(c.moeLayerCount()),
        @intCast(c.moe_num_experts),
        @intCast(c.moe_top_k),
        stq_per_expert,
        expert_plan.BOUNCE_BYTES,
        stq_shape,
    ));

    const window: u64 = 4 << 30;
    try testing.expectEqual(batch_cap, try batchWindows(&c, 200 << 30, floor, 1024, window));
    try testing.expectError(error.Step5CaptureBudgetTooSmall, batchWindows(&c, floor, floor, 1024, window));
    const half = floor + reserveBytes(&c, 1024, window) + carriedPerWindow(&c, 1024) * (batch_cap / 2);
    try testing.expectEqual(batch_cap / 2, try batchWindows(&c, half, floor, 1024, window));
    try testing.expectEqual(batch_cap / 2 - 1, try batchWindows(&c, half - 1, floor, 1024, window));
    try checkBatch(&c, half, floor, 1024, window, batch_cap / 2);
    try testing.expectError(error.Step5CaptureBudgetExceeded, checkBatch(&c, half, floor, 1024, window, batch_cap / 2 + 1));

    // Disk sizing: 1M BF16 mlp-in is ~704 GiB (~half of f32), head-rows adds 4096*4/tok, lean drops sums/mlp-in/routes.
    const bf16_disk = diskBytes(&c, 1 << 20, 1024, 2, 0, false);
    const f32_disk = diskBytes(&c, 1 << 20, 1024, 4, 0, false);
    try testing.expectEqual(@as(u64, 88) * 4096 * 2 * (1 << 20), f32_disk - bf16_disk);
    try testing.expectEqual(@as(u64, 1000 * 4096 * 4), diskBytes(&c, 1000, 3, 2, 4096 * 4, false) - diskBytes(&c, 1000, 3, 2, 0, false));
    try testing.expectEqual(@as(u64, 1000 * (4096 * 4 + 4) + 3 * @as(u64, c.vocab_size) * 4), diskBytes(&c, 1000, 3, 2, 4096 * 4, true));

    // Modes, manifest tags, and layout.json fields.
    try testing.expectError(error.Step5CaptureLeanNeedsHeadRows, (Mode{ .head_rows = false, .lean = true }).check());
    try testing.expectEqual(Mode{ .head_rows = true, .lean = true }, try (Mode{ .lean = true }).check());
    try testing.expectEqualStrings("head-rows-lean", (Mode{ .lean = true }).tag().?);
    try testing.expectEqualStrings("head-rows", (Mode{}).tag().?);
    try testing.expectEqual(@as(?[]const u8, null), (Mode{ .head_rows = false }).tag());

    const l_def = layoutOf(&c, true, .{});
    try testing.expect(l_def.head_rows != null and std.mem.startsWith(u8, l_def.head_rows.?, head_rows_file));
    try testing.expect(l_def.mlp_in != null and l_def.trunk_sums != null);
    const l_off = layoutOf(&c, true, .{ .head_rows = false });
    try testing.expect(l_off.head_rows == null);
    try testing.expect(l_off.mlp_in != null and l_off.trunk_sums != null);
    const l_lean = layoutOf(&c, true, .{ .lean = true });
    try testing.expect(l_lean.head_rows != null and std.mem.startsWith(u8, l_lean.head_rows.?, head_rows_file));
    try testing.expect(l_lean.mlp_in == null and l_lean.route_ids == null and l_lean.route_weights == null and l_lean.trunk_sums == null);
}

/// Synthetic 4-layer config with dense prefix 0, MoE layers 1..2, and trailing dense layer 3.
fn writerConfig() step5_config.Config {
    var c: step5_config.Config = .{
        .vocab_size = 64,
        .hidden_size = 16,
        .intermediate_size = 24,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_attention_groups = 2,
        .head_dim = 8,
        .sliding_window = 8,
        .use_moe = true,
        .moe_num_experts = 8,
        .moe_top_k = 2,
        .moe_intermediate_size = 12,
        .share_expert_dim = 12,
    };
    c.moe_layers[1] = true;
    c.moe_layers[2] = true;
    return c;
}

fn seeded(a: std.mem.Allocator, n: usize, seed: u64) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const out = try a.alloc(f32, n);
    for (out) |*v| v.* = prng.random().float(f32) * 2 - 1;
    return out;
}

fn gramRef(a: std.mem.Allocator, xs: []const []const f32, w: usize) ![]f64 {
    const g = try a.alloc(f64, w * w);
    @memset(g, 0);
    for (xs) |x| for (0..x.len / w) |r| for (0..w) |i| for (0..w) |j| {
        g[i * w + j] += @as(f64, x[r * w + i]) * x[r * w + j];
    };
    return g;
}

fn readSums(a: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8, rows: *u64) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
    defer a.free(raw);
    const hlen = std.mem.readInt(u64, raw[0..8], .little);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[8 .. 8 + hlen], .{});
    defer parsed.deinit();
    const body = raw[8 + hlen ..];
    const off = parsed.value.object.get(name).?.object.get("data_offsets").?.array.items;
    const bytes = body[@intCast(off[0].integer)..@intCast(off[1].integer)];
    const out = try a.alloc(f32, bytes.len / 4);
    for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    var key: [96]u8 = undefined;
    const roff = parsed.value.object.get(try std.fmt.bufPrint(&key, "{s}.rows", .{name})).?.object.get("data_offsets").?.array.items;
    rows.* = std.mem.readInt(u64, body[@intCast(roff[0].integer)..][0..8], .little);
    return out;
}

fn namesIn(arena: std.mem.Allocator, io: std.Io, path: []const u8) ![]const []const u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| try names.append(arena, try arena.dupe(u8, entry.name));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    return names.items;
}

fn expectNames(arena: std.mem.Allocator, io: std.Io, path: []const u8, want: []const []const u8) !void {
    const got = try namesIn(arena, io, path);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

test "step5 layer-major calib writer: BF16/F32 mlp-in, trailing dense skip, head-in.f32 BF16 widening, resume truncate, and lean mode" {
    try api.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const test_support = @import("../test_support.zig");
    const was = api.engine.enabled;
    defer test_support.restoreEngine(was);
    api.engine.enabled = true;
    defer {
        api.engine.close();
        api.engine.trim();
    }
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const c = writerConfig();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer a.free(dir);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const batches = [_]usize{ 5, 3 };
    var ffn: [2][]f32 = undefined;
    var act_dense: [2][]f32 = undefined;
    var act_shared: [2][]f32 = undefined;
    var head: [2][]f32 = undefined;
    var picks: [2][]u32 = undefined;
    var wts: [2][]f32 = undefined;
    for (batches, 0..) |rows, b| {
        ffn[b] = try seeded(arena, rows * c.hidden_size, 10 + b);
        for (ffn[b]) |*v| v.* = @bitCast(@as(u32, @bitCast(v.*)) & 0xffff_0000);
        act_dense[b] = try seeded(arena, rows * c.intermediate_size, 15 + b);
        act_shared[b] = try seeded(arena, rows * c.share_expert_dim, 20 + b);
        head[b] = try seeded(arena, rows * c.hidden_size, 30 + b);
        for (head[b]) |*v| v.* = @bitCast(@as(u32, @bitCast(v.*)) & 0xffff_0000);
        wts[b] = try seeded(arena, rows * c.moe_top_k, 40 + b);
        picks[b] = try arena.alloc(u32, rows * c.moe_top_k);
        for (picks[b], 0..) |*p, i| p.* = @intCast((i * 3 + b) % c.moe_num_experts);
    }

    const feed = struct {
        fn batch(cap: *Capture, cfg: *const step5_config.Config, st: api.Stream, rows: usize, f: []f32, ad: []f32, ash: []f32, h: []f32, p: []u32, w: []f32, from: usize, to: usize) !void {
            _ = st;
            const r: c_int = @intCast(rows);
            for (0..cfg.num_hidden_layers) |li| {
                cap.begin(li);
                const xf32 = try api.newData(f.ptr, &.{ r, @intCast(cfg.hidden_size) }, .float32);
                defer api.free(xf32);
                const xbf = try api.astype(xf32, .bfloat16);
                defer api.free(xbf);
                try cap.input(li, .ffn_in, xbf);
                if (cfg.isMoeLayer(li)) {
                    const wa = try api.newData(w.ptr, &.{ r, @intCast(cfg.moe_top_k) }, .float32);
                    defer api.free(wa);
                    try cap.routes(li, p, wa);
                    const sha = try api.newData(ash.ptr, &.{ r, @intCast(cfg.share_expert_dim) }, .float32);
                    defer api.free(sha);
                    try cap.input(li, .shared_act, sha);
                } else {
                    const da = try api.newData(ad.ptr, &.{ r, @intCast(cfg.intermediate_size) }, .float32);
                    defer api.free(da);
                    try cap.input(li, .shared_act, da);
                }
                try cap.end(from, to);
            }
            cap.begin(cfg.num_hidden_layers);
            const hf32 = try api.newData(h.ptr, &.{ r, @intCast(cfg.hidden_size) }, .float32);
            defer api.free(hf32);
            const hbf = try api.astype(hf32, .bfloat16);
            defer api.free(hbf);
            try cap.input(cfg.num_hidden_layers, .head_in, hbf);
            try cap.end(from, to);
        }
    };

    // First session: batch 0 commits, batch 1 interrupts; verify BF16-check & head-dtype refusals.
    {
        var folder = calib.Folder{ .a = a, .io = io, .dir = dir };
        try folder.start();
        defer folder.stop();
        var cap = try Capture.open(a, s, &c, dir, &folder, true, .{ .head_rows = true });
        defer cap.close();
        try feed.batch(&cap, &c, s, 5, ffn[0], act_dense[0], act_shared[0], head[0], picks[0], wts[0], 0, 1);
        try folder.drain();
        try cap.sync();
        try feed.batch(&cap, &c, s, 3, ffn[1], act_dense[1], act_shared[1], head[1], picks[1], wts[1], 1, 2);
        try folder.drain();
        // F32 input with non-zero low bits is refused in BF16 mode.
        cap.begin(1);
        var off: [16]f32 = @splat(1.0 + 1.0 / 1024.0);
        const bad = try api.newData(&off, &.{ 1, 16 }, .float32);
        defer api.free(bad);
        try testing.expectError(error.Step5CaptureInputNotBf16, cap.input(1, .ffn_in, bad));
        // Non-float head_in dtype is refused.
        cap.begin(c.num_hidden_layers);
        var bad_i: [16]i32 = @splat(1);
        const bad_h = try api.newData(&bad_i, &.{ 1, 16 }, .int32);
        defer api.free(bad_h);
        try testing.expectError(error.Step5CaptureHeadRowsDtype, cap.input(c.num_hidden_layers, .head_in, bad_h));
    }

    // Resume from committed 5 tokens, replay batch 1, finalize.
    {
        var folder = calib.Folder{ .a = a, .io = io, .dir = dir };
        try folder.start();
        defer folder.stop();
        var cap = try Capture.open(a, s, &c, dir, &folder, true, .{ .head_rows = true });
        defer cap.close();
        try cap.truncate(5);
        try feed.batch(&cap, &c, s, 3, ffn[1], act_dense[1], act_shared[1], head[1], picks[1], wts[1], 1, 2);
        try folder.drain();
        try cap.sync();
    }
    try calib.finalizeSums(a, io, dir, c.num_hidden_layers, 2);

    // Dense prefix 0 and trailing dense 3 have NO mlp-in or route files.
    for ([_][]const u8{ "mlp-in-00.bf16", "route-00.u16", "mlp-in-03.bf16", "route-03.u16" }) |absent| {
        try testing.expectError(error.FileNotFound, tmp.dir.access(io, absent, .{}));
    }
    // MoE layers 1 and 2 hold exact BF16 rows, u16 routes, f32 route weights.
    const mlp_in = try tmp.dir.readFileAlloc(io, "mlp-in-01.bf16", arena, .limited(1 << 20));
    try testing.expectEqual((ffn[0].len + ffn[1].len) * 2, mlp_in.len);
    for (0..mlp_in.len / 2) |i| {
        const v = if (i < ffn[0].len) ffn[0][i] else ffn[1][i - ffn[0].len];
        try testing.expectEqual(@as(u16, @intCast(@as(u32, @bitCast(v)) >> 16)), std.mem.readInt(u16, mlp_in[i * 2 ..][0..2], .little));
    }
    try testing.expectEqualSlices(u8, mlp_in, try tmp.dir.readFileAlloc(io, "mlp-in-02.bf16", arena, .limited(1 << 20)));
    const route = try tmp.dir.readFileAlloc(io, "route-01.u16", arena, .limited(1 << 20));
    try testing.expectEqual((5 + 3) * c.moe_top_k * 2, route.len);
    const route_w = try tmp.dir.readFileAlloc(io, "route-w-02.f32", arena, .limited(1 << 20));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts[0]), route_w[0 .. wts[0].len * 4]);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts[1]), route_w[wts[0].len * 4 ..]);

    // Head rows widened losslessly from BF16 to F32 match the original exact BF16-in-F32 values byte-for-byte.
    const head_in = try tmp.dir.readFileAlloc(io, head_rows_file, arena, .limited(1 << 20));
    try testing.expectEqual((5 + 3) * c.hidden_size * 4, head_in.len);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(head[0]), head_in[0 .. head[0].len * 4]);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(head[1]), head_in[head[0].len * 4 ..]);

    // Trunk sums cover dense 0, MoE 1..2 (including ffn_in!), trailing dense 3, and head.
    for ([_]struct { file: []const u8, name: []const u8, w: usize, xs: [2][]f32 }{
        .{ .file = "trunk-00.safetensors", .name = "layers.0.shared_act", .w = c.intermediate_size, .xs = act_dense },
        .{ .file = "trunk-01.safetensors", .name = "layers.1.ffn_in", .w = c.hidden_size, .xs = ffn },
        .{ .file = "trunk-02.safetensors", .name = "layers.2.shared_act", .w = c.share_expert_dim, .xs = act_shared },
        .{ .file = "trunk-03.safetensors", .name = "layers.3.shared_act", .w = c.intermediate_size, .xs = act_dense },
        .{ .file = "trunk-head.safetensors", .name = "head_in", .w = c.hidden_size, .xs = head },
    }) |want| {
        var rows: u64 = 0;
        const got = try readSums(arena, io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ dir, want.file }), want.name, &rows);
        try testing.expectEqual(@as(u64, 8), rows);
        const ref = try gramRef(arena, &want.xs, want.w);
        var peak: f64 = 0;
        for (ref) |r| peak = @max(peak, @abs(r));
        for (got, ref) |g, r| try testing.expect(@abs(g - r) <= 1e-2 * peak);
    }

    // Lean writer: only `head-in.f32`, zero GPU grams.
    var lean_tmp = testing.tmpDir(.{});
    defer lean_tmp.cleanup();
    const lean_dir = try a.dupe(u8, path_buf[0..try lean_tmp.dir.realPath(io, &path_buf)]);
    defer a.free(lean_dir);
    var lean_folder = calib.Folder{ .a = a, .io = io, .dir = lean_dir };
    var lean_cap = try Capture.open(a, s, &c, lean_dir, &lean_folder, true, .{ .head_rows = true, .lean = true });
    defer lean_cap.close();
    try feed.batch(&lean_cap, &c, s, 5, ffn[0], act_dense[0], act_shared[0], head[0], picks[0], wts[0], 0, 1);
    for (lean_cap.acc) |g| try testing.expect(g.ctx == null);
    try testing.expectEqual(@as(@TypeOf(lean_cap.rows), @splat(0)), lean_cap.rows);
    try lean_cap.sync();
    try expectNames(arena, io, lean_dir, &.{head_rows_file});
    const lean_got = try lean_tmp.dir.readFileAlloc(io, head_rows_file, arena, .limited(1 << 20));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(head[0]), lean_got);

    // F32 mlp-in mode: writes `mlp-in-LL.f32`.
    var f32_tmp = testing.tmpDir(.{});
    defer f32_tmp.cleanup();
    const f32_dir = try a.dupe(u8, path_buf[0..try f32_tmp.dir.realPath(io, &path_buf)]);
    defer a.free(f32_dir);
    var f32_folder = calib.Folder{ .a = a, .io = io, .dir = f32_dir };
    try f32_folder.start();
    defer f32_folder.stop();
    var f32_cap = try Capture.open(a, s, &c, f32_dir, &f32_folder, false, .{});
    defer f32_cap.close();
    try feed.batch(&f32_cap, &c, s, 5, ffn[0], act_dense[0], act_shared[0], head[0], picks[0], wts[0], 0, 1);
    try f32_folder.drain();
    try f32_cap.sync();
    const f32_rows = try f32_tmp.dir.readFileAlloc(io, "mlp-in-01.f32", arena, .limited(1 << 20));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ffn[0]), f32_rows);
}

fn expectSameTreeBut(arena: std.mem.Allocator, io: std.Io, a: []const u8, b: []const u8, sub: []const u8, skip: []const []const u8) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ a, sub }), .{ .iterate = true });
    defer dir.close(io);
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const rel = if (sub.len == 0) try arena.dupe(u8, entry.name) else try std.fmt.allocPrint(arena, "{s}/{s}", .{ sub, entry.name });
        if (entry.kind == .directory) {
            try expectSameTreeBut(arena, io, a, b, rel, skip);
            continue;
        }
        if (std.mem.eql(u8, entry.name, "progress.json") or std.mem.eql(u8, entry.name, "baseline.json")) continue;
        if (for (skip) |name| {
            if (std.mem.eql(u8, entry.name, name)) break true;
        } else false) continue;
        const x = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ a, rel }), arena, .limited(1 << 28));
        const y = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ b, rel }), arena, .limited(1 << 28));
        try testing.expectEqualSlices(u8, x, y);
        count += 1;
    }
    if (sub.len == 0) try testing.expect(count > 0);
}

const HeadSink = struct {
    a: std.mem.Allocator,
    s: api.Stream,
    bytes: std.ArrayList(u8) = .empty,
    tap: fwd.Tap = undefined,

    fn bind(self: *HeadSink) *const fwd.Tap {
        self.tap = .{ .ctx = self, .input = input, .routes = routes, .expert_act = expertAct };
        return &self.tap;
    }

    fn input(ctx: *anyopaque, layer: usize, kind: fwd.TapKind, x: Arr) anyerror!void {
        _ = layer;
        const self: *HeadSink = @ptrCast(@alignCast(ctx));
        if (kind != .head_in) return;
        const wide = try api.astype(x, .float32);
        defer api.free(wide);
        const rows = try calib.hostBytes(self.a, self.s, wide);
        defer self.a.free(rows);
        try self.bytes.appendSlice(self.a, rows);
    }

    fn routes(ctx: *anyopaque, layer: usize, picks: []const u32, weights: Arr) anyerror!void {
        _ = .{ ctx, layer, picks, weights };
    }

    fn expertAct(ctx: *anyopaque, layer: usize, act: Arr, experts: []const u32) anyerror!void {
        _ = .{ ctx, layer, act, experts };
    }
};

test "step5 layer-major capture parity: exact logits, bf16_split union pin, resume across batches, head-rows, and lean mode (STEP5_BF16_TINY)" {
    const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY") orelse std.c.getenv("STEP5_BF16_TINY_STQ") orelse return error.SkipZigTest);
    try api.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const test_support = @import("../test_support.zig");
    const was = api.engine.enabled;
    const was_own = api.engine.own_weights;
    defer {
        api.engine.own_weights = was_own;
        test_support.restoreEngine(was);
    }
    api.engine.enabled = true;
    api.engine.own_weights = true;
    defer {
        api.engine.close();
        api.engine.trim();
    }
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Parse config and load fixture weights on Cooler GPU stream.
    const cfg_raw = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{dir}), arena, .limited(1 << 20));
    const c = try step5_config.parseSlice(a, cfg_raw);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const shard_path = try std.fmt.allocPrintSentinel(arena, "{s}/model.safetensors", .{dir}, 0);
    try model_weights.loadSafetensorsFile(a, &weights, shard_path.ptr, s, true);
    const m = try step5_model.Model.init(a, c, &weights, s);
    defer m.deinit();

    // Windows crossing sliding window (8), DSA region block (4), and chunk boundary (4).
    const lengths = [_]usize{ 5, 13, 12, 3, 17, 7, 9 };
    var windows: [lengths.len][]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(19);
    var body: std.Io.Writer.Allocating = .init(arena);
    var tokens: u64 = 0;
    for (&windows, lengths, 0..) |*w, n, i| {
        w.* = try arena.alloc(u32, n);
        for (w.*) |*id| id.* = prng.random().uintLessThan(u32, @min(c.vocab_size, 256));
        try body.writer.print("{{\"id\":\"w{d}\",\"prompt_ids\":[", .{i});
        for (w.*, 0..) |id, k| try body.writer.print("{s}{d}", .{ if (k == 0) "" else ",", id });
        try body.writer.writeAll("]}\n");
        tokens += n;
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try arena.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    try tmp.dir.writeFile(io, .{ .sub_path = "prompts.jsonl", .data = body.written() });
    const prompts_path = try std.fmt.allocPrint(arena, "{s}/prompts.jsonl", .{root});
    var quiet: kld.Out = .{ .silent = true };
    const base_opts: kld.Options = .{
        .command = .capture,
        .model_dir = dir,
        .prompts = prompts_path,
        .tokens = 1,
        .no_template = true,
        .layer_major = true,
        .label = "step5-test",
    };

    // Window-major reference logits & head_in rows at chunk=4 and chunk=4096.
    const refForward = struct {
        fn run(al: std.mem.Allocator, mm: *const step5_model.Model, ids: []const u32, chunk: usize, tap: ?*const fwd.Tap) ![]u8 {
            var req = mm.newRequest(.dense);
            defer req.deinit();
            var at: usize = 0;
            while (at + chunk < ids.len) : (at += chunk) {
                var o: Ops = .{ .s = mm.s };
                defer o.deinit();
                const drop = try mm.forward(&o, &req, ids[at .. at + chunk], .{ .all_logits = false, .tap = tap });
                try api.eval(drop);
            }
            var o: Ops = .{ .s = mm.s };
            defer o.deinit();
            const logits = try mm.forward(&o, &req, ids[at..], .{ .all_logits = false, .tap = tap });
            return calib.hostBytes(al, mm.s, logits);
        }
    };

    // Capture window-major HeadSink rows during the `chunk=4` reference forward so we don't repeat a full pass.
    var sink: HeadSink = .{ .a = a, .s = s };
    defer sink.bytes.deinit(a);
    const sink_tap = sink.bind();

    const Cases = struct { chunk: usize, batches: []const u32 };
    for ([_]Cases{
        .{ .chunk = 4, .batches = &.{ 1, 3 } },
        .{ .chunk = 4096, .batches = &.{3} },
    }) |case| {
        const chunk = case.chunk;
        const want = try arena.alloc([]u8, windows.len);
        for (windows, want) |w, *o| o.* = try refForward.run(arena, m, w, chunk, if (chunk == 4) sink_tap else null);
        for (case.batches) |batch| {
            const out_dir = try std.fmt.allocPrint(arena, "{s}/lm-{d}-{d}", .{ root, chunk, batch });
            var run = base_opts;
            run.out_dir = out_dir;
            try runModel(a, io, m, run, batch, chunk, &quiet, .{}, null);
            for (want, 0..) |bytes, i| {
                const got = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/prompts/{d:0>2}_w{d}/logits.f32", .{ out_dir, i, i }), arena, .limited(1 << 24));
                try testing.expectEqualSlices(u8, bytes, got);
            }
            // Route & mlp-in exist ONLY on MoE layers (3..6), never on dense prefix (0..2) or trailing dense (7).
            for (0..c.num_hidden_layers) |li| {
                const rp = try std.fmt.allocPrint(arena, "{s}/calib/route-{d:0>2}.u16", .{ out_dir, li });
                const mp = try std.fmt.allocPrint(arena, "{s}/calib/mlp-in-{d:0>2}.bf16", .{ out_dir, li });
                if (c.isMoeLayer(li)) {
                    const route = try cwd.readFileAlloc(io, rp, arena, .limited(1 << 24));
                    try testing.expectEqual(tokens * c.moe_top_k * 2, route.len);
                    const mlp_raw = try cwd.readFileAlloc(io, mp, arena, .limited(1 << 24));
                    try testing.expectEqual(tokens * c.hidden_size * 2, mlp_raw.len);
                } else {
                    try testing.expectError(error.FileNotFound, cwd.access(io, rp, .{}));
                    try testing.expectError(error.FileNotFound, cwd.access(io, mp, .{}));
                }
                const tp = try std.fmt.allocPrint(arena, "{s}/calib/trunk-{d:0>2}.safetensors", .{ out_dir, li });
                var r_cnt: u64 = 0;
                const sum_ffn = try readSums(arena, io, tp, try std.fmt.allocPrint(arena, "layers.{d}.ffn_in", .{li}), &r_cnt);
                try testing.expectEqual(tokens, r_cnt);
                try testing.expectEqual(@as(usize, c.hidden_size) * c.hidden_size, sum_ffn.len);
            }
            var h_rows: u64 = 0;
            _ = try readSums(arena, io, try std.fmt.allocPrint(arena, "{s}/calib/trunk-head.safetensors", .{out_dir}), "head_in", &h_rows);
            try testing.expectEqual(tokens, h_rows);
        }
    }

    // Streamed `bf16_split` expert_stream.Engine (2 slots/MoE layer + full union workspace): byte-identical to resident!
    {
        const geo: expert_plan.Geometry = .{
            .layers = @intCast(c.num_hidden_layers),
            .experts = @intCast(c.moe_num_experts),
            .hidden = c.hidden_size,
            .intermediate = c.moe_intermediate_size,
            .first_moe_layer = @intCast(c.firstMoeLayer()),
            .last_moe_layer_excl = @intCast(c.moeLayerEndExcl()),
            .union_within_cache = false,
        };
        const per_expert = try expert_plan.expertBytesFor(a, dir, geo, .bf16_split);
        const cache_bytes = @as(u64, c.moeLayerCount()) * 2 * per_expert;
        var engine = try expert_stream.Engine.initWithOptions(a, dir, geo, cache_bytes, s, .{
            .io_workers = 1,
            .bounce_size = 1 << 20,
            .layout = .bf16_split,
        });
        defer engine.deinit();
        const streamed_dir = try std.fmt.allocPrint(arena, "{s}/streamed", .{root});
        var run = base_opts;
        run.out_dir = streamed_dir;
        try runModel(a, io, m, run, 3, 4, &quiet, .{}, &engine);
        try testing.expect(engine.fill_bytes_total > 0);
        try expectSameTreeBut(arena, io, try std.fmt.allocPrint(arena, "{s}/lm-4-3", .{root}), streamed_dir, "", &.{"layer-major.json"});
        try expectSameTreeBut(arena, io, streamed_dir, try std.fmt.allocPrint(arena, "{s}/lm-4-3", .{root}), "", &.{"layer-major.json"});
    }

    // Mid-batch interrupt inside batch 2, resumed at a different batch size (3 -> 2): identical outputs.
    {
        const resumed = try std.fmt.allocPrint(arena, "{s}/resumed", .{root});
        var run = base_opts;
        run.out_dir = resumed;
        var first_pieces: usize = 0;
        for (lengths[0..3]) |n| first_pieces += (n + 3) / 4;
        interrupt_layers_for_test = first_pieces * c.num_hidden_layers + 10;
        defer interrupt_layers_for_test = null;
        try testing.expectError(error.TestInterrupted, runModel(a, io, m, run, 3, 4, &quiet, .{}, null));
        interrupt_layers_for_test = null;
        try runModel(a, io, m, run, 2, 4, &quiet, .{}, null);
        for (0..windows.len) |i| {
            const leaf = try std.fmt.allocPrint(arena, "prompts/{d:0>2}_w{d}/logits.f32", .{ i, i });
            const x = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ resumed, leaf }), arena, .limited(1 << 24));
            const y = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/lm-4-3/{s}", .{ root, leaf }), arena, .limited(1 << 24));
            try testing.expectEqualSlices(u8, y, x);
        }
        const first_moe = c.firstMoeLayer();
        for ([_][]const u8{
            "calib/tokens.bin",
            try std.fmt.allocPrint(arena, "calib/mlp-in-{d:0>2}.bf16", .{first_moe}),
            try std.fmt.allocPrint(arena, "calib/route-{d:0>2}.u16", .{first_moe}),
            try std.fmt.allocPrint(arena, "calib/route-w-{d:0>2}.f32", .{first_moe}),
        }) |leaf| {
            const x = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/{s}", .{ resumed, leaf }), arena, .limited(1 << 26));
            const y = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/lm-4-3/{s}", .{ root, leaf }), arena, .limited(1 << 26));
            try testing.expectEqualSlices(u8, y, x);
        }
        var whole_base = try fixture_mod.readBaseline(a, io, try std.fmt.allocPrint(arena, "{s}/lm-4-3", .{root}));
        defer whole_base.deinit();
        var resumed_base = try fixture_mod.readBaseline(a, io, resumed);
        defer resumed_base.deinit();
        try testing.expectEqual(whole_base.prompts.len, resumed_base.prompts.len);
        for (whole_base.prompts, resumed_base.prompts) |wp, rp| {
            try testing.expectEqualStrings(wp.id, rp.id);
            try testing.expectEqual(wp.strict_nll_mean, rp.strict_nll_mean);
            try testing.expectEqual(wp.strict_perplexity, rp.strict_perplexity);
            try testing.expect(wp.entropy_mean > 0);
            try testing.expectEqual(wp.entropy_mean, rp.entropy_mean);
        }
    }

    // Head-rows (default on), explicit opt-out, & lean modes: exact match to window-major HeadSink, lean keeps only 3 files in calib/, cross-mode resume refused.
    {
        try testing.expectEqual(@as(usize, @intCast(tokens)) * c.hidden_size * 4, sink.bytes.items.len);

        const rows_dir = try std.fmt.allocPrint(arena, "{s}/head-rows", .{root});
        const no_head_dir = try std.fmt.allocPrint(arena, "{s}/no-head-rows", .{root});
        const lean_dir = try std.fmt.allocPrint(arena, "{s}/head-rows-lean", .{root});
        var run = base_opts;
        run.out_dir = rows_dir;
        try runModel(a, io, m, run, 3, 4, &quiet, .{}, null);
        run.out_dir = no_head_dir;
        try runModel(a, io, m, run, 3, 4, &quiet, .{ .head_rows = false }, null);
        run.out_dir = lean_dir;
        try runModel(a, io, m, run, 3, 4, &quiet, .{ .head_rows = true, .lean = true }, null);

        const got_rows = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/{s}", .{ rows_dir, head_rows_file }), arena, .limited(1 << 26));
        const got_lean = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/{s}", .{ lean_dir, head_rows_file }), arena, .limited(1 << 26));
        try testing.expectEqualSlices(u8, sink.bytes.items, got_rows);
        try testing.expectEqualSlices(u8, sink.bytes.items, got_lean);
        try testing.expectError(error.FileNotFound, cwd.access(io, try std.fmt.allocPrint(arena, "{s}/calib/{s}", .{ no_head_dir, head_rows_file }), .{}));
        try expectNames(arena, io, try std.fmt.allocPrint(arena, "{s}/calib", .{lean_dir}), &.{ head_rows_file, "layout.json", "tokens.bin" });

        // layout.json carries `head_rows` by default, sets it null on opt-out, and omits sums/mlp-in/routes when lean.
        const Held = struct { hidden: u32, head_rows: ?[]const u8 = null, mlp_in: ?[]const u8 = null, route_ids: ?[]const u8 = null, route_weights: ?[]const u8 = null, trunk_sums: ?[]const u8 = null };
        const rows_layout = (try std.json.parseFromSlice(Held, arena, try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/layout.json", .{rows_dir}), arena, .limited(1 << 20)), .{ .ignore_unknown_fields = true })).value;
        try testing.expect(rows_layout.head_rows != null and std.mem.startsWith(u8, rows_layout.head_rows.?, head_rows_file));
        const no_head_layout = (try std.json.parseFromSlice(Held, arena, try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/layout.json", .{no_head_dir}), arena, .limited(1 << 20)), .{ .ignore_unknown_fields = true })).value;
        try testing.expect(no_head_layout.head_rows == null);
        const lean_layout = (try std.json.parseFromSlice(Held, arena, try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/layout.json", .{lean_dir}), arena, .limited(1 << 20)), .{ .ignore_unknown_fields = true })).value;
        try testing.expectEqual(c.hidden_size, lean_layout.hidden);
        try testing.expect(std.mem.startsWith(u8, lean_layout.head_rows.?, head_rows_file));
        try testing.expect(lean_layout.mlp_in == null and lean_layout.route_ids == null and lean_layout.route_weights == null and lean_layout.trunk_sums == null);

        // Cross-mode resume refused by CalibResumeMismatch.
        const cross = try std.fmt.allocPrint(arena, "{s}/cross-resume", .{root});
        run.out_dir = cross;
        interrupt_layers_for_test = 5;
        defer interrupt_layers_for_test = null;
        try testing.expectError(error.TestInterrupted, runModel(a, io, m, run, 3, 4, &quiet, .{ .head_rows = true, .lean = true }, null));
        try testing.expectError(error.CalibResumeMismatch, runModel(a, io, m, run, 3, 4, &quiet, .{ .head_rows = true }, null));
        try testing.expectError(error.CalibResumeMismatch, runModel(a, io, m, run, 3, 4, &quiet, .{ .head_rows = false }, null));
        interrupt_layers_for_test = null;
        try runModel(a, io, m, run, 2, 4, &quiet, .{ .head_rows = true, .lean = true }, null);
        const resumed_head = try cwd.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/calib/{s}", .{ cross, head_rows_file }), arena, .limited(1 << 26));
        try testing.expectEqualSlices(u8, got_lean, resumed_head);
    }
}

/// Selective safetensors shard reader using `pread` so real-shard sanity tests read only the needed layers
/// (embed rows + layer 0 + layer 39, ~14 GB) instead of loading 70+ GB of unused layers.
const ShardSliceReader = struct {
    fd: std.c.fd_t,
    data_offset: u64,
    parsed: std.json.Parsed(std.json.Value),

    fn open(a: std.mem.Allocator, path: []const u8) !ShardSliceReader {
        const path_z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
        defer a.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        errdefer _ = std.c.close(fd);
        var len_buf: [8]u8 = undefined;
        try preadAll(fd, &len_buf, 0);
        const hlen = std.mem.readInt(u64, &len_buf, .little);
        const hdr = try a.alloc(u8, @intCast(hlen));
        defer a.free(hdr);
        try preadAll(fd, hdr, 8);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, hdr, .{});
        return .{ .fd = fd, .data_offset = 8 + hlen, .parsed = parsed };
    }

    fn close(self: *ShardSliceReader) void {
        self.parsed.deinit();
        _ = std.c.close(self.fd);
    }

    fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
        var done: usize = 0;
        while (done < dst.len) {
            // macOS pread returns EINVAL when nbyte >= 2 GiB; cap each read at 1 GiB (4.125 GiB MoE banks).
            const chunk = @min(dst.len - done, @as(usize, 1 << 30));
            const got = std.c.pread(fd, dst[done..].ptr, chunk, @intCast(offset + done));
            if (got < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.ReadFailed;
            }
            if (got == 0) return error.EndOfStream;
            done += @intCast(got);
        }
    }

    fn readTensor(self: *const ShardSliceReader, a: std.mem.Allocator, name: []const u8) !Arr {
        const entry = self.parsed.value.object.get(name) orelse return error.MissingWeight;
        const dt_str = entry.object.get("dtype").?.string;
        const dt: api.Dtype = if (std.mem.eql(u8, dt_str, "BF16"))
            .bfloat16
        else if (std.mem.eql(u8, dt_str, "F32"))
            .float32
        else
            return error.UnsupportedDtype;
        const sh_arr = entry.object.get("shape").?.array.items;
        var shape: [4]c_int = undefined;
        for (sh_arr, 0..) |d, i| shape[i] = @intCast(d.integer);
        const off = entry.object.get("data_offsets").?.array.items;
        const lo: u64 = @intCast(off[0].integer);
        const hi: u64 = @intCast(off[1].integer);
        const bytes = try a.alloc(u8, @intCast(hi - lo));
        defer a.free(bytes);
        try preadAll(self.fd, bytes, self.data_offset + lo);
        return api.newData(bytes.ptr, shape[0..sh_arr.len], dt);
    }

    /// Reads only the requested BF16 rows of a 2D `[vocab, hidden]` table directly via `pread` -> `[ids.len, hidden]` F32.
    fn readEmbedRows(self: *const ShardSliceReader, a: std.mem.Allocator, name: []const u8, ids: []const u32, hidden: usize) !Arr {
        const entry = self.parsed.value.object.get(name) orelse return error.MissingWeight;
        if (!std.mem.eql(u8, entry.object.get("dtype").?.string, "BF16")) return error.UnsupportedDtype;
        const sh_arr = entry.object.get("shape").?.array.items;
        if (sh_arr.len != 2 or @as(usize, @intCast(sh_arr[1].integer)) != hidden) return error.Step5EmbedShape;
        const base = self.data_offset + @as(u64, @intCast(entry.object.get("data_offsets").?.array.items[0].integer));
        const row_bytes = hidden * 2;
        const raw = try a.alloc(u8, ids.len * row_bytes);
        defer a.free(raw);
        for (ids, 0..) |id, i| try preadAll(self.fd, raw[i * row_bytes ..][0..row_bytes], base + @as(u64, id) * row_bytes);
        const out = try a.alloc(f32, ids.len * hidden);
        defer a.free(out);
        for (0..ids.len * hidden) |i| {
            const half = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            out[i] = @bitCast(@as(u32, half) << 16);
        }
        return api.newData(out.ptr, &.{ @intCast(ids.len), @intCast(hidden) }, .float32);
    }
};

test "step5 real-shard sanity: real model-00001 layer 0 (sliding+dense) and model-00010 layer 39 (DSA+352-expert MoE via step5_expert_mv) forward 4 tokens cleanly (STEP5_REAL_SHARDS)" {
    const dir = std.mem.span(std.c.getenv("STEP5_REAL_SHARDS") orelse return error.SkipZigTest);
    try api.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const step5_rope = @import("step5_rope.zig");
    const test_support = @import("../test_support.zig");
    const was = api.engine.enabled;
    defer test_support.restoreEngine(was);
    api.engine.enabled = true;
    defer {
        api.engine.close();
        api.engine.trim();
    }

    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
    defer a.free(cfg_path);
    const cfg_raw = try cwd.readFileAlloc(io, cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_raw);
    const c = try step5_config.parseSlice(a, cfg_raw);
    try testing.expectEqual(@as(u32, 92), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 352), c.moe_num_experts);
    try testing.expect(c.isSlidingLayer(0) and c.isDenseLayer(0));
    try testing.expect(c.isFullLayer(39) and c.isSparseLayer(39) and c.isMoeLayer(39));

    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| api.free(x);
        owned.deinit(a);
    }

    const loadArr = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(Arr), r: *const ShardSliceReader, comptime fmt: []const u8, args: anytype) !Arr {
            var buf: [160]u8 = undefined;
            const arr = try r.readTensor(al, try std.fmt.bufPrint(&buf, fmt, args));
            errdefer api.free(arr);
            try list.append(al, arr);
            return arr;
        }
    }.f;

    const buildInv = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(Arr), cfg: *const step5_config.Config, l: usize, span: u32) !Arr {
            const sc_opt = cfg.ropeScalingFor(l);
            const rs: ?step5_rope.RopeScaling = if (sc_opt) |sc| .{
                .factor = sc.factor,
                .low_freq_factor = sc.low_freq_factor,
                .high_freq_factor = sc.high_freq_factor,
                .original_max_position_embeddings = @floatFromInt(sc.original_max_position_embeddings),
            } else null;
            const inv = try step5_rope.buildInvFreqArray(al, span, cfg.ropeTheta(l), rs);
            errdefer api.free(inv);
            try list.append(al, inv);
            return inv;
        }
    }.f;

    // 1. Read real embed rows + layer 0 from model-00001.safetensors and run 4 tokens through layer 0 (sliding+dense 13824).
    const ids = [_]u32{ 1, 42, 1024, 4096 };
    var hs0: Arr = api.empty();
    defer api.free(hs0);
    {
        const s1_path = try std.fmt.allocPrint(a, "{s}/model-00001.safetensors", .{dir});
        defer a.free(s1_path);
        var r1 = try ShardSliceReader.open(a, s1_path);
        defer r1.close();
        const emb = try r1.readEmbedRows(a, "model.embed_tokens.weight", &ids, c.hidden_size);
        defer api.free(emb);

        const pfx = "model.layers.0.";
        const layer0: fwd.Layer = .{
            .idx = 0,
            .input_norm = try loadArr(a, &owned, &r1, pfx ++ "input_layernorm.weight", .{}),
            .post_norm = try loadArr(a, &owned, &r1, pfx ++ "post_attention_layernorm.weight", .{}),
            .attn = .{
                .q = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "self_attn.q_proj.weight", .{}) },
                .k = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "self_attn.k_proj.weight", .{}) },
                .v = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "self_attn.v_proj.weight", .{}) },
                .o = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "self_attn.o_proj.weight", .{}) },
                .g = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "self_attn.g_proj.weight", .{}) },
                .q_norm = try loadArr(a, &owned, &r1, pfx ++ "self_attn.q_norm.weight", .{}),
                .k_norm = try loadArr(a, &owned, &r1, pfx ++ "self_attn.k_norm.weight", .{}),
            },
            .attn_inv_freq = try buildInv(a, &owned, &c, 0, c.rotarySpan(0)),
            .ffn = .{ .dense = .{
                .gate = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "mlp.gate_proj.weight", .{}) },
                .up = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "mlp.up_proj.weight", .{}) },
                .down = .{ .w = try loadArr(a, &owned, &r1, pfx ++ "mlp.down_proj.weight", .{}) },
            } },
        };
        var state0 = initLayerState(&c, 0);
        defer state0.deinit();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const y0 = try o.result(try fwd.forwardLayer(&o, a, &c, &layer0, emb, &state0, 0, null, null));
        errdefer api.free(y0);
        try api.eval(y0);
        hs0 = y0;
        const host0 = try calib.hostBytes(a, s, hs0);
        defer a.free(host0);
        const vals0 = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, host0));
        try testing.expectEqual(ids.len * c.hidden_size, vals0.len);
        var max_abs0: f32 = 0;
        for (vals0) |v| {
            try testing.expect(std.math.isFinite(v));
            max_abs0 = @max(max_abs0, @abs(v));
        }
        try testing.expect(max_abs0 > 1e-3);
        // Free layer 0 arrays before reading 12.4 GiB layer 39 to keep peak RAM low.
        for (owned.items) |x| api.free(x);
        owned.clearRetainingCapacity();
    }

    // 2. Read real layer 39 from model-00010.safetensors (full DSA + 352-expert bf16_split MoE) and forward hs0.
    {
        const s10_path = try std.fmt.allocPrint(a, "{s}/model-00010.safetensors", .{dir});
        defer a.free(s10_path);
        var r10 = try ShardSliceReader.open(a, s10_path);
        defer r10.close();
        const pfx = "model.layers.39.";
        const layer39: fwd.Layer = .{
            .idx = 39,
            .input_norm = try loadArr(a, &owned, &r10, pfx ++ "input_layernorm.weight", .{}),
            .post_norm = try loadArr(a, &owned, &r10, pfx ++ "post_attention_layernorm.weight", .{}),
            .attn = .{
                .q = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.q_proj.weight", .{}) },
                .k = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.k_proj.weight", .{}) },
                .v = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.v_proj.weight", .{}) },
                .o = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.o_proj.weight", .{}) },
                .g = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.g_proj.weight", .{}) },
                .q_norm = try loadArr(a, &owned, &r10, pfx ++ "self_attn.q_norm.weight", .{}),
                .k_norm = try loadArr(a, &owned, &r10, pfx ++ "self_attn.k_norm.weight", .{}),
                .indexer = .{
                    .q = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_q.weight", .{}) },
                    .q_norm = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_q_norm.weight", .{}),
                    .k = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_k.weight", .{}) },
                    .k_norm_w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_k_norm.weight", .{}),
                    .k_norm_b = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_k_norm.bias", .{}),
                    .z = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_z.weight", .{}) },
                    .w = try loadArr(a, &owned, &r10, pfx ++ "self_attn.sparse_indexer_w.weight", .{}),
                },
            },
            .attn_inv_freq = try buildInv(a, &owned, &c, 39, c.rotarySpan(39)),
            .idx_inv_freq = try buildInv(a, &owned, &c, 39, c.sparse_config.rope_dim),
            .ffn = .{ .moe = .{
                .gate = try loadArr(a, &owned, &r10, pfx ++ "moe.gate.weight", .{}),
                .router_bias = try loadArr(a, &owned, &r10, pfx ++ "moe.router_bias", .{}),
                .gate_proj = try loadArr(a, &owned, &r10, pfx ++ "moe.gate_proj.weight", .{}),
                .up_proj = try loadArr(a, &owned, &r10, pfx ++ "moe.up_proj.weight", .{}),
                .down_proj = try loadArr(a, &owned, &r10, pfx ++ "moe.down_proj.weight", .{}),
                .share = .{
                    .gate = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "share_expert.gate_proj.weight", .{}) },
                    .up = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "share_expert.up_proj.weight", .{}) },
                    .down = .{ .w = try loadArr(a, &owned, &r10, pfx ++ "share_expert.down_proj.weight", .{}) },
                },
            } },
        };
        var state39 = initLayerState(&c, 39);
        defer state39.deinit();
        var dbg39: fwd.LayerDebug = .{};
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const y39 = try fwd.forwardLayer(&o, a, &c, &layer39, hs0, &state39, 0, null, &dbg39);
        const host39 = try calib.hostBytes(a, s, y39);
        defer a.free(host39);
        const vals39 = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, host39));
        try testing.expectEqual(ids.len * c.hidden_size, vals39.len);
        var max_abs39: f32 = 0;
        for (vals39) |v| {
            try testing.expect(std.math.isFinite(v));
            max_abs39 = @max(max_abs39, @abs(v));
        }
        try testing.expect(max_abs39 > 1e-3);
        try testing.expectEqual(ids.len, state39.dsa.pos);

        // Verify real router picks (0..351) and normalized scaled weights (~3.0 per token).
        const r_ids_raw = try calib.hostBytes(a, s, dbg39.router_ids.?);
        defer a.free(r_ids_raw);
        const r_wts_raw = try calib.hostBytes(a, s, dbg39.router_weights.?);
        defer a.free(r_wts_raw);
        const r_ids = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, r_ids_raw));
        const r_wts = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, r_wts_raw));
        try testing.expectEqual(ids.len * c.moe_top_k, r_ids.len);
        for (r_ids) |eid| try testing.expect(eid < c.moe_num_experts);
        for (0..ids.len) |ti| {
            var wsum: f32 = 0;
            for (0..c.moe_top_k) |ki| {
                const w = r_wts[ti * c.moe_top_k + ki];
                try testing.expect(std.math.isFinite(w) and w > 0);
                wsum += w;
            }
            try testing.expect(@abs(wsum - c.moe_router_scaling_factor) <= 1e-3);
        }
    }
}

test "step5 layer-major: packExactBf16FromF32Le SIMD matches scalar across lengths, lanes, unaligned input, and low-16 rejections" {
    const a = testing.allocator;
    const specials = [_]u16{ 0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF };
    const lengths = [_]usize{ 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 33 };
    for (lengths) |n| {
        const raw_buf = try a.alloc(u8, n * 4 + 3);
        defer a.free(raw_buf);
        const raw = raw_buf[1 .. 1 + n * 4];
        const want = try a.alloc(u16, n);
        defer a.free(want);
        const got = try a.alloc(u16, n);
        defer a.free(got);
        for (0..n) |i| {
            const h: u16 = if (i < specials.len) specials[i] else @truncate(i * 131 + 7);
            want[i] = h;
            std.mem.writeInt(u32, raw[i * 4 ..][0..4], @as(u32, h) << 16, .little);
        }
        try Capture.packExactBf16FromF32Le(raw, got);
        try testing.expectEqualSlices(u16, want, got);

        for (0..@min(n, 17)) |bad_i| {
            const saved = raw[bad_i * 4 ..][0..4].*;
            defer raw[bad_i * 4 ..][0..4].* = saved;
            const bad_bits = std.mem.readInt(u32, &saved, .little) | (@as(u32, 1) << @intCast(bad_i & 15));
            std.mem.writeInt(u32, raw[bad_i * 4 ..][0..4], bad_bits, .little);
            try testing.expectError(error.Step5CaptureInputNotBf16, Capture.packExactBf16FromF32Le(raw, got));
        }
    }
}

test "step5 layer-major: restoredPromptRecord recovers exact entropy_mean from committed logits.f32" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const logits = [_]f32{ -0.25, 2.5, 1.25, -1.0, 0.75, 0.0, 1.75, -0.5 };
    const chosen: u32 = 1;
    var writer = try fixture_mod.PromptWriter.begin(a, io, root, 0, "w0");
    defer writer.deinit();
    try writer.appendRow(&logits, chosen);
    const written = try writer.finish("t", "t", &.{ 1, 2, 3, 4 }, &.{chosen});
    defer written.deinit(a);
    try testing.expect(written.entropy_mean > 0);

    var scratch: [logits.len]f32 = undefined;
    const restored = try Run.restoredPromptRecord(a, io, root, .{
        .window = 0,
        .id = written.id,
        .dir = written.dir,
        .tokens = 4,
        .token_offset = 0,
        .chosen = chosen,
        .nll_bits = @bitCast(written.strict_nll_mean),
        .logits_dtype = "float32",
        .ids_sha256 = "",
        .logits_sha256 = "",
    }, &scratch);
    defer restored.deinit(a);
    try testing.expectEqualStrings(written.id, restored.id);
    try testing.expectEqualStrings(written.dir, restored.dir);
    try testing.expectEqual(@as(u64, @bitCast(written.strict_nll_mean)), @as(u64, @bitCast(restored.strict_nll_mean)));
    try testing.expectEqual(@as(u64, @bitCast(written.strict_perplexity)), @as(u64, @bitCast(restored.strict_perplexity)));
    try testing.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(restored.entropy_mean)));

    // Rejects empty row, out-of-range chosen, and corrupt/truncated/missing logits.f32.
    var rec = calib.WindowRecord{
        .window = 0,
        .id = written.id,
        .dir = written.dir,
        .tokens = 4,
        .token_offset = 0,
        .chosen = chosen,
        .nll_bits = @bitCast(written.strict_nll_mean),
        .logits_dtype = "float32",
        .ids_sha256 = "",
        .logits_sha256 = "",
    };
    try testing.expectError(error.CalibWindowChanged, Run.restoredPromptRecord(a, io, root, rec, &.{}));
    rec.chosen = logits.len;
    try testing.expectError(error.CalibWindowChanged, Run.restoredPromptRecord(a, io, root, rec, &scratch));
    rec.chosen = chosen;
    const logits_path = try std.fmt.allocPrint(a, "{s}/{s}/logits.f32", .{ root, written.dir });
    defer a.free(logits_path);
    var nan_logits = logits;
    nan_logits[0] = std.math.nan(f32);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(&nan_logits) });
    try testing.expectError(error.CalibWindowChanged, Run.restoredPromptRecord(a, io, root, rec, &scratch));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = logits_path, .data = std.mem.sliceAsBytes(logits[0 .. logits.len - 1]) });
    try testing.expectError(error.CalibWindowChanged, Run.restoredPromptRecord(a, io, root, rec, &scratch));
    try std.Io.Dir.cwd().deleteFile(io, logits_path);
    try testing.expectError(error.CalibWindowChanged, Run.restoredPromptRecord(a, io, root, rec, &scratch));
}
