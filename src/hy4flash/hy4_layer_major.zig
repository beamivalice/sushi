//! Hy4-Flash's layer-major calibration capture: `sushi kld capture --layer-major --tokens 1` on the BF16 release. A batch
//! of W windows runs layer 0, then layer 1, and so on, so each MoE layer's 512 streamed experts are read once per batch
//! (one pinned union), never once per window. Between layers a window carries only its four f32 streams and its Engram
//! rows; a layer's attention state goes once the window has run it. Beside the standard one-row fixture it writes, in
//! `<out>/calib/`, DeepSeek's contract (`dsv41/kld_capture.zig`) with Hy4's inputs:
//!   mlp-in-LL.bf16      what layer LL's routed experts read: the latent row (`lat_down` of the FFN input), [tokens, 1536],
//!                       BF16 when the routed products are BF16 (the values are BF16's, so nothing is lost), else .f32
//!   route-LL.u16        the router's top-k global expert ids, route-w-LL.f32 the weights the layer applied
//!   trunk-LL.safetensors  sum x x^T over every row of each trunk linear's input (f32), trunk-head.safetensors the head's
//!   tokens.bin, layout.json
//!   head-in.f32         on by default (`SUSHI_HY4_HEAD_ROWS=0|false|off` or `--no-head-rows` disables it): the head's
//!                       input for every row, the final norm's output, [tokens, hidden] f32, tokens in window order;
//!                       f32 is the forward's own dtype, so nothing is rounded
//! `SUSHI_HY4_CAPTURE_LEAN=1` (requires head rows enabled) writes nothing but tokens.bin, layout.json and head-in.f32
//! beside the fixture: no mlp-in, route or trunk sums, and none of their GPU work.
//! The forward's per-layer entry, pinned union and taps are `hy4_model`'s and `hy4_forward`'s.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kld = @import("../kld.zig");
const fixture_mod = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");
const calib = @import("../kld_calib.zig");
const lm = @import("../kld_layer_major.zig");
const expert_plan = @import("../expert_plan_types.zig");
const expert_metrics = @import("../expert_stream_types.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_model = @import("hy4_model.zig");
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_ledger = @import("hy4_ledger.zig");
const Arr = api.Arr;

/// Windows a batch holds at most.
pub const batch_cap: u32 = 32;

const ffn_rows = hy4_config.ffn_rows;

/// The trunk inputs the sums cover, by what reads them.
pub const Kind = enum {
    /// The input norm's output: q_a, kv_a, linear_gate, the indexer's token key and head weights.
    attn_in,
    /// q_a's normed output: q_b, the indexer's query.
    q_lora,
    /// The normed KV latent: kv_b.
    kv_latent,
    /// The gated attention rows: o.
    o_in,
    /// The FFN input: lat_down, the router, the shared expert's gate and up; layer 0's dense gate and up.
    ffn_in,
    /// What the routed experts read, `lat_down(ffn_in)`: stored as rows (`mlp-in-LL`), never summed.
    expert_in,
    /// The routed sum in the latent: lat_up.
    lat_up_in,
    /// The shared expert's SwiGLU activation (layer 0: the dense FFN's): its down.
    shared_act,
    /// Engram's normed table rows: its value and key projections.
    engram_in,
    /// The final norm's output: the head.
    head_in,
};
const kinds = std.enums.values(Kind).len;

fn isMoe(c: *const hy4_config.Config, layer: usize) bool {
    return layer >= c.dense_layers;
}

fn hasEngram(c: *const hy4_config.Config, layer: usize) bool {
    for (c.engram.layers[0..c.engram.n]) |l| if (l == layer) return true;
    return false;
}

/// The input width of `kind` at `layer`, 0 where the layer has no such input.
fn width(c: *const hy4_config.Config, layer: usize, kind: Kind) u64 {
    return switch (kind) {
        .attn_in, .ffn_in, .head_in => c.dim,
        .q_lora => c.q_lora,
        .kv_latent => c.kv_lora,
        .o_in => @as(u64, c.heads(layer)) * c.v_dim,
        .lat_up_in => if (isMoe(c, layer)) c.moe_inter else 0,
        .expert_in => 0,
        .shared_act => if (isMoe(c, layer)) c.moe_inter else c.dense_inter,
        .engram_in => if (hasEngram(c, layer)) @as(u64, c.engram.primeCount()) * c.engram.head_dim else 0,
    };
}

// ── the bill ─────────────────────────────────────────────────────────────────────────────────────

/// The f32 sums one layer holds (the head's for `layer` = layers).
pub fn layerSumsBytes(c: *const hy4_config.Config, layer: usize) u64 {
    var total: u64 = 0;
    if (layer == c.layers) return 4 * @as(u64, c.dim) * c.dim;
    for (std.enums.values(Kind)) |k| if (k != .head_in) {
        const w = width(c, layer, k);
        total += 4 * w * w;
    };
    return total;
}

/// The largest layer's sums: the running total on the GPU, the grams submitted and not yet waited for, the host copy
/// handed to the folder, the folder's two queued jobs and the previous total it reads back.
fn sumsInFlight(c: *const hy4_config.Config) u64 {
    var widest: u64 = 0;
    for (0..c.layers + 1) |l| widest = @max(widest, layerSumsBytes(c, l));
    return 5 * widest;
}

/// What one window of `rows` tokens carries between layers: its four f32 streams and its Engram rows.
pub fn carriedPerWindow(c: *const hy4_config.Config, rows: u64) u64 {
    const streams = rows * c.hc_mult * c.dim * 4;
    const engram = if (c.engram.n == 0) 0 else rows * (@as(u64, c.engram.n) * c.engram.primeCount() * 4 + 4);
    return streams + engram;
}

/// What the FFN of a batch or one larger window holds at once: their streams after the attention and FFN inputs in
/// f32, every pick's activation and output at f32 (the capture's products), and one block's four f32 SwiGLU planes.
fn ffnBatchBytes(c: *const hy4_config.Config, max_window: u64) u64 {
    const rows = @max(ffn_rows, max_window);
    const picks = rows * c.top_k;
    return rows * (@as(u64, c.hc_mult) * c.dim * 4 + @as(u64, c.dim) * 4) + picks * c.moe_inter * 4 * 2 + @as(u64, fwd.batched_block) * 2 * c.moe_inter * 4 * 4;
}

/// The one window running a layer: what a forward of its `rows` asks past its state (`window`, `windowBytes`), that
/// layer's state at BF16, the sums in flight, the batched FFN and the bill's margin.
pub fn reserveBytes(c: *const hy4_config.Config, rows: u64, window: u64) u64 {
    const layer_state = rows * hy4_ledger.latentRowBytes(c, 16) + rows / c.indexer.group * c.indexer.head_dim * 4 +
        @as(u64, c.window) * hy4_ledger.latentRowBytes(c, 16);
    return window + layer_state + sumsInFlight(c) + ffnBatchBytes(c, rows) + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

/// Peak simultaneous bytes a dry trace holds on the live Metal pool (each non-external ask rounded up to its
/// `pool_class` bucket, min 16 KiB): `plan.region.need` packs tightly at 256 B alignment for bump arenas, whereas
/// layer-major capture runs unplanned on the pool.
fn tracePoolPeak(t: *const @import("../tensor/plan/plan_trace.zig").Trace) u64 {
    const pool_class = @import("../tensor/pool_class.zig");
    var live: u64 = 0;
    var peak: u64 = 0;
    for (t.events) |ev| switch (ev) {
        .ask => |ref| {
            const ak = t.asks[ref];
            if (!ak.external) {
                live +|= pool_class.poolBytes(@intCast(ak.bytes));
                peak = @max(peak, live);
            }
        },
        .free => |ref| {
            const ak = t.asks[ref];
            if (!ak.external) live -|= pool_class.poolBytes(@intCast(ak.bytes));
        },
        .wait => {},
    };
    return peak;
}

/// What the forwards of a window of `rows` tokens ask past its state, at BF16 KV, measured on the loaded model dry
/// (D104): the capture runs the window in pieces of `chunk` rows (`runBatch`), each after the ones before it, so the
/// most the recordings of those pieces hold at once (`plan.region.need`, or `tracePoolPeak` where pool-class page
/// rounding exceeds tight 256 B packing).
pub fn windowBytes(m: *hy4_model.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) !u64 {
    const hy4_plan = @import("hy4_plan.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    // A piece of a few rows takes the wide hyper-connection pipelines, which a dry recording needs latched (D20).
    try m.probeWide();
    var most: plan.region.Need = .{};
    var peak_pool: u64 = 0;
    var at: u64 = 0;
    while (at < rows) : (at += chunk) {
        var passes = try hy4_plan.recordChecked(m, gpa, .{ .rows = @intCast(@min(chunk, rows - at)), .readout = .none, .keep_hidden = false, .kv = .dense, .n = @intCast(at), .phase = .wide }, @intCast(rows));
        defer passes.deinit();
        for (passes.traces) |*t| {
            most = most.max(try plan.region.need(gpa, t, plan.region.default_alignment));
            peak_pool = @max(peak_pool, tracePoolPeak(t));
        }
    }
    return @max(most.scratch +| most.host, peak_pool);
}

/// The cheapest budget the streamed load accepts: what stays resident, the all-experts union a batch pins, one token's
/// picks, the bounce buffers and two slots a layer.
pub fn floorBudget(c: *const hy4_config.Config, resident: u64, per_expert: u64) !u64 {
    const moe_layers: u64 = c.layers -| c.dense_layers;
    const workspace = try std.math.mul(u64, c.experts, per_expert);
    const selected = try std.math.mul(u64, c.top_k, per_expert);
    const cache = try std.math.mul(u64, 2 * moe_layers, per_expert);
    var total = try std.math.add(u64, resident, workspace);
    total = try std.math.add(u64, total, selected);
    total = try std.math.add(u64, total, cache);
    return try std.math.add(u64, total, expert_plan.BOUNCE_BYTES);
}

/// The largest batch, at most `batch_cap` windows of `rows` tokens, that fits `budget` beside the floor.
pub fn batchWindows(c: *const hy4_config.Config, budget: u64, floor: u64, rows: u64, window: u64) !u32 {
    return lm.batchWindows(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), batch_cap, error.Hy4CaptureBudgetTooSmall);
}

/// A batch `w` windows wide fits `budget`, or is refused by name.
pub fn checkBatch(c: *const hy4_config.Config, budget: u64, floor: u64, rows: u64, window: u64, w: u32) !void {
    return lm.checkBatch(budget, floor, reserveBytes(c, rows, window), carriedPerWindow(c, rows), rows, w, error.Hy4CaptureBudgetExceeded);
}

/// Bytes the remaining windows still write: rows, routes, token ids, every layer's sums (two versions in flight), logits;
/// `head_row_bytes` is what the head's input rows add a token (0 when they are off).
pub fn diskBytes(c: *const hy4_config.Config, tokens: u64, windows: u64, mlp_in_itemsize: u64, head_row_bytes: u64, lean: bool) u64 {
    if (windows == 0) return 0;
    if (lean) return tokens *| (head_row_bytes +| 4) +| windows *| @as(u64, c.vocab) *| 4;
    const moe_layers: u64 = c.layers -| c.dense_layers;
    const per_token = moe_layers *| (@as(u64, c.moe_inter) *| mlp_in_itemsize +| @as(u64, c.top_k) *| 6) +| 4 +| head_row_bytes;
    var sums: u64 = 0;
    for (0..c.layers + 1) |l| sums +|= layerSumsBytes(c, l);
    return tokens *| per_token +| (2 *| sums) +| windows *| @as(u64, c.vocab) *| 4;
}

/// Capture output mode (`head_rows` is on by default; opt out via `SUSHI_HY4_HEAD_ROWS=0|false|off` or `--no-head-rows`).
pub const Mode = lm.ModeWith(error.Hy4CaptureLeanNeedsHeadRows);

pub fn modeFromOpts(opts: kld.Options) !Mode {
    return Mode.fromEnvAndOpts("SUSHI_HY4_HEAD_ROWS", "SUSHI_HY4_CAPTURE_LEAN", opts);
}

// ── the calib writer ─────────────────────────────────────────────────────────────────────────────

pub const Capture = struct {
    /// A lean capture keeps only the head rows: it opens no other file and reads no other input.
    lean: bool,
    a: std.mem.Allocator,
    s: api.Stream,
    cfg: *const hy4_config.Config,
    files: lm.CalibFiles,
    folder: *calib.Folder,
    /// The forward's tap, bound to this capture where it lives (`bind`).
    tap_value: fwd.Tap = undefined,
    /// The layer in flight; `cfg.layers` is the head.
    layer: usize = 0,
    acc: [kinds]Arr = @splat(.{ .ctx = null }),
    rows: [kinds]u64 = @splat(0),
    /// Nanoseconds the capture itself worked, after the forward made its inputs.
    extra_ns: u64 = 0,
    io: std.Io = std.Io.Threaded.global_single_threaded.io(),

    pub fn open(a: std.mem.Allocator, s: api.Stream, cfg: *const hy4_config.Config, dir: []const u8, folder: *calib.Folder, bf16: bool, mode: Mode) !Capture {
        const files = try lm.CalibFiles.open(a, dir, cfg.layers, cfg, isMoe, bf16, mode.head_rows, mode.lean);
        return .{ .lean = mode.lean, .a = a, .s = s, .cfg = cfg, .files = files, .folder = folder };
    }

    pub fn close(self: *Capture) void {
        lm.resetSums(Kind, &self.acc, &self.rows);
        self.files.close();
    }

    fn fileOf(self: *const Capture, layer: usize, which: usize) !std.c.fd_t {
        return self.files.fileOf(layer, which, error.Hy4CaptureOutOfOrder);
    }

    pub fn begin(self: *Capture, layer: usize) void {
        lm.resetSums(Kind, &self.acc, &self.rows);
        self.layer = layer;
    }

    pub fn itemsize(self: *const Capture) u64 {
        return self.files.itemsize();
    }

    /// What one token's head row adds on disk.
    pub fn headRowBytes(self: *const Capture) u64 {
        return self.files.headRowBytes(self.cfg.dim);
    }

    /// Back to the committed tokens: an interrupted batch's rows and routes go.
    pub fn truncate(self: *Capture, tokens: u64) !void {
        try self.files.truncate(tokens, self.cfg.moe_inter, self.cfg.top_k, self.cfg.dim);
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

    /// Adds `x x^T` over the rows of `x` [..., in] to the layer's running sum of `kind`, in f32.
    pub fn input(self: *Capture, layer: usize, kind: Kind, x: Arr) !void {
        if (self.lean and kind != .head_in) return;
        if (layer != self.layer or (kind == .head_in) != (layer == self.cfg.layers)) return error.Hy4CaptureOutOfOrder;
        if (kind == .expert_in) return self.expertIn(layer, x);
        const started = self.timed();
        defer self.charge(started);
        if (kind == .head_in and self.files.head_fd >= 0) {
            try lm.writeHeadRowsF32(self.a, self.s, self.files.head_fd, x, self.cfg.dim, false, error.Hy4CaptureHeadRowsDtype, error.Hy4CaptureWidth);
        }
        if (self.lean) return;
        const k = @backingInt(kind);
        try lm.accumulateGram(self.s, &self.acc[k], &self.rows[k], x, width(self.cfg, layer, kind), error.Hy4CaptureWidth);
    }

    /// What a MoE layer's routed experts read, `lat` [T, latent] f32: appended to `mlp-in-LL`, as BF16 when the products
    /// are (each value is then a BF16's, checked, so the file loses nothing).
    fn expertIn(self: *Capture, layer: usize, lat: Arr) !void {
        if (layer != self.layer) return error.Hy4CaptureOutOfOrder;
        if (api.dtype(lat) != .float32) return error.Hy4CaptureMlpInDtype;
        const started = self.timed();
        defer self.charge(started);
        const rows = try calib.hostBytes(self.a, self.s, lat);
        defer self.a.free(rows);
        if (self.files.bf16) {
            const halves = try self.a.alloc(u16, rows.len / 4);
            defer self.a.free(halves);
            try packExactBf16FromF32Le(rows, halves);
            try calib.writeAll(try self.fileOf(layer, 0), std.mem.sliceAsBytes(halves));
        } else try calib.writeAll(try self.fileOf(layer, 0), rows);
    }

    fn packExactBf16FromF32Le(raw: []const u8, halves: []u16) error{Hy4CaptureLatentNotBf16}!void {
        lm.packExactBf16FromF32Le(raw, halves) catch return error.Hy4CaptureLatentNotBf16;
    }

    /// A MoE layer's picks (host, [T·k] global expert ids) and the weights [T, k] it applies: appended to its files.
    pub fn routes(self: *Capture, layer: usize, picks: []const u32, weights: Arr) !void {
        if (self.lean) return;
        if (layer != self.layer) return error.Hy4CaptureOutOfOrder;
        const started = self.timed();
        defer self.charge(started);
        try lm.writeRoutes(self.a, self.s, try self.fileOf(layer, 1), try self.fileOf(layer, 2), picks, weights, self.cfg.experts, self.cfg.top_k, error.Hy4CaptureWidth);
    }

    /// Hands the layer's (or the head's) sums to the folder as the running total of windows `[0, to)`.
    pub fn end(self: *Capture, from: usize, to: usize) !void {
        if (self.lean) return;
        const started = self.timed();
        defer self.charge(started);
        const layer: ?usize = if (self.layer == self.cfg.layers) null else self.layer;
        try lm.submitLayerSums(Kind, self.a, self.folder, &self.acc, &self.rows, layer, from, to);
    }

    /// The forward's tap, bound to this capture where it now lives; the model holds its address.
    pub fn bind(self: *Capture) *const fwd.Tap {
        self.tap_value = .{ .ctx = self, .input = Bind.input, .routes = Bind.routes, .expert_act = Bind.expertAct };
        return &self.tap_value;
    }

    const Bind = struct {
        fn input(ctx: *anyopaque, layer: usize, kind: fwd.TapKind, x: Arr) anyerror!void {
            const self: *Capture = @ptrCast(@alignCast(ctx));
            try self.input(layer, std.meta.stringToEnum(Kind, @tagName(kind)) orelse return error.Hy4CaptureUnknownTap, x);
        }
        fn routes(ctx: *anyopaque, layer: usize, picks: []const u32, weights: Arr) anyerror!void {
            const self: *Capture = @ptrCast(@alignCast(ctx));
            try self.routes(layer, picks, weights);
        }
        /// The down inputs feed no file: the encoder recomputes them from `mlp-in` and the source experts.
        fn expertAct(ctx: *anyopaque, layer: usize, act: Arr, experts: []const u32) anyerror!void {
            _ = .{ ctx, layer, act, experts };
        }
    };
};

// ── the run ──────────────────────────────────────────────────────────────────────────────────────

const Layout = struct {
    schema: []const u8 = "sushi-hy4-calibration-v1",
    layers: u32,
    dense_layers: u32,
    hidden: u32,
    latent: u32,
    experts: u32,
    top_k: u32,
    /// Present only when the run wrote rows, routes and sums (it is not lean).
    mlp_in: ?[]const u8,
    route_ids: ?[]const u8,
    route_weights: ?[]const u8,
    tokens: []const u8 = "tokens.bin: u32 ids of every window in order; ../windows.jsonl holds each window's length",
    /// Present only when the run wrote `head-in.f32`.
    head_rows: ?[]const u8 = null,
    trunk_sums: ?[]const u8,
};

const route_ids_text = "route-LL.u16: [tokens, top_k] global expert ids, MoE layers only";
const route_weights_text = "route-w-LL.f32: [tokens, top_k] the weights the layer applied (normalized, times the routed scale)";
const trunk_sums_text = "trunk-LL.safetensors, trunk-head.safetensors: layers.LL.<input> = sum over rows of x x^T in f32 ([in, in]) beside <name>.rows (I64); inputs: attn_in (q_a, kv_a, linear_gate, indexer token key and head weights), q_lora (q_b, indexer query), kv_latent (kv_b), o_in (o), ffn_in (lat_down, router, shared gate/up; layer 0 dense gate/up), lat_up_in (lat_up), shared_act (shared down; layer 0 dense down), engram_in (engram value and key projections), head_in (lm_head)";

/// What the finished capture holds; a lean run lists only what it wrote.
fn layoutOf(c: *const hy4_config.Config, bf16: bool, mode: Mode) Layout {
    _ = bf16;
    const full = !mode.lean;
    return .{
        .head_rows = if (mode.head_rows) "head-in.f32: [tokens, hidden] f32 little-endian, tokens in window order; row r is the final norm's output after the head's collapse, in f32 as the forward makes it, which the head multiplies: logits = head @ row" else null,
        .layers = c.layers,
        .dense_layers = c.dense_layers,
        .hidden = c.dim,
        .latent = c.moe_inter,
        .experts = c.experts,
        .top_k = c.top_k,
        .mlp_in = if (!full) null else "mlp-in-LL.bf16: [tokens, latent] bf16 little-endian, the latent row lat_down(ffn_in) the routed experts read (BF16 products: its values are BF16's, stored whole), MoE layers only, tokens in window order",
        .route_ids = if (full) route_ids_text else null,
        .route_weights = if (full) route_weights_text else null,
        .trunk_sums = if (full) trunk_sums_text else null,
    };
}

/// The layer-major capture of `l`'s prompts into `opts.out_dir`, `batch` windows at a time, prefilled in `chunk`-row
/// pieces as the window-major capture prefills them; `mode` adds the head's input rows and can keep only those.
pub fn runLoaded(a: std.mem.Allocator, io: std.Io, l: *kld.Loaded, opts: kld.Options, batch: u32, chunk: usize, out: *kld.Out, mode: Mode) !void {
    _ = try mode.check();
    const m = @import("hy4_state.zig").ofConst(&l.xfm).model orelse return error.Hy4ModelMissing;
    const c = &m.config;
    const bf16 = true;
    // Each window starts from no state, and the teacher's latent is BF16 (`accepts` refuses a quantized one).
    m.reset();
    m.req().kv = @import("../kv_quant.zig").KVQuantConfig.dense;
    const cwd = std.Io.Dir.cwd();
    if (cwd.access(io, opts.out_dir, .{})) |_| return error.Hy4CaptureOutputExists else |err| if (err != error.FileNotFound) return err;
    const staging = try std.fmt.allocPrint(a, "{s}.partial", .{opts.out_dir});
    defer a.free(staging);
    const calib_dir = try std.fmt.allocPrint(a, "{s}/calib", .{staging});
    defer a.free(calib_dir);

    var prompts = try fixture_mod.loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    if (prompts.items.len == 0) return error.NoPromptsFound;
    const inputs = try lm.encodePrompts(a, prompts.items, &l.tok, c.vocab, c.max_pos, error.InvalidHy4Prompt, error.Hy4ContextExceeded, error.InvalidHy4Prompt);
    defer lm.freeInputs(a, inputs);

    const config_sha = try util.metadataHash(a, io, opts.model_dir, "config.json");
    const stat_sha = try calib.sourceStatSha(a, io, opts.model_dir);
    const manifest = try lm.buildManifest(a, io, "sushi-hy4-layer-major-capture-v1", opts, prompts.items, inputs, chunk, mode.tag(), &config_sha, &stat_sha);
    defer a.free(manifest);

    var ledger = try calib.Ledger.open(a, io, staging, calib_dir, manifest);
    defer ledger.close();
    try ledger.verify(prompts.items, inputs);
    var folder = calib.Folder{ .a = a, .io = io, .dir = calib_dir };
    if (!mode.lean) try folder.start();
    defer folder.stop();
    var capture = try Capture.open(a, m.s, c, calib_dir, &folder, bf16, mode);
    defer capture.close();
    m.tap = capture.bind();
    defer m.tap = null;

    var run = Run{ .a = a, .io = io, .m = m, .ledger = &ledger, .capture = &capture, .folder = &folder, .prompts = prompts.items, .inputs = inputs, .chunk = chunk, .out = out, .pause_file = opts.pause_file, .row = try a.alloc(f32, c.vocab) };
    defer a.free(run.row);
    try util.json(a, io, staging, "progress.json", .{ .complete = false, .phase = "validated", .prompts = prompts.items.len });
    var records: std.ArrayList(fixture_mod.PromptRecord) = .empty;
    defer {
        for (records.items) |r| r.deinit(a);
        records.deinit(a);
    }
    const started = std.Io.Timestamp.now(io, .awake);
    try capturePromptsLoop(a, io, &ledger, &folder, prompts.items, inputs, run.row, batch, opts.pause_file, out, &records, &run, error.Hy4CaptureDiskTooSmall, error.Hy4CaptureRowCountMismatch);
    const elapsed = @as(f64, @floatFromInt(started.untilNow(io, .awake).nanoseconds)) / 1e9;
    try finalizeCalibRun(a, io, &ledger, staging, calib_dir, opts, kld.ropeOf(&l.config), kld.capturedSsdBudgetGb(&l.config, opts.ssd_budget_bytes), elapsed, records.items, &config_sha, &stat_sha, c.layers, mode.lean, layoutOf(c, bf16, mode), "Hy4-Flash", out, error.Hy4CaptureSourceChanged);
}

fn capturePromptsLoop(
    a: std.mem.Allocator,
    io: std.Io,
    ledger: *calib.Ledger,
    folder: *calib.Folder,
    prompts: []const fixture_mod.Prompt,
    inputs: []const []u32,
    row: []f32,
    batch: u32,
    pause_file: []const u8,
    out: *kld.Out,
    records: *std.ArrayList(fixture_mod.PromptRecord),
    runner: anytype,
    comptime disk_err: anyerror,
    comptime row_count_err: anyerror,
) !void {
    for (ledger.records) |r| {
        try records.ensureUnusedCapacity(a, 1);
        records.appendAssumeCapacity(try lm.restoredPromptRecord(a, io, ledger.staging, r, row, error.CalibLogCorrupt, error.CalibWindowChanged));
    }
    try runner.truncateCapture(ledger.committed_tokens);
    try ledger.truncateTokens();
    var next = ledger.records.len;
    ledger.dropStale(next);
    var remaining: u64 = 0;
    for (inputs[next..]) |ids| remaining += ids.len;
    const needed = runner.diskBytesRemaining(remaining, prompts.len - next);
    if (needed != 0) try lm.checkDiskSpace(ledger.calib, needed, disk_err);

    const run_clock = expert_metrics.Clock.init();
    var run_tokens: u64 = 0;
    const results = try a.alloc(lm.WindowResult, batch);
    defer a.free(results);
    var lines: std.ArrayList(calib.WindowRecord) = .empty;
    defer lines.deinit(a);

    while (next < prompts.len) {
        try util.waitWhilePaused(a, io, pause_file, next, out);
        const end = @min(prompts.len, next + batch);
        const batch_results = results[0 .. end - next];
        @memset(batch_results, .{});
        defer for (batch_results) |r| if (r.record) |rec| rec.deinit(a);
        const stats: lm.BatchStats = try runner.runBatch(next, end, batch_results);
        try folder.drain();
        try runner.syncCapture();
        lines.clearRetainingCapacity();
        var offset = ledger.committed_tokens;
        var tokens: u64 = 0;
        const ids_shas = try a.alloc([64]u8, end - next);
        defer a.free(ids_shas);
        for (batch_results, next.., ids_shas) |*res, i, *ids_sha| {
            const record = res.record orelse return row_count_err;
            try lm.syncWindowFixtureFiles(a, ledger.staging, record.dir);
            ids_sha.* = util.shaHex(std.mem.sliceAsBytes(inputs[i]));
            try lines.append(a, .{
                .window = i,
                .id = record.id,
                .dir = record.dir,
                .tokens = inputs[i].len,
                .token_offset = offset,
                .chosen = res.chosen,
                .nll_bits = @bitCast(record.strict_nll_mean),
                .entropy_bits = @bitCast(record.entropy_mean),
                .logits_dtype = "float32",
                .ids_sha256 = ids_sha,
                .logits_sha256 = &res.logits_sha256,
            });
            offset += inputs[i].len;
            tokens += inputs[i].len;
        }
        try ledger.commit(inputs[next..end], lines.items);
        ledger.dropStale(end);
        for (batch_results) |*res| {
            try records.append(a, res.record.?);
            res.record = null;
        }
        const wall = @as(f64, @floatFromInt(stats.wall_ns)) / 1e9;
        const pin = @as(f64, @floatFromInt(stats.pin_ns)) / 1e9;
        const extra = @as(f64, @floatFromInt(stats.extra_ns)) / 1e9;
        const forward = wall - pin - extra;
        run_tokens += tokens;
        remaining -= tokens;
        const rate = @as(f64, @floatFromInt(run_tokens)) / (@as(f64, @floatFromInt(run_clock.start.untilNow(run_clock.io, .boot).nanoseconds)) / 1e9);
        try util.json(a, io, ledger.staging, "progress.json", .{
            .complete = false,
            .phase = "layer-major",
            .committed_windows = end,
            .total_windows = prompts.len,
            .batch_windows = batch,
            .batch_seconds = wall,
            .batch_forward_seconds = forward,
            .batch_pin_seconds = pin,
            .batch_extra_seconds = extra,
            .batch_fill_seconds = @as(f64, @floatFromInt(stats.fill_ns)) / 1e9,
            .batch_fill_bytes = stats.fill_bytes,
            .batch_tokens = tokens,
            .tokens_per_second = rate,
            .eta_hours = @as(f64, @floatFromInt(remaining)) / rate / 3600,
        });
        out.print("[kld] layer-major windows {d}..{d} of {d}: {d} tokens in {d:.1} s ({d:.2} tok/s), read {d:.1} GB; forward {d:.1} s, expert pin {d:.1} s, capture extras {d:.1} s; {d:.2} h left\n", .{
            next,
            end,
            prompts.len,
            tokens,
            wall,
            @as(f64, @floatFromInt(tokens)) / wall,
            @as(f64, @floatFromInt(stats.fill_bytes)) / 1e9,
            forward,
            pin,
            extra,
            @as(f64, @floatFromInt(remaining)) / rate / 3600,
        });
        next = end;
    }
}

fn finalizeCalibRun(
    a: std.mem.Allocator,
    io: std.Io,
    ledger: *calib.Ledger,
    staging: []const u8,
    calib_dir: []const u8,
    opts: kld.Options,
    rope: ?fixture_mod.Rope,
    ssd_budget_gb: u64,
    elapsed: f64,
    records: []const fixture_mod.PromptRecord,
    config_sha: *const [64]u8,
    stat_sha: *const [64]u8,
    num_layers: usize,
    lean: bool,
    layout_val: anytype,
    arch_label: []const u8,
    out: *kld.Out,
    comptime source_changed_err: anyerror,
) !void {
    const cwd = std.Io.Dir.cwd();
    ledger.dropStale(records.len);
    try fixture_mod.writeBaseline(a, io, staging, .{
        .rope = rope,
        .label = opts.label,
        .model = opts.model_dir,
        .run = opts.label,
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = opts.prompts,
        .ssd_budget_gb = ssd_budget_gb,
        .tokens_per_prompt = opts.tokens,
        .top_k = opts.top_k,
        .elapsed_secs = elapsed,
    }, records);
    try util.completeBaseline(a, io, staging, records.len, opts.tokens);
    if (!std.mem.eql(u8, config_sha, &try util.metadataHash(a, io, opts.model_dir, "config.json")) or
        !std.mem.eql(u8, stat_sha, &try calib.sourceStatSha(a, io, opts.model_dir)))
        return source_changed_err;
    if (!lean) try calib.finalizeSums(a, io, calib_dir, num_layers, records.len);
    try util.json(a, io, calib_dir, "layout.json", layout_val);
    try util.json(a, io, staging, "progress.json", .{
        .complete = true,
        .phase = "complete",
        .completed_prompts = records.len,
        .tokens = ledger.committed_tokens,
    });
    for ([_][]const u8{ "baseline.json", "calib/layout.json", "progress.json" }) |leaf| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ staging, leaf });
        defer a.free(path);
        try calib.fullSyncPath(path);
    }
    try cwd.renamePreserve(staging, cwd, opts.out_dir, io);
    out.print("[kld] layer-major {s} captured {d} windows into {s}\n", .{ arch_label, records.len, opts.out_dir });
}

const Run = struct {
    a: std.mem.Allocator,
    io: std.Io,
    m: *hy4_model.Model,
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

    /// One window's standard fixture row from its logits [1, vocab].
    fn writeWindow(self: *Run, w: usize, logits: Arr) !Result {
        return lm.writeWindowFixture(self.a, self.io, self.m.s, self.ledger.staging, w, self.prompts[w], self.inputs[w], logits, self.row, error.InvalidHy4Logits, error.NonfiniteHy4Logits, null);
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

    /// One window's chunk between layers: its streams and Engram rows, and where it sits in the window.
    const Piece = struct { hs: Arr, rows: ?hy4_model.Model.EngramRows, p0: usize, t: usize };

    /// Windows `[first, end)` through every layer, then their heads.
    pub fn runBatch(self: *Run, first: usize, end: usize, results: []Result) !Stats {
        const a = self.a;
        const m = self.m;
        const c = &m.config;
        const engine = m.experts;
        const fill_bytes = if (engine) |e| e.fill_bytes_total else 0;
        const fill_ns = if (engine) |e| e.fill_ns_total else 0;
        const extra_ns = self.capture.extra_ns;
        var pin_ns: u64 = 0;
        var clock = expert_metrics.Clock.init();
        var pieces: std.ArrayList(Piece) = .empty;
        defer {
            for (pieces.items) |*p| {
                api.free(p.hs);
                if (p.rows) |*r| r.deinit(m.gpa);
            }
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
                const hs = try m.embedStreams(part);
                errdefer api.free(hs);
                const history = try historyIds(a, m, ids[0..at]);
                defer a.free(history);
                pieces.appendAssumeCapacity(.{ .hs = hs, .rows = try m.engramRowsAfter(history, part), .p0 = at, .t = part.len });
                n.* += 1;
            }
        }
        for (0..c.layers) |li| {
            const pin = isMoe(c, li) and engine != null;
            if (pin) {
                const t0 = std.Io.Timestamp.now(self.io, .awake);
                try m.pin(@intCast(li));
                pin_ns += @intCast(t0.untilNow(self.io, .awake).nanoseconds);
            }
            defer if (pin) m.unpin();
            self.capture.begin(li);
            if (!m.ffnBatched(li)) try self.passPieces(li, pieces.items, counts) else try self.passBatched(li, pieces.items, counts);
            try self.capture.end(first, end);
        }
        self.capture.begin(c.layers);
        var k: usize = 0;
        for (counts, results, first..) |n, *res, index| {
            k += n;
            // Each earlier piece reads out nothing, but the tap takes its head rows.
            for (pieces.items[k - n .. k - 1]) |p| api.free(try m.readoutStreams(p.hs, .none));
            const logits = try m.readoutStreams(pieces.items[k - 1].hs, .last);
            defer api.free(logits);
            res.* = try self.writeWindow(index, logits);
        }
        try self.capture.end(first, end);
        return .{ .fill_bytes = (if (engine) |e| e.fill_bytes_total else 0) - fill_bytes, .fill_ns = (if (engine) |e| e.fill_ns_total else 0) - fill_ns, .wall_ns = clock.lap(), .pin_ns = pin_ns, .extra_ns = self.capture.extra_ns - extra_ns };
    }

    /// Layer `li` through every piece, one piece at a time with its FFN.
    fn passPieces(self: *Run, li: usize, pieces: []Piece, counts: []const usize) !void {
        const m = self.m;
        var k: usize = 0;
        for (counts) |n| {
            for (pieces[k .. k + n]) |*p| {
                const next = try m.passLayer(li, p.hs, p.rows, @intCast(p.t), @intCast(p.p0 + p.t), @intCast(p.p0));
                api.free(p.hs);
                p.hs = next;
            }
            m.releaseLayer(li);
            k += n;
        }
    }

    /// Layer `li` batches whole windows up to `ffn_rows`, or one larger window alone. Each piece's
    /// attention runs on its window's state, and the routed experts read each expert's matrix once for all of them.
    fn passBatched(self: *Run, li: usize, pieces: []Piece, counts: []const usize) !void {
        const m = self.m;
        var fronts: std.ArrayList(hy4_model.Model.Front) = .empty;
        defer {
            for (fronts.items) |f| f.deinit();
            fronts.deinit(self.a);
        }
        const first = try self.a.alloc(usize, pieces.len);
        defer self.a.free(first);
        var rows: usize = 0;
        var k: usize = 0;
        for (counts) |n| {
            const window = pieces[k .. k + n];
            var window_rows: usize = 0;
            for (window) |p| window_rows += p.t;
            if (hy4_config.flushBeforeWindow(rows, window_rows)) try self.finishFfn(li, pieces, &fronts, first, &rows);
            for (window, k..) |*p, i| {
                try fronts.ensureUnusedCapacity(self.a, 1);
                fronts.appendAssumeCapacity(try m.layerFront(li, p.hs, p.rows, @intCast(p.t), @intCast(p.p0 + p.t), @intCast(p.p0)));
                first[fronts.items.len - 1] = i;
            }
            rows += window_rows;
            m.releaseLayer(li);
            k += n;
            if (rows >= ffn_rows) try self.finishFfn(li, pieces, &fronts, first, &rows);
        }
        if (fronts.items.len > 0) try self.finishFfn(li, pieces, &fronts, first, &rows);
    }

    /// The FFN of the pending fronts together, then each piece's write-back into its streams.
    fn finishFfn(self: *Run, li: usize, pieces: []Piece, fronts: *std.ArrayList(hy4_model.Model.Front), index: []const usize, rows: *usize) !void {
        const m = self.m;
        const n = fronts.items.len;
        const xs = try self.a.alloc(Arr, 2 * n);
        defer self.a.free(xs);
        const fy = xs[n..];
        for (fronts.items, xs[0..n]) |f, *x| x.* = f.x;
        // ffnBatch frees partial outputs on error. Ownership transfers only on success.
        try m.ffnBatch(li, xs[0..n], fy);
        defer for (fy) |a| api.free(a);
        for (fronts.items, fy, index[0..n]) |f, y, i| {
            const next = try m.layerBack(f, y);
            api.free(pieces[i].hs);
            pieces[i].hs = next;
        }
        for (fronts.items) |f| f.deinit();
        fronts.clearRetainingCapacity();
        rows.* = 0;
    }
};

/// The Engram history of a window's later chunk: its earlier ids as the model holds them (`Model.historyId`).
fn historyIds(a: std.mem.Allocator, m: *const hy4_model.Model, ids: []const u32) ![]u32 {
    const out = try a.alloc(u32, ids.len);
    for (ids, out) |id, *d| d.* = m.historyId(id);
    return out;
}

test "capture audit: oversized FFN window scales reservation and fits alone" {
    const t = std.testing;
    const c = try hy4_config.parseText(hy4_config.release_config);
    const rows = ffn_rows + 1;
    const extra = 4 * ((c.hc_mult + 1) * c.dim + 2 * c.top_k * c.moe_inter);
    try t.expectEqual(ffnBatchBytes(&c, ffn_rows) + extra, ffnBatchBytes(&c, rows));
    const budget = reserveBytes(&c, rows, 0) + carriedPerWindow(&c, rows);
    try t.expectEqual(1, try batchWindows(&c, budget, 0, rows, 0));
    try checkBatch(&c, budget, 0, rows, 0, 1);
    try @import("../test_expect.zig").expectError(error.Hy4CaptureBudgetTooSmall, batchWindows(&c, budget - 1, 0, rows, 0));
    try t.expectEqual(0, diskBytes(&c, 0, 0, 2, 4, false));
}

test "hy4 layer_major: V3-26 floorBudget returns error.Overflow on addition overflow" {
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const c = try hy4_config.parseText(hy4_config.release_config);

    // resident + BOUNCE_BYTES overflows even when per_expert == 0.
    try expectError(error.Overflow, floorBudget(&c, std.math.maxInt(u64), 0));

    // Each individual mul fits in u64, but their sum overflows u64.
    const per_expert: u64 = std.math.maxInt(u64) / @as(u64, c.experts);
    try expectError(error.Overflow, floorBudget(&c, 0, per_expert));

    // Normal call still returns exact sum.
    const moe_layers: u64 = c.layers - c.dense_layers;
    const want = 1000 + @as(u64, c.experts) * 64 + @as(u64, c.top_k) * 64 + 2 * moe_layers * 64 + expert_plan.BOUNCE_BYTES;
    try t.expectEqual(want, try floorBudget(&c, 1000, 64));
}
