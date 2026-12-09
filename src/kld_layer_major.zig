//! Shared layer-major KLD calibration capture scaffolding used across `hy4flash/hy4_layer_major.zig`,
//! `step5/step5_layer_major.zig`, `dsv41/kld_capture.zig`, and `glm5/glm5_kld_capture.zig`:
//! - Capture mode tags (`ModeWith`), manifest builder (`Manifest`), budget sizing (`batchWindows`, `checkBatch`),
//!   disk space pre-check (`checkDiskSpace`), and prompt encoding/validation (`encodePrompts`).
//! - Exact BF16-from-F32 SIMD packing (`packExactBf16FromF32Le`), double-buffered GPU Gram accumulation
//!   (`accumulateGram`), head-row and route writers, folder sum submission (`submitLayerSums`), and
//!   append-only calibration file management (`CalibFiles`) with macOS `F.FULLFSYNC` durability (`calib.fullSync`).
//! - Window fixture writing (`writeWindowFixture`), exact `#767` resume entropy restoration (`restoredEntropy`,
//!   `restoredPromptRecord` with `error.OutOfMemory` propagation and non-finite/negative rejection),
//!   batch commit/progress loop (`capturePromptsLoop`), and atomic baseline/sums finalization (`finalizeCalibRun`).
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const kld = @import("kld.zig");
const fixture_mod = @import("kld_fixture.zig");
const util = @import("kld_capture_util.zig");
const calib = @import("kld_calib.zig");
const expert_metrics = @import("expert_stream/metrics.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const Arr = mlx.mlx_array;

pub const head_rows_file = "head-in.f32";

/// Extra outputs beyond standard fixture + calib, parameterized by the architecture's lean-without-head-rows error.
pub fn ModeWith(comptime lean_err: anyerror) type {
    return struct {
        head_rows: bool = false,
        lean: bool = false,

        /// Manifest mode tag that resume must match; null for default capture.
        pub fn tag(self: @This()) ?[]const u8 {
            if (!self.head_rows) return null;
            return if (self.lean) "head-rows-lean" else "head-rows";
        }

        /// A lean run writes only head rows, so lean without head rows is refused by name.
        pub fn check(self: @This()) !@This() {
            if (self.lean and !self.head_rows) return lean_err;
            return self;
        }
    };
}

pub const Manifest = struct {
    schema: []const u8,
    model: []const u8,
    config_sha256: []const u8,
    index_sha256: []const u8,
    tokenizer_sha256: []const u8,
    shard_stat_sha256: []const u8,
    prompts: []const u8,
    inputs_sha256: []const u8,
    prompt_count: usize,
    chunk: usize,
    top_k: u32,
    label: []const u8,
    engine_sha256: []const u8,
    /// Absent for default capture so earlier runs' manifests still match; a resume in another mode is refused.
    mode: ?[]const u8 = null,
};

pub fn buildManifest(
    a: std.mem.Allocator,
    io: std.Io,
    schema: []const u8,
    opts: kld.Options,
    prompts: []const fixture_mod.Prompt,
    inputs: []const []u32,
    chunk: usize,
    mode_tag: ?[]const u8,
    config_sha: *const [64]u8,
    stat_sha: *const [64]u8,
) ![]u8 {
    const index_sha = try util.metadataHash(a, io, opts.model_dir, "model.safetensors.index.json");
    const tokenizer_sha = try util.metadataHash(a, io, opts.model_dir, "tokenizer.json");
    const inputs_sha = util.inputsSha(prompts, inputs);
    const engine_sha = try util.engineSha(a, io);
    return std.json.Stringify.valueAlloc(a, Manifest{
        .schema = schema,
        .model = opts.model_dir,
        .config_sha256 = config_sha,
        .index_sha256 = &index_sha,
        .tokenizer_sha256 = &tokenizer_sha,
        .shard_stat_sha256 = stat_sha,
        .prompts = opts.prompts,
        .inputs_sha256 = &inputs_sha,
        .prompt_count = prompts.len,
        .chunk = chunk,
        .top_k = opts.top_k,
        .label = opts.label,
        .engine_sha256 = &engine_sha,
        .mode = mode_tag,
    }, .{ .whitespace = .indent_2, .emit_null_optional_fields = false });
}

// ── budget & disk guards ─────────────────────────────────────────────────────────────────────────

pub fn batchWindows(budget: u64, floor: u64, reserve: u64, carried: u64, cap: u32, comptime too_small_err: anyerror) !u32 {
    if (budget <= floor or budget - floor <= reserve) return too_small_err;
    const fits = (budget - floor - reserve) / carried;
    if (fits == 0) return too_small_err;
    return @intCast(@min(fits, cap));
}

pub fn checkBatch(budget: u64, floor: u64, reserve: u64, carried: u64, rows: u64, w: u32, comptime exceeded_err: anyerror) !void {
    const need = floor +| reserve +| @as(u64, w) *| carried;
    if (need > budget) {
        @import("log.zig").err("[kld] layer-major: --batch-windows {d} of {d}-token windows needs {d:.2} GB, the budget gives {d:.2}\n", .{
            w,
            rows,
            @as(f64, @floatFromInt(need)) / 1e9,
            @as(f64, @floatFromInt(budget)) / 1e9,
        });
        return exceeded_err;
    }
}

pub fn checkDiskSpace(path: []const u8, needed: u64, comptime disk_err: anyerror) !void {
    if (@import("disk_placement.zig").volumeSpace(path)) |space| if (space.free < needed + (16 << 30)) {
        @import("log.zig").err("[kld] layer-major: {d} GB still to write, {d} GB free (16 GiB margin)\n", .{
            needed / 1_000_000_000,
            space.free / 1_000_000_000,
        });
        return disk_err;
    };
}

// ── prompt loading & encoding ────────────────────────────────────────────────────────────────────

pub fn encodePrompts(
    a: std.mem.Allocator,
    prompts: []const fixture_mod.Prompt,
    tok: ?*const tokenizer_mod.Tokenizer,
    vocab: usize,
    max_pos: usize,
    comptime invalid_prompt_err: anyerror,
    comptime context_exceeded_err: anyerror,
    comptime needs_ids_err: anyerror,
) ![][]u32 {
    const inputs = try a.alloc([]u32, prompts.len);
    errdefer a.free(inputs);
    var encoded: usize = 0;
    errdefer for (inputs[0..encoded]) |ids| a.free(ids);
    for (prompts, inputs) |p, *ids| {
        ids.* = if (p.ids) |given|
            try a.dupe(u32, given)
        else if (tok) |tk|
            try tk.encodeRequest(a, p.text)
        else
            return needs_ids_err;
        encoded += 1;
        if (ids.len == 0) return error.EmptyPrompt;
        for (ids.*) |id| if (id >= vocab) return invalid_prompt_err;
        if (ids.len > max_pos) return context_exceeded_err;
    }
    return inputs;
}

pub fn freeInputs(a: std.mem.Allocator, inputs: [][]u32) void {
    for (inputs) |ids| a.free(ids);
    a.free(inputs);
}

// ── GPU Gram accumulation, BF16 packing, head rows, routes, and folder submit ────────────────────

/// Extracts exact BF16 top-16 bits from little-endian F32 bytes, 8 lanes at a time.
/// Refuses any element with non-zero low-16 bits (`error.NotExactBf16`) instead of silently rounding.
pub fn packExactBf16FromF32Le(raw: []const u8, halves: []u16) error{NotExactBf16}!void {
    std.debug.assert(raw.len >= halves.len * 4);
    var i: usize = 0;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const V8u32 = @Vector(8, u32);
        const V8u16 = @Vector(8, u16);
        const lo_mask: V8u32 = @splat(0xffff);
        const shift16: @Vector(8, u5) = @splat(16);
        while (i + 8 <= halves.len) : (i += 8) {
            const bytes: @Vector(32, u8) = raw[i * 4 ..][0..32].*;
            const bits: V8u32 = @bitCast(bytes);
            if (@reduce(.Or, bits & lo_mask) != 0) return error.NotExactBf16;
            halves[i..][0..8].* = @as(V8u16, @intCast(bits >> shift16));
        }
    }
    while (i < halves.len) : (i += 1) {
        const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        if (bits & 0xffff != 0) return error.NotExactBf16;
        halves[i] = @intCast(bits >> 16);
    }
}

/// Adds `x^T x` over the rows of `x` `[..., expected_width]` into `acc` in F32 with double-buffered `async_eval`.
pub fn accumulateGram(
    s: mlx.mlx_stream,
    acc: *Arr,
    rows_acc: *u64,
    x: Arr,
    expected_width: u64,
    comptime width_err: anyerror,
) !void {
    const shape = mlx.getShape(x);
    const in: usize = @intCast(shape[shape.len - 1]);
    if (in != expected_width) return width_err;
    const rows = mlx.mlx_array_size(x) / in;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, flat, .float32, s));
    var xt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xt);
    try mlx.check(mlx.mlx_transpose(&xt, xf, s));
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_matmul(&g, xt, xf, s));
    var total = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(total);
    if (acc.ctx != null)
        try mlx.check(mlx.mlx_add(&total, acc.*, g, s))
    else
        try mlx.check(mlx.mlx_array_set(&total, g));
    // Wait on the previous sum so at most two Grams stay in flight while the forward keeps running.
    if (acc.ctx != null) try mlx.check(mlx.mlx_array_eval(acc.*));
    const pending = mlx.mlx_vector_array_new_value(total);
    defer _ = mlx.mlx_vector_array_free(pending);
    try mlx.check(mlx.mlx_async_eval(pending));
    if (acc.ctx != null) _ = mlx.mlx_array_free(acc.*);
    acc.* = total;
    rows_acc.* += rows;
}

/// Appends `[T, hidden]` F32 head-input rows to `fd`; when `allow_bf16` is true, widens BF16 losslessly to F32.
pub fn writeHeadRowsF32(
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    fd: std.c.fd_t,
    x: Arr,
    hidden: usize,
    allow_bf16: bool,
    comptime dtype_err: anyerror,
    comptime width_err: anyerror,
) !void {
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .float32 and (!allow_bf16 or dt != .bfloat16)) return dtype_err;
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    const src = if (dt == .float32) x else blk: {
        try mlx.check(mlx.mlx_astype(&wide, x, .float32, s));
        break :blk wide;
    };
    const bytes = try calib.hostBytes(a, s, src);
    defer a.free(bytes);
    if (bytes.len % (hidden * 4) != 0) return width_err;
    try calib.writeAll(fd, bytes);
}

/// Appends a MoE layer's top-k expert ids (`u16`) and F32 router weights (`f32`) to their append-only fds.
pub fn writeRoutes(
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    ids_fd: std.c.fd_t,
    weights_fd: std.c.fd_t,
    picks: []const u32,
    weights: Arr,
    num_experts: usize,
    top_k: usize,
    comptime width_err: anyerror,
) !void {
    if (picks.len % top_k != 0) return width_err;
    const packed_ids = try a.alloc(u16, picks.len);
    defer a.free(packed_ids);
    for (picks, packed_ids) |p, *o| {
        if (p >= num_experts) return error.ExpertOutOfRange;
        o.* = @intCast(p);
    }
    try calib.writeAll(ids_fd, std.mem.sliceAsBytes(packed_ids));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_astype(&wf, weights, .float32, s));
    const w = try calib.hostBytes(a, s, wf);
    defer a.free(w);
    if (w.len != picks.len * 4) return width_err;
    try calib.writeAll(weights_fd, w);
}

/// Drains a layer's (or head's when `layer == null`) accumulated Gram sums, resets `acc`/`rows`, and submits to `folder`.
pub fn submitLayerSums(
    comptime Kind: type,
    a: std.mem.Allocator,
    folder: *calib.Folder,
    acc: *[std.enums.values(Kind).len]Arr,
    rows: *[std.enums.values(Kind).len]u64,
    layer: ?usize,
    from: usize,
    to: usize,
) !void {
    var entries: std.ArrayList(calib.Entry) = .empty;
    errdefer {
        for (entries.items) |*e| e.deinit(a);
        entries.deinit(a);
    }
    for (std.enums.values(Kind)) |kind| {
        const k = @backingInt(kind);
        const x = acc[k];
        if (x.ctx == null) continue;
        try mlx.check(mlx.mlx_array_eval(x));
        const n = mlx.mlx_array_size(x);
        const src = mlx.mlx_array_data_float32(x) orelse return error.MlxArrayDataNull;
        const data = try a.dupe(f32, src[0..n]);
        errdefer a.free(data);
        const shape = try a.alloc(usize, mlx.mlx_array_ndim(x));
        errdefer a.free(shape);
        for (shape, mlx.getShape(x)) |*o, d| o.* = @intCast(d);
        const name = if (layer) |li|
            try std.fmt.allocPrint(a, "layers.{d}.{s}", .{ li, @tagName(kind) })
        else
            try a.dupe(u8, "head_in");
        errdefer a.free(name);
        try entries.append(a, .{ .name = name, .shape = shape, .data = data, .rows = rows[k] });
    }
    resetSums(Kind, acc, rows);
    try folder.submit(.{ .layer = layer, .from = from, .to = to, .entries = try entries.toOwnedSlice(a) });
}

pub fn resetSums(comptime Kind: type, acc: *[std.enums.values(Kind).len]Arr, rows: *[std.enums.values(Kind).len]u64) void {
    for (acc) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = .{ .ctx = null };
    }
    rows.* = @splat(0);
}

// ── append-only MoE + head calibration files with F.FULLFSYNC ────────────────────────────────────

/// Append-only calibration file descriptors (`mlp-in-LL`, `route-LL`, `route-w-LL` per MoE layer + optional `head-in.f32`).
/// Uses `calib.fullSync` (`F.FULLFSYNC` on macOS non-test) across every unified layer-major capture.
pub const CalibFiles = struct {
    a: std.mem.Allocator,
    lean: bool,
    bf16: bool,
    /// Per decoder layer index -> MoE slot index (`-1` on dense layers or when lean).
    moe_slot: []i32,
    /// 3 fds per active MoE layer (`mlp-in`, `route`, `route-w`); empty when lean.
    fds: []std.c.fd_t,
    head_fd: std.c.fd_t = -1,

    pub fn open(
        a: std.mem.Allocator,
        dir: []const u8,
        num_layers: usize,
        ctx: anytype,
        comptime isMoeFn: fn (@TypeOf(ctx), usize) bool,
        bf16: bool,
        head_rows: bool,
        lean: bool,
    ) !CalibFiles {
        const moe_slot = try a.alloc(i32, num_layers);
        errdefer a.free(moe_slot);
        @memset(moe_slot, -1);
        var moe_count: usize = 0;
        if (!lean) {
            for (0..num_layers) |l| {
                if (isMoeFn(ctx, l)) {
                    moe_slot[l] = @intCast(moe_count);
                    moe_count += 1;
                }
            }
        }
        const fds = try a.alloc(std.c.fd_t, 3 * moe_count);
        errdefer a.free(fds);
        @memset(fds, -1);
        errdefer for (fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        var name: [48]u8 = undefined;
        const ext = if (bf16) "bf16" else "f32";
        if (!lean) {
            for (0..num_layers) |l| {
                const slot = moe_slot[l];
                if (slot < 0) continue;
                const i: usize = @intCast(slot);
                fds[3 * i] = try calib.openAppend(dir, try std.fmt.bufPrint(&name, "mlp-in-{d:0>2}.{s}", .{ l, ext }));
                fds[3 * i + 1] = try calib.openAppend(dir, try std.fmt.bufPrint(&name, "route-{d:0>2}.u16", .{l}));
                fds[3 * i + 2] = try calib.openAppend(dir, try std.fmt.bufPrint(&name, "route-w-{d:0>2}.f32", .{l}));
            }
        }
        const head_fd = if (head_rows) try calib.openAppend(dir, head_rows_file) else -1;
        return .{ .a = a, .lean = lean, .bf16 = bf16, .moe_slot = moe_slot, .fds = fds, .head_fd = head_fd };
    }

    pub fn close(self: *CalibFiles) void {
        for (self.fds) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        if (self.head_fd >= 0) _ = std.c.close(self.head_fd);
        self.a.free(self.fds);
        self.a.free(self.moe_slot);
    }

    pub fn fileOf(self: *const CalibFiles, layer: usize, which: usize, comptime order_err: anyerror) !std.c.fd_t {
        if (layer >= self.moe_slot.len) return order_err;
        const slot = self.moe_slot[layer];
        if (slot < 0) return order_err;
        return self.fds[3 * @as(usize, @intCast(slot)) + which];
    }

    pub fn itemsize(self: *const CalibFiles) u64 {
        return if (self.bf16) 2 else 4;
    }

    pub fn headRowBytes(self: *const CalibFiles, head_dim: u64) u64 {
        return if (self.head_fd >= 0) head_dim * 4 else 0;
    }

    pub fn truncate(self: *const CalibFiles, tokens: u64, mlp_dim: u64, top_k: u64, head_dim: u64) !void {
        if (self.head_fd >= 0) try calib.truncateFd(self.head_fd, tokens * self.headRowBytes(head_dim));
        for (0..self.fds.len / 3) |i| {
            try calib.truncateFd(self.fds[3 * i], tokens * mlp_dim * self.itemsize());
            try calib.truncateFd(self.fds[3 * i + 1], tokens * top_k * 2);
            try calib.truncateFd(self.fds[3 * i + 2], tokens * top_k * 4);
        }
    }

    /// Flushes every append-only calibration file to stable storage via `calib.fullSync` (`F.FULLFSYNC`).
    pub fn sync(self: *const CalibFiles) !void {
        for (self.fds) |f| try calib.fullSync(f);
        if (self.head_fd >= 0) try calib.fullSync(self.head_fd);
    }
};

// ── window fixture writing & exact #767 resume entropy restoration ───────────────────────────────

pub const WindowResult = struct {
    record: ?fixture_mod.PromptRecord = null,
    chosen: u32 = 0,
    logits_sha256: [64]u8 = undefined,
};

pub const BatchStats = struct {
    fill_bytes: u64,
    fill_ns: u64,
    wall_ns: u64,
    pin_ns: u64,
    extra_ns: u64,
};

/// Writes one window's standard fixture row from its logits `[1, vocab]` and returns its verified hash/choice.
pub fn writeWindowFixture(
    a: std.mem.Allocator,
    io: std.Io,
    s: mlx.mlx_stream,
    staging: []const u8,
    w: usize,
    prompt: fixture_mod.Prompt,
    input_ids: []const u32,
    logits: Arr,
    row: []f32,
    comptime invalid_logits_err: anyerror,
    comptime nonfinite_logits_err: anyerror,
    comptime zero_norm_err: ?anyerror,
) !WindowResult {
    if (mlx.mlx_array_size(logits) != row.len) return invalid_logits_err;
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, logits, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    @memcpy(row, (mlx.mlx_array_data_float32(wide) orelse return error.MlxArrayDataNull)[0..row.len]);
    const scan = util.rowScan(row);
    if (!scan.finite) return nonfinite_logits_err;
    if (comptime zero_norm_err) |zerr| if (!scan.nonzero) return zerr;
    const chosen = scan.chosen;
    var writer = try fixture_mod.PromptWriter.begin(a, io, staging, w, prompt.id);
    defer writer.deinit();
    try writer.appendRow(row, chosen);
    const record = try writer.finish(prompt.text, prompt.text, input_ids, &[_]u32{chosen});
    return .{ .record = record, .chosen = chosen, .logits_sha256 = util.shaHex(std.mem.sliceAsBytes(row)) };
}

/// Restores a committed window's exact Shannon entropy on resume (#767):
/// - Directly from `entropy_bits` when recorded (rejecting negative/non-finite bits with `log_corrupt_err`).
/// - Otherwise from its verified `logits.f32` (propagating `error.OutOfMemory` and rejecting empty row,
///   out-of-range `chosen`, or corrupt/truncated/missing/non-finite logits with `window_changed_err`).
pub fn restoredEntropy(
    a: std.mem.Allocator,
    io: std.Io,
    staging: []const u8,
    dir: []const u8,
    chosen: u32,
    entropy_bits: ?u64,
    row: []f32,
    comptime log_corrupt_err: anyerror,
    comptime window_changed_err: anyerror,
) !f64 {
    if (entropy_bits) |bits| {
        const ent: f64 = @bitCast(bits);
        if (!std.math.isFinite(ent) or ent < 0) return log_corrupt_err;
        return ent;
    }
    const path = try std.fmt.allocPrint(a, "{s}/{s}/logits.f32", .{ staging, dir });
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |err|
        return if (err == error.OutOfMemory) err else window_changed_err;
    defer a.free(bytes);
    if (bytes.len != std.mem.sliceAsBytes(row).len or chosen >= row.len) return window_changed_err;
    @memcpy(std.mem.sliceAsBytes(row), bytes);
    const ent = fixture_mod.rowNllAndEntropy(row, chosen).entropy;
    if (!std.math.isFinite(ent) or ent < 0) return window_changed_err;
    return ent;
}

/// Rebuilds a committed `PromptRecord` on resume with its exact `entropy_mean` (#767).
pub fn restoredPromptRecord(
    a: std.mem.Allocator,
    io: std.Io,
    staging: []const u8,
    r: calib.WindowRecord,
    row: []f32,
    comptime log_corrupt_err: anyerror,
    comptime window_changed_err: anyerror,
) !fixture_mod.PromptRecord {
    const nll: f64 = @bitCast(r.nll_bits);
    const ent = try restoredEntropy(a, io, staging, r.dir, r.chosen, r.entropy_bits, row, log_corrupt_err, window_changed_err);
    const id = try a.dupe(u8, r.id);
    errdefer a.free(id);
    const dir = try a.dupe(u8, r.dir);
    errdefer a.free(dir);
    return .{
        .id = id,
        .dir = dir,
        .prompt_tokens = r.tokens,
        .generated_tokens = 1,
        .strict_nll_mean = nll,
        .strict_perplexity = @exp(nll),
        .entropy_mean = ent,
    };
}

/// Syncs a committed window's three fixture files (`logits.f32`, `prompt_tokens.txt`, `generated_tokens.txt`)
/// with `F.FULLFSYNC` (non-test) before appending its `windows.jsonl` record.
pub fn syncWindowFixtureFiles(a: std.mem.Allocator, staging: []const u8, dir: []const u8) !void {
    for ([_][]const u8{ "logits.f32", "prompt_tokens.txt", "generated_tokens.txt" }) |leaf| {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ staging, dir, leaf }, 0);
        defer a.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.LayerMajorSyncFailed;
        defer _ = std.c.close(fd);
        try calib.fullSyncLog(fd);
    }
}

// ── shared batch capture loop & finalization (Hy4 & Step-5) ──────────────────────────────────────

/// Runs every uncommitted window in `batch`-sized batches, draining folder sums, syncing calibration and fixture
/// files with `F.FULLFSYNC`, committing `windows.jsonl`, updating `progress.json`, and logging batch throughput.
pub fn capturePromptsLoop(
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
        records.appendAssumeCapacity(try restoredPromptRecord(a, io, ledger.staging, r, row, error.CalibLogCorrupt, error.CalibWindowChanged));
    }
    try runner.truncateCapture(ledger.committed_tokens);
    try ledger.truncateTokens();
    var next = ledger.records.len;
    ledger.dropStale(next);
    var remaining: u64 = 0;
    for (inputs[next..]) |ids| remaining += ids.len;
    const needed = runner.diskBytesRemaining(remaining, prompts.len - next);
    try checkDiskSpace(ledger.calib, needed, disk_err);

    const run_clock = expert_metrics.Clock.init();
    var run_tokens: u64 = 0;
    const results = try a.alloc(WindowResult, batch);
    defer a.free(results);
    var lines: std.ArrayList(calib.WindowRecord) = .empty;
    defer lines.deinit(a);

    while (next < prompts.len) {
        try util.waitWhilePaused(a, io, pause_file, next, out);
        const end = @min(prompts.len, next + batch);
        const batch_results = results[0 .. end - next];
        @memset(batch_results, .{});
        defer for (batch_results) |r| if (r.record) |rec| rec.deinit(a);
        const stats: BatchStats = try runner.runBatch(next, end, batch_results);
        try folder.drain();
        try runner.syncCapture();
        lines.clearRetainingCapacity();
        var offset = ledger.committed_tokens;
        var tokens: u64 = 0;
        const ids_shas = try a.alloc([64]u8, end - next);
        defer a.free(ids_shas);
        for (batch_results, next.., ids_shas) |*res, i, *ids_sha| {
            const record = res.record orelse return row_count_err;
            try syncWindowFixtureFiles(a, ledger.staging, record.dir);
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

/// Completes a staged layer-major calibration capture: drops stale files, writes `baseline.json`, verifies the
/// source checkpoint didn't mutate mid-run, finalizes trunk sums, writes `layout.json` and `progress.json`,
/// and atomically publishes `<out>.partial` -> `<out>`.
pub fn finalizeCalibRun(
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
    try cwd.renamePreserve(staging, cwd, opts.out_dir, io);
    out.print("[kld] layer-major {s} captured {d} windows into {s}\n", .{ arch_label, records.len, opts.out_dir });
}
