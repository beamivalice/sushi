//! Pure-host, MLX-free `BiasController` shared across `expert_stream.Engine`
//! (DSv4.1, Qwen 4, Hy4.1 Flash) and `mistral5_stream.StreamEngine` (Mistral 5).
//!
//! Unifies per-layer `bias_auto` v4 calibration, `Adaptive` target-mean walking
//! strictly within `[verylow, high]`, `SUSHI_BIAS_PROFILE` lock semantics, warmup
//! suppression, and transactional OOM-safe live reconfiguration.
const std = @import("std");
const math = @import("math.zig");
const preset = @import("preset.zig");
const bias_auto = @import("bias_auto.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const RouterScoreKind = math.RouterScoreKind;
pub const CacheBiasScale = preset.CacheBiasScale;
pub const Calibrator = bias_auto.Calibrator;
pub const Adaptive = bias_auto.Adaptive;

/// Maximum finite per-layer override accepted from `SUSHI_BIAS_PROFILE`.
pub const max_env_bias: f32 = 10.0;
/// Maximum decode batch width whose hit rates feed `Adaptive` (wide prefill chunks are ignored).
/// Matches `DECODE_ROWS_MAX` (`src/trellis/sources/policy.zig`) and `decode_bias_max_rows` (`mistral5_stream.zig`).
pub const decode_max_rows: usize = 16;

pub const InitOptions = struct {
    layers: usize,
    experts: usize,
    score_kind: RouterScoreKind,
    scale: CacheBiasScale = CacheBiasScale.unified,
    target_delta: f32 = 0.0,
    label: ?[]const u8 = null,
    auto_calibrate: bool = false,
    adaptive: bool = false,
    auto_key: u64 = 0,
    /// Set false when the cache is fully resident or `pick_tolerance > 0`.
    allow_auto: bool = true,
    /// Set false under tensor parallelism (per-rank hit rates diverge).
    allow_adaptive: bool = true,
    /// Set false in unit tests to isolate from ambient `SUSHI_BIAS_PROFILE`.
    load_env_profile: bool = true,
    /// Set false in unit tests to isolate from `$HOME/.sushi/cache/bias-auto/`.
    use_disk_cache: bool = true,
};

pub const ReconfigureOptions = struct {
    target_delta: f32,
    label: ?[]const u8 = null,
    auto_calibrate: bool = false,
    adaptive: bool = false,
    allow_auto: bool = true,
    allow_adaptive: bool = true,
    use_disk_cache: bool = true,
};

pub const BiasController = struct {
    allocator: std.mem.Allocator,
    layers: usize,
    experts: usize,
    score_kind: RouterScoreKind,
    scale: CacheBiasScale = CacheBiasScale.unified,
    target_delta: f32 = 0.0,
    label: ?[]const u8 = null,
    per_layer: ?[]f32 = null,
    ratios: ?[]f32 = null,
    calibrator: ?*Calibrator = null,
    adaptive: ?Adaptive = null,
    auto_key: u64 = 0,
    auto_tick: u64 = 0,
    env_profile_locked: bool = false,
    warming: bool = false,
    engaged_logged: bool = false,
    /// Shifts of the layer's delta for the rows of the verify pass about to run (`armRows`); none armed: every row takes it as it is.
    row_shift: [decode_max_rows]f32 = @splat(0.0),
    rows_armed: usize = 0,

    pub fn init(allocator: std.mem.Allocator, opts: InitOptions) BiasController {
        const target = sanitizeDelta(opts.target_delta);
        var self = BiasController{
            .allocator = allocator,
            .layers = opts.layers,
            .experts = opts.experts,
            .score_kind = opts.score_kind,
            .scale = opts.scale,
            .target_delta = target,
            .label = opts.label,
            .auto_key = opts.auto_key,
        };
        if (opts.load_env_profile) {
            if (parseEnvProfileFromEnv(allocator)) |env_prof| {
                self.per_layer = env_prof;
                self.env_profile_locked = true;
                return self;
            }
        }
        const can_auto = opts.auto_calibrate and opts.allow_auto and target > 0.0 and opts.layers > 0 and opts.experts >= 2;
        if (!can_auto) return self;

        if (opts.adaptive and opts.allow_adaptive) {
            self.adaptive = Adaptive.initForScale(opts.scale);
            self.target_delta = self.adaptive.?.target;
        }
        if (opts.use_disk_cache and opts.auto_key != 0) {
            if (bias_auto.loadProfileV4(allocator, opts.auto_key, opts.layers, opts.experts, opts.score_kind)) |ratios| {
                if (bias_auto.scaleProfile(allocator, ratios, self.target_delta)) |scaled| {
                    self.ratios = ratios;
                    self.per_layer = scaled;
                    return self;
                } else |_| {
                    allocator.free(ratios);
                }
            }
        }
        self.calibrator = Calibrator.init(allocator, opts.layers, opts.experts) catch null;
        return self;
    }

    pub fn deinit(self: *BiasController) void {
        if (self.per_layer) |pl| {
            self.allocator.free(pl);
            self.per_layer = null;
        }
        if (self.ratios) |r| {
            self.allocator.free(r);
            self.ratios = null;
        }
        if (self.calibrator) |cal| {
            cal.deinit();
            self.calibrator = null;
        }
        self.adaptive = null;
    }

    /// Effective dimensionless tolerance `delta` for `layer` (`0` when bias is off).
    pub fn layerDelta(self: *const BiasController, layer: usize) f32 {
        if (self.env_profile_locked) {
            if (self.per_layer) |pl| {
                if (layer < pl.len) return pl[layer];
            }
            return self.target_delta;
        }
        if (!(self.target_delta > 0.0)) return 0.0;
        if (self.per_layer) |pl| {
            if (layer < pl.len) return pl[layer];
        }
        return self.target_delta;
    }

    /// Appends one request's `rows` to the coming verify pass. `p[r]` is the drafter's chance that its draft of the token row
    /// `r` predicts is accepted once those before it are; a row past `p`, or at NaN, has no draft to judge by.
    pub fn armRows(self: *BiasController, rows: usize, p: []const f32) void {
        var reach: f32 = 1.0;
        for (0..rows) |r| {
            const known: ?f32 = if (r < p.len and p[r] >= 0.0) @min(p[r], 1.0) else null;
            if (self.rows_armed < decode_max_rows) self.row_shift[self.rows_armed] = math.rowShift(known, reach);
            self.rows_armed += 1;
            reach *= known orelse 1.0;
        }
    }

    pub fn disarmRows(self: *BiasController) void {
        self.rows_armed = 0;
    }

    /// Whether a pass of `rows` rows is the armed one: a pass of another width is not theirs.
    pub fn armedFor(self: *const BiasController, rows: usize) bool {
        return rows == self.rows_armed and rows <= decode_max_rows;
    }

    /// Each row's delta in a pass of `out.len` rows over a layer at `delta`. A shift takes a delta to 0, which picks
    /// exactly, or up to the preset ceiling at most.
    pub fn rowDeltas(self: *const BiasController, delta: f32, out: []f32) void {
        @memset(out, delta);
        if (!self.armedFor(out.len)) return;
        for (out, self.row_shift[0..out.len]) |*o, shift| o.* = std.math.clamp(delta + shift, 0.0, @max(delta, self.scale.max));
    }

    pub fn isEnvLocked(self: *const BiasController) bool {
        return self.env_profile_locked;
    }

    /// Whether `layer` should sample decode-width router scores on this step.
    /// Suppressed during warmup, when the layer's cache is resident/full, or after stall timeout.
    pub fn shouldSample(self: *BiasController, layer: usize, layer_is_full: bool) bool {
        if (self.warming or layer_is_full or self.env_profile_locked) return false;
        const cal = self.calibrator orelse return false;
        if (self.per_layer != null or cal.complete()) return false;
        if (layer >= cal.layers or cal.counts[layer] >= bias_auto.samples_per_layer) return false;
        self.auto_tick +%= 1;
        if (self.auto_tick > bias_auto.stallLimit(cal.layers)) {
            cal.deinit();
            self.calibrator = null;
            return false;
        }
        return cal.shouldSample(layer);
    }

    /// Records decode-width critical-delta gaps into the active calibrator.
    pub fn recordSamples(
        self: *BiasController,
        layer: usize,
        scores: []const f32,
        bias: ?[]const f32,
        b0: f32,
        experts: usize,
    ) void {
        if (self.warming or self.env_profile_locked or self.per_layer != null) return;
        const cal = self.calibrator orelse return;
        cal.addDeltaGaps(layer, scores, bias, b0, experts, self.score_kind);
    }

    /// Finalizes calibration once every routed layer is full, applying per-layer scaled deltas
    /// and optionally saving the v4 normalized ratios to disk. Returns true when newly applied.
    pub fn tryApplyCalibrated(self: *BiasController, save_to_disk: bool) bool {
        const cal = self.calibrator orelse return false;
        if (self.per_layer != null or !cal.complete()) return false;
        defer {
            cal.deinit();
            self.calibrator = null;
        }
        const ratios = (cal.buildRatios() catch null) orelse return false;
        const scaled = bias_auto.scaleProfile(self.allocator, ratios, self.target_delta) catch {
            self.allocator.free(ratios);
            return false;
        };
        if (self.ratios) |old| self.allocator.free(old);
        self.ratios = ratios;
        self.per_layer = scaled;
        if (save_to_disk and self.auto_key != 0) {
            bias_auto.saveProfileV4(ratios, cal.layers, cal.experts, self.score_kind, self.auto_key);
        }
        return true;
    }

    /// Feeds one decode-width forward's hit statistics into `Adaptive`.
    /// Suppressed during warmup, env lock, or wide prefill chunks (`rows == 0 or rows > decode_max_rows`).
    /// Returns the new target delta when an adjustment fires and rescales `per_layer` in place.
    pub fn onDecodeForward(self: *BiasController, rows: usize, hits: u64, total: u64) ?f32 {
        if (self.warming or self.env_profile_locked or rows == 0 or rows > decode_max_rows) return null;
        const ad = &(self.adaptive orelse return null);
        const next = ad.feed(hits, total) orelse return null;
        self.target_delta = next;
        if (self.ratios) |ratios| {
            if (self.per_layer) |pl| {
                if (pl.len == ratios.len) bias_auto.scaleProfileInto(pl, ratios, next);
            }
        }
        return next;
    }

    /// Suppresses `Adaptive` and gap sampling during synthetic warmup traffic; leaving warmup resets `Adaptive`.
    pub fn setWarmup(self: *BiasController, on: bool) void {
        self.warming = on;
        if (!on) self.resetAdaptive();
    }

    /// Restores `Adaptive` to its starting target (`scale.medium`) and rescales `per_layer` in place.
    pub fn resetAdaptive(self: *BiasController) void {
        const ad = &(self.adaptive orelse return);
        ad.reset();
        self.target_delta = ad.target;
        if (self.ratios) |ratios| {
            if (self.per_layer) |pl| {
                if (pl.len == ratios.len) bias_auto.scaleProfileInto(pl, ratios, ad.target);
            }
        }
    }

    /// Transactionally updates cache-bias configuration.
    /// Refuses live edits when locked by `SUSHI_BIAS_PROFILE`.
    /// On `error.OutOfMemory`, leaves EVERY field and allocation on `self` completely untouched!
    pub fn reconfigure(self: *BiasController, opts: ReconfigureOptions) error{ EnvProfileLocked, OutOfMemory }!void {
        if (self.env_profile_locked) return error.EnvProfileLocked;

        const raw_delta = sanitizeDelta(opts.target_delta);
        const want_auto = opts.auto_calibrate and opts.allow_auto and raw_delta > 0.0 and self.layers > 0 and self.experts >= 2;
        const want_adaptive = opts.adaptive and opts.allow_adaptive and want_auto;
        const next_adaptive: ?Adaptive = if (want_adaptive) Adaptive.initForScale(self.scale) else null;
        const next_delta: f32 = if (next_adaptive) |ad| ad.target else raw_delta;

        // Phase 1: perform all fallible allocations before mutating any live field on `self`.
        var staged_per_layer: ?[]f32 = null;
        var staged_ratios: ?[]f32 = null;
        var staged_cal: ?*Calibrator = null;
        var reuse_per_layer_in_place = false;
        var detach_per_layer = false;
        var detach_cal = false;

        errdefer {
            if (staged_per_layer) |pl| self.allocator.free(pl);
            if (staged_ratios) |r| self.allocator.free(r);
            if (staged_cal) |cal| cal.deinit();
        }

        if (!want_auto) {
            detach_per_layer = true;
            detach_cal = true;
        } else if (self.ratios) |ratios| {
            if (self.per_layer != null and self.per_layer.?.len == ratios.len) {
                reuse_per_layer_in_place = true;
            } else {
                staged_per_layer = try bias_auto.scaleProfile(self.allocator, ratios, next_delta);
            }
            detach_cal = true;
        } else if (self.calibrator == null) {
            if (opts.use_disk_cache and self.auto_key != 0) {
                if (bias_auto.loadProfileV4(self.allocator, self.auto_key, self.layers, self.experts, self.score_kind)) |ratios| {
                    staged_ratios = ratios;
                    staged_per_layer = try bias_auto.scaleProfile(self.allocator, ratios, next_delta);
                }
            }
            if (staged_ratios == null) {
                staged_cal = Calibrator.init(self.allocator, self.layers, self.experts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidGeometry => null,
                };
            }
        }

        // Phase 2: infallible commit & cleanup of superseded allocations.
        if (reuse_per_layer_in_place) {
            bias_auto.scaleProfileInto(self.per_layer.?, self.ratios.?, next_delta);
        } else if (staged_per_layer) |pl| {
            if (self.per_layer) |old| self.allocator.free(old);
            self.per_layer = pl;
            staged_per_layer = null;
        } else if (detach_per_layer) {
            if (self.per_layer) |old| {
                self.allocator.free(old);
                self.per_layer = null;
            }
        }

        if (staged_ratios) |r| {
            if (self.ratios) |old| self.allocator.free(old);
            self.ratios = r;
            staged_ratios = null;
        }

        if (staged_cal) |cal| {
            if (self.calibrator) |old| old.deinit();
            self.calibrator = cal;
            self.auto_tick = 0;
            staged_cal = null;
        } else if (detach_cal) {
            if (self.calibrator) |old| {
                old.deinit();
                self.calibrator = null;
            }
        }

        self.target_delta = next_delta;
        self.label = opts.label;
        self.adaptive = next_adaptive;
        self.engaged_logged = false;
    }

    fn sanitizeDelta(delta: f32) f32 {
        return if (std.math.isFinite(delta) and delta > 0.0) delta else 0.0;
    }
};

/// Parses a whitespace/comma-separated per-layer `SUSHI_BIAS_PROFILE` payload, validating every
/// entry is finite and strictly inside `(0, max_env_bias]`. Returns `null` if empty or invalid.
pub fn parseEnvProfileBytes(allocator: std.mem.Allocator, raw: []const u8) ?[]f32 {
    var list: std.ArrayList(f32) = .empty;
    defer list.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, raw, " \t\r\n,");
    while (it.next()) |tok| {
        const v = std.fmt.parseFloat(f32, tok) catch continue;
        if (!std.math.isFinite(v) or !(v > 0.0) or v > max_env_bias) return null;
        list.append(allocator, v) catch return null;
    }
    if (list.items.len == 0) return null;
    return list.toOwnedSlice(allocator) catch null;
}

/// Reads and validates `SUSHI_BIAS_PROFILE` from the process environment (bounded to 16 KiB).
pub fn parseEnvProfileFromEnv(allocator: std.mem.Allocator) ?[]f32 {
    const env = std.c.getenv("SUSHI_BIAS_PROFILE") orelse return null;
    const f = std.c.fopen(env, "r") orelse return null;
    defer _ = std.c.fclose(f);
    var buf: [16384]u8 = undefined;
    const n = std.c.fread(&buf, 1, buf.len, f);
    return parseEnvProfileBytes(allocator, buf[0..n]);
}

test "expert_bias.controller: warmup guard suppresses Adaptive and gap sampling, then resets on exit" {
    const t = std.testing;
    var ctrl = BiasController.init(t.allocator, .{
        .layers = 4,
        .experts = 8,
        .score_kind = .positive_score_with_bias,
        .target_delta = CacheBiasScale.unified.medium,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer ctrl.deinit();

    try t.expect(ctrl.calibrator != null);
    try t.expect(ctrl.adaptive != null);
    try t.expectEqual(@as(f32, 0.70), ctrl.layerDelta(0));

    // Warmup suppresses both gap sampling and adaptive EMA feeds.
    ctrl.setWarmup(true);
    for (0..64) |_| {
        try t.expect(!ctrl.shouldSample(0, false));
        try t.expectEqual(@as(?f32, null), ctrl.onDecodeForward(1, 0, 100));
    }
    try t.expectEqual(@as(u64, 0), ctrl.adaptive.?.forwards);
    try t.expectEqual(@as(u64, 0), ctrl.auto_tick);

    // Leaving warmup allows sampling and adaptive updates; boundary width `decode_max_rows` (16) feeds,
    // while wide prefill rows (`decode_max_rows + 1`) are ignored.
    ctrl.setWarmup(false);
    try t.expectEqual(@as(usize, 16), decode_max_rows);
    try t.expectEqual(@as(?f32, null), ctrl.onDecodeForward(decode_max_rows + 1, 0, 100));
    try t.expectEqual(@as(u64, 0), ctrl.adaptive.?.forwards);
    try t.expectEqual(@as(?f32, null), ctrl.onDecodeForward(decode_max_rows, 98, 100));
    try t.expectEqual(@as(u64, 1), ctrl.adaptive.?.forwards);
    ctrl.resetAdaptive();
    try t.expectEqual(@as(u64, 0), ctrl.adaptive.?.forwards);

    // Resident / full layers are not sampled.
    try t.expect(!ctrl.shouldSample(0, true));
    try t.expect(ctrl.shouldSample(0, false));

    // Miss pressure during live decode walks target up, strictly bounded by `high` (1.20).
    for (0..Adaptive.adjust_every) |_| {
        _ = ctrl.onDecodeForward(1, 1, 2);
    }
    try t.expect(ctrl.target_delta > 0.70 and ctrl.target_delta <= 1.20);
    // Re-entering and exiting warmup resets adaptive back to start = medium (0.70).
    ctrl.setWarmup(true);
    ctrl.setWarmup(false);
    try t.expectEqual(@as(f32, 0.70), ctrl.target_delta);
    try t.expectEqual(@as(u64, 0), ctrl.adaptive.?.forwards);
}

test "expert_bias.controller: calibration applies per-layer deltas and adaptive rescales in place" {
    const t = std.testing;
    var ctrl = BiasController.init(t.allocator, .{
        .layers = 2,
        .experts = 4,
        .score_kind = .positive_score_with_bias,
        .target_delta = CacheBiasScale.unified.medium,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer ctrl.deinit();

    const bias = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    for (0..bias_auto.samples_per_layer) |_| {
        ctrl.recordSamples(0, &.{ 1.0, 0.9, 0.2, 0.1 }, &bias, 0.0, 4);
        ctrl.recordSamples(1, &.{ 1.0, 0.3, 0.1, 0.05 }, &bias, 0.0, 4);
    }
    try t.expect(ctrl.tryApplyCalibrated(false));
    try t.expect(ctrl.calibrator == null);
    try t.expect(ctrl.per_layer != null);
    try t.expect(ctrl.layerDelta(0) < ctrl.layerDelta(1));

    const l0_before = ctrl.layerDelta(0);
    for (0..Adaptive.adjust_every) |_| {
        _ = ctrl.onDecodeForward(1, 1, 2);
    }
    try t.expect(ctrl.layerDelta(0) > l0_before);
    try t.expect(ctrl.target_delta <= CacheBiasScale.unified.high);
}

test "expert_bias.controller: transactional reconfigure OOM rollback leaves live state untouched" {
    const t = std.testing;
    // Start in scalar raw mode (0.50), then fail allocation when switching to auto calibration.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var ctrl = BiasController.init(failing.allocator(), .{
        .layers = 4,
        .experts = 8,
        .score_kind = .pre_softmax_logit,
        .target_delta = 0.50,
        .label = "raw",
        .auto_calibrate = false,
        .adaptive = false,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer ctrl.deinit();

    try expectError(error.OutOfMemory, ctrl.reconfigure(.{
        .target_delta = CacheBiasScale.unified.medium,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .use_disk_cache = false,
    }));
    // Every field must remain strictly at the pre-call raw 0.50 state!
    try t.expectEqual(@as(f32, 0.50), ctrl.target_delta);
    try t.expectEqualStrings("raw", ctrl.label.?);
    try t.expect(ctrl.calibrator == null);
    try t.expect(ctrl.per_layer == null);
    try t.expect(ctrl.adaptive == null);

    // Also verify OOM rollback when switching from raw -> auto with cached `ratios` in memory.
    var ctrl2 = BiasController.init(t.allocator, .{
        .layers = 2,
        .experts = 4,
        .score_kind = .pre_softmax_logit,
        .target_delta = 0.40,
        .label = "low",
        .auto_calibrate = false,
        .adaptive = false,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    // Populate cached ratios, then switch allocator to fail on next scaleProfile alloc.
    ctrl2.ratios = try t.allocator.dupe(f32, &.{ 0.6, 1.4 });
    defer {
        ctrl2.allocator = t.allocator;
        ctrl2.deinit();
    }
    var fail2 = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    ctrl2.allocator = fail2.allocator();
    try expectError(error.OutOfMemory, ctrl2.reconfigure(.{
        .target_delta = 1.20,
        .label = "high",
        .auto_calibrate = true,
        .adaptive = false,
        .use_disk_cache = false,
    }));
    try t.expectEqual(@as(f32, 0.40), ctrl2.target_delta);
    try t.expectEqualStrings("low", ctrl2.label.?);
    try t.expect(ctrl2.per_layer == null);
    try t.expect(ctrl2.ratios != null);
}

test "expert_bias.controller: armed rows shift the delta of their own pass only, request by request" {
    const t = std.testing;
    var ctrl = BiasController.init(t.allocator, .{ .layers = 1, .experts = 4, .score_kind = .positive_score_with_bias, .load_env_profile = false });
    var d: [decode_max_rows]f32 = undefined;

    ctrl.armRows(3, &.{ 0.95, 0.2 });
    ctrl.armRows(1, &.{});
    ctrl.rowDeltas(0.4, d[0..4]);
    try t.expect(d[0] > 0.4 and d[1] < 0.4);
    // The last row has no draft, but two drafts must hold before it is kept; the next request starts over.
    try t.expect(d[2] > 0.4);
    try t.expectEqual(@as(f32, 0.4), d[3]);

    ctrl.rowDeltas(1.95, d[0..4]);
    try t.expectEqual(CacheBiasScale.unified.max, d[0]);
    ctrl.rowDeltas(0.01, d[0..4]);
    try t.expectEqual(@as(f32, 0.0), d[1]);
    ctrl.rowDeltas(5.0, d[0..4]);
    try t.expectEqual(@as(f32, 5.0), d[0]);

    ctrl.rowDeltas(0.4, d[0..3]);
    try t.expectEqualSlices(f32, &.{ 0.4, 0.4, 0.4 }, d[0..3]);
    ctrl.disarmRows();
    ctrl.rowDeltas(0.4, d[0..4]);
    try t.expectEqualSlices(f32, &.{ 0.4, 0.4, 0.4, 0.4 }, d[0..4]);

    ctrl.armRows(decode_max_rows, &.{0.95});
    ctrl.armRows(1, &.{0.95});
    ctrl.rowDeltas(0.4, &d);
    try t.expectEqual(@as(f32, 0.4), d[0]);
}

test "expert_bias.controller: SUSHI_BIAS_PROFILE parsing bounds and env_profile_locked refusal" {
    const t = std.testing;
    const prof = parseEnvProfileBytes(t.allocator, "0.25, 0.50 1.25\n2.0").?;
    defer t.allocator.free(prof);
    try t.expectEqualSlices(f32, &.{ 0.25, 0.50, 1.25, 2.0 }, prof);
    try t.expectEqual(@as(?[]f32, null), parseEnvProfileBytes(t.allocator, ""));
    try t.expectEqual(@as(?[]f32, null), parseEnvProfileBytes(t.allocator, "0.5, -0.1"));
    try t.expectEqual(@as(?[]f32, null), parseEnvProfileBytes(t.allocator, "0.5, 10.5"));
    try t.expectEqual(@as(?[]f32, null), parseEnvProfileBytes(t.allocator, "0.5, 0.0"));

    var ctrl = BiasController.init(t.allocator, .{
        .layers = 2,
        .experts = 4,
        .score_kind = .positive_score_with_bias,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer ctrl.deinit();
    ctrl.per_layer = try t.allocator.dupe(f32, &.{ 0.3, 0.9 });
    ctrl.env_profile_locked = true;
    try t.expect(ctrl.isEnvLocked());
    try t.expectEqual(@as(f32, 0.3), ctrl.layerDelta(0));
    try t.expectEqual(@as(f32, 0.9), ctrl.layerDelta(1));
    try expectError(error.EnvProfileLocked, ctrl.reconfigure(.{
        .target_delta = 0.70,
        .label = "medium",
        .auto_calibrate = true,
    }));
}
