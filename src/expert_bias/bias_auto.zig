//! Per-layer router-gap auto calibration (`v4`) and adaptive target-mean controller
//! for streamed MoE packs.
//!
//! The calibrator observes dimensionless critical flip gaps `delta_flip` on real decode-width
//! forwards and, once every routed layer has enough samples, computes model-intrinsic normalized
//! ratios `r_l = median_gap[l] / mean(median_gap)` (mean == 1.0; dense layers take 1.0).
//! Profiles are cached under `~/.sushi/cache/bias-auto/` with `version == 4` and `score_kind`,
//! rejecting legacy additive `v1..v3` files cleanly so they recalibrate once.
//!
//! Note: `Calibrator` and `Adaptive` preserve their exact struct field layout to stay ABI-identical
//! with `expert_stream_types.bias_auto.{CalibratorClient,AdaptiveClient}` during Wave B1.

const std = @import("std");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;
const math = @import("math.zig");
const preset = @import("preset.zig");

pub const RouterScoreKind = math.RouterScoreKind;
pub const CacheBiasScale = preset.CacheBiasScale;

/// Samples collected per layer before the layer joins the profile.
pub const samples_per_layer = 512;
/// Relative bounds applied by `scaleProfile` around any bracket's `target_mean`: `[0.25 * M, 3.0 * M]`.
pub const min_ratio_mult: f32 = 0.25;
pub const max_ratio_mult: f32 = 3.0;
/// Validation bounds for normalized ratios stored in cache files (`version == 4`).
pub const max_stored_ratio: f32 = 1000.0;
/// Allowed mean tolerance for cached v4 normalized ratio profiles (accounts for 4-decimal JSON rounding).
pub const min_mean_ratio: f64 = 0.95;
pub const max_mean_ratio: f64 = 1.05;

/// The sampler gates the host logits readback to one layer-forward in this many, so calibrating does not
/// stall the decode pipeline on every layer of every token (the readback waits on the GPU mid-layer).
pub const sample_stride: u64 = 8;
/// Active queries after which an unfinished calibration gives up and keeps the scalar penalty:
/// four times the queries a healthy run needs (layers x samples x stride, one layer sampled per query).
pub fn stallLimit(layers: usize) u64 {
    return @as(u64, layers) * samples_per_layer * sample_stride * 4;
}

/// The cache file's format; bump when the layout or gap space changes (old files fail validation and recalibrate).
/// v4 stores dimensionless critical-delta normalized ratios tagged with `score_kind` (rejects legacy additive v1..v3).
pub const cache_format_version = 4;
var tmp_seq: std.atomic.Value(u64) = .init(0);

/// Legacy v3-era cache key wrapper retained for untouched Wave B1 callers until Wave B2 switches to `keyV4`.
pub fn key(model_dir: []const u8, layers: u16, experts: u16, per_expert_bytes: u64) u64 {
    var h = std.hash.Wyhash.init(0x5a51);
    h.update(model_dir);
    h.update(std.mem.asBytes(&layers));
    h.update(std.mem.asBytes(&experts));
    h.update(std.mem.asBytes(&per_expert_bytes));
    return h.final();
}

/// v4 cache key including `score_kind` and `"v4"` domain separator so router-space changes (e.g. Mistral 5
/// Nano vs Flash) can never collide on disk.
pub fn keyV4(
    model_dir: []const u8,
    score_kind: RouterScoreKind,
    layers: u16,
    experts: u16,
    per_expert_bytes: u64,
) u64 {
    var h = std.hash.Wyhash.init(0x5a54);
    h.update("v4:");
    const kind_byte: [1]u8 = .{@backingInt(score_kind)};
    h.update(&kind_byte);
    h.update(model_dir);
    h.update(std.mem.asBytes(&layers));
    h.update(std.mem.asBytes(&experts));
    h.update(std.mem.asBytes(&per_expert_bytes));
    return h.final();
}

pub const Calibrator = struct {
    allocator: std.mem.Allocator,
    layers: usize,
    experts: usize,
    /// `layers * samples_per_layer` gaps, row-major by layer.
    samples: []f32,
    counts: []u32,
    /// Per-layer decode-step query counter for staggered `sample_stride` throttling (avoids parity lock when
    /// `layers` shares a factor with `sample_stride`, e.g. 40 layers with stride 8).
    seen: []u32,
    total: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, layers: usize, experts: usize) !*Calibrator {
        if (layers == 0 or experts < 2) return error.InvalidGeometry;
        const self = try allocator.create(Calibrator);
        errdefer allocator.destroy(self);
        const samples = try allocator.alloc(f32, layers * samples_per_layer);
        errdefer allocator.free(samples);
        const counts = try allocator.alloc(u32, layers);
        errdefer allocator.free(counts);
        const seen = try allocator.alloc(u32, layers);
        @memset(counts, 0);
        @memset(seen, 0);
        self.* = .{
            .allocator = allocator,
            .layers = layers,
            .experts = experts,
            .samples = samples,
            .counts = counts,
            .seen = seen,
        };
        return self;
    }

    pub fn deinit(self: *Calibrator) void {
        self.allocator.free(self.samples);
        self.allocator.free(self.counts);
        self.allocator.free(self.seen);
        self.allocator.destroy(self);
    }

    /// Whether `layer` should read back router scores on this step: false once the layer is full, otherwise
    /// one step in `sample_stride`, staggered by layer index so every layer completes evenly without parity lock.
    pub fn shouldSample(self: *Calibrator, layer: usize) bool {
        if (layer >= self.layers or self.counts[layer] >= samples_per_layer) return false;
        const s = self.seen[layer];
        self.seen[layer] = s +% 1;
        return (@as(u64, s) +% @as(u64, layer)) % sample_stride == 0;
    }

    /// Legacy additive top1-top2 gap recorder (retained during Wave B1 transition).
    pub fn addGaps(self: *Calibrator, layer: usize, values: []const f32, experts: usize) void {
        if (layer >= self.layers or self.experts < 2 or experts != self.experts) return;
        const rows = values.len / experts;
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            const n = self.counts[layer];
            if (n >= samples_per_layer) break;
            var t1: f32 = -std.math.inf(f32);
            var t2: f32 = -std.math.inf(f32);
            for (values[r * experts ..][0..experts]) |v| {
                if (v > t1) {
                    t2 = t1;
                    t1 = v;
                } else if (v > t2) t2 = v;
            }
            const gap = t1 - t2;
            if (!std.math.isFinite(gap)) continue;
            self.samples[layer * samples_per_layer + n] = gap;
            self.counts[layer] = n + 1;
            self.total += 1;
        }
    }

    /// Records dimensionless critical-delta flip gaps (`math.criticalDeltaGap`) for each row of
    /// `scores` (`rows * experts` f32) with optional `[experts]` bias and `q05` anchor `b0`.
    pub fn addDeltaGaps(
        self: *Calibrator,
        layer: usize,
        scores: []const f32,
        bias: ?[]const f32,
        b0: f32,
        experts: usize,
        kind: RouterScoreKind,
    ) void {
        if (layer >= self.layers or self.experts < 2 or experts != self.experts) return;
        if (bias) |bs| {
            if (bs.len != experts) return;
        }
        const rows = scores.len / experts;
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            const n = self.counts[layer];
            if (n >= samples_per_layer) break;
            const gap = math.criticalDeltaGap(scores[r * experts ..][0..experts], bias, b0, kind) orelse continue;
            self.samples[layer * samples_per_layer + n] = gap;
            self.counts[layer] = n + 1;
            self.total += 1;
        }
    }

    /// Whether calibration is done: every layer the router reported is full. Layers that never route
    /// (dense) report no samples and stay out of the profile.
    pub fn complete(self: *const Calibrator) bool {
        var full: usize = 0;
        for (self.counts) |n| {
            if (n > 0 and n < samples_per_layer) return false;
            if (n == samples_per_layer) full += 1;
        }
        return full * 2 >= self.layers;
    }

    /// Builds model-intrinsic normalized per-layer ratios `r_l = median_gap[l] / mean(median_gap)` (mean == 1.0
    /// across profiled layers; layers without samples take 1.0). Null when fewer than half the layers have samples
    /// or the mean gap is non-positive/non-finite (the caller keeps its scalar penalty).
    pub fn buildRatios(self: *Calibrator) !?[]f32 {
        const medians = try self.allocator.alloc(f32, self.layers);
        defer self.allocator.free(medians);
        var profiled: std.ArrayList(f32) = .empty;
        defer profiled.deinit(self.allocator);
        for (0..self.layers) |li| {
            medians[li] = 0;
            if (self.counts[li] < samples_per_layer) continue;
            const s = self.samples[li * samples_per_layer ..][0..samples_per_layer];
            std.mem.sortUnstable(f32, s, {}, std.sort.asc(f32));
            medians[li] = s[samples_per_layer / 2];
            try profiled.append(self.allocator, medians[li]);
        }
        if (profiled.items.len * 2 < self.layers) return null;
        var sum: f64 = 0;
        for (profiled.items) |m| sum += m;
        if (!(sum > 0) or !std.math.isFinite(sum)) return null;
        const mean_gap = sum / @as(f64, @floatFromInt(profiled.items.len));
        if (!(mean_gap > 0) or !std.math.isFinite(mean_gap)) return null;
        const out = try self.allocator.alloc(f32, self.layers);
        for (out, 0..) |*o, li| {
            if (self.counts[li] < samples_per_layer) {
                o.* = 1.0;
            } else {
                const raw = @as(f64, medians[li]) / mean_gap;
                o.* = if (!std.math.isFinite(raw))
                    max_stored_ratio
                else
                    std.math.clamp(@as(f32, @floatCast(raw)), 0.0, max_stored_ratio);
            }
        }
        return out;
    }
};

/// Scales model-intrinsic normalized router-gap ratios (`mean == 1.0`) to `target_mean`, clamping each layer
/// to `[target_mean * 0.25, target_mean * 3.0]` so relative bounds work cleanly across architectures and brackets.
pub fn scaleProfile(allocator: std.mem.Allocator, ratios: []const f32, target_mean: f32) ![]f32 {
    const out = try allocator.alloc(f32, ratios.len);
    scaleProfileInto(out, ratios, target_mean);
    return out;
}

/// Writes `scaleProfile` output into caller-provided `out` (`out.len == ratios.len`).
pub fn scaleProfileInto(out: []f32, ratios: []const f32, target_mean: f32) void {
    std.debug.assert(out.len == ratios.len);
    const valid = target_mean > 0 and std.math.isFinite(target_mean);
    const lo = target_mean * min_ratio_mult;
    const hi = target_mean * max_ratio_mult;
    for (out, ratios) |*o, r| {
        if (!valid) {
            o.* = 0;
            continue;
        }
        const raw = @as(f64, target_mean) * @as(f64, r);
        o.* = if (!std.math.isFinite(raw))
            hi
        else
            std.math.clamp(@as(f32, @floatCast(raw)), lo, hi);
    }
}

fn cacheFilePathZ(buf: []u8, k: u64) ?[:0]const u8 {
    if (buf.len == 0) return null;
    const home = std.c.getenv("HOME") orelse return null;
    const home_s = std.mem.span(home);
    if (home_s.len == 0) return null;
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/.sushi/cache/bias-auto/{x:0>16}.json", .{ home_s, k }) catch return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// Writes a v4 profile tagged with `score_kind` to `~/.sushi/cache/bias-auto/<k>.json`.
pub fn saveProfileV4(profile: []const f32, layers: usize, experts: usize, score_kind: RouterScoreKind, k: u64) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return;
    saveProfileToV4(path, profile, layers, experts, score_kind) catch {};
}

/// Writes a v4 profile tagged with `score_kind` as JSON to an absolute path, creating its directory.
pub fn saveProfileToV4(
    path: [:0]const u8,
    profile: []const f32,
    layers: usize,
    experts: usize,
    score_kind: RouterScoreKind,
) !void {
    return saveProfileToInner(path, profile, layers, experts, score_kind);
}

/// Legacy wrapper retained for untouched Wave B1 callers; writes `version == 4`.
pub fn saveProfile(profile: []const f32, layers: usize, experts: usize, k: u64) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return;
    saveProfileToInner(path, profile, layers, experts, null) catch {};
}

/// Legacy wrapper retained for untouched Wave B1 callers; writes `version == 4`.
pub fn saveProfileTo(path: [:0]const u8, profile: []const f32, layers: usize, experts: usize) !void {
    return saveProfileToInner(path, profile, layers, experts, null);
}

fn saveProfileToInner(
    path: [:0]const u8,
    profile: []const f32,
    layers: usize,
    experts: usize,
    score_kind: ?RouterScoreKind,
) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    if (std.fs.path.dirname(path)) |dir| try io_util.makeDirPath(io, dir);
    var buf: [16384]u8 = undefined;
    var pos: usize = 0;
    if (score_kind) |sk| {
        pos += (try std.fmt.bufPrint(buf[pos..], "{{\"version\":{d},\"score_kind\":\"{s}\",\"layers\":{d},\"experts\":{d},\"values\":[", .{ cache_format_version, sk.wireName(), layers, experts })).len;
    } else {
        pos += (try std.fmt.bufPrint(buf[pos..], "{{\"version\":{d},\"layers\":{d},\"experts\":{d},\"values\":[", .{ cache_format_version, layers, experts })).len;
    }
    for (profile, 0..) |v, i| {
        pos += (try std.fmt.bufPrint(buf[pos..], "{s}{d:.4}", .{ if (i == 0) "" else ",", v })).len;
    }
    pos += (try std.fmt.bufPrint(buf[pos..], "]}}", .{})).len;
    // A temp sibling renamed over the target: a crash or a concurrent writer can never leave a torn profile.
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_s = try std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp-{d}-{d}", .{ path, std.c.getpid(), tmp_seq.fetchAdd(1, .monotonic) });
    tmp_buf[tmp_s.len] = 0;
    const tmp = tmp_buf[0..tmp_s.len :0];
    errdefer _ = std.c.unlink(tmp.ptr);
    {
        const f = std.c.fopen(tmp.ptr, "w") orelse return error.ProfileWriteFailed;
        var closed = false;
        errdefer if (!closed) {
            _ = std.c.fclose(f);
        };
        if (std.c.fwrite(buf[0..pos].ptr, 1, pos, f) != pos) return error.ProfileWriteFailed;
        closed = true;
        if (std.c.fclose(f) != 0) return error.ProfileWriteFailed;
    }
    if (std.c.rename(tmp.ptr, path.ptr) != 0) return error.ProfileRenameFailed;
}

/// Reads and validates a cached v4 profile for `k` and `expected_kind`; null on any mismatch or read failure.
pub fn loadProfileV4(
    allocator: std.mem.Allocator,
    k: u64,
    layers: usize,
    experts: usize,
    expected_kind: RouterScoreKind,
) ?[]f32 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return null;
    return loadProfileFromV4(allocator, path, layers, experts, expected_kind);
}

/// Reads a v4 profile written by `saveProfileToV4`, validating `version == 4`, `score_kind`, and geometry.
pub fn loadProfileFromV4(
    allocator: std.mem.Allocator,
    path: [:0]const u8,
    layers: usize,
    experts: usize,
    expected_kind: RouterScoreKind,
) ?[]f32 {
    return loadProfileFromInner(allocator, path, layers, experts, expected_kind);
}

/// Legacy wrapper retained for untouched Wave B1 callers; enforces `version == 4` (rejects v1..v3).
pub fn loadProfile(allocator: std.mem.Allocator, k: u64, layers: usize, experts: usize) ?[]f32 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return null;
    return loadProfileFromInner(allocator, path, layers, experts, null);
}

/// Legacy wrapper retained for untouched Wave B1 callers; enforces `version == 4` (rejects v1..v3).
pub fn loadProfileFrom(allocator: std.mem.Allocator, path: [:0]const u8, layers: usize, experts: usize) ?[]f32 {
    return loadProfileFromInner(allocator, path, layers, experts, null);
}

fn loadProfileFromInner(
    allocator: std.mem.Allocator,
    path: [:0]const u8,
    layers: usize,
    experts: usize,
    expected_kind: ?RouterScoreKind,
) ?[]f32 {
    if (layers == 0 or experts < 2) return null;
    const f = std.c.fopen(path, "r") orelse return null;
    defer _ = std.c.fclose(f);
    var buf: [16384]u8 = undefined;
    const n = std.c.fread(&buf, 1, buf.len, f);
    if (n == 0) return null;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, buf[0..n], .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    const version = root.get("version") orelse return null;
    if (version != .integer or version.integer != cache_format_version) return null;
    if (expected_kind) |want_kind| {
        const j_kind = root.get("score_kind") orelse return null;
        if (j_kind != .string) return null;
        const got_kind = RouterScoreKind.parse(j_kind.string) orelse return null;
        if (got_kind != want_kind) return null;
    }
    const j_layers = root.get("layers") orelse return null;
    const j_experts = root.get("experts") orelse return null;
    if (j_layers != .integer or j_layers.integer != layers) return null;
    if (j_experts != .integer or j_experts.integer != experts) return null;
    const values = root.get("values") orelse return null;
    if (values != .array or values.array.items.len != layers) return null;
    const out = allocator.alloc(f32, layers) catch return null;
    var any_positive = false;
    var sum: f64 = 0;
    for (out, values.array.items) |*o, v| {
        o.* = switch (v) {
            .float => |x| @floatCast(x),
            .integer => |x| @floatFromInt(x),
            else => {
                allocator.free(out);
                return null;
            },
        };
        if (!std.math.isFinite(o.*) or o.* < 0.0 or o.* > max_stored_ratio) {
            allocator.free(out);
            return null;
        }
        if (o.* > 0.0) any_positive = true;
        sum += o.*;
    }
    const mean = sum / @as(f64, @floatFromInt(layers));
    if (!any_positive or !std.math.isFinite(mean) or mean < min_mean_ratio or mean > max_mean_ratio) {
        allocator.free(out);
        return null;
    }
    return out;
}

/// Adaptive target-mean controller for `--expert-cache-bias auto` on streamed MoE packs.
///
/// With `initForScale(scale)`, starts at `scale.medium` (`0.70`) and walks strictly inside
/// `[scale.verylow, scale.high]` (`[0.20, 1.20]` — NEVER `max`).
pub const Adaptive = struct {
    /// Configured starting target mean restored by `reset()`.
    start: f32,
    /// Current target mean the per-layer profile is scaled to.
    target: f32,
    /// Lower walk bound (`scale.verylow` via `initForScale`).
    floor: f32,
    /// Upper walk bound (`scale.high` via `initForScale` — never `max`).
    ceiling: f32,
    /// Decode-width hit-rate EMA, `-1` until the first feed.
    ema: f64 = -1,
    /// Eligible forwards fed so far.
    forwards: u64 = 0,
    /// Forwards since the last applied adjustment.
    since_adjust: u64 = 0,

    /// EMA decay: `ema += (rate - ema) / 2^ema_shift` per eligible forward (~32-forward window).
    pub const ema_shift = 5;
    /// Minimum eligible forwards between two adjustments.
    pub const adjust_every = 64;
    /// Below this hit-rate EMA the target rises (miss pressure).
    pub const band_lo = 0.97;
    /// Above this hit-rate EMA the target eases (quality headroom returns).
    pub const band_hi = 0.99;
    /// Step multipliers per adjustment.
    pub const up_mult = 1.25;
    pub const down_mult = 0.875;
    /// Legacy relative bounds for `Adaptive.init(start)` during Wave B1 transition.
    pub const floor_mult = 0.5;
    pub const ceiling_mult = 2.0;

    /// Legacy relative-bounds constructor retained during Wave B1 transition.
    pub fn init(start: f32) Adaptive {
        const t = if (start > 0 and std.math.isFinite(start)) start else 0;
        return .{ .start = t, .target = t, .floor = t * floor_mult, .ceiling = t * ceiling_mult };
    }

    /// Explicit-bounds constructor: walks strictly inside `[floor, ceiling]`.
    pub fn initWithBounds(start: f32, floor: f32, ceiling: f32) Adaptive {
        if (!std.math.isFinite(start) or !(start > 0.0)) {
            return .{ .start = 0, .target = 0, .floor = 0, .ceiling = 0 };
        }
        const lo = if (std.math.isFinite(floor) and floor > 0.0) @min(floor, start) else start;
        const hi = if (std.math.isFinite(ceiling) and ceiling >= lo) @max(ceiling, start) else start;
        const clamped_start = std.math.clamp(start, lo, hi);
        return .{
            .start = clamped_start,
            .target = clamped_start,
            .floor = lo,
            .ceiling = hi,
        };
    }

    /// Canonical `--expert-cache-bias auto` constructor: starts at `scale.medium` (`0.70`),
    /// walks strictly inside `[scale.verylow, scale.high]` (`[0.20, 1.20]` — NEVER `max`).
    pub fn initForScale(scale: CacheBiasScale) Adaptive {
        const b = scale.autoBounds();
        return initWithBounds(b.start, b.floor, b.ceiling);
    }

    /// Restores the configured starting target and clears the EMA and counters: restart learning after
    /// synthetic traffic (warmup) whose hit rates would otherwise skew the first adjustments.
    pub fn reset(self: *Adaptive) void {
        self.target = self.start;
        self.ema = -1;
        self.forwards = 0;
        self.since_adjust = 0;
    }

    /// Feeds one decode-width forward's hit accounting; returns the new target when an adjustment fires,
    /// null otherwise. Forwards with zero lookups do not move the EMA or the counters.
    pub fn feed(self: *Adaptive, hits: u64, total: u64) ?f32 {
        if (total == 0 or hits > total) return null;
        const rate = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
        const sample = self.forwards +| 1;
        const div: f64 = @floatFromInt(if (sample < (1 << ema_shift)) sample else 1 << ema_shift);
        if (self.ema < 0) {
            self.ema = rate;
        } else {
            self.ema += (rate - self.ema) / div;
        }
        self.forwards += 1;
        self.since_adjust += 1;
        if (self.since_adjust < adjust_every) return null;
        var next = self.target;
        if (self.ema < band_lo) {
            next = @min(self.target * up_mult, self.ceiling);
        } else if (self.ema > band_hi) {
            next = @max(self.target * down_mult, self.floor);
        }
        if (!std.math.isFinite(next)) return null;
        if (next == self.target) {
            self.since_adjust = adjust_every;
            return null;
        }
        self.target = next;
        self.since_adjust = 0;
        return next;
    }
};

test "calibrator: buildRatios yields mean-1.0 ratios and scaleProfile applies relative [0.25*M, 3.0*M] bounds across archs" {
    const a = std.testing.allocator;
    const cal = try Calibrator.init(a, 4, 8);
    defer cal.deinit();
    var values: [8]f32 = undefined;
    for (0..samples_per_layer) |i| {
        for (0..4) |li| {
            const gap = 0.5 * @as(f32, @floatFromInt(li + 1)) + 0.001 * @as(f32, @floatFromInt(i % 7));
            @memset(&values, 0);
            values[0] = gap;
            values[1] = 0;
            cal.addGaps(li, &values, 8);
        }
    }
    try std.testing.expect(cal.complete());
    const ratios = (try cal.buildRatios()).?;
    defer a.free(ratios);
    try std.testing.expect(ratios[0] < ratios[1]);
    try std.testing.expect(ratios[1] < ratios[2]);
    try std.testing.expect(ratios[2] < ratios[3]);
    var ratio_mean: f32 = 0;
    for (ratios) |r| ratio_mean += r;
    ratio_mean /= @floatFromInt(ratios.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ratio_mean, 1e-4);

    const targets = [_]f32{ 0.20, 0.40, 0.70, 1.20, 2.00 };
    for (targets) |m| {
        const scaled = try scaleProfile(a, ratios, m);
        defer a.free(scaled);
        try std.testing.expect(scaled[0] < scaled[3]);
        for (scaled) |v| {
            try std.testing.expect(v >= m * min_ratio_mult - 1e-6);
            try std.testing.expect(v <= m * max_ratio_mult + 1e-6);
        }
    }
}

test "calibrator: v4 ratio profile round-trips with score_kind and rejects legacy v2/v3 and kind mismatches" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sub = try tmp.dir.realPathFileAlloc(std.Io.Threaded.global_single_threaded.io(), ".", a);
    defer a.free(sub);
    const rel = try std.fmt.bufPrint(&path_buf, "{s}/nested/profile.json", .{sub});
    path_buf[rel.len] = 0;
    const path = path_buf[0..rel.len :0];
    const want = [_]f32{ 0.32, 0.58, 1.00, 1.5, 1.6 };
    try saveProfileToV4(path, &want, want.len, 384, .positive_score_with_bias);
    const got = loadProfileFromV4(a, path, want.len, 384, .positive_score_with_bias).?;
    defer a.free(got);
    try std.testing.expectEqualSlices(f32, &want, got);

    // Geometry mismatch and score_kind mismatch must reject cleanly.
    try std.testing.expect(loadProfileFromV4(a, path, want.len, 256, .positive_score_with_bias) == null);
    try std.testing.expect(loadProfileFromV4(a, path, want.len + 1, 384, .positive_score_with_bias) == null);
    try std.testing.expect(loadProfileFromV4(a, path, want.len, 384, .signed_logit_with_bias) == null);
    try std.testing.expect(loadProfileFromV4(a, path, want.len, 384, .pre_softmax_logit) == null);

    // keyV4 isolates score_kind even for identical model_dir & geometry (Mistral 5 Nano vs Flash).
    const k_nano = keyV4("/models/m5", .positive_score_with_bias, 64, 128, 4096);
    const k_flash = keyV4("/models/m5", .signed_logit_with_bias, 64, 128, 4096);
    try std.testing.expect(k_nano != k_flash);

    // Legacy v2 and v3 cache files must be rejected so additive profiles never poison v4.
    const bad_rel = try std.fmt.bufPrint(&path_buf, "{s}/nested/legacy.json", .{sub});
    path_buf[bad_rel.len] = 0;
    const bad_path = path_buf[0..bad_rel.len :0];
    for ([_][]const u8{
        "{\"version\":2,\"layers\":4,\"experts\":384,\"values\":[0.5,0.8,1.0,1.5]}",
        "{\"version\":3,\"layers\":4,\"experts\":384,\"values\":[0.5,0.8,1.2,1.5]}",
        "{\"version\":4,\"layers\":4,\"experts\":384,\"values\":[0.5,0.8,1.2,1.5]}",
        "{\"version\":4,\"score_kind\":\"positive_score_with_bias\",\"layers\":4,\"experts\":384,\"values\":[1000,1000,1000,1000]}",
        "{\"version\":4,\"score_kind\":\"positive_score_with_bias\",\"layers\":4,\"experts\":384,\"values\":[0.5,0.5,0.5,0.5]}",
        "{\"version\":4,\"score_kind\":\"positive_score_with_bias\",\"layers\":4,\"experts\":384,\"values\":[0,0,0,0]}",
    }) |bad_json| {
        const bf = std.c.fopen(bad_path.ptr, "w") orelse return error.TestUnexpectedResult;
        _ = std.c.fwrite(bad_json.ptr, 1, bad_json.len, bf);
        _ = std.c.fclose(bf);
        try std.testing.expect(loadProfileFromV4(a, bad_path, 4, 384, .positive_score_with_bias) == null);
    }
    // Legacy `loadProfileFrom` also strictly rejects v3.
    const v3_json = "{\"version\":3,\"layers\":4,\"experts\":384,\"values\":[0.5,0.8,1.2,1.5]}";
    const v3f = std.c.fopen(bad_path.ptr, "w") orelse return error.TestUnexpectedResult;
    _ = std.c.fwrite(v3_json.ptr, 1, v3_json.len, v3f);
    _ = std.c.fclose(v3f);
    try std.testing.expect(loadProfileFrom(a, bad_path, 4, 384) == null);
}

test "calibrator: addDeltaGaps computes dimensionless ratios across layers" {
    const a = std.testing.allocator;
    const cal = try Calibrator.init(a, 2, 4);
    defer cal.deinit();
    const bias = [_]f32{ 0.0, 0.0, 0.0, -std.math.inf(f32) };
    for (0..samples_per_layer) |_| {
        // Layer 0: tight gap (1.0 vs 0.9 -> small delta_flip).
        cal.addDeltaGaps(0, &.{ 1.0, 0.9, 0.2, 0.1 }, &bias, 0.0, 4, .positive_score_with_bias);
        // Layer 1: wide gap (1.0 vs 0.3 -> large delta_flip).
        cal.addDeltaGaps(1, &.{ 1.0, 0.3, 0.1, 0.05 }, &bias, 0.0, 4, .positive_score_with_bias);
    }
    try std.testing.expect(cal.complete());
    const ratios = (try cal.buildRatios()).?;
    defer a.free(ratios);
    try std.testing.expect(ratios[0] < 1.0 and ratios[1] > 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), (ratios[0] + ratios[1]) / 2.0, 1e-4);
}

test "calibrator: dense layers stay out, staggered stride avoids parity lock, and invalid inputs handled" {
    const a = std.testing.allocator;
    try expectError(error.InvalidGeometry, Calibrator.init(a, 0, 8));
    try expectError(error.InvalidGeometry, Calibrator.init(a, 4, 1));

    const cal = try Calibrator.init(a, 4, 8);
    defer cal.deinit();
    var values: [8]f32 = undefined;
    for (0..samples_per_layer * 2) |_| {
        for (0..2) |li| {
            @memset(&values, 0);
            values[0] = 1.0;
            cal.addGaps(li, &values, 8);
        }
    }
    try std.testing.expect(cal.complete());
    const ratios = (try cal.buildRatios()).?;
    defer a.free(ratios);
    try std.testing.expectEqual(@as(f32, 1.0), ratios[2]);
    try std.testing.expectEqual(@as(f32, 1.0), ratios[3]);

    const cal40 = try Calibrator.init(a, 40, 8);
    defer cal40.deinit();
    var v40 = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    for (0..samples_per_layer * sample_stride) |_| {
        var hits: usize = 0;
        for (0..40) |li| {
            if (!cal40.shouldSample(li)) continue;
            hits += 1;
            v40[0] = 0.5 + 0.05 * @as(f32, @floatFromInt(li));
            cal40.addGaps(li, &v40, 8);
        }
        try std.testing.expectEqual(@as(usize, 5), hits);
    }
    try std.testing.expect(cal40.complete());
}

test "adaptive: initForScale walks strictly inside [verylow=0.20, high=1.20] and NEVER reaches max=2.00" {
    const t = std.testing;
    var ad = Adaptive.initForScale(CacheBiasScale.unified);
    try t.expectEqual(@as(f32, 0.70), ad.start);
    try t.expectEqual(@as(f32, 0.70), ad.target);
    try t.expectEqual(@as(f32, 0.20), ad.floor);
    try t.expectEqual(@as(f32, 1.20), ad.ceiling);
    try t.expect(ad.ceiling < CacheBiasScale.unified.max);

    // Sustained 50% miss pressure must climb and clamp strictly at `high` (1.20), NEVER reaching `max` (2.00).
    for (0..2000) |_| {
        if (ad.feed(1, 2)) |next| {
            try t.expect(next >= ad.floor and next <= ad.ceiling);
            try t.expect(next <= 1.20);
        }
    }
    try t.expectEqual(@as(f32, 1.20), ad.target);

    // Sustained 99.5% hits must ease down and clamp strictly at `verylow` (0.20).
    for (0..4000) |_| {
        if (ad.feed(199, 200)) |next| {
            try t.expect(next >= ad.floor and next <= ad.ceiling);
        }
    }
    try t.expectEqual(@as(f32, 0.20), ad.target);

    // `reset()` restores start = medium (0.70) and clears EMA/counters.
    ad.reset();
    try t.expectEqual(@as(f32, 0.70), ad.target);
    try t.expectEqual(@as(f64, -1), ad.ema);
    try t.expectEqual(@as(u64, 0), ad.forwards);
    try t.expectEqual(@as(u64, 0), ad.since_adjust);

    // Legacy `init` compatibility check.
    const leg = Adaptive.init(0.70);
    try t.expectEqual(@as(f32, 0.35), leg.floor);
    try t.expectEqual(@as(f32, 1.4), leg.ceiling);
}
