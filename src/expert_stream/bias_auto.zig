//! Per-layer router-gap auto calibration for streamed packs.
//!
//! A scalar cache bias is one number for every layer, but the router's confidence varies widely by layer: on
//! DeepSeek-V4.1 the median top1-top2 logit gap ranges from ~0.5 (a layer where a large bias flips real picks)
//! to ~5.8 (a layer that tolerates a several-times larger bias with no pick change). The calibrator observes the
//! router's gaps on real decode-width forwards and, once every routed layer has enough samples, computes
//! model-intrinsic normalized ratios `r_l = median_gap[l] / mean(median_gap)` (mean == 1.0; layers without samples
//! get 1.0). Those ratios are cached once under `~/.sushi/cache/bias-auto/`, keyed by the model directory and
//! expert geometry, and `scaleProfile` scales them to any bracket's target mean (`low|medium|high|max`) clamped
//! to `[target_mean * 0.25, target_mean * 3.0]` — switching brackets reuses the cached ratios instantaneously.

const std = @import("std");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;

/// Samples collected per layer before the layer joins the profile.
pub const samples_per_layer = 512;
/// Relative bounds applied by `scaleProfile` around any bracket's `target_mean`: `[0.25 * M, 3.0 * M]`.
pub const min_ratio_mult: f32 = 0.25;
pub const max_ratio_mult: f32 = 3.0;
/// Validation bounds for normalized ratios stored in cache files (`version == 3`).
pub const max_stored_ratio: f32 = 1000.0;
/// Allowed mean tolerance for cached v3 normalized ratio profiles (accounts for 4-decimal JSON rounding).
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

/// The cache file's format; bump when the layout changes (old files fail validation and recalibrate).
/// v3 stores model-intrinsic normalized ratios (mean == 1.0) instead of target-mean-baked penalties.
pub const cache_format_version = 3;
var tmp_seq: std.atomic.Value(u64) = .init(0);

/// A cache key for a model: its directory and expert geometry, so a swapped checkpoint or quant recalibrates.
pub fn key(model_dir: []const u8, layers: u16, experts: u16, per_expert_bytes: u64) u64 {
    var h = std.hash.Wyhash.init(0x5a51);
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

    /// Records the top1-top2 logit gap of each row of a decode-width forward's router logits (`values` is
    /// `rows * experts` f32, read on the host by the caller). Layers already full are skipped.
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
            // A row needs two finite logits to produce a gap; NaN fails every comparison above, but a
            // +inf logit would win t1 outright, so validate the pair instead of the values.
            const gap = t1 - t2;
            if (!std.math.isFinite(gap)) continue;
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
        // Same floor as buildProfile: fewer than half the layers profiled is degenerate input.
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

/// Writes the profile to `~/.sushi/cache/bias-auto/<key>.json`; any failure just means the next load recalibrates.
pub fn saveProfile(profile: []const f32, layers: usize, experts: usize, k: u64) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return;
    saveProfileTo(path, profile, layers, experts) catch {};
}

/// Writes the profile as JSON to an absolute path, creating its directory.
pub fn saveProfileTo(path: [:0]const u8, profile: []const f32, layers: usize, experts: usize) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    if (std.fs.path.dirname(path)) |dir| try io_util.makeDirPath(io, dir);
    var buf: [16384]u8 = undefined;
    var pos: usize = 0;
    pos += (try std.fmt.bufPrint(buf[pos..], "{{\"version\":{d},\"layers\":{d},\"experts\":{d},\"values\":[", .{ cache_format_version, layers, experts })).len;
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

/// Reads and validates a cached profile for `key`; null on any mismatch or read failure (recalibrate then).
pub fn loadProfile(allocator: std.mem.Allocator, k: u64, layers: usize, experts: usize) ?[]f32 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = cacheFilePathZ(&path_buf, k) orelse return null;
    return loadProfileFrom(allocator, path, layers, experts);
}

/// Reads a profile written by `saveProfileTo`, validating the format version and geometry.
pub fn loadProfileFrom(allocator: std.mem.Allocator, path: [:0]const u8, layers: usize, experts: usize) ?[]f32 {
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

test "calibrator: buildRatios yields mean-1.0 ratios and scaleProfile applies relative [0.25*M, 3.0*M] bounds across archs" {
    const a = std.testing.allocator;
    const cal = try Calibrator.init(a, 4, 8);
    defer cal.deinit();
    // Layer `li` sees gaps centered at 0.5 * (li + 1): confident layers have larger gaps.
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

    // Zero-recalibration bracket switching across DeepSeek, Qwen 4, and Mistral 5 scales.
    const targets = [_]f32{ 0.35, 0.70, 1.10, 1.50, 0.20, 0.50, 1.00, 2.00, 0.05, 0.15, 0.35, 1.00 };
    for (targets) |m| {
        const scaled = try scaleProfile(a, ratios, m);
        defer a.free(scaled);
        try std.testing.expect(scaled[0] < scaled[3]);
        for (scaled) |v| {
            try std.testing.expect(v >= m * min_ratio_mult - 1e-6);
            try std.testing.expect(v <= m * max_ratio_mult + 1e-6);
        }
    }
    // Extreme ratios clamp cleanly to [0.25 * M, 3.0 * M] with no hardcoded 0.25 floor.
    const extreme = [_]f32{ 0.0, 0.1, 1.0, 5.0 };
    const low_m5 = try scaleProfile(a, &extreme, 0.05);
    defer a.free(low_m5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0125), low_m5[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0125), low_m5[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), low_m5[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), low_m5[3], 1e-6);
    // Turning bias off (target_mean == 0) yields zeros cleanly.
    const off_prof = try scaleProfile(a, &extreme, 0.0);
    defer a.free(off_prof);
    for (off_prof) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "calibrator: v3 ratio profile round-trips and rejects legacy v2 cache files" {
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
    try saveProfileTo(path, &want, want.len, 384);
    const got = loadProfileFrom(a, path, want.len, 384).?;
    defer a.free(got);
    try std.testing.expectEqualSlices(f32, &want, got);
    // A geometry mismatch must not load another model's profile.
    try std.testing.expect(loadProfileFrom(a, path, want.len, 256) == null);
    try std.testing.expect(loadProfileFrom(a, path, want.len + 1, 384) == null);
    // Legacy v2 cache file must fail validation so it cleanly recalibrates once.
    const v2_json = "{\"version\":2,\"layers\":4,\"experts\":384,\"values\":[0.5,0.8,1.0,1.5]}";
    const v2_rel = try std.fmt.bufPrint(&path_buf, "{s}/nested/v2.json", .{sub});
    path_buf[v2_rel.len] = 0;
    const v2_path = path_buf[0..v2_rel.len :0];
    const f = std.c.fopen(v2_path.ptr, "w") orelse return error.TestUnexpectedResult;
    _ = std.c.fwrite(v2_json.ptr, 1, v2_json.len, f);
    _ = std.c.fclose(f);
    try std.testing.expect(loadProfileFrom(a, v2_path, 4, 384) == null);
    // Tampered / unnormalized v3 cache files (mean far from 1.0) must be rejected and recalibrated.
    for ([_][]const u8{
        "{\"version\":3,\"layers\":4,\"experts\":384,\"values\":[1000,1000,1000,1000]}",
        "{\"version\":3,\"layers\":4,\"experts\":384,\"values\":[0.5,0.5,0.5,0.5]}",
        "{\"version\":3,\"layers\":4,\"experts\":384,\"values\":[0,0,0,0]}",
    }) |bad_json| {
        const bf = std.c.fopen(v2_path.ptr, "w") orelse return error.TestUnexpectedResult;
        _ = std.c.fwrite(bad_json.ptr, 1, bad_json.len, bf);
        _ = std.c.fclose(bf);
        try std.testing.expect(loadProfileFrom(a, v2_path, 4, 384) == null);
    }
}

test "calibrator: dense layers stay out and get ratio 1.0" {
    const a = std.testing.allocator;
    const cal = try Calibrator.init(a, 4, 8);
    defer cal.deinit();
    var values: [8]f32 = undefined;
    // Layers 2 and 3 never route: no samples. Completion needs the routed layers full and the total high enough.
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
    // Two of four layers profiled: not degenerate (half is the floor).
}

test "calibrator: staggered per-layer stride samples all 40 layers evenly (no mod-8 parity lock) and stops per full layer" {
    const a = std.testing.allocator;
    const layers = 40;
    const cal = try Calibrator.init(a, layers, 8);
    defer cal.deinit();
    var values = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var per_step_hits: usize = 0;
    for (0..samples_per_layer * sample_stride) |step| {
        var step_hits: usize = 0;
        for (0..layers) |li| {
            if (!cal.shouldSample(li)) continue;
            step_hits += 1;
            values[0] = 0.5 + 0.05 * @as(f32, @floatFromInt(li));
            cal.addGaps(li, &values, 8);
        }
        if (step == 0) per_step_hits = step_hits;
        try std.testing.expectEqual(@as(usize, layers / sample_stride), step_hits);
    }
    try std.testing.expectEqual(@as(usize, 5), per_step_hits);
    try std.testing.expect(cal.complete());
    // Every layer is now full: no layer requests further GPU readbacks.
    for (0..layers) |li| try std.testing.expect(!cal.shouldSample(li));
    const ratios = (try cal.buildRatios()).?;
    defer a.free(ratios);
    try std.testing.expect(ratios[0] < ratios[layers - 1]);
}

test "calibrator: rejects invalid geometry and handles NaN/Inf/zero/subnormal gaps without NaN output" {
    const a = std.testing.allocator;
    try expectError(error.InvalidGeometry, Calibrator.init(a, 0, 8));
    try expectError(error.InvalidGeometry, Calibrator.init(a, 4, 1));
    const cal = try Calibrator.init(a, 2, 4);
    defer cal.deinit();
    // Non-finite rows are skipped without advancing counts.
    cal.addGaps(0, &.{ std.math.nan(f32), std.math.nan(f32), 0, 0 }, 4);
    try std.testing.expectEqual(@as(u32, 1), cal.counts[0]); // two finite zeros -> gap 0
    cal.addGaps(0, &.{ std.math.inf(f32), 1.0, 0.0, 0.0 }, 4);
    try std.testing.expectEqual(@as(u32, 1), cal.counts[0]);
    cal.addGaps(0, &.{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) }, 4);
    try std.testing.expectEqual(@as(u32, 1), cal.counts[0]);
    // Subnormal positive median on layer 0 + zero median on layer 1 must produce finite clamped values, never NaN.
    const sub: f32 = std.math.floatTrueMin(f32);
    for (0..samples_per_layer) |_| {
        cal.addGaps(0, &.{ sub, 0, 0, 0 }, 4);
        cal.addGaps(1, &.{ 0, 0, 0, 0 }, 4);
    }
    try std.testing.expect(cal.complete());
    const ratios = (try cal.buildRatios()).?;
    defer a.free(ratios);
    for (ratios) |r| {
        try std.testing.expect(std.math.isFinite(r));
        try std.testing.expect(r >= 0.0 and r <= max_stored_ratio);
    }
    const prof = try scaleProfile(a, ratios, 0.60);
    defer a.free(prof);
    for (prof) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v >= 0.60 * min_ratio_mult and v <= 0.60 * max_ratio_mult);
    }
}

/// Adaptive target-mean controller for `--expert-cache-bias auto` (`--expert-cache-bias` on streamed packs).
///
/// A fixed preset pins one aggressiveness for every workload, but the right one depends on the live cache hit
/// rate: too low and decode stalls on SSD misses the cache could have covered, too high and the biased router
/// flips real picks for nothing. The controller watches the decode-width hit rate and walks the target mean
/// inside `[start * 0.5, start * 2]` (relative bounds stay arch-agnostic), raising it on miss pressure and
/// probing back down when the cache is nearly always hit so quality headroom returns. Adjustments are spaced
/// by `adjust_every` eligible forwards so a bursty phase cannot oscillate the profile.
pub const Adaptive = struct {
    /// Configured starting target mean restored by `reset()`.
    start: f32,
    /// Current target mean the per-layer profile is scaled to.
    target: f32,
    /// Never below `start * floor_mult`.
    floor: f32,
    /// Never above `start * ceiling_mult`.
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
    /// Bounds relative to the starting target (see the struct docs).
    pub const floor_mult = 0.5;
    pub const ceiling_mult = 2.0;

    pub fn init(start: f32) Adaptive {
        const t = if (start > 0 and std.math.isFinite(start)) start else 0;
        return .{ .start = t, .target = t, .floor = t * floor_mult, .ceiling = t * ceiling_mult };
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
        // Seed as the cumulative mean of the first `1 << ema_shift` samples so one lucky or unlucky
        // first forward cannot pin the EMA far from the load's real hit rate; then decay as an EMA.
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
        // Mid-band or clamped at a bound: keep the cooldown armed (saturate, never reset) so a later
        // band exit adjusts promptly; an absolute delta floor would strand small targets off their bounds.
        if (next == self.target) {
            self.since_adjust = adjust_every;
            return null;
        }
        self.target = next;
        self.since_adjust = 0;
        return next;
    }
};

test "adaptive: hit-rate EMA walks the target inside relative bounds and never oscillates early" {
    var ad = Adaptive.init(0.70);
    try std.testing.expectEqual(@as(f32, 0.35), ad.floor);
    try std.testing.expectEqual(@as(f32, 1.4), ad.ceiling);
    // Miss pressure: ~50% hits raises the target by up_mult every adjust_every forwards until the ceiling.
    var fed: u64 = 0;
    var last: f32 = ad.target;
    while (ad.target < ad.ceiling and fed < 10000) : (fed += 1) {
        if (ad.feed(1, 2)) |t| {
            try std.testing.expect(t > last);
            try std.testing.expect(t <= ad.ceiling);
            last = t;
            try std.testing.expectEqual(@as(u64, 0), ad.since_adjust);
        } else {
            try std.testing.expect(ad.since_adjust <= Adaptive.adjust_every);
        }
    }
    try std.testing.expectEqual(ad.ceiling, ad.target);
    // Near-perfect hits ease the target back down to the floor and clamp there.
    fed = 0;
    while (ad.target > ad.floor and fed < 10000) : (fed += 1) {
        if (ad.feed(199, 200)) |t| {
            try std.testing.expect(t < ad.ceiling);
            try std.testing.expect(t >= ad.floor);
        }
    }
    try std.testing.expectEqual(ad.floor, ad.target);
    // Degenerate input never moves anything: zero lookups, hits above total.
    const before = ad.target;
    _ = ad.feed(0, 0);
    _ = ad.feed(3, 2);
    try std.testing.expectEqual(before, ad.target);
    // Mid-band hit rate holds the target steady.
    fed = 0;
    while (fed < Adaptive.adjust_every * 3) : (fed += 1) {
        try std.testing.expect(ad.feed(98, 100) == null);
    }
    try std.testing.expectEqual(ad.floor, ad.target);
    // A zero start is inert instead of poisoning the profile.
    var dead = Adaptive.init(0);
    try std.testing.expect(dead.feed(1, 2) == null or dead.target == 0);
}

test "adaptive: small starts reach the floor, the EMA seeds as a cumulative mean, cooldown saturates" {
    // A small target still walks down to its floor in bound-sized steps.
    var small = Adaptive.init(0.15);
    var fed: u64 = 0;
    while (small.target > small.floor and fed < 10000) : (fed += 1) {
        _ = small.feed(199, 200);
    }
    try std.testing.expectEqual(small.floor, small.target);

    // The second sample averages with the first instead of being discounted by the full EMA window.
    var seed = Adaptive.init(0.70);
    _ = seed.feed(1, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), seed.ema, 1e-12);
    _ = seed.feed(1, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), seed.ema, 1e-12);

    // Mid-band stretches starting from an interior target (0.70, not at a bound) hold the target steady
    // and saturate the cooldown instead of resetting it.
    var cool = Adaptive.init(0.70);
    var i: u64 = 0;
    while (i < Adaptive.adjust_every * 3) : (i += 1) {
        try std.testing.expect(cool.feed(98, 100) == null);
    }
    try std.testing.expectEqual(@as(f32, 0.70), cool.target);
    try std.testing.expectEqual(@as(u64, Adaptive.adjust_every), cool.since_adjust);

    // A zero start remains inert even well past adjust_every forwards.
    var dead = Adaptive.init(0);
    for (0..Adaptive.adjust_every * 2) |_| {
        try std.testing.expect(dead.feed(1, 2) == null);
        try std.testing.expectEqual(@as(f32, 0), dead.target);
    }

    // `reset()` restores the configured start target alongside clearing EMA and counters.
    var walked = Adaptive.init(0.70);
    for (0..Adaptive.adjust_every) |_| _ = walked.feed(1, 2);
    try std.testing.expect(walked.target > 0.70);
    try std.testing.expect(walked.forwards == Adaptive.adjust_every);
    walked.reset();
    try std.testing.expectEqual(@as(f32, 0.70), walked.target);
    try std.testing.expectEqual(@as(f64, -1), walked.ema);
    try std.testing.expectEqual(@as(u64, 0), walked.forwards);
    try std.testing.expectEqual(@as(u64, 0), walked.since_adjust);
}
