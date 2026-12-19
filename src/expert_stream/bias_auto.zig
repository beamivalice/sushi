//! Per-layer `--expert-cache-bias auto` calibration for streamed packs.
//!
//! A scalar cache bias is one number for every layer, but the router's confidence varies widely by layer: on
//! DeepSeek-V4.1 the median top1-top2 logit gap ranges from ~0.5 (a layer where a large bias flips real picks)
//! to ~5.8 (a layer that tolerates a several-times larger bias with no pick change). The calibrator observes the
//! router's gaps on real decode-width forwards and, once every routed layer has enough samples, builds a per-layer
//! penalty: confident layers get a larger one (more cache hits, faster decode), uncertain layers a smaller one
//! (picks stay exact). The profile is cached under `~/.sushi/cache/bias-auto/`, keyed by the model directory and
//! expert geometry, so later loads skip calibration.

const std = @import("std");
const io_util = @import("../io_util.zig");

/// Samples collected per layer before the layer joins the profile.
pub const samples_per_layer = 512;
/// The profile's mean penalty across layers, in the router's score units: near the `high` preset, the point the
/// calibration was validated at on DeepSeek-V4.1 (decode +13% vs scalar `high` at ~5% lower KLD).
pub const target_mean_bias: f32 = 0.99;
/// A layer's penalty stays within these bounds whatever its observed gaps say.
pub const min_layer_bias: f32 = 0.25;
pub const max_layer_bias: f32 = 3.0;

/// The sampler gates the host logits readback to one layer-forward in this many, so calibrating does not
/// stall the decode pipeline on every layer of every token (the readback waits on the GPU mid-layer).
pub const sample_stride: u64 = 8;
/// Active queries after which an unfinished calibration gives up and keeps the scalar penalty:
/// four times the queries a healthy run needs (layers x samples x stride, one layer sampled per query).
pub fn stallLimit(layers: usize) u64 {
    return @as(u64, layers) * samples_per_layer * sample_stride * 4;
}

/// The cache file's format; bump when the layout changes (old files fail validation and recalibrate).
const cache_format_version = 2;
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

    /// Builds the per-layer penalty: each full layer's median gap scaled so the profile means `target_mean_bias`,
    /// clamped to `[min_layer_bias, max_layer_bias]`; layers without samples take `target_mean_bias`. Null when
    /// fewer than half the layers have samples (degenerate input: the scalar penalty should stay).
    pub fn buildProfile(self: *Calibrator) !?[]f32 {
        const medians = try self.allocator.alloc(f32, self.layers);
        defer self.allocator.free(medians);
        var profiled: std.ArrayList(f32) = .empty;
        defer profiled.deinit(self.allocator);
        for (0..self.layers) |li| {
            medians[li] = target_mean_bias;
            if (self.counts[li] < samples_per_layer) continue;
            const s = self.samples[li * samples_per_layer ..][0..samples_per_layer];
            std.mem.sort(f32, s, {}, std.sort.asc(f32));
            medians[li] = s[samples_per_layer / 2];
            try profiled.append(self.allocator, medians[li]);
        }
        if (profiled.items.len * 2 < self.layers) return null;
        var sum: f64 = 0;
        for (profiled.items) |m| sum += m;
        if (!(sum > 0) or !std.math.isFinite(sum)) return null;
        const mean_gap = sum / @as(f64, @floatFromInt(profiled.items.len));
        const scale: f64 = @as(f64, target_mean_bias) / mean_gap;
        if (!std.math.isFinite(scale)) return null;
        const out = try self.allocator.alloc(f32, self.layers);
        for (out, 0..) |*o, li| {
            if (self.counts[li] < samples_per_layer) {
                o.* = target_mean_bias;
            } else {
                const raw = scale * @as(f64, medians[li]);
                o.* = if (!std.math.isFinite(raw))
                    max_layer_bias
                else
                    std.math.clamp(@as(f32, @floatCast(raw)), min_layer_bias, max_layer_bias);
            }
        }
        return out;
    }
};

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
    for (out, values.array.items) |*o, v| {
        o.* = switch (v) {
            .float => |x| @floatCast(x),
            .integer => |x| @floatFromInt(x),
            else => {
                allocator.free(out);
                return null;
            },
        };
        if (!std.math.isFinite(o.*) or o.* < min_layer_bias or o.* > max_layer_bias) {
            allocator.free(out);
            return null;
        }
    }
    return out;
}

test "calibrator: confident layers earn a larger penalty, uncertain layers a smaller one" {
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
    const profile = (try cal.buildProfile()).?;
    defer a.free(profile);
    try std.testing.expect(profile[0] < profile[1]);
    try std.testing.expect(profile[1] < profile[2]);
    try std.testing.expect(profile[2] < profile[3]);
    var mean: f32 = 0;
    for (profile) |v| mean += v;
    mean /= @floatFromInt(profile.len);
    try std.testing.expect(@abs(mean - target_mean_bias) < 0.15);
    for (profile) |v| {
        try std.testing.expect(v >= min_layer_bias);
        try std.testing.expect(v <= max_layer_bias);
    }
}

test "calibrator: a profile round-trips through the cache file" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sub = try tmp.dir.realPathFileAlloc(std.Io.Threaded.global_single_threaded.io(), ".", a);
    defer a.free(sub);
    const rel = try std.fmt.bufPrint(&path_buf, "{s}/nested/profile.json", .{sub});
    path_buf[rel.len] = 0;
    const path = path_buf[0..rel.len :0];
    const want = [_]f32{ 0.32, 0.58, 0.99, 1.5, 3.0 };
    try saveProfileTo(path, &want, want.len, 384);
    const got = loadProfileFrom(a, path, want.len, 384).?;
    defer a.free(got);
    try std.testing.expectEqualSlices(f32, &want, got);
    // A geometry mismatch must not load another model's profile.
    try std.testing.expect(loadProfileFrom(a, path, want.len, 256) == null);
    try std.testing.expect(loadProfileFrom(a, path, want.len + 1, 384) == null);
}

test "calibrator: dense layers stay out and get the target mean" {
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
    const profile = (try cal.buildProfile()).?;
    defer a.free(profile);
    try std.testing.expectEqual(@as(f32, target_mean_bias), profile[2]);
    try std.testing.expectEqual(@as(f32, target_mean_bias), profile[3]);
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
    const profile = (try cal.buildProfile()).?;
    defer a.free(profile);
    try std.testing.expect(profile[0] < profile[layers - 1]);
}

test "calibrator: rejects invalid geometry and handles NaN/Inf/zero/subnormal gaps without NaN output" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidGeometry, Calibrator.init(a, 0, 8));
    try std.testing.expectError(error.InvalidGeometry, Calibrator.init(a, 4, 1));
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
    const prof = (try cal.buildProfile()).?;
    defer a.free(prof);
    for (prof) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v >= min_layer_bias and v <= max_layer_bias);
    }
}
