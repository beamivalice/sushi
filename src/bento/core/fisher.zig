//! Fisher-weighted output scales: each routed expert's output channels weighted by the model's sensitivity to them
//! (a diagonal output Fisher, the mean squared gradient of the sampled-token log-likelihood at that channel). With a
//! white inner quantizer channel j's error goes as its scale t_j and the inner RMS as mean(c / t^2), c_j the
//! channel's mean square weight, so the Fisher-weighted error is least at t_j ~ (c_j / F_j)^(1/4).
//!
//! The Fisher comes from a work directory another tool computed: `fisher-LL.npz` per layer with float32
//! `fisher_gate`, `fisher_up` [experts, intermediate] and `fisher_down` [experts, hidden], indexed by source expert.
const std = @import("std");
const calib = @import("calib.zig");
const source = @import("source.zig");
const expectError = @import("test_expect.zig").expectError;

/// The share of the mean Fisher added to every channel, so a channel the calibration never moved keeps a scale.
pub const damp: f64 = 0.01;

pub const ScaleConfig = struct {
    power: f64 = 0.25,
    max_ratio: f64 = 0,
    down_only: bool = false,
    damp: f64 = damp,

    fn enabled(self: ScaleConfig) bool {
        return self.power != 0 and self.max_ratio != 1;
    }

    pub fn applies(self: ScaleConfig, role: source.ProjRole) bool {
        return self.enabled() and (!self.down_only or role == .down);
    }

    pub fn resumeTag(self: ScaleConfig, buf: []u8) ![]const u8 {
        if (std.meta.eql(self, ScaleConfig{})) return "";
        return std.fmt.bufPrint(buf, "|fisher_scale={e},{e},{},{e}", .{ self.power, self.max_ratio, self.down_only, self.damp });
    }
};

const lanes = 8;
const Lanes = @Vector(lanes, f64);

pub const Error = error{ FisherFileMissing, FisherFileInvalid, FisherShapeMismatch } || std.mem.Allocator.Error;

pub const LayerFisher = struct {
    allocator: std.mem.Allocator,
    experts: usize,
    hidden: usize,
    inter: usize,
    gate: []f32,
    up: []f32,
    down: []f32,
    local_gate_up: bool = false,

    pub fn deinit(self: *LayerFisher) void {
        self.allocator.free(self.gate);
        self.allocator.free(self.up);
        self.allocator.free(self.down);
    }

    /// Expert `e`'s output-channel Fisher for `role`.
    pub fn row(self: *const LayerFisher, role: source.ProjRole, e: usize) []const f32 {
        return switch (role) {
            .gate => self.gate[e * self.inter ..][0..self.inter],
            .up => self.up[e * self.inter ..][0..self.inter],
            .down => self.down[e * self.hidden ..][0..self.hidden],
        };
    }
};

/// A little-endian float32 C-order `.npy` array of `want` shape, copied out.
pub fn npyF32(allocator: std.mem.Allocator, bytes: []const u8, want: []const usize) Error![]f32 {
    if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.FisherFileInvalid;
    const major = bytes[6];
    const header_len: usize, const at: usize = switch (major) {
        1 => .{ std.mem.readInt(u16, bytes[8..10], .little), 10 },
        2, 3 => blk: {
            if (bytes.len < 12) return error.FisherFileInvalid;
            break :blk .{ std.mem.readInt(u32, bytes[8..12], .little), 12 };
        },
        else => return error.FisherFileInvalid,
    };
    if (at + header_len > bytes.len) return error.FisherFileInvalid;
    const header = bytes[at..][0..header_len];
    if (std.mem.indexOf(u8, header, "'descr': '<f4'") == null) return error.FisherFileInvalid;
    if (std.mem.indexOf(u8, header, "'fortran_order': False") == null) return error.FisherFileInvalid;
    const open = std.mem.indexOf(u8, header, "'shape': (") orelse return error.FisherFileInvalid;
    const rest = header[open + "'shape': (".len ..];
    const close = std.mem.indexOfScalar(u8, rest, ')') orelse return error.FisherFileInvalid;
    var it = std.mem.tokenizeAny(u8, rest[0..close], ", ");
    var count: usize = 1;
    var dims: usize = 0;
    while (it.next()) |d| : (dims += 1) {
        const v = std.fmt.parseInt(usize, d, 10) catch return error.FisherFileInvalid;
        if (dims >= want.len or v != want[dims]) return error.FisherShapeMismatch;
        count *= v;
    }
    if (dims != want.len) return error.FisherShapeMismatch;
    const data = bytes[at + header_len ..];
    if (data.len != count * 4) return error.FisherFileInvalid;
    const out = try allocator.alloc(f32, count);
    errdefer allocator.free(out);
    for (out, 0..) |*v, i| {
        const val: f32 = @bitCast(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(val) or val < 0) return error.FisherFileInvalid;
        v.* = val;
    }
    return out;
}

fn member(allocator: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8, want: []const usize) ![]f32 {
    const bytes = calib.zipEntryPrefix(allocator, io, path, name, 1 << 34) catch return error.FisherFileInvalid;
    defer allocator.free(bytes);
    return npyF32(allocator, bytes, want);
}

pub fn layerPath(buf: []u8, dir: []const u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/fisher-{d:0>2}.npz", .{ dir, layer });
}

pub fn loadLayer(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, layer: u32, experts: usize, hidden: usize, inter: usize) !LayerFisher {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try layerPath(&path_buf, dir, layer);
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.FisherFileMissing;
    const gate = try member(allocator, io, path, "fisher_gate.npy", &.{ experts, inter });
    errdefer allocator.free(gate);
    const up = try member(allocator, io, path, "fisher_up.npy", &.{ experts, inter });
    errdefer allocator.free(up);
    const down = try member(allocator, io, path, "fisher_down.npy", &.{ experts, hidden });
    return .{ .allocator = allocator, .experts = experts, .hidden = hidden, .inter = inter, .gate = gate, .up = up, .down = down };
}

fn loadLanes(row: []const f32) Lanes {
    if (row.len >= lanes) return @floatCast(@as(@Vector(lanes, f32), row[0..lanes].*));
    var tail: [lanes]f32 = @splat(0);
    @memcpy(tail[0..row.len], row);
    return @floatCast(@as(@Vector(lanes, f32), tail));
}

/// Squared Jacobian norms under isotropic output gradients. z and u are [rows, inter],
/// public down is [inter, hidden]. A saturated DeepSeek clamp has zero derivative.
pub fn swigluLocalFisher(z: []const f32, u: []const f32, down: []const f32, weights: ?[]const f32, limit: f32, gate_f: []f32, up_f: []f32) void {
    const inter = gate_f.len;
    std.debug.assert(up_f.len == inter);
    @memset(gate_f, 0);
    @memset(up_f, 0);
    if (inter == 0) {
        std.debug.assert(z.len == 0 and u.len == 0 and down.len == 0);
        return;
    }
    const rows = z.len / inter;
    const hidden = down.len / inter;
    std.debug.assert(z.len == rows * inter and u.len == z.len and down.len == inter * hidden);
    if (weights) |w| std.debug.assert(w.len == rows);
    if (rows == 0) return;
    const max_f32: f64 = std.math.floatMax(f32);
    // Keep a tile of per-channel sums on the stack and accumulate contiguous lanes in row order.
    const tile = 256;
    const zero: Lanes = @splat(0);
    const one: Lanes = @splat(1);
    const cap: Lanes = @splat(limit);
    const max: Lanes = @splat(max_f32);
    var start: usize = 0;
    while (start < inter) : (start += tile) {
        const width = @min(tile, inter - start);
        const blocks = (width + lanes - 1) / lanes;
        var fg: [tile / lanes]Lanes = undefined;
        var fu: [tile / lanes]Lanes = undefined;
        var valid: [tile / lanes]Lanes = undefined;
        @memset(fg[0..blocks], zero);
        @memset(fu[0..blocks], zero);
        @memset(valid[0..blocks], zero);
        for (0..rows) |r| {
            const wi = if (weights) |ws| ws[r] else 1;
            if (!std.math.isFinite(wi)) continue;
            const w: Lanes = @splat(wi);
            const base = r * inter + start;
            for (0..blocks) |b| {
                const i = base + b * lanes;
                const zi = loadLanes(z[i .. base + width]);
                const ui = loadLanes(u[i .. base + width]);
                const finite = @select(bool, @abs(zi) <= max, @abs(ui) <= max, @as(@Vector(lanes, bool), @splat(false)));
                valid[b] += @select(f64, finite, one, zero);
                const g = if (limit > 0) @min(zi, cap) else zi;
                const up = if (limit > 0) @max(-cap, @min(ui, cap)) else ui;
                const sigmoid = one / (one + @exp(-g));
                const silu = g * sigmoid;
                const dg = w * up * (sigmoid + silu * (one - sigmoid));
                const du = w * silu;
                const gate_sq = @select(f64, finite, dg * dg, zero);
                const up_sq = @select(f64, finite, du * du, zero);
                fg[b] += if (limit <= 0) gate_sq else @select(f64, zi < cap, gate_sq, zero);
                fu[b] += if (limit <= 0) up_sq else @select(f64, @abs(ui) < cap, up_sq, zero);
            }
        }
        for (0..width) |off| {
            const j = start + off;
            const b = off / lanes;
            const lane = off % lanes;
            if (@as([lanes]f64, valid[b])[lane] == 0) continue;
            const col = down[j * hidden ..][0..hidden];
            var acc: Lanes = @splat(0);
            var k: usize = 0;
            while (k + lanes <= hidden) : (k += lanes) {
                const x: Lanes = @floatCast(@as(@Vector(lanes, f32), col[k..][0..lanes].*));
                acc += x * x;
            }
            var norm: f64 = @reduce(.Add, acc);
            for (col[k..]) |v| norm += @as(f64, v) * v;
            if (!std.math.isFinite(norm) or norm <= 0) continue;
            const factor = norm / @as([lanes]f64, valid[b])[lane];
            const gv = factor * @as([lanes]f64, fg[b])[lane];
            const uv = factor * @as([lanes]f64, fu[b])[lane];
            gate_f[j] = if (std.math.isNan(gv) or gv <= 0) 0 else if (gv > max_f32) std.math.floatMax(f32) else @floatCast(gv);
            up_f[j] = if (std.math.isNan(uv) or uv <= 0) 0 else if (uv > max_f32) std.math.floatMax(f32) else @floatCast(uv);
        }
    }
}

/// Carry the running f64 sums across row tiles without regrouping additions.
/// Nonfinite projections exclude a row from just the affected channels.
pub const SwigluAccum = struct {
    gate: Lanes = @splat(0),
    up: Lanes = @splat(0),
    valid: Lanes = @splat(0),
    down_norm2: [lanes]f64 = @splat(0),

    pub fn blocksFor(inter: usize) usize {
        return (inter + lanes - 1) / lanes;
    }
};

pub fn swigluLocalFisherInit(sums: []SwigluAccum, down: []const f32, inter: usize) void {
    std.debug.assert(sums.len == SwigluAccum.blocksFor(inter));
    @memset(sums, .{});
    if (inter == 0) return;
    const hidden = down.len / inter;
    std.debug.assert(down.len == inter * hidden);
    for (0..inter) |j| {
        const col = down[j * hidden ..][0..hidden];
        var acc: Lanes = @splat(0);
        var k: usize = 0;
        while (k + lanes <= hidden) : (k += lanes) {
            const x: Lanes = @floatCast(@as(@Vector(lanes, f32), col[k..][0..lanes].*));
            acc += x * x;
        }
        var norm: f64 = @reduce(.Add, acc);
        for (col[k..]) |v| norm += @as(f64, v) * v;
        sums[j / lanes].down_norm2[j % lanes] = norm;
    }
}

pub fn swigluLocalFisherAccum(sums: []SwigluAccum, inter: usize, z: []const f32, u: []const f32, weights: ?[]const f32, limit: f32) void {
    std.debug.assert(sums.len == SwigluAccum.blocksFor(inter));
    if (inter == 0) return;
    const rows = z.len / inter;
    std.debug.assert(z.len == rows * inter and u.len == z.len);
    if (weights) |w| std.debug.assert(w.len == rows);
    const tile = 256;
    const zero: Lanes = @splat(0);
    const one: Lanes = @splat(1);
    const cap: Lanes = @splat(limit);
    const max: Lanes = @splat(std.math.floatMax(f32));
    var start: usize = 0;
    while (start < inter) : (start += tile) {
        const width = @min(tile, inter - start);
        const blocks = SwigluAccum.blocksFor(width);
        for (0..rows) |r| {
            const wi = if (weights) |ws| ws[r] else 1;
            if (!std.math.isFinite(wi)) continue;
            const w: Lanes = @splat(wi);
            const base = r * inter + start;
            for (0..blocks) |b| {
                const block = &sums[start / lanes + b];
                const i = base + b * lanes;
                const zi = loadLanes(z[i .. base + width]);
                const ui = loadLanes(u[i .. base + width]);
                const finite = @select(bool, @abs(zi) <= max, @abs(ui) <= max, @as(@Vector(lanes, bool), @splat(false)));
                block.valid += @select(f64, finite, one, zero);
                const g = if (limit > 0) @min(zi, cap) else zi;
                const up = if (limit > 0) @max(-cap, @min(ui, cap)) else ui;
                const sigmoid = one / (one + @exp(-g));
                const silu = g * sigmoid;
                const dg = w * up * (sigmoid + silu * (one - sigmoid));
                const du = w * silu;
                const gate_sq = @select(f64, finite, dg * dg, zero);
                const up_sq = @select(f64, finite, du * du, zero);
                block.gate += if (limit <= 0) gate_sq else @select(f64, zi < cap, gate_sq, zero);
                block.up += if (limit <= 0) up_sq else @select(f64, @abs(ui) < cap, up_sq, zero);
            }
        }
    }
}

pub fn swigluLocalFisherFinish(sums: []const SwigluAccum, gate_f: []f32, up_f: []f32) void {
    std.debug.assert(sums.len == SwigluAccum.blocksFor(gate_f.len) and up_f.len == gate_f.len);
    const max_f32: f64 = std.math.floatMax(f32);
    for (0..gate_f.len) |j| {
        const block = &sums[j / lanes];
        const lane = j % lanes;
        const norm = block.down_norm2[lane];
        const valid = @as([lanes]f64, block.valid)[lane];
        gate_f[j] = 0;
        up_f[j] = 0;
        if (valid == 0 or !std.math.isFinite(norm) or norm <= 0) continue;
        const factor = norm / valid;
        const gv = factor * @as([lanes]f64, block.gate)[lane];
        const uv = factor * @as([lanes]f64, block.up)[lane];
        gate_f[j] = if (std.math.isNan(gv) or gv <= 0) 0 else if (gv > max_f32) std.math.floatMax(f32) else @floatCast(gv);
        up_f[j] = if (std.math.isNan(uv) or uv <= 0) 0 else if (uv > max_f32) std.math.floatMax(f32) else @floatCast(uv);
    }
}

/// The output scales of weight `w` [in, out] (row-major) under output Fisher `f`, geometric mean 1. A tensor no
/// calibration row reached (`f` all zero) keeps the RMS scales t_j ~ c_j^(1/2).
pub fn scales(w: []const f32, in: usize, out: usize, f: []const f32, t: []f32) void {
    scalesWithConfig(w, in, out, f, t, .{});
}

fn positive(v: f32) f64 {
    return if (std.math.isFinite(v) and v > 0) v else 0;
}

const Scaling = struct {
    cfg: ScaleConfig,
    floor: f64,
    geo: f64 = 1,
    active: bool,

    fn factor(self: Scaling, f: f32) f64 {
        return std.math.pow(f64, positive(f) + self.floor, -self.cfg.power);
    }

    fn value(self: Scaling, c: f64, f: f32) f64 {
        if (!self.active) return @sqrt(c);
        const ratio = self.cfg.max_ratio;
        const g = self.factor(f) / self.geo;
        const adjustment = if (ratio > 1) std.math.clamp(g, 1 / ratio, ratio) else g;
        return std.math.pow(f64, c, 0.25) * adjustment;
    }
};

pub fn scalesWithConfig(w: []const f32, in: usize, out: usize, f: []const f32, t: []f32, cfg: ScaleConfig) void {
    std.debug.assert(w.len == in * out and f.len == out and t.len == out);
    if (out == 0) return;
    var f_sum: f64 = 0;
    for (f) |v| f_sum += positive(v);
    const n_out: f64 = @floatFromInt(out);
    const eff_damp: f64 = if (std.math.isFinite(cfg.damp) and cfg.damp > 0) cfg.damp else 1e-12;
    const raw_floor = eff_damp * f_sum / n_out;
    const floor = if (raw_floor > 0 and std.math.isFinite(raw_floor)) raw_floor else std.math.floatMin(f64);
    var scaling = Scaling{ .cfg = cfg, .floor = floor, .active = f_sum > 0 and cfg.enabled() };
    // Without clipping the common factor cancels in the final normalization. Keep legacy rounding.
    if (scaling.active and cfg.max_ratio > 1) {
        var logs: f64 = 0;
        for (f) |v| logs += @log(scaling.factor(v));
        scaling.geo = @exp(logs / n_out);
    } else if (scaling.active and scaling.floor < 1.0 / std.math.floatMax(f32)) {
        // c^(1/4) can reach sqrt(max_f32). Cancel a larger common factor before the f32 store.
        const largest = scaling.factor(0);
        if (largest > @sqrt(@as(f64, std.math.floatMax(f32)))) scaling.geo = largest;
    }
    var log_sum: f64 = 0;
    var j: usize = 0;
    // Stream adjacent vectors per row to amortize cache-line and TLB misses on wide experts.
    // Each channel still accumulates in row order, including the final partial tile.
    const tile = 256;
    while (j + lanes <= out) {
        const count = @min(tile, out - j) / lanes;
        var sums: [tile / lanes]Lanes = undefined;
        @memset(sums[0..count], @as(Lanes, @splat(0)));
        for (0..in) |i| {
            const row = w[i * out + j ..][0 .. count * lanes];
            for (sums[0..count], 0..) |*acc, b| {
                const x: Lanes = @floatCast(@as(@Vector(lanes, f32), row[b * lanes ..][0..lanes].*));
                acc.* += x * x;
            }
        }
        const n: Lanes = @splat(@as(f64, @floatFromInt(in)));
        for (sums[0..count]) |acc| {
            const c = @max(acc / n, @as(Lanes, @splat(1e-30)));
            inline for (0..lanes) |lane| {
                const v = scaling.value(c[lane], f[j + lane]);
                t[j + lane] = @floatCast(v);
                log_sum += @log(v);
            }
            j += lanes;
        }
    }
    while (j < out) : (j += 1) {
        var c: f64 = 0;
        for (0..in) |i| {
            const v: f64 = w[i * out + j];
            c += v * v;
        }
        c = @max(c / @as(f64, @floatFromInt(in)), 1e-30);
        const v = scaling.value(c, f[j]);
        t[j] = @floatCast(v);
        log_sum += @log(v);
    }
    const g = @exp(log_sum / @as(f64, @floatFromInt(out)));
    for (t) |*v| v.* = @floatCast(@as(f64, v.*) / g);
}

test "fisher: output scales match the reference formula, and an unreached tensor keeps its RMS scales" {
    const t = std.testing;
    const w = [_]f32{ 0.1, -0.2, 0.3, 0.05, 0.4, -0.1, -0.3, 0.1, 0.2, 0.2, 0.0, -0.05 };
    var got: [3]f32 = undefined;
    scales(&w, 4, 3, &.{ 2.0, 0.5, 1.0 }, &got);
    for ([_]f32{ 0.8157222867012024, 1.265568494796753, 0.968661367893219 }, got) |want, have| try t.expectApproxEqRel(want, have, 2e-6);
    scales(&w, 4, 3, &.{ 0, 0, 0 }, &got);
    for ([_]f32{ 0.9374164938926697, 1.1379804611206055, 0.9374164938926697 }, got) |want, have| try t.expectApproxEqRel(want, have, 2e-6);
}

test "fisher: a float32 .npy of the expected shape reads, any other shape or type is refused" {
    const t = std.testing;
    var bytes: [128 + 24]u8 = undefined;
    const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
    @memcpy(bytes[0..6], "\x93NUMPY");
    bytes[6] = 1;
    bytes[7] = 0;
    std.mem.writeInt(u16, bytes[8..10], 118, .little);
    @memset(bytes[10..128], ' ');
    @memcpy(bytes[10..][0..header.len], header);
    bytes[127] = '\n';
    for (0..6) |i| std.mem.writeInt(u32, bytes[128 + i * 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(i))), .little);
    const got = try npyF32(t.allocator, &bytes, &.{ 2, 3 });
    defer t.allocator.free(got);
    try t.expectEqualSlices(f32, &.{ 0, 1, 2, 3, 4, 5 }, got);
    try expectError(error.FisherShapeMismatch, npyF32(t.allocator, &bytes, &.{ 3, 2 }));
    try expectError(error.FisherShapeMismatch, npyF32(t.allocator, &bytes, &.{6}));
    try expectError(error.FisherFileInvalid, npyF32(t.allocator, bytes[0..140], &.{ 2, 3 }));
}

test "fisher: a layer's file that is not there is missing, and one that is not a zip is invalid" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try work.dir.realPath(io, &buf)];
    try expectError(error.FisherFileMissing, loadLayer(t.allocator, io, dir, 3, 2, 4, 4));
    try work.dir.writeFile(io, .{ .sub_path = "fisher-03.npz", .data = "not a zip" });
    try expectError(error.FisherFileInvalid, loadLayer(t.allocator, io, dir, 3, 2, 4, 4));
}

test "fisher: the eight-lane scale accumulation equals the per-column loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(91);
    const r = prng.random();
    const cases = [_][2]usize{
        .{ 0, 0 },     .{ 1, 1 },     .{ 2, 3 },     .{ 3, 7 },     .{ 7, 8 },     .{ 8, 15 },
        .{ 15, 16 },   .{ 16, 17 },   .{ 17, 31 },   .{ 31, 32 },   .{ 32, 33 },   .{ 33, 63 },
        .{ 63, 64 },   .{ 64, 127 },  .{ 127, 128 }, .{ 128, 129 }, .{ 129, 255 }, .{ 256, 384 },
        .{ 257, 265 }, .{ 512, 512 },
    };
    for (cases) |c| {
        const in = c[0];
        const out = c[1];
        const w = try t.allocator.alloc(f32, in * out);
        defer t.allocator.free(w);
        const f = try t.allocator.alloc(f32, out);
        defer t.allocator.free(f);
        const want = try t.allocator.alloc(f32, out);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, out);
        defer t.allocator.free(got);
        for (w) |*v| v.* = r.floatNorm(f32);
        for (f) |*v| v.* = @abs(r.floatNorm(f32));
        scalesScalar(w, in, out, f, want);
        scales(w, in, out, f, got);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "fisher: the eight-lane scales keep an all-zero Fisher and adversarial weights" {
    const t = std.testing;
    const cases = [_][2]usize{ .{ 4, 3 }, .{ 17, 31 }, .{ 33, 64 }, .{ 64, 129 } };
    const specials = [_]f32{
        0.0,               -0.0,              std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,            std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),     1.0,
        -1.0,              0.5,               -0.5,                   3.0,
    };
    for (cases) |c| {
        const in = c[0];
        const out = c[1];
        const w = try t.allocator.alloc(f32, in * out);
        defer t.allocator.free(w);
        const f = try t.allocator.alloc(f32, out);
        defer t.allocator.free(f);
        const want = try t.allocator.alloc(f32, out);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, out);
        defer t.allocator.free(got);
        for (w, 0..) |*v, i| v.* = specials[i % specials.len];
        @memset(f, 0);
        scalesScalar(w, in, out, f, want);
        scales(w, in, out, f, got);
        for (want, got) |x, y| {
            if (std.math.isNan(x) and std.math.isNan(y)) continue;
            try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
        }
    }
}

/// The per-column scalar form `scales` replaced, kept here as the reference.
fn scalesScalar(w: []const f32, in: usize, out: usize, f: []const f32, t: []f32) void {
    var f_sum: f64 = 0;
    for (f) |v| f_sum += v;
    const f_floor = damp * f_sum / @as(f64, @floatFromInt(out));
    var log_sum: f64 = 0;
    for (0..out) |j| {
        var c: f64 = 0;
        for (0..in) |i| {
            const v: f64 = w[i * out + j];
            c += v * v;
        }
        c = @max(c / @as(f64, @floatFromInt(in)), 1e-30);
        const v = if (f_sum > 0) std.math.pow(f64, c, 0.25) * std.math.pow(f64, @as(f64, f[j]) + f_floor, -0.25) else @sqrt(c);
        t[j] = @floatCast(v);
        log_sum += @log(v);
    }
    const g = @exp(log_sum / @as(f64, @floatFromInt(out)));
    for (t) |*v| v.* = @floatCast(@as(f64, v.*) / g);
}

test "fisher: SwiGLU Jacobian squared agrees with central differences for weighted and uniform routes" {
    const z = [_]f32{ -1, 0.5, 2, -0.25 };
    const u = [_]f32{ 0.25, -2, 1, 0.75 };
    const down = [_]f32{ 1, 2, -1, 0.5, 0.25, 1 };
    const eps = 1e-4;
    for ([_]?[]const f32{ null, &.{ 0.5, 0.25 } }) |weights| {
        var fg: [2]f32 = undefined;
        var fu: [2]f32 = undefined;
        swigluLocalFisher(&z, &u, &down, weights, 0, &fg, &fu);
        for (0..2) |j| for (0..2) |side| {
            var sum: f64 = 0;
            for (0..2) |r| {
                const i = r * 2 + j;
                const w: f64 = if (weights) |ws| ws[r] else 1;
                for (down[j * 3 ..][0..3]) |d| {
                    var y: [2]f64 = undefined;
                    for ([_]f64{ eps, -eps }, &y) |delta, *v| {
                        const g = @as(f64, z[i]) + (if (side == 0) delta else 0);
                        const up = @as(f64, u[i]) + (if (side == 1) delta else 0);
                        v.* = w * d * up * g / (1 + @exp(-g));
                    }
                    const grad = (y[0] - y[1]) / (2 * eps);
                    sum += grad * grad;
                }
            }
            try std.testing.expectApproxEqRel(sum / 2, @as(f64, if (side == 0) fg[j] else fu[j]), 1e-6);
        };
    }
}

pub fn writeTestLayer(dir: std.Io.Dir, name_out: []const u8, experts: usize, hidden: usize, inter: usize) !void {
    const a = std.testing.allocator;
    var zip = std.ArrayList(u8).empty;
    defer zip.deinit(a);
    try zip.ensureTotalCapacity(a, experts * (hidden + 2 * inter) * 4 + 1024);
    var central: [3]std.zip.CentralDirectoryFileHeader = undefined;
    const names = [_][]const u8{ "fisher_gate.npy", "fisher_up.npy", "fisher_down.npy" };
    for (names, &central, 0..) |name, *entry, i| {
        const width: usize = if (i == 2) hidden else inter;
        const size = 128 + experts * width * 4;
        var local = std.mem.zeroes(std.zip.LocalFileHeader);
        local.signature = std.zip.local_file_header_sig;
        local.version_needed_to_extract = 20;
        local.filename_len = @intCast(name.len);
        local.compressed_size = @intCast(size);
        local.uncompressed_size = @intCast(size);
        entry.* = std.mem.zeroes(std.zip.CentralDirectoryFileHeader);
        entry.signature = std.zip.central_file_header_sig;
        entry.local_file_header_offset = @intCast(zip.items.len);
        entry.version_needed_to_extract = 20;
        entry.filename_len = local.filename_len;
        entry.compressed_size = local.compressed_size;
        entry.uncompressed_size = local.uncompressed_size;
        zip.appendSliceAssumeCapacity(std.mem.asBytes(&local));
        zip.appendSliceAssumeCapacity(name);
        const data = zip.addManyAsSliceAssumeCapacity(size);
        @memset(data, 0);
        const header = try std.fmt.bufPrint(data[0..128], "\x93NUMPY\x01\x00\x76\x00{{'descr': '<f4', 'fortran_order': False, 'shape': ({d}, {d}), }}", .{ experts, width });
        @memset(data[header.len..127], ' ');
        data[127] = '\n';
        std.mem.writeInt(u32, data[size - 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(i + 1))), .little);
        entry.crc32 = std.hash.Crc32.hash(data);
        const offset = entry.local_file_header_offset + @offsetOf(std.zip.LocalFileHeader, "crc32");
        std.mem.writeInt(u32, zip.items[offset..][0..4], entry.crc32, .little);
    }
    var end = std.mem.zeroes(std.zip.EndRecord);
    end.signature = std.zip.end_record_sig;
    end.record_count_disk = 3;
    end.record_count_total = 3;
    end.central_directory_offset = @intCast(zip.items.len);
    for (&central, names) |*entry, name| {
        zip.appendSliceAssumeCapacity(std.mem.asBytes(entry));
        zip.appendSliceAssumeCapacity(name);
    }
    end.central_directory_size = @intCast(zip.items.len - end.central_directory_offset);
    zip.appendSliceAssumeCapacity(std.mem.asBytes(&end));
    try dir.writeFile(std.testing.io, .{ .sub_path = name_out, .data = zip.items });
}

test "fisher: dsv41 NPZ source expert 383 supplies gate, up and down output scales" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const a = t.allocator;
    try writeTestLayer(tmp.dir, "fisher-07.npz", 384, 5120, 2304);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var layer = try loadLayer(a, t.io, dir, 7, 384, 5120, 2304);
    defer layer.deinit();
    for ([_]source.ProjRole{ .gate, .up, .down }, 0..) |role, i| {
        const f = layer.row(role, 383);
        try t.expectEqual(@as(f32, @floatFromInt(i + 1)), f[f.len - 1]);
        try t.expectEqual(0, layer.row(role, 382)[f.len - 1]);
        const w: [5120]f32 = @splat(1);
        var out: [5120]f32 = undefined;
        scales(w[0..f.len], 1, f.len, f, out[0..f.len]);
        try t.expectApproxEqRel(@sqrt(@sqrt(1 + 100 * @as(f32, @floatFromInt(f.len)))), out[0] / out[f.len - 1], 1e-6);
        try t.expectApproxEqAbs(@as(f64, 0), @log(@as(f64, out[0])) * @as(f64, @floatFromInt(f.len - 1)) + @log(@as(f64, out[f.len - 1])), 0.001);
    }
}

test "fisher: DeepSeek saturation blocks only the clipped branch derivative" {
    var fg: [2]f32 = undefined;
    var fu: [2]f32 = undefined;
    swigluLocalFisher(&.{ 3, 1 }, &.{ 1, -4 }, &.{ 1, 1 }, null, 2, &fg, &fu);
    const capped = 2 / (1 + @exp(@as(f32, -2)));
    try std.testing.expectEqual(0, fg[0]);
    const sigmoid = 1 / (1 + @exp(@as(f32, -1)));
    const dg = -2 * sigmoid * (2 - sigmoid);
    try std.testing.expectApproxEqRel(dg * dg, fg[1], 1e-6);
    try std.testing.expectApproxEqRel(capped * capped, fu[0], 1e-6);
    try std.testing.expectEqual(0, fu[1]);
}

test "fisher: npyF32 refuses negative, NaN and Inf values without leaking" {
    const t = std.testing;
    const bads = [_]f32{ -0.1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (bads) |bad| {
        var bytes: [128 + 16]u8 = undefined;
        const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }";
        @memcpy(bytes[0..6], "\x93NUMPY");
        bytes[6] = 1;
        bytes[7] = 0;
        std.mem.writeInt(u16, bytes[8..10], 118, .little);
        @memset(bytes[10..128], ' ');
        @memcpy(bytes[10..][0..header.len], header);
        bytes[127] = '\n';
        const vals = [_]f32{ 1.0, 2.0, bad, 3.0 };
        for (vals, 0..) |v, i| std.mem.writeInt(u32, bytes[128 + i * 4 ..][0..4], @bitCast(v), .little);
        try expectError(error.FisherFileInvalid, npyF32(t.allocator, &bytes, &.{ 2, 2 }));
    }
}

test "fisher: swigluLocalFisher and scales guard zero-rows, zero-inter, non-finite inputs, and f32 overflow" {
    const t = std.testing;
    // Zero-inter and zero-rows return cleanly without dividing by zero.
    var empty: [0]f32 = .{};
    swigluLocalFisher(&.{}, &.{}, &.{}, null, 10, &empty, &empty);
    var fg2: [2]f32 = .{ 7, 7 };
    var fu2: [2]f32 = .{ 7, 7 };
    swigluLocalFisher(&.{}, &.{}, &.{ 1, 2 }, null, 10, &fg2, &fu2);
    try t.expectEqualSlices(f32, &.{ 0, 0 }, &fg2);
    try t.expectEqualSlices(f32, &.{ 0, 0 }, &fu2);

    // Non-finite inputs (-Inf / NaN / +Inf) are ignored instead of poisoning outputs with NaN.
    var fg: [2]f32 = undefined;
    var fu: [2]f32 = undefined;
    const z_bad = [_]f32{ -std.math.inf(f32), std.math.nan(f32), 1.0, 0.5 };
    const u_bad = [_]f32{ 1.0, 1.0, 2.0, -1.0 };
    const down_ok = [_]f32{ 1.0, 1.0, 2.0, 0.0 };
    swigluLocalFisher(&z_bad, &u_bad, &down_ok, null, 10.0, &fg, &fu);
    var fg_ref: [2]f32 = undefined;
    var fu_ref: [2]f32 = undefined;
    swigluLocalFisher(&.{ 1.0, 0.5 }, &.{ 2.0, -1.0 }, &down_ok, null, 10.0, &fg_ref, &fu_ref);
    for (0..2) |j| {
        try t.expect(std.math.isFinite(fg[j]) and fg[j] >= 0);
        try t.expect(std.math.isFinite(fu[j]) and fu[j] >= 0);
        try t.expectApproxEqRel(fg_ref[j], fg[j], 1e-6);
        try t.expectApproxEqRel(fu_ref[j], fu[j], 1e-6);
    }

    // Extreme magnitudes that overflow f32 saturate to finite floatMax(f32), keeping scales finite with geomean 1.
    const z_big = [_]f32{ 1e15, 1.0 };
    const u_big = [_]f32{ 1e15, 1.0 };
    const down_big = [_]f32{ 1e15, 1.0 };
    swigluLocalFisher(&z_big, &u_big, &down_big, null, 0, &fg, &fu);
    try t.expectEqual(std.math.floatMax(f32), fg[0]);
    try t.expectEqual(std.math.floatMax(f32), fu[0]);
    const w = [_]f32{ 1, 1, 1, 1 };
    var sc: [2]f32 = undefined;
    scales(&w, 2, 2, &fg, &sc);
    for (sc) |v| try t.expect(std.math.isFinite(v) and v > 0);
    try t.expectApproxEqAbs(@as(f64, 0), @log(@as(f64, sc[0])) + @log(@as(f64, sc[1])), 1e-5);

    // Non-finite or negative Fisher entries passed directly to scales never produce NaN.
    const f_poison = [_]f32{ -5.0, std.math.nan(f32), std.math.inf(f32), 2.0 };
    const w4: [8]f32 = @splat(1.0);
    var sc4: [4]f32 = undefined;
    scales(&w4, 2, 4, &f_poison, &sc4);
    var log_sum: f64 = 0;
    for (sc4) |v| {
        try t.expect(std.math.isFinite(v) and v > 0);
        log_sum += @log(@as(f64, v));
    }
    try t.expectApproxEqAbs(@as(f64, 0), log_sum, 1e-5);
}

test "fisher: clamping bounds the centered factor and tempering preserves the weight exponent" {
    const w = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 4 };
    const f = [_]f32{ 1, 1e6, 1, 1e6, 1, 1e6, 1, 1e6, 1 };
    var got: [9]f32 = undefined;
    var want: [9]f32 = undefined;
    scales(&w, 1, 9, &f, &want);
    scalesWithConfig(&w, 1, 9, &f, &got, .{});
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    scalesWithConfig(&w, 1, 9, &f, &got, .{ .max_ratio = 1.5 });
    var sum: f64 = 0;
    for (got) |v| sum += @log(@as(f64, v));
    try std.testing.expectApproxEqAbs(@as(f64, 0), sum / 9, 1e-7);
    try std.testing.expectApproxEqRel(@as(f32, 2.25), got[0] / got[1], 2e-7);
    try std.testing.expectApproxEqRel(@as(f32, 2), got[8] / got[0], 2e-7);
    scalesWithConfig(w[0..8], 1, 8, f[0..8], got[0..8], .{ .max_ratio = 1.5 });
    for (got[0..8]) |v| try std.testing.expect(v >= 1.0 / 1.5 and v <= 1.5);
    try std.testing.expect(got[0] / got[1] <= 2.25);
    scalesWithConfig(&w, 1, 9, &f, &got, .{ .power = 0.1 });
    const floor = damp * (4e6 + 5) / 9;
    try std.testing.expectApproxEqRel(std.math.pow(f64, (1e6 + floor) / (1 + floor), 0.1), @as(f64, got[0] / got[1]), 2e-7);
    try std.testing.expectApproxEqRel(@as(f32, 2), got[8] / got[0], 2e-7);
}

test "fisher: down only and disabled scales preserve the native quantizer path" {
    const cfg = ScaleConfig{ .down_only = true };
    try std.testing.expect(!cfg.applies(.gate) and !cfg.applies(.up) and cfg.applies(.down));
    for ([_]ScaleConfig{ .{ .max_ratio = 1 }, .{ .power = 0 } }) |off| {
        try std.testing.expect(!off.applies(.down) and !off.applies(.gate) and !off.applies(.up));
        var got: [2]f32 = undefined;
        scalesWithConfig(&.{ 1, 4 }, 1, 2, &.{ 1, 1e6 }, &got, off);
        try std.testing.expectEqualSlices(f32, &.{ 0.5, 2 }, &got);
    }
}

fn scalarSwiglu(z: []const f32, u: []const f32, down: []const f32, weights: ?[]const f32, limit: f32, gate_f: []f32, up_f: []f32) void {
    const inter = gate_f.len;
    const rows = z.len / inter;
    const hidden = down.len / inter;
    for (0..inter) |j| {
        var norm: f64 = 0;
        for (down[j * hidden ..][0..hidden]) |v| norm += @as(f64, v) * v;
        var fg: f64 = 0;
        var fu: f64 = 0;
        var valid: usize = 0;
        for (0..rows) |r| {
            const i = r * inter + j;
            const zi = z[i];
            const ui = u[i];
            const wi: f32 = if (weights) |ws| ws[r] else 1;
            if (!std.math.isFinite(zi) or !std.math.isFinite(ui) or !std.math.isFinite(wi)) continue;
            valid += 1;
            const w: f64 = wi;
            const g: f64 = if (limit > 0) @min(zi, limit) else zi;
            const up: f64 = if (limit > 0) std.math.clamp(ui, -limit, limit) else ui;
            const sigmoid = 1 / (1 + @exp(-g));
            const silu = g * sigmoid;
            const dg = w * up * (sigmoid + silu * (1 - sigmoid));
            const du = w * silu;
            if (limit <= 0 or zi < limit) fg += dg * dg;
            if (limit <= 0 or @abs(ui) < limit) fu += du * du;
        }
        const factor = norm / @as(f64, @floatFromInt(valid));
        gate_f[j] = @floatCast(factor * fg);
        up_f[j] = @floatCast(factor * fu);
    }
}

test "fisher: tiled SwiGLU agrees with scalar on partial vectors and clipped weighted rows" {
    const width = 259;
    const rows = 13;
    var z: [width * rows]f32 = undefined;
    var u: [width * rows]f32 = undefined;
    var down: [width * 11]f32 = undefined;
    var weights: [rows]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(47);
    for ([_][]f32{ &z, &u, &down, &weights }) |arr| {
        for (arr) |*x| x.* = rng.random().floatNorm(f32);
    }
    z[2] = std.math.nan(f32);
    u[width - 1] = std.math.inf(f32);
    weights[4] = std.math.nan(f32);
    for ([_]?[]const f32{ null, &weights }) |ws| {
        for ([_]f32{ 0, 0.75 }) |limit| {
            var gate: [width]f32 = undefined;
            var up: [width]f32 = undefined;
            var ref_gate: [width]f32 = undefined;
            var ref_up: [width]f32 = undefined;
            scalarSwiglu(&z, &u, &down, ws, limit, &ref_gate, &ref_up);
            swigluLocalFisher(&z, &u, &down, ws, limit, &gate, &up);
            try std.testing.expectEqualSlices(f32, &ref_gate, &gate);
            try std.testing.expectEqualSlices(f32, &ref_up, &up);

            var sums: [SwigluAccum.blocksFor(width)]SwigluAccum = undefined;
            swigluLocalFisherInit(&sums, &down, width);
            var first: usize = 0;
            while (first < rows) : (first += 5) {
                const end: usize = @min(rows, first + 5);
                swigluLocalFisherAccum(&sums, width, z[first * width .. end * width], u[first * width .. end * width], if (ws) |w| w[first..end] else null, limit);
            }
            swigluLocalFisherFinish(&sums, &ref_gate, &ref_up);
            try std.testing.expectEqualSlices(f32, &gate, &ref_gate);
            try std.testing.expectEqualSlices(f32, &up, &ref_up);
        }
    }
}

test "fisher: normalization survives a common factor beyond f32 range" {
    const w: [9]f32 = @splat(1e36);
    const f: [9]f32 = @splat(1e-42);
    var got: [9]f32 = undefined;
    scalesWithConfig(&w, 1, w.len, &f, &got, .{ .power = 0.5 });
    for (got) |v| try std.testing.expectApproxEqAbs(@as(f32, 1), v, 1e-6);
}

test "fisher: scalesWithConfig with zero or non-positive damp stays finite when some channels have zero Fisher" {
    const t = std.testing;
    const w = [_]f32{ 1.0, 2.0, 0.5, 1.5 };
    const f = [_]f32{ 0.0, 1.0, 0.0, 4.0 };
    for ([_]f64{ 0.0, -0.01, std.math.nan(f64) }) |d| {
        for ([_]f64{ 0.0, 4.0 }) |max_ratio| {
            var got: [4]f32 = undefined;
            scalesWithConfig(&w, 1, 4, &f, &got, .{ .damp = d, .max_ratio = max_ratio });
            var log_sum: f64 = 0;
            for (got) |v| {
                try t.expect(std.math.isFinite(v) and v > 0);
                log_sum += @log(@as(f64, v));
            }
            try t.expectApproxEqAbs(@as(f64, 0), log_sum / 4.0, 1e-5);
        }
    }
}
