//! On-the-fly load-time TP slicing (byte-exact with `stq-tp-split.py` and `r21e-clean`).
const std = @import("std");

pub const Family = enum { attn, moe, head };

pub const GrainRange = struct { lo: u32, hi: u32 };

pub const Rule = struct { axis: u8, family: Family };

pub const Slice = struct { axis: u8, lo: u32, hi: u32, grains: u32 };

pub const RankSize = struct { rank: u32, size: u32 };

pub const max_peers: usize = 8;
pub const max_wires: usize = 4;

fn envStr(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn envU32(name: [*:0]const u8) ?u32 {
    const s = envStr(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch null;
}

fn forceRingEnv() bool {
    if (envStr("JACCL_RING")) |v| if (std.mem.eql(u8, v, "1")) return true;
    if (envStr("MLX_JACCL_RING")) |v| if (std.mem.eql(u8, v, "1")) return true;
    return false;
}

/// Validates and counts matrix rows from an inline JSON string or file path without importing ibv_shim.
/// Enforces the exact device-matrix schema and mesh/ring topology rules that `jaccl.JacclGroup.init`
/// requires, so load-time weight slicing and TP transport can never silently disagree.
pub fn countDevicesJson(allocator: std.mem.Allocator, raw_or_path: []const u8) !u32 {
    return countDevicesJsonWithTopology(allocator, raw_or_path, forceRingEnv());
}

fn readRegularDevicesFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len) return error.SushiTpDevicesFileError;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.SushiTpDevicesFileError;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.SushiTpDevicesFileError;
    if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.SushiTpDevicesFileError;
    const limit: usize = 1 << 20;
    if (st.size < 0 or @as(u64, @intCast(st.size)) > limit) return error.SushiTpDevicesFileError;
    const buf = try allocator.alloc(u8, @intCast(st.size));
    errdefer allocator.free(buf);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SushiTpDevicesFileError;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return buf;
    return try allocator.realloc(buf, len);
}

fn countDevicesJsonWithTopology(allocator: std.mem.Allocator, raw_or_path: []const u8, force_ring: bool) !u32 {
    const trimmed = std.mem.trim(u8, raw_or_path, " \t\r\n");
    if (trimmed.len == 0) return error.SushiTpInvalidDevices;
    const is_inline = std.mem.startsWith(u8, trimmed, "[");
    const json_text: []const u8 = if (is_inline)
        trimmed
    else
        try readRegularDevicesFile(allocator, trimmed);
    defer if (!is_inline) allocator.free(json_text);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_text, .{}) catch return error.SushiTpInvalidDevices;
    defer parsed.deinit();
    if (parsed.value != .array) return error.SushiTpGeometry;
    const rows = parsed.value.array.items;
    const n = rows.len;
    if (n < 2 or n > max_peers) return error.SushiTpGeometry;

    var counts: [max_peers][max_peers]usize = @splat(@splat(0));
    for (rows, 0..) |row_val, i| {
        if (row_val != .array or row_val.array.items.len != n) return error.SushiTpGeometry;
        for (row_val.array.items, 0..) |entry, j| {
            switch (entry) {
                .null => counts[i][j] = 0,
                .string => |s| {
                    if (i == j or s.len == 0) return error.SushiTpGeometry;
                    counts[i][j] = 1;
                },
                .array => |arr_val| {
                    if (i == j or arr_val.items.len == 0) return error.SushiTpGeometry;
                    for (arr_val.items) |elem| {
                        if (elem != .string or elem.string.len == 0) return error.SushiTpGeometry;
                    }
                    counts[i][j] = arr_val.items.len;
                },
                else => return error.SushiTpGeometry,
            }
        }
    }

    var is_mesh = true;
    var min_wires: usize = std.math.maxInt(usize);
    var max_found: usize = 0;
    for (0..n) |i| {
        for (0..n) |j| {
            const c_len = counts[i][j];
            if (i == j) {
                if (c_len != 0) is_mesh = false;
            } else {
                if (c_len == 0) {
                    is_mesh = false;
                } else {
                    min_wires = @min(min_wires, c_len);
                    max_found = @max(max_found, c_len);
                }
            }
        }
    }
    is_mesh = is_mesh and min_wires >= 1 and min_wires != std.math.maxInt(usize) and max_found <= max_wires;

    const ring_nl = counts[0][n - 1];
    var is_ring = ring_nl >= 1 and ring_nl <= max_wires;
    if (is_ring) {
        for (0..n) |r| {
            const left = (r + n - 1) % n;
            const right = (r + 1) % n;
            if (counts[r][left] != ring_nl or counts[r][right] != ring_nl) {
                is_ring = false;
                break;
            }
        }
    }

    if ((force_ring or !is_mesh) and !is_ring) return error.SushiTpGeometry;
    return @intCast(n);
}

/// Pure-host rank/world-size resolver (CLI overrides > MLX_RANK/MLX_WORLD_SIZE > IBV devices JSON).
/// Fails loudly on malformed/unreadable `--ibv-devices`, world-size mismatch, or `rank >= size`
/// instead of silently falling back to single-node `size = 1`.
pub fn resolveRankSize(rank_ov: ?u32, size_ov: ?u32, ibv_ov: ?[]const u8) !RankSize {
    const rk = rank_ov orelse
        envU32("MLX_RANK") orelse
        envU32("OMPI_COMM_WORLD_RANK") orelse
        envU32("RANK") orelse
        0;
    const explicit_sz = size_ov orelse
        envU32("MLX_WORLD_SIZE") orelse
        envU32("WORLD_SIZE") orelse
        envU32("SLURM_NTASKS");
    if (explicit_sz) |s| {
        if (s == 0) return error.SushiTpGeometry;
    }
    if (ibv_ov) |src| {
        const ibv_sz = try countDevicesJson(std.heap.c_allocator, src);
        if (explicit_sz) |s| {
            if (s != ibv_sz) return error.SushiTpGeometry;
        }
        const final_sz = explicit_sz orelse ibv_sz;
        if (final_sz == 0 or rk >= final_sz) return error.SushiTpGeometry;
        return .{ .rank = rk, .size = final_sz };
    }
    if (explicit_sz) |s| {
        if (s == 1) {
            if (rk >= s) return error.SushiTpGeometry;
            return .{ .rank = rk, .size = 1 };
        }
    }
    const env_ibv = envStr("MLX_IBV_DEVICES") orelse envStr("JACCL_IBV_DEVICES");
    if (env_ibv) |src| {
        const ibv_sz = try countDevicesJson(std.heap.c_allocator, src);
        if (explicit_sz) |s| {
            if (s != ibv_sz) return error.SushiTpGeometry;
        }
        const final_sz = explicit_sz orelse ibv_sz;
        if (final_sz == 0 or rk >= final_sz) return error.SushiTpGeometry;
        return .{ .rank = rk, .size = final_sz };
    }
    if (explicit_sz) |s| {
        if (rk >= s) return error.SushiTpGeometry;
        return .{ .rank = rk, .size = s };
    }
    if (rk >= 1) return error.SushiTpGeometry;
    return .{ .rank = rk, .size = 1 };
}

pub const SlicePlan = struct {
    rank: u32,
    size: u32,
    attn_grains: u32,
    moe_grains: u32,
    head_grains: u32 = 0,
    replicate_drafter_rank0: bool = false,

    pub fn init(r: u32, sz: u32, o_groups: u32, moe_inter: u32) !SlicePlan {
        return initWithVocab(r, sz, o_groups, moe_inter, 0);
    }

    pub fn initWithVocab(r: u32, sz: u32, o_groups: u32, moe_inter: u32, vocab: u32) !SlicePlan {
        return initFull(r, sz, o_groups, moe_inter, vocab, false);
    }

    pub fn initFull(r: u32, sz: u32, o_groups: u32, moe_inter: u32, vocab: u32, replicate_drafter_rank0: bool) !SlicePlan {
        if (sz < 2 or r >= sz or o_groups == 0 or moe_inter == 0 or moe_inter % 128 != 0) return error.SushiTpGeometry;
        const head_grains: u32 = if (vocab > 0 and vocab % 128 == 0 and vocab / 128 >= sz) vocab / 128 else 0;
        const plan: SlicePlan = .{
            .rank = r,
            .size = sz,
            .attn_grains = o_groups,
            .moe_grains = moe_inter / 128,
            .head_grains = head_grains,
            .replicate_drafter_rank0 = replicate_drafter_rank0,
        };
        _ = try plan.attnRange();
        _ = try plan.moeRange();
        if (head_grains > 0) _ = try plan.headRange();
        return plan;
    }

    pub fn attnRange(self: SlicePlan) !GrainRange {
        return grainRange(self.attn_grains, self.rank, self.size);
    }

    pub fn moeRange(self: SlicePlan) !GrainRange {
        return grainRange(self.moe_grains, self.rank, self.size);
    }

    pub fn headRange(self: SlicePlan) !GrainRange {
        if (self.head_grains == 0) return error.SushiTpGeometry;
        return grainRange(self.head_grains, self.rank, self.size);
    }

    pub fn headShardActive(self: SlicePlan) bool {
        return self.head_grains > 0 and self.size > 1;
    }

    pub fn sliceFor(self: SlicePlan, name: []const u8) !?Slice {
        if (self.replicate_drafter_rank0 and self.rank == 0 and std.mem.startsWith(u8, name, "mtp.")) return null;
        const rule = (try ruleFor(name)) orelse return null;
        const grains = switch (rule.family) {
            .attn => self.attn_grains,
            .moe => self.moe_grains,
            .head => if (self.head_grains == 0) return null else self.head_grains,
        };
        const gr = try grainRange(grains, self.rank, self.size);
        return .{ .axis = rule.axis, .lo = gr.lo, .hi = gr.hi, .grains = grains };
    }
};

/// `base, extra = divmod(grains, size)`, first `extra` ranks get `base + 1`, the rest `base`.
pub fn grainRange(grains: u32, r: u32, sz: u32) !GrainRange {
    if (sz == 0 or r >= sz) return error.SushiTpGeometry;
    const base = grains / sz;
    const extra = grains % sz;
    if (base == 0) return error.SushiTpTooFewGrains;
    const lo = r * base + @min(r, extra);
    const count = base + @as(u32, @intFromBool(r < extra));
    return .{ .lo = lo, .hi = lo + count };
}

fn stripDigitsDot(s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    if (i == 0 or i >= s.len or s[i] != '.') return null;
    return s[i + 1 ..];
}

fn stripOptionalGroup(s: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, s, ".g")) {
        return stripDigitsDot(s[2..]) orelse return null;
    }
    if (std.mem.startsWith(u8, s, ".")) return s[1..];
    return null;
}

/// Exact match to `stq-tp-split.py`'s `RULES` + `WHOLE_EXPERT`, plus `.pack`-order `.trellis` fallback on switch_mlp.
pub fn ruleFor(name: []const u8) !?Rule {
    if (std.mem.eql(u8, name, "head.trellis")) return .{ .axis = 1, .family = .head };
    if (std.mem.eql(u8, name, "head.svh") or std.mem.eql(u8, name, "head.weight")) return .{ .axis = 0, .family = .head };

    const layer_tail: ?[]const u8 = if (std.mem.startsWith(u8, name, "layers."))
        stripDigitsDot(name["layers.".len..])
    else if (std.mem.startsWith(u8, name, "mtp."))
        stripDigitsDot(name["mtp.".len..])
    else
        null;

    if (layer_tail) |tail| {
        if (std.mem.startsWith(u8, name, "mtp.") and std.mem.eql(u8, tail, "markov_head.head.weight"))
            return .{ .axis = 0, .family = .head };
        if (std.mem.eql(u8, tail, "attn.wq_b.trellis")) return .{ .axis = 1, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wq_b.svh")) return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.attn_sink")) return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wo_a.trellis") or std.mem.eql(u8, tail, "attn.wo_a.suh") or std.mem.eql(u8, tail, "attn.wo_a.svh"))
            return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "attn.wo_b.trellis") or std.mem.eql(u8, tail, "attn.wo_b.suh"))
            return .{ .axis = 0, .family = .attn };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w1.trellis") or std.mem.eql(u8, tail, "ffn.shared_experts.w3.trellis"))
            return .{ .axis = 1, .family = .moe };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w1.svh") or std.mem.eql(u8, tail, "ffn.shared_experts.w3.svh"))
            return .{ .axis = 0, .family = .moe };
        if (std.mem.eql(u8, tail, "ffn.shared_experts.w2.trellis") or std.mem.eql(u8, tail, "ffn.shared_experts.w2.suh"))
            return .{ .axis = 0, .family = .moe };
    }

    const exp_prefix: ?[]const u8 = if (std.mem.startsWith(u8, name, "model.layers."))
        stripDigitsDot(name["model.layers.".len..])
    else if (std.mem.startsWith(u8, name, "mtp."))
        stripDigitsDot(name["mtp.".len..])
    else
        null;

    if (exp_prefix) |after_idx| {
        const marker = "mlp.switch_mlp.";
        if (std.mem.startsWith(u8, after_idx, marker)) {
            const rest = after_idx[marker.len..];
            if (std.mem.startsWith(u8, rest, "gate_proj") or std.mem.startsWith(u8, rest, "up_proj")) {
                const after_proj = if (std.mem.startsWith(u8, rest, "gate_proj")) rest["gate_proj".len..] else rest["up_proj".len..];
                const leaf = stripOptionalGroup(after_proj) orelse return error.SushiTpUnknownExpertTensor;
                if (std.mem.eql(u8, leaf, "trellis_pm")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "trellis")) return .{ .axis = 2, .family = .moe };
                if (std.mem.eql(u8, leaf, "svh")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "suh")) return null;
                return error.SushiTpUnknownExpertTensor;
            }
            if (std.mem.startsWith(u8, rest, "down_proj")) {
                const after_proj = rest["down_proj".len..];
                const leaf = stripOptionalGroup(after_proj) orelse return error.SushiTpUnknownExpertTensor;
                if (std.mem.eql(u8, leaf, "trellis_pm")) return .{ .axis = 2, .family = .moe };
                if (std.mem.eql(u8, leaf, "trellis")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "suh")) return .{ .axis = 1, .family = .moe };
                if (std.mem.eql(u8, leaf, "svh")) return null;
                return error.SushiTpUnknownExpertTensor;
            }
            return error.SushiTpUnknownExpertTensor;
        }
    }

    if (std.mem.indexOf(u8, name, "switch_mlp") != null) return error.SushiTpUnknownExpertTensor;
    return null;
}

/// Probe the first rank of each distinct combination of local widths.
pub fn probeRank(rank: u32, size: u32, groups: u32, inter_grains: u32, head_grains: u32) bool {
    return rank == 0 or rank == groups % size or rank == inter_grains % size or
        (head_grains >= size and rank == head_grains % size);
}

test "adaptive probes cover each shard width transition and ignore replicated head grains" {
    for (0..4) |i| {
        const r: u32 = @intCast(i);
        try std.testing.expectEqual(true, probeRank(r, 4, 5, 6, 7));
        try std.testing.expectEqual(r == 0, probeRank(r, 4, 8, 12, 3));
        try std.testing.expectEqual(r == 0 or r == 2, probeRank(r, 4, 6, 8, 12));
    }
}

/// Verifies divisibility by `grains` and 128-wide Hadamard alignment.
pub fn validateGrain(name: []const u8, shape: []const u64, ax: u8, grains: u32) !void {
    if (ax >= shape.len or grains == 0) return error.SushiTpGeometry;
    const n = shape[ax];
    if (n == 0 or n % grains != 0) return error.SushiTpGeometry;
    const leaf = if (std.mem.lastIndexOfScalar(u8, name, '.')) |dot| name[dot + 1 ..] else name;
    if (std.mem.eql(u8, leaf, "attn_sink") or std.mem.indexOf(u8, name, ".wo_a.") != null) return;
    const grain = n / grains;
    const width: u64 = if (std.mem.eql(u8, leaf, "trellis_pm") and ax == 1)
        std.math.mul(u64, grain, 32) catch return error.SushiTpGeometry
    else if (std.mem.eql(u8, leaf, "trellis") or std.mem.eql(u8, leaf, "trellis_pm"))
        std.math.mul(u64, grain, 16) catch return error.SushiTpGeometry
    else
        grain;
    if (width % 128 != 0) return error.SushiTpOffHadamardGrid;
}

test "slice_plan: grain ranges, rules, and vocab shards match stq-tp-split.py for TP2 and TP4" {
    const t = std.testing;
    try t.expectEqual(GrainRange{ .lo = 0, .hi = 4 }, try grainRange(8, 0, 2));
    try t.expectEqual(GrainRange{ .lo = 4, .hi = 8 }, try grainRange(8, 1, 2));
    try t.expectEqual(GrainRange{ .lo = 0, .hi = 9 }, try grainRange(18, 0, 2));
    try t.expectEqual(GrainRange{ .lo = 9, .hi = 18 }, try grainRange(18, 1, 2));

    try t.expectEqual(GrainRange{ .lo = 0, .hi = 2 }, try grainRange(8, 0, 4));
    try t.expectEqual(GrainRange{ .lo = 6, .hi = 8 }, try grainRange(8, 3, 4));
    try t.expectEqual(GrainRange{ .lo = 0, .hi = 5 }, try grainRange(18, 0, 4));
    try t.expectEqual(GrainRange{ .lo = 5, .hi = 10 }, try grainRange(18, 1, 4));
    try t.expectEqual(GrainRange{ .lo = 10, .hi = 14 }, try grainRange(18, 2, 4));
    try t.expectEqual(GrainRange{ .lo = 14, .hi = 18 }, try grainRange(18, 3, 4));

    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .attn }), try ruleFor("layers.0.attn.wq_b.trellis"));
    try t.expectEqual(@as(?Rule, .{ .axis = 0, .family = .attn }), try ruleFor("mtp.2.attn.wo_a.suh"));
    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .moe }), try ruleFor("layers.39.ffn.shared_experts.w3.trellis"));
    try t.expectEqual(@as(?Rule, .{ .axis = 0, .family = .moe }), try ruleFor("layers.39.ffn.shared_experts.w2.suh"));
    try t.expectEqual(@as(?Rule, .{ .axis = 1, .family = .moe }), try ruleFor("model.layers.5.mlp.switch_mlp.gate_proj.g2.trellis_pm"));
    try t.expectEqual(@as(?Rule, .{ .axis = 2, .family = .moe }), try ruleFor("mtp.1.mlp.switch_mlp.down_proj.g0.trellis_pm"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("model.layers.5.mlp.switch_mlp.gate_proj.g2.suh"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("model.layers.5.mlp.switch_mlp.down_proj.g2.svh"));
    try t.expectEqual(@as(?Rule, null), try ruleFor("layers.0.attn.wq_a.trellis"));
    try t.expectError(error.SushiTpUnknownExpertTensor, ruleFor("model.layers.0.mlp.switch_mlp.mystery.g0.weight"));

    try t.expectEqual(GrainRange{ .lo = 0, .hi = 505 }, try (try SlicePlan.initWithVocab(0, 2, 8, 1152, 129280)).headRange());
    try t.expectEqual(GrainRange{ .lo = 505, .hi = 1010 }, try (try SlicePlan.initWithVocab(1, 2, 8, 1152, 129280)).headRange());
    try t.expectEqual(GrainRange{ .lo = 0, .hi = 253 }, try (try SlicePlan.initWithVocab(0, 4, 8, 640, 129280)).headRange());
    try t.expectEqual(GrainRange{ .lo = 758, .hi = 1010 }, try (try SlicePlan.initWithVocab(3, 4, 8, 640, 129280)).headRange());

    try validateGrain("head.trellis", &.{ 320, 8080, 96 }, 1, 1010);
    try validateGrain("head.svh", &.{129280}, 0, 1010);
    try validateGrain("head.weight", &.{ 129280, 5120 }, 0, 1010);

    const p4 = try SlicePlan.initWithVocab(2, 4, 8, 640, 129280);
    try t.expectEqual(@as(?Slice, .{ .axis = 1, .lo = 506, .hi = 758, .grains = 1010 }), try p4.sliceFor("head.trellis"));
    try t.expectEqual(@as(?Slice, .{ .axis = 0, .lo = 506, .hi = 758, .grains = 1010 }), try p4.sliceFor("head.svh"));
    try t.expectEqual(@as(?Slice, null), try p4.sliceFor("head.suh"));
}

test "slice_plan: countDevicesJson and resolveRankSize fail loudly on malformed or mismatched ibv-devices" {
    const t = std.testing;
    try t.expectError(error.SushiTpInvalidDevices, countDevicesJson(t.allocator, ""));
    try t.expectError(error.SushiTpInvalidDevices, countDevicesJson(t.allocator, "   "));
    try t.expectError(error.SushiTpInvalidDevices, countDevicesJson(t.allocator, "[not valid json"));
    try t.expectError(error.SushiTpDevicesFileError, countDevicesJson(t.allocator, "/nonexistent/sushi-missing-ibv-devices.json"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[null]]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[1, 2]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[null, \"rdma_en4\"]]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[\"rdma_en4\", \"rdma_en4\"], [\"rdma_en4\", null]]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[null, null], [null, null]]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[null, \"\"], [\"\", null]]"));
    try t.expectError(error.SushiTpGeometry, countDevicesJson(t.allocator, "[[null, [\"a\",\"b\",\"c\",\"d\",\"e\"]], [[\"a\",\"b\",\"c\",\"d\",\"e\"], null]]"));

    const valid_mesh2 = "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]";
    const valid_ring4 =
        \\[[null, "rdma_en2", null, "rdma_en5"],
        \\ ["rdma_en2", null, "rdma_en3", null],
        \\ [null, "rdma_en3", null, "rdma_en4"],
        \\ ["rdma_en5", null, "rdma_en4", null]]
    ;
    const asym_mesh4 =
        \\[[null, ["rdma_en2", "rdma_en3"], "rdma_en4", "rdma_en5"],
        \\ ["rdma_en2", null, "rdma_en4", "rdma_en5"],
        \\ ["rdma_en2", "rdma_en3", null, "rdma_en5"],
        \\ ["rdma_en2", "rdma_en3", "rdma_en4", null]]
    ;
    try t.expectEqual(@as(u32, 2), try countDevicesJson(t.allocator, valid_mesh2));
    try t.expectEqual(@as(u32, 4), try countDevicesJson(t.allocator, valid_ring4));
    try t.expectEqual(@as(u32, 4), try countDevicesJsonWithTopology(t.allocator, asym_mesh4, false));
    try t.expectError(error.SushiTpGeometry, countDevicesJsonWithTopology(t.allocator, asym_mesh4, true));

    // Malformed file on disk must also fail loudly through resolveRankSize.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.json", .data = "{\"not\": \"a matrix\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "good.json", .data = valid_mesh2 });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const bad_path = try std.fmt.allocPrint(t.allocator, "{s}/bad.json", .{dir_buf[0..dir_len]});
    defer t.allocator.free(bad_path);
    const good_path = try std.fmt.allocPrint(t.allocator, "{s}/good.json", .{dir_buf[0..dir_len]});
    defer t.allocator.free(good_path);

    try t.expectError(error.SushiTpGeometry, resolveRankSize(0, null, bad_path));
    try t.expectError(error.SushiTpDevicesFileError, resolveRankSize(0, null, "/nonexistent/sushi-missing-ibv-devices.json"));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(0, 4, good_path));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(2, 2, good_path));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(0, 0, null));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(0, 1, good_path));

    try t.expectEqual(RankSize{ .rank = 1, .size = 2 }, try resolveRankSize(1, null, good_path));
    try t.expectEqual(RankSize{ .rank = 1, .size = 2 }, try resolveRankSize(1, 2, good_path));
    try t.expectEqual(RankSize{ .rank = 0, .size = 1 }, try resolveRankSize(0, 1, null));
}

test "slice_plan: R3W-13 validateGrain rejects zero/overflow and resolveRankSize enforces rank < size for size==1" {
    const t = std.testing;
    try t.expectError(error.SushiTpGeometry, validateGrain("head.svh", &.{0}, 0, 2));
    const huge: u64 = @as(u64, 1) << 60;
    try t.expectError(error.SushiTpGeometry, validateGrain("model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis_pm", &.{ 1, huge, 8, 2, 32 }, 1, 1));
    try t.expectError(error.SushiTpGeometry, validateGrain("head.trellis", &.{ 1, huge, 32 }, 1, 1));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(1, 1, null));
    try t.expectError(error.SushiTpGeometry, resolveRankSize(2, null, null));
}
