//! Helpers the native streamed capture paths share: atomic JSON files, content hashes, the layer-major pause file and
//! the baseline completion record.
const std = @import("std");
const kld = @import("kld.zig");
const fixture = @import("kld_fixture.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub fn json(a: std.mem.Allocator, io: std.Io, directory: []const u8, name: []const u8, value: anytype) !void {
    const raw = try std.json.Stringify.valueAlloc(a, value, .{ .whitespace = .indent_2 });
    defer a.free(raw);
    var dir = try std.Io.Dir.cwd().openDir(io, directory, .{});
    defer dir.close(io);
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{name});
    defer a.free(tmp);
    try dir.writeFile(io, .{ .sub_path = tmp, .data = raw });
    try dir.rename(tmp, dir, name, io);
}

pub fn greedy(row: []const f32) u32 {
    return rowScan(row).chosen;
}

/// What the layer-major captures read off one logits row: is every lane finite, is any lane nonzero,
/// and which token greedy decoding picks. One 8-lane pass instead of three full-vocab walks.
pub const RowScan = struct {
    finite: bool,
    nonzero: bool,
    chosen: u32,
};

/// The fused finiteness / nonzero / argmax scan. The argmax is the scalar's: the first index of the
/// maximum, ties to the lowest index, and a NaN row keeps index 0 (`v > NaN` is false everywhere).
pub fn rowScan(row: []const f32) RowScan {
    const F = @Vector(8, f32);
    const I = @Vector(8, u32);
    const B = @Vector(8, u1);
    const inf: F = @splat(std.math.inf(f32));
    var bad: B = @splat(0);
    var nz: B = @splat(0);
    // Seeded from `row[0]` exactly as the scalar is, so a NaN head keeps index 0.
    var best_v: F = @splat(if (row.len > 0) row[0] else -std.math.inf(f32));
    var best_i: I = @splat(0);
    var lane_base: I = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        // NaN != v, so a NaN lane is caught here too.
        const nan: B = @bitCast(v != v);
        const infinite: B = @bitCast(@abs(v) == inf);
        const zero: B = @bitCast(v != @as(F, @splat(0)));
        bad |= nan | infinite;
        nz |= zero;
        const gt = v > best_v;
        best_i = @select(u32, gt, lane_base, best_i);
        best_v = @select(f32, gt, v, best_v);
        lane_base += @splat(@as(u32, 8));
    }
    var any_bad = @reduce(.Or, bad) != 0;
    var any_nz = @reduce(.Or, nz) != 0;
    var out: u32 = best_i[0];
    var out_v: f32 = best_v[0];
    inline for (1..8) |l| {
        const lv = best_v[l];
        const li = best_i[l];
        if (lv > out_v or (lv == out_v and li < out)) {
            out_v = lv;
            out = li;
        }
    }
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (!std.math.isFinite(v)) any_bad = true;
        if (v != 0) any_nz = true;
        if (v > out_v or (v == out_v and @as(u32, @intCast(i)) < out)) {
            out_v = v;
            out = @intCast(i);
        }
    }
    // `chosen` is the scalar `greedy`'s answer for EVERY row, non-finite included: the callers
    // check `finite` first and error out, but `greedy` itself is still asked about such rows.
    return .{ .finite = !any_bad, .nonzero = any_nz, .chosen = out };
}

pub fn shaHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn inputsSha(prompts: []const fixture.Prompt, inputs: []const []u32) [64]u8 {
    var h = Sha256.init(.{});
    for (prompts, inputs) |p, ids| {
        h.update(std.mem.asBytes(&@as(u64, p.id.len)));
        h.update(p.id);
        h.update(std.mem.asBytes(&@as(u64, ids.len)));
        h.update(std.mem.sliceAsBytes(ids));
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub fn engineSha(a: std.mem.Allocator, io: std.Io) ![64]u8 {
    const path = try std.process.executablePathAlloc(io, a);
    defer a.free(path);
    return @import("update.zig").fileSha256Hex(io, path);
}

pub fn fsyncPath(path: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const fd = std.c.open(try std.fmt.bufPrintSentinel(&buf, "{s}", .{path}, 0), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.LayerMajorSyncFailed;
    defer _ = std.c.close(fd);
    if (std.c.fsync(fd) != 0) return error.LayerMajorSyncFailed;
}

/// While `pause` exists the capture idles between batches, `<pause>.ack` saying so.
pub fn waitWhilePaused(a: std.mem.Allocator, io: std.Io, pause: []const u8, committed: usize, out: *kld.Out) !void {
    if (pause.len == 0) return;
    const cwd = std.Io.Dir.cwd();
    cwd.access(io, pause, .{}) catch return;
    const ack = try std.fmt.allocPrint(a, "{s}.ack", .{pause});
    defer a.free(ack);
    const body = try std.fmt.allocPrint(a, "{{\"committed_windows\":{d}}}\n", .{committed});
    defer a.free(body);
    try cwd.writeFile(io, .{ .sub_path = ack, .data = body });
    out.print("[kld] layer-major paused with {d} windows committed; remove {s} to continue\n", .{ committed, pause });
    while (true) {
        cwd.access(io, pause, .{}) catch break;
        var tick = std.c.timespec{ .sec = 0, .nsec = 250_000_000 };
        _ = std.c.nanosleep(&tick, null);
    }
    cwd.deleteFile(io, ack) catch {};
}

pub fn appendLine(fd: std.c.fd_t, line: []const u8) !void {
    for ([_][]const u8{ line, "\n" }) |part| {
        var done: usize = 0;
        while (done < part.len) {
            const got = std.c.write(fd, part[done..].ptr, part.len - done);
            if (got <= 0) return error.LayerMajorLogWriteFailed;
            done += @intCast(got);
        }
    }
}

pub fn metadataHash(a: std.mem.Allocator, io: std.Io, directory: []const u8, name: []const u8) ![64]u8 {
    var dir = try std.Io.Dir.openDirAbsolute(io, directory, .{});
    defer dir.close(io);
    const bytes = try dir.readFileAlloc(io, name, a, .limited(128 * 1024 * 1024));
    defer a.free(bytes);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    return std.fmt.bytesToHex(hash, .lower);
}

pub fn completeBaseline(a: std.mem.Allocator, io: std.Io, directory: []const u8, count: usize, tokens: u32) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, directory, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "baseline.json", a, .limited(16 * 1024 * 1024));
    defer a.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadBaselineJson;
    const arena = parsed.arena.allocator();
    try parsed.value.object.put(arena, "complete", .{ .bool = true });
    try parsed.value.object.put(arena, "requested_prompt_count", .{ .integer = @intCast(count) });
    try parsed.value.object.put(arena, "completed_prompt_count", .{ .integer = @intCast(count) });
    try parsed.value.object.put(arena, "requested_tokens_per_prompt", .{ .integer = tokens });
    try parsed.value.object.put(arena, "actual_positions", .{ .integer = @intCast(count * tokens) });
    try parsed.value.object.put(arena, "human_truncated", .{ .bool = false });
    try parsed.value.object.put(arena, "quality_scope", .{ .string = "Requested prompt study; full fixed-length capture. The standard release verdict requires sixteen prompts." });
    try json(a, io, directory, "baseline.json", parsed.value);
}

pub fn jsonNumber(value: std.json.Value) !f64 {
    return switch (value) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.NotANumber,
    };
}

/// The scalar `greedy` the fused scan must reproduce.
fn greedyScalar(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// The three-pass scalar scan `rowScan` fuses.
fn rowScanScalar(row: []const f32) RowScan {
    var finite = true;
    var nonzero = false;
    for (row) |v| {
        if (!std.math.isFinite(v)) finite = false;
        nonzero = nonzero or v != 0;
    }
    return .{ .finite = finite, .nonzero = nonzero, .chosen = greedyScalar(row) };
}

test "rowScan: the fused 8-lane pass matches the three scalar passes over edge lengths and adversarial rows" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x2c1e_9f04);
    const rnd = prng.random();
    for (lens) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);
        for (0..7) |kind| {
            for (row, 0..) |*x, i| {
                x.* = switch (kind) {
                    0 => rnd.floatNorm(f32) * 2.5,
                    1 => @floatFromInt(rnd.intRangeAtMost(i32, -3, 3)),
                    2 => 0.0, // all zero: nonzero is false
                    3 => -1.0,
                    4 => std.math.nan(f32),
                    5 => std.math.inf(f32),
                    else => if (i % 2 == 0) 1.5 else -2.5,
                };
            }
            if (kind == 3 and n > 0) row[n - 1] = 7.5;
            if (kind == 4 and n > 3) row[3] = 1.0; // a NaN head, a finite tail
            try t.expectEqual(rowScanScalar(row), rowScan(row));
            try t.expectEqual(greedyScalar(row), greedy(row));
        }
    }
    // Ties go to the lowest index, and a NaN head keeps index 0.
    const ties = [_]f32{ 1.0, 3.0, 3.0, 3.0, 2.0 };
    try t.expectEqual(@as(u32, 1), greedy(&ties));
    const nan_head = [_]f32{ std.math.nan(f32), 1.0, 2.0 };
    try t.expectEqual(@as(u32, 0), greedy(&nan_head));
    try t.expect(!rowScan(&nan_head).finite);
    try t.expectEqual(@as(u32, 0), greedy(&[_]f32{}));
    // A non-finite lane AFTER the head: `chosen` is still the scalar greedy answer, never 0.
    const nan_tail = [_]f32{ 1.0, 5.0, std.math.nan(f32) };
    try t.expectEqual(@as(u32, 1), greedy(&nan_tail));
    try t.expectEqual(@as(u32, 1), rowScan(&nan_tail).chosen);
    try t.expect(!rowScan(&nan_tail).finite);
    const neg_inf_tail = [_]f32{ 1.0, 5.0, -std.math.inf(f32) };
    try t.expectEqual(@as(u32, 1), greedy(&neg_inf_tail));
    try t.expect(!rowScan(&neg_inf_tail).finite);
    // A NaN lane inside a full 8-lane block, past the head: NaN never wins, so 5.0 at index 1 does.
    const nan_block = [_]f32{ 1.0, 5.0, 2.0, 3.0, std.math.nan(f32), 4.0, 0.5, -1.0 };
    try t.expectEqual(@as(u32, 1), greedy(&nan_block));
    try t.expectEqual(@as(u32, 1), rowScan(&nan_block).chosen);
    try t.expect(!rowScan(&nan_block).finite);
    try t.expect(rowScan(&nan_block).nonzero);
    // A +inf lane does win: it is the maximum, and it still reports the row non-finite.
    const inf_block = [_]f32{ 1.0, 5.0, 2.0, 3.0, std.math.inf(f32), 4.0, 0.5, -1.0 };
    try t.expectEqual(@as(u32, 4), greedy(&inf_block));
    try t.expectEqual(@as(u32, 4), rowScan(&inf_block).chosen);
    try t.expect(!rowScan(&inf_block).finite);
    try t.expect(rowScan(&inf_block).nonzero);
}
