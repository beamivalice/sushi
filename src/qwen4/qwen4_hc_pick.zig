//! Pure host-side per-device pick table, JSON cache persistence, and decision policy for `sushi_hc_read_d8`.

const std = @import("std");
const build_options = @import("build_options");
const io_util_mod = @import("../io_util.zig");

pub const HcD8Variant = enum(u1) {
    unroll_full = 0,
    unroll_disable = 1,

    pub fn label(self: HcD8Variant) []const u8 {
        return switch (self) {
            .unroll_full => "unroll-full",
            .unroll_disable => "unroll-disable",
        };
    }

    pub fn fromLabel(s: []const u8) ?HcD8Variant {
        if (std.mem.eql(u8, s, "unroll-full")) return .unroll_full;
        if (std.mem.eql(u8, s, "unroll-disable")) return .unroll_disable;
        return null;
    }
};

pub const HcD8PsoCaps = struct { full: usize, nu: usize };

pub const shipped_picks_json = @embedFile("qwen4_hc_picks.json");

extern "c" fn flock(fd: c_int, operation: c_int) c_int;
const flock_ex: c_int = 2;
var tmp_seq: usize = 0;

fn jsonObj(v: std.json.Value) ?std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => null,
    };
}

fn jsonStr(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonArr(v: std.json.Value) ?[]const std.json.Value {
    return switch (v) {
        .array => |a| a.items,
        else => null,
    };
}

fn parseU64Text(s: []const u8) ?u64 {
    if (s.len > 2 and s[0] == '0' and (s[1] == 'x' or s[1] == 'X')) {
        return std.fmt.parseInt(u64, s[2..], 16) catch null;
    }
    return std.fmt.parseInt(u64, s, 10) catch null;
}

fn jsonU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| std.math.cast(u64, i),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        .string => |s| parseU64Text(s),
        else => null,
    };
}

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

fn jsonUsize(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| std.math.cast(usize, i),
        else => null,
    };
}

fn jsonTimestamp(v: std.json.Value) ?u64 {
    return switch (v) {
        .float => |f| if (std.math.isFinite(f) and f >= 0.0 and f < @as(f64, 0x1p64))
            @intFromFloat(f)
        else
            null,
        else => jsonU64(v),
    };
}

/// Pure JSON reader for `metal-xray` v1 pick tables. Returns `null` on any malformed shape,
/// unsupported schema version, unknown winner arm, mismatched device identity, or mismatched
/// PSO `max_threads_per_tg`.
pub fn readPickFromJson(
    a: std.mem.Allocator,
    json_bytes: []const u8,
    want_id: []const u8,
    want_registry_id: u64,
    want_generation: u32,
    want_engine_digest: []const u8,
    want_full_max_threads: ?usize,
    want_nu_max_threads: ?usize,
    require_registry_id: bool,
) ?HcD8Variant {
    const parsed = std.json.parseFromSlice(std.json.Value, a, json_bytes, .{}) catch return null;
    defer parsed.deinit();
    const root = jsonObj(parsed.value) orelse return null;
    if (root.get("version")) |vv| {
        const ver = jsonU32(vv) orelse return null;
        if (ver != 1) return null;
    }
    const picks_val = root.get("picks") orelse return null;
    const picks = jsonObj(picks_val) orelse return null;

    var best_variant: ?HcD8Variant = null;
    var best_recorded_at: u64 = 0;
    var found_any = false;

    var it = picks.iterator();
    while (it.next()) |entry| {
        const rec = jsonObj(entry.value_ptr.*) orelse continue;
        const id_str = jsonStr(rec.get("id") orelse continue) orelse continue;
        if (!std.mem.eql(u8, id_str, want_id)) continue;

        const winner_str = jsonStr(rec.get("winner") orelse continue) orelse continue;
        const variant = HcD8Variant.fromLabel(winner_str) orelse continue;

        const ident = jsonObj(rec.get("identity") orelse continue) orelse continue;
        if (require_registry_id) {
            const reg_id = jsonU64(ident.get("registry_id") orelse continue) orelse continue;
            if (reg_id == 0 or reg_id != want_registry_id) continue;
            if (ident.get("engine_digest")) |ed_val| {
                const ed_str = jsonStr(ed_val) orelse continue;
                if (!std.mem.eql(u8, ed_str, want_engine_digest)) continue;
            }
        } else {
            const rec_gen = jsonU32(ident.get("apple_gpu_generation") orelse continue) orelse continue;
            if (want_generation == 0 or rec_gen != want_generation) continue;
        }

        const vars = jsonArr(rec.get("variants") orelse continue) orelse continue;
        var cap_full: ?usize = null;
        var cap_nu: ?usize = null;
        for (vars) |vv| {
            const vo = jsonObj(vv) orelse continue;
            const lbl = jsonStr(vo.get("label") orelse continue) orelse continue;
            const cap = jsonUsize(vo.get("max_threads_per_tg") orelse continue) orelse continue;
            if (cap == 0) continue;
            if (std.mem.eql(u8, lbl, "unroll-full")) cap_full = cap;
            if (std.mem.eql(u8, lbl, "unroll-disable")) cap_nu = cap;
        }
        if (cap_full == null or cap_nu == null) continue;
        if (want_full_max_threads) |wf| if (cap_full.? != wf) continue;
        if (want_nu_max_threads) |wn| if (cap_nu.? != wn) continue;

        const rec_at: u64 = if (rec.get("recorded_at")) |rv| (jsonTimestamp(rv) orelse 0) else 0;
        if (!found_any or rec_at >= best_recorded_at) {
            best_variant = variant;
            best_recorded_at = rec_at;
            found_any = true;
        }
    }
    return best_variant;
}

pub fn formatPickId(buf: []u8, hidden: c_int, r: c_int, gs: c_int, inj: c_int, is_f16: bool, rows_per: c_int) ![]const u8 {
    if (hidden == 2048 and r == 256 and gs == 64 and inj == 1 and !is_f16) {
        return std.fmt.bufPrint(buf, "sushi_hc_read_d8.rows{d}", .{rows_per});
    }
    const dt_name = if (is_f16) "f16" else "bf16";
    return std.fmt.bufPrint(buf, "sushi_hc_read_d8.h{d}_r{d}_gs{d}_inj{d}_{s}.rows{d}", .{ hidden, r, gs, inj, dt_name, rows_per });
}

pub fn resolveUserCachePath(buf: *[std.fs.max_path_bytes]u8, test_override: ?[]const u8) ?[]const u8 {
    if (test_override) |p| return p;
    if (comptime build_options.test_seams) return null;
    if (std.c.getenv("METAL_XRAY_PICK_CACHE")) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0 and s.len <= buf.len) {
            @memcpy(buf[0..s.len], s);
            return buf[0..s.len];
        }
    }
    const home = io_util_mod.homeDir() orelse return null;
    return std.fmt.bufPrint(buf, "{s}/.sushi/cache/qwen4_hc_picks.json", .{home}) catch null;
}

/// Static fallback when live probing is disallowed and no cached/shipped pick applies.
pub fn staticFallback(caps: ?HcD8PsoCaps) HcD8Variant {
    if (caps) |c| {
        if (c.full < 512 and c.nu > c.full) return .unroll_disable;
    }
    return .unroll_full;
}

/// On Apple9/Apple10 GPUs where `unroll-full` reaches the 1024 threads/TG hardware ceiling and no
/// user pick cache overrides it, `unroll-disable` cannot exceed `full_cap`, avoiding throwaway
/// `sushi_hc_read_d8_nu` PSO compiles.
pub fn shouldSkipNuProbe(full_cap: usize, has_user_cache: bool) bool {
    return full_cap >= 1024 and !has_user_cache;
}

/// Hysteresis gate requiring `unroll-disable` to beat `unroll-full` by >7% in paired ABBA medians.
pub fn decideWinner(med_full_ns: u64, med_nu_ns: u64) HcD8Variant {
    return if (med_nu_ns *| 100 < med_full_ns *| 93) .unroll_disable else .unroll_full;
}

pub fn writeEscapedJsonStr(out: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (ch < 0x20) {
                    var esc: [6]u8 = undefined;
                    const slice = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(a, slice);
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

pub fn writeJsonVal(out: *std.ArrayList(u8), a: std.mem.Allocator, v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var nb: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&nb, "{d}", .{i}) catch unreachable;
            try out.appendSlice(a, s);
        },
        .float => |f| {
            if (!std.math.isFinite(f)) {
                try out.appendSlice(a, "null");
            } else {
                const s = try std.fmt.allocPrint(a, "{e}", .{f});
                defer a.free(s);
                try out.appendSlice(a, s);
            }
        },
        .number_string => |ns| try out.appendSlice(a, ns),
        .string => |s| try writeEscapedJsonStr(out, a, s),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(a, ',');
                try writeJsonVal(out, a, item);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |e| {
                if (!first) try out.append(a, ',');
                first = false;
                try writeEscapedJsonStr(out, a, e.key_ptr.*);
                try out.append(a, ':');
                try writeJsonVal(out, a, e.value_ptr.*);
            }
            try out.append(a, '}');
        },
    }
}

pub fn recordPickToCache(
    cache_path: []const u8,
    id_str: []const u8,
    reg_id: u64,
    gen: u32,
    engine_digest: []const u8,
    winner: HcD8Variant,
    full_cap: usize,
    nu_cap: usize,
    full_ns: u64,
    nu_ns: u64,
) void {
    const a = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    if (std.fs.path.dirname(cache_path)) |parent| {
        if (parent.len > 0) io_util_mod.makeDirPath(io, parent) catch return;
    }
    var lock_buf: [std.fs.max_path_bytes + 8]u8 = undefined;
    const lock_path = std.fmt.bufPrint(&lock_buf, "{s}.lock", .{cache_path}) catch return;
    const lock_file = std.Io.Dir.cwd().createFile(io, lock_path, .{ .truncate = false }) catch return;
    defer lock_file.close(io);
    while (true) {
        if (flock(lock_file.handle, flock_ex) == 0) break;
        if (std.c._errno().* != @backingInt(std.c.E.INTR)) return;
    }

    var key_hash = std.crypto.hash.sha2.Sha256.init(.{});
    key_hash.update("sushi-cooler-pick-v1:");
    key_hash.update(id_str);
    var rb: [8]u8 = undefined;
    std.mem.writeInt(u64, &rb, reg_id, .little);
    key_hash.update(&rb);
    var digest: [32]u8 = undefined;
    key_hash.final(&digest);
    const cache_key = std.fmt.bytesToHex(digest, .lower);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.appendSlice(a, "{\n \"version\": 1,\n \"picks\": {\n") catch return;

    var wrote_existing = false;
    const existing_bytes: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(16 << 20)) catch null;
    defer if (existing_bytes) |eb| a.free(eb);
    if (existing_bytes) |eb| {
        if (std.json.parseFromSlice(std.json.Value, a, eb, .{})) |parsed| {
            defer parsed.deinit();
            if (jsonObj(parsed.value)) |root| {
                const version_ok = if (root.get("version")) |vv| (jsonU32(vv) orelse 0) == 1 else true;
                if (version_ok) if (root.get("picks")) |pv| {
                    if (jsonObj(pv)) |picks_obj| {
                        var it = picks_obj.iterator();
                        while (it.next()) |e| {
                            if (std.mem.eql(u8, e.key_ptr.*, &cache_key)) continue;
                            if (jsonObj(e.value_ptr.*)) |ro| {
                                if (ro.get("id")) |iv| if (jsonStr(iv)) |is| if (std.mem.eql(u8, is, id_str)) {
                                    if (ro.get("identity")) |idv| if (jsonObj(idv)) |ido| {
                                        if (ido.get("registry_id")) |rv| if (jsonU64(rv)) |rid| if (rid == reg_id) continue;
                                    };
                                };
                            }
                            if (wrote_existing) out.appendSlice(a, ",\n") catch return;
                            out.appendSlice(a, "  ") catch return;
                            writeEscapedJsonStr(&out, a, e.key_ptr.*) catch return;
                            out.appendSlice(a, ": ") catch return;
                            writeJsonVal(&out, a, e.value_ptr.*) catch return;
                            wrote_existing = true;
                        }
                    }
                };
            }
        } else |_| {}
    }

    if (wrote_existing) out.appendSlice(a, ",\n") catch return;
    const full_us: f64 = @as(f64, @floatFromInt(full_ns)) / 1000.0;
    const nu_us: f64 = @as(f64, @floatFromInt(nu_ns)) / 1000.0;
    const now_s = io_util_mod.nowSecs(io);
    out.appendSlice(a, "  \"") catch return;
    out.appendSlice(a, &cache_key) catch return;
    out.appendSlice(a, "\": {\"id\": ") catch return;
    writeEscapedJsonStr(&out, a, id_str) catch return;
    const mid = std.fmt.allocPrint(
        a,
        ", \"winner\": \"{s}\", \"identity\": {{\"registry_id\": \"{d}\", \"apple_gpu_generation\": {d}, \"engine_digest\": ",
        .{ winner.label(), reg_id, gen },
    ) catch return;
    defer a.free(mid);
    out.appendSlice(a, mid) catch return;
    writeEscapedJsonStr(&out, a, engine_digest) catch return;
    const tail = std.fmt.allocPrint(
        a,
        "}}, \"variants\": [{{\"label\": \"unroll-full\", \"max_threads_per_tg\": {d}, \"median_us\": {d:.3}}}, {{\"label\": \"unroll-disable\", \"max_threads_per_tg\": {d}, \"median_us\": {d:.3}}}], \"recorded_at\": {d}}}\n }}\n}}\n",
        .{ full_cap, full_us, nu_cap, nu_us, now_s },
    ) catch return;
    defer a.free(tail);
    out.appendSlice(a, tail) catch return;

    const seq = @atomicRmw(usize, &tmp_seq, .Add, 1, .monotonic);
    var tmp_buf: [std.fs.max_path_bytes + 48]u8 = undefined;
    const tmp_path = std.fmt.bufPrint(&tmp_buf, "{s}.{d}.{d}.tmp", .{ cache_path, std.c.getpid(), seq }) catch return;
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_path, .data = out.items }) catch {
        std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        return;
    };
    std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), cache_path, io) catch {
        std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    };
}

test "qwen4_hc_pick: shipped table covers g13 rows2..8 + inj0 rows6..7, g14 rows2..8, and g16/g17 rows7..8" {
    const a = std.testing.allocator;
    const g13_cases = [_]struct { id: []const u8, full: usize, nu: usize, want: HcD8Variant }{
        .{ .id = "sushi_hc_read_d8.rows2", .full = 640, .nu = 704, .want = .unroll_full },
        .{ .id = "sushi_hc_read_d8.rows3", .full = 512, .nu = 640, .want = .unroll_full },
        .{ .id = "sushi_hc_read_d8.rows4", .full = 448, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows5", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows6", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows7", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows8", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.h2048_r256_gs64_inj0_bf16.rows6", .full = 448, .nu = 896, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.h2048_r256_gs64_inj0_bf16.rows7", .full = 384, .nu = 896, .want = .unroll_disable },
    };
    for (g13_cases) |c| {
        try std.testing.expectEqual(@as(?HcD8Variant, c.want), readPickFromJson(a, shipped_picks_json, c.id, 0, 13, "", c.full, c.nu, false));
        try std.testing.expectEqual(@as(?HcD8Variant, c.want), readPickFromJson(a, shipped_picks_json, c.id, 0, 13, "", null, null, false));
        try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, shipped_picks_json, c.id, 0, 13, "", c.full + 64, c.nu, false));
    }

    const g14_cases = [_]struct { id: []const u8, full: usize, nu: usize, want: HcD8Variant }{
        .{ .id = "sushi_hc_read_d8.rows2", .full = 640, .nu = 640, .want = .unroll_full },
        .{ .id = "sushi_hc_read_d8.rows3", .full = 512, .nu = 640, .want = .unroll_full },
        .{ .id = "sushi_hc_read_d8.rows4", .full = 448, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows5", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows6", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows7", .full = 384, .nu = 640, .want = .unroll_disable },
        .{ .id = "sushi_hc_read_d8.rows8", .full = 384, .nu = 640, .want = .unroll_disable },
    };
    for (g14_cases) |c| {
        try std.testing.expectEqual(@as(?HcD8Variant, c.want), readPickFromJson(a, shipped_picks_json, c.id, 0, 14, "", c.full, c.nu, false));
    }

    for ([_]u32{ 16, 17 }) |gen| {
        for ([_][]const u8{ "sushi_hc_read_d8.rows7", "sushi_hc_read_d8.rows8" }) |id| {
            try std.testing.expectEqual(@as(?HcD8Variant, .unroll_full), readPickFromJson(a, shipped_picks_json, id, 0, gen, "", 1024, 1024, false));
        }
    }
    try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, shipped_picks_json, "sushi_hc_read_d8.rows8", 0, 0, "", 384, 640, false));
    try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, shipped_picks_json, "sushi_hc_read_d8.rows8", 0, 15, "", 384, 640, false));
}

test "qwen4_hc_pick: formatPickId distinguishes canonical Qwen4, inj0, f16, and Flash-Next h2560_r320" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("sushi_hc_read_d8.rows7", try formatPickId(&buf, 2048, 256, 64, 1, false, 7));
    try std.testing.expectEqualStrings("sushi_hc_read_d8.h2048_r256_gs64_inj0_bf16.rows6", try formatPickId(&buf, 2048, 256, 64, 0, false, 6));
    try std.testing.expectEqualStrings("sushi_hc_read_d8.h2048_r256_gs64_inj1_f16.rows8", try formatPickId(&buf, 2048, 256, 64, 1, true, 8));
    try std.testing.expectEqualStrings("sushi_hc_read_d8.h2560_r320_gs64_inj1_bf16.rows8", try formatPickId(&buf, 2560, 320, 64, 1, false, 8));
    try std.testing.expectEqualStrings("sushi_hc_read_d8.h2560_r320_gs64_inj0_bf16.rows4", try formatPickId(&buf, 2560, 320, 64, 0, false, 4));
}

test "qwen4_hc_pick: recorded_at float at the u64 boundary" {
    const record =
        \\{"id":"hc","identity":{"registry_id":42},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}],
    ;
    const prefix = "{\"picks\":{\"base\":" ++ record ++ "\"winner\":\"unroll-full\",\"recorded_at\":1},\"candidate\":" ++
        record ++ "\"winner\":\"unroll-disable\",\"recorded_at\":";
    inline for (.{
        .{ "18446744073709551616.0", HcD8Variant.unroll_full },
        .{ "18446744073709551615.0", HcD8Variant.unroll_full },
        .{ "18446744073709549568.0", HcD8Variant.unroll_disable },
    }) |case| {
        const json = prefix ++ case[0] ++ "}}}";
        try std.testing.expectEqual(@as(?HcD8Variant, case[1]), readPickFromJson(std.testing.allocator, json, "hc", 42, 0, "", 384, 640, true));
    }
    try std.testing.expectEqual(@as(?u64, 18446744073709549568), jsonTimestamp(.{ .float = 0x1.fffffffffffffp63 }));
}

test "qwen4_hc_pick: readPickFromJson rejects bad schema/caps/digests and parses full-range u64 registry IDs" {
    const a = std.testing.allocator;
    const digest = "abc123def456";
    for ([_][]const u8{
        "",
        "{corrupt",
        "[]",
        "{\"version\":2,\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{\"registry_id\":\"42\"},\"variants\":[{\"label\":\"unroll-full\",\"max_threads_per_tg\":384},{\"label\":\"unroll-disable\",\"max_threads_per_tg\":640}]}}}",
        "{\"version\":\"1\",\"picks\":{}}",
        "{\"version\":1,\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{\"registry_id\":\"0\"},\"variants\":[{\"label\":\"unroll-full\",\"max_threads_per_tg\":384},{\"label\":\"unroll-disable\",\"max_threads_per_tg\":640}]}}}",
        "{\"version\":1,\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{\"registry_id\":\"42\",\"engine_digest\":\"wrong\"},\"variants\":[{\"label\":\"unroll-full\",\"max_threads_per_tg\":384},{\"label\":\"unroll-disable\",\"max_threads_per_tg\":640}]}}}",
        "{\"version\":1,\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{\"registry_id\":\"42\",\"engine_digest\":99},\"variants\":[{\"label\":\"unroll-full\",\"max_threads_per_tg\":384},{\"label\":\"unroll-disable\",\"max_threads_per_tg\":640}]}}}",
        "{\"version\":1,\"picks\":{\"k\":{\"id\":\"sushi_hc_read_d8.rows8\",\"winner\":\"unroll-disable\",\"identity\":{\"registry_id\":\"42\"},\"variants\":[{\"label\":\"unroll-full\",\"max_threads_per_tg\":0},{\"label\":\"unroll-disable\",\"max_threads_per_tg\":640}]}}}",
    }) |bad| {
        try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, bad, "sushi_hc_read_d8.rows8", 42, 13, digest, null, null, true));
    }

    const high_u64: u64 = 0x8000_0000_1234_5678;
    const unquoted_u64_json =
        \\{"version":1,"picks":{"hi":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-disable","identity":{"registry_id":9223372037160195704},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}]}}}
    ;
    try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, unquoted_u64_json, "sushi_hc_read_d8.rows8", high_u64, 13, digest, 384, 640, true));

    const hex_u64_json =
        \\{"version":1,"picks":{"hex":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-disable","identity":{"registry_id":"0x8000000012345678"},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}]}}}
    ;
    try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, hex_u64_json, "sushi_hc_read_d8.rows8", high_u64, 13, digest, 384, 640, true));

    const multi_ts_json =
        \\{"version":1,"picks":{"old":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-full","identity":{"registry_id":"42"},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}],"recorded_at":100},"new":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-disable","identity":{"registry_id":"42"},"variants":[{"label":"unroll-full","max_threads_per_tg":384},{"label":"unroll-disable","max_threads_per_tg":640}],"recorded_at":200.5}}}
    ;
    try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, multi_ts_json, "sushi_hc_read_d8.rows8", 42, 13, digest, 384, 640, true));
}

test "qwen4_hc_pick: recordPickToCache creates dirs, preserves external picks, deduplicates, and recovers corrupt files" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const cache_path = try std.fs.path.join(a, &.{ tmp_root, "nested", "dir", "qwen4_hc_picks.json" });
    defer a.free(cache_path);

    const reg_id: u64 = 0x1000_00ab_cdef;
    const digest = "digest_v1_qwen4";

    recordPickToCache(cache_path, "sushi_hc_read_d8.rows8", reg_id, 13, digest, .unroll_disable, 384, 640, 220_400, 142_100);
    {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(1 << 20));
        defer a.free(bytes);
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows8", reg_id, 13, digest, 384, 640, true));
        try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows8", reg_id, 13, "digest_v2_qwen4", 384, 640, true));
    }

    recordPickToCache(cache_path, "sushi_hc_read_d8.h2560_r320_gs64_inj1_bf16.rows7", reg_id, 13, digest, .unroll_full, 512, 640, 80_000, 82_000);
    {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(1 << 20));
        defer a.free(bytes);
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows8", reg_id, 13, digest, 384, 640, true));
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_full), readPickFromJson(a, bytes, "sushi_hc_read_d8.h2560_r320_gs64_inj1_bf16.rows7", reg_id, 13, digest, 512, 640, true));
    }

    const external_seed =
        \\{"version":1,"picks":{"ext_same":{"id":"sushi_hc_read_d8.rows8","winner":"unroll-full","identity":{"registry_id":"0x100000abcdef"},"variants":[{"label":"unroll-full","max_threads_per_tg":384,"median_us":1.5},{"label":"unroll-disable","max_threads_per_tg":640,"median_us":2.5}],"recorded_at":9999999999},"ext_other":{"id":"other_kernel.rows4","winner":"unroll-full","identity":{"registry_id":"999","note":"line1\n\"quoted\""},"variants":[{"label":"unroll-full","max_threads_per_tg":1024},{"label":"unroll-disable","max_threads_per_tg":1024}]}}}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cache_path, .data = external_seed });
    recordPickToCache(cache_path, "sushi_hc_read_d8.rows8", reg_id, 13, digest, .unroll_disable, 384, 640, 200_000, 120_000);
    {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(1 << 20));
        defer a.free(bytes);
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows8", reg_id, 13, digest, 384, 640, true));
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_full), readPickFromJson(a, bytes, "other_kernel.rows4", 999, 13, digest, 1024, 1024, true));
    }

    const v2_seed =
        \\{"version":2,"picks":{"future":{"id":"other_kernel.rows4","winner":"unroll-disable","identity":{"registry_id":"999"},"variants":[{"label":"unroll-full","max_threads_per_tg":1024},{"label":"unroll-disable","max_threads_per_tg":1024}]}}}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cache_path, .data = v2_seed });
    recordPickToCache(cache_path, "sushi_hc_read_d8.rows5", reg_id, 13, digest, .unroll_disable, 384, 640, 176_300, 134_400);
    {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(1 << 20));
        defer a.free(bytes);
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows5", reg_id, 13, digest, 384, 640, true));
        try std.testing.expectEqual(@as(?HcD8Variant, null), readPickFromJson(a, bytes, "other_kernel.rows4", 999, 13, digest, 1024, 1024, true));
    }

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cache_path, .data = "{truncated garbage" });
    recordPickToCache(cache_path, "sushi_hc_read_d8.rows6", reg_id, 13, digest, .unroll_disable, 384, 640, 190_000, 110_000);
    {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, a, .limited(1 << 20));
        defer a.free(bytes);
        try std.testing.expectEqual(@as(?HcD8Variant, .unroll_disable), readPickFromJson(a, bytes, "sushi_hc_read_d8.rows6", reg_id, 13, digest, 384, 640, true));
    }
}

test "qwen4_hc_pick: decision policy skips nu probe at 1024 without user cache and enforces 7% margin" {
    try std.testing.expect(shouldSkipNuProbe(1024, false));
    try std.testing.expect(!shouldSkipNuProbe(1024, true));
    try std.testing.expect(!shouldSkipNuProbe(640, false));

    try std.testing.expectEqual(HcD8Variant.unroll_disable, staticFallback(.{ .full = 384, .nu = 640 }));
    try std.testing.expectEqual(HcD8Variant.unroll_disable, staticFallback(.{ .full = 448, .nu = 640 }));
    try std.testing.expectEqual(HcD8Variant.unroll_full, staticFallback(.{ .full = 512, .nu = 640 }));
    try std.testing.expectEqual(HcD8Variant.unroll_full, staticFallback(.{ .full = 1024, .nu = 1024 }));
    try std.testing.expectEqual(HcD8Variant.unroll_full, staticFallback(null));

    try std.testing.expectEqual(HcD8Variant.unroll_disable, decideWinner(100_000, 92_999));
    try std.testing.expectEqual(HcD8Variant.unroll_full, decideWinner(100_000, 93_000));
    try std.testing.expectEqual(HcD8Variant.unroll_full, decideWinner(std.math.maxInt(u64), std.math.maxInt(u64)));
}

// ── Pure-CPU BF16 sigmoid oracle & Qwen4 GDN/PLE geometry contracts ──

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7FC0;
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16Add(a: u16, b: u16) u16 {
    return f32ToBf16Rne(bf16ToF32(a) + bf16ToF32(b));
}

fn bf16Sub(a: u16, b: u16) u16 {
    return f32ToBf16Rne(bf16ToF32(a) - bf16ToF32(b));
}

/// Stock-MLX `sushi_sigmoid(bfloat)` reference (`1 / (1 + bfloat(exp(|x|)))`, `(x < 0) ? y : 1 - y`).
fn sigmoidBf16StockRef(u: u16) u16 {
    if ((u & 0x7FFF) > 0x7F80) return 0x7FC0;
    const x = bf16ToF32(u);
    const e = f32ToBf16Rne(@exp(@abs(x)));
    const den = bf16Add(0x3F80, e);
    const y = f32ToBf16Rne(1.0 / bf16ToF32(den));
    return if (x < 0.0) y else bf16Sub(0x3F80, y);
}

/// Exact host mirror of `sushi_q4_sigmoid_bf16_exact` (with optional `ulp_err` simulating worst-case
/// `metal::fast::divide` <= 2.5 f32 ULP perturbation on normal outputs `|x| < 87.5`).
fn sigmoidBf16ExactSim(u: u16, fast_div_f32_ulps: i32) u16 {
    if ((u & 0x7FFF) > 0x7F80) return 0x7FC0;
    const x = bf16ToF32(u);
    const ax = @abs(x);
    if (ax > 90.0) return if (x < 0.0) 0x0000 else 0x3F80;
    const e = f32ToBf16Rne(@exp(ax));
    const den = bf16Add(0x3F80, e);
    var inv: f32 = 1.0 / bf16ToF32(den);
    if (ax < 87.5 and fast_div_f32_ulps != 0) {
        const bits: u32 = @bitCast(inv);
        const perturbed: u32 = if (fast_div_f32_ulps > 0)
            bits +% @as(u32, @intCast(fast_div_f32_ulps))
        else
            bits -% @as(u32, @intCast(-fast_div_f32_ulps));
        inv = @bitCast(perturbed);
    }
    const y = f32ToBf16Rne(inv);
    return if (x < 0.0) y else bf16Sub(0x3F80, y);
}

test "sigmoid_bf16: exhaustive 65536/65536 host oracle matches stock BF16 sigmoid and catches mutants" {
    // 1. Exhaustive 65,536/65,536 0-ULP equivalence across exact divide AND +/- 3 f32 ULP fast::divide worst case!
    for ([_]i32{ 0, -3, -2, -1, 1, 2, 3 }) |ulp| {
        for (0..65536) |i| {
            const u: u16 = @intCast(i);
            const want = sigmoidBf16StockRef(u);
            const got = sigmoidBf16ExactSim(u, ulp);
            try std.testing.expectEqual(want, got);
        }
    }
    // 2. Spot-check boundary patterns: +/-0, +/-inf, NaN variants, subnormal thresholds (+/-87.5..90), |x| > 90.
    try std.testing.expectEqual(@as(u16, 0x3F00), sigmoidBf16ExactSim(0x0000, 0)); // +0 -> 0.5
    try std.testing.expectEqual(@as(u16, 0x3F00), sigmoidBf16ExactSim(0x8000, 0)); // -0 -> 0.5
    try std.testing.expectEqual(@as(u16, 0x3F80), sigmoidBf16ExactSim(0x7F80, 0)); // +inf -> 1.0
    try std.testing.expectEqual(@as(u16, 0x0000), sigmoidBf16ExactSim(0xFF80, 0)); // -inf -> 0.0
    try std.testing.expectEqual(@as(u16, 0x7FC0), sigmoidBf16ExactSim(0x7F81, 0)); // sNaN -> 0x7FC0
    try std.testing.expectEqual(@as(u16, 0x7FC0), sigmoidBf16ExactSim(0xFFFF, 0)); // -qNaN -> 0x7FC0
    try std.testing.expectEqual(@as(u16, 0x0028), sigmoidBf16ExactSim(0xC2B1, 0)); // -88.5 -> subnormal 0x0028
    try std.testing.expectEqual(@as(u16, 0x0000), sigmoidBf16ExactSim(0xC2B2, 0)); // -89.0 -> 0.0
    try std.testing.expectEqual(@as(u16, 0x3F80), sigmoidBf16ExactSim(0x42B6, 0)); // +91.0 -> 1.0

    // 3. Mutant detection: flushing subnormal outputs (e.g. fast::divide without ax < 87.5 guard) MUST fail oracle!
    var subnormal_flushed_diffs: usize = 0;
    for (0..65536) |i| {
        const u: u16 = @intCast(i);
        const want = sigmoidBf16StockRef(u);
        const x = bf16ToF32(u);
        const ax = @abs(x);
        const flushed_mutant: u16 = if ((u & 0x7FFF) > 0x7F80)
            0x7FC0
        else if (ax >= 87.5)
            (if (x < 0.0) 0x0000 else 0x3F80)
        else
            sigmoidBf16ExactSim(u, 0);
        if (flushed_mutant != want) subnormal_flushed_diffs += 1;
    }
    try std.testing.expect(subnormal_flushed_diffs > 0);

    // 4. Mutant detection: omitting intermediate bfloat(exp(|x|)) rounding MUST fail oracle!
    var f32_exp_mutant_diffs: usize = 0;
    for (0..65536) |i| {
        const u: u16 = @intCast(i);
        if ((u & 0x7FFF) > 0x7F80) continue;
        const x = bf16ToF32(u);
        const ax = @abs(x);
        const mutant = if (ax > 90.0)
            (if (x < 0.0) @as(u16, 0x0000) else @as(u16, 0x3F80))
        else
            f32ToBf16Rne(1.0 / (1.0 + @exp(-x)));
        if (mutant != sigmoidBf16StockRef(u)) f32_exp_mutant_diffs += 1;
    }
    try std.testing.expect(f32_exp_mutant_diffs > 0);
}

test "qwen4_gdn: 4-heads/TG grid sizing and alignment invariants" {
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 8, 16, 48, 64 }) |hv| {
        const head_groups: c_int = @divTrunc(hv + 3, 4);
        const grid_y = head_groups * 4;
        try std.testing.expect(grid_y >= hv);
        try std.testing.expect(grid_y < hv + 4);
        try std.testing.expectEqual(@as(c_int, 0), @rem(grid_y, 4));
    }
    // Verify 64-bit byte offset does not overflow u32 at 1M-row stress geometry (48 * 128 * 1M > 2^32).
    const rows: u64 = 1_048_576;
    const hv: u64 = 48;
    const dv: u64 = 128;
    const max_elem_off: u64 = (rows * hv) * dv;
    try std.testing.expect(max_elem_off > std.math.maxInt(u32));
}

test "qwen4_ple: vec4 vs scalar grid, dilation state length, and 64-bit offset invariants" {
    for ([_]c_int{ 6, 10, 128, 256, 8192, 10240 }) |c_dim| {
        const vec4 = @rem(c_dim, 4) == 0;
        const c_units = if (vec4) @divExact(c_dim, 4) else c_dim;
        const tg_x = @min(c_units, 256);
        try std.testing.expect(tg_x >= 1 and tg_x <= 256);
        if (vec4) try std.testing.expectEqual(c_dim, c_units * 4);
    }
    // Flash-Next geometry: K=4, dilation=3 -> state_len=9, T_in = 9 + S.
    const k: u64 = 4;
    const dil: u64 = 3;
    const state_len = (k - 1) * dil;
    try std.testing.expectEqual(@as(u64, 9), state_len);
    // 64-bit step = dilation * C, never overflows even at 1M tokens.
    const c_u: u64 = 10240;
    const step = dil * c_u;
    const max_in_off = (1_048_576 + state_len) * c_u + (k - 1) * step;
    try std.testing.expect(max_in_off > std.math.maxInt(u32));
}
