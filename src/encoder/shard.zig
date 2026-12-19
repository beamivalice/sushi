const std = @import("std");
const api = @import("sushi_exl3");
const format = api.format;
const st = @import("safetensors.zig");
const metal_ctx = @import("metal_ctx.zig");
const metal_search = @import("metal_search.zig");
const expectError = @import("test_expect.zig").expectError;

pub const trunk_prefix = "language_model.model";
pub const mtp_prefix = "language_model.mtp";

pub const Bank = struct {
    experts: usize,
    in_features: usize,
    out_features: usize,
    trellis: []const u16,
    suh: []const u16,
    svh: []const u16,
};

pub const Layer = struct {
    gate: Bank,
    up: Bank,
    down: Bank,
    rate: format.Rate,
    dec: format.Decode,
    provenance: []const [2][]const u8 = &.{},
};

pub fn shardFileName(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "layer-{d}.safetensors", .{layer});
}

pub fn mtpShardFileName(buf: []u8, layer: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "mtp-{d}.safetensors", .{layer});
}

/// Maximum JSON length `writeLayer` formats into `quant_buf` for any shipped codebook table.
pub const max_quant_json_len: usize = blk: {
    var max_name: usize = 0;
    for (api.codebook_tables.tables) |tb| max_name = @max(max_name, tb.name.len);
    // `{"format":"stq","k":2.875,"codebook":"pair1","window":16,"codebook_table":"<name>","codebook_digest":"<8hex>"}`
    break :blk 128 + max_name;
};

fn validateDecode(dec: format.Decode) !void {
    if (dec.codebook != .pair1 and dec.codebook != .spec1) return error.CodebookUnsupported;
    if (dec.table) |tid| {
        if (api.codebook_tables.tableAt(tid, dec.codebook) == null) return error.CodebookUnsupported;
    }
}

/// Writes `layer-{d}.safetensors` (`mtp-{d}.safetensors` for the MTP head) for a qwen4_exp bank; `prefix` is
/// `language_model.model` or `language_model.mtp`.
/// Does not touch `config.json`. Returns the `expert_quant` object, copied into `quant_buf`, for
/// the pack assembler to merge. A crash leaves the temp name, never a truncated shard.
pub fn writeLayer(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, layer: u32, banks: Layer, quant_buf: []u8) ![]const u8 {
    try validateDecode(banks.dec);
    var k_buf: [16]u8 = undefined;
    const quant_json = if (banks.dec.table) |tid| blk: {
        const tb = &api.codebook_tables.tables[tid];
        break :blk try std.fmt.bufPrint(quant_buf, "{{\"format\":\"{s}\",\"k\":{s},\"codebook\":\"{s}\",\"window\":{f},\"codebook_table\":\"{s}\",\"codebook_digest\":\"{s}\"}}", .{
            formatName(banks.dec.codebook),
            banks.rate.kText(&k_buf),
            @tagName(banks.dec.codebook),
            std.json.fmt(banks.dec.window.jsonValue(), .{}),
            tb.name,
            tb.digest,
        });
    } else try std.fmt.bufPrint(quant_buf, "{{\"format\":\"{s}\",\"k\":{s},\"codebook\":\"{s}\",\"window\":{f}}}", .{
        formatName(banks.dec.codebook),
        banks.rate.kText(&k_buf),
        @tagName(banks.dec.codebook),
        std.json.fmt(banks.dec.window.jsonValue(), .{}),
    });
    const one = [_]Group{.{ .banks = .{ banks.gate, banks.up, banks.down }, .rates = @splat(banks.rate) }};
    try writeShard(allocator, io, dir, prefix, layer, &one, false, banks.dec, banks.provenance);
    return quant_json;
}

/// One rate group of a layer: gate, up and down banks over the same experts, each at its own rate.
pub const Group = struct {
    banks: [3]Bank,
    rates: [3]format.Rate,
};

/// Writes a layer as rate groups (`<proj>.gN.<part>`, docs/pack-format.md), groups in the order given.
pub fn writeGroups(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, layer: u32, groups: []const Group, dec: format.Decode, provenance: []const [2][]const u8) !void {
    if (groups.len == 0 or groups.len > api.group_layout.max_groups) return error.BankShape;
    try writeShard(allocator, io, dir, prefix, layer, groups, true, dec, provenance);
}

/// The `expert_quant.format` a codebook's pack names (all bento-encoded packs are STQ).
pub fn formatName(cb: format.Codebook) []const u8 {
    _ = cb;
    return "stq";
}

/// Where a bank set's tensors live: `{nest}.mlp.switch_mlp.<proj>[.gN].<part>` in the shard `file`. `pair_major` writes the
/// trellis as `trellis_pm` on 16 KiB pages (docs/pack-format.md#tile-order); the pack order is the default.
pub const Naming = struct { nest: []const u8, file: []const u8, pair_major: bool = false };

/// `writeGroups` under a caller's names (DeepSeek-V4.1: `model.layers.{L}` and the DSpark stages' `mtp.{i}`).
pub fn writeGroupsNamed(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, naming: Naming, groups: []const Group, dec: format.Decode, provenance: []const [2][]const u8) !void {
    if (groups.len == 0 or groups.len > api.group_layout.max_groups) return error.BankShape;
    for (naming.nest) |c| if (!nameChar(c)) return error.PrefixMismatch;
    try writeNamed(allocator, io, dir, naming, groups, true, dec, provenance);
}

fn writeShard(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, layer: u32, groups: []const Group, named: bool, dec: format.Decode, provenance: []const [2][]const u8) !void {
    if (!prefixOk(prefix)) return error.PrefixMismatch;
    var name_buf: [64]u8 = undefined;
    const final_name = if (std.mem.eql(u8, prefix, mtp_prefix)) try mtpShardFileName(&name_buf, layer) else try shardFileName(&name_buf, layer);
    var nest_buf: [96]u8 = undefined;
    const nest = try std.fmt.bufPrint(&nest_buf, "{s}.layers.{d}", .{ prefix, layer });
    try writeNamed(allocator, io, dir, .{ .nest = nest, .file = final_name }, groups, named, dec, provenance);
}

fn writeNamed(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, naming: Naming, groups: []const Group, named: bool, dec: format.Decode, provenance: []const [2][]const u8) !void {
    try validateDecode(dec);
    if (dec.codebook != .pair1 and (dec.window == .w16_18 or dec.window.bits() < 12 or dec.window.bits() > 16)) return error.WindowUnsupported;
    if (dec.codebook == .pair1 and dec.window != .w16 and dec.window != .w18 and dec.window != .w16_18) return error.WindowUnsupported;
    for (groups) |g| for (g.banks, g.rates) |b, rate| {
        if (dec.codebook == .pair1 and (format.pair1Pair(rate) == null or (dec.window == .w18 and rate.n < 44))) return error.RateUnsupported;
        if (rate.n % 2 != 0 or rate.n < format.Rate.min_n or rate.n > format.Rate.max_n) return error.RateUnsupported;
        if (!bankOk(b, rate) or b.experts != g.banks[0].experts) return error.BankShape;
    };
    const final_name = naming.file;
    if (dir.statFile(io, final_name, .{})) |_| return error.ShardExists else |_| {}

    const file_bytes = try packShard(allocator, naming, groups, named, dec, provenance);
    defer allocator.free(file_bytes);
    var tmp_name_buf: [80]u8 = undefined;
    const tmp_name = try std.fmt.bufPrint(&tmp_name_buf, ".{s}.tmp", .{final_name});
    try writeFileChunked(io, dir, tmp_name, file_bytes, write_chunk);
    publish(io, dir, tmp_name, final_name) catch |err| {
        if (!keepTemp(err)) dir.deleteFile(io, tmp_name) catch {};
        return err;
    };
}

/// macOS refuses one write of 2 GiB or more (EINVAL), and a DeepSeek layer's shard is over 3 GB.
const write_chunk: usize = 1 << 30;

/// F_FULLFSYNC flushes through the drive's volatile write cache on macOS; fsync is the fallback
/// for volumes that refuse F_FULLFSYNC.
pub fn fullSync(fd: std.c.fd_t) !void {
    if (!@import("builtin").is_test and std.c.fcntl(fd, std.c.F.FULLFSYNC) == 0) return;
    if (std.c.fsync(fd) != 0) return error.SyncFailed;
}

/// Flushes a directory entry update (rename/link) to stable storage.
pub fn fullSyncDir(dir: std.Io.Dir) !void {
    try fullSync(dir.handle);
}

var atomic_tmp_seq: std.atomic.Value(u64) = .init(0);

/// Writes `data` atomically into `dir/file_name` via a unique exclusively created staging file,
/// syncing both file data and the parent directory entry so sudden power loss never leaves a
/// truncated file. Never follows a pre-existing symlink at `.{file_name}.tmp`, preserves
/// `error.IsDir` when `.{file_name}.tmp` is a directory, and avoids races between concurrent
/// writers or stale regular `.tmp` files left by interrupted runs.
pub fn writeAtomicSynced(io: std.Io, dir: std.Io.Dir, file_name: []const u8, data: []const u8) !void {
    var base_tmp_buf: [256]u8 = undefined;
    const base_tmp = try std.fmt.bufPrint(&base_tmp_buf, ".{s}.tmp", .{file_name});
    if (dir.statFile(io, base_tmp, .{ .follow_symlinks = false })) |stat| {
        switch (stat.kind) {
            .directory => return error.IsDir,
            .file => {},
            else => return error.PathAlreadyExists,
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    const pid: u64 = @intCast(std.c.getpid());
    var tmp_buf: [256]u8 = undefined;
    var tmp_name: []const u8 = "";
    var file: std.Io.File = undefined;
    var attempts: usize = 0;
    while (true) : (attempts += 1) {
        const seq = atomic_tmp_seq.fetchAdd(1, .monotonic);
        tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.{d}.{d}.tmp", .{ file_name, pid, seq });
        file = dir.createFile(io, tmp_name, .{ .exclusive = true }) catch |err| switch (err) {
            error.PathAlreadyExists => {
                if (attempts >= 64) return err;
                continue;
            },
            else => return err,
        };
        break;
    }
    errdefer dir.deleteFile(io, tmp_name) catch {};
    {
        defer file.close(io);
        try writeAllChunked(io, file, data, write_chunk);
    }
    try dir.rename(tmp_name, dir, file_name, io);
    try fullSyncDir(dir);
}

fn writeAllChunked(io: std.Io, file: std.Io.File, bytes: []const u8, chunk: usize) !void {
    var at: usize = 0;
    while (at < bytes.len) : (at += chunk) try file.writeStreamingAll(io, bytes[at..][0..@min(chunk, bytes.len - at)]);
    try fullSync(file.handle);
}

fn writeFileChunked(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, bytes: []const u8, chunk: usize) !void {
    var file = try dir.createFile(io, sub_path, .{});
    defer file.close(io);
    try writeAllChunked(io, file, bytes, chunk);
}

fn prefixOk(prefix: []const u8) bool {
    if (!std.mem.eql(u8, prefix, trunk_prefix) and !std.mem.eql(u8, prefix, mtp_prefix)) return false;
    for (prefix) |c| if (!nameChar(c)) return false;
    return true;
}

fn nameChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '.';
}

fn bankOk(bank: Bank, rate: format.Rate) bool {
    if (bank.experts == 0 or bank.in_features == 0 or bank.out_features == 0) return false;
    if (bank.in_features % 128 != 0 or bank.out_features % 128 != 0) return false;
    const tiles = (bank.in_features / 16) * (bank.out_features / 16);
    if (tiles == 0) return false;
    return bank.trellis.len == bank.experts * tiles * rate.n and
        bank.suh.len == bank.experts * bank.in_features and
        bank.svh.len == bank.experts * bank.out_features;
}

fn publish(io: std.Io, dir: std.Io.Dir, tmp_name: []const u8, final_name: []const u8) !void {
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try dir.realPath(io, &dir_buf);
    const dir_path = dir_buf[0..dir_len];
    var tmp_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var final_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_path_buf, "{s}/{s}", .{ dir_path, tmp_name });
    const final_path = try std.fmt.bufPrint(&final_path_buf, "{s}/{s}", .{ dir_path, final_name });
    var tmp_z: [std.fs.max_path_bytes + 1]u8 = undefined;
    var final_z: [std.fs.max_path_bytes + 1]u8 = undefined;
    @memcpy(tmp_z[0..tmp_path.len], tmp_path);
    tmp_z[tmp_path.len] = 0;
    @memcpy(final_z[0..final_path.len], final_path);
    final_z[final_path.len] = 0;
    if (std.c.link(tmp_z[0..tmp_path.len :0].ptr, final_z[0..final_path.len :0].ptr) != 0) return linkFailure(std.c._errno().*);
    dir.deleteFile(io, tmp_name) catch {};
    try fullSyncDir(dir);
}

fn linkFailure(errno: c_int) error{ ShardExists, PublishFailed }!void {
    return if (errno == @backingInt(std.c.E.EXIST)) error.ShardExists else error.PublishFailed;
}

fn keepTemp(err: anyerror) bool {
    return err == error.PublishFailed;
}

/// The page a pair-major trellis starts on, in the file, and the pad tensors' name prefix: the layout rule of `sushi repack`
/// (`src/dsv41/repack.zig`), kept here until the two share it.
pub const page: usize = api.group_layout.page;
pub const pad_prefix = api.group_layout.pad_prefix;

fn packShard(allocator: std.mem.Allocator, naming: Naming, groups: []const Group, named: bool, dec: format.Decode, provenance: []const [2][]const u8) ![]u8 {
    const nest = naming.nest;
    const pm = naming.pair_major;
    const proj_names = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var narrowest = format.Rate{ .n = format.Rate.max_n };
    var widest = format.Rate{ .n = 0 };
    for (groups) |g| for (g.rates) |r| {
        narrowest.n = @min(narrowest.n, r.n);
        widest.n = @max(widest.n, r.n);
    };
    var k_buf: [16]u8 = undefined;
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    const high = dec.window.effectiveForRate(widest);
    const stamp = if (high == dec.window.effectiveForRate(narrowest)) high else dec.window;
    try header.print(allocator, "{{\"__metadata__\":{{\"format\":\"{s}\",\"k\":\"{s}\",\"codebook\":\"{s}\",\"window\":\"{s}\"", .{ formatName(dec.codebook), widest.kText(&k_buf), @tagName(dec.codebook), stamp.text() });
    for (provenance) |pair| {
        try header.print(allocator, ",{f}:{f}", .{ std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
    }
    if (pm) try header.appendSlice(allocator, ",\"tile_order\":\"pair_major\"");
    try header.appendSlice(allocator, "}");
    var payload = std.ArrayList(u8).empty;
    defer payload.deinit(allocator);
    var offset: usize = 0;
    var pads: usize = 0;
    const stem = if (std.mem.endsWith(u8, naming.file, ".safetensors")) naming.file[0 .. naming.file.len - ".safetensors".len] else naming.file;
    for (proj_names, 0..) |proj_name, p| for (groups, 0..) |g, gi| {
        const bank = g.banks[p];
        const parts = [_]struct { part: []const u8, dtype: []const u8, rank: usize, bytes: []const u8, d1: usize }{
            .{ .part = "trellis", .dtype = "U16", .rank = 4, .bytes = std.mem.sliceAsBytes(bank.trellis), .d1 = bank.in_features / 16 },
            .{ .part = "suh", .dtype = "F16", .rank = 2, .bytes = std.mem.sliceAsBytes(bank.suh), .d1 = bank.in_features },
            .{ .part = "svh", .dtype = "F16", .rank = 2, .bytes = std.mem.sliceAsBytes(bank.svh), .d1 = bank.out_features },
        };
        for (parts) |part| {
            const permute = pm and part.rank == 4;
            if (permute and offset % page != 0) {
                // A gap of zeros that the index lists, so safetensors readers see no hole.
                const gap = page - offset % page;
                try header.print(allocator, ",\"{s}{s}.{d}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ pad_prefix, stem, pads, gap, offset, offset + gap });
                try payload.appendNTimes(allocator, 0, gap);
                offset += gap;
                pads += 1;
            }
            try header.appendSlice(allocator, ",\"");
            try header.appendSlice(allocator, nest);
            try header.appendSlice(allocator, ".mlp.switch_mlp.");
            try header.appendSlice(allocator, proj_name);
            if (named) try header.print(allocator, ".g{d}", .{gi});
            try header.appendSlice(allocator, ".");
            try header.appendSlice(allocator, part.part);
            if (permute) try header.appendSlice(allocator, "_pm");
            try header.appendSlice(allocator, "\":{\"dtype\":\"");
            try header.appendSlice(allocator, part.dtype);
            if (permute) {
                try header.print(allocator, "\",\"shape\":[{d},{d},{d},2,{d}", .{ bank.experts, bank.out_features / 32, part.d1, g.rates[p].n });
            } else {
                try header.print(allocator, "\",\"shape\":[{d},{d}", .{ bank.experts, part.d1 });
                if (part.rank == 4) try header.print(allocator, ",{d},{d}", .{ bank.out_features / 16, g.rates[p].n });
            }
            const end = offset + part.bytes.len;
            try header.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
            if (permute) {
                // Each expert's `[IT][OT][n]` tiles become `[OT/2][IT][2][n]`.
                const it = bank.in_features / 16;
                const ot = bank.out_features / 16;
                const per = it * ot * g.rates[p].n * 2;
                const at = payload.items.len;
                try payload.resize(allocator, at + part.bytes.len);
                for (0..bank.experts) |e| {
                    api.group_layout.tileMajor(u8, payload.items[at + e * per ..][0..per], part.bytes[e * per ..][0..per], it, ot, g.rates[p].n * 2);
                }
            } else try payload.appendSlice(allocator, part.bytes);
            offset = end;
        }
    };
    try header.appendSlice(allocator, "}");
    // The data start is 8-byte aligned, or on a page when the trellis tiles must be.
    const align_to: usize = if (pm) page else 8;
    while ((8 + header.items.len) % align_to != 0) try header.append(allocator, ' ');
    var file = std.ArrayList(u8).empty;
    errdefer file.deinit(allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.items.len, .little);
    try file.appendSlice(allocator, &len_buf);
    try file.appendSlice(allocator, header.items);
    try file.appendSlice(allocator, payload.items);
    return file.toOwnedSlice(allocator);
}

fn fillBank(allocator: std.mem.Allocator, prng: *std.Random.DefaultPrng, experts: usize, in_features: usize, out_features: usize, rate: format.Rate) !Bank {
    const tiles_in = in_features / 16;
    const tiles_out = out_features / 16;
    const n = rate.n;
    const trellis = try allocator.alloc(u16, experts * tiles_in * tiles_out * n);
    const suh = try allocator.alloc(u16, experts * in_features);
    const svh = try allocator.alloc(u16, experts * out_features);
    for (suh, 0..) |*v, i| v.* = format.f32ToF16Bits(0.25 + @as(f32, @floatFromInt(i)) * 0.01);
    for (svh, 0..) |*v, i| v.* = format.f32ToF16Bits(-0.5 - @as(f32, @floatFromInt(i)) * 0.01);
    prng.random().bytes(std.mem.sliceAsBytes(trellis));
    return .{ .experts = experts, .in_features = in_features, .out_features = out_features, .trellis = trellis, .suh = suh, .svh = svh };
}

fn reconstructExpert(allocator: std.mem.Allocator, bank: Bank, expert: usize, rate: format.Rate, dec: format.Decode) ![]u16 {
    const tiles = (bank.in_features / 16) * (bank.out_features / 16);
    const trellis = bank.trellis[expert * tiles * rate.n ..][0 .. tiles * rate.n];
    const suh = bank.suh[expert * bank.in_features ..][0..bank.in_features];
    const svh = bank.svh[expert * bank.out_features ..][0..bank.out_features];
    const out = try allocator.alloc(u16, bank.in_features * bank.out_features);
    try format.reconstructPublic(allocator, trellis, suh, svh, bank.in_features, bank.out_features, rate, dec, out);
    return out;
}

test "shard: serialization and offsets round-trip through the loader and the engine decoder" {
    const t = std.testing;
    const io = t.io;
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") };
    var prng = std.Random.DefaultPrng.init(19);
    const gate = try fillBank(t.allocator, &prng, 2, 128, 128, rate);
    defer t.allocator.free(gate.trellis);
    defer t.allocator.free(gate.suh);
    defer t.allocator.free(gate.svh);
    const up = try fillBank(t.allocator, &prng, 2, 128, 128, rate);
    defer t.allocator.free(up.trellis);
    defer t.allocator.free(up.suh);
    defer t.allocator.free(up.svh);
    const down = try fillBank(t.allocator, &prng, 2, 128, 128, rate);
    defer t.allocator.free(down.trellis);
    defer t.allocator.free(down.suh);
    defer t.allocator.free(down.svh);
    var want: [3][2][]u16 = undefined;
    for ([_]Bank{ gate, up, down }, 0..) |bank, p| {
        for (0..2) |e| want[p][e] = try reconstructExpert(t.allocator, bank, e, rate, dec);
    }
    defer for (want) |proj| for (proj) |row| t.allocator.free(row);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant_buf: [160]u8 = undefined;
    const quant = try writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{
        .gate = gate,
        .up = up,
        .down = down,
        .rate = rate,
        .dec = dec,
    }, &quant_buf);
    const cfg_bytes = try std.fmt.allocPrint(t.allocator, "{{\"expert_quant\":{s}}}", .{quant});
    defer t.allocator.free(cfg_bytes);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_bytes, .{});
    defer cfg.deinit();
    const spec = try api.parseExpertQuant(cfg.value.object);
    try t.expectEqual(rate.n, spec.rate.n);
    try t.expectEqual(dec.codebook, spec.codebook);
    try t.expectEqual(dec.window, spec.window);
    try expectError(error.FileNotFound, tmp.dir.access(io, "config.json", .{}));

    const raw = try tmp.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    var k_buf: [16]u8 = undefined;
    try t.expectEqualStrings(rate.kText(&k_buf), file.metadata.get("k").?);
    try t.expectEqualStrings(@tagName(dec.codebook), file.metadata.get("codebook").?);
    var win_buf: [8]u8 = undefined;
    try t.expectEqualStrings(try std.fmt.bufPrint(&win_buf, "{d}", .{dec.window.bits()}), file.metadata.get("window").?);
    try t.expectEqualStrings("stq", file.metadata.get("format").?);

    var plan = api.GroupLayout.init(128, 128, rate);
    const projs = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
    const banks = [_]Bank{ gate, up, down };
    for (projs, banks) |proj, bank| {
        for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
            var key: [160]u8 = undefined;
            const name = try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.{s}", .{ proj, part });
            const view = file.tensors.get(name) orelse return error.MissingTensor;
            const suffix = name["language_model.model.layers.0.mlp.switch_mlp.".len..];
            var shape: [4]u64 = undefined;
            for (view.shape, 0..) |d, i| shape[i] = d;
            const dtype: api.group_layout.Dtype = if (std.mem.eql(u8, part, "trellis")) .u16 else .f16;
            _ = try plan.add(suffix, shape[0..view.shape.len], dtype);
            _ = bank;
        }
    }
    try plan.finish(2, 1, false, 2);

    for (projs, banks, 0..) |proj, bank, p| {
        var key: [160]u8 = undefined;
        const trellis = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.trellis", .{proj})).?);
        const suh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.suh", .{proj})).?);
        const svh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.svh", .{proj})).?);
        for (0..2) |e| {
            const tiles = 8 * 8;
            const got = try reconstructExpert(t.allocator, .{
                .experts = 2,
                .in_features = bank.in_features,
                .out_features = bank.out_features,
                .trellis = trellis,
                .suh = suh,
                .svh = svh,
            }, e, rate, dec);
            defer t.allocator.free(got);
            try t.expectEqualSlices(u16, want[p][e], got);
            try t.expectEqualSlices(u16, bank.trellis, trellis);
            try t.expectEqualSlices(u16, bank.suh, suh);
            try t.expectEqualSlices(u16, bank.svh, svh);
            _ = tiles;
        }
    }
}

test "shard: the writer refuses a bad rate, a window outside 12..16, and a bank whose bytes do not match" {
    const t = std.testing;
    const io = t.io;
    const empty: []const u16 = &.{};
    const gate = Bank{ .experts = 1, .in_features = 128, .out_features = 128, .trellis = empty, .suh = empty, .svh = empty };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant: [160]u8 = undefined;
    try expectError(error.BankShape, writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{
        .gate = gate,
        .up = gate,
        .down = gate,
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") },
    }, &quant));
    try expectError(error.RateUnsupported, writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{
        .gate = gate,
        .up = gate,
        .down = gate,
        .rate = .{ .n = 15 },
        .dec = .{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") },
    }, &quant));
    try expectError(error.WindowUnsupported, writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{
        .gate = gate,
        .up = gate,
        .down = gate,
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .spec1, .window = .w11, .table = api.codebook_tables.indexOf("spec1-w15") },
    }, &quant));
}

test "shard: a mismatched bank, a foreign prefix, or an existing shard is refused" {
    const t = std.testing;
    const io = t.io;
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") };
    const empty: []const u16 = &.{};
    const gate = Bank{ .experts = 1, .in_features = 128, .out_features = 128, .trellis = empty, .suh = empty, .svh = empty };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant: [160]u8 = undefined;
    const layer = Layer{ .gate = gate, .up = gate, .down = gate, .rate = rate, .dec = dec };
    try expectError(error.BankShape, writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, layer, &quant));
    try expectError(error.PrefixMismatch, writeLayer(t.allocator, io, tmp.dir, "model.layers", 0, layer, &quant));
    try expectError(error.PrefixMismatch, writeLayer(t.allocator, io, tmp.dir, "language_model.model\"", 0, layer, &quant));
}

test "shard: quantizeNamed written and loaded matches its reconstruction and stays near the weight" {
    const t = std.testing;
    const io = t.io;
    const in: usize = 128;
    const out: usize = 128;
    var prng = std.Random.DefaultPrng.init(29);
    const r = prng.random();
    const weight = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(weight);
    const hessian = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(hessian);
    for (weight) |*v| v.* = r.floatNorm(f32) * 0.05;
    for (0..in) |i| for (0..in) |j| {
        var s: f32 = if (i == j) 0.05 else 0;
        for (0..16) |m| s += weight[i * out + m] * weight[j * out + m];
        hessian[i * in + j] = s;
    };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") };
    const rate = format.Rate{ .n = 32 };
    try metal_ctx.requireGpu();
    var q = try metal_search.quantizeNamed(t.allocator, weight, hessian, in, out, 3, "language_model.model.layers.0.mlp.switch_mlp.gate_proj.e0", rate, dec, .never, null);
    defer q.deinit(t.allocator);
    const memory = try t.allocator.alloc(u16, in * out);
    defer t.allocator.free(memory);
    try format.reconstructPublic(t.allocator, q.packed_out, q.suh, q.svh, in, out, rate, dec, memory);
    const bank = Bank{ .experts = 1, .in_features = in, .out_features = out, .trellis = q.packed_out, .suh = q.suh, .svh = q.svh };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant_buf: [160]u8 = undefined;
    _ = try writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{ .gate = bank, .up = bank, .down = bank, .rate = rate, .dec = dec }, &quant_buf);
    const raw = try tmp.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    const loaded = try t.allocator.alloc(u16, in * out);
    defer t.allocator.free(loaded);
    try format.reconstructPublic(t.allocator, st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis").?), st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh").?), st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh").?), in, out, rate, dec, loaded);
    try t.expectEqualSlices(u16, memory, loaded);
    var num: f64 = 0;
    var den: f64 = 0;
    for (weight, loaded) |src, bits| {
        const d = @as(f64, format.f16BitsToF32(bits)) - src;
        num += d * d;
        den += @as(f64, src) * src;
    }
    const rel = @sqrt(num / den);
    // K2 on these weights: the tile fixtures at n=32 spend about 20 squared error over 256
    // unit-scale weights (RMS ~0.28). LDLQ does not multiply that by more than about 2, so
    // a public relative RMS of 0.75 is the failure line, not a tuned fit.
    if (!(rel < 0.75)) return error.QuantizedErrorTooLarge;
}
test "shard: writing a layer twice refuses instead of clobbering the shard" {
    const t = std.testing;
    const io = t.io;
    const n: u32 = 32;
    const trellis = try t.allocator.alloc(u16, 8 * 8 * n);
    defer t.allocator.free(trellis);
    const suh = try t.allocator.alloc(u16, 128);
    defer t.allocator.free(suh);
    const svh = try t.allocator.alloc(u16, 128);
    defer t.allocator.free(svh);
    @memset(trellis, 1);
    @memset(suh, 1);
    @memset(svh, 1);
    const bank = Bank{ .experts = 1, .in_features = 128, .out_features = 128, .trellis = trellis, .suh = suh, .svh = svh };
    const layer = Layer{ .gate = bank, .up = bank, .down = bank, .rate = .{ .n = n }, .dec = .{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") } };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant: [160]u8 = undefined;
    _ = try writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, layer, &quant);
    try expectError(error.ShardExists, writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, layer, &quant));
}

test "shard: only an existing destination is ShardExists; any other link failure keeps the temp" {
    const t = std.testing;
    try expectError(error.ShardExists, linkFailure(@backingInt(std.c.E.EXIST)));
    try expectError(error.PublishFailed, linkFailure(@backingInt(std.c.E.NOSPC)));
    try expectError(error.PublishFailed, linkFailure(@backingInt(std.c.E.ACCES)));
    try t.expect(keepTemp(error.PublishFailed));
    try t.expect(!keepTemp(error.ShardExists));
}

test "shard: provenance pairs ride beside the engine's stamp keys" {
    const t = std.testing;
    const io = t.io;
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") };
    var prng = std.Random.DefaultPrng.init(41);
    const bank = try fillBank(t.allocator, &prng, 1, 128, 128, rate);
    defer t.allocator.free(bank.trellis);
    defer t.allocator.free(bank.suh);
    defer t.allocator.free(bank.svh);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant_buf: [160]u8 = undefined;
    const pairs = [_][2][]const u8{ .{ "encoder", "sushi-encoder-1" }, .{ "calib_tokens", "65536" } };
    _ = try writeLayer(t.allocator, io, tmp.dir, "language_model.model", 3, .{ .gate = bank, .up = bank, .down = bank, .rate = rate, .dec = dec, .provenance = &pairs }, &quant_buf);
    const raw = try tmp.dir.readFileAlloc(io, "layer-3.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    try t.expectEqualStrings("sushi-encoder-1", file.metadata.get("encoder").?);
    try t.expectEqualStrings("65536", file.metadata.get("calib_tokens").?);
    try t.expectEqualStrings("stq", file.metadata.get("format").?);
}

test "shard: the MTP head's bank takes its own prefix and file name" {
    const t = std.testing;
    const io = t.io;
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") };
    var prng = std.Random.DefaultPrng.init(43);
    const bank = try fillBank(t.allocator, &prng, 1, 128, 128, rate);
    defer t.allocator.free(bank.trellis);
    defer t.allocator.free(bank.suh);
    defer t.allocator.free(bank.svh);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant_buf: [160]u8 = undefined;
    _ = try writeLayer(t.allocator, io, tmp.dir, "language_model.mtp", 0, .{ .gate = bank, .up = bank, .down = bank, .rate = rate, .dec = dec }, &quant_buf);
    const raw = try tmp.dir.readFileAlloc(io, "mtp-0.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    try t.expect(file.tensors.get("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.suh") != null);
    try expectError(error.PrefixMismatch, writeLayer(t.allocator, io, tmp.dir, "language_model.other", 0, .{ .gate = bank, .up = bank, .down = bank, .rate = rate, .dec = dec }, &quant_buf));
}

test "shard: rate groups write .gN banks, each at its own rate, that the engine's group layout accepts and decodes" {
    const t = std.testing;
    const io = t.io;
    const dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("spec1-w15") };
    const sizes = [2]usize{ 2, 1 };
    const rates = [2][3]format.Rate{ .{ .{ .n = 48 }, .{ .n = 48 }, .{ .n = 24 } }, .{ .{ .n = 32 }, .{ .n = 32 }, .{ .n = 40 } } };
    var prng = std.Random.DefaultPrng.init(23);
    var groups: [2]Group = undefined;
    for (&groups, sizes, rates) |*g, e, r| {
        for (&g.banks, r) |*b, rate| b.* = try fillBank(t.allocator, &prng, e, 128, 128, rate);
        g.rates = r;
    }
    defer for (groups) |g| for (g.banks) |b| {
        t.allocator.free(b.trellis);
        t.allocator.free(b.suh);
        t.allocator.free(b.svh);
    };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroups(t.allocator, io, tmp.dir, "language_model.model", 4, &groups, dec, &.{});

    const raw = try tmp.dir.readFileAlloc(io, "layer-4.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    try t.expectEqualStrings("stq", file.metadata.get("format").?);
    try t.expectEqualStrings("3", file.metadata.get("k").?);
    try t.expectEqualStrings("spec1", file.metadata.get("codebook").?);

    var plan = api.GroupLayout.init(128, 128, .{ .n = 48 });
    const prefix = "language_model.model.layers.4.mlp.switch_mlp.";
    var it = file.tensors.iterator();
    while (it.next()) |entry| {
        const view = entry.value_ptr.*;
        var shape: [4]u64 = undefined;
        for (view.shape, 0..) |d, i| shape[i] = d;
        const dtype: api.group_layout.Dtype = if (std.mem.endsWith(u8, entry.key_ptr.*, ".trellis")) .u16 else .f16;
        _ = try plan.add(entry.key_ptr.*[prefix.len..], shape[0..view.shape.len], dtype);
    }
    try plan.finish(3, 1, false, 3);

    const projs = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
    for (groups, 0..) |g, gi| for (projs, g.banks, g.rates) |proj, bank, rate| {
        var key: [160]u8 = undefined;
        const view = file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.g{d}.trellis", .{ prefix, proj, gi })).?;
        try t.expectEqual(@as(u64, rate.n), view.shape[3]);
        const got = Bank{
            .experts = bank.experts,
            .in_features = 128,
            .out_features = 128,
            .trellis = st.slice(u16, view),
            .suh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.g{d}.suh", .{ prefix, proj, gi })).?),
            .svh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "{s}{s}.g{d}.svh", .{ prefix, proj, gi })).?),
        };
        for (0..bank.experts) |e| {
            const want = try reconstructExpert(t.allocator, bank, e, rate, dec);
            defer t.allocator.free(want);
            const have = try reconstructExpert(t.allocator, got, e, rate, dec);
            defer t.allocator.free(have);
            try t.expectEqualSlices(u16, want, have);
        }
    };
}

test "shard: a file written in chunks has the bytes of one write" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [100]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(i * 7 % 251);
    for ([_]usize{ 1, 7, 100, 1000 }) |chunk| {
        try writeFileChunked(io, tmp.dir, "out.bin", &bytes, chunk);
        const got = try tmp.dir.readFileAlloc(io, "out.bin", t.allocator, .limited(1 << 10));
        defer t.allocator.free(got);
        try t.expectEqualSlices(u8, &bytes, got);
        try tmp.dir.deleteFile(io, "out.bin");
    }
}

test "shard: writeLayer fails cleanly on undersized quant_buf, retired codebooks, or invalid table without publishing" {
    const t = std.testing;
    const io = t.io;
    const rate = format.Rate{ .n = 42 }; // K=2.625 -> 118 bytes with pair1-w16-v1
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
    var prng = std.Random.DefaultPrng.init(77);
    const bank = try fillBank(t.allocator, &prng, 1, 128, 128, rate);
    defer t.allocator.free(bank.trellis);
    defer t.allocator.free(bank.suh);
    defer t.allocator.free(bank.svh);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // 1. Undersized quant_buf must fail before publishing layer-0.safetensors.
    var small_buf: [96]u8 = undefined;
    try expectError(error.NoSpaceLeft, writeLayer(t.allocator, io, tmp.dir, trunk_prefix, 0, .{
        .gate = bank,
        .up = bank,
        .down = bank,
        .rate = rate,
        .dec = dec,
    }, &small_buf));
    try expectError(error.FileNotFound, tmp.dir.access(io, "layer-0.safetensors", .{}));

    // 2. Retired codebooks must be refused with CodebookUnsupported without publishing.
    var quant_buf: [160]u8 = undefined;
    for ([_]format.Codebook{ .mcg, .mul1, .std1, .alpha }) |retired| {
        try expectError(error.CodebookUnsupported, writeLayer(t.allocator, io, tmp.dir, trunk_prefix, 0, .{
            .gate = bank,
            .up = bank,
            .down = bank,
            .rate = rate,
            .dec = .{ .codebook = retired, .window = .w15 },
        }, &quant_buf));
        try expectError(error.FileNotFound, tmp.dir.access(io, "layer-0.safetensors", .{}));
    }

    // 3. Out-of-bounds or mismatched table index must be refused without panicking or publishing.
    try expectError(error.CodebookUnsupported, writeLayer(t.allocator, io, tmp.dir, trunk_prefix, 0, .{
        .gate = bank,
        .up = bank,
        .down = bank,
        .rate = rate,
        .dec = .{ .codebook = .spec1, .window = .w15, .table = 255 },
    }, &quant_buf));
    try expectError(error.FileNotFound, tmp.dir.access(io, "layer-0.safetensors", .{}));
    try expectError(error.CodebookUnsupported, writeLayer(t.allocator, io, tmp.dir, trunk_prefix, 0, .{
        .gate = bank,
        .up = bank,
        .down = bank,
        .rate = rate,
        .dec = .{ .codebook = .spec1, .window = .w15, .table = api.codebook_tables.indexOf("pair1-w16-v1") },
    }, &quant_buf));
    try expectError(error.FileNotFound, tmp.dir.access(io, "layer-0.safetensors", .{}));
}

test "pair1 window stamps describe the actual banks in each shard" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w16_18, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
    var rng = std.Random.DefaultPrng.init(42);
    var groups: [2]Group = undefined;
    for (&groups, [_]u32{ 44, 48 }) |*g, n| {
        const rate: format.Rate = .{ .n = n };
        const bank = try fillBank(a, &rng, 1, 128, 128, rate);
        g.* = .{ .banks = @splat(bank), .rates = @splat(rate) };
    }
    for ([_][]const Group{ groups[0..1], groups[1..], &groups }, [_][]const u8{ "16", "18", "16+18" }) |banks, expected| {
        const raw = try packShard(a, .{ .nest = "model.layers.0", .file = "test.safetensors" }, banks, true, dec, &.{});
        const aligned = try a.alignedAlloc(u8, .of(u16), raw.len);
        @memcpy(aligned, raw);
        var file = try st.parse(a, aligned);
        defer file.deinit(a);
        try t.expectEqualStrings(expected, file.metadata.get("window").?);
    }
}
