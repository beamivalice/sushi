//! Behavioural tests for `sushi repack <pack> --engram` (`repack_engram.zig`): verification,
//! pure-Engram vs mixed shards, index/config/seal updates, idempotency, and MLX gather bit-identity.
const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const engram = @import("engram.zig");
const engram_header = @import("engram_header.zig");
const repack = @import("repack.zig");
const stamp = @import("repack_stamp.zig");
const repack_engram = @import("repack_engram.zig");
const pack_state = @import("pack_state.zig");
const pack_stamp = @import("pack_stamp.zig");
const hf_pull = @import("hf_pull.zig");

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

const Tmp = struct {
    tmp: testing.TmpDir,
    path: []u8,

    fn make() !Tmp {
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io(), &buf);
        return .{ .tmp = tmp, .path = try testing.allocator.dupe(u8, buf[0..n]) };
    }

    fn deinit(self: *Tmp) void {
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }
};

const TensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [2]u64,
    data: []const u8,
};

fn buildSafetensors(a: std.mem.Allocator, rev_stamp: ?[]const u8, specs: []const TensorSpec) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var need_comma = false;
    if (rev_stamp) |rev| {
        try hdr.print(a, "\"__metadata__\":{{\"pack_revision\":\"{s}\"}}", .{rev});
        need_comma = true;
    }
    var off: u64 = 0;
    for (specs) |sp| {
        if (need_comma) try hdr.append(a, ',');
        need_comma = true;
        try hdr.print(
            a,
            "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{ sp.name, sp.dtype, sp.shape[0], sp.shape[1], off, off + sp.data.len },
        );
        off += sp.data.len;
    }
    try hdr.append(a, '}');
    while ((8 + hdr.items.len) % 8 != 0) try hdr.append(a, ' ');

    const out = try a.alloc(u8, 8 + hdr.items.len + @as(usize, @intCast(off)));
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (specs) |sp| {
        @memcpy(out[cur..][0..sp.data.len], sp.data);
        cur += sp.data.len;
    }
    return out;
}

fn fillMxfp8Pattern(w: []u8, s: []u8, rows: usize, dim: usize, sdim: usize, salt: u8) void {
    for (0..rows) |r| {
        if (r == 73) {
            var prng = std.Random.DefaultPrng.init(@as(u64, salt) *% 0x9e3779b97f4a7c15 +% 17);
            prng.random().bytes(w[r * dim ..][0..dim]);
            for (0..sdim) |c| s[r * sdim + c] = @intCast(120 + ((r + c + salt) % 9));
        } else {
            for (0..dim) |c| {
                w[r * dim + c] = @as(u8, 0x30) + @as(u8, @truncate((r * 5 + c * 3 + salt) % 10));
            }
            const sc: u8 = @intCast(124 + ((r + salt) % 4));
            for (0..sdim) |c| {
                s[r * sdim + c] = if (r % 7 == 0 and c == 1) sc + 1 else sc;
            }
        }
    }
}

fn fillBf16Pattern(w: []u8, rows: usize, dim: usize) void {
    for (0..rows) |r| {
        for (0..dim) |c| {
            w[(r * dim + c) * 2] = @truncate(r *% 29 +% c *% 13);
            w[(r * dim + c) * 2 + 1] = 0x3e + @as(u8, @truncate((r + c) % 3));
        }
    }
}

test "repack engram: packs MXFP8 and BF16 tables, verifies bit-identity, updates index/config/seal, and drops only pure-Engram shards" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;

    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var tmp = try Tmp.make();
    defer tmp.deinit();

    const rows_mx: usize = 320;
    const dim_mx: u32 = 64;
    const sdim_mx: u32 = 2;
    const rows_bf: usize = 192;
    const dim_bf: u32 = 64;

    const l1_names: engram.Table.Names = .{ .weight = "layers.1.engram.embed.weight", .scale = "layers.1.engram.embed.scale" };
    const l14_names: engram.Table.Names = .{ .weight = "layers.14.engram.embed.weight", .scale = "layers.14.engram.embed.scale" };
    const bf_name = "model.layers.2.engram_layer.multi_head_embedding.embedding.weight";

    const w1 = try a.alloc(u8, rows_mx * dim_mx);
    defer a.free(w1);
    const s1 = try a.alloc(u8, rows_mx * sdim_mx);
    defer a.free(s1);
    fillMxfp8Pattern(w1, s1, rows_mx, dim_mx, sdim_mx, 1);

    const w14 = try a.alloc(u8, rows_mx * dim_mx);
    defer a.free(w14);
    const s14 = try a.alloc(u8, rows_mx * sdim_mx);
    defer a.free(s14);
    fillMxfp8Pattern(w14, s14, rows_mx, dim_mx, sdim_mx, 14);

    const wbf = try a.alloc(u8, rows_bf * 2 * dim_bf);
    defer a.free(wbf);
    fillBf16Pattern(wbf, rows_bf, dim_bf);

    var trunk1: [32]u8 = undefined;
    for (&trunk1, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    var trunk2: [32]u8 = undefined;
    for (&trunk2, 0..) |*b, i| b.* = @truncate(i * 11 + 5);

    const sh1_name = "model-00001-of-00004.safetensors";
    const sh2_name = "model-00002-of-00004.safetensors";
    const sh3_name = "engram-model-00003-of-00004.safetensors";
    const sh4_name = "engram-model-00004-of-00004.safetensors";

    const sh1_bytes = try buildSafetensors(a, "2.0", &.{
        .{ .name = "embed.weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &trunk1 },
    });
    defer a.free(sh1_bytes);
    const sh2_bytes = try buildSafetensors(a, "2.0", &.{
        .{ .name = "head.weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &trunk2 },
        .{ .name = bf_name, .dtype = "BF16", .shape = .{ rows_bf, dim_bf }, .data = wbf },
    });
    defer a.free(sh2_bytes);
    const sh3_bytes = try buildSafetensors(a, null, &.{
        .{ .name = l1_names.weight, .dtype = "F8_E4M3", .shape = .{ rows_mx, dim_mx }, .data = w1 },
        .{ .name = l1_names.scale, .dtype = "F8_E8M0", .shape = .{ rows_mx, sdim_mx }, .data = s1 },
    });
    defer a.free(sh3_bytes);
    const sh4_bytes = try buildSafetensors(a, null, &.{
        .{ .name = l14_names.weight, .dtype = "F8_E4M3", .shape = .{ rows_mx, dim_mx }, .data = w14 },
        .{ .name = l14_names.scale, .dtype = "F8_E8M0", .shape = .{ rows_mx, sdim_mx }, .data = s14 },
    });
    defer a.free(sh4_bytes);

    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = sh1_name, .data = sh1_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = sh2_name, .data = sh2_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = sh3_name, .data = sh3_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = sh4_name, .data = sh4_bytes });

    const cfg_json =
        \\{
        \\  "model_type": "tiny",
        \\  "pack_revision": {"id": "2.0", "unstamped": ["engram-model-00003-of-00004.safetensors", "engram-model-00004-of-00004.safetensors"]}
        \\}
        \\
    ;
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "config.json", .data = cfg_json });

    const idx_json =
        \\{
        \\  "metadata": {"total_size": 12345},
        \\  "weight_map": {
        \\    "embed.weight": "model-00001-of-00004.safetensors",
        \\    "head.weight": "model-00002-of-00004.safetensors",
        \\    "model.layers.2.engram_layer.multi_head_embedding.embedding.weight": "model-00002-of-00004.safetensors",
        \\    "layers.1.engram.embed.weight": "engram-model-00003-of-00004.safetensors",
        \\    "layers.1.engram.embed.scale": "engram-model-00003-of-00004.safetensors",
        \\    "layers.14.engram.embed.weight": "engram-model-00004-of-00004.safetensors",
        \\    "layers.14.engram.embed.scale": "engram-model-00004-of-00004.safetensors"
        \\  }
        \\}
        \\
    ;
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    const manifest_paths = [_][]const u8{
        "config.json",
        "model.safetensors.index.json",
        sh1_name,
        sh2_name,
        sh3_name,
        sh4_name,
    };
    var repo_files: [manifest_paths.len]hf_pull.RepoFile = undefined;
    for (manifest_paths, 0..) |mp, i| {
        const st = try tmp.tmp.dir.statFile(io(), mp, .{});
        repo_files[i] = .{ .path = @constCast(mp), .size = st.size, .oid = @constCast("aa") };
        if (hf_pull.sealsPath(mp)) repo_files[i].seal = hf_pull.Seal.of(st);
    }
    try hf_pull.writeManifest(a, io(), tmp.path, .{ .repo = "org/test", .files = &repo_files });

    try testing.expectEqual(pack_state.Kind.sealed, pack_state.of(io(), tmp.path).kind);
    var chk_report: stamp.Report = .{};
    try stamp.checkPack(a, io(), tmp.path, "2.0", &.{}, &chk_report);

    // Capture pre-repack MLX reference gathers across all 3 tables (as raw IEEE-754 u32 bits so NaNs compare bit-exact).
    const probe_mx = [_]u32{ 0, 73, 128, 319, 73, 19 };
    const probe_bf = [_]u32{ 0, 64, 191, 17 };
    const ref1 = blk: {
        var t1 = try engram.Table.open(a, tmp.path, l1_names, rows_mx, dim_mx);
        defer t1.close();
        const arr = try t1.gather(a, &probe_mx, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        break :blk try a.dupe(u32, bits[0 .. probe_mx.len * dim_mx]);
    };
    defer a.free(ref1);

    const ref14 = blk: {
        var t14 = try engram.Table.open(a, tmp.path, l14_names, rows_mx, dim_mx);
        defer t14.close();
        const arr = try t14.gather(a, &probe_mx, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        break :blk try a.dupe(u32, bits[0 .. probe_mx.len * dim_mx]);
    };
    defer a.free(ref14);

    const ref_bf = blk: {
        var tbf = try engram.Table.openBf16(a, tmp.path, bf_name, rows_bf, dim_bf);
        defer tbf.close();
        const arr = try tbf.gather(a, &probe_bf, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        break :blk try a.dupe(u32, bits[0 .. probe_bf.len * dim_bf]);
    };
    defer a.free(ref_bf);

    // 1. Free-space refusal before writing a byte.
    var report: stamp.Report = .{};
    try testing.expectError(error.RepackNoSpace, repack_engram.packEngram(a, io(), tmp.path, .{ .free_bytes = 4096 }, &report));
    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), engram_header.file_name, .{}));

    // 2. Corrupted `.repack-tmp` caught by full-decompression SHA-256 verification; source untouched.
    try testing.expectError(error.RepackVerifyFailed, repack_engram.packEngram(a, io(), tmp.path, .{ .corrupt_tmp = true }, &report));
    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), engram_header.file_name, .{}));
    _ = try tmp.tmp.dir.statFile(io(), sh3_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), sh4_name, .{});

    // 3. External `--out <file>` writes standalone container without touching pack shards or index.
    var ext_tmp = try Tmp.make();
    defer ext_tmp.deinit();
    const ext_out = try std.fmt.allocPrint(a, "{s}/external_engram.bin", .{ext_tmp.path});
    defer a.free(ext_out);
    const ext_sum = try repack_engram.packEngram(a, io(), tmp.path, .{ .out_path = ext_out }, &report);
    try testing.expectEqual(repack_engram.Outcome.built, ext_sum.outcome);
    try testing.expectEqual(@as(usize, 3), ext_sum.tables);
    try testing.expectEqual(@as(usize, 0), ext_sum.dropped_shards);
    try testing.expectEqual(@as(usize, 3), try engram_header.validateFile(io(), a, ext_tmp.tmp.dir, "external_engram.bin"));
    _ = try tmp.tmp.dir.statFile(io(), sh3_name, .{});

    // 4. In-place default `packEngram`: compresses, verifies, drops pure-Engram shards 3 & 4, keeps mixed shard 2,
    //    updates `model.safetensors.index.json` and `config.json` `pack_revision.unstamped`.
    const sum = try repack_engram.packEngram(a, io(), tmp.path, .{}, &report);
    try testing.expectEqual(repack_engram.Outcome.built, sum.outcome);
    try testing.expectEqual(@as(usize, 3), sum.tables);
    try testing.expectEqual(@as(usize, 2), sum.dropped_shards);
    try testing.expect(sum.out_bytes < sum.raw_bytes);

    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), sh3_name, .{}));
    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), sh4_name, .{}));
    _ = try tmp.tmp.dir.statFile(io(), sh1_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), sh2_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), engram_header.file_name, .{});

    // Seal, `repack --check`, and `pack_stamp.verify` all pass on the repacked directory.
    try testing.expectEqual(pack_state.Kind.sealed, pack_state.of(io(), tmp.path).kind);
    try stamp.checkPack(a, io(), tmp.path, "2.0", &.{}, &chk_report);
    try testing.expectEqual(@as(usize, 3), chk_report.stamped);

    const new_cfg_raw = try tmp.tmp.dir.readFileAlloc(io(), "config.json", a, .limited(1 << 20));
    defer a.free(new_cfg_raw);
    const parsed_cfg = try std.json.parseFromSlice(std.json.Value, a, new_cfg_raw, .{});
    defer parsed_cfg.deinit();
    var rev = (try pack_stamp.fromConfig(a, parsed_cfg.value.object)).?;
    defer rev.deinit(a);
    try testing.expectEqual(@as(usize, 0), rev.unstamped.len);
    try pack_stamp.verify(io(), a, tmp.path, rev);

    // 5. Idempotent rerun returns `.already_compressed`.
    const again = try repack_engram.packEngram(a, io(), tmp.path, .{}, &report);
    try testing.expectEqual(repack_engram.Outcome.already_compressed, again.outcome);
    try testing.expectEqual(@as(usize, 3), again.tables);

    // 6. Post-repack MLX `Table.gather` matches pre-repack f32 outputs bit-for-bit across all 3 tables.
    {
        var t1 = try engram.Table.open(a, tmp.path, l1_names, rows_mx, dim_mx);
        defer t1.close();
        const arr = try t1.gather(a, &probe_mx, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        try testing.expectEqualSlices(u32, ref1, bits[0 .. probe_mx.len * dim_mx]);
    }
    {
        var t14 = try engram.Table.open(a, tmp.path, l14_names, rows_mx, dim_mx);
        defer t14.close();
        const arr = try t14.gather(a, &probe_mx, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        try testing.expectEqualSlices(u32, ref14, bits[0 .. probe_mx.len * dim_mx]);
    }
    {
        var tbf = try engram.Table.openBf16(a, tmp.path, bf_name, rows_bf, dim_bf);
        defer tbf.close();
        const arr = try tbf.gather(a, &probe_bf, s);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        const bits: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
        try testing.expectEqualSlices(u32, ref_bf, bits[0 .. probe_bf.len * dim_bf]);
    }
}

test "repack engram: drops an Engram shard whose other tensors the index routes elsewhere or omits, and keeps unrelated shards" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;

    const a = testing.allocator;
    var tmp = try Tmp.make();
    defer tmp.deinit();

    const rows: usize = 256;
    const dim: u32 = 64;
    const sdim: u32 = 2;
    const w = try a.alloc(u8, rows * dim);
    defer a.free(w);
    const sc = try a.alloc(u8, rows * sdim);
    defer a.free(sc);
    fillMxfp8Pattern(w, sc, rows, dim, sdim, 3);

    var qk: [32]u8 = undefined;
    for (&qk, 0..) |*b, i| b.* = @truncate(i * 13 + 1);
    var wkv_src: [64]u8 = undefined;
    for (&wkv_src, 0..) |*b, i| b.* = @truncate(i * 5 + 2);
    var trellis: [32]u8 = undefined;
    for (&trellis, 0..) |*b, i| b.* = @truncate(i * 3 + 9);

    const trunk_name = "model-trunk-01.safetensors";
    const engram_name = "engram-model-00002-of-00002.safetensors";
    const stray_name = "extra-unindexed.safetensors";
    const parked_name = "consolidated.safetensors";

    const trunk_bytes = try buildSafetensors(a, null, &.{
        .{ .name = "layers.1.engram.q_weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &qk },
        .{ .name = "layers.1.engram.wkv.trellis", .dtype = "U16", .shape = .{ 4, 4 }, .data = &trellis },
    });
    defer a.free(trunk_bytes);
    // DeepSeek-V4.1 Engram shard layout: the table, plus a duplicate `q_weight` the index serves from the trunk shard
    // and the FP8 `wkv` source the index omits (the STQ `wkv.trellis` replaces it).
    const engram_bytes = try buildSafetensors(a, null, &.{
        .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = .{ rows, dim }, .data = w },
        .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = .{ rows, sdim }, .data = sc },
        .{ .name = "layers.1.engram.q_weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &qk },
        .{ .name = "layers.1.engram.wkv.weight", .dtype = "F8_E4M3", .shape = .{ 8, 8 }, .data = &wkv_src },
        .{ .name = "layers.1.engram.wkv.scale", .dtype = "F8_E8M0", .shape = .{ 4, 4 }, .data = wkv_src[0..16] },
    });
    defer a.free(engram_bytes);
    // A file the index never names (a parked full checkpoint) that happens to hold an Engram table must survive.
    const parked_bytes = try buildSafetensors(a, null, &.{
        .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = .{ rows, dim }, .data = w },
        .{ .name = "layers.7.mlp.weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &qk },
    });
    defer a.free(parked_bytes);
    const stray_bytes = try buildSafetensors(a, null, &.{
        .{ .name = "unused.weight", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &qk },
    });
    defer a.free(stray_bytes);

    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = trunk_name, .data = trunk_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = engram_name, .data = engram_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = stray_name, .data = stray_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = parked_name, .data = parked_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "config.json", .data = "{\"model_type\": \"tiny\"}\n" });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "model.safetensors.index.json", .data =
        \\{
        \\  "metadata": {"total_size": 1},
        \\  "weight_map": {
        \\    "layers.1.engram.q_weight": "model-trunk-01.safetensors",
        \\    "layers.1.engram.wkv.trellis": "model-trunk-01.safetensors",
        \\    "layers.1.engram.embed.weight": "engram-model-00002-of-00002.safetensors",
        \\    "layers.1.engram.embed.scale": "engram-model-00002-of-00002.safetensors"
        \\  }
        \\}
        \\
    });

    var report: stamp.Report = .{};
    const sum = try repack_engram.packEngram(a, io(), tmp.path, .{}, &report);
    try testing.expectEqual(repack_engram.Outcome.built, sum.outcome);
    try testing.expectEqual(@as(usize, 1), sum.tables);
    try testing.expectEqual(@as(usize, 1), sum.dropped_shards);
    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), engram_name, .{}));
    _ = try tmp.tmp.dir.statFile(io(), trunk_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), stray_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), parked_name, .{});
    try testing.expectEqual(@as(usize, 1), try engram_header.validateFile(io(), a, tmp.tmp.dir, engram_header.file_name));
    {
        const idx_raw = try tmp.tmp.dir.readFileAlloc(io(), "model.safetensors.index.json", a, .limited(1 << 20));
        defer a.free(idx_raw);
        const idx = try std.json.parseFromSlice(std.json.Value, a, idx_raw, .{});
        defer idx.deinit();
        const wm = idx.value.object.get("weight_map").?.object;
        try testing.expectEqualStrings(trunk_name, wm.get("layers.1.engram.q_weight").?.string);
        try testing.expectEqualStrings(trunk_name, wm.get("layers.1.engram.wkv.trellis").?.string);
        try testing.expect(wm.get("layers.1.engram.embed.weight") == null);
        try testing.expect(wm.get("layers.1.engram.embed.scale") == null);
    }

    // A pack repacked before this rule kept the shard beside its table; a rerun drops it without rebuilding.
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = engram_name, .data = engram_bytes });
    const again = try repack_engram.packEngram(a, io(), tmp.path, .{}, &report);
    try testing.expectEqual(repack_engram.Outcome.already_compressed, again.outcome);
    try testing.expectEqual(@as(usize, 1), again.dropped_shards);
    try testing.expectError(error.FileNotFound, tmp.tmp.dir.statFile(io(), engram_name, .{}));
    _ = try tmp.tmp.dir.statFile(io(), trunk_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), stray_name, .{});
    _ = try tmp.tmp.dir.statFile(io(), parked_name, .{});
}

test "repack engram: keeps an Engram shard the index still serves a live tensor from, however the index spells it" {
    repack.skip_fsync_for_test = true;
    defer repack.skip_fsync_for_test = false;

    const a = testing.allocator;
    var tmp = try Tmp.make();
    defer tmp.deinit();

    const rows: usize = 128;
    const dim: u32 = 64;
    const sdim: u32 = 2;
    const w = try a.alloc(u8, rows * dim);
    defer a.free(w);
    const sc = try a.alloc(u8, rows * sdim);
    defer a.free(sc);
    fillMxfp8Pattern(w, sc, rows, dim, sdim, 5);
    var gate: [32]u8 = undefined;
    for (&gate, 0..) |*b, i| b.* = @truncate(i * 17 + 4);

    const engram_name = "engram-model-00001-of-00001.safetensors";
    const engram_bytes = try buildSafetensors(a, null, &.{
        .{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = .{ rows, dim }, .data = w },
        .{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = .{ rows, sdim }, .data = sc },
        .{ .name = "layers.1.engram.gate", .dtype = "BF16", .shape = .{ 4, 4 }, .data = &gate },
    });
    defer a.free(engram_bytes);
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = engram_name, .data = engram_bytes });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "config.json", .data = "{\"model_type\": \"tiny\"}\n" });
    try tmp.tmp.dir.writeFile(io(), .{ .sub_path = "model.safetensors.index.json", .data =
        \\{
        \\  "metadata": {"total_size": 1},
        \\  "weight_map": {
        \\    "layers.1.engram.gate": "./Engram-Model-00001-of-00001.safetensors",
        \\    "layers.1.engram.embed.weight": "engram-model-00001-of-00001.safetensors",
        \\    "layers.1.engram.embed.scale": "engram-model-00001-of-00001.safetensors"
        \\  }
        \\}
        \\
    });

    var report: stamp.Report = .{};
    const sum = try repack_engram.packEngram(a, io(), tmp.path, .{}, &report);
    try testing.expectEqual(repack_engram.Outcome.built, sum.outcome);
    try testing.expectEqual(@as(usize, 0), sum.dropped_shards);
    _ = try tmp.tmp.dir.statFile(io(), engram_name, .{});
}
