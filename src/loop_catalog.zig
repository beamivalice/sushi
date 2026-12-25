//! Official loop adapter catalog lookup and catalog-backed installation, split out of
//! `src/loop_spec.zig` so `loop_spec.zig` stays a pure leaf.
const std = @import("std");
const loop_spec = @import("loop_spec.zig");
const arch_vtable = @import("arch/vtable.zig");
const expectError = @import("test_expect.zig").expectError;

pub const CatalogEntry = loop_spec.CatalogEntry;
pub const max_catalog: usize = arch_vtable.max_loop_catalog;

/// Runtime catalog of official loop adapters registered by enabled architectures.
pub fn officialCatalog() []const CatalogEntry {
    return arch_vtable.allLoopCatalog();
}

/// Returns the matching official loop adapter catalog entry for `(model_type, num_hidden_layers, hidden_size)`,
/// or null if the architecture or geometry does not match any official adapter.
pub fn catalogEntryFor(model_type: []const u8, num_hidden_layers: u32, hidden_size: u32) ?*const CatalogEntry {
    for (officialCatalog()) |*entry| {
        if (entry.matchesModelType(model_type) and
            entry.num_hidden_layers == num_hidden_layers and
            entry.hidden_size == hidden_size)
        {
            return entry;
        }
    }
    return null;
}

/// Returns the matching official loop adapter catalog entry for a specific model directory on disk,
/// enforcing any `weight_probe` checkpoint fingerprint declared on the catalog entry.
pub fn catalogEntryForDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_type: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_dir: []const u8,
) ?*const CatalogEntry {
    for (officialCatalog()) |*entry| {
        if (!entry.matchesModelType(model_type) or
            entry.num_hidden_layers != num_hidden_layers or
            entry.hidden_size != hidden_size) continue;
        if (entry.weight_probe) |wp| {
            if (!loop_spec.matchesWeightProbe(allocator, io, model_dir, wp)) continue;
        }
        return entry;
    }
    return null;
}

/// Returns the index into `officialCatalog()` for `entry`, or null if `entry` is not in it.
pub fn catalogIndexOf(entry: *const CatalogEntry) ?usize {
    for (officialCatalog(), 0..) |*e, i| {
        if (e == entry or std.mem.eql(u8, e.repo, entry.repo)) return i;
    }
    return null;
}

/// True iff `<model_dir>/loop/` holds a valid baked loop manifest that is not known incompatible with `model_dir`
/// under `officialCatalog()`'s weight probes.
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    return loop_spec.hasBakedAdapterWithCatalog(io, model_dir, officialCatalog());
}

/// Atomically installs a verified `<model_dir>/.loop-download-tmp` into `<model_dir>/loop`
/// using `officialCatalog()` to recognize safe-to-replace adapter filenames.
pub fn installStagedDir(io: std.Io, model_dir: []const u8, allow_replace: bool) !void {
    return loop_spec.installStagedDirWithCatalog(io, model_dir, allow_replace, officialCatalog());
}

const testing = std.testing;

fn minimalSafetensors(a: std.mem.Allocator, payload: []const u8) ![]u8 {
    const hdr = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const total = 8 + hdr.len + payload.len;
    const out = try a.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8 .. 8 + hdr.len], hdr);
    @memcpy(out[8 + hdr.len ..], payload);
    return out;
}

fn sha256Hex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

test "loop catalog: official catalog matches exact arch + layer + hidden geometry and rejects mismatches" {
    if (catalogEntryFor("qwen4_moe", 40, 2048)) |qwen_moe| {
        try testing.expectEqualStrings("sliderforthewin/Looped-Qwen4-35B-A3B", qwen_moe.repo);
        try testing.expectEqual(@as(u64, 23_924_759), qwen_moe.approx_bytes);
        try testing.expectEqual(@as(usize, 3), qwen_moe.files.len);
        try testing.expect(qwen_moe.files[2].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", qwen_moe.files[2].local_path);
        try testing.expectEqual(qwen_moe, catalogEntryFor("qwen4_moe_text", 40, 2048).?);
    }
    if (catalogEntryFor("qwen4_exp", 48, 2560)) |qwen_exp| {
        try testing.expectEqualStrings("sliderforthewin/Looped-Qwen3.8-Flash-Next", qwen_exp.repo);
        try testing.expectEqual(@as(u64, 157_095_622), qwen_exp.approx_bytes);
        try testing.expectEqual(@as(usize, 3), qwen_exp.files.len);
        try testing.expect(qwen_exp.files[2].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", qwen_exp.files[2].local_path);
        try testing.expectEqual(qwen_exp, catalogEntryFor("qwen4_exp_text", 48, 2560).?);
    }
    if (catalogEntryFor("deepseek_v41", 40, 5120)) |dsv41| {
        try testing.expectEqualStrings("sliderforthewin/Looped-DeepSeek-V4.1-Flash", dsv41.repo);
        try testing.expectEqual(@as(u64, 125_976_981), dsv41.approx_bytes);
        try testing.expectEqual(@as(usize, 8), dsv41.files.len);
        try testing.expect(dsv41.files[6].optional);
        try testing.expectEqualStrings("folded_trunk.safetensors", dsv41.files[6].local_path);
        try testing.expect(dsv41.files[7].optional);
        try testing.expectEqualStrings("folded_dspark.safetensors", dsv41.files[7].local_path);
        const computed = loop_spec.splitBundleFingerprint(
            "43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251",
            "c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd",
            "83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2",
        );
        try testing.expectEqualSlices(u8, &computed, &dsv41.fingerprint);
    }

    // Wrong layer count, wrong hidden size, or unsupported architecture must return null.
    try testing.expect(catalogEntryFor("qwen4_moe", 48, 2048) == null);
    try testing.expect(catalogEntryFor("qwen4_moe", 40, 2560) == null);
    try testing.expect(catalogEntryFor("qwen4_exp", 48, 4096) == null);
    try testing.expect(catalogEntryFor("qwen4_exp", 40, 2560) == null);
    try testing.expect(catalogEntryFor("deepseek_v41", 40, 2560) == null);
    try testing.expect(catalogEntryFor("deepseek_v41", 32, 5120) == null);
    try testing.expect(catalogEntryFor("mistral5", 45, 4096) == null);
    try testing.expect(catalogEntryFor("", 0, 0) == null);

    // Every catalog file path must be safe relative.
    for (officialCatalog()) |e| {
        for (e.files) |f| {
            try testing.expect(loop_spec.safeRelativePath(f.remote_path));
            try testing.expect(loop_spec.safeRelativePath(f.local_path));
        }
    }
    try testing.expect(!loop_spec.safeRelativePath(""));
    try testing.expect(!loop_spec.safeRelativePath("/etc/passwd"));
    try testing.expect(!loop_spec.safeRelativePath("../escape"));
    try testing.expect(!loop_spec.safeRelativePath("a/../b"));
    try testing.expect(!loop_spec.safeRelativePath("a\\b"));
}

test "loop catalog: verifyStagedDir validates qwen4 SHA-256 and geometry, rejects corrupt files, and installStagedDir atomically enables hasBakedAdapter" {
    const a = testing.allocator;
    const io = testing.io;
    const entry = catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const staged = try std.fs.path.join(a, &.{ root, loop_spec.staged_subdir });
    defer a.free(staged);

    const st_bytes = try minimalSafetensors(a, "weights-qwen4");
    defer a.free(st_bytes);
    const sha = sha256Hex(st_bytes);

    try tmp.dir.createDirPath(io, loop_spec.staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    const manifest = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&sha});
    defer a.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.json", .data = manifest });

    try loop_spec.verifyStagedDir(a, io, staged, entry);
    try testing.expect(!loop_spec.hasBakedAdapter(io, root));

    var corrupt = try a.dupe(u8, st_bytes);
    defer a.free(corrupt);
    corrupt[corrupt.len - 1] ^= 0xFF;
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = corrupt });
    try expectError(error.ChecksumMismatch, loop_spec.verifyStagedDir(a, io, staged, entry));

    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = "tiny" });
    try expectError(error.InvalidSafetensors, loop_spec.verifyStagedDir(a, io, staged, entry));

    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    const bad_geom = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2560}}", .{&sha});
    defer a.free(bad_geom);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.json", .data = bad_geom });
    try expectError(error.GeometryMismatch, loop_spec.verifyStagedDir(a, io, staged, entry));

    loop_spec.removeStagedDir(io, root);
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
    try testing.expect(!loop_spec.hasBakedAdapter(io, root));

    try tmp.dir.createDirPath(io, loop_spec.staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = st_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.json", .data = manifest });
    try loop_spec.verifyStagedDir(a, io, staged, entry);
    try installStagedDir(io, root, false);
    try testing.expect(loop_spec.hasBakedAdapter(io, root));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
}

test "loop catalog: verifyStagedDir validates deepseek_v41 entry_sha256 and core/coda adapter_sha256" {
    const a = testing.allocator;
    const io = testing.io;
    const entry = catalogEntryFor("deepseek_v41", 40, 5120) orelse return error.SkipZigTest;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const staged = try std.fs.path.join(a, &.{ root, loop_spec.staged_subdir });
    defer a.free(staged);

    const entry_st = try minimalSafetensors(a, "entry-data");
    defer a.free(entry_st);
    const core_st = try minimalSafetensors(a, "core-data");
    defer a.free(core_st);
    const coda_st = try minimalSafetensors(a, "coda-data");
    defer a.free(coda_st);
    const entry_sha = sha256Hex(entry_st);
    const core_sha = sha256Hex(core_st);
    const coda_sha = sha256Hex(coda_st);

    try tmp.dir.createDirPath(io, loop_spec.staged_subdir ++ "/core");
    try tmp.dir.createDirPath(io, loop_spec.staged_subdir ++ "/coda");
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/entry.safetensors", .data = entry_st });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/core/adapter.safetensors", .data = core_st });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/coda/adapter.safetensors", .data = coda_st });

    const loop_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"{s}\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &core_sha, &coda_sha });
    defer a.free(loop_json);
    const core_cfg = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\"}}", .{&core_sha});
    defer a.free(core_cfg);
    const coda_cfg = try std.fmt.allocPrint(a, "{{\"adapter_sha256\":\"{s}\"}}", .{&coda_sha});
    defer a.free(coda_cfg);

    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = loop_json });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/core/adapter_config.json", .data = core_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/coda/adapter_config.json", .data = coda_cfg });

    try loop_spec.verifyStagedDir(a, io, staged, entry);

    const skew_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &coda_sha });
    defer a.free(skew_json);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = skew_json });
    try expectError(error.ChecksumMismatch, loop_spec.verifyStagedDir(a, io, staged, entry));

    const bad_hex_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{\"core\":{{\"adapter_sha256\":\"not-hex\"}},\"coda\":{{\"adapter_sha256\":\"{s}\"}}}}}}", .{ &entry_sha, &coda_sha });
    defer a.free(bad_hex_json);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = bad_hex_json });
    try expectError(error.InvalidManifest, loop_spec.verifyStagedDir(a, io, staged, entry));

    const empty_adapters_json = try std.fmt.allocPrint(a, "{{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[24,32],\"passes\":3,\"hidden\":5120,\"entry_sha256\":\"{s}\",\"adapters\":{{}}}}", .{&entry_sha});
    defer a.free(empty_adapters_json);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = empty_adapters_json });
    try expectError(error.InvalidManifest, loop_spec.verifyStagedDir(a, io, staged, entry));

    const huge = try a.alloc(u8, loop_spec.max_verify_json_bytes + 16);
    defer a.free(huge);
    @memset(huge, ' ');
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = huge });
    try expectError(error.InvalidManifest, loop_spec.verifyStagedDir(a, io, staged, entry));

    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop.json", .data = loop_json });
    var bad_coda = try a.dupe(u8, coda_st);
    defer a.free(bad_coda);
    bad_coda[bad_coda.len - 1] ^= 0x55;
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/coda/adapter.safetensors", .data = bad_coda });
    try expectError(error.ChecksumMismatch, loop_spec.verifyStagedDir(a, io, staged, entry));

    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/coda/adapter.safetensors", .data = coda_st });
    try loop_spec.verifyStagedDir(a, io, staged, entry);
    try installStagedDir(io, root, false);
    try testing.expect(loop_spec.hasBakedAdapter(io, root));
}

test "loop catalog: fingerprint and version extraction detect older manual /loop installs and support rollback-safe atomic update swaps" {
    const a = testing.allocator;
    const io = testing.io;
    const ds_entry = catalogEntryFor("deepseek_v41", 40, 5120) orelse return error.SkipZigTest;
    const qwen_entry = catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;

    const old_ds_json =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"1111111111111111111111111111111111111111111111111111111111111111",
        \\"adapters":{"core":{"adapter_sha256":"2222222222222222222222222222222222222222222222222222222222222222"},
        \\"coda":{"adapter_sha256":"3333333333333333333333333333333333333333333333333333333333333333"}},
        \\"source":{"run":"r5a","step":300}}
    ;
    const old_id = loop_spec.manifestIdentityFromJson(a, .split_bundle, old_ds_json, null, null, ds_entry).?;
    try testing.expectEqualStrings("r5a-000300", old_id.version());
    try testing.expect(!std.mem.eql(u8, &old_id.fingerprint, &ds_entry.fingerprint));

    const new_ds_json =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251",
        \\"adapters":{"core":{"adapter_sha256":"c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd"},
        \\"coda":{"adapter_sha256":"83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2"}},
        \\"source":{"source":"v41_graft_train/ckpt/step-000060/loop","step":60}}
    ;
    const new_id = loop_spec.manifestIdentityFromJson(a, .split_bundle, new_ds_json, null, null, ds_entry).?;
    try testing.expectEqualStrings("v41-000060", new_id.version());
    try testing.expectEqualSlices(u8, &ds_entry.fingerprint, &new_id.fingerprint);

    const qwen_official =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc","num_passes":3,"core_start":12,"core_end":28,"hidden_size":2048}
    ;
    const q_id = loop_spec.manifestIdentityFromJson(a, .single_bundle, qwen_official, null, null, qwen_entry).?;
    try testing.expectEqualStrings("v1.0-t3", q_id.version());
    try testing.expectEqualSlices(u8, &qwen_entry.fingerprint, &q_id.fingerprint);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const loop_dir = try std.fs.path.join(a, &.{ root, loop_spec.baked_subdir });
    defer a.free(loop_dir);
    const staged_dir = try std.fs.path.join(a, &.{ root, loop_spec.staged_subdir });
    defer a.free(staged_dir);

    try tmp.dir.createDirPath(io, loop_spec.baked_subdir);
    const old_st = try minimalSafetensors(a, "old-qwen-weights");
    defer a.free(old_st);
    const old_sha = sha256Hex(old_st);
    const old_m = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&old_sha});
    defer a.free(old_m);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.baked_subdir ++ "/loop_adapter_mlx.json", .data = old_m });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.baked_subdir ++ "/loop_adapter_mlx.safetensors", .data = old_st });

    const info_before = loop_spec.readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &old_sha, &info_before.fingerprint);
    try testing.expectEqualStrings(old_sha[0..8], info_before.version());

    try loop_spec.writeLoopMeta(a, io, loop_dir, qwen_entry.repo, "deadbeef1234", &old_sha, "v0.9-beta", 1_700_000_000);
    const info_meta = loop_spec.readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualStrings("v0.9-beta", info_meta.version());

    try tmp.dir.createDirPath(io, loop_spec.staged_subdir);
    const new_st = try minimalSafetensors(a, "new-qwen-weights-v2");
    defer a.free(new_st);
    const new_sha = sha256Hex(new_st);
    const new_m = try std.fmt.allocPrint(a, "{{\"format\":\"mlx_serve_looped_qwen4_exp_v1\",\"sha256\":\"{s}\",\"num_passes\":3,\"core_start\":12,\"core_end\":28,\"hidden_size\":2048}}", .{&new_sha});
    defer a.free(new_m);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.json", .data = new_m });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = old_st });
    try expectError(error.ChecksumMismatch, loop_spec.verifyStagedDir(a, io, staged_dir, qwen_entry));
    loop_spec.removeStagedDir(io, root);
    const still_old = loop_spec.readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &old_sha, &still_old.fingerprint);
    try testing.expectEqualStrings("v0.9-beta", still_old.version());

    try tmp.dir.createDirPath(io, loop_spec.staged_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.json", .data = new_m });
    try tmp.dir.writeFile(io, .{ .sub_path = loop_spec.staged_subdir ++ "/loop_adapter_mlx.safetensors", .data = new_st });
    try loop_spec.verifyStagedDir(a, io, staged_dir, qwen_entry);
    try loop_spec.writeLoopMeta(a, io, staged_dir, qwen_entry.repo, "cafebabe9999", &new_sha, "v2.0-t3", 1_700_000_500);
    try installStagedDir(io, root, true);
    try testing.expect(loop_spec.hasBakedAdapter(io, root));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.prev_subdir, .{}));
    const after_swap = loop_spec.readInstalledInfo(a, io, root, qwen_entry).?;
    try testing.expectEqualSlices(u8, &new_sha, &after_swap.fingerprint);
    try testing.expectEqualStrings("v2.0-t3", after_swap.version());

    const hdrs = "HTTP/1.1 302 Found\r\nX-Repo-Commit: aaaaaaa\r\n\r\nHTTP/2 200\r\ncontent-type: application/json\r\nx-repo-commit: d5e365f06811171207f852a415678db3db4d2b28\r\n\r\n";
    try testing.expectEqualStrings("d5e365f06811171207f852a415678db3db4d2b28", loop_spec.parseRepoCommitHeader(hdrs).?);
    try testing.expect(loop_spec.parseRepoCommitHeader("HTTP/2 200\r\nx-repo-commit: not-hex!\r\n") == null);
}

test "loop catalog: catalogEntryForDir gates checkpoints by unquantized tensor digest" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try testing.expect(catalogEntryForDir(a, io, "deepseek_v41", 40, 5120, dir) == null);
    if (catalogEntryFor("qwen4_moe", 40, 2048)) |qw| {
        try testing.expectEqual(qw, catalogEntryForDir(a, io, "qwen4_moe", 40, 2048, dir).?);
    }
}
