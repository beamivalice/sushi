//! APFS zero-byte `clonefile` + offset `pwrite` shard exporter and bit-exact pack verifier.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const types = @import("tune_types.zig");

pub const ExportSummary = struct {
    cloned_shards: usize = 0,
    patched_shards: usize = 0,
    tuned_tensors: usize = 0,
    code_tensors_verified: usize = 0,
};

pub const VerifySummary = struct {
    tensors_checked: usize = 0,
    code_tensors_identical: usize = 0,
    tuned_tensors: usize = 0,
};

pub fn writeTunedPack(
    a: std.mem.Allocator,
    io: std.Io,
    src_pack_dir: []const u8,
    out_dir: []const u8,
    patches: []const types.OwnedPatch,
    manifest_json: []const u8,
) !ExportSummary {
    _ = a;
    _ = io;
    _ = src_pack_dir;
    _ = out_dir;
    _ = patches;
    _ = manifest_json;
    return error.NotImplemented;
}

pub fn verifyTunedPack(
    a: std.mem.Allocator,
    io: std.Io,
    src_pack_dir: []const u8,
    tuned_pack_dir: []const u8,
    tuned_names: []const []const u8,
) !VerifySummary {
    _ = a;
    _ = io;
    _ = src_pack_dir;
    _ = tuned_pack_dir;
    _ = tuned_names;
    return error.NotImplemented;
}
