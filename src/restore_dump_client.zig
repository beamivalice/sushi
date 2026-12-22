//! Lightweight client facade for `src/restore_dump.zig` (`kv_cache_io.o`).
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const tape = @import("restore_tape.zig");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

pub const RestoreDumpMeta = kv_call.RestoreDumpMeta;

inline fn local() type {
    return @import("module_root").kv_cache_io_backend.restore_dump;
}

pub fn dumpRestoreIfEnabled(
    cache: *kv_cache.KVCache,
    ssm: ?[]ssm_cache.SSMCacheEntry,
    s: mlx.mlx_stream,
    meta: RestoreDumpMeta,
) ?u64 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_dumpRestoreIfEnabled", .{ cache, ssm, s, meta });
    const L = local();
    return L.dumpRestoreIfEnabled(cache, ssm, s, .{
        .kind = meta.kind,
        .pos = meta.pos,
        .cp = meta.cp,
        .bank_from = meta.bank_from,
        .source = meta.source,
        .entry_idx = meta.entry_idx,
        .entry_count = meta.entry_count,
        .mtp_base = meta.mtp_base,
    });
}

pub fn feedArray(h: *Sha256, arr: mlx.mlx_array, s: mlx.mlx_stream) anyerror!void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_feedArray", .{ h, arr, s });
    return local().feedArray(h, arr, s);
}

pub fn feedRows(h: *Sha256, arr: mlx.mlx_array, axis: usize, rows: usize, s: mlx.mlx_stream) anyerror!void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_feedRows", .{ h, arr, axis, rows, s });
    return local().feedRows(h, arr, axis, rows, s);
}

pub fn kvLayerHex(cache: *const kv_cache.KVCache, layer: usize, matched: usize, s: mlx.mlx_stream) anyerror!tape.Hex {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_kvLayerHex", .{ cache, layer, matched, s });
    return local().kvLayerHex(cache, layer, matched, s);
}

pub fn kvWholeHex(cache: *const kv_cache.KVCache, matched: usize, s: mlx.mlx_stream) anyerror!tape.Hex {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_kvWholeHex", .{ cache, matched, s });
    return local().kvWholeHex(cache, matched, s);
}

pub fn feedSsmEntry(h: *Sha256, e: *const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_feedSsmEntry", .{ h, e, s });
    return local().feedSsmEntry(h, e, s);
}

pub fn ssmLayerHex(e: *const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) anyerror!tape.Hex {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("rd_ssmLayerHex", .{ e, s });
    return local().ssmLayerHex(e, s);
}
