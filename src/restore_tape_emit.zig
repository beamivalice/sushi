//! Restore-tape emission for prefix-cache lookup, SSD tier, and generation rows (`SUSHI_RESTORE_TAPE`).
//!
//! Separated from `restore_dump.zig` so low-level tensor dump & SHA-256 digest helpers stay below
//! `prefix_cache*`, `arch/prefix.zig`, `dflash.zig`, and `generate.zig` with zero upward imports.

const std = @import("std");
const mlx = @import("mlx.zig");
const trunk = @import("trunk.zig");
const tape = @import("restore_tape.zig");
const restore_dump = @import("restore_dump.zig");
const pc = @import("prefix_cache.zig");
const prefix_arch = @import("arch/prefix.zig");
const dflash_mod = @import("dflash.zig");
const generate_mod = @import("generate.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const KVCache = trunk.KVCache;

pub const TapeLookup = struct {
    hc: *const pc.HotPrefixCache,
    request: u64,
    prompt: []const u32,
    matched: usize,
    cache: *const KVCache,
    rec: pc.Recurrent,
    dflash: ?*const dflash_mod.DflashCtx,
    dflash_base: ?usize,
    mtp: ?*const generate_mod.MtpCacheRef,
    mtp_base: ?usize,
    entry_id: u64,
    s: mlx.mlx_stream,
};

pub fn tapeOn() bool {
    return tape.on();
}

fn tapeWrite(comptime emit: anytype, args: anytype) void {
    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
    defer out.deinit();
    @call(.auto, emit, .{&out.writer} ++ args) catch return;
    tape.append(out.written());
}

/// Appends the `lookup` row; a digest that cannot be computed is a null or zero field, never a failed request.
pub fn tapeLookup(a: TapeLookup) void {
    const gpa = std.heap.page_allocator;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    const hc = a.hc;
    const tier: []const u8 = if (a.matched == 0) "none" else if (hc.last_restored_live) "live" else if (hc.last_restored_disk_id != null) "ssd" else "ram";
    var source_id: u64 = 0;
    var source_tokens: ?usize = null;
    if (a.matched > 0 and !hc.last_restored_live) {
        if (hc.last_restored_disk_id) |id| {
            source_id = id;
            if (hc.disk) |*d| for (d.entries.items) |e| if (e.id == id) {
                source_tokens = e.tokens.len;
            };
        } else if (a.entry_id != 0) {
            source_id = a.entry_id;
            for (hc.entries.items) |e| if (e.id == a.entry_id) {
                source_tokens = e.tokens.len;
            };
        }
    }
    var row: tape.Lookup = .{
        .seq = tape.nextSeq(),
        .request = a.request,
        .prompt_len = a.prompt.len,
        .prompt_sha = tape.idsHex(a.prompt),
        .matched = a.matched,
        .tier = tier,
        .source_id = source_id,
        .source_tokens = source_tokens,
        .dflash = .{ .base = a.dflash_base, .adopted = a.dflash != null },
        .mtp = .{ .base = a.mtp_base, .adopted = a.mtp != null },
    };
    const kv = gpa.alloc(tape.Hex, a.cache.entries.len) catch return;
    defer gpa.free(kv);
    var ssm: []tape.Hex = &.{};
    defer if (ssm.len > 0) gpa.free(ssm);
    if (a.matched > 0) {
        for (kv, 0..) |*slot, i| slot.* = restore_dump.kvLayerHex(a.cache, i, a.matched, a.s) catch std.mem.zeroes(tape.Hex);
        row.kv = kv;
        if (a.rec == .ssm) {
            ssm = gpa.alloc(tape.Hex, a.rec.ssm.len) catch &.{};
            for (ssm, a.rec.ssm) |*slot, *e| slot.* = restore_dump.ssmLayerHex(e, a.s) catch std.mem.zeroes(tape.Hex);
            row.ssm = ssm;
        }
        if (a.rec == .arch) {
            var h = Sha256.init(.{});
            if (prefix_arch.stateDigest(a.rec.arch, &h, a.s)) |_| row.arch = tape.hex(h.finalResult()) else |_| {}
        }
        if (a.dflash) |d| row.dflash_ctx = restore_dump.kvWholeHex(&d.cache, std.math.maxInt(usize), a.s) catch null;
        if (a.mtp) |m| {
            if (m.kv()) |k| row.mtp_kv = restore_dump.kvWholeHex(k, std.math.maxInt(usize), a.s) catch null;
            if (m.head()) |head| {
                var h = Sha256.init(.{});
                if (prefix_arch.headDigest(head, &h, a.s)) |done| {
                    if (done) row.mtp_head = tape.hex(h.finalResult());
                } else |_| {}
            }
        }
    }
    tapeWrite(tape.writeLookup, .{row});
}

/// Appends the `tier` row: the SSD records after a flush.
pub fn tapeTier(hc: *const pc.HotPrefixCache, request: u64) void {
    const d = hc.disk orelse return;
    tapeWrite(tape.writeTier, .{ std.heap.page_allocator, request, d.entries.items, d.total_bytes });
}

pub fn tapeGen(request: u64, ids: []const u32, finish: []const u8) void {
    tapeWrite(tape.writeGen, .{ request, ids, finish });
}
